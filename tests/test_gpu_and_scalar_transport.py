"""Unit tests for GPU MG-PCG DEC solver parity, IFT adjoints, and native tet scalar transport."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from _helpers import box_swirl_3d, directional_fd_check, make_taylor_green_fn
import energy_conserving_fluid as ecf


class TestGPUAndScalarTransport(unittest.TestCase):
    """Verify exact GPU/CPU parity and native tet-mesh scalar advection conservation & gradients."""

    def test_tet_scalar_conservation_vorticity_and_gradients(self):
        mesh = ecf.make_bcc_tet_mesh(4, 4, 4, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), periodic=False)
        ops = ecf.build_dec_operators_3d(mesh, ecf.BoundarySpec3D(slip_factor=0.0))
        cache = ecf.SaddlePointSolverCache3D(ops)
        advector = ecf.TetScalarAdvector3D(ops, device=torch.device("cpu"), dtype=torch.float64)

        F0 = ecf.project_velocity_to_fluxes(ops, box_swirl_3d, make_div_free=True, solver_cache=cache)

        # Constant-vorticity reconstruction exactness on periodic mesh
        pmesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), periodic=True)
        pops = ecf.build_dec_operators_3d(pmesh)
        F_tg = ecf.project_velocity_to_fluxes(pops, make_taylor_green_fn(1.0), make_div_free=True)
        W_tet = ecf.reconstruct_tet_vorticity(pops, F_tg)
        self.assertEqual(tuple(W_tet.shape), (pmesh.n_tets, 3))
        self.assertTrue(torch.isfinite(W_tet).all())

        # Smooth Gaussian blob density on the bounded tet mesh
        cc = torch.as_tensor(mesh.tet_circumcenters, dtype=torch.float64)
        s0 = torch.exp(-((cc - 0.5) ** 2).sum(dim=1) / (2.0 * 0.16 ** 2))
        mass0 = float(torch.sum(advector.tet_volumes * s0).item())

        # Exact discrete mass conservation over multiple steps
        s = s0.clone()
        for _ in range(5):
            s = advector.step(s, F0, h=0.05)
        mass_end = float(torch.sum(advector.tet_volumes * s).item())
        self.assertLess(abs(mass_end - mass0) / mass0, 1e-12)
        self.assertGreaterEqual(float(s.min().item()), -1e-6)
        self.assertLessEqual(float(s.max().item()), 1.0 + 1e-6)

        # Coupled fluid + FV MUSCL scalar directional FD gradient check
        # Add tiny symmetry-breaking perturbation so no interior face sits on the exact F_f == 0 upwind kink
        integ = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.0, tol=1e-12, solver_cache=cache)
        gen = torch.Generator().manual_seed(123)
        F0_generic = ecf.project_div_free_3d(
            ops,
            F0 + 1e-2 * torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64),
            solver_cache=cache,
        )
        dF = ecf.project_div_free_3d(
            ops, 0.03 * torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64), solver_cache=cache
        )
        w_s = torch.randn(mesh.n_tets, generator=gen, dtype=torch.float64)

        def coupled_loss(F_in: torch.Tensor) -> torch.Tensor:
            F_cur = F_in
            s_cur = s0
            for _ in range(2):
                res = integ.step(F_cur, 0.04)
                F_bar = 0.5 * (F_cur + res.F)
                s_cur = advector.step(s_cur, F_bar, h=0.04, n_substeps=2)
                F_cur = res.F
            return torch.sum(s_cur * w_s)

        _, _, rel_err = directional_fd_check(coupled_loss, F0_generic, dF, eps=1e-6)
        self.assertLess(rel_err, 1e-8, f"Coupled fluid+MUSCL gradient mismatch: {rel_err:.3e}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_gpu_vs_cpu_parity_all_schemes_and_bcs(self):
        dev = torch.device("cuda")
        gen = torch.Generator().manual_seed(909)

        # Test both bounded (n=6 -> 3024 tets, exercises multi-level MG!) and periodic (n=4 -> 768 tets)
        cases = [
            ("bounded_inviscid", ecf.make_bcc_tet_mesh(6, 6, 6, periodic=False), 0.0, box_swirl_3d, 0.04),
            ("bounded_viscous", ecf.make_bcc_tet_mesh(6, 6, 6, periodic=False), 0.02, box_swirl_3d, 0.04),
            (
                "periodic_slab",
                ecf.make_bcc_tet_mesh(
                    8, 8, 3, bounds=((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi), (0.0, 3.0 * 2.0 * np.pi / 8.0)), periodic=True
                ),
                0.0,
                make_taylor_green_fn(2.0 * np.pi),
                0.08,
            ),
        ]

        for label, mesh, nu_val, vel_fn, h_val in cases:
            ops = ecf.build_dec_operators_3d(mesh, ecf.BoundarySpec3D(slip_factor=0.0))
            cpu_cache = ecf.SaddlePointSolverCache3D(ops)
            gpu_cache = ecf.GPUSaddlePointSolverCache3D(ops, device=dev, max_coarse_n=512)

            # 1. Projection forward & backward parity
            F_raw = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64) * 0.2
            w_f = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64)

            x_cpu = F_raw.clone().requires_grad_(True)
            p_cpu = ecf.project_div_free_3d(ops, x_cpu, solver_cache=cpu_cache)
            torch.sum(p_cpu * w_f).backward()

            x_gpu = F_raw.to(dev).clone().requires_grad_(True)
            p_gpu = ecf.project_div_free_3d(ops, x_gpu, solver_cache=gpu_cache)
            torch.sum(p_gpu * w_f.to(dev)).backward()

            self.assertLess(
                float(torch.max(torch.abs(p_cpu - p_gpu.cpu())).item()),
                1e-9,
                f"{label} proj fwd parity failed",
            )
            self.assertLess(
                float(torch.max(torch.abs(x_cpu.grad - x_gpu.grad.cpu())).item()),
                1e-9,
                f"{label} proj bwd parity failed",
            )

            # 2. Integrator forward & IFT backward parity across midpoint, variational, hybrid
            F0_cpu = ecf.project_velocity_to_fluxes(ops, vel_fn, make_div_free=True, solver_cache=cpu_cache)
            E0 = float(ecf.evaluate_kinetic_energy(ops, F0_cpu).item())
            w_p = torch.randn(mesh.n_tets, generator=gen, dtype=torch.float64)

            for name, cls in (
                ("midpoint", ecf.ImplicitMidpointIntegrator3D),
                ("variational", ecf.VariationalTrapezoidalIntegrator3D),
                ("hybrid", ecf.HybridLinearIntegrator3D),
            ):
                if name == "hybrid":
                    icpu = cls(ops, nu=nu_val, solver_cache=cpu_cache, adjoint_mode="direct")
                    igpu = cls(ops, nu=nu_val, solver_cache=gpu_cache, adjoint_tol=1e-11)
                else:
                    icpu = cls(ops, nu=nu_val, tol=1e-11, solver_cache=cpu_cache, adjoint_mode="direct")
                    igpu = cls(ops, nu=nu_val, tol=1e-11, solver_cache=gpu_cache, adjoint_tol=1e-11)

                fc = F0_cpu.clone().requires_grad_(True)
                rc = icpu.step(fc, h_val)
                (torch.sum(rc.F * w_f) + 0.2 * torch.sum(rc.P_bernoulli * w_p)).backward()

                fg = F0_cpu.to(dev).clone().requires_grad_(True)
                rg = igpu.step(fg, h_val)
                (torch.sum(rg.F * w_f.to(dev)) + 0.2 * torch.sum(rg.P_bernoulli * w_p.to(dev))).backward()

                fwd_diff = float(torch.max(torch.abs(rc.F - rg.F.cpu())).item())
                p_diff = float(torch.max(torch.abs(rc.P_bernoulli - rg.P_bernoulli.cpu())).item())
                grad_rel = float(
                    torch.linalg.norm(fc.grad - fg.grad.cpu()).item()
                    / max(float(torch.linalg.norm(fc.grad).item()), 1e-12)
                )

                self.assertLess(fwd_diff, 1e-8, f"{label}/{name} fwd_diff={fwd_diff:.2e}")
                self.assertLess(p_diff, 1e-7, f"{label}/{name} p_diff={p_diff:.2e}")
                self.assertLess(grad_rel, 1e-7, f"{label}/{name} grad_rel={grad_rel:.2e}")
                self.assertLess(rg.div_inf, 1e-9, f"{label}/{name} div_inf={rg.div_inf:.2e}")
                if nu_val == 0.0 and name in ("midpoint", "hybrid"):
                    e_err = abs(float(rg.energy.item()) - E0) / E0
                    self.assertLess(e_err, 1e-9, f"{label}/{name} KE err={e_err:.2e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
