"""Unit tests for exact IFT differentiability, gradcheck, particles, and optimization."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial import Delaunay
import torch

from _helpers import (
    box_swirl_3d,
    directional_fd_check,
    make_perturbed_delaunay_points,
    make_taylor_green_fn,
)
import energy_conserving_fluid as ecf
from energy_conserving_fluid.mesh import get_barycentric_lookup_cache


class TestDifferentiability(unittest.TestCase):
    """Verify exact reverse-mode IFT gradients across all integrators, BCs, and transport."""

    def test_full_gradcheck_small_delaunay_mesh(self):
        """Run full entry-by-entry `torch.autograd.gradcheck` on a small general tet mesh."""
        rng = np.random.default_rng(808)
        corners = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        interior = np.array(
            [
                [0.35, 0.42, 0.38],
                [0.68, 0.36, 0.55],
                [0.45, 0.71, 0.62],
                [0.62, 0.61, 0.28],
            ],
            dtype=np.float64,
        )
        pts = np.vstack([corners, interior])
        mesh = ecf.from_tets(pts, Delaunay(pts).simplices, fallback_barycentric=True)
        ops = ecf.build_dec_operators_3d(mesh, ecf.BoundarySpec3D(slip_factor=0.5))
        cache = ecf.SaddlePointSolverCache3D(ops)

        F0_np = 0.05 * rng.normal(size=mesh.n_faces)
        F0 = ecf.project_div_free_3d(
            ops, torch.as_tensor(F0_np, dtype=torch.float64), solver_cache=cache
        ).detach()
        bf0 = torch.as_tensor(0.02 * rng.normal(size=mesh.n_faces), dtype=torch.float64)
        nu0 = torch.tensor(0.03, dtype=torch.float64)
        h0 = torch.tensor(0.05, dtype=torch.float64)

        def proj_fn(x: torch.Tensor) -> torch.Tensor:
            return ecf.project_div_free_3d(ops, x, solver_cache=cache)

        def adv_fn(x: torch.Tensor) -> torch.Tensor:
            return ecf.advection_3d(ops, x)

        F_raw = torch.tensor(F0_np, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(proj_fn, (F_raw,), eps=1e-6, atol=1e-6, rtol=1e-5)
        )
        self.assertTrue(
            torch.autograd.gradcheck(adv_fn, (F_raw,), eps=1e-6, atol=1e-6, rtol=1e-5)
        )

        integrators = [
            ("midpoint", ecf.ImplicitMidpointIntegrator3D(ops, tol=1e-13, solver_cache=cache)),
            (
                "variational",
                ecf.VariationalTrapezoidalIntegrator3D(ops, tol=1e-13, solver_cache=cache),
            ),
            ("hybrid", ecf.HybridLinearIntegrator3D(ops, solver_cache=cache)),
        ]
        for name, integ in integrators:
            F_var = F0.clone().requires_grad_(True)
            bf_var = bf0.clone().requires_grad_(True)
            nu_var = nu0.clone().requires_grad_(True)
            h_var = h0.clone().requires_grad_(True)

            def step_outputs(f_in, b_in, n_in, h_in):
                res = integ.step(f_in, h_in, body_force=b_in, nu=n_in)
                return res.F, res.P_bernoulli

            ok = torch.autograd.gradcheck(
                step_outputs,
                (F_var, bf_var, nu_var, h_var),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
            self.assertTrue(ok, f"gradcheck failed for {name}")

    def test_multistep_ift_gradients_all_schemes_and_parameters(self):
        """Multi-step directional FD checks for Midpoint, Variational & Hybrid w.r.t. F, f, nu, h, P."""
        domain_len = 2.0 * np.pi
        bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))
        mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)
        ops = ecf.build_dec_operators_3d(mesh)
        cache = ecf.SaddlePointSolverCache3D(ops)

        F0 = ecf.project_velocity_to_fluxes(
            ops, make_taylor_green_fn(domain_len), make_div_free=True, solver_cache=cache
        )

        gen = torch.Generator().manual_seed(303)
        dF_raw = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64) * 0.1
        dF = ecf.project_div_free_3d(ops, dF_raw, solver_cache=cache)
        body0 = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64) * 0.05
        dbody = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64) * 0.05
        w_F = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64)
        w_P = torch.randn(mesh.n_tets, generator=gen, dtype=torch.float64)

        schemes = [
            ("midpoint", ecf.ImplicitMidpointIntegrator3D),
            ("variational", ecf.VariationalTrapezoidalIntegrator3D),
            ("hybrid", ecf.HybridLinearIntegrator3D),
        ]

        for name, cls in schemes:
            for nu_val in (0.0, 0.04):
                if name == "hybrid":
                    integ = cls(ops, nu=nu_val, solver_cache=cache)
                else:
                    integ = cls(ops, nu=nu_val, tol=1e-12, solver_cache=cache)

                def rollout_loss(F_in, bf_in, nu_in, h_in):
                    F = F_in
                    p_sum = torch.zeros(mesh.n_tets, dtype=torch.float64)
                    for _ in range(3):
                        res = integ.step(F, h_in, body_force=bf_in, nu=nu_in)
                        F = res.F
                        p_sum = p_sum + res.P_bernoulli
                    return 0.5 * torch.sum((F - w_F) ** 2) + 0.3 * torch.sum(p_sum * w_P)

                nu_t = torch.tensor(nu_val, dtype=torch.float64)
                h_t = torch.tensor(0.15, dtype=torch.float64)
                unit_scalar = torch.tensor(1.0, dtype=torch.float64)

                def loss_wrt_F(x):
                    return rollout_loss(x, body0, nu_t, h_t)

                def loss_wrt_bf(bf):
                    return rollout_loss(F0, bf, nu_t, h_t)

                def loss_wrt_h(hh):
                    return rollout_loss(F0, body0, nu_t, hh)

                def loss_wrt_nu(nn):
                    return rollout_loss(F0, body0, nn, h_t)

                _, _, err_F = directional_fd_check(loss_wrt_F, F0, dF)
                _, _, err_bf = directional_fd_check(loss_wrt_bf, body0, dbody)
                _, _, err_h = directional_fd_check(loss_wrt_h, h_t, unit_scalar)
                self.assertLess(err_F, 1e-6, f"{name} (nu={nu_val}) grad_F err={err_F}")
                self.assertLess(err_bf, 1e-6, f"{name} (nu={nu_val}) grad_bf err={err_bf}")
                self.assertLess(err_h, 1e-6, f"{name} (nu={nu_val}) grad_h err={err_h}")

                if nu_val > 0.0:
                    _, _, err_nu = directional_fd_check(loss_wrt_nu, nu_t, unit_scalar)
                    self.assertLess(err_nu, 1e-6, f"{name} (nu={nu_val}) grad_nu err={err_nu}")
                else:
                    # One-sided forward FD at boundary nu = 0
                    nu_var = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
                    loss_wrt_nu(nu_var).backward()
                    g_ad = float(nu_var.grad.item())
                    eps_nu = 1e-6
                    with torch.no_grad():
                        l0 = float(loss_wrt_nu(torch.tensor(0.0, dtype=torch.float64)).item())
                        lp = float(loss_wrt_nu(torch.tensor(eps_nu, dtype=torch.float64)).item())
                    g_fd = (lp - l0) / eps_nu
                    err_nu0 = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
                    self.assertLess(err_nu0, 1e-4, f"{name} (nu=0) grad_nu err={err_nu0}")

    def test_ift_gradients_across_bcs_delaunay_and_high_viscosity(self):
        gen = torch.Generator().manual_seed(404)
        box = ecf.make_bcc_tet_mesh(3, 3, 3, periodic=False)

        # 1. Bounded BCC with free/partial/no-slip and high viscosity
        configs = [
            (0.0, 0.0, 0.05),
            (0.5, 0.03, 0.05),
            (1.0, 0.03, 0.05),
            (0.0, 4.0, 0.2),
        ]
        for slip, nu_val, h_val in configs:
            ops = ecf.build_dec_operators_3d(box, ecf.BoundarySpec3D(slip_factor=slip))
            cache = ecf.SaddlePointSolverCache3D(ops)
            F0 = ecf.project_velocity_to_fluxes(
                ops, box_swirl_3d, make_div_free=True, solver_cache=cache
            )
            dF = torch.randn(box.n_faces, generator=gen, dtype=torch.float64) * 0.02
            w_F = torch.randn(box.n_faces, generator=gen, dtype=torch.float64)
            integ = ecf.ImplicitMidpointIntegrator3D(ops, nu=nu_val, tol=1e-12, solver_cache=cache)

            def two_step_loss(x: torch.Tensor) -> torch.Tensor:
                r1 = integ.step(x, h_val)
                r2 = integ.step(r1.F, h_val)
                return 0.5 * torch.sum((r2.F - w_F) ** 2)

            _, _, rel_err = directional_fd_check(two_step_loss, F0, dF)
            self.assertLess(rel_err, 1e-6, f"BCC (slip={slip}, nu={nu_val}) err={rel_err}")

        # 2. Open Bernoulli pressure BC
        bf = np.nonzero(box.is_boundary_face)[0]
        x_fc = box.face_circumcenters[bf, 0]
        inlet = bf[x_fc < 0.08]
        outlet = bf[x_fc > 0.92]
        open_f = np.concatenate([inlet, outlet])
        open_p = np.concatenate([np.ones(len(inlet)), np.zeros(len(outlet))])

        ops_open = ecf.build_dec_operators_3d(
            box,
            ecf.BoundarySpec3D(
                slip_factor=1.0, open_pressure_faces=open_f, open_pressure_values=open_p
            ),
        )
        cache_open = ecf.SaddlePointSolverCache3D(ops_open)
        F0_open = ecf.project_div_free_3d(
            ops_open,
            torch.randn(box.n_faces, generator=gen, dtype=torch.float64) * 0.05,
            solver_cache=cache_open,
        )
        dF_open = torch.randn(box.n_faces, generator=gen, dtype=torch.float64) * 0.02
        w_open = torch.randn(box.n_faces, generator=gen, dtype=torch.float64)
        integ_open = ecf.ImplicitMidpointIntegrator3D(
            ops_open, nu=0.02, tol=1e-12, solver_cache=cache_open
        )

        def open_loss(x: torch.Tensor) -> torch.Tensor:
            r1 = integ_open.step(x, 0.04)
            r2 = integ_open.step(r1.F, 0.04)
            return torch.sum(r2.F * w_open)

        _, _, err_open = directional_fd_check(open_loss, F0_open, dF_open)
        self.assertLess(err_open, 1e-6)

        # 3. Prescribed non-zero divergence-compatible boundary fluxes
        inlet_one = int(inlet[0])
        outlet_one = int(outlet[0])
        t_in = box.face_tets[inlet_one, 0]
        slot_in = int(np.nonzero(box.tet_faces[t_in] == inlet_one)[0][0])
        s_in = float(box.tet_face_signs[t_in, slot_in])
        t_out = box.face_tets[outlet_one, 0]
        slot_out = int(np.nonzero(box.tet_faces[t_out] == outlet_one)[0][0])
        s_out = float(box.tet_face_signs[t_out, slot_out])

        flux_mag = 0.01
        ops_pf = ecf.build_dec_operators_3d(
            box,
            ecf.BoundarySpec3D(
                slip_factor=0.5,
                prescribed_flux_faces=np.array([inlet_one, outlet_one], dtype=np.int32),
                prescribed_flux_values=np.array([-s_in * flux_mag, s_out * flux_mag]),
            ),
        )
        cache_pf = ecf.SaddlePointSolverCache3D(ops_pf)
        F0_pf = ecf.project_div_free_3d(
            ops_pf, torch.zeros(box.n_faces, dtype=torch.float64), solver_cache=cache_pf
        )
        dF_pf = torch.randn(box.n_faces, generator=gen, dtype=torch.float64) * 0.02
        integ_pf = ecf.ImplicitMidpointIntegrator3D(
            ops_pf, nu=0.01, tol=1e-12, solver_cache=cache_pf
        )

        def pf_loss(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(integ_pf.step(x, 0.04).F * w_open)

        _, _, err_pf = directional_fd_check(pf_loss, F0_pf, dF_pf)
        self.assertLess(err_pf, 1e-6)

        # 4. General non-uniform Delaunay tet mesh with local barycentric fallback
        pts, simplices = make_perturbed_delaunay_points(seed=29)
        del_mesh = ecf.from_tets(pts, simplices, fallback_barycentric=True)
        ops_del = ecf.build_dec_operators_3d(del_mesh, ecf.BoundarySpec3D(slip_factor=0.3))
        cache_del = ecf.SaddlePointSolverCache3D(ops_del)
        F0_del = ecf.project_velocity_to_fluxes(
            ops_del, box_swirl_3d, make_div_free=True, solver_cache=cache_del
        )
        dF_del = torch.randn(del_mesh.n_faces, generator=gen, dtype=torch.float64) * 0.02
        w_del = torch.randn(del_mesh.n_faces, generator=gen, dtype=torch.float64)
        integ_del = ecf.ImplicitMidpointIntegrator3D(
            ops_del, nu=0.02, tol=1e-12, solver_cache=cache_del
        )

        def del_loss(x: torch.Tensor) -> torch.Tensor:
            r1 = integ_del.step(x, 0.04)
            r2 = integ_del.step(r1.F, 0.04)
            return torch.sum(r2.F * w_del)

        _, _, err_del = directional_fd_check(del_loss, F0_del, dF_del)
        self.assertLess(err_del, 1e-6)

    def test_adjoint_direct_vs_schur_gmres_parity(self):
        """`direct` sparse LU and `schur_gmres` adjoint solvers must agree to < 1e-9."""
        domain_len = 2.0 * np.pi
        bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))
        mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)
        ops = ecf.build_dec_operators_3d(mesh)
        cache = ecf.SaddlePointSolverCache3D(ops)
        F0 = ecf.project_velocity_to_fluxes(
            ops, make_taylor_green_fn(domain_len), make_div_free=True, solver_cache=cache
        )

        gen = torch.Generator().manual_seed(505)
        w_F = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64)
        w_P = torch.randn(mesh.n_tets, generator=gen, dtype=torch.float64)

        for nu_val in (0.0, 0.05):
            integ_dir = ecf.ImplicitMidpointIntegrator3D(
                ops, nu=nu_val, tol=1e-12, solver_cache=cache, adjoint_mode="direct"
            )
            integ_sg = ecf.ImplicitMidpointIntegrator3D(
                ops,
                nu=nu_val,
                tol=1e-12,
                solver_cache=cache,
                adjoint_mode="schur_gmres",
                adjoint_tol=1e-12,
            )

            x_dir = F0.clone().requires_grad_(True)
            r_dir = integ_dir.step(x_dir, 0.18)
            loss_dir = torch.sum(r_dir.F * w_F) + 0.5 * torch.sum(r_dir.P_bernoulli * w_P)
            loss_dir.backward()

            x_sg = F0.clone().requires_grad_(True)
            r_sg = integ_sg.step(x_sg, 0.18)
            loss_sg = torch.sum(r_sg.F * w_F) + 0.5 * torch.sum(r_sg.P_bernoulli * w_P)
            loss_sg.backward()

            diff_norm = float(torch.linalg.norm(x_dir.grad - x_sg.grad).item())
            ref_norm = max(float(torch.linalg.norm(x_dir.grad).item()), 1e-12)
            self.assertLess(diff_norm / ref_norm, 1e-9)

    def test_particle_advection_gradients_bounded_and_periodic(self):
        # 1. Bounded BCC mesh: constant and barycentric interpolation modes
        mesh = ecf.make_bcc_tet_mesh(4, 4, 4, periodic=False)
        ops = ecf.build_dec_operators_3d(mesh)
        F_c = ecf.project_velocity_to_fluxes(ops, box_swirl_3d, make_div_free=True)
        U_c = ecf.reconstruct_tet_velocities(mesh, F_c)

        _, centroids, _ = get_barycentric_lookup_cache(mesh)
        interior_mask = np.all((centroids > 0.2) & (centroids < 0.8), axis=1)
        p0_t = torch.as_tensor(centroids[interior_mask][:20], dtype=torch.float64)
        bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))

        gen = torch.Generator().manual_seed(606)
        w_p = torch.randn(p0_t.shape, generator=gen, dtype=torch.float64)
        dF = torch.randn(F_c.shape, generator=gen, dtype=torch.float64)
        dp = torch.randn(p0_t.shape, generator=gen, dtype=torch.float64)

        for mode in ("constant", "barycentric"):
            def loss_wrt_F(x: torch.Tensor) -> torch.Tensor:
                u_cur = ecf.reconstruct_tet_velocities(mesh, x)
                p_next = ecf.advect_particles_rk4(
                    mesh, u_cur, p0_t, dt=0.005, bounds=bounds, interpolation=mode
                )
                return torch.sum(p_next * w_p)

            def loss_wrt_pos(p: torch.Tensor) -> torch.Tensor:
                p_next = ecf.advect_particles_rk4(
                    mesh, U_c, p, dt=0.005, bounds=bounds, interpolation=mode
                )
                return torch.sum(p_next * w_p)

            def loss_wrt_dt(dt_var: torch.Tensor) -> torch.Tensor:
                p_next = ecf.advect_particles_rk4(
                    mesh, U_c, p0_t, dt=dt_var, bounds=bounds, interpolation=mode
                )
                return torch.sum(p_next * w_p)

            _, _, err_F = directional_fd_check(loss_wrt_F, F_c, dF)
            _, _, err_pos = directional_fd_check(loss_wrt_pos, p0_t, dp)
            _, _, err_dt = directional_fd_check(
                loss_wrt_dt,
                torch.tensor(0.005, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            )
            self.assertLess(err_F, 1e-6, f"Particle grad_F ({mode}) err={err_F}")
            self.assertLess(err_pos, 1e-6, f"Particle grad_pos ({mode}) err={err_pos}")
            self.assertLess(err_dt, 1e-6, f"Particle grad_dt ({mode}) err={err_dt}")

        # 2. Periodic domain barycentric particle advection: seam-crossing + interior
        mesh_per = ecf.make_bcc_tet_mesh(
            3, 3, 3, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), periodic=True
        )
        ops_per = ecf.build_dec_operators_3d(mesh_per)
        F_per = ecf.project_velocity_to_fluxes(
            ops_per, make_taylor_green_fn(1.0), make_div_free=True
        )
        U_per = ecf.reconstruct_tet_velocities(mesh_per, F_per)
        _, cent_per, _ = get_barycentric_lookup_cache(mesh_per)
        cent_mod = np.mod(cent_per, 1.0)

        # (a) Particles directly on the x = 0 periodic wrap seam using smooth torus loss
        p_seam = torch.as_tensor(cent_mod[:12], dtype=torch.float64)
        dp_seam = torch.randn(p_seam.shape, generator=gen, dtype=torch.float64)
        w_sin = torch.randn(p_seam.shape, generator=gen, dtype=torch.float64)
        w_cos = torch.randn(p_seam.shape, generator=gen, dtype=torch.float64)

        def torus_loss(p: torch.Tensor) -> torch.Tensor:
            p_adv = ecf.advect_particles_rk4(
                mesh_per, U_per, p, dt=0.005, interpolation="barycentric"
            )
            angles = 2.0 * np.pi * p_adv
            return torch.sum(torch.sin(angles) * w_sin + torch.cos(angles) * w_cos)

        _, _, err_seam = directional_fd_check(torus_loss, p_seam, dp_seam)
        self.assertLess(err_seam, 1e-8)

        # (b) Interior periodic particles away from the [0, 1) wrap cut
        per_interior = np.all((cent_mod > 0.1) & (cent_mod < 0.9), axis=1)
        p_per = torch.as_tensor(cent_mod[per_interior][:12], dtype=torch.float64)
        dp_per = torch.randn(p_per.shape, generator=gen, dtype=torch.float64)
        w_per = torch.randn(p_per.shape, generator=gen, dtype=torch.float64)

        def interior_per_loss(p: torch.Tensor) -> torch.Tensor:
            p_adv = ecf.advect_particles_rk4(
                mesh_per, U_per, p, dt=0.005, interpolation="barycentric"
            )
            return torch.sum(p_adv * w_per)

        _, _, err_per = directional_fd_check(interior_per_loss, p_per, dp_per)
        self.assertLess(err_per, 1e-8)

    def test_inverse_control_optimization_and_dtype_device_interop(self):
        """Optimize initial fluxes and body_force through inviscid midpoint rollouts."""
        domain_len = 2.0 * np.pi
        bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))
        mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)
        ops = ecf.build_dec_operators_3d(mesh)
        cache = ecf.SaddlePointSolverCache3D(ops)
        integ = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.0, tol=1e-11, solver_cache=cache)

        F_gt = ecf.project_velocity_to_fluxes(
            ops, make_taylor_green_fn(domain_len), make_div_free=True, solver_cache=cache
        )
        with torch.no_grad():
            F_cur = F_gt.clone()
            for _ in range(4):
                F_cur = integ.step(F_cur, 0.15).F
            U_target = ecf.reconstruct_tet_velocities(mesh, F_cur)

        # 1. Optimize initial fluxes F_param while verifying exact KE conservation
        gen = torch.Generator().manual_seed(707)
        noise = 0.05 * torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64)
        F_param = (0.3 * F_gt + noise).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([F_param], lr=0.08)

        init_loss = 0.0
        final_loss = 0.0
        for it in range(45):
            opt.zero_grad()
            F_0 = ecf.project_div_free_3d(ops, F_param, solver_cache=cache)
            E_0 = float(ecf.evaluate_kinetic_energy(ops, F_0).item())
            F_roll = F_0
            for _ in range(4):
                res = integ.step(F_roll, 0.15)
                F_roll = res.F
                rel_e_err = abs(float(res.energy.item()) - E_0) / max(E_0, 1e-12)
                self.assertLess(rel_e_err, 1e-10)

            U_pred = ecf.reconstruct_tet_velocities(mesh, F_roll)
            loss = torch.mean((U_pred - U_target) ** 2)
            loss.backward()
            opt.step()

            loss_val = float(loss.item())
            if it == 0:
                init_loss = loss_val
            final_loss = loss_val

        self.assertLess(final_loss, 0.01 * init_loss)

        # 2. Optimize a constant body_force driving flow from rest to U_target
        bf_param = torch.zeros(mesh.n_faces, dtype=torch.float64, requires_grad=True)
        opt_bf = torch.optim.Adam([bf_param], lr=0.15)
        F_rest = torch.zeros(mesh.n_faces, dtype=torch.float64)

        init_bf_loss = 0.0
        final_bf_loss = 0.0
        for it in range(35):
            opt_bf.zero_grad()
            F_roll = F_rest
            for _ in range(3):
                F_roll = integ.step(F_roll, 0.15, body_force=bf_param).F
            U_pred = ecf.reconstruct_tet_velocities(mesh, F_roll)
            loss_bf = torch.mean((U_pred - U_target) ** 2)
            loss_bf.backward()
            opt_bf.step()

            val_bf = float(loss_bf.item())
            if it == 0:
                init_bf_loss = val_bf
            final_bf_loss = val_bf

        self.assertLess(final_bf_loss, 0.01 * init_bf_loss)

        # 3. Verify float32 (and CUDA if available) tensor interoperability
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for dev in devices:
            F_f32 = F_gt.to(device=dev, dtype=torch.float32).detach().requires_grad_(True)
            bf_f32 = torch.zeros(mesh.n_faces, device=dev, dtype=torch.float32, requires_grad=True)
            res_f32 = integ.step(F_f32, 0.1, body_force=bf_f32)
            self.assertEqual(res_f32.F.dtype, torch.float32)
            self.assertEqual(res_f32.F.device.type, dev.type)
            res_f32.energy.backward()
            self.assertIsNotNone(F_f32.grad)
            self.assertIsNotNone(bf_f32.grad)
            self.assertEqual(F_f32.grad.dtype, torch.float32)
            self.assertEqual(F_f32.grad.device.type, dev.type)
            self.assertTrue(torch.isfinite(F_f32.grad).all())
            self.assertTrue(torch.isfinite(bf_f32.grad).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
