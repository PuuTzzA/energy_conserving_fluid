"""Unit tests for physical conservation, reversibility, viscosity, solvers, and BCs."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from _helpers import (
    box_swirl_3d,
    make_perturbed_delaunay_points,
    make_taylor_green_fn,
)
import energy_conserving_fluid as ecf


class TestIntegratorsPhysics(unittest.TestCase):
    """Verify paper properties: exact energy, time reversibility, viscosity, tiers & BCs."""

    def test_inviscid_energy_conservation_and_time_reversibility(self):
        domain_len = 2.0 * np.pi
        bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))
        mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)
        ops = ecf.build_dec_operators_3d(mesh)
        cache = ecf.SaddlePointSolverCache3D(ops)

        F0 = ecf.project_velocity_to_fluxes(
            ops, make_taylor_green_fn(domain_len), make_div_free=True, solver_cache=cache
        )
        E0 = float(ecf.evaluate_kinetic_energy(ops, F0).item())
        h = 0.2
        n_steps = 15

        # 1. Implicit Midpoint: exact energy preservation + exact time reversibility
        mid = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.0, tol=1e-12, solver_cache=cache)
        F = F0.clone()
        for _ in range(n_steps):
            res = mid.step(F, h)
            F = res.F
            self.assertLess(abs(float(res.energy.item()) - E0) / E0, 1e-11)
            self.assertLess(res.div_inf, 1e-11)

        F_rev = -F.clone()
        for _ in range(n_steps):
            F_rev = mid.step(F_rev, h).F
        rev_err = float(torch.max(torch.abs(-F_rev - F0)).item()) / float(
            torch.max(torch.abs(F0)).item()
        )
        self.assertLess(rev_err, 1e-10)

        # 2. Variational Trapezoidal: symplectic bounded energy + exact time reversibility
        var = ecf.VariationalTrapezoidalIntegrator3D(ops, nu=0.0, tol=1e-12, solver_cache=cache)
        F = F0.clone()
        for _ in range(n_steps):
            res = var.step(F, h)
            F = res.F
            self.assertLess(abs(float(res.energy.item()) - E0) / E0, 1e-2)
            self.assertLess(res.div_inf, 1e-11)

        F_rev = -F.clone()
        for _ in range(n_steps):
            F_rev = var.step(F_rev, h).F
        rev_err_var = float(torch.max(torch.abs(-F_rev - F0)).item()) / float(
            torch.max(torch.abs(F0)).item()
        )
        self.assertLess(rev_err_var, 1e-10)

        # 3. Hybrid Linear: single linear solve per step + exact energy preservation
        hyb = ecf.HybridLinearIntegrator3D(ops, nu=0.0, solver_cache=cache)
        F = F0.clone()
        for _ in range(n_steps):
            res = hyb.step(F, h)
            F = res.F
            self.assertEqual(res.newton_iters, 1)
            self.assertLess(abs(float(res.energy.item()) - E0) / E0, 1e-11)
            self.assertLess(res.div_inf, 1e-11)

    def test_solver_tiers_lru_cache_and_viscous_dt_independence(self):
        domain_len = 2.0 * np.pi
        bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))
        mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)
        ops = ecf.build_dec_operators_3d(mesh)
        cache = ecf.SaddlePointSolverCache3D(ops, max_cache_size=4)

        F0 = ecf.project_velocity_to_fluxes(
            ops, make_taylor_green_fn(domain_len), make_div_free=True, solver_cache=cache
        )
        E0 = float(ecf.evaluate_kinetic_energy(ops, F0).item())

        # Tier equivalence: const_A, diag_A, and full_newton reach the same root
        r_const = ecf.ImplicitMidpointIntegrator3D(
            ops, nu=0.05, tol=1e-12, solver_mode="const_A", solver_cache=cache
        ).step(F0, 0.15)
        r_diag = ecf.ImplicitMidpointIntegrator3D(
            ops, nu=0.05, tol=1e-12, solver_mode="diag_A", solver_cache=cache
        ).step(F0, 0.15)
        r_full = ecf.ImplicitMidpointIntegrator3D(
            ops, nu=0.05, tol=1e-12, solver_mode="full_newton", solver_cache=cache
        ).step(F0, 0.15)
        self.assertLess(float(torch.max(torch.abs(r_const.F - r_full.F)).item()), 1e-10)
        self.assertLess(float(torch.max(torch.abs(r_diag.F - r_full.F)).item()), 1e-10)

        # High viscosity (visc_num >> 1 triggers full_newton automatically)
        r_high = ecf.ImplicitMidpointIntegrator3D(
            ops, nu=5.0, tol=1e-11, solver_mode="auto", solver_cache=cache
        ).step(F0, 0.5)
        self.assertLess(float(r_high.energy.item()), E0)
        self.assertLess(r_high.div_inf, 1e-11)

        # Bounded LRU solver cache caps entries across varying step sizes
        integ_cache = ecf.ImplicitMidpointIntegrator3D(
            ops, nu=0.05, tol=1e-10, solver_cache=cache
        )
        for i in range(10):
            integ_cache.step(F0, 0.05 + 0.01 * i)
        self.assertLessEqual(len(cache._const_cache), 4)

        # Viscous energy decay & dt-independence: h = 0.2 (5 steps) vs h = 0.1 (10 steps)
        integ_v = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.1, tol=1e-11, solver_cache=cache)
        F_coarse = F0.clone()
        for _ in range(5):
            e_prev = float(ecf.evaluate_kinetic_energy(ops, F_coarse).item())
            res = integ_v.step(F_coarse, 0.2)
            self.assertLess(float(res.energy.item()), e_prev)
            F_coarse = res.F

        F_fine = F0.clone()
        for _ in range(10):
            F_fine = integ_v.step(F_fine, 0.1).F

        E_coarse = float(ecf.evaluate_kinetic_energy(ops, F_coarse).item())
        E_fine = float(ecf.evaluate_kinetic_energy(ops, F_fine).item())
        self.assertLess(abs(E_coarse - E_fine) / E0, 5e-3)

    def test_boundary_conditions_adaptive_cfl_and_delaunay_conservation(self):
        # 1. Closed box: free-slip, partial-slip, no-slip all conserve energy at nu = 0
        box = ecf.make_bcc_tet_mesh(3, 3, 3, periodic=False)
        for slip in (0.0, 0.5, 1.0):
            ops = ecf.build_dec_operators_3d(box, ecf.BoundarySpec3D(slip_factor=slip))
            cache = ecf.SaddlePointSolverCache3D(ops)
            F0 = ecf.project_velocity_to_fluxes(ops, box_swirl_3d, make_div_free=True, solver_cache=cache)
            E0 = float(ecf.evaluate_kinetic_energy(ops, F0).item())
            integ = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.0, tol=1e-11, solver_cache=cache)

            F = F0.clone()
            for _ in range(5):
                dt = ecf.adaptive_cfl_dt_3d(ops, F, cfl=0.5, dt_max=0.05)
                res = integ.step(F, dt)
                F = res.F
                self.assertLess(abs(float(res.energy.item()) - E0) / E0, 1e-10)
                self.assertLess(res.div_inf, 1e-10)

        # 2. Open Bernoulli pressure BC: P_in = 1 at x_min, P_out = 0 at x_max drives +x flow
        bf = np.nonzero(box.is_boundary_face)[0]
        x_fc = box.face_circumcenters[bf, 0]
        inlet = bf[x_fc < 0.08]
        outlet = bf[x_fc > 0.92]
        open_f = np.concatenate([inlet, outlet])
        open_p = np.concatenate([np.ones(len(inlet)), np.zeros(len(outlet))])

        ops_open = ecf.build_dec_operators_3d(
            box,
            ecf.BoundarySpec3D(
                slip_factor=0.0, open_pressure_faces=open_f, open_pressure_values=open_p
            ),
        )
        F_zero = torch.zeros(box.n_faces, dtype=torch.float64)
        res_open = ecf.ImplicitMidpointIntegrator3D(ops_open, nu=0.0, tol=1e-11).step(F_zero, 0.05)
        U_rec = ecf.reconstruct_tet_velocities(box, res_open.F).numpy()
        self.assertGreater(float(np.mean(U_rec[:, 0])), 0.02)
        self.assertLess(res_open.div_inf, 1e-11)

        # 3. General Delaunay tetrahedral mesh with local barycentric fallback
        pts, simplices = make_perturbed_delaunay_points(seed=7)
        del_mesh = ecf.from_tets(pts, simplices, fallback_barycentric=True)
        ops_del = ecf.build_dec_operators_3d(del_mesh, ecf.BoundarySpec3D(slip_factor=0.0))
        self.assertEqual((ops_del.d2 @ ops_del.d1).nnz, 0)

        F0_d = ecf.project_velocity_to_fluxes(ops_del, box_swirl_3d, make_div_free=True)
        E0_d = float(ecf.evaluate_kinetic_energy(ops_del, F0_d).item())
        res_d = ecf.ImplicitMidpointIntegrator3D(ops_del, nu=0.0, tol=1e-11).step(F0_d, 0.05)
        self.assertLess(abs(float(res_d.energy.item()) - E0_d) / E0_d, 1e-10)
        self.assertLess(res_d.div_inf, 1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
