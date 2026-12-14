"""Unit tests for 3D simplicial mesh geometry, DEC operators, and explicit gradients."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial import Delaunay
import torch

from _helpers import (
    box_swirl_3d,
    directional_fd_check,
    make_perturbed_delaunay_points,
)
import energy_conserving_fluid as ecf


class TestMeshAndDEC(unittest.TestCase):
    """Verify simplicial mesh construction, DEC identities, BCs, and explicit op gradients."""

    def test_bcc_geometry_carved_obstacle_and_chain_complex(self):
        domain_len = 2.0 * np.pi
        bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))
        mesh_p = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)

        self.assertEqual(mesh_p.n_tets, 12 * 27)
        self.assertEqual(mesh_p.num_barycentric_fallbacks, 0)
        self.assertAlmostEqual(float(np.sum(mesh_p.tet_volumes)), domain_len ** 3, places=10)
        self.assertTrue(np.all(mesh_p.dual_edge_lengths > 0.0))
        self.assertTrue(np.all(mesh_p.dual_face_areas > 0.0))
        self.assertTrue(np.all(mesh_p.adv_quad_area > 0.0))

        ops_p = ecf.build_dec_operators_3d(mesh_p)
        self.assertEqual((ops_p.d2 @ ops_p.d1).nnz, 0)

        # Bounded BCC mesh with a spherical obstacle carved out
        sphere_center = np.array([0.5, 0.5, 0.5])

        def outside_sphere(pts: np.ndarray) -> np.ndarray:
            return np.linalg.norm(pts - sphere_center[None, :], axis=1) > 0.2

        mesh_b = ecf.make_bcc_tet_mesh(4, 4, 4, periodic=False, domain_mask_fn=outside_sphere)
        self.assertEqual(mesh_b.num_barycentric_fallbacks, 0)
        self.assertTrue(np.any(mesh_b.is_boundary_face))
        ops_b = ecf.build_dec_operators_3d(mesh_b)
        self.assertEqual((ops_b.d2 @ ops_b.d1).nnz, 0)

        # Periodic BCC requires at least 3 cells along every axis
        with self.assertRaises(ValueError):
            ecf.make_bcc_tet_mesh(2, 3, 3, periodic=True)

    def test_delaunay_volume_partition_and_barycentric_containment(self):
        rng = np.random.default_rng(101)
        pts = rng.uniform(0.0, 1.0, size=(45, 3))
        del_mesh = ecf.from_tets(pts, Delaunay(pts).simplices, fallback_barycentric=True)

        # Projected dual quad areas must partition exact total domain volume
        total_tet_vol = float(np.sum(del_mesh.tet_volumes))
        quad_partition_vol = float(
            np.sum(del_mesh.adv_quad_area * del_mesh.edge_lengths[del_mesh.adv_edge]) / 3.0
        )
        self.assertLess(abs(quad_partition_vol - total_tet_vol) / total_tet_vol, 1e-12)

        # Exact barycentric point-in-tet location on random interior points
        bary = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=del_mesh.n_tets)
        tet_pts = np.einsum("ti,tij->tj", bary, del_mesh.vertices[del_mesh.tets])
        found = ecf.locate_tets_barycentric(del_mesh, tet_pts)
        accuracy = float(np.mean(found == np.arange(del_mesh.n_tets)))
        self.assertEqual(accuracy, 1.0)

    def test_constant_flow_and_exact_advection_two_thirds_factor(self):
        mesh = ecf.make_bcc_tet_mesh(
            3, 3, 3, bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), periodic=True
        )
        ops = ecf.build_dec_operators_3d(mesh)

        u0 = np.array([0.3, -0.7, 0.5])
        u_faces = torch.as_tensor(np.tile(u0, (mesh.n_faces, 1)), dtype=torch.float64)
        F = ecf.project_velocity_to_fluxes(ops, u_faces, make_div_free=False)

        div_max = float(torch.max(torch.abs(ecf.compute_divergence_3d(ops, F))).item())
        vort_max = float(torch.max(torch.abs(ecf.compute_vorticity_3d(ops, F))).item())
        self.assertLess(div_max, 1e-14)
        self.assertLess(vort_max, 1e-13)

        ke_num = float(ecf.evaluate_kinetic_energy(ops, F).item())
        ke_exact = 0.5 * float(np.dot(u0, u0)) * 1.0
        self.assertAlmostEqual(ke_num, ke_exact, places=12)

        U_rec = ecf.reconstruct_tet_velocities(mesh, F).numpy()
        self.assertLess(float(np.max(np.abs(U_rec - u0[None, :]))), 1e-13)

        # Constant vorticity + constant velocity: verifies the exact 2/3 factor and sign
        omega0 = np.array([0.4, -0.6, 0.9])
        omega_e = torch.as_tensor(
            np.sum(mesh.edge_tangents * omega0[None, :], axis=1) * mesh.dual_face_areas,
            dtype=torch.float64,
        )
        adv_num = ecf.advection_3d(ops, F, omega=omega_e).numpy()
        exact_vec = np.cross(omega0, u0)
        adv_exact = np.sum(mesh.face_normals * exact_vec[None, :], axis=1) * mesh.face_areas

        rel_err = float(np.linalg.norm(adv_num - adv_exact) / np.linalg.norm(adv_exact))
        self.assertLess(rel_err, 1e-12)

    def test_skew_symmetry_and_sparse_advection_jacobians(self):
        rng = np.random.default_rng(42)
        cases = [(True, 0.0), (False, 0.0), (False, 1.0), (False, 0.4)]

        for periodic, slip in cases:
            mesh = ecf.make_bcc_tet_mesh(3, 3, 3, periodic=periodic)
            ops = ecf.build_dec_operators_3d(mesh, ecf.BoundarySpec3D(slip_factor=slip))

            F_np = rng.normal(size=mesh.n_faces)
            if len(ops.fixed_faces) > 0:
                F_np[ops.fixed_faces] = 0.0
            omega_np = rng.normal(size=mesh.n_edges)

            # 1. Exact algebraic skew-symmetry: F^T *2 Adv(F, omega) == 0 for arbitrary F, omega
            adv_np = ecf.advection_3d(ops, F_np, omega=omega_np).numpy()
            inner = float(np.dot(F_np, ops.star2 * adv_np))
            norm_f = float(np.sqrt(np.dot(F_np, ops.star2 * F_np)))
            norm_a = float(np.sqrt(np.dot(adv_np, ops.star2 * adv_np)))
            self.assertLess(abs(inner) / max(norm_f * norm_a, 1e-15), 1e-14)

            # 2. Diagonal Jacobian matches full Jacobian diagonal
            J_full = ecf.advection_full_jacobian_3d(ops, F_np)
            diag_fast = ecf.advection_diag_jacobian_3d(ops, F_np)
            rel_diag = float(
                np.linalg.norm(diag_fast - J_full.diagonal())
                / max(float(np.linalg.norm(diag_fast)), 1e-15)
            )
            self.assertLess(rel_diag, 1e-14)

            # 3. Full Jacobian matches central finite differences
            dF = rng.normal(size=mesh.n_faces)
            eps = 1e-7
            adv_plus = ecf.advection_3d(ops, F_np + eps * dF).numpy()
            adv_minus = ecf.advection_3d(ops, F_np - eps * dF).numpy()
            fd_jvp = (adv_plus - adv_minus) / (2.0 * eps)
            an_jvp = np.asarray(J_full @ dF)
            rel_jvp = float(np.linalg.norm(fd_jvp - an_jvp) / np.linalg.norm(an_jvp))
            self.assertLess(rel_jvp, 1e-7)

    def test_tangential_slip_scaling_and_open_edge_masking(self):
        box = ecf.make_bcc_tet_mesh(3, 3, 3, periodic=False)
        ops_0 = ecf.build_dec_operators_3d(box, ecf.BoundarySpec3D(slip_factor=0.0))
        ops_half = ecf.build_dec_operators_3d(box, ecf.BoundarySpec3D(slip_factor=0.5))
        ops_1 = ecf.build_dec_operators_3d(box, ecf.BoundarySpec3D(slip_factor=1.0))

        F_box = ecf.project_velocity_to_fluxes(ops_1, box_swirl_3d, make_div_free=True)

        def dissipation(ops_cur: ecf.DECOperators3D) -> float:
            star2_t = torch.as_tensor(ops_cur.star2, dtype=torch.float64)
            lap = ecf.viscous_laplacian_3d(ops_cur, F_box)
            return float(torch.sum(F_box * star2_t * lap).item())

        d0 = dissipation(ops_0)
        dh = dissipation(ops_half)
        d1 = dissipation(ops_1)
        self.assertGreater(d1 - d0, 1e-8)
        self.assertAlmostEqual((dh - d0) / (d1 - d0), 0.5, places=10)

        # Open-pressure-only boundary edges should keep open_edge_slip_factor (0.0)
        bf = np.nonzero(box.is_boundary_face)[0]
        fc = box.face_circumcenters[bf]
        open_faces = bf[(fc[:, 0] < 0.08) | (fc[:, 0] > 0.92)]
        ops_open = ecf.build_dec_operators_3d(
            box,
            ecf.BoundarySpec3D(
                slip_factor=1.0,
                open_pressure_faces=open_faces,
                open_pressure_values=np.zeros(len(open_faces)),
            ),
        )
        solid_bf = np.setdiff1d(bf, open_faces)
        solid_edges = np.unique(box.face_edges[solid_bf].ravel())
        open_edges = np.unique(box.face_edges[open_faces].ravel())
        open_only_edges = np.setdiff1d(open_edges, solid_edges)

        self.assertGreater(len(open_only_edges), 0)
        self.assertTrue(np.allclose(ops_open.edge_vort_scale[open_only_edges], 0.0))
        self.assertTrue(np.allclose(ops_open.edge_vort_scale[solid_edges], 1.0))

    def test_explicit_dec_ops_and_nonuniform_projection_gradients(self):
        """Verify gradients on non-uniform Delaunay mesh where *2 varies significantly."""
        pts, simplices = make_perturbed_delaunay_points(seed=19)
        mesh = ecf.from_tets(pts, simplices, fallback_barycentric=True)
        ops = ecf.build_dec_operators_3d(mesh, ecf.BoundarySpec3D(slip_factor=0.6))
        cache = ecf.SaddlePointSolverCache3D(ops)

        star2_ratio = float(np.max(ops.star2) / np.min(ops.star2))
        self.assertGreater(star2_ratio, 1.5)

        gen = torch.Generator().manual_seed(2025)
        F0 = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64) * 0.2
        dF = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64) * 0.2
        omega0 = torch.randn(mesh.n_edges, generator=gen, dtype=torch.float64) * 0.2
        domega = torch.randn(mesh.n_edges, generator=gen, dtype=torch.float64) * 0.2
        w_f = torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64)
        w_e = torch.randn(mesh.n_edges, generator=gen, dtype=torch.float64)
        w_t = torch.randn(mesh.n_tets, generator=gen, dtype=torch.float64)
        w_u = torch.randn((mesh.n_tets, 3), generator=gen, dtype=torch.float64)

        def loss_div(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.compute_divergence_3d(ops, x) * w_t)

        def loss_vort(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.compute_vorticity_3d(ops, x) * w_e)

        def loss_adv_auto(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.advection_3d(ops, x) * w_f)

        def loss_adv_omega(om: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.advection_3d(ops, F0, omega=om) * w_f)

        def loss_visc(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.viscous_laplacian_3d(ops, x) * w_f)

        def loss_ke(x: torch.Tensor) -> torch.Tensor:
            return ecf.evaluate_kinetic_energy(ops, x)

        def loss_recon(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.reconstruct_tet_velocities(mesh, x) * w_u)

        def loss_proj(x: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.project_div_free_3d(ops, x, solver_cache=cache) * w_f)

        checks = [
            ("divergence", loss_div, F0, dF),
            ("vorticity", loss_vort, F0, dF),
            ("advection_auto_omega", loss_adv_auto, F0, dF),
            ("advection_wrt_omega", loss_adv_omega, omega0, domega),
            ("viscous_laplacian", loss_visc, F0, dF),
            ("kinetic_energy", loss_ke, F0, dF),
            ("reconstruct_vel", loss_recon, F0, dF),
            ("project_div_free", loss_proj, F0, dF),
        ]

        for label, fn, x_in, d_in in checks:
            _, _, rel_err = directional_fd_check(fn, x_in, d_in, eps=1e-6)
            self.assertLess(rel_err, 1e-7, f"Gradient mismatch for {label}: rel_err={rel_err}")

        # Differentiable velocity projection and body force face integration
        u_faces = torch.randn((mesh.n_faces, 3), generator=gen, dtype=torch.float64) * 0.2
        du_faces = torch.randn((mesh.n_faces, 3), generator=gen, dtype=torch.float64) * 0.2

        def loss_vel_proj(u: torch.Tensor) -> torch.Tensor:
            projected = ecf.project_velocity_to_fluxes(
                ops, u, make_div_free=True, solver_cache=cache
            )
            return torch.sum(projected * w_f)

        def loss_body_proj(f: torch.Tensor) -> torch.Tensor:
            return torch.sum(ecf.body_force_to_fluxes(mesh, f) * w_f)

        _, _, rel_vel = directional_fd_check(loss_vel_proj, u_faces, du_faces)
        _, _, rel_bf = directional_fd_check(loss_body_proj, u_faces, du_faces)
        self.assertLess(rel_vel, 1e-7)
        self.assertLess(rel_bf, 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
