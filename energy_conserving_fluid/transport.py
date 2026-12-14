"""Differentiable Velocity Reconstruction, Flux Projection, and Particle Advection.

Implements the field-conversion and passive-transport utilities on 3D simplicial
tetrahedral meshes (Mullen et al. 2009, Sec. 3.2 & Sec. 4):
- `reconstruct_tet_velocities`: exact linear map from face fluxes F to piecewise-
  constant velocity vectors U_i per tet T_i.
- `project_velocity_to_fluxes` & `body_force_to_fluxes`: differentiable face
  integrals int_f (v . n) dA with optional exact divergence-free projection.
- `locate_tets_barycentric`: exact k-NN + barycentric point-in-tet lookup.
- `advect_particles_rk4`: differentiable RK4 passive particle advection supporting
  both piecewise-constant per-tet velocities (`interpolation="constant"`) and
  smooth C^0 P1 volume-weighted barycentric interpolation (`interpolation="barycentric"`).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree
import torch

from .dec import DECOperators3D, get_torch_dec_cache
from .mesh import (
    SimplicialMesh3D,
    get_barycentric_lookup_cache,
    get_torch_mesh_cache,
)
from .solvers import SaddlePointSolverCache3D, project_div_free_3d
from .tensor_utils import (
    ArrayLike,
    ScalarLike,
    ensure_float_tensor,
    ensure_scalar_tensor,
    to_numpy_f64,
)


def reconstruct_tet_velocities(
    mesh: SimplicialMesh3D,
    fluxes: ArrayLike,
) -> torch.Tensor:
    """Reconstruct piecewise-constant velocity vector U_i per tet T_i from face fluxes F.

    For divergence-free fluxes (d2 F = 0), there is a unique constant velocity vector
    per tet whose normal flux across all 4 faces equals F_f (Paper Sec. 3.2).
    Uses the precomputed exact (N_t, 3, 4) least-squares matrix R_t so both forward
    and backward passes are pure differentiable PyTorch tensor operations.
    """
    F_t = ensure_float_tensor(fluxes)
    mc = get_torch_mesh_cache(mesh, F_t.device, F_t.dtype)

    tet_face_fluxes = F_t[mc.tet_faces]  # (N_t, 4)
    velocities = torch.matmul(mc.vel_recon_matrix, tet_face_fluxes.unsqueeze(-1))
    return velocities.squeeze(-1)


def project_velocity_to_fluxes(
    ops: DECOperators3D,
    vel_or_fn: Union[ArrayLike, Callable[[torch.Tensor], ArrayLike]],
    make_div_free: bool = True,
    solver_cache: Optional[SaddlePointSolverCache3D] = None,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Project a velocity field onto discrete face fluxes F_f = (u_f . n_f) |f|.

    `vel_or_fn` may be either:
    - a pre-evaluated `(N_f, 3)` tensor/array of velocities at `mesh.face_circumcenters`,
    - or a callable `vel_fn(points)` evaluated on `mesh.face_circumcenters` (if the
      callable uses PyTorch ops on differentiable parameters, gradients flow through).
    """
    mesh = ops.mesh
    if callable(vel_or_fn):
        sample_pts = torch.as_tensor(
            mesh.face_circumcenters, dtype=dtype, device=device
        )
        u_faces_raw = vel_or_fn(sample_pts)
        u_faces = ensure_float_tensor(u_faces_raw, dtype=dtype, device=device)
    else:
        u_faces = ensure_float_tensor(vel_or_fn, dtype=None, device=device)

    mc = get_torch_mesh_cache(mesh, u_faces.device, u_faces.dtype)
    tc = get_torch_dec_cache(ops, u_faces.device, u_faces.dtype)

    fluxes = torch.sum(u_faces * mc.face_normals, dim=1) * mc.face_areas

    # Enforce prescribed normal boundary fluxes out-of-place (autograd-safe)
    if len(ops.fixed_faces) > 0:
        fluxes = fluxes.clone()
        fluxes[tc.fixed_faces] = tc.fixed_flux_values

    if make_div_free:
        fluxes = project_div_free_3d(ops, fluxes, solver_cache=solver_cache)

    return fluxes


def body_force_to_fluxes(
    mesh: SimplicialMesh3D,
    force_or_fn: Union[ArrayLike, Callable[[torch.Tensor], ArrayLike]],
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Integrate a body force field f(x) over each face: int_{f_ij} (f . n) dA."""
    if callable(force_or_fn):
        sample_pts = torch.as_tensor(
            mesh.face_circumcenters, dtype=dtype, device=device
        )
        f_faces_raw = force_or_fn(sample_pts)
        f_faces = ensure_float_tensor(f_faces_raw, dtype=dtype, device=device)
    else:
        f_faces = ensure_float_tensor(force_or_fn, dtype=None, device=device)

    mc = get_torch_mesh_cache(mesh, f_faces.device, f_faces.dtype)
    return torch.sum(f_faces * mc.face_normals, dim=1) * mc.face_areas


def locate_tets_barycentric(
    mesh: SimplicialMesh3D,
    positions: ArrayLike,
    kdtree: Optional[cKDTree] = None,
    k_candidates: int = 12,
) -> np.ndarray:
    """Locate the containing tetrahedron for each 3D point via k-NN + barycentric check."""
    p0, centroids, inv_M = get_barycentric_lookup_cache(mesh)
    period = mesh.periodic_box

    if kdtree is None:
        if period is not None:
            kdtree = cKDTree(np.mod(centroids, period), boxsize=period)
        else:
            kdtree = cKDTree(centroids)

    if isinstance(positions, torch.Tensor):
        query_pts = to_numpy_f64(positions)
    else:
        query_pts = np.asarray(positions, dtype=np.float64)

    if period is not None:
        query_pts = np.mod(query_pts, period)

    k = min(int(k_candidates), mesh.n_tets)
    _, candidates = kdtree.query(query_pts, k=k)
    if k == 1:
        return np.asarray(candidates, dtype=np.int32)

    def pick_best_containing_tet(
        pts: np.ndarray,
        cand_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        diff = pts[:, None, :] - p0[cand_ids]
        if period is not None:
            diff = diff - period[None, None, :] * np.round(diff / period[None, None, :])

        # Solve barycentric coordinates lam123 = inv_M @ (q - p0)
        lam123 = np.matmul(inv_M[cand_ids], diff[..., None]).squeeze(-1)
        lam0 = 1.0 - np.sum(lam123, axis=2)
        min_bary = np.minimum(lam0, np.min(lam123, axis=2))

        best_slot = np.argmax(min_bary, axis=1)
        row_ids = np.arange(pts.shape[0])
        best_val = min_bary[row_ids, best_slot]
        best_tet = cand_ids[row_ids, best_slot].astype(np.int32)
        return best_tet, best_val

    found_tets, best_vals = pick_best_containing_tet(query_pts, candidates)

    # Rare fallback for points inside elongated slivers whose centroid fell outside top-k
    missed = np.nonzero(best_vals < -1e-10)[0]
    if len(missed) > 0 and k < mesh.n_tets:
        k_wide = min(max(64, 4 * k), mesh.n_tets)
        _, wide_candidates = kdtree.query(query_pts[missed], k=k_wide)
        if wide_candidates.ndim == 1:
            wide_candidates = wide_candidates[:, None]
        recovered_tets, _ = pick_best_containing_tet(query_pts[missed], wide_candidates)
        found_tets[missed] = recovered_tets

    return found_tets


def _compute_vertex_velocities(
    mesh: SimplicialMesh3D,
    tet_velocities: torch.Tensor,
) -> torch.Tensor:
    """Compute volume-weighted C^0 vertex velocities from piecewise-constant tet velocities."""
    mc = get_torch_mesh_cache(mesh, tet_velocities.device, tet_velocities.dtype)
    vertex_vel = torch.zeros(
        (mesh.n_vertices, 3),
        dtype=tet_velocities.dtype,
        device=tet_velocities.device,
    )
    for local_v in range(4):
        vert_ids = mc.tets[:, local_v]
        weights = mc.vertex_tet_weights[:, local_v].unsqueeze(-1)
        vertex_vel = vertex_vel.index_add(0, vert_ids, weights * tet_velocities)
    return vertex_vel


def _wrap_positions_differentiable(
    positions: torch.Tensor,
    periodic_box: Optional[torch.Tensor],
    bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
) -> torch.Tensor:
    """Apply periodic wrapping or box clamping while preserving exact gradients."""
    if periodic_box is not None:
        # Subtract detached integer period shifts so d(wrapped) / d(positions) == I
        period_shifts = periodic_box * torch.floor((positions / periodic_box).detach())
        return positions - period_shifts

    if bounds is not None:
        (x0, x1), (y0, y1), (z0, z1) = bounds
        px = torch.clamp(positions[:, 0], x0, x1)
        py = torch.clamp(positions[:, 1], y0, y1)
        pz = torch.clamp(positions[:, 2], z0, z1)
        return torch.stack([px, py, pz], dim=1)

    return positions


def advect_particles_rk4(
    mesh: SimplicialMesh3D,
    tet_velocities: ArrayLike,
    positions: ArrayLike,
    dt: ScalarLike,
    kdtree: Optional[cKDTree] = None,
    bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None,
    k_candidates: int = 12,
    interpolation: str = "constant",
) -> torch.Tensor:
    """Differentiable RK4 advection of passive 3D marker particles on a tet mesh.

    Parameters
    ----------
    tet_velocities : (N_t, 3) tensor or array
        Reconstructed velocity vector per tetrahedron.
    positions : (M, 3) tensor or array
        Current 3D particle positions.
    dt : float or scalar tensor
        Advection time step size.
    interpolation : {'constant', 'barycentric'}
        - 'constant' (default): piecewise-constant per-tet velocity lookup.
          Differentiable w.r.t. `tet_velocities`, `dt`, and `positions`.
        - 'barycentric': volume-weighted P1 vertex velocity with differentiable
          barycentric interpolation inside each tet, providing smooth spatial
          velocity gradients dU/dx.
    """
    if interpolation not in ("constant", "barycentric"):
        raise ValueError(
            f"Unknown interpolation mode: {interpolation!r} "
            f"(expected 'constant' or 'barycentric')."
        )

    vel_t = ensure_float_tensor(tet_velocities)
    pos_t = ensure_float_tensor(positions, dtype=vel_t.dtype, device=vel_t.device)
    dt_t = ensure_scalar_tensor(dt, reference=vel_t)
    mc = get_torch_mesh_cache(mesh, vel_t.device, vel_t.dtype)

    _, centroids, _ = get_barycentric_lookup_cache(mesh)
    if kdtree is None:
        if mesh.periodic_box is not None:
            kdtree = cKDTree(
                np.mod(centroids, mesh.periodic_box),
                boxsize=mesh.periodic_box,
            )
        else:
            kdtree = cKDTree(centroids)

    vertex_vel = (
        _compute_vertex_velocities(mesh, vel_t)
        if interpolation == "barycentric"
        else None
    )

    def sample_velocity(pts: torch.Tensor) -> torch.Tensor:
        query = _wrap_positions_differentiable(pts, mc.periodic_box, bounds)
        tet_idx_np = locate_tets_barycentric(
            mesh, query, kdtree=kdtree, k_candidates=k_candidates
        )
        tet_idx = torch.as_tensor(tet_idx_np, dtype=torch.long, device=vel_t.device)

        if interpolation == "constant":
            return vel_t[tet_idx]

        # Differentiable P1 barycentric interpolation inside the containing tet
        disp = query - mc.bary_p0[tet_idx]
        if mc.periodic_box is not None:
            shift = mc.periodic_box * torch.round((disp / mc.periodic_box).detach())
            disp = disp - shift

        lam123 = torch.matmul(mc.bary_inv_M[tet_idx], disp.unsqueeze(-1)).squeeze(-1)
        lam0 = 1.0 - torch.sum(lam123, dim=1, keepdim=True)
        bary = torch.cat([lam0, lam123], dim=1)  # (M, 4)

        tet_vert_ids = mc.tets[tet_idx]          # (M, 4)
        corner_vels = vertex_vel[tet_vert_ids]   # (M, 4, 3)
        return torch.sum(bary.unsqueeze(-1) * corner_vels, dim=1)

    k1 = sample_velocity(pos_t)
    k2 = sample_velocity(pos_t + 0.5 * dt_t * k1)
    k3 = sample_velocity(pos_t + 0.5 * dt_t * k2)
    k4 = sample_velocity(pos_t + dt_t * k3)

    new_pos = pos_t + (dt_t / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return _wrap_positions_differentiable(new_pos, mc.periodic_box, bounds)
