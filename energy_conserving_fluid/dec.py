"""3D Discrete Exterior Calculus (DEC) Operators and Boundary Conditions.

Implements the sparse operators from Mullen et al. (2009), Sections 2.3, 3.5 & 3.6:
- Divergence: d2 (N_tets x N_faces), outward flux per tet.
- Curl: omega = diag(edge_vort_scale) @ d1^T @ (*2 F), dual-face circulation per edge.
- Diagonal Hodge stars:
    *1 = diag(|s_e| / |e|)      (N_edges)
    *2 = diag(|h_ij| / |f_ij|)  (N_faces)
- Positive semi-definite viscous operator (correcting the bracket sign typo in Eq. 7):
    L_visc = d1 @ diag(*1^{-1}) @ curl_op,
  satisfying F^T *2 L_visc F = sum_e (beta_e / *1_e) (d1^T *2 F)_e^2 >= 0.
- Boundary conditions (Sec. 3.6):
    Normal: no-transfer (F_b = 0), prescribed influx/outflux (F_b = g_b), open pressure (P_ext).
    Tangential: free-slip (beta = 0), no-slip (beta = 1), partial-slip (0 < beta < 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .mesh import SimplicialMesh3D
from .tensor_utils import TorchDECCache


@dataclass
class BoundarySpec3D:
    """Specification of normal and tangential boundary conditions on a 3D mesh."""

    # Tangential slip factor per solid-wall boundary edge (Section 3.6):
    #   0.0 = free-slip (omega_b = 0)
    #   1.0 = no-slip (omega_b = sum of interior dual circulations)
    #   in (0, 1) = partial slip
    slip_factor: float = 0.0
    # Tangential vorticity scaling on boundary edges touching ONLY open_pressure_faces
    # (0.0 = stress-free open boundary, preventing artificial wall shear on outlets).
    open_edge_slip_factor: float = 0.0
    edge_slip_factors: Optional[np.ndarray] = None

    # Normal BCs on boundary faces:
    # By default all boundary faces are no-transfer (prescribed_flux = 0).
    # Faces listed in open_pressure_faces are free flux unknowns driven by P_ext.
    prescribed_flux_faces: Optional[np.ndarray] = None
    prescribed_flux_values: Optional[np.ndarray] = None
    open_pressure_faces: Optional[np.ndarray] = None
    open_pressure_values: Optional[np.ndarray] = None


@dataclass
class DECOperators3D:
    """Preassembled sparse 3D DEC operators and free/fixed DOF partition."""

    mesh: SimplicialMesh3D
    bc: BoundarySpec3D

    # Full-mesh discrete exterior derivatives and diagonal Hodge stars
    d1: sp.csc_matrix               # (N_f, N_e) primal face-edge incidence
    d1_T: sp.csc_matrix             # (N_e, N_f) transpose
    d2: sp.csc_matrix               # (N_t, N_f) primal tet-face outward divergence
    d2_T: sp.csc_matrix             # (N_f, N_t) transpose
    star1: np.ndarray               # (N_e,) |s_e| / |e|
    star1_inv: np.ndarray           # (N_e,) |e| / |s_e|
    star2: np.ndarray               # (N_f,) |h_ij| / |f_ij|
    star2_inv: np.ndarray           # (N_f,) |f_ij| / |h_ij|

    # Vorticity and PSD viscous operators
    edge_vort_scale: np.ndarray     # (N_e,) 1.0 interior, beta in [0, 1] boundary
    curl_op: sp.csc_matrix          # (N_e, N_f) = diag(edge_vort_scale) @ d1^T @ diag(*2)
    L_visc: sp.csc_matrix           # (N_f, N_f) = d1 @ diag(*1^{-1}) @ curl_op
    L_visc_diag: np.ndarray         # (N_f,) diagonal of L_visc
    L_visc_free: sp.csc_matrix      # (N_free, N_free) free-DOF slice of L_visc

    # Free vs. prescribed flux DOF partition
    free_faces: np.ndarray          # (N_free,) int32
    fixed_faces: np.ndarray         # (N_fixed,) int32
    fixed_flux_values: np.ndarray   # (N_fixed,) float64
    is_free_face: np.ndarray        # (N_f,) bool

    # Open pressure boundary RHS term on full flux vector
    open_pressure_rhs: np.ndarray   # (N_f,) float64
    has_open_pressure: bool

    # Reduced operators on free flux DOFs and (possibly gauge-pinned) pressure DOFs
    d2_free: sp.csc_matrix          # (N_p_free, N_free)
    d2_free_T: sp.csc_matrix        # (N_free, N_p_free)
    div_fixed_rhs: np.ndarray       # (N_t,) divergence contribution d2[:, fixed] @ fixed_vals
    pin_pressure_tet: Optional[int] # 0 if closed/periodic, else None
    free_pressure_tets: np.ndarray  # (N_p_free,) int32

    # Lazy internal cache for PyTorch tensor views
    _torch_cache: Dict[Tuple[torch.device, torch.dtype], TorchDECCache] = field(
        default_factory=dict, init=False, repr=False
    )


def build_dec_operators_3d(
    mesh: SimplicialMesh3D,
    bc: Optional[BoundarySpec3D] = None,
) -> DECOperators3D:
    """Assemble sparse 3D DEC matrices, Hodge stars, viscous operator, and BC partition."""
    if bc is None:
        bc = BoundarySpec3D(slip_factor=0.0)

    n_edges = mesh.n_edges
    n_faces = mesh.n_faces
    n_tets = mesh.n_tets

    # 1. Primal incidence matrix d1: (N_f, N_e)
    rows_d1 = np.repeat(np.arange(n_faces, dtype=np.int32), 3)
    cols_d1 = mesh.face_edges.ravel()
    vals_d1 = mesh.face_edge_signs.ravel().astype(np.float64)
    d1 = sp.csc_matrix((vals_d1, (rows_d1, cols_d1)), shape=(n_faces, n_edges))
    d1_T = d1.T.tocsc()

    # 2. Primal outward divergence matrix d2: (N_t, N_f)
    rows_d2 = np.repeat(np.arange(n_tets, dtype=np.int32), 4)
    cols_d2 = mesh.tet_faces.ravel()
    vals_d2 = mesh.tet_face_signs.ravel().astype(np.float64)
    d2 = sp.csc_matrix((vals_d2, (rows_d2, cols_d2)), shape=(n_tets, n_faces))
    d2_T = d2.T.tocsc()

    # 3. Diagonal Hodge stars (Section 2.3)
    star1 = mesh.dual_face_areas / mesh.edge_lengths
    star1_inv = 1.0 / star1
    star2 = mesh.dual_edge_lengths / mesh.face_areas
    star2_inv = 1.0 / star2

    # 4. Normal boundary conditions: partition fixed-flux vs. open-pressure boundary faces
    is_fixed = mesh.is_boundary_face.copy()
    fixed_vals_full = np.zeros(n_faces, dtype=np.float64)

    open_faces = np.array([], dtype=np.int32)
    open_vals = np.array([], dtype=np.float64)
    is_open_face = np.zeros(n_faces, dtype=bool)

    if bc.open_pressure_faces is not None and len(bc.open_pressure_faces) > 0:
        open_faces = np.asarray(bc.open_pressure_faces, dtype=np.int32)
        if not np.all(mesh.is_boundary_face[open_faces]):
            raise ValueError("open_pressure_faces must all be boundary faces.")
        if bc.open_pressure_values is None:
            open_vals = np.zeros(len(open_faces), dtype=np.float64)
        else:
            open_vals = np.asarray(bc.open_pressure_values, dtype=np.float64)
        is_open_face[open_faces] = True
        is_fixed[open_faces] = False

    if bc.prescribed_flux_faces is not None and len(bc.prescribed_flux_faces) > 0:
        pf = np.asarray(bc.prescribed_flux_faces, dtype=np.int32)
        pv = np.asarray(bc.prescribed_flux_values, dtype=np.float64)
        is_fixed[pf] = True
        is_open_face[pf] = False
        fixed_vals_full[pf] = pv

    # 5. Tangential boundary conditions via boundary edge vorticity scaling (Section 3.6)
    if bc.edge_slip_factors is not None:
        edge_vort_scale = np.asarray(bc.edge_slip_factors, dtype=np.float64).copy()
        edge_vort_scale[~mesh.is_boundary_edge] = 1.0
    else:
        edge_vort_scale = np.ones(n_edges, dtype=np.float64)
        is_wall_face = mesh.is_boundary_face & (~is_open_face)
        is_wall_edge = np.zeros(n_edges, dtype=bool)
        if np.any(is_wall_face):
            is_wall_edge[mesh.face_edges[is_wall_face].ravel()] = True
        is_open_only_edge = mesh.is_boundary_edge & (~is_wall_edge)
        edge_vort_scale[is_wall_edge] = float(bc.slip_factor)
        edge_vort_scale[is_open_only_edge] = float(bc.open_edge_slip_factor)

    curl_op = (sp.diags(edge_vort_scale) @ d1_T @ sp.diags(star2)).tocsc()

    # 6. Positive semi-definite viscous operator (Erratum 2 correction from Eq. 7):
    #   L_visc = d1 @ diag(*1^{-1}) @ curl_op
    # Symmetric PSD in the *2 inner product and linear in partial-slip factor beta >= 0.
    L_visc = (d1 @ sp.diags(star1_inv) @ curl_op).tocsc()
    L_visc_diag = L_visc.diagonal().astype(np.float64)

    # 7. Free vs. fixed flux DOF partition and global compatibility check
    is_free_face = ~is_fixed
    free_faces = np.nonzero(is_free_face)[0].astype(np.int32)
    fixed_faces = np.nonzero(is_fixed)[0].astype(np.int32)
    fixed_flux_values = fixed_vals_full[fixed_faces]

    L_visc_free = L_visc[free_faces, :][:, free_faces].tocsc()

    has_open_pressure = len(open_faces) > 0
    div_fixed_rhs = np.zeros(n_tets, dtype=np.float64)
    if len(fixed_faces) > 0:
        div_fixed_rhs = np.asarray(d2[:, fixed_faces] @ fixed_flux_values).ravel()
        if not has_open_pressure:
            net_flux = float(np.sum(div_fixed_rhs))
            if abs(net_flux) > 1e-10:
                raise ValueError(
                    f"Prescribed boundary fluxes are not divergence-compatible "
                    f"(net outward flux = {net_flux:.3e}, must be 0 when no open pressure BC)."
                )

    # 8. Open pressure boundary RHS contribution to momentum residual R_F:
    # With internal Lagrange multiplier P_mult = -P_bernoulli (Erratum 1 sign convention),
    # an interior face oriented T_i -> T_j has (+*2^{-1} d2^T P_mult)_f = *2^{-1}(P_Bern_j - P_Bern_i).
    # On an open boundary face f_b incident only to T_i with outward sign s_i = (d2)_{i, f_b},
    # external Bernoulli pressure P_ext contributes +*2^{-1}[f_b] * s_i * P_ext to R_F[f_b].
    open_pressure_rhs = np.zeros(n_faces, dtype=np.float64)
    if has_open_pressure:
        for f_b, p_ext in zip(open_faces, open_vals):
            tet_i = mesh.face_tets[f_b, 0]
            local_slot = int(np.nonzero(mesh.tet_faces[tet_i] == f_b)[0][0])
            outward_sign = float(mesh.tet_face_signs[tet_i, local_slot])
            open_pressure_rhs[f_b] = star2_inv[f_b] * outward_sign * p_ext

    # 9. Pressure gauge pinning when all boundaries are flux-prescribed (or periodic)
    if has_open_pressure:
        pin_pressure_tet = None
        free_pressure_tets = np.arange(n_tets, dtype=np.int32)
    else:
        pin_pressure_tet = 0
        free_pressure_tets = np.arange(1, n_tets, dtype=np.int32)

    d2_free = d2[free_pressure_tets, :][:, free_faces].tocsc()
    d2_free_T = d2_free.T.tocsc()

    return DECOperators3D(
        mesh=mesh,
        bc=bc,
        d1=d1,
        d1_T=d1_T,
        d2=d2,
        d2_T=d2_T,
        star1=star1,
        star1_inv=star1_inv,
        star2=star2,
        star2_inv=star2_inv,
        edge_vort_scale=edge_vort_scale,
        curl_op=curl_op,
        L_visc=L_visc,
        L_visc_diag=L_visc_diag,
        L_visc_free=L_visc_free,
        free_faces=free_faces,
        fixed_faces=fixed_faces,
        fixed_flux_values=fixed_flux_values,
        is_free_face=is_free_face,
        open_pressure_rhs=open_pressure_rhs,
        has_open_pressure=has_open_pressure,
        d2_free=d2_free,
        d2_free_T=d2_free_T,
        div_fixed_rhs=div_fixed_rhs,
        pin_pressure_tet=pin_pressure_tet,
        free_pressure_tets=free_pressure_tets,
    )


def get_torch_dec_cache(
    ops: DECOperators3D,
    device: torch.device,
    dtype: torch.dtype,
) -> TorchDECCache:
    """Return cached PyTorch tensor views of DEC operator arrays for `(device, dtype)`."""
    key = (device, dtype)
    cached = ops._torch_cache.get(key)
    if cached is not None:
        return cached

    mesh = ops.mesh
    entry = TorchDECCache(
        star1_inv=torch.as_tensor(ops.star1_inv, dtype=dtype, device=device),
        star2=torch.as_tensor(ops.star2, dtype=dtype, device=device),
        star2_inv=torch.as_tensor(ops.star2_inv, dtype=dtype, device=device),
        edge_vort_scale=torch.as_tensor(ops.edge_vort_scale, dtype=dtype, device=device),
        face_edges=torch.as_tensor(mesh.face_edges, dtype=torch.long, device=device),
        face_edge_signs=torch.as_tensor(mesh.face_edge_signs, dtype=dtype, device=device),
        tet_faces=torch.as_tensor(mesh.tet_faces, dtype=torch.long, device=device),
        tet_face_signs=torch.as_tensor(mesh.tet_face_signs, dtype=dtype, device=device),
        adv_edge=torch.as_tensor(mesh.adv_edge, dtype=torch.long, device=device),
        adv_fa=torch.as_tensor(mesh.adv_fa, dtype=torch.long, device=device),
        adv_fb=torch.as_tensor(mesh.adv_fb, dtype=torch.long, device=device),
        adv_sa=torch.as_tensor(mesh.adv_sa, dtype=dtype, device=device),
        adv_sb=torch.as_tensor(mesh.adv_sb, dtype=dtype, device=device),
        adv_weight=torch.as_tensor(mesh.adv_weight, dtype=dtype, device=device),
        fixed_faces=torch.as_tensor(ops.fixed_faces, dtype=torch.long, device=device),
        fixed_flux_values=torch.as_tensor(ops.fixed_flux_values, dtype=dtype, device=device),
    )
    ops._torch_cache[key] = entry
    return entry
