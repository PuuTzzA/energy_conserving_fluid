"""Differentiable 3D Explicit DEC Operators and Exact Sparse Advection Jacobians.

Implements Mullen et al. (2009), Section 3.2 ("Assembly Per Edge") & Appendix A:
    For each edge e and consecutive faces f_a, f_b around e in tet T_j:
        (*2 Adv)_{f_a} -= s_a * s_b * omega_e * W_{e,j} * F_{f_b}
        (*2 Adv)_{f_b} += s_a * s_b * omega_e * W_{e,j} * F_{f_a}
    where W_{e,j} = (2/3) * |w_{e,j}| / (|s_e| * |T_j|), and Adv = *2^{-1} (*2 Adv).

By construction, F^T *2 Adv(F, omega) == 0 algebraically to machine precision
for ANY flux vector F and ANY vorticity vector omega.

Contains:
- Pure differentiable PyTorch explicit operators (`compute_divergence_3d`,
  `compute_vorticity_3d`, `advection_3d`, `viscous_laplacian_3d`,
  `evaluate_kinetic_energy`).
- Exact CPU float64 NumPy/SciPy sparse operators (`advection_linear_operator_3d`,
  `advection_vorticity_coupling_3d`, `advection_diag_jacobian_3d`,
  `advection_full_jacobian_3d`) used by the Newton solvers and IFT adjoints.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch

from .dec import DECOperators3D, get_torch_dec_cache
from .tensor_utils import ArrayLike, ensure_float_tensor


# ---------------------------------------------------------------------------
# Pure Differentiable PyTorch Explicit DEC Operators
# ---------------------------------------------------------------------------


def compute_divergence_3d(ops: DECOperators3D, fluxes: ArrayLike) -> torch.Tensor:
    """Compute per-tet outward flux divergence d2 @ F (differentiable PyTorch)."""
    F_t = ensure_float_tensor(fluxes)
    tc = get_torch_dec_cache(ops, F_t.device, F_t.dtype)

    tet_fluxes = F_t[tc.tet_faces]
    return torch.sum(tc.tet_face_signs * tet_fluxes, dim=1)


def compute_vorticity_3d(ops: DECOperators3D, fluxes: ArrayLike) -> torch.Tensor:
    """Compute dual-face vorticity omega = diag(edge_vort_scale) @ d1^T @ (*2 F).

    Pure differentiable PyTorch implementation of Section 2.3 and Section 3.6.
    """
    F_t = ensure_float_tensor(fluxes)
    tc = get_torch_dec_cache(ops, F_t.device, F_t.dtype)

    # Dual-edge line integrals (*2 F)_f = (|h_ij| / |f_ij|) * F_ij
    dual_circulations = tc.star2 * F_t

    # Sum signed dual-edge circulations around each primal edge (Stokes' theorem)
    edge_circulation = torch.zeros(
        ops.mesh.n_edges, dtype=F_t.dtype, device=F_t.device
    )
    for local_edge in range(3):
        edge_ids = tc.face_edges[:, local_edge]
        edge_signs = tc.face_edge_signs[:, local_edge]
        edge_circulation = edge_circulation.index_add(
            0, edge_ids, edge_signs * dual_circulations
        )

    return tc.edge_vort_scale * edge_circulation


def advection_3d(
    ops: DECOperators3D,
    fluxes: ArrayLike,
    omega: Optional[ArrayLike] = None,
) -> torch.Tensor:
    """Evaluate the 3D antisymmetric flux advection operator Adv(F, omega).

    If `omega` is None, computes `omega = compute_vorticity_3d(ops, fluxes)`.
    Supports exact PyTorch autograd with respect to both `fluxes` and `omega`.
    """
    F_t = ensure_float_tensor(fluxes)
    tc = get_torch_dec_cache(ops, F_t.device, F_t.dtype)

    if omega is None:
        omega_t = compute_vorticity_3d(ops, F_t)
    else:
        omega_t = ensure_float_tensor(omega, dtype=F_t.dtype, device=F_t.device)

    pair_coeff = tc.adv_sa * tc.adv_sb * omega_t[tc.adv_edge] * tc.adv_weight
    contrib_to_fb = pair_coeff * F_t[tc.adv_fa]
    contrib_to_fa = -pair_coeff * F_t[tc.adv_fb]

    star2_adv = torch.zeros(ops.mesh.n_faces, dtype=F_t.dtype, device=F_t.device)
    star2_adv = star2_adv.index_add(0, tc.adv_fb, contrib_to_fb)
    star2_adv = star2_adv.index_add(0, tc.adv_fa, contrib_to_fa)

    return tc.star2_inv * star2_adv


def viscous_laplacian_3d(ops: DECOperators3D, fluxes: ArrayLike) -> torch.Tensor:
    """Evaluate the positive semi-definite viscous operator L_visc @ F.

    Computes d1 @ diag(*1^{-1}) @ curl_op @ F in pure differentiable PyTorch,
    matching the corrected sign of Mullen et al. (2009) Eq. (7).
    """
    F_t = ensure_float_tensor(fluxes)
    tc = get_torch_dec_cache(ops, F_t.device, F_t.dtype)

    vorticity = compute_vorticity_3d(ops, F_t)
    scaled_vorticity = tc.star1_inv * vorticity

    laplacian = torch.zeros(ops.mesh.n_faces, dtype=F_t.dtype, device=F_t.device)
    for local_edge in range(3):
        edge_ids = tc.face_edges[:, local_edge]
        edge_signs = tc.face_edge_signs[:, local_edge]
        laplacian = laplacian + edge_signs * scaled_vorticity[edge_ids]

    return laplacian


def evaluate_kinetic_energy(ops: DECOperators3D, fluxes: ArrayLike) -> torch.Tensor:
    """Discrete kinetic energy E = (1/2) * F^T *2 F (differentiable scalar tensor)."""
    F_t = ensure_float_tensor(fluxes)
    tc = get_torch_dec_cache(ops, F_t.device, F_t.dtype)
    return 0.5 * torch.sum(F_t * tc.star2 * F_t)


# ---------------------------------------------------------------------------
# Fast CPU Float64 NumPy / SciPy Sparse Advection & Jacobian Operators
# ---------------------------------------------------------------------------


def compute_vorticity_np(ops: DECOperators3D, fluxes_np: np.ndarray) -> np.ndarray:
    """Evaluate CPU float64 vorticity omega = curl_op @ F."""
    return np.asarray(ops.curl_op @ fluxes_np, dtype=np.float64)


def advection_np(
    ops: DECOperators3D,
    fluxes_np: np.ndarray,
    omega_np: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate CPU float64 Adv(F, omega) inside Newton residual iterations."""
    mesh = ops.mesh
    if omega_np is None:
        omega_np = compute_vorticity_np(ops, fluxes_np)

    n_faces = mesh.n_faces
    pair_coeff = mesh.adv_sa * mesh.adv_sb * omega_np[mesh.adv_edge] * mesh.adv_weight

    star2_adv = np.bincount(
        mesh.adv_fb,
        weights=pair_coeff * fluxes_np[mesh.adv_fa],
        minlength=n_faces,
    )
    star2_adv = star2_adv - np.bincount(
        mesh.adv_fa,
        weights=pair_coeff * fluxes_np[mesh.adv_fb],
        minlength=n_faces,
    )
    return ops.star2_inv * star2_adv


def advection_linear_operator_3d(
    ops: DECOperators3D,
    omega_np: np.ndarray,
) -> sp.csc_matrix:
    """Assemble sparse matrix K(omega) such that K(omega) @ F == Adv(F, omega).

    By construction, diag(*2) @ K(omega) is strictly skew-symmetric:
        (diag(*2) @ K)^T == -(diag(*2) @ K).
    """
    mesh = ops.mesh
    n_faces = mesh.n_faces
    omega_arr = np.asarray(omega_np, dtype=np.float64)

    pair_coeff = mesh.adv_sa * mesh.adv_sb * omega_arr[mesh.adv_edge] * mesh.adv_weight
    rows = np.concatenate([mesh.adv_fa, mesh.adv_fb])
    cols = np.concatenate([mesh.adv_fb, mesh.adv_fa])
    vals = np.concatenate(
        [
            -ops.star2_inv[mesh.adv_fa] * pair_coeff,
            ops.star2_inv[mesh.adv_fb] * pair_coeff,
        ]
    )
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_faces, n_faces))


def advection_vorticity_coupling_3d(
    ops: DECOperators3D,
    fluxes_np: np.ndarray,
) -> sp.csc_matrix:
    """Assemble sparse matrix M_omega(F) = d(Adv(F, omega)) / d(omega) of shape (N_f, N_e).

    Because Adv(F, omega) is bilinear in (F, omega):
        Adv(F, omega) == K(omega) @ F == M_omega(F) @ omega.
    Used in both the full advection Jacobian J_adv = K + M_omega @ curl_op and the
    Hybrid Linear integrator's exact IFT backward pass with respect to F^n.
    """
    mesh = ops.mesh
    n_faces = mesh.n_faces
    n_edges = mesh.n_edges
    F_arr = np.asarray(fluxes_np, dtype=np.float64)

    base_weight = mesh.adv_sa * mesh.adv_sb * mesh.adv_weight
    rows = np.concatenate([mesh.adv_fa, mesh.adv_fb])
    cols = np.concatenate([mesh.adv_edge, mesh.adv_edge])
    vals = np.concatenate(
        [
            -ops.star2_inv[mesh.adv_fa] * base_weight * F_arr[mesh.adv_fb],
            ops.star2_inv[mesh.adv_fb] * base_weight * F_arr[mesh.adv_fa],
        ]
    )
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_faces, n_edges))


def advection_diag_jacobian_3d(
    ops: DECOperators3D,
    fluxes_np: np.ndarray,
) -> np.ndarray:
    """Exact diagonal of d(Adv(F)) / dF for the Tier-2 diagonal-Jacobian Schur solver.

    Because K(omega) has zero diagonal, only d(omega_e) / d(F_f) contributes:
        d(Adv[f_a]) / d(F[f_a]) -= edge_vort_scale[e] * s_b * W_{e,j} * F[f_b]
        d(Adv[f_b]) / d(F[f_b]) += edge_vort_scale[e] * s_a * W_{e,j} * F[f_a]
    (where *2^{-1} * *2 == 1 and s_a^2 == s_b^2 == 1 cancel analytically).
    """
    mesh = ops.mesh
    n_faces = mesh.n_faces
    F_arr = np.asarray(fluxes_np, dtype=np.float64)

    scaled_weight = ops.edge_vort_scale[mesh.adv_edge] * mesh.adv_weight

    diag = np.bincount(
        mesh.adv_fb,
        weights=scaled_weight * mesh.adv_sa * F_arr[mesh.adv_fa],
        minlength=n_faces,
    )
    diag = diag - np.bincount(
        mesh.adv_fa,
        weights=scaled_weight * mesh.adv_sb * F_arr[mesh.adv_fb],
        minlength=n_faces,
    )
    return diag


def advection_full_jacobian_3d(
    ops: DECOperators3D,
    fluxes_np: np.ndarray,
    omega_np: Optional[np.ndarray] = None,
) -> sp.csc_matrix:
    """Assemble the exact sparse Jacobian J_adv = d(Adv(F)) / dF of shape (N_f, N_f).

    By the product rule on Adv(F) = K(omega(F)) @ F:
        J_adv(F) = K(omega(F)) + M_omega(F) @ curl_op.
    """
    F_arr = np.asarray(fluxes_np, dtype=np.float64)
    if omega_np is None:
        omega_arr = compute_vorticity_np(ops, F_arr)
    else:
        omega_arr = np.asarray(omega_np, dtype=np.float64)

    K_mat = advection_linear_operator_3d(ops, omega_arr)
    M_omega = advection_vorticity_coupling_3d(ops, F_arr)
    return (K_mat + M_omega @ ops.curl_op).tocsc()
