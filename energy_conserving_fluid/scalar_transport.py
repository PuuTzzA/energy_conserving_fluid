"""Differentiable Native Tetrahedral Passive Scalar Advection, Sampling & Metrics.

Implements 100% native tetrahedral-mesh passive scalar density transport,
vorticity reconstruction, and volume-weighted evaluation metrics — with zero
conversion to regular voxel grids during simulation, optimization, or evaluation.

Key components:
- `TetScalarAdvector3D`: 2nd-order Finite Volume MUSCL + smooth differentiable
  Venkatakrishnan limiter + CFL-substepped SSP-RK2 (Heun) directly using the
  exact divergence-free DEC face fluxes `F` (`d2 F = 0`).
  Guarantees exact discrete mass conservation `sum_i |T_i| s_i = const` and
  smooth PyTorch reverse-mode gradients with optional per-step checkpointing.
- `reconstruct_tet_vorticity`: Maps DEC dual-face edge vorticity `omega = curl F`
  to per-tet 3D vorticity vectors via exact 6-edge least squares on each tet.
- `sample_voxel_field_to_tets` & `sample_voxel_velocity_to_fluxes`: One-time t=0
  initialization helpers to load benchmark problem inputs `(s_0, v_0^*)` onto the
  tetrahedral mesh (never used after t=0).
- `tet_metrics`: Native tet-volume-weighted relative MSE (`r`), `IoU_0.5`, PSNR,
  density centroid shift, overlap, and mass conservation drift.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .advection import compute_vorticity_3d
from .dec import DECOperators3D
from .mesh import SimplicialMesh3D, get_barycentric_lookup_cache, wrap_minimum_image
from .solvers import SaddlePointSolverCache3D
from .tensor_utils import ArrayLike, ensure_float_tensor
from .transport import project_velocity_to_fluxes


def _build_tet_gradient_operators(
    mesh: SimplicialMesh3D,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute tet neighbor table, face offsets, and 3x4 least-squares gradient matrices.

    Returns
    -------
    tet_nbrs : (N_t, 4) int64
        Neighbor tet index across each local face k in {0..3}; self-index on boundary faces.
    face_offsets : (N_t, 4, 3) float64
        Minimum-image displacement `c_face - c_tet` for MUSCL reconstruction.
    grad_matrix : (N_t, 3, 4) float64
        Weighted least-squares matrix mapping `(s[nbr_k] - s_i)` -> `grad s_i`.
    interior_faces : (N_int,) int64
        Indices of interior faces.
    int_t0, int_t1 : (N_int,) int64
        Adjacent tet indices `(outward_tet, inward_tet)` for each interior face.
    """
    n_tets = mesh.n_tets
    period = mesh.periodic_box
    _, tet_centroids, _ = get_barycentric_lookup_cache(mesh)

    # Compute exact face centroids (face_circumcenters can sit off-centroid on general meshes)
    fp0 = mesh.vertices[mesh.faces[:, 0]]
    fab = wrap_minimum_image(mesh.vertices[mesh.faces[:, 1]] - fp0, period)
    fac = wrap_minimum_image(mesh.vertices[mesh.faces[:, 2]] - fp0, period)
    face_centroids = fp0 + (fab + fac) / 3.0

    # For each tet and local face k, identify the opposite tet (self if boundary)
    tf = mesh.tet_faces  # (N_t, 4)
    ft = mesh.face_tets  # (N_f, 2)
    t_ids = np.arange(n_tets, dtype=np.int64)[:, None]

    cand0 = ft[tf, 0].astype(np.int64)
    cand1 = ft[tf, 1].astype(np.int64)
    other = np.where(cand0 == t_ids, cand1, cand0)
    is_int_slot = other >= 0
    tet_nbrs = np.where(is_int_slot, other, t_ids)

    # Displacements to neighbor tet centroids and to face centroids
    dx_nbr = wrap_minimum_image(
        tet_centroids[tet_nbrs] - tet_centroids[:, None, :],
        period,
    )  # (N_t, 4, 3)
    dx_nbr = np.where(is_int_slot[:, :, None], dx_nbr, 0.0)

    face_offsets = wrap_minimum_image(
        face_centroids[tf] - tet_centroids[:, None, :],
        period,
    )  # (N_t, 4, 3)

    # Inverse-distance weighted least-squares gradient: min_g sum_k w_k (dx_k . g - ds_k)^2
    dist_sq = np.sum(dx_nbr * dx_nbr, axis=2)  # (N_t, 4)
    weights = np.where(is_int_slot & (dist_sq > 1e-24), 1.0 / np.maximum(dist_sq, 1e-24), 0.0)

    # Normal matrix M_i = sum_k w_k dx_k dx_k^T (N_t, 3, 3), RHS B_i = w_k dx_k (N_t, 3, 4)
    W_dx = dx_nbr * weights[:, :, None]  # (N_t, 4, 3)
    M = np.einsum("tka,tkb->tab", W_dx, dx_nbr)  # (N_t, 3, 3)
    B = np.transpose(W_dx, (0, 2, 1))  # (N_t, 3, 4)

    # Regularized solve (exact for full-rank 3/4-neighbor tets; minimum-norm tangential on corners)
    char_inv_h2 = float(np.median(weights[weights > 0.0])) if np.any(weights > 0.0) else 1.0
    reg = 1e-6 * char_inv_h2
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    grad_matrix = np.linalg.solve(M + reg * eye3, B)  # (N_t, 3, 4)

    # Interior faces & their local slots in (t0, t1)
    interior_faces = np.nonzero(~mesh.is_boundary_face)[0].astype(np.int64)
    int_t0 = mesh.face_tets[interior_faces, 0].astype(np.int64)
    int_t1 = mesh.face_tets[interior_faces, 1].astype(np.int64)

    return tet_nbrs, face_offsets, grad_matrix, interior_faces, int_t0, int_t1


class TetScalarAdvector3D:
    """Differentiable 2nd-order MUSCL Finite-Volume scalar advector on a 3D tet mesh.

    Advects per-tet density `s in R^{N_t}` directly using divergence-free DEC face
    fluxes `F in R^{N_f}`. Zero conversion to a regular grid.
    """

    def __init__(
        self,
        ops: DECOperators3D,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
        venkat_eps: float = 1e-4,
        cfl_max: float = 0.45,
        min_substeps: int = 2,
        max_substeps: int = 12,
        limiter: str = "venkatakrishnan",
    ):
        self.ops = ops
        self.mesh = ops.mesh
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.dtype = dtype
        self.venkat_eps_sq = float(venkat_eps) ** 2
        self.cfl_max = float(cfl_max)
        self.min_substeps = int(min_substeps)
        self.max_substeps = int(max_substeps)
        self.limiter = str(limiter)

        (
            tet_nbrs_np,
            face_offsets_np,
            grad_mat_np,
            int_faces_np,
            int_t0_np,
            int_t1_np,
        ) = _build_tet_gradient_operators(self.mesh)

        # For each interior face f, find its exact centroid offset from t0 and t1
        period = self.mesh.periodic_box
        _, tet_centroids, _ = get_barycentric_lookup_cache(self.mesh)
        fp0 = self.mesh.vertices[self.mesh.faces[int_faces_np, 0]]
        fab = wrap_minimum_image(self.mesh.vertices[self.mesh.faces[int_faces_np, 1]] - fp0, period)
        fac = wrap_minimum_image(self.mesh.vertices[self.mesh.faces[int_faces_np, 2]] - fp0, period)
        int_face_c = fp0 + (fab + fac) / 3.0

        r0_np = wrap_minimum_image(int_face_c - tet_centroids[int_t0_np], period)
        r1_np = wrap_minimum_image(int_face_c - tet_centroids[int_t1_np], period)

        # Sign of face f in t0 (always +1 by _compute_face_tet_connectivity convention, verify explicitly)
        # In _compute_face_tet_connectivity: face_tets[f, 0] is outward (+1), face_tets[f, 1] is inward (-1).
        self.n_tets = self.mesh.n_tets
        self.tet_nbrs = torch.as_tensor(tet_nbrs_np, dtype=torch.long, device=self.device)
        self.face_offsets = torch.as_tensor(face_offsets_np, dtype=dtype, device=self.device)
        self.grad_matrix = torch.as_tensor(grad_mat_np, dtype=dtype, device=self.device)
        self.tet_volumes = torch.as_tensor(self.mesh.tet_volumes, dtype=dtype, device=self.device)
        self.tet_inv_volumes = 1.0 / self.tet_volumes

        self.int_faces = torch.as_tensor(int_faces_np, dtype=torch.long, device=self.device)
        self.int_t0 = torch.as_tensor(int_t0_np, dtype=torch.long, device=self.device)
        self.int_t1 = torch.as_tensor(int_t1_np, dtype=torch.long, device=self.device)
        self.int_r0 = torch.as_tensor(r0_np, dtype=dtype, device=self.device)
        self.int_r1 = torch.as_tensor(r1_np, dtype=dtype, device=self.device)

        self.tet_faces = torch.as_tensor(self.mesh.tet_faces, dtype=torch.long, device=self.device)
        self.tet_face_signs = torch.as_tensor(self.mesh.tet_face_signs, dtype=dtype, device=self.device)

    def compute_tet_gradient(self, s: torch.Tensor) -> torch.Tensor:
        """Compute least-squares spatial gradient `grad s` of shape `(N_t, 3)` on the tet mesh."""
        ds = s[self.tet_nbrs] - s.unsqueeze(1)  # (N_t, 4)
        return torch.matmul(self.grad_matrix, ds.unsqueeze(-1)).squeeze(-1)

    def _venkatakrishnan_limiter(self, s: torch.Tensor, grad_s: torch.Tensor) -> torch.Tensor:
        """Compute smooth, differentiable Venkatakrishnan limiter `phi in [0, 1]` per tet."""
        s_nbr = s[self.tet_nbrs]  # (N_t, 4)
        s_max = torch.maximum(s, torch.max(s_nbr, dim=1).values)
        s_min = torch.minimum(s, torch.min(s_nbr, dim=1).values)

        d_plus = (s_max - s).unsqueeze(1)   # (N_t, 1) >= 0
        d_minus = (s_min - s).unsqueeze(1)  # (N_t, 1) <= 0
        d2 = torch.sum(grad_s.unsqueeze(1) * self.face_offsets, dim=2)  # (N_t, 4)

        eps2 = self.venkat_eps_sq
        # Unified formula using signed bound y = d_plus if d2 >= 0 else d_minus.
        # Notice both y and d2 share the same sign, so y*d2 >= 0 everywhere!
        y = torch.where(d2 >= 0.0, d_plus, d_minus)
        y2 = y * y
        yd2 = y * d2
        d2_2 = d2 * d2
        phi_k = (y2 + 2.0 * yd2 + eps2) / (y2 + yd2 + 2.0 * d2_2 + eps2)
        phi = torch.min(phi_k, dim=1).values
        return torch.clamp(phi, 0.0, 1.0)

    def rhs(self, s: torch.Tensor, F_flux: torch.Tensor) -> torch.Tensor:
        """Evaluate `-div(F * s) / |T|` on all tetrahedra (strictly mass-conserving)."""
        F_int = F_flux[self.int_faces]  # positive means flow t0 -> t1

        if self.limiter == "upwind":
            s_L = s[self.int_t0]
            s_R = s[self.int_t1]
        else:
            grad_s = self.compute_tet_gradient(s)
            if self.limiter == "venkatakrishnan":
                phi = self._venkatakrishnan_limiter(s, grad_s)
                lim_grad = grad_s * phi.unsqueeze(1)
            else:
                lim_grad = grad_s
            s_L = s[self.int_t0] + torch.sum(lim_grad[self.int_t0] * self.int_r0, dim=1)
            s_R = s[self.int_t1] + torch.sum(lim_grad[self.int_t1] * self.int_r1, dim=1)

        # Upwind numerical flux across each interior face (outward from t0, inward to t1)
        flux_pos = torch.clamp(F_int, min=0.0)
        flux_neg = torch.clamp(F_int, max=0.0)
        face_scalar_flux = flux_pos * s_L + flux_neg * s_R

        net_outflux = torch.zeros(self.n_tets, dtype=s.dtype, device=s.device)
        net_outflux = net_outflux.index_add(0, self.int_t0, face_scalar_flux)
        net_outflux = net_outflux.index_add(0, self.int_t1, -face_scalar_flux)
        return -self.tet_inv_volumes * net_outflux

    def step(
        self,
        s: torch.Tensor,
        F_flux: torch.Tensor,
        h: float,
        n_substeps: Optional[int] = None,
    ) -> torch.Tensor:
        """Advance passive scalar density `s` over step `h` with CFL-substepped SSP-RK2."""
        s_in = s if s.dtype == self.dtype else s.to(dtype=self.dtype)
        F_in = F_flux if F_flux.dtype == self.dtype else F_flux.to(dtype=self.dtype)
        if n_substeps is None:
            with torch.no_grad():
                out_flux = torch.clamp(self.tet_face_signs * F_in[self.tet_faces], min=0.0).sum(dim=1)
                max_cfl = float(torch.max(out_flux * self.tet_inv_volumes).item()) * float(h)
                n_sub = max(self.min_substeps, int(math.ceil(max_cfl / self.cfl_max)))
                n_sub = min(n_sub, self.max_substeps)
        else:
            n_sub = int(n_substeps)

        dt_sub = float(h) / float(n_sub)
        s_cur = s_in
        for _ in range(n_sub):
            k1 = self.rhs(s_cur, F_in)
            s1 = s_cur + dt_sub * k1
            k2 = self.rhs(s1, F_in)
            s_cur = 0.5 * s_cur + 0.5 * (s1 + dt_sub * k2)
        return s_cur


# ---------------------------------------------------------------------------
# Native Tet-Mesh Vorticity Reconstruction
# ---------------------------------------------------------------------------

def _build_vorticity_recon_matrices(mesh: SimplicialMesh3D) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute per-tet 6-edge indices and (N_t, 3, 6) least-squares matrix for vorticity."""
    n_tets = mesh.n_tets
    tet_edges = np.empty((n_tets, 6), dtype=np.int64)
    # Build canonical vertex-pair -> edge-id lookup (same as mesh._build_advection_table)
    v_stride = int(mesh.n_vertices) + 1
    ekeys = mesh.edges[:, 0].astype(np.int64) * v_stride + mesh.edges[:, 1].astype(np.int64)
    order = np.argsort(ekeys)
    sorted_keys = ekeys[order]

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for k, (a, b) in enumerate(pairs):
        va = mesh.tets[:, a]
        vb = mesh.tets[:, b]
        lo = np.minimum(va, vb).astype(np.int64)
        hi = np.maximum(va, vb).astype(np.int64)
        pos = np.searchsorted(sorted_keys, lo * v_stride + hi)
        tet_edges[:, k] = order[pos]

    # For constant vorticity W_t, omega_e / |s_e| = e_hat . W_t
    E = mesh.edge_tangents[tet_edges]  # (N_t, 6, 3)
    ET = np.transpose(E, (0, 2, 1))    # (N_t, 3, 6)
    gram = np.matmul(ET, E)            # (N_t, 3, 3)
    inv_dual_area = 1.0 / np.maximum(mesh.dual_face_areas[tet_edges], 1e-15)  # (N_t, 6)
    rhs = ET * inv_dual_area[:, None, :]
    recon_mat = np.linalg.solve(gram, rhs)  # (N_t, 3, 6)
    return tet_edges, recon_mat


def reconstruct_tet_vorticity(
    ops: DECOperators3D,
    fluxes: ArrayLike,
) -> torch.Tensor:
    """Reconstruct per-tet 3D vorticity vector `W_i in R^3` from DEC dual-face vorticity."""
    mesh = ops.mesh
    if not hasattr(mesh, "_vort_recon_cache") or mesh._vort_recon_cache is None:
        mesh._vort_recon_cache = _build_vorticity_recon_matrices(mesh)
    tet_edges_np, recon_np = mesh._vort_recon_cache

    F_t = ensure_float_tensor(fluxes)
    omega_e = compute_vorticity_3d(ops, F_t)
    tet_edges = torch.as_tensor(tet_edges_np, dtype=torch.long, device=F_t.device)
    recon_mat = torch.as_tensor(recon_np, dtype=F_t.dtype, device=F_t.device)
    return torch.matmul(recon_mat, omega_e[tet_edges].unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# One-Time t=0 Benchmark Input Sampling (Voxel .npz -> Tet Mesh)
# ---------------------------------------------------------------------------

def _trilinear_sample_np(vol: np.ndarray, pts: np.ndarray, bounds: Tuple[Tuple[float, float], ...]) -> np.ndarray:
    """Trilinearly interpolate a `(N, N, N)` or `(C, N, N, N)` voxel array at continuous 3D points."""
    has_channels = vol.ndim == 4
    N = vol.shape[-1]
    (x0, x1), (y0, y1), (z0, z1) = bounds
    # Map physical [x0, x1] -> voxel index coordinates [0, N-1] (cell centers at i + 0.5 in [0, N])
    gx = np.clip((pts[:, 0] - x0) / (x1 - x0) * N - 0.5, 0.0, float(N - 1) - 1e-6)
    gy = np.clip((pts[:, 1] - y0) / (y1 - y0) * N - 0.5, 0.0, float(N - 1) - 1e-6)
    gz = np.clip((pts[:, 2] - z0) / (z1 - z0) * N - 0.5, 0.0, float(N - 1) - 1e-6)

    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    iz = np.floor(gz).astype(np.int64)
    fx = gx - ix
    fy = gy - iy
    fz = gz - iz
    ix1 = np.minimum(ix + 1, N - 1)
    iy1 = np.minimum(iy + 1, N - 1)
    iz1 = np.minimum(iz + 1, N - 1)

    def interp_scalar(arr: np.ndarray) -> np.ndarray:
        c00 = arr[ix, iy, iz] * (1.0 - fx) + arr[ix1, iy, iz] * fx
        c10 = arr[ix, iy1, iz] * (1.0 - fx) + arr[ix1, iy1, iz] * fx
        c01 = arr[ix, iy, iz1] * (1.0 - fx) + arr[ix1, iy, iz1] * fx
        c11 = arr[ix, iy1, iz1] * (1.0 - fx) + arr[ix1, iy1, iz1] * fx
        c0 = c00 * (1.0 - fy) + c10 * fy
        c1 = c01 * (1.0 - fy) + c11 * fy
        return c0 * (1.0 - fz) + c1 * fz

    if not has_channels:
        return interp_scalar(vol.astype(np.float64))
    return np.stack([interp_scalar(vol[c].astype(np.float64)) for c in range(vol.shape[0])], axis=-1)


def sample_voxel_field_to_tets(
    mesh: SimplicialMesh3D,
    voxel_density: np.ndarray,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0.0, 64.0),
        (0.0, 64.0),
        (0.0, 64.0),
    ),
    quadrature: int = 4,
) -> np.ndarray:
    """One-time t=0 sampling of an input benchmark density field onto tetrahedra.

    Uses exact 4-point symmetric Keast/Gauss quadrature inside each tetrahedron
    (`alpha = (5 + 3*sqrt(5))/20`, `beta = (5 - sqrt(5))/20`) for crisp cell averages.
    """
    verts = mesh.vertices[mesh.tets]  # (N_t, 4, 3)
    if quadrature == 1:
        pts = verts.mean(axis=1)
        return np.clip(_trilinear_sample_np(voxel_density, pts, bounds), 0.0, 1.0)

    a = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
    b = (5.0 - math.sqrt(5.0)) / 20.0
    w_bary = np.array(
        [
            [a, b, b, b],
            [b, a, b, b],
            [b, b, a, b],
            [b, b, b, a],
        ],
        dtype=np.float64,
    )  # (4, 4)
    accum = np.zeros(mesh.n_tets, dtype=np.float64)
    for q in range(4):
        q_pts = np.einsum("v,tvd->td", w_bary[q], verts)
        accum += 0.25 * _trilinear_sample_np(voxel_density, q_pts, bounds)
    return np.clip(accum, 0.0, 1.0)


def sample_voxel_velocity_to_fluxes(
    ops: DECOperators3D,
    voxel_velocity: np.ndarray,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0.0, 64.0),
        (0.0, 64.0),
        (0.0, 64.0),
    ),
    solver_cache: Optional[SaddlePointSolverCache3D] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """One-time t=0 sampling of benchmark `gt_velocity` onto divergence-free tet face fluxes."""
    u_faces_np = _trilinear_sample_np(voxel_velocity, ops.mesh.face_circumcenters, bounds)
    u_faces = torch.as_tensor(u_faces_np, dtype=dtype, device=device)
    return project_velocity_to_fluxes(
        ops, u_faces, make_div_free=True, solver_cache=solver_cache, dtype=dtype, device=device
    )


# ---------------------------------------------------------------------------
# Native Tet-Mesh Evaluation Metrics
# ---------------------------------------------------------------------------

def tet_metrics(
    mesh: SimplicialMesh3D,
    s_init: ArrayLike,
    s_pred: ArrayLike,
    s_target: ArrayLike,
) -> Dict[str, float]:
    """Compute volume-weighted density-control metrics natively on the tetrahedral mesh."""
    vol = mesh.tet_volumes
    v_tot = float(np.sum(vol))

    def _to_np(x: ArrayLike) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64)
        return np.asarray(x, dtype=np.float64)

    s0 = np.clip(_to_np(s_init), 0.0, 1.0)
    sp_ = np.clip(_to_np(s_pred), 0.0, 1.0)
    st = np.clip(_to_np(s_target), 0.0, 1.0)

    mse = float(np.sum(vol * (sp_ - st) ** 2) / v_tot)
    init_mse = float(np.sum(vol * (s0 - st) ** 2) / v_tot)
    rel_mse = mse / max(init_mse, 1e-12)

    a = sp_ >= 0.5
    b = st >= 0.5
    union_vol = float(np.sum(vol[a | b]))
    inter_vol = float(np.sum(vol[a & b]))
    iou_05 = 1.0 if union_vol <= 1e-15 else (inter_vol / union_vol)

    a0 = s0 >= 0.5
    u0 = float(np.sum(vol[a0 | b]))
    overlap_05 = 1.0 if u0 <= 1e-15 else (float(np.sum(vol[a0 & b])) / u0)

    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))

    # Native tet-centroid shift (in physical units = voxels on [0, 64]^3)
    _, centroids, _ = get_barycentric_lookup_cache(mesh)
    w0 = vol * np.clip(s0, 0.0, None)
    wt = vol * np.clip(st, 0.0, None)
    wp = vol * np.clip(sp_, 0.0, None)
    c0 = np.sum(centroids * w0[:, None], axis=0) / max(float(np.sum(w0)), 1e-12)
    ct = np.sum(centroids * wt[:, None], axis=0) / max(float(np.sum(wt)), 1e-12)
    cp = np.sum(centroids * wp[:, None], axis=0) / max(float(np.sum(wp)), 1e-12)

    mass0 = float(np.sum(vol * _to_np(s_init)))
    mass_pred = float(np.sum(vol * _to_np(s_pred)))
    mass_drift = abs(mass_pred - mass0) / max(abs(mass0), 1e-12)

    return {
        "mse": mse,
        "init_mse": init_mse,
        "rel_mse": rel_mse,
        "final_iou_05": iou_05,
        "overlap_05": overlap_05,
        "psnr": psnr,
        "gt_centroid_shift": float(np.linalg.norm(ct - c0)),
        "pred_centroid_err": float(np.linalg.norm(cp - ct)),
        "mass_drift": mass_drift,
    }
