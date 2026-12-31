"""GPU-Accelerated Exact DEC Saddle-Point Solver & Matrix-Free IFT Adjoint.

Provides `GPUSaddlePointSolverCache3D`, a drop-in CUDA counterpart to
`SaddlePointSolverCache3D` that solves the exact same 3D simplicial DEC
equations from Mullen et al. (2009) (Eq. 5, Eq. 6, Eq. 7, Sec. 3.3-3.6) on GPU:

1. **Smoothed-Aggregation Geometric Multigrid Preconditioned CG (MG-PCG)** for
   the pressure Schur complement `S_unit = d2_free @ diag(*2^{-1}) @ d2_free^T`
   (and viscous `S_0(h, nu)` when `nu > 0`).
   - Fine-level SpMV uses fixed-width 4-neighbor ELLPACK gather (every tet has
     at most 4 face-adjacent neighbors) in float64, avoiding cuSPARSE overhead.
   - Coarse hierarchy uses Jacobi-smoothed aggregation `P_s = (I - 0.45 D^{-1} S) P_0`,
     guaranteeing SPD Galerkin coarse operators `S_c = P_s^T S P_s` on bounded
     and periodic tetrahedral meshes alike, with exact Cholesky on the coarsest
     level (`n <= 1024`).
   - Mixed-precision float32 V-cycle preconditioner inside float64 outer PCG with
     block-checked convergence (eliminating per-iteration host-device syncs).
2. **Exact Matrix-Free GPU Advection VJP**:
   Computes `J_adv(F)^T @ lam` directly from the per-(edge, tet) advection table
   in O(N_t) without assembling any sparse Jacobian matrices.
3. **Exact Matrix-Free GPU IFT Adjoint (`schur_gmres`)**:
   Uses the Hodge-metric substitution `lam_tilde = *2^{-1} lam` with Richardson
   fixed-point iteration and GPU restarted Arnoldi/GMRES fallback.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import scipy.sparse as sp
import torch

from .advection import advection_3d, compute_vorticity_3d, viscous_laplacian_3d
from .dec import DECOperators3D, get_torch_dec_cache
from .solvers import SaddlePointSolverCache3D


def _build_fine_ellpack(
    S_csr: sp.csr_matrix,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a tet dual-graph Laplacian (<= 4 off-diagonals per row) into ELLPACK tensors."""
    n = S_csr.shape[0]
    diag = S_csr.diagonal().astype(np.float64)

    S_coo = S_csr.tocoo()
    off = S_coo.row != S_coo.col
    rows = S_coo.row[off]
    cols = S_coo.col[off]
    vals = S_coo.data[off]

    # Count max off-diagonal degree per row (<= 4 on any valid 3D tet mesh)
    deg = np.bincount(rows, minlength=n)
    max_deg = max(1, int(np.max(deg)))

    # Sort by row to assign slot indices 0..deg[r]-1
    order = np.argsort(rows, kind="mergesort")
    rows_s = rows[order]
    cols_s = cols[order]
    vals_s = vals[order]

    # Compute local slot index per row
    row_starts = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(deg, out=row_starts[1:])
    slots = np.arange(len(rows_s), dtype=np.int64) - np.repeat(row_starts[:-1], deg)

    nbr_idx = np.full((n, max_deg), n, dtype=np.int64)  # index n points to dummy 0.0
    nbr_val = np.zeros((n, max_deg), dtype=np.float64)
    nbr_idx[rows_s, slots] = cols_s
    nbr_val[rows_s, slots] = vals_s

    diag_64 = torch.as_tensor(diag, dtype=torch.float64, device=device)
    nbr_idx_t = torch.as_tensor(nbr_idx, dtype=torch.long, device=device)
    nbr_val_64 = torch.as_tensor(nbr_val, dtype=torch.float64, device=device)
    diag_inv_32 = torch.as_tensor(1.0 / np.maximum(diag, 1e-15), dtype=torch.float32, device=device)
    nbr_val_32 = torch.as_tensor(nbr_val, dtype=torch.float32, device=device)
    return diag_64, nbr_idx_t, nbr_val_64, diag_inv_32, nbr_val_32


def _sp_to_torch_csr(mat: sp.csr_matrix, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Convert a SciPy CSR matrix to a PyTorch CSR tensor on `device`."""
    mat = mat.tocsr()
    mat.sort_indices()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_csr_tensor(
            torch.as_tensor(mat.indptr, dtype=torch.int32, device=device),
            torch.as_tensor(mat.indices, dtype=torch.int32, device=device),
            torch.as_tensor(mat.data, dtype=dtype, device=device),
            size=mat.shape,
            device=device,
        )


def _ell_matvec(
    x: torch.Tensor,
    diag: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_val: torch.Tensor,
    pad_buf: torch.Tensor,
) -> torch.Tensor:
    """Apply symmetric ELLPACK matrix to vector x using a preallocated zero-padded buffer."""
    n = x.shape[0]
    pad_buf[:n] = x
    pad_buf[n] = 0.0
    return diag * x + torch.sum(nbr_val * pad_buf[nbr_idx], dim=1)


class _MultigridHierarchyGPU:
    """Smoothed-aggregation geometric multigrid V-cycle + float64 PCG on CUDA."""

    def __init__(
        self,
        S_fine: sp.csr_matrix,
        tet_coords: np.ndarray,
        char_cube_size: float,
        device: torch.device,
        max_coarse_n: int = 1024,
        smooth_omega_p: float = 0.45,
        periodic_box: Optional[np.ndarray] = None,
    ):
        self.device = device
        self.n_fine = int(S_fine.shape[0])
        self.levels: List[Dict[str, object]] = []

        # Build fine-level ELLPACK operator in float64 & float32
        (
            self.fine_diag_64,
            self.fine_nbr_idx,
            self.fine_nbr_val_64,
            self.fine_dinv_32,
            self.fine_nbr_val_32,
        ) = _build_fine_ellpack(S_fine, device)
        self.fine_diag_32 = self.fine_diag_64.float()
        self._pad64 = torch.zeros(self.n_fine + 1, dtype=torch.float64, device=device)
        self._pad32 = torch.zeros(self.n_fine + 1, dtype=torch.float32, device=device)

        # Build coarse hierarchy via geometric cell aggregation + Jacobi-smoothed prolongation
        S_cur = S_fine.tocsr()
        pts_cur = np.asarray(tet_coords, dtype=np.float64).copy()
        if periodic_box is not None:
            pts_cur = np.mod(pts_cur, periodic_box[None, :])
            lo = np.zeros(3, dtype=np.float64)
            span = periodic_box.astype(np.float64).copy()
        else:
            lo = pts_cur.min(axis=0)
            hi = pts_cur.max(axis=0)
            span = np.maximum(hi - lo, 1e-12)

        # Estimate initial cube grid resolution along each axis
        dims = np.maximum(1, np.round(span / max(char_cube_size, 1e-12)).astype(np.int64))

        lvl_idx = 0
        while True:
            n_cur = S_cur.shape[0]
            diag_cur = S_cur.diagonal().astype(np.float64)
            dinv_32 = torch.as_tensor(
                1.0 / np.maximum(diag_cur, 1e-15), dtype=torch.float32, device=device
            )

            if n_cur <= max_coarse_n or lvl_idx >= 6:
                S_dense = torch.as_tensor(S_cur.toarray(), dtype=torch.float64, device=device)
                L_chol = torch.linalg.cholesky(S_dense)
                S_inv64 = torch.cholesky_inverse(L_chol)
                self.levels.append(
                    {
                        "is_coarse": True,
                        "n": n_cur,
                        "chol64": L_chol,
                        "S_inv64": S_inv64,
                        "S_inv32": S_inv64.float(),
                    }
                )
                break

            # Geometric bin aggregation along current `dims`
            rel = np.clip((pts_cur - lo[None, :]) / span[None, :], 0.0, 1.0 - 1e-12)
            ijk = np.floor(rel * dims[None, :]).astype(np.int64)
            ijk = np.clip(ijk, 0, dims[None, :] - 1)
            raw_cid = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
            uniq, inv = np.unique(raw_cid, return_inverse=True)
            n_next = len(uniq)

            # Ensure meaningful coarsening (at least 2x reduction)
            if n_next >= int(0.75 * n_cur):
                dims = np.maximum(1, dims // 2)
                ijk = np.clip(np.floor(rel * dims[None, :]).astype(np.int64), 0, dims[None, :] - 1)
                raw_cid = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
                uniq, inv = np.unique(raw_cid, return_inverse=True)
                n_next = len(uniq)
                if n_next >= int(0.85 * n_cur) or n_next <= 1:
                    S_dense = torch.as_tensor(S_cur.toarray(), dtype=torch.float64, device=device)
                    L_chol = torch.linalg.cholesky(S_dense)
                    S_inv64 = torch.cholesky_inverse(L_chol)
                    self.levels.append(
                        {
                            "is_coarse": True,
                            "n": n_cur,
                            "chol64": L_chol,
                            "S_inv64": S_inv64,
                            "S_inv32": S_inv64.float(),
                        }
                    )
                    break

            P0 = sp.csr_matrix(
                (np.ones(n_cur, dtype=np.float64), (np.arange(n_cur, dtype=np.int32), inv.astype(np.int32))),
                shape=(n_cur, n_next),
            )
            # Jacobi-smoothed prolongation: P_s = (I - omega_p * D^{-1} S) P0.
            # Since lambda(D^{-1} S) in (0, 2], omega_p=0.45 guarantees lambda(I - omega_p D^{-1} S) >= 0.1 > 0,
            # preserving full column rank and strict SPD Galerkin coarse operators.
            if smooth_omega_p > 0.0:
                dinv_sp = sp.diags(1.0 / np.maximum(diag_cur, 1e-15))
                P_s = (P0 - smooth_omega_p * (dinv_sp @ (S_cur @ P0))).tocsr()
            else:
                P_s = P0
            R_s = P_s.T.tocsr()
            S_next = (R_s @ S_cur @ P_s).tocsr()
            S_next = 0.5 * (S_next + S_next.T)  # enforce exact numerical symmetry

            cnt = np.bincount(inv, minlength=n_next).astype(np.float64)
            pts_next = np.column_stack(
                [np.bincount(inv, weights=pts_cur[:, d], minlength=n_next) / cnt for d in range(3)]
            )

            lvl_entry: Dict[str, object] = {
                "is_coarse": False,
                "is_fine": (lvl_idx == 0),
                "n": n_cur,
                "n_next": n_next,
                "dinv32": dinv_32,
                "P32": _sp_to_torch_csr(P_s, torch.float32, device),
                "R32": _sp_to_torch_csr(R_s, torch.float32, device),
                "P_sp": P_s,
                "R_sp": R_s,
            }
            if lvl_idx > 0:
                lvl_entry["A32"] = _sp_to_torch_csr(S_cur, torch.float32, device)
            self.levels.append(lvl_entry)

            S_cur = S_next
            pts_cur = pts_next
            dims = np.maximum(1, np.ceil(dims / 2.0).astype(np.int64))
            lvl_idx += 1

        self._init_vcycle_graph()

    def _init_vcycle_graph(self) -> None:
        """Disable CUDA graph capture (PyTorch 2.0 cuSPARSE CSR workspace is not graph-capturable)."""
        self._vc_graph = None
        self._vc_in = None
        self._vc_out = None

    def build_rescaled_copy(self, S_new_fine: sp.csr_matrix) -> "_MultigridHierarchyGPU":
        """Reuse the existing prolongation hierarchy `P_s` for a modified SPD matrix (e.g. nu > 0)."""
        obj = object.__new__(_MultigridHierarchyGPU)
        obj.device = self.device
        obj.n_fine = self.n_fine
        (
            obj.fine_diag_64,
            obj.fine_nbr_idx,
            obj.fine_nbr_val_64,
            obj.fine_dinv_32,
            obj.fine_nbr_val_32,
        ) = _build_fine_ellpack(S_new_fine, self.device)
        obj.fine_diag_32 = obj.fine_diag_64.float()
        obj._pad64 = torch.zeros(self.n_fine + 1, dtype=torch.float64, device=self.device)
        obj._pad32 = torch.zeros(self.n_fine + 1, dtype=torch.float32, device=self.device)
        obj.levels = []

        S_cur = S_new_fine.tocsr()
        for idx, base_lvl in enumerate(self.levels):
            if base_lvl["is_coarse"]:
                S_dense = torch.as_tensor(S_cur.toarray(), dtype=torch.float64, device=self.device)
                L_chol = torch.linalg.cholesky(S_dense)
                S_inv64 = torch.cholesky_inverse(L_chol)
                obj.levels.append(
                    {
                        "is_coarse": True,
                        "n": S_cur.shape[0],
                        "chol64": L_chol,
                        "S_inv64": S_inv64,
                        "S_inv32": S_inv64.float(),
                    }
                )
                break
            diag_cur = S_cur.diagonal().astype(np.float64)
            dinv_32 = torch.as_tensor(
                1.0 / np.maximum(diag_cur, 1e-15), dtype=torch.float32, device=self.device
            )
            P_s = base_lvl["P_sp"]
            R_s = base_lvl["R_sp"]
            entry: Dict[str, object] = {
                "is_coarse": False,
                "is_fine": (idx == 0),
                "n": S_cur.shape[0],
                "n_next": base_lvl["n_next"],
                "dinv32": dinv_32,
                "P32": base_lvl["P32"],
                "R32": base_lvl["R32"],
                "P_sp": P_s,
                "R_sp": R_s,
            }
            if idx > 0:
                entry["A32"] = _sp_to_torch_csr(S_cur, torch.float32, self.device)
            obj.levels.append(entry)
            S_next = (R_s @ S_cur @ P_s).tocsr()
            S_cur = 0.5 * (S_next + S_next.T)
        obj._init_vcycle_graph()
        return obj

    def _matvec_fine64(self, x: torch.Tensor) -> torch.Tensor:
        return _ell_matvec(x, self.fine_diag_64, self.fine_nbr_idx, self.fine_nbr_val_64, self._pad64)

    def _matvec_fine32(self, x: torch.Tensor) -> torch.Tensor:
        return _ell_matvec(x, self.fine_diag_32, self.fine_nbr_idx, self.fine_nbr_val_32, self._pad32)

    def _vcycle32_eager(self, lvl_idx: int, b: torch.Tensor) -> torch.Tensor:
        L = self.levels[lvl_idx]
        if L["is_coarse"]:
            return torch.mv(L["S_inv32"], b)

        dinv = L["dinv32"]
        is_fine = L["is_fine"]
        omega = 0.67

        # Symmetric damped Jacobi pre-smoothing (1 step on fine level, 2 on tiny coarse levels)
        x = omega * dinv * b
        if not is_fine:
            x = x + omega * dinv * (b - torch.mv(L["A32"], x))

        # Residual and smoothed restriction
        Ax = self._matvec_fine32(x) if is_fine else torch.mv(L["A32"], x)
        rc = torch.mv(L["R32"], b - Ax)

        # Recursive coarse correction
        ec = self._vcycle32_eager(lvl_idx + 1, rc)
        x = x + torch.mv(L["P32"], ec)

        # Symmetric post-smoothing
        Ax = self._matvec_fine32(x) if is_fine else torch.mv(L["A32"], x)
        x = x + omega * dinv * (b - Ax)
        if not is_fine:
            x = x + omega * dinv * (b - torch.mv(L["A32"], x))
        return x

    def _vcycle32(self, lvl_idx: int, b: torch.Tensor) -> torch.Tensor:
        if lvl_idx == 0 and self._vc_graph is not None:
            self._vc_in.copy_(b)
            self._vc_graph.replay()
            return self._vc_out
        return self._vcycle32_eager(lvl_idx, b)

    def solve(
        self,
        rhs: torch.Tensor,
        rtol: float = 1e-8,
        maxiter: int = 80,
        x0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Solve S x = rhs in float64 via MG-PCG (or exact Cholesky if single-level)."""
        if len(self.levels) == 1 and self.levels[0]["is_coarse"]:
            sol = torch.cholesky_solve(rhs.unsqueeze(1), self.levels[0]["chol64"]).squeeze(1)
            return sol, 1

        bnorm = float(torch.linalg.norm(rhs).item())
        if bnorm <= 1e-30:
            return torch.zeros_like(rhs), 0

        if x0 is not None:
            x = x0.clone()
            r = rhs - self._matvec_fine64(x)
        else:
            x = torch.zeros_like(rhs)
            r = rhs.clone()

        target = rtol * bnorm
        r_norm = float(torch.linalg.norm(r).item())
        if r_norm <= target:
            return x, 0

        z = self._vcycle32(0, r.float()).double()
        p = z.clone()
        rz = torch.dot(r, z)

        check_stride = 2 if rtol >= 1e-3 else (3 if rtol >= 1e-7 else 4)
        for it in range(1, maxiter + 1):
            Ap = self._matvec_fine64(p)
            pAp = torch.dot(p, Ap)
            alpha = rz / (pAp + 1e-300)
            x = x + alpha * p
            r = r - alpha * Ap

            # Check convergence in blocks to minimize host-device synchronization
            if it % check_stride == 0 or it == maxiter:
                r_norm = float(torch.linalg.norm(r).item())
                if r_norm <= target or not math.isfinite(r_norm):
                    return x, it

            z = self._vcycle32(0, r.float()).double()
            rz_new = torch.dot(r, z)
            beta = rz_new / (rz + 1e-300)
            p = z + beta * p
            rz = rz_new

        return x, maxiter


class GPUSaddlePointSolverCache3D(SaddlePointSolverCache3D):
    """CUDA-accelerated drop-in replacement for `SaddlePointSolverCache3D`.

    Inherits CPU fallback methods from `SaddlePointSolverCache3D` (lazily skipping
    CPU SuperLU when `lazy_cpu=True` so large meshes like N_c=28 never run CPU LU)
    and implements exact float64 GPU forward Newton-Schur, Hodge projection, and
    matrix-free IFT adjoint solves.
    """

    def __init__(
        self,
        ops: DECOperators3D,
        device: Optional[torch.device] = None,
        max_cache_size: int = 8,
        max_coarse_n: int = 1024,
        smooth_omega_p: float = 0.45,
        lazy_cpu: bool = True,
    ):
        self.ops = ops
        self.device = torch.device("cuda") if device is None else torch.device(device)
        self.direct_limit = 0 if lazy_cpu else 150_000
        self.max_cache_size = max(1, int(max_cache_size))
        self.direct_adjoint_limit = 4_000
        self._const_cache: OrderedDict = OrderedDict()
        self._gpu_visc_cache: OrderedDict[Tuple[float, float], Tuple[torch.Tensor, _MultigridHierarchyGPU]] = OrderedDict()

        mesh = ops.mesh
        star2_inv_free = ops.star2_inv[ops.free_faces]
        self._S_unit = (ops.d2_free @ sp.diags(star2_inv_free) @ ops.d2_free_T).tocsc()
        self._S_unit_lu = None
        if not lazy_cpu and ops.d2_free.shape[0] <= 150_000:
            import scipy.sparse.linalg as spla
            self._S_unit_lu = spla.splu(self._S_unit)

        # Build GPU MG hierarchy for S_unit
        tet_cc_free = mesh.tet_circumcenters[ops.free_pressure_tets]
        char_cube_size = float((12.0 * np.median(mesh.tet_volumes)) ** (1.0 / 3.0))
        self._mg_unit = _MultigridHierarchyGPU(
            S_fine=self._S_unit.tocsr(),
            tet_coords=tet_cc_free,
            char_cube_size=char_cube_size,
            device=self.device,
            max_coarse_n=max_coarse_n,
            smooth_omega_p=smooth_omega_p,
            periodic_box=mesh.periodic_box,
        )

        # Fast GPU incidence tables for d2_free and d2_free_T (no CSR needed!)
        self.n_faces = mesh.n_faces
        self.n_tets = mesh.n_tets
        self.n_edges = mesh.n_edges
        self.n_free = len(ops.free_faces)
        self.n_pres = len(ops.free_pressure_tets)

        self.free_faces_t = torch.as_tensor(ops.free_faces, dtype=torch.long, device=self.device)
        self.fixed_faces_t = torch.as_tensor(ops.fixed_faces, dtype=torch.long, device=self.device)
        self.fixed_vals_t = torch.as_tensor(ops.fixed_flux_values, dtype=torch.float64, device=self.device)
        self.free_pres_t = torch.as_tensor(ops.free_pressure_tets, dtype=torch.long, device=self.device)

        self.star2_t = torch.as_tensor(ops.star2, dtype=torch.float64, device=self.device)
        self.star2_inv_t = torch.as_tensor(ops.star2_inv, dtype=torch.float64, device=self.device)
        self.star2_free_t = self.star2_t[self.free_faces_t]
        self.star2_inv_free_t = self.star2_inv_t[self.free_faces_t]
        self.L_visc_diag_free_t = torch.as_tensor(
            ops.L_visc_diag[ops.free_faces], dtype=torch.float64, device=self.device
        )
        self.open_pressure_rhs_t = torch.as_tensor(
            ops.open_pressure_rhs, dtype=torch.float64, device=self.device
        )

        # Full tet->face incidence (N_t, 4) for d2 @ F
        self.tet_faces_t = torch.as_tensor(mesh.tet_faces, dtype=torch.long, device=self.device)
        self.tet_face_signs_t = torch.as_tensor(mesh.tet_face_signs, dtype=torch.float64, device=self.device)

        # Fast face->tet table for d2_T @ P (using dummy index N_t holding 0.0 for boundary/pinned)
        # For each face f: (d2_T @ P)_f = s0 * P[t0] + s1 * P[t1]
        face_t0 = mesh.face_tets[:, 0].astype(np.int64).copy()
        face_t1 = mesh.face_tets[:, 1].astype(np.int64).copy()
        # Outward sign of face f in t0 and t1 directly from d2
        d2_coo = ops.d2.tocoo()
        s0 = np.zeros(self.n_faces, dtype=np.float64)
        s1 = np.zeros(self.n_faces, dtype=np.float64)
        # Map (tet, face) -> sign using face_tets slots
        match0 = d2_coo.row == face_t0[d2_coo.col]
        s0[d2_coo.col[match0]] = d2_coo.data[match0]
        match1 = (face_t1[d2_coo.col] >= 0) & (d2_coo.row == face_t1[d2_coo.col])
        s1[d2_coo.col[match1]] = d2_coo.data[match1]

        face_t1_safe = np.where(face_t1 >= 0, face_t1, self.n_tets)
        self._face_t0_t = torch.as_tensor(face_t0, dtype=torch.long, device=self.device)
        self._face_t1_t = torch.as_tensor(face_t1_safe, dtype=torch.long, device=self.device)
        self._face_s0_t = torch.as_tensor(s0, dtype=torch.float64, device=self.device)
        self._face_s1_t = torch.as_tensor(s1, dtype=torch.float64, device=self.device)
        self._P_pad = torch.zeros(self.n_tets + 1, dtype=torch.float64, device=self.device)

        # Pre-warm TorchDECCache on GPU float64
        self._tc64 = get_torch_dec_cache(ops, self.device, torch.float64)

    # ------------------------------------------------------------------
    # Fast GPU DEC linear primitives
    # ------------------------------------------------------------------

    def apply_d2_full_gpu(self, F_full: torch.Tensor) -> torch.Tensor:
        """Compute d2 @ F_full -> (N_t,)."""
        return torch.sum(self.tet_face_signs_t * F_full[self.tet_faces_t], dim=1)

    def apply_d2_free_gpu(self, v_free: torch.Tensor) -> torch.Tensor:
        """Compute d2_free @ v_free -> (N_p_free,)."""
        v_full = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
        v_full[self.free_faces_t] = v_free
        return self.apply_d2_full_gpu(v_full)[self.free_pres_t]

    def apply_d2_T_full_gpu(self, P_full: torch.Tensor) -> torch.Tensor:
        """Compute d2^T @ P_full -> (N_f,)."""
        self._P_pad[: self.n_tets] = P_full
        self._P_pad[self.n_tets] = 0.0
        return self._face_s0_t * self._P_pad[self._face_t0_t] + self._face_s1_t * self._P_pad[self._face_t1_t]

    def apply_d2_free_T_gpu(self, P_free: torch.Tensor) -> torch.Tensor:
        """Compute d2_free^T @ P_free -> (N_free,)."""
        self._P_pad.zero_()
        self._P_pad[self.free_pres_t] = P_free
        out_full = self._face_s0_t * self._P_pad[self._face_t0_t] + self._face_s1_t * self._P_pad[self._face_t1_t]
        return out_full[self.free_faces_t]

    def _get_visc_mg(self, h: float, nu: float) -> Tuple[torch.Tensor, _MultigridHierarchyGPU, bool]:
        if nu == 0.0:
            A_inv = torch.full((self.n_free,), h, dtype=torch.float64, device=self.device)
            return A_inv, self._mg_unit, True

        key = (round(float(h), 10), round(float(nu), 10))
        if key in self._gpu_visc_cache:
            self._gpu_visc_cache.move_to_end(key)
            A_inv, mg = self._gpu_visc_cache[key]
            return A_inv, mg, False

        A_diag_np = (1.0 / h) + 0.5 * nu * self.ops.L_visc_diag[self.ops.free_faces]
        A_inv_np = 1.0 / A_diag_np
        s2i_free = self.ops.star2_inv[self.ops.free_faces]
        S_nu = (self.ops.d2_free @ sp.diags(A_inv_np * s2i_free) @ self.ops.d2_free_T).tocsr()
        mg = self._mg_unit.build_rescaled_copy(S_nu)
        A_inv_t = torch.as_tensor(A_inv_np, dtype=torch.float64, device=self.device)
        self._gpu_visc_cache[key] = (A_inv_t, mg)
        while len(self._gpu_visc_cache) > self.max_cache_size:
            self._gpu_visc_cache.popitem(last=False)
        return A_inv_t, mg, False

    def solve_const_A_gpu(
        self,
        R_F_free: torch.Tensor,
        R_P_free: torch.Tensor,
        h: float,
        nu: float = 0.0,
        cg_tol: float = 1e-8,
        dP_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tier-1 constant-A Schur complement solve on GPU."""
        A_inv, mg, is_unit = self._get_visc_mg(h, nu)
        rhs_P = -self.apply_d2_free_gpu(A_inv * R_F_free) + R_P_free
        x0 = (dP_init * h) if (dP_init is not None and is_unit) else dP_init
        dP_free, _ = mg.solve(rhs_P, rtol=cg_tol, maxiter=100, x0=x0)
        if is_unit:
            dP_free = dP_free / h
        dF_free = A_inv * (-R_F_free - self.star2_inv_free_t * self.apply_d2_free_T_gpu(dP_free))
        return dF_free, dP_free

    # ------------------------------------------------------------------
    # Exact GPU Helmholtz-Hodge Projection & Exact Metric Adjoint
    # ------------------------------------------------------------------

    def project_div_free_gpu(self, F_t: torch.Tensor, cg_tol: float = 1e-11) -> torch.Tensor:
        """Exact DEC Helmholtz-Hodge projection on GPU."""
        F_out = F_t.to(device=self.device, dtype=torch.float64).clone()
        if len(self.ops.fixed_faces) > 0:
            F_out[self.fixed_faces_t] = self.fixed_vals_t
        div_free = self.apply_d2_full_gpu(F_out)[self.free_pres_t]
        if float(torch.max(torch.abs(div_free)).item()) < 1e-15:
            return F_out
        phi_free, _ = self._mg_unit.solve(div_free, rtol=cg_tol, maxiter=120)
        F_out[self.free_faces_t] = F_out[self.free_faces_t] - self.star2_inv_free_t * self.apply_d2_free_T_gpu(phi_free)
        return F_out

    def project_div_free_vjp_gpu(self, grad_out_t: torch.Tensor, cg_tol: float = 1e-11) -> torch.Tensor:
        """Exact Euclidean VJP of DEC Helmholtz-Hodge projection on GPU."""
        g_out = grad_out_t.to(device=self.device, dtype=torch.float64)
        grad_in = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
        g_free = g_out[self.free_faces_t]
        if float(torch.max(torch.abs(g_free)).item()) < 1e-30:
            return grad_in
        weighted_div = self.apply_d2_free_gpu(self.star2_inv_free_t * g_free)
        psi_free, _ = self._mg_unit.solve(weighted_div, rtol=cg_tol, maxiter=120)
        grad_in[self.free_faces_t] = g_free - self.apply_d2_free_T_gpu(psi_free)
        return grad_in

    # ------------------------------------------------------------------
    # Exact Matrix-Free GPU Advection VJP: J_adv(F)^T @ lam
    # ------------------------------------------------------------------

    def advection_vjp_gpu(
        self,
        F_full: torch.Tensor,
        lam_full: torch.Tensor,
        omega_full: Optional[torch.Tensor] = None,
        include_vorticity_term: bool = True,
    ) -> torch.Tensor:
        """Exact matrix-free VJP `J_adv(F)^T @ lam_full` on GPU (O(N_t), zero sparse matrix).

        If `include_vorticity_term=False`, returns `K(omega)^T @ lam_full` only.
        """
        tc = self._tc64
        if omega_full is None:
            omega_full = compute_vorticity_3d(self.ops, F_full)

        lam_tilde = tc.star2_inv * lam_full
        base_w = tc.adv_sa * tc.adv_sb * tc.adv_weight

        # Term 1: K(omega)^T @ lam_full
        pair_coeff = base_w * omega_full[tc.adv_edge]
        out = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
        out.index_add_(0, tc.adv_fa, pair_coeff * lam_tilde[tc.adv_fb])
        out.index_add_(0, tc.adv_fb, -pair_coeff * lam_tilde[tc.adv_fa])

        if not include_vorticity_term:
            return out

        # Term 2: curl_op^T @ (M_omega(F)^T @ lam_full)
        edge_contrib = base_w * (
            lam_tilde[tc.adv_fb] * F_full[tc.adv_fa]
            - lam_tilde[tc.adv_fa] * F_full[tc.adv_fb]
        )
        vort_adj = torch.zeros(self.n_edges, dtype=torch.float64, device=self.device)
        vort_adj.index_add_(0, tc.adv_edge, edge_contrib)
        scaled_vort_adj = tc.edge_vort_scale * vort_adj

        d1_vort = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
        for local_e in range(3):
            d1_vort = d1_vort + tc.face_edge_signs[:, local_e] * scaled_vort_adj[tc.face_edges[:, local_e]]
        return out + tc.star2 * d1_vort

    def advection_vorticity_vjp_gpu(self, F_bar: torch.Tensor, lam_full: torch.Tensor) -> torch.Tensor:
        """Compute `curl_op^T @ (M_omega(F_bar)^T @ lam_full)` for Hybrid Linear backward."""
        tc = self._tc64
        lam_tilde = tc.star2_inv * lam_full
        base_w = tc.adv_sa * tc.adv_sb * tc.adv_weight
        edge_contrib = base_w * (
            lam_tilde[tc.adv_fb] * F_bar[tc.adv_fa]
            - lam_tilde[tc.adv_fa] * F_bar[tc.adv_fb]
        )
        vort_adj = torch.zeros(self.n_edges, dtype=torch.float64, device=self.device)
        vort_adj.index_add_(0, tc.adv_edge, edge_contrib)
        scaled_vort_adj = tc.edge_vort_scale * vort_adj
        d1_vort = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
        for local_e in range(3):
            d1_vort = d1_vort + tc.face_edge_signs[:, local_e] * scaled_vort_adj[tc.face_edges[:, local_e]]
        return tc.star2 * d1_vort

    # ------------------------------------------------------------------
    # GPU Forward Nonlinear & Hybrid Solvers
    # ------------------------------------------------------------------

    def _eval_residual_gpu(
        self,
        scheme: str,
        F_n: torch.Tensor,
        F: torch.Tensor,
        P_mult: torch.Tensor,
        h: float,
        nu: float,
        adv_Fn: Optional[torch.Tensor],
        body_force: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        F_bar = 0.5 * (F_n + F)
        if scheme == "midpoint":
            adv_term = advection_3d(self.ops, F_bar)
        elif scheme == "variational":
            adv_term = 0.5 * adv_Fn + 0.5 * advection_3d(self.ops, F)
        else:
            raise ValueError(f"Unsupported nonlinear scheme: {scheme!r}")

        R_F = (
            (F - F_n) / h
            + adv_term
            + self.star2_inv_t * self.apply_d2_T_full_gpu(P_mult)
            + self.open_pressure_rhs_t
        )
        if nu > 0.0:
            R_F = R_F + nu * viscous_laplacian_3d(self.ops, F_bar)
        if body_force is not None:
            R_F = R_F - body_force
        R_P = self.apply_d2_full_gpu(F)
        return R_F, R_P

    def solve_nonlinear_forward_gpu(
        self,
        scheme: str,
        F_n: torch.Tensor,
        P_init: Optional[torch.Tensor],
        h: float,
        nu: float,
        tol: float,
        max_iters: int,
        body_force: Optional[torch.Tensor],
    ) -> Tuple[bool, torch.Tensor, torch.Tensor, int, float, float, str]:
        """Run GPU Tier-1 const_A Newton-Schur with adaptive Eisenstat-Walker CG tolerance."""
        F_n = F_n.to(device=self.device, dtype=torch.float64)
        bf = None if body_force is None else body_force.to(device=self.device, dtype=torch.float64)
        adv_Fn = advection_3d(self.ops, F_n) if scheme == "variational" else None

        F = F_n.clone()
        if len(self.ops.fixed_faces) > 0:
            F[self.fixed_faces_t] = self.fixed_vals_t
        if P_init is None:
            P_mult = torch.zeros(self.n_tets, dtype=torch.float64, device=self.device)
        else:
            P_mult = P_init.to(device=self.device, dtype=torch.float64).clone()

        best_res = float("inf")
        stall_count = 0
        # Adaptive inner CG tolerance cap: tight enough never to slow outer convergence
        base_cg_tol = min(2e-3, max(1e-12, 0.1 * tol)) if tol <= 1e-9 else 5e-3

        for it in range(1, max_iters + 1):
            R_F, R_P = self._eval_residual_gpu(scheme, F_n, F, P_mult, h, nu, adv_Fn, bf)
            R_F_free = R_F[self.free_faces_t]
            R_P_free = R_P[self.free_pres_t]

            res_F_inf = float(torch.max(torch.abs(R_F_free)).item()) if self.n_free > 0 else 0.0
            res_P_inf = float(torch.max(torch.abs(R_P)).item())
            res_inf = max(res_F_inf, res_P_inf)

            if res_inf <= tol:
                return True, F, P_mult, it - 1, res_inf, res_P_inf, "gpu_const_A"
            if not math.isfinite(res_inf):
                return False, F, P_mult, it, res_inf, res_P_inf, "gpu_const_A"

            # Eisenstat-Walker: tighten inner CG solve automatically as Newton nears tolerance
            cg_tol = min(base_cg_tol, max(1e-12, 0.05 * tol / max(res_inf, 1e-30)))
            dF_free, dP_free = self.solve_const_A_gpu(R_F_free, R_P_free, h, nu, cg_tol=cg_tol)
            # Mild relaxation if residual grew (handles high-CFL / stiff steps without CPU fallback)
            omega_step = 0.6 if (it >= 3 and res_inf > best_res) else 1.0
            F[self.free_faces_t] = F[self.free_faces_t] + omega_step * dF_free
            P_mult[self.free_pres_t] = P_mult[self.free_pres_t] + omega_step * dP_free

            if res_inf < 0.95 * best_res:
                best_res = res_inf
                stall_count = 0
            else:
                stall_count += 1
                if it >= 8 and (res_inf > 10.0 * best_res or stall_count >= 10):
                    return False, F, P_mult, it, res_inf, res_P_inf, "gpu_const_A"

        R_F, R_P = self._eval_residual_gpu(scheme, F_n, F, P_mult, h, nu, adv_Fn, bf)
        res_F_inf = float(torch.max(torch.abs(R_F[self.free_faces_t])).item()) if self.n_free > 0 else 0.0
        res_P_inf = float(torch.max(torch.abs(R_P)).item())
        res_inf = max(res_F_inf, res_P_inf)
        return (res_inf <= tol), F, P_mult, max_iters, res_inf, res_P_inf, "gpu_const_A"

    def solve_hybrid_forward_gpu(
        self,
        F_n: torch.Tensor,
        h: float,
        nu: float,
        tol: float,
        body_force: Optional[torch.Tensor],
    ) -> Tuple[bool, torch.Tensor, torch.Tensor, int, float, float, str]:
        """Solve Hybrid Linear saddle-point step on GPU via const_A-preconditioned GMRES."""
        F_n = F_n.to(device=self.device, dtype=torch.float64)
        bf = None if body_force is None else body_force.to(device=self.device, dtype=torch.float64)
        omega_n = compute_vorticity_3d(self.ops, F_n)

        F_0 = F_n.clone()
        if len(self.ops.fixed_faces) > 0:
            F_0[self.fixed_faces_t] = self.fixed_vals_t
        F_bar0 = 0.5 * (F_n + F_0)

        R_F0 = (F_0 - F_n) / h + advection_3d(self.ops, F_bar0, omega=omega_n) + self.open_pressure_rhs_t
        if nu > 0.0:
            R_F0 = R_F0 + nu * viscous_laplacian_3d(self.ops, F_bar0)
        if bf is not None:
            R_F0 = R_F0 - bf
        R_P0 = self.apply_d2_full_gpu(F_0)

        zeros_p = torch.zeros(self.n_pres, dtype=torch.float64, device=self.device)
        cg_tol = min(1e-3, max(1e-12, 0.05 * tol))

        def delta_A_mv(x_free: torch.Tensor) -> torch.Tensor:
            x_full = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
            x_full[self.free_faces_t] = x_free
            out = 0.5 * advection_3d(self.ops, x_full, omega=omega_n)[self.free_faces_t]
            if nu > 0.0:
                visc_all = viscous_laplacian_3d(self.ops, x_full)[self.free_faces_t]
                out = out + 0.5 * nu * (visc_all - self.L_visc_diag_free_t * x_free)
            return out

        rhs_dF, _ = self.solve_const_A_gpu(R_F0[self.free_faces_t], R_P0[self.free_pres_t], h, nu, cg_tol=cg_tol)

        ok, dF_free = self._solve_reduced_linear_gpu(
            rhs=rhs_dF,
            delta_mv=delta_A_mv,
            h=h,
            nu=nu,
            tol=tol,
            sign_corr=1.0,
        )
        if not ok:
            return False, F_0, torch.zeros(self.n_tets, dtype=torch.float64, device=self.device), 1, float("inf"), float("inf"), "gpu_hybrid"

        F_new = F_0.clone()
        F_new[self.free_faces_t] = F_new[self.free_faces_t] + dF_free
        # Recover exact pressure multiplier P_free from S_unit @ P_free = -d2_free @ R_F_noP_free
        F_bar = 0.5 * (F_n + F_new)
        R_F_noP = (F_new - F_n) / h + advection_3d(self.ops, F_bar, omega=omega_n) + self.open_pressure_rhs_t
        if nu > 0.0:
            R_F_noP = R_F_noP + nu * viscous_laplacian_3d(self.ops, F_bar)
        if bf is not None:
            R_F_noP = R_F_noP - bf
        rhs_P_exact = -self.apply_d2_free_gpu(R_F_noP[self.free_faces_t])
        P_free, _ = self._mg_unit.solve(rhs_P_exact, rtol=min(1e-10, tol), maxiter=120)
        P_mult = torch.zeros(self.n_tets, dtype=torch.float64, device=self.device)
        P_mult[self.free_pres_t] = P_free

        R_F = R_F_noP + self.star2_inv_t * self.apply_d2_T_full_gpu(P_mult)
        R_P = self.apply_d2_full_gpu(F_new)
        res_F_inf = float(torch.max(torch.abs(R_F[self.free_faces_t])).item()) if self.n_free > 0 else 0.0
        res_P_inf = float(torch.max(torch.abs(R_P)).item())
        res_inf = max(res_F_inf, res_P_inf)
        return (res_inf <= max(tol * 10.0, 1e-8)), F_new, P_mult, 1, res_inf, res_P_inf, "gpu_hybrid"

    # ------------------------------------------------------------------
    # Shared Richardson + Restarted GPU GMRES for (I + P_0 delta_A) x = rhs
    # ------------------------------------------------------------------

    def _solve_reduced_linear_gpu(
        self,
        rhs: torch.Tensor,
        delta_mv,
        h: float,
        nu: float,
        tol: float,
        sign_corr: float = 1.0,
        max_rich: int = 16,
        gmres_restart: int = 25,
        gmres_max_restarts: int = 4,
    ) -> Tuple[bool, torch.Tensor]:
        """Solve `x + sign_corr * P_0(delta_mv(x)) = rhs` via Richardson + GPU GMRES.

        Here `P_0(v)` is computed via `solve_const_A_gpu(-v, 0)` (which solves M_0 u = +v).
        Note that:
          - For the adjoint system `x + P_0(delta_A_tilde x) = rhs`: `sign_corr = +1.0`.
          - For Hybrid forward `x + P_0(delta_A x) = rhs`: `sign_corr = +1.0` when
            `solve_const_A_gpu(-pert, 0)` returns `+M_0^{-1} pert`.
        """
        zeros_p = torch.zeros(self.n_pres, dtype=torch.float64, device=self.device)
        rhs_norm = float(torch.linalg.norm(rhs).item())
        rhs_inf = max(float(torch.max(torch.abs(rhs)).item()), 1e-12)
        if rhs_norm <= 1e-30:
            return True, torch.zeros_like(rhs)

        # Phase 1: Fast Richardson fixed-point iteration
        x = rhs.clone()
        prev_err = float("inf")
        base_cg = min(2e-3, max(1e-12, 0.1 * tol)) if tol <= 1e-8 else 1e-2

        for it in range(1, max_rich + 1):
            pert = delta_mv(x)
            cg_tol = min(base_cg, max(1e-12, 0.1 * tol * rhs_inf / max(prev_err if math.isfinite(prev_err) else rhs_inf, 1e-30)))
            corr, _ = self.solve_const_A_gpu(-pert, zeros_p, h, nu, cg_tol=cg_tol)
            x_next = rhs - sign_corr * corr
            err = float(torch.max(torch.abs(x_next - x)).item())
            if not math.isfinite(err):
                x = rhs.clone()
                break
            x = x_next
            if err <= tol * rhs_inf:
                return True, x
            if it >= 3 and err > 0.72 * prev_err:
                break
            prev_err = err

        # Phase 2: Restarted Arnoldi GMRES directly on GPU
        cg_gmres = min(1e-3, max(1e-12, 0.1 * tol))

        def matvec(v: torch.Tensor) -> torch.Tensor:
            pert = delta_mv(v)
            corr, _ = self.solve_const_A_gpu(-pert, zeros_p, h, nu, cg_tol=cg_gmres)
            return v + sign_corr * corr

        if prev_err > 5.0 * rhs_inf:
            x = rhs.clone()

        for _ in range(gmres_max_restarts):
            r = rhs - matvec(x)
            beta = float(torch.linalg.norm(r).item())
            if not math.isfinite(beta):
                return False, torch.zeros_like(rhs)
            if beta <= tol * rhs_norm:
                return True, x

            V = [r / beta]
            H = np.zeros((gmres_restart + 1, gmres_restart), dtype=np.float64)
            e1 = np.zeros(gmres_restart + 1, dtype=np.float64)
            e1[0] = beta
            k_done = 0

            for k in range(gmres_restart):
                w = matvec(V[k])
                # Modified Gram-Schmidt (2 passes for numerical orthogonality)
                for _pass in range(2):
                    for j in range(k + 1):
                        hij = float(torch.dot(w, V[j]).item())
                        H[j, k] += hij
                        w = w - hij * V[j]
                h_next = float(torch.linalg.norm(w).item())
                H[k + 1, k] = h_next
                k_done = k + 1
                if h_next > 1e-14:
                    V.append(w / h_next)
                else:
                    break

                # Solve small least-squares problem on CPU (tiny <= 26x25)
                y, _, _, _ = np.linalg.lstsq(H[: k_done + 1, :k_done], e1[: k_done + 1], rcond=None)
                res_est = float(np.linalg.norm(H[: k_done + 1, :k_done] @ y - e1[: k_done + 1]))
                if res_est <= tol * rhs_norm:
                    break

            y, _, _, _ = np.linalg.lstsq(H[: k_done + 1, :k_done], e1[: k_done + 1], rcond=None)
            for j in range(k_done):
                x = x + float(y[j]) * V[j]

            r_check = float(torch.linalg.norm(rhs - matvec(x)).item())
            if r_check <= tol * rhs_norm:
                return True, x

        r_final = float(torch.linalg.norm(rhs - matvec(x)).item())
        return (math.isfinite(r_final) and r_final <= max(10.0 * tol, 1e-5) * rhs_norm), x

    # ------------------------------------------------------------------
    # Exact GPU Matrix-Free IFT Adjoint Saddle-Point Solve
    # ------------------------------------------------------------------

    def solve_adjoint_gpu(
        self,
        scheme: str,
        F_n: torch.Tensor,
        F_next: torch.Tensor,
        grad_F_next: Optional[torch.Tensor],
        grad_P_mult: Optional[torch.Tensor],
        h: float,
        nu: float,
        tol: float,
    ) -> Tuple[bool, torch.Tensor]:
        """Solve exact transposed IFT adjoint system on GPU and return `lam_full`."""
        F_n = F_n.to(device=self.device, dtype=torch.float64)
        F_next = F_next.to(device=self.device, dtype=torch.float64)
        F_bar = 0.5 * (F_n + F_next)

        if grad_F_next is None:
            g_F_free = torch.zeros(self.n_free, dtype=torch.float64, device=self.device)
        else:
            g_F_free = grad_F_next.to(device=self.device, dtype=torch.float64)[self.free_faces_t]

        if grad_P_mult is None:
            g_P_free = torch.zeros(self.n_pres, dtype=torch.float64, device=self.device)
        else:
            g_P_free = grad_P_mult.to(device=self.device, dtype=torch.float64)[self.free_pres_t]

        max_rhs = max(
            float(torch.max(torch.abs(g_F_free)).item()) if self.n_free > 0 else 0.0,
            float(torch.max(torch.abs(g_P_free)).item()) if self.n_pres > 0 else 0.0,
        )
        if max_rhs <= 1e-30:
            return True, torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)

        # Precompute vorticity once for the matrix-free VJP
        if scheme == "midpoint":
            F_jac = F_bar
            omega_jac = compute_vorticity_3d(self.ops, F_bar)
            include_vort = True
        elif scheme == "variational":
            F_jac = F_next
            omega_jac = compute_vorticity_3d(self.ops, F_next)
            include_vort = True
        elif scheme == "hybrid":
            F_jac = F_n
            omega_jac = compute_vorticity_3d(self.ops, F_n)
            include_vort = False
        else:
            raise ValueError(f"Unknown scheme: {scheme!r}")

        def delta_A_tilde_mv(v_free: torch.Tensor) -> torch.Tensor:
            lam_probe = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
            lam_probe[self.free_faces_t] = self.star2_free_t * v_free
            adv_t = self.advection_vjp_gpu(
                F_jac, lam_probe, omega_full=omega_jac, include_vorticity_term=include_vort
            )
            out = 0.5 * self.star2_inv_free_t * adv_t[self.free_faces_t]
            if nu > 0.0:
                v_full = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
                v_full[self.free_faces_t] = v_free
                # Since *2^{-1} L_visc^T *2 == L_visc, the *2-conjugated off-diagonal is L_visc - diag(L_visc)
                visc_all = viscous_laplacian_3d(self.ops, v_full)[self.free_faces_t]
                out = out + 0.5 * nu * (visc_all - self.L_visc_diag_free_t * v_free)
            return out

        rhs_v = self.star2_inv_free_t * g_F_free
        cg_rhs = min(1e-3, max(1e-12, 0.1 * tol))
        lam_tilde_rhs, _ = self.solve_const_A_gpu(-rhs_v, -g_P_free, h, nu, cg_tol=cg_rhs)

        ok, lam_tilde = self._solve_reduced_linear_gpu(
            rhs=lam_tilde_rhs,
            delta_mv=delta_A_tilde_mv,
            h=h,
            nu=nu,
            tol=tol,
            sign_corr=1.0,
        )
        if not ok:
            return False, torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)

        lam_full = torch.zeros(self.n_faces, dtype=torch.float64, device=self.device)
        lam_full[self.free_faces_t] = self.star2_free_t * lam_tilde
        return True, lam_full
