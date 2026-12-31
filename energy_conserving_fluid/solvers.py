"""Three-Tier Forward & Exact IFT Adjoint Saddle-Point Linear Solvers.

Implements the Schur-complement saddle-point solvers from Mullen et al. (2009),
Section 3.3 & Eq. (6):
    [ A          *2^{-1} d2^T ] [ dF ] = -[ R_F ]
    [ d2              0       ] [ dP ]    [ R_P ]

Forward tiers:
- Tier 1 (`const_A`): A = (1/h) I + (nu/2) diag(L_visc), pre-factorizing
  S_0 = d2 A^{-1} *2^{-1} d2^T once via sparse LU (or PCG for very large meshes).
  When nu == 0, S_0(h) = h * S_unit, so a single factorization works for all h.
- Tier 2 (`diag_A`): adds the exact diagonal of (1/2) d(Adv)/dF to A and solves
  via CG preconditioned by S_0's LU factor (with direct sparse LU fallback).
- Tier 3 (`full_newton`): exact sparse saddle-point linear solve for arbitrary
  CFL and high viscosity.

Backward IFT adjoint system (exact Euclidean transpose of the saddle-point Jacobian):
    [ A^T               d2^T  ] [ lam ] = [ g_F ]
    [ d2 *2^{-1}         0    ] [ mu  ]   [ g_P ]
Supported via `direct` sparse LU or `schur_gmres` (which uses the Hodge-metric
substitution lam_tilde = *2^{-1} lam to reuse the cached constant-A Schur factor
inside Richardson iteration with automatic restarted GMRES fallback).

Also provides `project_div_free_3d`, the differentiable DEC Helmholtz-Hodge
projection with exact non-uniform metric adjoint Pi_F^T = *2 Pi_F *2^{-1}.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .dec import DECOperators3D
from .tensor_utils import (
    ArrayLike,
    ensure_float_tensor,
    from_numpy_like,
    to_numpy_f64,
)


def _make_jacobi_preconditioner(matrix: sp.csc_matrix) -> spla.LinearOperator:
    """Build a diagonal Jacobi preconditioner LinearOperator for a sparse matrix."""
    diag_inv = 1.0 / np.maximum(matrix.diagonal(), 1e-15)

    def apply_jacobi(vec: np.ndarray) -> np.ndarray:
        return diag_inv * vec

    return spla.LinearOperator(
        shape=matrix.shape,
        matvec=apply_jacobi,
        dtype=np.float64,
    )


def _make_lu_preconditioner(
    lu_factor: spla.SuperLU,
    shape: Tuple[int, int],
    scale: float = 1.0,
) -> spla.LinearOperator:
    """Wrap a cached SuperLU factor as a LinearOperator with optional scalar scaling."""

    def apply_lu(vec: np.ndarray) -> np.ndarray:
        return lu_factor.solve(vec) * scale

    return spla.LinearOperator(
        shape=shape,
        matvec=apply_lu,
        dtype=np.float64,
    )


class SaddlePointSolverCache3D:
    """Caches Schur-complement LU factors and provides forward + IFT adjoint solves."""

    def __init__(
        self,
        ops: DECOperators3D,
        direct_limit: int = 150_000,
        max_cache_size: int = 8,
        direct_adjoint_limit: int = 4_000,
    ):
        self.ops = ops
        self.direct_limit = int(direct_limit)
        self.max_cache_size = max(1, int(max_cache_size))
        self.direct_adjoint_limit = int(direct_adjoint_limit)
        self._const_cache: OrderedDict[
            Tuple[float, float], Tuple[np.ndarray, object]
        ] = OrderedDict()

        # Unit pressure Laplacian S_unit = d2_free @ diag(*2^{-1}) @ d2_free^T.
        # When nu == 0, S_0(h) = h * S_unit, so one factorization serves every step size h.
        star2_inv_free = ops.star2_inv[ops.free_faces]
        self._S_unit = (
            ops.d2_free @ sp.diags(star2_inv_free) @ ops.d2_free_T
        ).tocsc()
        self._S_unit_lu: Optional[spla.SuperLU] = None
        if ops.d2_free.shape[0] <= self.direct_limit:
            self._S_unit_lu = spla.splu(self._S_unit)

    def _get_const_A_factor(self, h: float, nu: float) -> Tuple[np.ndarray, object, bool]:
        """Return (A_inv_free, factor_or_S, is_unit_scaled) for constant diagonal A."""
        ops = self.ops
        if nu == 0.0 and self._S_unit_lu is not None:
            A_inv = np.full(len(ops.free_faces), h, dtype=np.float64)
            return A_inv, self._S_unit_lu, True

        key = (round(float(h), 12), round(float(nu), 12))
        if key in self._const_cache:
            self._const_cache.move_to_end(key)
        else:
            A_diag = (1.0 / h) + 0.5 * nu * ops.L_visc_diag[ops.free_faces]
            A_inv = 1.0 / A_diag
            star2_inv_free = ops.star2_inv[ops.free_faces]
            schur_mat = (
                ops.d2_free @ sp.diags(A_inv * star2_inv_free) @ ops.d2_free_T
            ).tocsc()
            if schur_mat.shape[0] <= self.direct_limit:
                factor: object = spla.splu(schur_mat)
            else:
                factor = schur_mat

            self._const_cache[key] = (A_inv, factor)
            while len(self._const_cache) > self.max_cache_size:
                self._const_cache.popitem(last=False)

        A_inv, factor = self._const_cache[key]
        return A_inv, factor, False

    def _solve_unit_laplacian(self, rhs: np.ndarray, cg_tol: float = 1e-14) -> np.ndarray:
        """Solve S_unit @ phi = rhs via cached LU or Jacobi-preconditioned CG."""
        if self._S_unit_lu is not None:
            return self._S_unit_lu.solve(rhs)

        precond = _make_jacobi_preconditioner(self._S_unit)
        phi, info = spla.cg(
            self._S_unit, rhs, rtol=cg_tol, atol=0.0, maxiter=2000, M=precond
        )
        if info != 0:
            raise RuntimeError(f"PCG failed in unit Laplacian solve (info={info}).")
        return phi

    # -----------------------------------------------------------------------
    # Forward Saddle-Point Tiers (Mullen et al. 2009, Sec. 3.3, Eq. 6)
    # -----------------------------------------------------------------------

    def solve_const_A(
        self,
        R_F_free: np.ndarray,
        R_P_free: np.ndarray,
        h: float,
        nu: float = 0.0,
        cg_tol: float = 1e-12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Tier 1: Solve saddle-point step using constant diagonal A."""
        ops = self.ops
        star2_inv_free = ops.star2_inv[ops.free_faces]
        A_inv, factor, is_unit_scaled = self._get_const_A_factor(h, nu)

        # Eq. (6): (d2 A^{-1} *2^{-1} d2^T) dP = -d2 A^{-1} R_F + R_P
        rhs_P = -(ops.d2_free @ (A_inv * R_F_free)) + R_P_free

        if isinstance(factor, spla.SuperLU):
            dP_free = factor.solve(rhs_P)
            if is_unit_scaled:
                dP_free = dP_free / h
        else:
            schur_mat = factor
            precond = _make_jacobi_preconditioner(schur_mat)
            dP_free, info = spla.cg(
                schur_mat, rhs_P, rtol=cg_tol, atol=0.0, maxiter=2000, M=precond
            )
            if info != 0:
                raise RuntimeError(f"PCG failed in const_A solve (info={info}).")

        # Backsubstitution: dF = A^{-1} (-R_F - *2^{-1} d2^T dP)
        dF_free = A_inv * (-R_F_free - star2_inv_free * (ops.d2_free_T @ dP_free))
        return dF_free, dP_free

    def solve_diag_A(
        self,
        R_F_free: np.ndarray,
        R_P_free: np.ndarray,
        A_diag_free: np.ndarray,
        h: float,
        nu: float = 0.0,
        cg_tol: float = 1e-12,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Tier 2: Solve saddle-point step with diagonal advection Jacobian A_diag_free.

        Returns None if A_diag_free is not strictly positive definite.
        """
        if np.any(A_diag_free <= 1e-12):
            return None

        ops = self.ops
        star2_inv_free = ops.star2_inv[ops.free_faces]
        A_inv = 1.0 / A_diag_free

        schur_mat = (
            ops.d2_free @ sp.diags(A_inv * star2_inv_free) @ ops.d2_free_T
        ).tocsc()
        rhs_P = -(ops.d2_free @ (A_inv * R_F_free)) + R_P_free

        _, base_factor, is_unit_scaled = self._get_const_A_factor(h, nu)
        if isinstance(base_factor, spla.SuperLU):
            precond_scale = (1.0 / h) if is_unit_scaled else 1.0
            precond = _make_lu_preconditioner(
                base_factor, schur_mat.shape, scale=precond_scale
            )
            dP_free, info = spla.cg(
                schur_mat, rhs_P, rtol=cg_tol, atol=0.0, maxiter=200, M=precond
            )
            if info != 0:
                dP_free = spla.spsolve(schur_mat, rhs_P)
        else:
            precond = _make_jacobi_preconditioner(schur_mat)
            dP_free, info = spla.cg(
                schur_mat, rhs_P, rtol=cg_tol, atol=0.0, maxiter=2000, M=precond
            )
            if info != 0:
                return None

        dF_free = A_inv * (-R_F_free - star2_inv_free * (ops.d2_free_T @ dP_free))
        return dF_free, dP_free

    def solve_full_saddle(
        self,
        A_block_free: sp.csc_matrix,
        R_F_free: np.ndarray,
        R_P_free: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Tier 3: Exact sparse saddle-point linear solve on free DOFs."""
        ops = self.ops
        n_free = len(ops.free_faces)
        n_pres = len(ops.free_pressure_tets)

        G_free = (sp.diags(ops.star2_inv[ops.free_faces]) @ ops.d2_free_T).tocsc()
        zero_block = sp.csc_matrix((n_pres, n_pres), dtype=np.float64)

        saddle_mat = sp.bmat(
            [
                [A_block_free, G_free],
                [ops.d2_free, zero_block],
            ],
            format="csc",
        )
        rhs = -np.concatenate([R_F_free, R_P_free])
        sol = spla.spsolve(saddle_mat, rhs)
        return sol[:n_free], sol[n_free:]

    # -----------------------------------------------------------------------
    # Helmholtz-Hodge Projection & Exact Non-Uniform Metric Adjoint
    # -----------------------------------------------------------------------

    def project_div_free_np(self, fluxes_np: np.ndarray) -> np.ndarray:
        """Exact DEC Helmholtz-Hodge projection onto divergence-free fluxes respecting BCs."""
        ops = self.ops
        fluxes_out = np.asarray(fluxes_np, dtype=np.float64).copy()
        if len(ops.fixed_faces) > 0:
            fluxes_out[ops.fixed_faces] = ops.fixed_flux_values

        div_full = np.asarray(ops.d2 @ fluxes_out).ravel()
        div_free = div_full[ops.free_pressure_tets]
        if float(np.max(np.abs(div_free))) < 1e-15:
            return fluxes_out

        phi_free = self._solve_unit_laplacian(div_free)
        star2_inv_free = ops.star2_inv[ops.free_faces]
        fluxes_out[ops.free_faces] = (
            fluxes_out[ops.free_faces] - star2_inv_free * (ops.d2_free_T @ phi_free)
        )
        return fluxes_out

    def project_div_free_vjp_np(self, grad_fluxes_out: np.ndarray) -> np.ndarray:
        """Exact Euclidean vector-Jacobian product (VJP) of `project_div_free_np`.

        On unstructured tetrahedral meshes, *2 varies per face, so
            Pi_F = I - *2^{-1} d2^T S_unit^{-1} d2
        is self-adjoint in the *2 inner product rather than the Euclidean inner product.
        Its exact Euclidean transpose is:
            Pi_F^T g_F = g_F - d2^T S_unit^{-1} (d2 (*2^{-1} g_F)).
        Fixed boundary faces are overwritten by constants in the forward pass, so their
        input gradient is identically zero.
        """
        ops = self.ops
        grad_out = np.asarray(grad_fluxes_out, dtype=np.float64)
        grad_in = np.zeros(ops.mesh.n_faces, dtype=np.float64)

        g_free = grad_out[ops.free_faces]
        if float(np.max(np.abs(g_free))) < 1e-30:
            return grad_in

        star2_inv_free = ops.star2_inv[ops.free_faces]
        weighted_div = ops.d2_free @ (star2_inv_free * g_free)
        psi_free = self._solve_unit_laplacian(weighted_div)
        grad_in[ops.free_faces] = g_free - (ops.d2_free_T @ psi_free)
        return grad_in

    # -----------------------------------------------------------------------
    # Exact IFT Adjoint Saddle-Point Solvers
    # -----------------------------------------------------------------------

    def _solve_adjoint_direct(
        self,
        A_block_free: sp.csc_matrix,
        grad_F_free: np.ndarray,
        grad_P_free: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve J^T [lam; mu] = [g_F; g_P] directly via sparse LU."""
        ops = self.ops
        n_free = len(ops.free_faces)
        n_pres = len(ops.free_pressure_tets)

        star2_inv_free = ops.star2_inv[ops.free_faces]
        G_free_T = (ops.d2_free @ sp.diags(star2_inv_free)).tocsc()
        zero_block = sp.csc_matrix((n_pres, n_pres), dtype=np.float64)

        J_transpose = sp.bmat(
            [
                [A_block_free.T.tocsc(), ops.d2_free_T],
                [G_free_T, zero_block],
            ],
            format="csc",
        )
        rhs = np.concatenate([grad_F_free, grad_P_free])
        sol = spla.spsolve(J_transpose, rhs)
        return sol[:n_free], sol[n_free:]

    def _solve_adjoint_schur_gmres(
        self,
        A_block_free: sp.csc_matrix,
        grad_F_free: np.ndarray,
        grad_P_free: np.ndarray,
        h: float,
        nu: float,
        tol: float,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """Solve J^T [lam; mu] = [g_F; g_P] using cached constant-A Schur factor + GMRES.

        Under the Hodge-metric substitution lam_tilde = *2^{-1} lam, the transposed
        saddle-point system takes the same saddle-point structure as the forward solve:
            [ A_tilde    *2^{-1} d2^T ] [ lam_tilde ] = [ *2^{-1} g_F ]
            [ d2               0      ] [ mu        ]   [ g_P         ]
        where A_tilde = *2^{-1} A^T *2 = A_0 + delta_A_tilde. Left-preconditioning by
        M_0^{-1} (applied via `solve_const_A`) yields the reduced linear equation:
            lam_tilde + P_0(delta_A_tilde @ lam_tilde, 0) = P_0(*2^{-1} g_F, g_P),
        solved via fast Richardson iterations with automatic restarted GMRES fallback.
        """
        ops = self.ops
        n_free = len(ops.free_faces)
        n_pres = len(ops.free_pressure_tets)

        star2_free = ops.star2[ops.free_faces]
        star2_inv_free = ops.star2_inv[ops.free_faces]

        A_tilde = (
            sp.diags(star2_inv_free) @ A_block_free.T @ sp.diags(star2_free)
        ).tocsc()
        A0_diag = (1.0 / h) + 0.5 * nu * ops.L_visc_diag[ops.free_faces]
        delta_A_tilde = (A_tilde - sp.diags(A0_diag)).tocsc()

        rhs_v = star2_inv_free * grad_F_free
        zeros_p = np.zeros(n_pres, dtype=np.float64)

        # solve_const_A solves M_0 @ x = -R, so we negate (rhs_v, grad_P_free)
        lam_tilde_rhs, _ = self.solve_const_A(-rhs_v, -grad_P_free, h, nu, cg_tol=tol)
        rhs_scale = max(float(np.max(np.abs(lam_tilde_rhs))), 1e-12)

        # Phase 1: Fast Richardson fixed-point iteration
        lam_tilde = lam_tilde_rhs.copy()
        prev_err = float("inf")
        converged = False

        for it in range(1, 16):
            pert = delta_A_tilde @ lam_tilde
            corr_x, _ = self.solve_const_A(-pert, zeros_p, h, nu, cg_tol=tol)
            next_lam_tilde = lam_tilde_rhs - corr_x

            err = float(np.max(np.abs(next_lam_tilde - lam_tilde)))
            if not np.isfinite(err):
                lam_tilde = lam_tilde_rhs.copy()
                break

            lam_tilde = next_lam_tilde
            if err <= tol * rhs_scale:
                converged = True
                break
            if it >= 3 and err > 0.72 * prev_err:
                break
            prev_err = err

        # Phase 2: Restarted GMRES fallback if Richardson stalled or diverged
        if not converged:
            def apply_reduced_operator(vec: np.ndarray) -> np.ndarray:
                pert = delta_A_tilde @ vec
                corr_x, _ = self.solve_const_A(-pert, zeros_p, h, nu, cg_tol=tol)
                return vec + corr_x

            linear_op = spla.LinearOperator(
                shape=(n_free, n_free),
                matvec=apply_reduced_operator,
                dtype=np.float64,
            )
            x0 = lam_tilde_rhs if prev_err > 5.0 * rhs_scale else lam_tilde
            lam_tilde, info = spla.gmres(
                linear_op,
                lam_tilde_rhs,
                x0=x0,
                rtol=tol,
                atol=0.0,
                restart=30,
                maxiter=10,
            )
            converged = (info == 0) and bool(np.all(np.isfinite(lam_tilde)))

        if not converged:
            return (
                False,
                np.zeros(n_free, dtype=np.float64),
                np.zeros(n_pres, dtype=np.float64),
            )

        lam_free = star2_free * lam_tilde
        residual_v = rhs_v - (delta_A_tilde @ lam_tilde)
        _, mu_free = self.solve_const_A(-residual_v, -grad_P_free, h, nu, cg_tol=tol)
        return True, lam_free, mu_free

    def solve_adjoint_saddle(
        self,
        A_block_free: sp.csc_matrix,
        grad_F_free: np.ndarray,
        grad_P_free: np.ndarray,
        h: float,
        nu: float = 0.0,
        adjoint_mode: str = "auto",
        tol: float = 1e-12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve the exact IFT adjoint saddle-point system J^T [lam; mu] = [g_F; g_P].

        Parameters
        ----------
        adjoint_mode : {'auto', 'direct', 'schur_gmres'}
            - 'direct': exact sparse LU on J^T.
            - 'schur_gmres': cached constant-A Schur complement + Richardson/GMRES.
            - 'auto': uses 'direct' for small/medium systems or high viscosity, and
              'schur_gmres' (with automatic fallback to 'direct') on large meshes.
        """
        n_free = len(self.ops.free_faces)
        n_pres = len(self.ops.free_pressure_tets)

        max_rhs = 0.0
        if n_free > 0:
            max_rhs = max(max_rhs, float(np.max(np.abs(grad_F_free))))
        if n_pres > 0:
            max_rhs = max(max_rhs, float(np.max(np.abs(grad_P_free))))
        if max_rhs <= 1e-30:
            return np.zeros(n_free, dtype=np.float64), np.zeros(n_pres, dtype=np.float64)

        if adjoint_mode == "direct":
            return self._solve_adjoint_direct(A_block_free, grad_F_free, grad_P_free)

        if adjoint_mode == "schur_gmres":
            ok, lam_free, mu_free = self._solve_adjoint_schur_gmres(
                A_block_free, grad_F_free, grad_P_free, h, nu, tol
            )
            if not ok:
                raise RuntimeError(
                    f"schur_gmres adjoint solve failed to converge "
                    f"(h={h}, nu={nu}, tol={tol})."
                )
            return lam_free, mu_free

        if adjoint_mode == "auto":
            visc_num = 0.0
            if nu > 0.0 and n_free > 0:
                visc_num = nu * h * float(np.max(self.ops.L_visc_diag[self.ops.free_faces]))

            if (n_free + n_pres) <= self.direct_adjoint_limit or visc_num > 1.5:
                return self._solve_adjoint_direct(A_block_free, grad_F_free, grad_P_free)

            ok, lam_free, mu_free = self._solve_adjoint_schur_gmres(
                A_block_free, grad_F_free, grad_P_free, h, nu, tol
            )
            if ok:
                return lam_free, mu_free
            return self._solve_adjoint_direct(A_block_free, grad_F_free, grad_P_free)

        raise ValueError(
            f"Unknown adjoint_mode: {adjoint_mode!r} "
            f"(expected 'auto', 'direct', or 'schur_gmres')."
        )


class _ProjectDivFreeFn(torch.autograd.Function):
    """PyTorch autograd bridge for the exact DEC Helmholtz-Hodge projection."""

    @staticmethod
    def forward(
        ctx,
        fluxes: torch.Tensor,
        cache: SaddlePointSolverCache3D,
    ) -> torch.Tensor:
        ctx.cache = cache
        ctx.ref_dtype = fluxes.dtype
        ctx.ref_device = fluxes.device
        if hasattr(cache, "project_div_free_gpu") and fluxes.device.type == cache.device.type:
            projected = cache.project_div_free_gpu(fluxes.detach())
            return projected.to(dtype=fluxes.dtype, device=fluxes.device)
        fluxes_np = to_numpy_f64(fluxes)
        projected_np = cache.project_div_free_np(fluxes_np)
        return from_numpy_like(projected_np, fluxes)

    @staticmethod
    def backward(ctx, grad_output: Optional[torch.Tensor]):
        if grad_output is None:
            return None, None
        cache = ctx.cache
        if hasattr(cache, "project_div_free_vjp_gpu") and grad_output.device.type == cache.device.type:
            grad_in = cache.project_div_free_vjp_gpu(grad_output.detach())
            return grad_in.to(dtype=ctx.ref_dtype, device=ctx.ref_device), None
        grad_out_np = to_numpy_f64(grad_output)
        grad_in_np = cache.project_div_free_vjp_np(grad_out_np)
        grad_in = torch.as_tensor(
            grad_in_np, dtype=ctx.ref_dtype, device=ctx.ref_device
        )
        return grad_in, None


def project_div_free_3d(
    ops: DECOperators3D,
    fluxes: ArrayLike,
    solver_cache: Optional[SaddlePointSolverCache3D] = None,
) -> torch.Tensor:
    """Differentiable DEC Helmholtz-Hodge projection respecting normal BCs."""
    F_t = ensure_float_tensor(fluxes)
    cache = solver_cache if solver_cache is not None else SaddlePointSolverCache3D(ops)
    return _ProjectDivFreeFn.apply(F_t, cache)
