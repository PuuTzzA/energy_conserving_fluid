"""Differentiable 3D Simplicial Energy-Preserving Time Integrators.

Implements all three Eulerian time integrators from Mullen et al. (2009),
Sections 3.3, 3.4, 3.5 & Appendix B, with exact Implicit Function Theorem (IFT)
reverse-mode differentiation through `torch.autograd.Function`:

1. `ImplicitMidpointIntegrator3D` (Eq. 5 & corrected Eq. 7):
   - Exact kinetic energy preservation for nu = 0 (up to solver tolerance).
   - Exact time reversibility for nu = 0.
   - Unconditionally stable.
2. `VariationalTrapezoidalIntegrator3D` (Sec. 3.4 & Appendix B):
   - Symplectic variational Lie-group integrator (trapezoidal advection).
   - Exact time reversibility and bounded energy oscillations around E_0.
3. `HybridLinearIntegrator3D` (Sec. 3.4):
   - Freezes vorticity omega^n = curl(F^n) for a single linear saddle-point solve
     per step while still conserving kinetic energy exactly when nu = 0.

All three integrators differentiate cleanly with respect to fluxes F^n, body
forces f_ext, kinematic viscosity nu, and time step size h, supporting upstream
loss gradients from both output fluxes F^{n+1} and Bernoulli pressure P^{n+1/2}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .advection import (
    advection_diag_jacobian_3d,
    advection_full_jacobian_3d,
    advection_linear_operator_3d,
    advection_np,
    advection_vorticity_coupling_3d,
    compute_vorticity_np,
    evaluate_kinetic_energy,
)
from .dec import DECOperators3D
from .solvers import SaddlePointSolverCache3D
from .tensor_utils import (
    ArrayLike,
    ScalarLike,
    ensure_float_tensor,
    ensure_scalar_tensor,
    from_numpy_like,
    to_numpy_f64,
)
from .transport import reconstruct_tet_velocities


@dataclass
class StepResult:
    """Result and diagnostics of a single differentiable time integration step."""

    F: torch.Tensor                 # (N_f,) differentiable fluxes at t^{n+1}
    P_bernoulli: torch.Tensor       # (N_t,) differentiable physical Bernoulli pressure
    P_mult: torch.Tensor            # (N_t,) internal Lagrange multiplier (= -P_bernoulli)
    newton_iters: int
    residual_inf: float
    div_inf: float
    energy: torch.Tensor            # scalar differentiable kinetic energy 0.5 * F^T *2 F
    solver_used: str


def _pack_pressure(ops: DECOperators3D, P_free: np.ndarray) -> np.ndarray:
    """Embed free pressure DOFs into a full (N_t,) array (pinned tet stays 0.0)."""
    P_full = np.zeros(ops.mesh.n_tets, dtype=np.float64)
    P_full[ops.free_pressure_tets] = P_free
    return P_full


def _eval_nonlinear_residual_np(
    scheme: str,
    ops: DECOperators3D,
    F_n: np.ndarray,
    F: np.ndarray,
    P_mult: np.ndarray,
    h: float,
    nu: float,
    adv_Fn: Optional[np.ndarray],
    body_force: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate momentum residual R_F and divergence residual R_P for Midpoint/Variational."""
    F_bar = 0.5 * (F_n + F)

    if scheme == "midpoint":
        adv_term = advection_np(ops, F_bar)
    elif scheme == "variational":
        # Uses corrected *2^{-1} Hodge star inverse in pressure term (Erratum 3)
        adv_term = 0.5 * adv_Fn + 0.5 * advection_np(ops, F)
    else:
        raise ValueError(f"Unsupported nonlinear scheme: {scheme!r}")

    R_F = (
        (F - F_n) / h
        + adv_term
        + ops.star2_inv * (ops.d2_T @ P_mult)
        + ops.open_pressure_rhs
    )
    if nu > 0.0:
        # Corrected dissipative sign (Erratum 2): +nu * L_visc @ F_bar inside R_F
        R_F = R_F + nu * (ops.L_visc @ F_bar)
    if body_force is not None:
        R_F = R_F - body_force

    R_P = np.asarray(ops.d2 @ F, dtype=np.float64)
    return R_F, R_P


def _run_nonlinear_newton_tier_np(
    scheme: str,
    tier: str,
    ops: DECOperators3D,
    cache: SaddlePointSolverCache3D,
    F_n: np.ndarray,
    P_init: np.ndarray,
    h: float,
    nu: float,
    tol: float,
    max_iters: int,
    adv_Fn: Optional[np.ndarray],
    body_force: Optional[np.ndarray],
) -> Tuple[bool, np.ndarray, np.ndarray, int, float]:
    """Execute one Newton solver tier (`const_A`, `diag_A`, or `full_newton`)."""
    ff = ops.free_faces
    pf = ops.free_pressure_tets

    F = F_n.copy()
    if len(ops.fixed_faces) > 0:
        F[ops.fixed_faces] = ops.fixed_flux_values
    P_mult = P_init.copy()

    best_res = float("inf")
    stall_count = 0

    for it in range(1, max_iters + 1):
        R_F, R_P = _eval_nonlinear_residual_np(
            scheme, ops, F_n, F, P_mult, h, nu, adv_Fn, body_force
        )
        R_F_free = R_F[ff]
        R_P_free = R_P[pf]

        # Check full R_P (including any gauge-pinned tet 0) in convergence criterion
        res_F_inf = float(np.max(np.abs(R_F_free))) if len(ff) > 0 else 0.0
        res_P_inf = float(np.max(np.abs(R_P)))
        res_inf = max(res_F_inf, res_P_inf)

        if res_inf <= tol:
            return True, F, P_mult, it - 1, res_inf
        if not np.isfinite(res_inf):
            return False, F, P_mult, it, res_inf

        if tier == "const_A":
            dF_free, dP_free = cache.solve_const_A(R_F_free, R_P_free, h, nu)

        elif tier == "diag_A":
            F_jac = 0.5 * (F_n + F) if scheme == "midpoint" else F
            adv_diag = advection_diag_jacobian_3d(ops, F_jac)[ff]
            A_diag = (1.0 / h) + 0.5 * adv_diag + 0.5 * nu * ops.L_visc_diag[ff]
            step_out = cache.solve_diag_A(R_F_free, R_P_free, A_diag, h, nu)
            if step_out is None:
                return False, F, P_mult, it, res_inf
            dF_free, dP_free = step_out

        elif tier == "full_newton":
            F_jac = 0.5 * (F_n + F) if scheme == "midpoint" else F
            J_adv_free = advection_full_jacobian_3d(ops, F_jac)[ff, :][:, ff]
            A_block = (1.0 / h) * sp.eye(len(ff), format="csc") + 0.5 * J_adv_free
            if nu > 0.0:
                A_block = A_block + (0.5 * nu) * ops.L_visc_free
            dF_free, dP_free = cache.solve_full_saddle(A_block, R_F_free, R_P_free)

        else:
            raise ValueError(f"Unknown solver tier: {tier!r}")

        F[ff] = F[ff] + dF_free
        P_mult[pf] = P_mult[pf] + dP_free

        # Early divergence / stagnation detection for approximate tiers
        if tier in ("const_A", "diag_A"):
            if res_inf < 0.95 * best_res:
                best_res = res_inf
                stall_count = 0
            else:
                stall_count += 1
                if it >= 3 and (res_inf > 4.0 * best_res or stall_count >= 5):
                    return False, F, P_mult, it, res_inf

    R_F, R_P = _eval_nonlinear_residual_np(
        scheme, ops, F_n, F, P_mult, h, nu, adv_Fn, body_force
    )
    res_F_inf = float(np.max(np.abs(R_F[ff]))) if len(ff) > 0 else 0.0
    res_P_inf = float(np.max(np.abs(R_P)))
    res_inf = max(res_F_inf, res_P_inf)
    return (res_inf <= tol), F, P_mult, max_iters, res_inf


def _solve_nonlinear_forward_np(
    scheme: str,
    ops: DECOperators3D,
    cache: SaddlePointSolverCache3D,
    F_n: np.ndarray,
    P_init: np.ndarray,
    h: float,
    nu: float,
    tol: float,
    max_iters: int,
    solver_mode: str,
    body_force: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, int, float, float, str]:
    """Run tiered Newton-Schur forward solve for Midpoint or Variational integrator."""
    adv_Fn = advection_np(ops, F_n) if scheme == "variational" else None

    if solver_mode == "auto":
        visc_num = 0.0
        if nu > 0.0 and len(ops.free_faces) > 0:
            visc_num = nu * h * float(np.max(ops.L_visc_diag[ops.free_faces]))
        if visc_num > 1.5:
            tiers = ("full_newton",)
        else:
            tiers = ("const_A", "diag_A", "full_newton")
    else:
        tiers = (solver_mode,)

    last_result = None
    for tier in tiers:
        ok, F_new, P_mult, iters, res_inf = _run_nonlinear_newton_tier_np(
            scheme=scheme,
            tier=tier,
            ops=ops,
            cache=cache,
            F_n=F_n,
            P_init=P_init,
            h=h,
            nu=nu,
            tol=tol,
            max_iters=max_iters,
            adv_Fn=adv_Fn,
            body_force=body_force,
        )
        last_result = (ok, F_new, P_mult, iters, res_inf, tier)
        if ok:
            break

    ok, F_new, P_mult, iters, res_inf, tier_used = last_result
    if not ok:
        raise RuntimeError(
            f"Simplicial {scheme} integrator failed to converge "
            f"(h={h}, nu={nu}, tier={tier_used}, res_inf={res_inf:.3e} > tol={tol:.3e})."
        )

    div_inf = float(np.max(np.abs(ops.d2 @ F_new)))
    return F_new, P_mult, iters, res_inf, div_inf, tier_used


def _solve_hybrid_forward_np(
    ops: DECOperators3D,
    cache: SaddlePointSolverCache3D,
    F_n: np.ndarray,
    h: float,
    nu: float,
    body_force: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, int, float, float, str]:
    """Solve single linear saddle-point system for the Hybrid Linear integrator (Sec. 3.4)."""
    ff = ops.free_faces
    pf = ops.free_pressure_tets

    omega_n = compute_vorticity_np(ops, F_n)
    K_mat = advection_linear_operator_3d(ops, omega_n)

    # Formulate in increment dF = F^{n+1} - F_0 where F_0 obeys fixed boundary fluxes
    F_0 = F_n.copy()
    if len(ops.fixed_faces) > 0:
        F_0[ops.fixed_faces] = ops.fixed_flux_values
    F_bar0 = 0.5 * (F_n + F_0)

    R_F0 = (F_0 - F_n) / h + (K_mat @ F_bar0) + ops.open_pressure_rhs
    if nu > 0.0:
        R_F0 = R_F0 + nu * (ops.L_visc @ F_bar0)
    if body_force is not None:
        R_F0 = R_F0 - body_force
    R_P0 = np.asarray(ops.d2 @ F_0, dtype=np.float64)

    A_block = (1.0 / h) * sp.eye(len(ff), format="csc") + 0.5 * K_mat[ff, :][:, ff]
    if nu > 0.0:
        A_block = A_block + (0.5 * nu) * ops.L_visc_free

    dF_free, P_free = cache.solve_full_saddle(A_block, R_F0[ff], R_P0[pf])

    F_new = F_0.copy()
    F_new[ff] = F_new[ff] + dF_free
    P_mult = _pack_pressure(ops, P_free)

    # Verify residual and divergence diagnostics
    F_bar = 0.5 * (F_n + F_new)
    R_F = (
        (F_new - F_n) / h
        + (K_mat @ F_bar)
        + ops.star2_inv * (ops.d2_T @ P_mult)
        + ops.open_pressure_rhs
    )
    if nu > 0.0:
        R_F = R_F + nu * (ops.L_visc @ F_bar)
    if body_force is not None:
        R_F = R_F - body_force
    R_P = np.asarray(ops.d2 @ F_new, dtype=np.float64)

    res_F_inf = float(np.max(np.abs(R_F[ff]))) if len(ff) > 0 else 0.0
    res_P_inf = float(np.max(np.abs(R_P[pf]))) if len(pf) > 0 else 0.0
    res_inf = max(res_F_inf, res_P_inf)
    div_inf = float(np.max(np.abs(R_P)))

    return F_new, P_mult, 1, res_inf, div_inf, "hybrid_linear"


class _SimplicialStepFn(torch.autograd.Function):
    """PyTorch autograd bridge wrapping a single simplicial DEC step with exact IFT adjoint.

    Differentiates exactly with respect to:
    - fluxes_n   : (N_f,) fluxes F^n
    - body_force : optional (N_f,) external face force f_ext
    - nu_tensor  : scalar kinematic viscosity nu >= 0
    - h_tensor   : scalar time step h > 0

    Supports upstream gradients from both `F_next` and `P_mult` (= -P_bernoulli).
    """

    @staticmethod
    def forward(
        ctx,
        fluxes_n: torch.Tensor,
        body_force: Optional[torch.Tensor],
        nu_tensor: torch.Tensor,
        h_tensor: torch.Tensor,
        ops: DECOperators3D,
        cache: SaddlePointSolverCache3D,
        scheme: str,
        tol: float,
        max_iters: int,
        solver_mode: str,
        adjoint_mode: str,
        adjoint_tol: float,
        P_init_np: Optional[np.ndarray],
        diagnostics_out: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nu_val = float(nu_tensor.detach().cpu().item())
        h_val = float(h_tensor.detach().cpu().item())
        if nu_val < 0.0:
            raise ValueError(f"Viscosity nu must be non-negative, got {nu_val}.")
        if h_val <= 0.0:
            raise ValueError(f"Time step h must be strictly positive, got {h_val}.")

        use_gpu = (
            hasattr(cache, "solve_nonlinear_forward_gpu")
            and fluxes_n.device.type == cache.device.type
            and solver_mode in ("auto", "const_A", "gpu_const_A", "full_newton")
        )
        if use_gpu and fluxes_n.shape == (ops.mesh.n_faces,):
            bf_gpu = None if body_force is None else body_force.detach()
            P_init_gpu = (
                None
                if P_init_np is None
                else torch.as_tensor(P_init_np, dtype=torch.float64, device=cache.device)
            )
            if scheme in ("midpoint", "variational"):
                ok_gpu, F_next_g, P_mult_g, iters, res_inf, div_inf, solver_used = (
                    cache.solve_nonlinear_forward_gpu(
                        scheme=scheme,
                        F_n=fluxes_n.detach(),
                        P_init=P_init_gpu,
                        h=h_val,
                        nu=nu_val,
                        tol=tol,
                        max_iters=max_iters,
                        body_force=bf_gpu,
                    )
                )
            elif scheme == "hybrid":
                ok_gpu, F_next_g, P_mult_g, iters, res_inf, div_inf, solver_used = (
                    cache.solve_hybrid_forward_gpu(
                        F_n=fluxes_n.detach(),
                        h=h_val,
                        nu=nu_val,
                        tol=tol,
                        body_force=bf_gpu,
                    )
                )
            else:
                ok_gpu = False

            if ok_gpu:
                diagnostics_out["newton_iters"] = iters
                diagnostics_out["residual_inf"] = res_inf
                diagnostics_out["div_inf"] = div_inf
                diagnostics_out["solver_used"] = solver_used

                ctx.ops = ops
                ctx.cache = cache
                ctx.scheme = scheme
                ctx.adjoint_mode = adjoint_mode
                ctx.adjoint_tol = adjoint_tol
                ctx.use_gpu = True
                ctx.save_for_backward(
                    fluxes_n.detach().to(device=cache.device, dtype=torch.float64),
                    F_next_g.detach(),
                )
                ctx.F_n_np = None
                ctx.F_next_np = None
                ctx.nu_val = nu_val
                ctx.h_val = h_val
                ctx.flux_meta = (fluxes_n.dtype, fluxes_n.device)
                ctx.body_meta = (
                    None if body_force is None else (body_force.dtype, body_force.device)
                )
                ctx.nu_meta = (nu_tensor.shape, nu_tensor.dtype, nu_tensor.device)
                ctx.h_meta = (h_tensor.shape, h_tensor.dtype, h_tensor.device)

                return (
                    F_next_g.detach().to(dtype=fluxes_n.dtype, device=fluxes_n.device),
                    P_mult_g.detach().to(dtype=fluxes_n.dtype, device=fluxes_n.device),
                )
            if ops.mesh.n_tets > 15_000:
                raise RuntimeError(
                    f"GPU simplicial {scheme} integrator failed to converge on large mesh "
                    f"(n_tets={ops.mesh.n_tets}, h={h_val}, nu={nu_val}, res_inf={res_inf:.3e} > tol={tol:.3e}). "
                    f"Reduce step size h or velocity CFL."
                )

        F_n_np = to_numpy_f64(fluxes_n)
        if F_n_np.shape != (ops.mesh.n_faces,):
            raise ValueError(
                f"Expected fluxes shape ({ops.mesh.n_faces},), got {F_n_np.shape}."
            )

        body_force_np = None
        if body_force is not None:
            body_force_np = to_numpy_f64(body_force)
            if body_force_np.shape != (ops.mesh.n_faces,):
                raise ValueError(
                    f"Expected body_force shape ({ops.mesh.n_faces},), "
                    f"got {body_force_np.shape}."
                )

        if P_init_np is None:
            P_start = np.zeros(ops.mesh.n_tets, dtype=np.float64)
        else:
            P_start = np.asarray(P_init_np, dtype=np.float64)

        if scheme in ("midpoint", "variational"):
            F_next_np, P_mult_np, iters, res_inf, div_inf, solver_used = (
                _solve_nonlinear_forward_np(
                    scheme=scheme,
                    ops=ops,
                    cache=cache,
                    F_n=F_n_np,
                    P_init=P_start,
                    h=h_val,
                    nu=nu_val,
                    tol=tol,
                    max_iters=max_iters,
                    solver_mode=solver_mode,
                    body_force=body_force_np,
                )
            )
        elif scheme == "hybrid":
            F_next_np, P_mult_np, iters, res_inf, div_inf, solver_used = (
                _solve_hybrid_forward_np(
                    ops=ops,
                    cache=cache,
                    F_n=F_n_np,
                    h=h_val,
                    nu=nu_val,
                    body_force=body_force_np,
                )
            )
        else:
            raise ValueError(f"Unknown integration scheme: {scheme!r}")

        diagnostics_out["newton_iters"] = iters
        diagnostics_out["residual_inf"] = res_inf
        diagnostics_out["div_inf"] = div_inf
        diagnostics_out["solver_used"] = solver_used

        # Store only the converged endpoints (O(N_f) memory per step, independent of Newton iters)
        ctx.ops = ops
        ctx.cache = cache
        ctx.scheme = scheme
        ctx.adjoint_mode = adjoint_mode
        ctx.adjoint_tol = adjoint_tol
        ctx.use_gpu = False
        ctx.F_n_gpu = None
        ctx.F_next_gpu = None
        ctx.F_n_np = F_n_np
        ctx.F_next_np = F_next_np
        ctx.nu_val = nu_val
        ctx.h_val = h_val
        ctx.flux_meta = (fluxes_n.dtype, fluxes_n.device)
        ctx.body_meta = (
            None if body_force is None else (body_force.dtype, body_force.device)
        )
        ctx.nu_meta = (nu_tensor.shape, nu_tensor.dtype, nu_tensor.device)
        ctx.h_meta = (h_tensor.shape, h_tensor.dtype, h_tensor.device)

        F_next_t = from_numpy_like(F_next_np, fluxes_n)
        P_mult_t = from_numpy_like(P_mult_np, fluxes_n)
        return F_next_t, P_mult_t

    @staticmethod
    def backward(
        ctx,
        grad_F_next: Optional[torch.Tensor],
        grad_P_mult: Optional[torch.Tensor],
    ):
        ops: DECOperators3D = ctx.ops
        cache: SaddlePointSolverCache3D = ctx.cache
        scheme: str = ctx.scheme
        nu_val: float = ctx.nu_val
        h_val: float = ctx.h_val

        # Fast matrix-free GPU IFT adjoint path
        if getattr(ctx, "use_gpu", False) and hasattr(cache, "solve_adjoint_gpu") and ctx.adjoint_mode != "direct":
            F_n_g, F_next_g = ctx.saved_tensors
            F_bar_g = 0.5 * (F_n_g + F_next_g)
            ok_adj, lam_full = cache.solve_adjoint_gpu(
                scheme=scheme,
                F_n=F_n_g,
                F_next=F_next_g,
                grad_F_next=grad_F_next,
                grad_P_mult=grad_P_mult,
                h=h_val,
                nu=nu_val,
                tol=ctx.adjoint_tol,
            )
            if ok_adj:
                from .advection import viscous_laplacian_3d

                grad_F_n = None
                if ctx.needs_input_grad[0]:
                    g_fn = lam_full / h_val
                    if scheme == "midpoint":
                        g_fn = g_fn - 0.5 * cache.advection_vjp_gpu(F_bar_g, lam_full)
                    elif scheme == "variational":
                        g_fn = g_fn - 0.5 * cache.advection_vjp_gpu(F_n_g, lam_full)
                    elif scheme == "hybrid":
                        g_fn = (
                            g_fn
                            - 0.5 * cache.advection_vjp_gpu(F_n_g, lam_full, include_vorticity_term=False)
                            - cache.advection_vorticity_vjp_gpu(F_bar_g, lam_full)
                        )
                    if nu_val > 0.0:
                        # L_visc^T @ lam = *2 * L_visc(*2^{-1} lam)
                        g_fn = g_fn - 0.5 * nu_val * (
                            cache.star2_t * viscous_laplacian_3d(ops, cache.star2_inv_t * lam_full)
                        )
                    flux_dtype, flux_device = ctx.flux_meta
                    grad_F_n = g_fn.to(dtype=flux_dtype, device=flux_device)

                grad_body_force = None
                if ctx.body_meta is not None and ctx.needs_input_grad[1]:
                    body_dtype, body_device = ctx.body_meta
                    grad_body_force = lam_full.to(dtype=body_dtype, device=body_device)

                grad_nu = None
                if ctx.needs_input_grad[2]:
                    visc_bar = viscous_laplacian_3d(ops, F_bar_g)
                    grad_nu_scalar = -float(torch.dot(lam_full, visc_bar).item())
                    nu_shape, nu_dtype, nu_device = ctx.nu_meta
                    grad_nu = torch.full(nu_shape, grad_nu_scalar, dtype=nu_dtype, device=nu_device)

                grad_h = None
                if ctx.needs_input_grad[3]:
                    grad_h_scalar = float(torch.dot(lam_full, F_next_g - F_n_g).item()) / (h_val * h_val)
                    h_shape, h_dtype, h_device = ctx.h_meta
                    grad_h = torch.full(h_shape, grad_h_scalar, dtype=h_dtype, device=h_device)

                return (
                    grad_F_n,
                    grad_body_force,
                    grad_nu,
                    grad_h,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            # Fall through to CPU if GPU adjoint failed to converge
            ctx.F_n_np = to_numpy_f64(F_n_g)
            ctx.F_next_np = to_numpy_f64(F_next_g)

        F_n_np: np.ndarray = ctx.F_n_np
        F_next_np: np.ndarray = ctx.F_next_np
        F_bar_np = 0.5 * (F_n_np + F_next_np)

        ff = ops.free_faces
        pf = ops.free_pressure_tets
        n_faces = ops.mesh.n_faces
        n_free = len(ff)
        n_pres = len(pf)

        if grad_F_next is None:
            g_F_free = np.zeros(n_free, dtype=np.float64)
        else:
            g_F_free = to_numpy_f64(grad_F_next)[ff]

        if grad_P_mult is None:
            g_P_free = np.zeros(n_pres, dtype=np.float64)
        else:
            g_P_free = to_numpy_f64(grad_P_mult)[pf]

        # 1. Assemble exact forward Jacobian block A_{FF} = d(R_F_free) / d(F_free)
        eye_free = sp.eye(n_free, format="csc", dtype=np.float64)
        J_adv_bar = None
        K_omega_n = None

        if scheme == "midpoint":
            J_adv_bar = advection_full_jacobian_3d(ops, F_bar_np)
            A_block_free = (1.0 / h_val) * eye_free + 0.5 * J_adv_bar[ff, :][:, ff]

        elif scheme == "variational":
            J_adv_next = advection_full_jacobian_3d(ops, F_next_np)
            A_block_free = (1.0 / h_val) * eye_free + 0.5 * J_adv_next[ff, :][:, ff]

        elif scheme == "hybrid":
            omega_n = compute_vorticity_np(ops, F_n_np)
            K_omega_n = advection_linear_operator_3d(ops, omega_n)
            A_block_free = (1.0 / h_val) * eye_free + 0.5 * K_omega_n[ff, :][:, ff]

        else:
            raise ValueError(f"Unknown integration scheme: {scheme!r}")

        if nu_val > 0.0:
            A_block_free = A_block_free + (0.5 * nu_val) * ops.L_visc_free

        # 2. Solve transposed saddle-point adjoint system J^T [lam_free; mu_free] = [g_F; g_P]
        lam_free, _ = cache.solve_adjoint_saddle(
            A_block_free=A_block_free,
            grad_F_free=g_F_free,
            grad_P_free=g_P_free,
            h=h_val,
            nu=nu_val,
            adjoint_mode=ctx.adjoint_mode,
            tol=ctx.adjoint_tol,
        )

        # Embed adjoint flux multipliers onto full mesh faces (0 on fixed boundary faces)
        lam_full = np.zeros(n_faces, dtype=np.float64)
        lam_full[ff] = lam_free

        # 3. Compute exact parameter gradients: dL / d(theta) = -lam_full^T (dR_F / d(theta))
        grad_F_n = None
        if ctx.needs_input_grad[0]:
            grad_F_n_np = lam_full / h_val

            if scheme == "midpoint":
                grad_F_n_np = grad_F_n_np - 0.5 * (J_adv_bar.T @ lam_full)
            elif scheme == "variational":
                J_adv_n = advection_full_jacobian_3d(ops, F_n_np)
                grad_F_n_np = grad_F_n_np - 0.5 * (J_adv_n.T @ lam_full)
            elif scheme == "hybrid":
                # Hybrid advection K(omega(F_n)) @ F_bar depends on F_n via both F_bar and omega(F_n)
                M_omega_bar = advection_vorticity_coupling_3d(ops, F_bar_np)
                vort_adj = M_omega_bar.T @ lam_full
                grad_F_n_np = (
                    grad_F_n_np
                    - 0.5 * (K_omega_n.T @ lam_full)
                    - (ops.curl_op.T @ vort_adj)
                )

            if nu_val > 0.0:
                grad_F_n_np = grad_F_n_np - 0.5 * nu_val * (ops.L_visc.T @ lam_full)

            flux_dtype, flux_device = ctx.flux_meta
            grad_F_n = torch.as_tensor(grad_F_n_np, dtype=flux_dtype, device=flux_device)

        grad_body_force = None
        if ctx.body_meta is not None and ctx.needs_input_grad[1]:
            body_dtype, body_device = ctx.body_meta
            grad_body_force = torch.as_tensor(
                lam_full, dtype=body_dtype, device=body_device
            )

        grad_nu = None
        if ctx.needs_input_grad[2]:
            visc_bar = ops.L_visc @ F_bar_np
            grad_nu_scalar = -float(np.dot(lam_full, visc_bar))
            nu_shape, nu_dtype, nu_device = ctx.nu_meta
            grad_nu = torch.full(
                nu_shape, grad_nu_scalar, dtype=nu_dtype, device=nu_device
            )

        grad_h = None
        if ctx.needs_input_grad[3]:
            grad_h_scalar = float(np.dot(lam_full, F_next_np - F_n_np)) / (h_val * h_val)
            h_shape, h_dtype, h_device = ctx.h_meta
            grad_h = torch.full(
                h_shape, grad_h_scalar, dtype=h_dtype, device=h_device
            )

        return (
            grad_F_n,
            grad_body_force,
            grad_nu,
            grad_h,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _BaseSimplicialIntegrator3D:
    """Shared base class for all three differentiable 3D simplicial integrators."""

    _scheme: str = ""

    def __init__(
        self,
        ops: DECOperators3D,
        nu: ScalarLike = 0.0,
        tol: float = 1e-10,
        max_iters: int = 40,
        solver_mode: str = "auto",
        solver_cache: Optional[SaddlePointSolverCache3D] = None,
        adjoint_mode: str = "auto",
        adjoint_tol: float = 1e-12,
    ):
        self.ops = ops
        self.nu = nu
        self.tol = float(tol)
        self.max_iters = int(max_iters)
        self.solver_mode = str(solver_mode)
        self.cache = (
            solver_cache if solver_cache is not None else SaddlePointSolverCache3D(ops)
        )
        self.adjoint_mode = str(adjoint_mode)
        self.adjoint_tol = float(adjoint_tol)

    def step(
        self,
        F_n: ArrayLike,
        h: ScalarLike,
        P_init: Optional[ArrayLike] = None,
        body_force: Optional[ArrayLike] = None,
        nu: Optional[ScalarLike] = None,
    ) -> StepResult:
        """Advance flux field `F_n` by one differentiable step of size `h`."""
        F_n_t = ensure_float_tensor(F_n)
        body_t = (
            None
            if body_force is None
            else ensure_float_tensor(body_force, dtype=F_n_t.dtype, device=F_n_t.device)
        )

        nu_source = self.nu if nu is None else nu
        nu_t = ensure_scalar_tensor(nu_source, reference=F_n_t)
        h_t = ensure_scalar_tensor(h, reference=F_n_t)

        P_init_np = None
        if P_init is not None:
            if isinstance(P_init, torch.Tensor):
                P_init_np = to_numpy_f64(P_init)
            else:
                P_init_np = np.asarray(P_init, dtype=np.float64)

        diagnostics: Dict[str, object] = {}
        F_next, P_mult = _SimplicialStepFn.apply(
            F_n_t,
            body_t,
            nu_t,
            h_t,
            self.ops,
            self.cache,
            self._scheme,
            self.tol,
            self.max_iters,
            self.solver_mode,
            self.adjoint_mode,
            self.adjoint_tol,
            P_init_np,
            diagnostics,
        )

        # Erratum 1 convention: P_bernoulli = -P_mult is the physical Bernoulli pressure
        P_bernoulli = -P_mult
        energy = evaluate_kinetic_energy(self.ops, F_next)

        return StepResult(
            F=F_next,
            P_bernoulli=P_bernoulli,
            P_mult=P_mult,
            newton_iters=int(diagnostics["newton_iters"]),
            residual_inf=float(diagnostics["residual_inf"]),
            div_inf=float(diagnostics["div_inf"]),
            energy=energy,
            solver_used=str(diagnostics["solver_used"]),
        )


class ImplicitMidpointIntegrator3D(_BaseSimplicialIntegrator3D):
    """Differentiable time-reversible, exactly energy-preserving midpoint integrator (Eq. 5 & 7)."""

    _scheme = "midpoint"


class VariationalTrapezoidalIntegrator3D(_BaseSimplicialIntegrator3D):
    """Differentiable symplectic variational trapezoidal Lie-group integrator (Sec. 3.4 & App. B)."""

    _scheme = "variational"


class HybridLinearIntegrator3D(_BaseSimplicialIntegrator3D):
    """Differentiable linearly-implicit, exactly energy-preserving Hybrid integrator (Sec. 3.4).

    Freezes vorticity omega^n = curl(F^n) and solves a single linear saddle-point system
    per step. Its backward pass includes both the direct flux term and the dependence
    of omega^n on F^n.
    """

    _scheme = "hybrid"

    def __init__(
        self,
        ops: DECOperators3D,
        nu: ScalarLike = 0.0,
        solver_cache: Optional[SaddlePointSolverCache3D] = None,
        adjoint_mode: str = "auto",
        adjoint_tol: float = 1e-12,
    ):
        super().__init__(
            ops=ops,
            nu=nu,
            tol=1e-12,
            max_iters=1,
            solver_mode="full_newton",
            solver_cache=solver_cache,
            adjoint_mode=adjoint_mode,
            adjoint_tol=adjoint_tol,
        )


def adaptive_cfl_dt_3d(
    ops: DECOperators3D,
    fluxes: ArrayLike,
    cfl: float = 1.0,
    dt_min: float = 1e-4,
    dt_max: float = 0.5,
) -> float:
    """Compute CFL-based adaptive time step size h (Mullen et al. 2009, Sec. 4)."""
    with torch.no_grad():
        U = reconstruct_tet_velocities(ops.mesh, fluxes)
        if U.shape[0] == 0:
            return float(dt_max)
        speeds = torch.linalg.norm(U, dim=1)
        u_max = float(torch.max(speeds).item())

    if u_max < 1e-12:
        return float(dt_max)

    char_len = float(np.min(ops.mesh.tet_volumes ** (1.0 / 3.0)))
    dt_val = cfl * char_len / u_max
    return float(np.clip(dt_val, dt_min, dt_max))
