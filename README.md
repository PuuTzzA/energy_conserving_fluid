# Energy-Conserving Fluid Integrators (Differentiable 3D Simplicial DEC/FV)

A standalone, readable, PyTorch-differentiable implementation of the 3D simplicial tetrahedral-mesh fluid integrators from:

> Patrick Mullen, Keenan Crane, Dmitry Pavlov, Yiying Tong, and Mathieu Desbrun,  
> **"Energy-Preserving Integrators for Fluid Animation"**, *ACM Transactions on Graphics (SIGGRAPH 2009)*, 28(3).

## Features

- **Primal Tetrahedral Mesh & Voronoi Dual (Sec. 2.3, Fig. 3)**: Supports well-centered Body-Centered Cubic (BCC) lattices (periodic 3-torus or bounded / SDF-carved domains) and arbitrary 3D Delaunay tetrahedral meshes with optional local barycentric fallback (Sec. 4).
- **Discrete Exterior Calculus (DEC) Operators (Sec. 2.3, 3.5, 3.6)**: Exact chain complex $d_2 d_1 = 0$, diagonal Hodge stars $\star_1 = |s_e| / |e|$ and $\star_2 = |h_{ij}| / |f_{ij}|$, boundary-scaled dual-face vorticity $\omega = \operatorname{diag}(\beta) d_1^T \star_2 F$, positive semi-definite viscous operator $L_{\text{visc}} = d_1 \star_1^{-1} \operatorname{curl}$, normal flux / open Bernoulli pressure BCs, and free-slip / partial-slip / no-slip tangential BCs.
- **Exact Antisymmetric 3D Advection (Sec. 3.2 & App. A)**: Per-edge Finite Volume assembly with the exact $2/3$ 3D factor, satisfying $F^T \star_2 \operatorname{Adv}(F, \omega) = 0$ algebraically for any fluxes $F$ and any vorticity $\omega$.
- **All Three Time Integrators (Sec. 3.3, 3.4, 3.5 & App. B)**:
  - `ImplicitMidpointIntegrator3D` — unconditionally stable, time-reversible, exact kinetic energy conservation when $\nu = 0$.
  - `VariationalTrapezoidalIntegrator3D` — time-reversible, symplectic Lie-group integrator with bounded energy oscillations.
  - `HybridLinearIntegrator3D` — freezes $\omega^n = \operatorname{curl}(F^n)$ for a single linear saddle-point solve per step while preserving kinetic energy exactly when $\nu = 0$.
- **Three-Tier Schur-Complement Nonlinear Solvers (Sec. 3.3, Eq. 6)**:
  - Tier 1 (`const_A`): pre-factorized constant-$A$ Schur complement (single unit-Laplacian LU reused for all step sizes $h$ when $\nu = 0$).
  - Tier 2 (`diag_A`): diagonal advection Jacobian with preconditioned CG.
  - Tier 3 (`full_newton`): exact sparse saddle-point Jacobian solve for large CFL or high viscosity.
- **Exact Reverse-Mode Differentiability (PyTorch + IFT Adjoints)**:
  - Explicit DEC operators (`compute_divergence_3d`, `compute_vorticity_3d`, `advection_3d`, `viscous_laplacian_3d`, `evaluate_kinetic_energy`) are implemented in pure differentiable PyTorch.
  - `project_div_free_3d` uses the exact non-uniform metric adjoint $\Pi_{\mathcal{F}}^T = I - d_{2,\text{free}}^T S_{\text{unit}}^{-1} d_{2,\text{free}} \star_{2,\mathcal{F}}^{-1}$.
  - All three time integrators use exact Implicit Function Theorem (IFT) adjoints through `torch.autograd.Function`, differentiating with respect to fluxes $F^n$, body forces $f_{\text{ext}}$, kinematic viscosity $\nu$, time step $h$, and both $F^{n+1}$ and $P_{\text{bernoulli}}$ outputs.
  - Supports both `adjoint_mode="direct"` (sparse LU on $J^T$) and `adjoint_mode="schur_gmres"` (reusing the cached constant-$A$ Schur complement via $\tilde{\lambda} = \star_2^{-1}\lambda$ + Richardson/GMRES).
- **Differentiable Velocity Reconstruction & Passive Particle Transport (Sec. 3.2, 4)**:
  - Exact per-tet linear velocity reconstruction $U_i$, differentiable velocity/body-force flux projection, and RK4 passive particle advection (`interpolation="constant"` or smooth $C^0$ `interpolation="barycentric"`).

## Documented Corrections to Paper Errata

This implementation follows Mullen et al. (2009) faithfully while correcting three known typographical errors in the published text:

| # | Paper Location | Published Expression | Corrected Formulation | Reason |
|---|---|---|---|---|
| 1 | Eqs. (4)–(5) | $\dot{F} + \operatorname{Adv}(F) = -\star_2^{-1} d_2^T P$ | $\dot{F} + \operatorname{Adv}(F) = +\star_2^{-1} d_2^T P_{\text{Bernoulli}}$ (or $R_F = \dots + \star_2^{-1} d_2^T P_{\text{mult}}$ with $P_{\text{mult}} = -P_{\text{Bernoulli}}$) | With $d_2$ defined as outward flux ($(d_2)_{i, f_{ij}} = +1$, $(d_2)_{j, f_{ij}} = -1$), $(d_2^T P)_{f_{ij}} = P_i - P_j = -\nabla P$. |
| 2 | Eq. (7) | $F^{n+1} = F^n - h[\operatorname{Adv} - \star_2^{-1} d_2^T P - \nu d_1 \star_1^{-1} d_1^T \star_2 \bar{F}]$ | Viscosity enters $R_F$ with **$+\nu L_{\text{visc}} \bar{F}$**, where $L_{\text{visc}} = d_1 \star_1^{-1} d_1^T \star_2$ | $L_{\text{visc}}$ is positive semi-definite in the $\star_2$-metric ($F^T \star_2 L_{\text{visc}} F = \omega^T \star_1^{-1} \omega \ge 0$), so $+\nu L_{\text{visc}} \bar{F}$ yields physical energy dissipation $\frac{dE}{dt} \le 0$. |
| 3 | Sec. 3.4 (Variational) | $-\star_2 d_2^T P^{n+1/2}$ | $-\star_2^{-1} d_2^T P^{n+1/2}$ | Typographical omission of the $-1$ exponent on $\star_2$. |

## Package Layout

```text
energy_conserving_fluid/
├── __init__.py       # Public API re-exports
├── tensor_utils.py   # PyTorch/NumPy float64 interop & device/dtype caches
├── mesh.py           # Primal tet mesh, Voronoi dual, BCC & Delaunay builders
├── dec.py            # BoundarySpec3D, DECOperators3D, d1/d2/*1/*2, curl, L_visc
├── advection.py      # Differentiable DEC ops & exact sparse advection Jacobians
├── solvers.py        # 3-tier Schur-complement forward & IFT adjoint solvers, Hodge projection
├── integrators.py    # ImplicitMidpoint, VariationalTrapezoidal, HybridLinear & adaptive CFL
└── transport.py      # Velocity reconstruction, flux projection, barycentric lookup, RK4 particles
```

## Quickstart

```python
import math
import torch
import energy_conserving_fluid as ecf

# 1. Build a well-centered periodic 3D BCC tetrahedral mesh and DEC operators
L = 2.0 * math.pi
mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=((0, L), (0, L), (0, L)), periodic=True)
ops = ecf.build_dec_operators_3d(mesh)
cache = ecf.SaddlePointSolverCache3D(ops)

# 2. Initialize a divergence-free Taylor-Green vortex
def taylor_green(pts: torch.Tensor) -> torch.Tensor:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    u = torch.sin(x) * torch.cos(y) * torch.cos(z)
    v = -torch.cos(x) * torch.sin(y) * torch.cos(z)
    w = torch.zeros_like(u)
    return torch.stack([u, v, w], dim=1)

F0 = ecf.project_velocity_to_fluxes(ops, taylor_green, make_div_free=True, solver_cache=cache)

# 3. Advance with the differentiable energy-preserving Implicit Midpoint integrator
integrator = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.0, tol=1e-12, solver_cache=cache)
F_init = F0.clone().requires_grad_(True)
F = F_init
for _ in range(5):
    step_out = integrator.step(F, h=0.15)
    F = step_out.F

# 4. Differentiate seamlessly through the implicit steps
loss = ecf.evaluate_kinetic_energy(ops, F)
loss.backward()
print("Final energy:", float(step_out.energy), "grad norm:", float(torch.linalg.norm(F_init.grad)))
```

## Running Tests & Example

```bash
# Run the full self-contained test suite
python -m unittest discover -s tests -p "test_*.py" -v

# Run the standalone Taylor-Green + inverse control example
python examples/taylor_green_and_inverse_control.py
```
