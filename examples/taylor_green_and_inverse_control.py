"""Standalone demonstration of the differentiable 3D simplicial fluid solver.

Demonstrates three core capabilities from Mullen et al. (2009) plus exact
reverse-mode differentiation:
1. Exact inviscid kinetic energy preservation & time reversibility (Implicit Midpoint).
2. Predictable, time-step-independent viscous dissipation.
3. Differentiable inverse flow control optimizing initial fluxes with PyTorch Adam.

Run from the repository root:
    python examples/taylor_green_and_inverse_control.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import energy_conserving_fluid as ecf


def taylor_green_velocity(pts: torch.Tensor) -> torch.Tensor:
    """Divergence-free 3D Taylor-Green vortex on [0, 2*pi]^3."""
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    u = torch.sin(x) * torch.cos(y) * torch.cos(z)
    v = -torch.cos(x) * torch.sin(y) * torch.cos(z)
    w = torch.zeros_like(u)
    return torch.stack([u, v, w], dim=1)


def main() -> None:
    domain_len = 2.0 * math.pi
    bounds = ((0.0, domain_len), (0.0, domain_len), (0.0, domain_len))

    print("Building 3x3x3 periodic BCC tetrahedral mesh...")
    mesh = ecf.make_bcc_tet_mesh(3, 3, 3, bounds=bounds, periodic=True)
    ops = ecf.build_dec_operators_3d(mesh)
    cache = ecf.SaddlePointSolverCache3D(ops)
    print(
        f"  tets={mesh.n_tets}, faces={mesh.n_faces}, edges={mesh.n_edges}, "
        f"barycentric_fallbacks={mesh.num_barycentric_fallbacks}"
    )

    F0 = ecf.project_velocity_to_fluxes(
        ops, taylor_green_velocity, make_div_free=True, solver_cache=cache
    )
    E0 = float(ecf.evaluate_kinetic_energy(ops, F0).item())

    # 1. Inviscid energy preservation & time reversibility
    print("\n1. Inviscid Implicit Midpoint (nu = 0, 10 steps forward + 10 steps backward):")
    mid_inviscid = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.0, tol=1e-12, solver_cache=cache)
    F = F0.clone()
    max_energy_rel_err = 0.0
    max_div = 0.0
    for _ in range(10):
        res = mid_inviscid.step(F, h=0.2)
        F = res.F
        rel_err = abs(float(res.energy.item()) - E0) / E0
        max_energy_rel_err = max(max_energy_rel_err, rel_err)
        max_div = max(max_div, res.div_inf)

    F_rev = -F.clone()
    for _ in range(10):
        F_rev = mid_inviscid.step(F_rev, h=0.2).F
    rev_err = float(torch.max(torch.abs(-F_rev - F0)).item()) / float(
        torch.max(torch.abs(F0)).item()
    )
    print(f"  max |E(t) - E(0)| / E(0) = {max_energy_rel_err:.2e}")
    print(f"  max |div(F)|             = {max_div:.2e}")
    print(f"  time-reversibility err   = {rev_err:.2e}")

    # 2. Time-step-independent explicit viscosity
    print("\n2. Explicit Viscosity dt-Independence (nu = 0.1, T = 1.0):")
    mid_visc = ecf.ImplicitMidpointIntegrator3D(ops, nu=0.1, tol=1e-11, solver_cache=cache)
    F_coarse = F0.clone()
    for _ in range(5):
        F_coarse = mid_visc.step(F_coarse, h=0.2).F
    F_fine = F0.clone()
    for _ in range(10):
        F_fine = mid_visc.step(F_fine, h=0.1).F

    E_coarse = float(ecf.evaluate_kinetic_energy(ops, F_coarse).item())
    E_fine = float(ecf.evaluate_kinetic_energy(ops, F_fine).item())
    print(f"  h=0.2 (5 steps):  E(T)/E(0) = {E_coarse / E0:.6f}")
    print(f"  h=0.1 (10 steps): E(T)/E(0) = {E_fine / E0:.6f}")
    print(f"  relative difference         = {abs(E_coarse - E_fine) / E0:.2e}")

    # 3. Differentiable inverse flow control with PyTorch Adam
    print("\n3. Differentiable Inverse Control (optimizing initial fluxes via IFT adjoints):")
    with torch.no_grad():
        F_target_end = F0.clone()
        for _ in range(4):
            F_target_end = mid_inviscid.step(F_target_end, h=0.15).F
        U_target = ecf.reconstruct_tet_velocities(mesh, F_target_end)

    gen = torch.Generator().manual_seed(0)
    F_param = (
        (0.35 * F0 + 0.05 * torch.randn(mesh.n_faces, generator=gen, dtype=torch.float64))
        .detach()
        .clone()
        .requires_grad_(True)
    )
    optimizer = torch.optim.Adam([F_param], lr=0.08)

    for it in range(35):
        optimizer.zero_grad()
        F_roll = ecf.project_div_free_3d(ops, F_param, solver_cache=cache)
        for _ in range(4):
            F_roll = mid_inviscid.step(F_roll, h=0.15).F
        U_pred = ecf.reconstruct_tet_velocities(mesh, F_roll)
        loss = torch.mean((U_pred - U_target) ** 2)
        loss.backward()
        optimizer.step()

        if it == 0 or (it + 1) % 10 == 0 or it == 34:
            print(f"  iter {it + 1:2d}/35: velocity MSE = {float(loss.item()):.3e}")


if __name__ == "__main__":
    main()
