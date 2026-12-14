"""Shared analytical test fields and finite-difference helpers for unit tests."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
from scipy.spatial import Delaunay
import torch

# Ensure repository root is importable when running unittest directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def make_taylor_green_fn(domain_len: float = 2.0 * np.pi) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a divergence-free 3D Taylor-Green vortex callable on [0, domain_len]^3."""
    wave_number = 2.0 * np.pi / domain_len

    def taylor_green(pts: torch.Tensor) -> torch.Tensor:
        x = wave_number * pts[:, 0]
        y = wave_number * pts[:, 1]
        z = wave_number * pts[:, 2]
        u = torch.sin(x) * torch.cos(y) * torch.cos(z)
        v = -torch.cos(x) * torch.sin(y) * torch.cos(z)
        w = torch.zeros_like(u)
        return torch.stack([u, v, w], dim=1)

    return taylor_green


def box_swirl_3d(pts: torch.Tensor) -> torch.Tensor:
    """Smooth divergence-free 3D vortex vanishing on the outer walls of [0, 1]^3."""
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    sx = torch.sin(np.pi * x)
    sy = torch.sin(np.pi * y)
    sz = torch.sin(np.pi * z)
    u = sx * torch.cos(np.pi * y) * sz
    v = -torch.cos(np.pi * x) * sy * sz
    w = 0.25 * sx * sy * torch.sin(2.0 * np.pi * z)
    return torch.stack([u, v, w], dim=1)


def make_perturbed_delaunay_points(seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a perturbed 4x4x4 cube point cloud and its 3D Delaunay triangulation."""
    rng = np.random.default_rng(seed)
    grid = np.mgrid[0:1:4j, 0:1:4j, 0:1:4j].reshape(3, -1).T
    is_interior = np.all((grid > 0.01) & (grid < 0.99), axis=1)
    n_interior = int(np.sum(is_interior))
    grid[is_interior] = grid[is_interior] + rng.uniform(-0.04, 0.04, size=(n_interior, 3))
    simplices = Delaunay(grid).simplices
    return grid, simplices


def directional_fd_check(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    direction: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[float, float, float]:
    """Compare reverse-mode PyTorch directional derivative against central finite differences."""
    x_var = x0.detach().clone().requires_grad_(True)
    loss = fn(x_var)
    loss.backward()
    dir_ad = float(torch.sum(x_var.grad * direction).item())

    with torch.no_grad():
        loss_plus = float(fn(x0 + eps * direction).item())
        loss_minus = float(fn(x0 - eps * direction).item())
    dir_fd = (loss_plus - loss_minus) / (2.0 * eps)

    rel_err = abs(dir_ad - dir_fd) / max(abs(dir_fd), 1e-12)
    return dir_ad, dir_fd, rel_err
