"""Tensor conversion utilities and device/dtype cache containers.

Provides clean, explicit interoperability between PyTorch tensors (any floating
dtype and CPU/CUDA device) and CPU float64 NumPy arrays used inside the exact
SciPy sparse saddle-point linear solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch


ArrayLike = Union[torch.Tensor, np.ndarray]
ScalarLike = Union[float, int, torch.Tensor]


def ensure_float_tensor(
    value: ArrayLike,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert an array-like value to a floating-point PyTorch tensor.

    Preserves the autograd computation graph when `value` is already a tensor.
    """
    if isinstance(value, torch.Tensor):
        target_dtype = dtype if dtype is not None else value.dtype
        target_device = device if device is not None else value.device
        if value.dtype == target_dtype and value.device == target_device:
            return value
        return value.to(device=target_device, dtype=target_dtype)

    target_dtype = dtype if dtype is not None else torch.float64
    return torch.as_tensor(value, dtype=target_dtype, device=device)


def ensure_scalar_tensor(
    value: ScalarLike,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Wrap a Python scalar or 1-element tensor to match `reference`'s dtype and device."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"Expected scalar tensor, got shape {tuple(value.shape)}.")
        if value.dtype == reference.dtype and value.device == reference.device:
            return value
        return value.to(device=reference.device, dtype=reference.dtype)

    return torch.tensor(float(value), dtype=reference.dtype, device=reference.device)


def to_numpy_f64(tensor: torch.Tensor) -> np.ndarray:
    """Detach a PyTorch tensor and return a contiguous CPU float64 NumPy array."""
    detached = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(detached, dtype=np.float64)


def from_numpy_like(array: np.ndarray, reference: torch.Tensor) -> torch.Tensor:
    """Create a PyTorch tensor from a NumPy array matching `reference`'s dtype/device."""
    return torch.as_tensor(
        np.asarray(array),
        dtype=reference.dtype,
        device=reference.device,
    )


@dataclass
class TorchMeshCache:
    """Cached PyTorch tensor copies of static mesh geometry for a (device, dtype)."""

    vertices: torch.Tensor
    tets: torch.Tensor
    tet_faces: torch.Tensor
    tet_face_signs: torch.Tensor
    face_normals: torch.Tensor
    face_areas: torch.Tensor
    face_circumcenters: torch.Tensor
    tet_volumes: torch.Tensor
    vel_recon_matrix: torch.Tensor
    bary_p0: torch.Tensor
    bary_inv_M: torch.Tensor
    vertex_tet_weights: torch.Tensor
    periodic_box: Optional[torch.Tensor]


@dataclass
class TorchDECCache:
    """Cached PyTorch tensor copies of static DEC arrays for a (device, dtype)."""

    star1_inv: torch.Tensor
    star2: torch.Tensor
    star2_inv: torch.Tensor
    edge_vort_scale: torch.Tensor
    face_edges: torch.Tensor
    face_edge_signs: torch.Tensor
    tet_faces: torch.Tensor
    tet_face_signs: torch.Tensor
    adv_edge: torch.Tensor
    adv_fa: torch.Tensor
    adv_fb: torch.Tensor
    adv_sa: torch.Tensor
    adv_sb: torch.Tensor
    adv_weight: torch.Tensor
    fixed_faces: torch.Tensor
    fixed_flux_values: torch.Tensor
