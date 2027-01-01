"""Pure-NumPy vectorized K-body Separating Axis Theorem (SAT) OBB collision checker.

Upgrades src/utils/collision_checker.py:
- Zero PyTorch dependency (pure NumPy, runs everywhere).
- Native support for arbitrary K-body VehicleEnvelope (K=1 car, K=2 semi-trailer, K>=2).
"""

from __future__ import annotations

import numpy as np

from ..core.state import VehicleEnvelope
from ..core.types import BoolArray, F64Array


def _box_axes(corners: F64Array) -> F64Array:
    """Extract the 2 orthogonal edge axes from [FL, RL, RR, FR] corners (..., 4, 2) -> (..., 2, 2)."""
    axis0 = corners[..., 0, :] - corners[..., 1, :]  # RL -> FL (length axis)
    axis1 = corners[..., 0, :] - corners[..., 3, :]  # FR -> FL (width axis)
    return np.stack([axis0, axis1], axis=-2)


def sat_obb_intersect(boxes_a: F64Array, boxes_b: F64Array) -> BoolArray:
    """Exact 2D SAT intersection test between OBB batches.

    Args:
        boxes_a: (..., M, 4, 2) corners [FL, RL, RR, FR]
        boxes_b: (..., P, 4, 2) corners [FL, RL, RR, FR]
    Returns:
        collided: (..., M, P) boolean mask
    """
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.shape[-3] == 0 or b.shape[-3] == 0:
        out_shape = np.broadcast_shapes(a.shape[:-3], b.shape[:-3]) + (a.shape[-3], b.shape[-3])
        return np.zeros(out_shape, dtype=bool)

    axes_a = _box_axes(a)  # (..., M, 2, 2)
    axes_b = _box_axes(b)  # (..., P, 2, 2)

    # Project both boxes onto axes_a: shape (..., M, 1, 2, 2) dot corners
    # proj_a_on_a: (..., M, 1, 2, 4)
    proj_aa = np.einsum("...mkd,...mvd->...mkv", axes_a, a)[..., :, None, :, :]
    proj_ba = np.einsum("...mkd,...pvd->...mpkv", axes_a, b)
    sep_a = (proj_aa.max(axis=-1) < proj_ba.min(axis=-1)) | (
        proj_ba.max(axis=-1) < proj_aa.min(axis=-1)
    )

    # Project both boxes onto axes_b: (..., M, P, 2, 4)
    proj_bb = np.einsum("...pkd,...pvd->...pkv", axes_b, b)[..., None, :, :, :]
    proj_ab = np.einsum("...pkd,...mvd->...mpkv", axes_b, a)
    sep_b = (proj_bb.max(axis=-1) < proj_ab.min(axis=-1)) | (
        proj_ab.max(axis=-1) < proj_bb.min(axis=-1)
    )

    separated = sep_a.any(axis=-1) | sep_b.any(axis=-1)
    return ~separated


def check_envelope_vs_boxes_sat(
    envelope: VehicleEnvelope,
    obstacle_corners: F64Array,
) -> BoolArray:
    """Check K-body VehicleEnvelope against obstacle OBBs across all (N, T).

    Args:
        envelope: body_corners (N, T, K, 4, 2)
        obstacle_corners: (O, 4, 2) static OR (T, O, 4, 2) per-frame dynamic OBBs
    Returns:
        collided: (N, T, K, O) boolean mask
    """
    ego = envelope.body_corners  # (N, T, K, 4, 2)
    n_batch, n_steps, n_bodies, _, _ = ego.shape
    obs = np.asarray(obstacle_corners, dtype=np.float64)

    if obs.ndim == 3:
        # Static (O, 4, 2) -> broadcast to (1, 1, O, 4, 2)
        if obs.shape[0] == 0:
            return np.zeros((n_batch, n_steps, n_bodies, 0), dtype=bool)
        obs_b = obs[None, None, :, :, :]
    elif obs.ndim == 4:
        # Dynamic (T, O, 4, 2) -> (1, T, O, 4, 2)
        if obs.shape[1] == 0:
            return np.zeros((n_batch, n_steps, n_bodies, 0), dtype=bool)
        obs_b = obs[None, :, :, :, :]
    else:
        raise ValueError(f"Expected obstacle_corners ndim 3 or 4, got {obs.shape}")

    return sat_obb_intersect(ego, obs_b)
