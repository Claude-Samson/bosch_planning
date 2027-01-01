"""Pure NumPy geometric and SE(2) math utilities with zero external sim dependencies."""

from __future__ import annotations

import numpy as np

from .types import F64Array


def wrap_to_pi(angles: F64Array | float) -> F64Array | float:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def local_to_global_poses(
    local_poses: F64Array, origin_xy: F64Array, origin_heading: float
) -> F64Array:
    """Transform (..., 3) SE(2) poses from ego-local frame to global frame."""
    c, s = np.cos(origin_heading), np.sin(origin_heading)
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    xy = np.matmul(local_poses[..., :2], rot) + origin_xy
    heading = wrap_to_pi(local_poses[..., 2] + origin_heading)
    return np.concatenate([xy, heading[..., None]], axis=-1)


def global_to_local_poses(
    global_poses: F64Array, origin_xy: F64Array, origin_heading: float
) -> F64Array:
    """Transform (..., 3) SE(2) poses from global frame to ego-local frame."""
    c, s = np.cos(origin_heading), np.sin(origin_heading)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    xy = np.matmul(global_poses[..., :2] - origin_xy, rot)
    heading = wrap_to_pi(global_poses[..., 2] - origin_heading)
    return np.concatenate([xy, heading[..., None]], axis=-1)


def compute_arc_length(xy: F64Array) -> F64Array:
    """Compute cumulative arc length s along an (M, 2) polyline."""
    if len(xy) == 0:
        return np.zeros((0,), dtype=np.float64)
    if len(xy) == 1:
        return np.zeros((1,), dtype=np.float64)
    diffs = np.diff(xy, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate([[0.0], np.cumsum(ds)])


def compute_path_heading(xy: F64Array) -> F64Array:
    """Compute tangent heading [rad] for an (M, 2) polyline."""
    if len(xy) < 2:
        return np.zeros((len(xy),), dtype=np.float64)
    diffs = np.diff(xy, axis=0)
    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    return np.append(headings, headings[-1])


def compute_path_curvature(xy: F64Array, eps: float = 1e-6) -> F64Array:
    """Compute signed curvature [1/m] along an (M, 2) polyline."""
    if len(xy) < 3:
        return np.zeros((len(xy),), dtype=np.float64)
    dx = np.gradient(xy[:, 0])
    dy = np.gradient(xy[:, 1])
    d2x = np.gradient(dx)
    d2y = np.gradient(dy)
    denom = np.power(dx * dx + dy * dy, 1.5)
    return np.where(denom > eps, (dx * d2y - dy * d2x) / np.maximum(denom, eps), 0.0)


def oriented_box_corners(
    centers: F64Array,
    headings: F64Array,
    widths: F64Array | float,
    lengths: F64Array | float,
) -> F64Array:
    """Compute [FL, RL, RR, FR] corners for arbitrary batch shapes.

    Args:
        centers: (..., 2)
        headings: (...)
        widths: (...) or scalar
        lengths: (...) or scalar
    Returns:
        corners: (..., 4, 2)
    """
    centers = np.asarray(centers, dtype=np.float64)
    headings = np.asarray(headings, dtype=np.float64)
    half_w = np.asarray(widths, dtype=np.float64) * 0.5
    half_l = np.asarray(lengths, dtype=np.float64) * 0.5

    cos_h = np.cos(headings)
    sin_h = np.sin(headings)

    # Longitudinal (heading) and lateral (left-normal) unit vectors
    lon_vec = np.stack([cos_h, sin_h], axis=-1) * half_l[..., None]
    lat_vec = np.stack([-sin_h, cos_h], axis=-1) * half_w[..., None]

    fl = centers + lon_vec + lat_vec
    rl = centers - lon_vec + lat_vec
    rr = centers - lon_vec - lat_vec
    fr = centers + lon_vec - lat_vec
    return np.stack([fl, rl, rr, fr], axis=-2)
