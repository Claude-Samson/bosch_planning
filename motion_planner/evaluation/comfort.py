"""Vehicle-parameterized trajectory comfort metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import BaseVehicleParams, BoolArray, F64Array


@dataclass(frozen=True)
class ComfortLimits:
    max_lon_accel: float = 2.40
    min_lon_accel: float = -4.05
    max_abs_lat_accel: float = 4.89
    max_abs_lon_jerk: float = 4.13
    max_abs_yaw_rate: float = 0.95
    max_abs_yaw_accel: float = 1.93

    @classmethod
    def from_vehicle_params(cls, params: BaseVehicleParams) -> "ComfortLimits":
        return cls(
            max_lon_accel=params.max_lon_accel,
            min_lon_accel=params.min_lon_accel,
            max_abs_lat_accel=params.max_lat_accel,
            max_abs_lon_jerk=max(3.5, 1.5 * abs(params.min_lon_accel)),
            max_abs_yaw_rate=0.95,
            max_abs_yaw_accel=1.93,
        )


def _safe_savgol_derivative(y: F64Array, dt: float, deriv: int = 1, polyorder: int = 2) -> F64Array:
    n_time = y.shape[-1]
    if n_time < 5:
        out = y
        for _ in range(deriv):
            out = np.gradient(out, dt, axis=-1) if out.shape[-1] > 1 else np.zeros_like(out)
        return out
    win = min(15, n_time if n_time % 2 == 1 else n_time - 1)
    win = max(win, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)
    win = min(win, n_time if n_time % 2 == 1 else n_time - 1)
    if win <= polyorder:
        out = y
        for _ in range(deriv):
            out = np.gradient(out, dt, axis=-1)
        return out
    return savgol_filter(y, window_length=win, polyorder=polyorder, deriv=deriv, delta=dt, axis=-1)


def evaluate_comfort(
    rollout: TrajectoryBatch,
    limits: ComfortLimits,
) -> tuple[BoolArray, F64Array]:
    """Return (is_comfortable (N,), comfort_score in [0, 1] (N,))."""
    b = rollout.base_states
    dt = rollout.dt
    v = b[..., BaseStateIndex.V]
    a_lon = b[..., BaseStateIndex.A]
    curv = b[..., BaseStateIndex.CURVATURE]
    a_lat = (v**2) * curv
    headings_unwrapped = np.unwrap(b[..., BaseStateIndex.HEADING], axis=-1)

    lon_jerk = _safe_savgol_derivative(a_lon, dt, deriv=1, polyorder=2)
    yaw_rate = _safe_savgol_derivative(headings_unwrapped, dt, deriv=1, polyorder=2)
    yaw_accel = _safe_savgol_derivative(headings_unwrapped, dt, deriv=2, polyorder=3)

    ok_lon_a = ((a_lon >= limits.min_lon_accel) & (a_lon <= limits.max_lon_accel)).all(axis=-1)
    ok_lat_a = (np.abs(a_lat) <= limits.max_abs_lat_accel).all(axis=-1)
    ok_jerk = (np.abs(lon_jerk) <= limits.max_abs_lon_jerk).all(axis=-1)
    ok_yr = (np.abs(yaw_rate) <= limits.max_abs_yaw_rate).all(axis=-1)
    ok_ya = (np.abs(yaw_accel) <= limits.max_abs_yaw_accel).all(axis=-1)

    checks = np.stack([ok_lon_a, ok_lat_a, ok_jerk, ok_yr, ok_ya], axis=-1)
    is_comfortable = checks.all(axis=-1)
    comfort_score = checks.mean(axis=-1).astype(np.float64)
    return is_comfortable, comfort_score
