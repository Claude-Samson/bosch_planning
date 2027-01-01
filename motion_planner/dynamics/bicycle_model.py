"""Single-body Kinematic Bicycle MotionModel plugin (K=1, D_aux=0)."""

from __future__ import annotations

import numpy as np

from ..core.math_utils import oriented_box_corners, wrap_to_pi
from ..core.state import BaseStateIndex, ControlIndex, TrajectoryBatch, VehicleEnvelope
from ..core.types import BoolArray, F64Array, SingleBodyParams


class KinematicBicycleModel:
    """Batch-vectorized kinematic bicycle model with first-order actuator lags."""

    def __init__(self, params: SingleBodyParams | None = None) -> None:
        self._params = params or SingleBodyParams()

    @property
    def params(self) -> SingleBodyParams:
        return self._params

    @property
    def wheelbase(self) -> float:
        return self._params.wheelbase

    @property
    def num_bodies(self) -> int:
        return 1

    @property
    def aux_dim(self) -> int:
        return 0

    def propagate(
        self,
        base_states: F64Array,
        aux_states: F64Array,
        controls: F64Array,
        dt: float,
    ) -> tuple[F64Array, F64Array]:
        p = self._params
        nxt = base_states.copy()

        v = base_states[:, BaseStateIndex.V]
        a = base_states[:, BaseStateIndex.A]
        theta = base_states[:, BaseStateIndex.HEADING]
        delta = base_states[:, BaseStateIndex.DELTA]

        cmd_a = np.clip(
            controls[:, ControlIndex.ACCEL_CMD], p.emergency_decel, p.max_lon_accel
        )
        cmd_delta_dot = np.clip(
            controls[:, ControlIndex.STEER_RATE_CMD], -p.max_steer_rate, p.max_steer_rate
        )

        # First-order low-pass actuator dynamics
        alpha_a = dt / (dt + p.accel_time_constant)
        alpha_s = dt / (dt + p.steer_time_constant)
        eff_a = a + alpha_a * (cmd_a - a)
        ideal_delta = delta + dt * cmd_delta_dot
        eff_delta = delta + alpha_s * (ideal_delta - delta)
        eff_delta = np.clip(eff_delta, -p.max_steer_angle, p.max_steer_angle)
        eff_delta_dot = (eff_delta - delta) / dt

        # Prevent unintended reversal when braking to rest
        v_next = np.maximum(v + eff_a * dt, 0.0)
        eff_a_real = (v_next - v) / dt

        curv = np.tan(delta) / p.wheelbase
        yaw_rate = v * curv

        nxt[:, BaseStateIndex.X] = base_states[:, BaseStateIndex.X] + v * np.cos(theta) * dt
        nxt[:, BaseStateIndex.Y] = base_states[:, BaseStateIndex.Y] + v * np.sin(theta) * dt
        nxt[:, BaseStateIndex.HEADING] = wrap_to_pi(theta + yaw_rate * dt)
        nxt[:, BaseStateIndex.V] = v_next
        nxt[:, BaseStateIndex.A] = eff_a_real
        nxt[:, BaseStateIndex.DELTA] = eff_delta
        nxt[:, BaseStateIndex.DELTA_DOT] = eff_delta_dot
        nxt[:, BaseStateIndex.CURVATURE] = np.tan(eff_delta) / p.wheelbase
        nxt[:, BaseStateIndex.YAW_RATE] = v_next * nxt[:, BaseStateIndex.CURVATURE]

        return nxt, aux_states.copy()

    def compute_envelope(
        self,
        rollout: TrajectoryBatch,
        include_margin: bool = True,
    ) -> VehicleEnvelope:
        p = self._params
        xy = rollout.base_states[..., :2]
        heading = rollout.base_states[..., BaseStateIndex.HEADING]

        center = xy + np.stack([np.cos(heading), np.sin(heading)], axis=-1) * p.rear_axle_to_center
        width = p.width + (2.0 * p.safety_margin_lat if include_margin else 0.0)
        length = p.length + (2.0 * p.safety_margin_lon if include_margin else 0.0)
        corners = oriented_box_corners(center, heading, width, length)

        # Insert K=1 body axis -> (N, T, 1, ...)
        return VehicleEnvelope(
            body_corners=corners[:, :, None, :, :],
            body_centers=center[:, :, None, :],
            body_headings=heading[:, :, None],
        )

    def check_feasibility(
        self,
        rollout: TrajectoryBatch,
        allow_emergency_decel: bool = False,
    ) -> tuple[BoolArray, BoolArray]:
        p = self._params
        # Evaluate executed steps t >= 1 (if T > 1) so initial state transients don't falsely reject
        s_slice = slice(1, None) if rollout.num_steps > 1 else slice(None)
        b = rollout.base_states[:, s_slice, :]

        v = b[..., BaseStateIndex.V]
        a = b[..., BaseStateIndex.A]
        delta = b[..., BaseStateIndex.DELTA]
        curv = b[..., BaseStateIndex.CURVATURE]

        min_a = p.emergency_decel if allow_emergency_decel else p.min_lon_accel
        kinematics_ok = (
            (v >= -1e-3)
            & (v <= p.max_speed + 0.5)
            & (a >= min_a - 0.1)
            & (a <= p.max_lon_accel + 0.1)
            & (np.abs(delta) <= p.max_steer_angle + 1e-3)
            & (np.abs(curv) <= p.max_curvature + 1e-3)
        ).all(axis=-1)

        lat_acc = np.abs(v * v * curv)
        stability_ok = (lat_acc <= p.max_lat_accel + 0.1).all(axis=-1)
        return kinematics_ok, stability_ok
