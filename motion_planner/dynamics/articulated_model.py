"""Articulated Tractor + Semi-Trailer MotionModel plugin (K=2, D_aux=2)."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from ..core.math_utils import oriented_box_corners, wrap_to_pi
from ..core.state import BaseStateIndex, ControlIndex, TrajectoryBatch, VehicleEnvelope
from ..core.types import ArticulatedParams, BoolArray, F64Array


class ArticulatedAuxIndex(IntEnum):
    """Auxiliary state indices for articulated tractor-semitrailer vehicles."""

    THETA2 = 0     # Semi-trailer heading [rad]
    YAW_RATE2 = 1  # Semi-trailer yaw rate [rad/s]


class ArticulatedTruckModel:
    """Batch-vectorized kinematic tractor-semitrailer model with off-tracking & jackknife checks."""

    def __init__(self, params: ArticulatedParams | None = None) -> None:
        self._params = params or ArticulatedParams()

    @property
    def params(self) -> ArticulatedParams:
        return self._params

    @property
    def wheelbase(self) -> float:
        return self._params.tractor_wheelbase

    @property
    def num_bodies(self) -> int:
        return 2

    @property
    def aux_dim(self) -> int:
        return 2

    def propagate(
        self,
        base_states: F64Array,
        aux_states: F64Array,
        controls: F64Array,
        dt: float,
    ) -> tuple[F64Array, F64Array]:
        p = self._params
        nxt_base = base_states.copy()
        nxt_aux = aux_states.copy()

        v = base_states[:, BaseStateIndex.V]
        a = base_states[:, BaseStateIndex.A]
        theta1 = base_states[:, BaseStateIndex.HEADING]
        delta = base_states[:, BaseStateIndex.DELTA]
        theta2 = aux_states[:, ArticulatedAuxIndex.THETA2]

        cmd_a = np.clip(
            controls[:, ControlIndex.ACCEL_CMD], p.emergency_decel, p.max_lon_accel
        )
        cmd_delta_dot = np.clip(
            controls[:, ControlIndex.STEER_RATE_CMD], -p.max_steer_rate, p.max_steer_rate
        )

        # Actuator first-order lags (e.g., pneumatic brake lag + power steering lag)
        alpha_a = dt / (dt + p.accel_time_constant)
        alpha_s = dt / (dt + p.steer_time_constant)
        eff_a = a + alpha_a * (cmd_a - a)
        ideal_delta = delta + dt * cmd_delta_dot
        eff_delta = np.clip(
            delta + alpha_s * (ideal_delta - delta),
            -p.max_steer_angle,
            p.max_steer_angle,
        )
        eff_delta_dot = (eff_delta - delta) / dt

        v_next = np.maximum(v + eff_a * dt, 0.0)
        eff_a_real = (v_next - v) / dt

        curv1 = np.tan(delta) / p.tractor_wheelbase
        yaw_rate1 = v * curv1

        # Exact no-lateral-slip articulated trailer kinematics:
        # theta2_dot = (v / L2) * sin(theta1 - theta2) - (h / L2) * yaw_rate1 * cos(theta1 - theta2)
        gamma = wrap_to_pi(theta1 - theta2)
        yaw_rate2 = (
            (v / p.trailer_wheelbase) * np.sin(gamma)
            - (p.hitch_offset / p.trailer_wheelbase) * yaw_rate1 * np.cos(gamma)
        )

        nxt_base[:, BaseStateIndex.X] = base_states[:, BaseStateIndex.X] + v * np.cos(theta1) * dt
        nxt_base[:, BaseStateIndex.Y] = base_states[:, BaseStateIndex.Y] + v * np.sin(theta1) * dt
        nxt_base[:, BaseStateIndex.HEADING] = wrap_to_pi(theta1 + yaw_rate1 * dt)
        nxt_base[:, BaseStateIndex.V] = v_next
        nxt_base[:, BaseStateIndex.A] = eff_a_real
        nxt_base[:, BaseStateIndex.DELTA] = eff_delta
        nxt_base[:, BaseStateIndex.DELTA_DOT] = eff_delta_dot
        nxt_base[:, BaseStateIndex.CURVATURE] = np.tan(eff_delta) / p.tractor_wheelbase
        nxt_base[:, BaseStateIndex.YAW_RATE] = v_next * nxt_base[:, BaseStateIndex.CURVATURE]

        theta2_next = wrap_to_pi(theta2 + yaw_rate2 * dt)
        gamma_next = wrap_to_pi(nxt_base[:, BaseStateIndex.HEADING] - theta2_next)
        yaw_rate2_next = (
            (v_next / p.trailer_wheelbase) * np.sin(gamma_next)
            - (p.hitch_offset / p.trailer_wheelbase)
            * nxt_base[:, BaseStateIndex.YAW_RATE]
            * np.cos(gamma_next)
        )
        nxt_aux[:, ArticulatedAuxIndex.THETA2] = theta2_next
        nxt_aux[:, ArticulatedAuxIndex.YAW_RATE2] = yaw_rate2_next

        return nxt_base, nxt_aux

    def compute_envelope(
        self,
        rollout: TrajectoryBatch,
        include_margin: bool = True,
    ) -> VehicleEnvelope:
        p = self._params
        xy1 = rollout.base_states[..., :2]
        theta1 = rollout.base_states[..., BaseStateIndex.HEADING]
        theta2 = rollout.aux_states[..., ArticulatedAuxIndex.THETA2]

        dir1 = np.stack([np.cos(theta1), np.sin(theta1)], axis=-1)
        dir2 = np.stack([np.cos(theta2), np.sin(theta2)], axis=-1)

        # Body 0: tractor
        tractor_center = xy1 + dir1 * p.tractor_rear_axle_to_center
        m_lat = 2.0 * p.safety_margin_lat if include_margin else 0.0
        m_lon = 2.0 * p.safety_margin_lon if include_margin else 0.0
        tractor_corners = oriented_box_corners(
            tractor_center, theta1, p.tractor_width + m_lat, p.tractor_length + m_lon
        )

        # Body 1: semi-trailer via kingpin -> trailer axle -> trailer box center
        hitch_xy = xy1 - dir1 * p.hitch_offset
        trailer_axle_xy = hitch_xy - dir2 * p.trailer_wheelbase
        trailer_center = trailer_axle_xy + dir2 * p.trailer_axle_to_center
        trailer_corners = oriented_box_corners(
            trailer_center, theta2, p.trailer_width + m_lat, p.trailer_length + m_lon
        )

        return VehicleEnvelope(
            body_corners=np.stack([tractor_corners, trailer_corners], axis=2),
            body_centers=np.stack([tractor_center, trailer_center], axis=2),
            body_headings=np.stack([theta1, theta2], axis=2),
        )

    def check_feasibility(
        self,
        rollout: TrajectoryBatch,
        allow_emergency_decel: bool = False,
    ) -> tuple[BoolArray, BoolArray]:
        p = self._params
        s_slice = slice(1, None) if rollout.num_steps > 1 else slice(None)
        b = rollout.base_states[:, s_slice, :]
        a_aux = rollout.aux_states[:, s_slice, :]

        v = b[..., BaseStateIndex.V]
        a = b[..., BaseStateIndex.A]
        delta = b[..., BaseStateIndex.DELTA]
        curv = b[..., BaseStateIndex.CURVATURE]
        theta1 = b[..., BaseStateIndex.HEADING]
        theta2 = a_aux[..., ArticulatedAuxIndex.THETA2]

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
        gamma = np.abs(wrap_to_pi(theta1 - theta2))
        gamma_limit = p.jackknife_limit_angle if allow_emergency_decel else p.max_articulation_angle
        stability_ok = (
            (lat_acc <= p.max_lat_accel + 0.1) & (gamma <= gamma_limit)
        ).all(axis=-1)
        return kinematics_ok, stability_ok
