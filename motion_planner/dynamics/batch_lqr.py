"""NuPlan-free, vehicle-parameterized Batch LQR Trajectory Tracker.

Extracted and refactored from src/post_processing/forward_simulation/batch_lqr.py
and batch_lqr_utils.py with zero Pacifica hardcoding and zero nuplan imports.
"""

from __future__ import annotations

import numpy as np

from ..core.math_utils import wrap_to_pi
from ..core.state import BaseStateIndex, ControlIndex
from ..core.types import BaseVehicleParams, F64Array

_INITIAL_CURVATURE_PENALTY = 1e-10


def _batch_matmul(a: F64Array, b: F64Array) -> F64Array:
    return np.einsum("bij,bjk->bik", a, b)


def _integrate_profile(init_val: F64Array, derivs: F64Array, dt: float) -> F64Array:
    cumsum = np.cumsum(derivs * dt, axis=-1)
    return init_val[..., None] + np.pad(cumsum, [(0, 0), (1, 0)], mode="constant")


def _banded_diff_matrix(num_rows: int) -> F64Array:
    mat = np.zeros((num_rows, num_rows + 1), dtype=np.float64)
    eye = np.eye(num_rows, dtype=np.float64)
    mat[:, 1:] = eye
    mat[:, :-1] = -eye
    return mat


def estimate_velocity_curvature_profiles(
    poses: F64Array,
    dt: float,
    jerk_penalty: float = 1e-4,
    curvature_rate_penalty: float = 1e-2,
) -> tuple[F64Array, F64Array]:
    """Regularized least-squares velocity & curvature estimation from (N, T, 3) poses."""
    batch_size, num_poses, _ = poses.shape
    if num_poses < 3:
        vel = np.zeros((batch_size, max(num_poses - 1, 1)), dtype=np.float64)
        curv = np.zeros((batch_size, max(num_poses - 1, 1)), dtype=np.float64)
        return vel, curv

    pose_diff = np.diff(poses, axis=1)
    xy_disp = pose_diff[..., :2]
    head_disp = wrap_to_pi(pose_diff[..., 2])
    m = xy_disp.shape[1]

    # 1. Fit initial velocity + acceleration profile
    y_vel = xy_disp.reshape(batch_size, -1)
    headings = poses[:, :-1, 2]
    a_col = np.zeros_like(y_vel)
    a_col[:, 0::2] = np.cos(headings)
    a_col[:, 1::2] = np.sin(headings)

    mat_a = np.repeat(a_col[..., None] * (dt**2), m, axis=2)
    mat_a[..., 0] = a_col * dt
    upper_mask = np.repeat(np.triu(np.ones((m, m), dtype=bool), k=1), 2, axis=0)
    mat_a[:, upper_mask] = 0.0

    mat_a_t = np.transpose(mat_a, (0, 2, 1))
    gram = _batch_matmul(mat_a_t, mat_a)
    if m > 2:
        banded = _banded_diff_matrix(m - 2)
        reg = np.block([np.zeros((len(banded), 1)), banded])
        reg_b = np.repeat(reg[None, ...], batch_size, axis=0)
        reg_t = np.transpose(reg_b, (0, 2, 1))
        gram = gram + jerk_penalty * _batch_matmul(reg_t, reg_b)
    else:
        gram = gram + jerk_penalty * np.eye(m, dtype=np.float64)[None, ...]

    sol_v = np.einsum("bij,bj->bi", _batch_matmul(np.linalg.pinv(gram), mat_a_t), y_vel)
    v0 = np.maximum(sol_v[:, 0], 0.0)
    acc_prof = sol_v[:, 1:]
    vel_prof = np.maximum(_integrate_profile(v0, acc_prof, dt), 0.0)

    # 2. Fit initial curvature + curvature-rate profile
    mat_c = np.repeat(np.tri(m, dtype=np.float64)[None, ...], batch_size, axis=0)
    mat_c[:, :, 0] = vel_prof * dt
    vel_dt2 = vel_prof * (dt**2)
    mat_c[:, 1:, 1:] *= vel_dt2[:, None, 1:].transpose(0, 2, 1)

    q_mat = curvature_rate_penalty * np.eye(m, dtype=np.float64)
    q_mat[0, 0] = _INITIAL_CURVATURE_PENALTY
    mat_c_t = np.transpose(mat_c, (0, 2, 1))
    sol_c = np.einsum(
        "bij,bj->bi",
        _batch_matmul(np.linalg.pinv(_batch_matmul(mat_c_t, mat_c) + q_mat), mat_c_t),
        head_disp,
    )
    curv_prof = _integrate_profile(sol_c[:, 0], sol_c[:, 1:], dt)
    return vel_prof, curv_prof


class BatchLQRTracker:
    """Decoupled longitudinal + lateral finite-horizon LQR tracker for any wheelbase."""

    def __init__(
        self,
        wheelbase: float,
        params: BaseVehicleParams,
        dt: float = 0.1,
        tracking_horizon: int = 10,
        q_lon: float = 10.0,
        r_lon: float = 1.0,
        q_lat: tuple[float, float, float] = (1.0, 10.0, 0.0),
        r_lat: float = 1.0,
        stopping_gain: float = 0.5,
        stopping_velocity: float = 0.2,
    ) -> None:
        self._wheelbase = float(wheelbase)
        self._params = params
        self._dt = float(dt)
        self._horizon = max(int(tracking_horizon), 2)
        self._q_lon = float(q_lon)
        self._r_lon = float(r_lon)
        self._q_lat = np.diag(np.asarray(q_lat, dtype=np.float64))
        self._r_lat = np.array([[float(r_lat)]], dtype=np.float64)
        self._stopping_gain = float(stopping_gain)
        self._stopping_velocity = float(stopping_velocity)

        self._ref_poses: F64Array | None = None
        self._vel_profile: F64Array | None = None
        self._curv_profile: F64Array | None = None

    def reset(self, reference_poses: F64Array) -> None:
        self._ref_poses = np.asarray(reference_poses, dtype=np.float64)
        self._vel_profile, self._curv_profile = estimate_velocity_curvature_profiles(
            self._ref_poses, self._dt
        )

    def compute_controls(
        self,
        step_idx: int,
        base_states: F64Array,
        aux_states: F64Array,
        override_target_speed: F64Array | None = None,
        override_min_accel: float | None = None,
    ) -> F64Array:
        if self._ref_poses is None or self._vel_profile is None or self._curv_profile is None:
            raise RuntimeError("BatchLQRTracker.reset() must be called before compute_controls()")

        batch_size = len(base_states)
        ref_t = min(step_idx, self._ref_poses.shape[1] - 1)
        ref_pose = self._ref_poses[:, ref_t]

        # Lateral tracking error in reference Frenet frame
        dx = base_states[:, BaseStateIndex.X] - ref_pose[:, 0]
        dy = base_states[:, BaseStateIndex.Y] - ref_pose[:, 1]
        ref_h = ref_pose[:, 2]
        lat_err = -dx * np.sin(ref_h) + dy * np.cos(ref_h)
        head_err = wrap_to_pi(base_states[:, BaseStateIndex.HEADING] - ref_h)
        lat_state = np.stack([lat_err, head_err, base_states[:, BaseStateIndex.DELTA]], axis=-1)

        cur_v = base_states[:, BaseStateIndex.V]
        num_vel = self._vel_profile.shape[1]
        lookahead_idx = min(step_idx + self._horizon, num_vel - 1)
        if override_target_speed is not None:
            ref_v = np.asarray(override_target_speed, dtype=np.float64)
        else:
            ref_v = self._vel_profile[:, lookahead_idx]

        # Build curvature horizon (batch, horizon)
        curv_h = np.zeros((batch_size, self._horizon), dtype=np.float64)
        start_c = min(step_idx, num_vel - 1)
        end_c = min(start_c + self._horizon, num_vel)
        seg_len = end_c - start_c
        curv_h[:, :seg_len] = self._curv_profile[:, start_c:end_c]
        if seg_len < self._horizon:
            curv_h[:, seg_len:] = self._curv_profile[:, end_c - 1, None]

        accel_cmd = np.zeros(batch_size, dtype=np.float64)
        steer_rate_cmd = np.zeros(batch_size, dtype=np.float64)

        stop_mask = (ref_v <= self._stopping_velocity) & (cur_v <= self._stopping_velocity)
        if np.any(stop_mask):
            accel_cmd[stop_mask] = -self._stopping_gain * (cur_v[stop_mask] - ref_v[stop_mask])
            steer_rate_cmd[stop_mask] = 0.0

        active = ~stop_mask
        if np.any(active):
            b_lon = self._horizon * self._dt
            err_v = cur_v[active] - ref_v[active]
            a_act = -(b_lon * self._q_lon * err_v) / (b_lon * self._q_lon * b_lon + self._r_lon)
            min_a = (
                override_min_accel if override_min_accel is not None else self._params.min_lon_accel
            )
            a_act = np.clip(a_act, min_a, self._params.max_lon_accel)
            accel_cmd[active] = a_act

            v_prof = _integrate_profile(
                cur_v[active],
                np.repeat(a_act[:, None], self._horizon, axis=-1),
                self._dt,
            )[:, : self._horizon]
            v_prof = np.maximum(v_prof, 0.0)
            steer_rate_cmd[active] = self._lateral_lqr(
                lat_state[active], v_prof, curv_h[active]
            )

        min_a_all = (
            override_min_accel if override_min_accel is not None else self._params.min_lon_accel
        )
        accel_cmd = np.clip(accel_cmd, min_a_all, self._params.max_lon_accel)
        steer_rate_cmd = np.clip(
            steer_rate_cmd, -self._params.max_steer_rate, self._params.max_steer_rate
        )

        controls = np.zeros((batch_size, ControlIndex.size()), dtype=np.float64)
        controls[:, ControlIndex.ACCEL_CMD] = accel_cmd
        controls[:, ControlIndex.STEER_RATE_CMD] = steer_rate_cmd
        return controls

    def _lateral_lqr(
        self,
        init_lat_state: F64Array,
        vel_profile: F64Array,
        curv_profile: F64Array,
    ) -> F64Array:
        batch = vel_profile.shape[0]
        eye3 = np.eye(3, dtype=np.float64)
        in_mat = np.array([[0.0], [0.0], [self._dt]], dtype=np.float64)

        mat_a = np.tile(eye3[None, ...], (batch, 1, 1))
        mat_b = np.zeros((batch, 3, 1), dtype=np.float64)
        vec_g = np.zeros((batch, 3), dtype=np.float64)

        for k in range(self._horizon):
            vk = vel_profile[:, k]
            ck = curv_profile[:, k]
            step_a = np.tile(eye3[None, ...], (batch, 1, 1))
            step_a[:, 0, 1] = vk * self._dt
            step_a[:, 1, 2] = vk * self._dt / self._wheelbase

            aff = np.zeros((batch, 3), dtype=np.float64)
            aff[:, 1] = -vk * ck * self._dt

            mat_a = _batch_matmul(step_a, mat_a)
            mat_b = _batch_matmul(step_a, mat_b) + in_mat
            vec_g = np.einsum("bij,bj->bi", step_a, vec_g) + aff

        zero_err = np.einsum("bij,bj->bi", mat_a, init_lat_state) + vec_g
        zero_err[:, 1:] = wrap_to_pi(zero_err[:, 1:])

        bt = mat_b.transpose(0, 2, 1)
        bt_q = np.einsum("bij,jk->bik", bt, self._q_lat)
        denom = np.einsum("bij,bji->bi", bt_q, mat_b) + self._r_lat[0, 0]
        numer = np.einsum("bij,bj->bi", bt_q, zero_err)
        return np.squeeze(-numer / denom, axis=-1)
