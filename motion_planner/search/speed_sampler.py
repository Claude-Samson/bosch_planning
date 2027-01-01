"""Pure-NumPy polynomial speed sampler with enforced dynamic feasibility filtering.

Fixes verified upstream bugs in spline_planner.py:
1. Dynamic feasibility filter (speed, accel, a_y = v^2*|k|, max curvature) is enabled
   by default instead of hardcoded dyn_filter=False (spline_planner.py:142,147).
2. Stage-2 timestamps start at `t_offset` (first_stage_horizon, e.g., 3.0s) rather than
   `horizon - first_stage_horizon` (5.0s) (spline_planner.py:151).
3. Uses closed-form cubic velocity integration and arc-length interpolation rather than
   assuming fixed ds=0.1m indexing or requiring PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.math_utils import wrap_to_pi
from ..core.state import BaseStateIndex
from ..core.types import BaseVehicleParams, BoolArray, F64Array
from ..env.map_types import ReferenceLine


@dataclass(frozen=True)
class SampledBranch:
    """Single sampled kinematic branch along a ReferenceLine."""

    base_states: F64Array   # (T_seg, 9) BaseStateIndex
    times: F64Array         # (T_seg,) [s]
    ref_line: ReferenceLine
    s_end: float            # Arc-length position at branch end [m]
    feasible: bool


def cubic_velocity_coefficients(
    v0: float, a0: float, vf: float, af: float, tf: float
) -> tuple[float, float, float, float]:
    """Coefficients (c0, c1, c2, c3) for v(t) = c0 + c1*t + c2*t^2 + c3*t^3."""
    c0 = v0
    c1 = a0
    c2 = (-2.0 * a0 - af) / tf + 3.0 * (vf - v0) / (tf**2)
    c3 = (a0 + af) / (tf**2) + 2.0 * (v0 - vf) / (tf**3)
    return c0, c1, c2, c3


class SplineSpeedSampler:
    """Generates kinematically & dynamically filtered longitudinal speed profiles."""

    def __init__(
        self,
        params: BaseVehicleParams,
        wheelbase: float,
        dt: float = 0.1,
        stage1_num_speeds: int = 10,
        stage2_num_speeds: int = 5,
        terminal_dedup_dist: float = 0.5,
        dyn_filter: bool = True,
    ) -> None:
        self.params = params
        self.wheelbase = float(wheelbase)
        self.dt = float(dt)
        self.stage1_num_speeds = int(stage1_num_speeds)
        self.stage2_num_speeds = int(stage2_num_speeds)
        self.terminal_dedup_dist = float(terminal_dedup_dist)
        self.dyn_filter = bool(dyn_filter)

    def sample_branches(
        self,
        start_state: F64Array,
        ref_lines: Sequence[ReferenceLine],
        duration_s: float,
        t_offset_s: float = 0.0,
        s_offset: float | None = None,
        is_root: bool = True,
    ) -> list[SampledBranch]:
        """Sample branches over duration_s starting from start_state (9,)."""
        n_steps = max(int(round(duration_s / self.dt)), 1)
        v0 = float(max(start_state[BaseStateIndex.V], 0.0))
        a0 = float(start_state[BaseStateIndex.A])
        p = self.params

        branches: list[SampledBranch] = []
        terminal_pts: list[F64Array] = []

        for ref in ref_lines:
            if len(ref.s) < 2:
                continue
            if s_offset is None:
                dists = np.linalg.norm(ref.xy - start_state[:2][None, :], axis=-1)
                s0 = float(ref.s[int(np.argmin(dists))])
            else:
                s0 = float(s_offset)

            s_idx = int(np.searchsorted(ref.s, s0))
            s_idx = min(max(s_idx, 0), len(ref.speed_limit) - 1)
            local_limit = min(float(ref.speed_limit[s_idx]), p.max_speed)

            if is_root:
                v_min = max(v0 + p.min_lon_accel * duration_s, 0.0)
                v_max = min(v0 + p.max_lon_accel * duration_s, local_limit)
                n_grid = self.stage1_num_speeds
            else:
                v_min = max(v0 + 0.5 * p.min_lon_accel * duration_s, 0.0)
                v_max = min(v0 + 0.5 * p.max_lon_accel * duration_s, local_limit)
                n_grid = self.stage2_num_speeds

            if v_max < v_min:
                v_max = v_min
            v_grid = np.linspace(v_min, v_max, n_grid)

            # Unwrap reference yaw once for clean interpolation
            ref_yaw_unwrapped = np.unwrap(ref.yaw)

            for vf in v_grid:
                branch = self._eval_single(
                    v0=v0,
                    a0=a0,
                    vf=float(vf),
                    tf=duration_s,
                    n_steps=n_steps,
                    t_offset_s=t_offset_s,
                    s0=s0,
                    ref=ref,
                    ref_yaw_unwrapped=ref_yaw_unwrapped,
                )
                if branch is None:
                    continue

                end_xy = branch.base_states[-1, :2]
                if terminal_pts:
                    min_d = min(float(np.linalg.norm(end_xy - pt)) for pt in terminal_pts)
                    if min_d < self.terminal_dedup_dist:
                        continue
                terminal_pts.append(end_xy)
                branches.append(branch)

        if not branches:
            return []

        if self.dyn_filter:
            feasible_branches = [b for b in branches if b.feasible]
            if feasible_branches:
                return feasible_branches
            # Deterministic safe fallback: return lowest peak-lateral-accel / gentlest braking branch
            branches.sort(
                key=lambda b: float(
                    np.max(
                        np.abs(b.base_states[:, BaseStateIndex.V] ** 2 * b.base_states[:, BaseStateIndex.CURVATURE])
                    )
                    + np.max(np.abs(b.base_states[:, BaseStateIndex.A]))
                )
            )
            return branches[:1]

        return branches

    def _eval_single(
        self,
        v0: float,
        a0: float,
        vf: float,
        tf: float,
        n_steps: int,
        t_offset_s: float,
        s0: float,
        ref: ReferenceLine,
        ref_yaw_unwrapped: F64Array,
    ) -> SampledBranch | None:
        # Local time steps excluding t=0 -> (n_steps,)
        t = np.arange(1, n_steps + 1, dtype=np.float64) * (tf / n_steps)
        c0, c1, c2, c3 = cubic_velocity_coefficients(v0, a0, vf, 0.0, tf)

        v = c0 + c1 * t + c2 * (t**2) + c3 * (t**3)
        a = c1 + 2.0 * c2 * t + 3.0 * c3 * (t**2)
        # Closed-form integral of v(t)
        s = s0 + c0 * t + 0.5 * c1 * (t**2) + (c2 / 3.0) * (t**3) + 0.25 * c3 * (t**4)

        if float(s[-1]) > float(ref.s[-1]) + 1e-6:
            return None
        if float(np.min(v)) < -0.05:
            return None

        v_clipped = np.maximum(v, 0.0)
        s_clipped = np.clip(s, ref.s[0], ref.s[-1])

        x = np.interp(s_clipped, ref.s, ref.xy[:, 0])
        y = np.interp(s_clipped, ref.s, ref.xy[:, 1])
        yaw = wrap_to_pi(np.interp(s_clipped, ref.s, ref_yaw_unwrapped))
        curv = np.interp(s_clipped, ref.s, ref.curvature)
        delta = np.arctan(self.wheelbase * curv)
        delta_dot = np.gradient(delta, self.dt) if len(delta) > 1 else np.zeros_like(delta)
        yaw_rate = v_clipped * curv

        states = np.zeros((n_steps, BaseStateIndex.size()), dtype=np.float64)
        states[:, BaseStateIndex.X] = x
        states[:, BaseStateIndex.Y] = y
        states[:, BaseStateIndex.HEADING] = yaw
        states[:, BaseStateIndex.V] = v_clipped
        states[:, BaseStateIndex.A] = a
        states[:, BaseStateIndex.DELTA] = delta
        states[:, BaseStateIndex.DELTA_DOT] = delta_dot
        states[:, BaseStateIndex.YAW_RATE] = yaw_rate
        states[:, BaseStateIndex.CURVATURE] = curv

        feasible = bool(self.check_dynamic_feasibility(states[None, ...])[0])
        return SampledBranch(
            base_states=states,
            times=t + t_offset_s,
            ref_line=ref,
            s_end=float(s_clipped[-1]),
            feasible=feasible,
        )

    def check_dynamic_feasibility(self, batch_states: F64Array) -> BoolArray:
        """Check speed, acceleration, lateral acceleration a_y = v^2*|k|, and curvature bounds."""
        p = self.params
        v = batch_states[..., BaseStateIndex.V]
        a = batch_states[..., BaseStateIndex.A]
        curv = np.abs(batch_states[..., BaseStateIndex.CURVATURE])
        delta = np.abs(batch_states[..., BaseStateIndex.DELTA])
        lat_acc = (v**2) * curv

        return (
            (v >= -1e-3)
            & (v <= p.max_speed + 1e-3)
            & (a >= p.min_lon_accel - 1e-2)
            & (a <= p.max_lon_accel + 1e-2)
            & (lat_acc <= p.max_lat_accel + 1e-2)
            & (curv <= p.max_curvature + 1e-3)
            & (delta <= p.max_steer_angle + 1e-3)
        ).all(axis=-1)
