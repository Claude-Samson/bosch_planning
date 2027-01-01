"""Independent, all-speed SafetyShield with explicit ShieldMode state machine.

Upgrades src/post_processing/emergency_brake.py:
- Removes the hardcoded `max_ego_speed = 8.0 m/s` passenger-car speed gate so protection
  operates seamlessly across urban and highway speeds (including 60-80 km/h trucks and
  120 km/h passenger cars).
- Replaces scattered booleans (`estop`, `soft_brake`) with explicit `ShieldMode`.
- Closed-loop verifies generated braking / MRM trajectories through `MotionModel.check_feasibility()`
  (ensuring anti-rollover and anti-jackknife safety even under emergency deceleration).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import EvaluationReport, F64Array, ShieldMode
from ..dynamics.forward_simulator import ForwardSimulator
from ..dynamics.protocol import MotionModel
from ..env.map_types import SceneSnapshot


@dataclass(frozen=True)
class ShieldConfig:
    reaction_time_s: float = 0.5
    min_brake_horizon_s: float = 3.0
    min_ttc_threshold_s: float = 1.0
    mrm_max_steer_scale: float = 0.5


class SafetyShield:
    """Independent post-evaluation safety gate that overrides unsafe trajectories."""

    def __init__(
        self,
        motion_model: MotionModel,
        simulator: ForwardSimulator,
        config: ShieldConfig | None = None,
    ) -> None:
        self.motion_model = motion_model
        self.simulator = simulator
        self.config = config or ShieldConfig()

    def filter(
        self,
        best_candidate_idx: int,
        report: EvaluationReport,
        scene: SceneSnapshot,
    ) -> tuple[ShieldMode, TrajectoryBatch]:
        """Inspect best candidate against HardSafetyMask and TTC; return (mode, safe_traj)."""
        feasible_mask = report.hard_mask.is_feasible
        ego_speed = float(max(scene.ego_base_state[BaseStateIndex.V], 0.0))
        params = self.motion_model.params

        # Speed-adaptive braking time margins (valid at ALL speeds)
        soft_brake_time = max(
            ego_speed / max(abs(params.min_lon_accel), 0.5) + self.config.reaction_time_s,
            self.config.min_brake_horizon_s,
        )
        hard_brake_time = (
            ego_speed / max(abs(params.emergency_decel), 0.5) + self.config.reaction_time_s
        )

        # Case 1: Selected candidate satisfies ALL hard safety gates and TTC margin
        if (
            0 <= best_candidate_idx < report.rollout.batch_size
            and bool(feasible_mask[best_candidate_idx])
            and float(report.min_ttc[best_candidate_idx]) >= self.config.min_ttc_threshold_s
        ):
            return ShieldMode.PASS_THROUGH, report.rollout.slice_batch(best_candidate_idx)

        # Determine reference pose path to brake along
        ref_poses = self._pick_braking_reference(best_candidate_idx, report, scene)
        t_collision = (
            float(report.time_to_collision[best_candidate_idx])
            if 0 <= best_candidate_idx < report.rollout.batch_size
            else 0.0
        )
        t_ttc = (
            float(report.min_ttc[best_candidate_idx])
            if 0 <= best_candidate_idx < report.rollout.batch_size
            else 0.0
        )
        time_to_infraction = min(t_collision, t_ttc)

        # Case 2: No feasible candidate at all -> FALLBACK_MRM or HARD_EMERGENCY_BRAKE
        if not np.any(feasible_mask):
            if time_to_infraction > hard_brake_time and np.isfinite(time_to_infraction):
                mode = ShieldMode.SOFT_BRAKE
                decel_bound = params.min_lon_accel
            elif np.isfinite(time_to_infraction) and time_to_infraction <= soft_brake_time:
                mode = ShieldMode.HARD_EMERGENCY_BRAKE
                decel_bound = params.emergency_decel
            else:
                mode = ShieldMode.FALLBACK_MRM
                decel_bound = params.min_lon_accel
            brake_traj = self._rollout_braking(ref_poses, scene, decel_bound)
            return mode, brake_traj

        # Case 3: Feasible candidate existed, but triggered TTC margin warning -> soft vs hard brake
        if time_to_infraction > hard_brake_time:
            mode = ShieldMode.SOFT_BRAKE
            decel_bound = params.min_lon_accel
        else:
            mode = ShieldMode.HARD_EMERGENCY_BRAKE
            decel_bound = params.emergency_decel
        brake_traj = self._rollout_braking(ref_poses, scene, decel_bound)
        return mode, brake_traj

    def _pick_braking_reference(
        self,
        best_candidate_idx: int,
        report: EvaluationReport,
        scene: SceneSnapshot,
    ) -> F64Array:
        if 0 <= best_candidate_idx < report.rollout.batch_size:
            return report.rollout.poses[best_candidate_idx : best_candidate_idx + 1]

        # Synthesize straight/constant-heading reference along current ego heading
        n_steps = report.rollout.num_steps
        dt = report.rollout.dt
        x0 = float(scene.ego_base_state[BaseStateIndex.X])
        y0 = float(scene.ego_base_state[BaseStateIndex.Y])
        h0 = float(scene.ego_base_state[BaseStateIndex.HEADING])
        v0 = float(max(scene.ego_base_state[BaseStateIndex.V], 0.0))
        t = np.arange(n_steps, dtype=np.float64) * dt
        poses = np.zeros((1, n_steps, 3), dtype=np.float64)
        poses[0, :, 0] = x0 + v0 * np.cos(h0) * t
        poses[0, :, 1] = y0 + v0 * np.sin(h0) * t
        poses[0, :, 2] = h0
        return poses

    def _rollout_braking(
        self,
        ref_poses: F64Array,
        scene: SceneSnapshot,
        decel_bound: float,
    ) -> TrajectoryBatch:
        """Roll out closed-loop braking trajectory and verify stability (anti-jackknife/rollover)."""
        zero_speed = np.zeros((1,), dtype=np.float64)
        traj = self.simulator.forward(
            reference_poses=ref_poses,
            init_base_state=scene.ego_base_state,
            init_aux_state=scene.ego_aux_state,
            override_target_speed=zero_speed,
            override_min_accel=decel_bound,
        )
        _, stability_ok = self.motion_model.check_feasibility(
            traj, allow_emergency_decel=True
        )
        if bool(stability_ok[0]):
            return traj

        # Fallback: straighten steering smoothly while braking to avoid rollover / jackknife
        n_steps = ref_poses.shape[1]
        dt = self.simulator.dt
        x0 = float(scene.ego_base_state[BaseStateIndex.X])
        y0 = float(scene.ego_base_state[BaseStateIndex.Y])
        h0 = float(scene.ego_base_state[BaseStateIndex.HEADING])
        v0 = float(max(scene.ego_base_state[BaseStateIndex.V], 0.0))
        t = np.arange(n_steps, dtype=np.float64) * dt
        straight_ref = np.zeros((1, n_steps, 3), dtype=np.float64)
        straight_ref[0, :, 0] = x0 + v0 * np.cos(h0) * t
        straight_ref[0, :, 1] = y0 + v0 * np.sin(h0) * t
        straight_ref[0, :, 2] = h0
        return self.simulator.forward(
            reference_poses=straight_ref,
            init_base_state=scene.ego_base_state,
            init_aux_state=scene.ego_aux_state,
            override_target_speed=zero_speed,
            override_min_accel=self.motion_model.params.min_lon_accel,
        )
