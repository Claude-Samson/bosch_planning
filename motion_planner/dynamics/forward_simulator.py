"""Vehicle-agnostic batch closed-loop ForwardSimulator."""

from __future__ import annotations

import numpy as np

from ..core.state import TrajectoryBatch
from ..core.types import F64Array
from .batch_lqr import BatchLQRTracker
from .protocol import MotionModel, TrajectoryTracker


class ForwardSimulator:
    """Rolls out N reference pose trajectories through any MotionModel + TrajectoryTracker."""

    def __init__(
        self,
        motion_model: MotionModel,
        dt: float = 0.1,
        tracker: TrajectoryTracker | None = None,
        tracking_horizon: int | None = None,
    ) -> None:
        self.motion_model = motion_model
        self.dt = float(dt)
        self._tracker = tracker or BatchLQRTracker(
            wheelbase=motion_model.wheelbase,
            params=motion_model.params,
            dt=self.dt,
            tracking_horizon=tracking_horizon or max(int(round(1.0 / self.dt)), 2),
        )

    def forward(
        self,
        reference_poses: F64Array,
        init_base_state: F64Array,
        init_aux_state: F64Array,
        override_target_speed: F64Array | None = None,
        override_min_accel: float | None = None,
    ) -> TrajectoryBatch:
        """Simulate closed-loop tracking over reference_poses (N, T, 3)."""
        ref = np.asarray(reference_poses, dtype=np.float64)
        n_batch, n_steps, _ = ref.shape

        base_rollout = np.zeros((n_batch, n_steps, len(init_base_state)), dtype=np.float64)
        aux_rollout = np.zeros((n_batch, n_steps, len(init_aux_state)), dtype=np.float64)
        base_rollout[:, 0] = init_base_state
        aux_rollout[:, 0] = init_aux_state

        self._tracker.reset(ref)
        for t in range(1, n_steps):
            controls = self._tracker.compute_controls(
                step_idx=t - 1,
                base_states=base_rollout[:, t - 1],
                aux_states=aux_rollout[:, t - 1],
                override_target_speed=override_target_speed,
                override_min_accel=override_min_accel,
            )
            base_rollout[:, t], aux_rollout[:, t] = self.motion_model.propagate(
                base_states=base_rollout[:, t - 1],
                aux_states=aux_rollout[:, t - 1],
                controls=controls,
                dt=self.dt,
            )

        return TrajectoryBatch(
            base_states=base_rollout,
            aux_states=aux_rollout,
            dt=self.dt,
            frame="global",
        )
