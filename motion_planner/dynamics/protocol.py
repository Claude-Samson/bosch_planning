"""Vehicle-agnostic MotionModel and TrajectoryTracker protocols."""

from __future__ import annotations

from typing import Protocol

from ..core.state import TrajectoryBatch, VehicleEnvelope
from ..core.types import BaseVehicleParams, BoolArray, F64Array


class MotionModel(Protocol):
    """Pluggable ground-vehicle kinematics/dynamics & footprint model."""

    @property
    def params(self) -> BaseVehicleParams: ...

    @property
    def wheelbase(self) -> float: ...

    @property
    def num_bodies(self) -> int: ...

    @property
    def aux_dim(self) -> int: ...

    def propagate(
        self,
        base_states: F64Array,  # (N, 9)
        aux_states: F64Array,   # (N, D_aux)
        controls: F64Array,     # (N, 2)
        dt: float,
    ) -> tuple[F64Array, F64Array]: ...

    def compute_envelope(
        self,
        rollout: TrajectoryBatch,
        include_margin: bool = True,
    ) -> VehicleEnvelope: ...

    def check_feasibility(
        self,
        rollout: TrajectoryBatch,
        allow_emergency_decel: bool = False,
    ) -> tuple[BoolArray, BoolArray]: ...


class TrajectoryTracker(Protocol):
    """Closed-loop batch trajectory tracking controller."""

    def reset(self, reference_poses: F64Array) -> None: ...

    def compute_controls(
        self,
        step_idx: int,
        base_states: F64Array,
        aux_states: F64Array,
        override_target_speed: F64Array | None = None,
        override_min_accel: float | None = None,
    ) -> F64Array: ...
