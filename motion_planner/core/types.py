"""Core vehicle-agnostic types, parameter schemas, and state-machine enums."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from ..env.map_types import ReferenceLine
    from .state import TrajectoryBatch, VehicleEnvelope

F64Array = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class ShieldMode(Enum):
    """Explicit state machine for SafetyShield interventions."""

    PASS_THROUGH = "pass_through"
    SOFT_BRAKE = "soft_brake"
    HARD_EMERGENCY_BRAKE = "hard_ebrake"
    FALLBACK_MRM = "fallback_mrm"


class PlanStatus(Enum):
    """Top-level planning outcome status."""

    OPTIMAL = "optimal"
    FEASIBLE_FALLBACK = "feasible_fallback"
    SHIELD_OVERRIDE = "shield_override"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True)
class BaseVehicleParams:
    """Common kinematic, dynamic, and safety margin limits for any ground vehicle."""

    max_speed: float = 25.0
    max_steer_angle: float = 0.7
    max_steer_rate: float = 0.6
    max_lon_accel: float = 2.4
    min_lon_accel: float = -3.5
    emergency_decel: float = -5.0
    max_lat_accel: float = 3.5
    max_curvature: float = 0.3
    accel_time_constant: float = 0.2
    steer_time_constant: float = 0.05
    safety_margin_lon: float = 0.15
    safety_margin_lat: float = 0.10


@dataclass(frozen=True)
class SingleBodyParams(BaseVehicleParams):
    """Single rigid-body vehicle (passenger car, SUV, shuttle, mobile robot)."""

    wheelbase: float = 3.089
    front_overhang: float = 0.96
    rear_overhang: float = 1.127
    width: float = 2.297

    @property
    def length(self) -> float:
        return self.wheelbase + self.front_overhang + self.rear_overhang

    @property
    def rear_axle_to_center(self) -> float:
        return 0.5 * (self.wheelbase + self.front_overhang - self.rear_overhang)


@dataclass(frozen=True)
class ArticulatedParams(BaseVehicleParams):
    """Articulated tractor + semi-trailer vehicle."""

    tractor_wheelbase: float = 3.8
    tractor_front_overhang: float = 1.4
    tractor_rear_overhang: float = 1.0
    tractor_width: float = 2.55
    # Longitudinal offset from tractor rear axle to fifth-wheel kingpin.
    # Positive means behind the rear axle; negative means ahead of the rear axle.
    hitch_offset: float = -0.3
    trailer_wheelbase: float = 8.5
    trailer_front_overhang: float = 1.6
    trailer_rear_overhang: float = 3.2
    trailer_width: float = 2.55
    max_articulation_angle: float = 0.78
    jackknife_limit_angle: float = 1.05
    max_lon_accel: float = 1.2
    min_lon_accel: float = -3.0
    emergency_decel: float = -4.2
    max_lat_accel: float = 2.0
    max_curvature: float = 0.14
    accel_time_constant: float = 0.35
    steer_time_constant: float = 0.12
    safety_margin_lon: float = 0.30
    safety_margin_lat: float = 0.15

    @property
    def tractor_length(self) -> float:
        return (
            self.tractor_wheelbase
            + self.tractor_front_overhang
            + self.tractor_rear_overhang
        )

    @property
    def tractor_rear_axle_to_center(self) -> float:
        return 0.5 * (
            self.tractor_wheelbase
            + self.tractor_front_overhang
            - self.tractor_rear_overhang
        )

    @property
    def trailer_length(self) -> float:
        return (
            self.trailer_wheelbase
            + self.trailer_front_overhang
            + self.trailer_rear_overhang
        )

    @property
    def trailer_axle_to_center(self) -> float:
        return 0.5 * (
            self.trailer_wheelbase
            + self.trailer_front_overhang
            - self.trailer_rear_overhang
        )


@dataclass(frozen=True)
class HardSafetyMask:
    """Hard constraint gate: a candidate is feasible iff all flags hold."""

    collision_free: BoolArray
    drivable_area_ok: BoolArray
    driving_direction_ok: BoolArray
    kinematics_ok: BoolArray
    stability_ok: BoolArray

    @property
    def is_feasible(self) -> BoolArray:
        return (
            self.collision_free
            & self.drivable_area_ok
            & self.driving_direction_ok
            & self.kinematics_ok
            & self.stability_ok
        )


@dataclass(frozen=True)
class EvaluationReport:
    """Separated hard safety gate and soft ranking report over N candidates."""

    rollout: "TrajectoryBatch"
    envelope: "VehicleEnvelope"
    hard_mask: HardSafetyMask
    time_to_collision: F64Array
    min_ttc: F64Array
    soft_scores: dict[str, F64Array]
    total_score: F64Array


@dataclass(frozen=True)
class HomotopySeed:
    """Top-K coarse decision seed emitted by TreeSearch for downstream optimizers."""

    seed_id: str
    reference_line_id: str
    coarse_trajectory: "TrajectoryBatch"
    stage_scores: tuple[float, ...]
    corridor_ref: "ReferenceLine"


@dataclass(frozen=True)
class PlanningResult:
    """Immutable planning result for one planning cycle."""

    status: PlanStatus
    shield_mode: ShieldMode
    trajectory: "TrajectoryBatch"
    selected_seed_id: str | None
    evaluation: EvaluationReport | None
    diagnostics: dict[str, float] = field(default_factory=dict)
