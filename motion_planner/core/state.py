"""Unified vehicle-agnostic state representations and K-body footprints."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .types import F64Array


class BaseStateIndex(IntEnum):
    """9-DoF base-body state layout shared across all vehicle types."""

    X = 0
    Y = 1
    HEADING = 2
    V = 3
    A = 4
    DELTA = 5
    DELTA_DOT = 6
    YAW_RATE = 7
    CURVATURE = 8

    @classmethod
    def size(cls) -> int:
        return 9


class ControlIndex(IntEnum):
    """2-DoF low-level actuator command vector."""

    ACCEL_CMD = 0
    STEER_RATE_CMD = 1

    @classmethod
    def size(cls) -> int:
        return 2


@dataclass(frozen=True)
class TrajectoryBatch:
    """Immutable batch of trajectories: base_states (N, T, 9), aux_states (N, T, D_aux)."""

    base_states: F64Array
    aux_states: F64Array
    dt: float
    frame: str = "global"

    def __post_init__(self) -> None:
        if self.base_states.ndim != 3 or self.base_states.shape[-1] != BaseStateIndex.size():
            raise ValueError(
                f"Expected base_states shape (N, T, {BaseStateIndex.size()}), "
                f"got {self.base_states.shape}"
            )
        if self.aux_states.ndim != 3 or self.aux_states.shape[:2] != self.base_states.shape[:2]:
            raise ValueError(
                f"Expected aux_states shape ({self.base_states.shape[0]}, "
                f"{self.base_states.shape[1]}, D_aux), got {self.aux_states.shape}"
            )
        if self.dt <= 0.0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.frame not in ("global", "ego_local"):
            raise ValueError(f"Unsupported frame '{self.frame}'")

    @property
    def batch_size(self) -> int:
        return int(self.base_states.shape[0])

    @property
    def num_steps(self) -> int:
        return int(self.base_states.shape[1])

    @property
    def poses(self) -> F64Array:
        return self.base_states[..., :3]

    def slice_batch(self, indices: int | slice | np.ndarray | list[int]) -> "TrajectoryBatch":
        if isinstance(indices, int):
            base = self.base_states[indices : indices + 1]
            aux = self.aux_states[indices : indices + 1]
        else:
            base = self.base_states[indices]
            aux = self.aux_states[indices]
        return TrajectoryBatch(base_states=base, aux_states=aux, dt=self.dt, frame=self.frame)


@dataclass(frozen=True)
class VehicleEnvelope:
    """Vehicle-agnostic K-rigid-body footprint over (N, T) trajectories.

    K=1 for passenger cars / robots, K=2 for tractor-semitrailer, K>=2 for multi-unit trains.
    Corners follow [FL, RL, RR, FR] order.
    """

    body_corners: F64Array   # (N, T, K, 4, 2)
    body_centers: F64Array   # (N, T, K, 2)
    body_headings: F64Array  # (N, T, K)

    @property
    def batch_size(self) -> int:
        return int(self.body_corners.shape[0])

    @property
    def num_steps(self) -> int:
        return int(self.body_corners.shape[1])

    @property
    def num_bodies(self) -> int:
        return int(self.body_corners.shape[2])
