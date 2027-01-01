"""TrajectoryOptimizer protocol for plugging in MINCO / Dynamic MINCO / OT-MPC / iLQR."""

from __future__ import annotations

from typing import Protocol, Sequence

from ..core.state import TrajectoryBatch
from ..core.types import BoolArray, HomotopySeed
from ..env.map_types import SceneSnapshot
from ..prediction.types import MultiModalPredictions


class TrajectoryOptimizer(Protocol):
    """Refines Top-K HomotopySeeds into dynamically optimal trajectories."""

    def optimize(
        self,
        seeds: Sequence[HomotopySeed],
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
    ) -> tuple[TrajectoryBatch, BoolArray]: ...
