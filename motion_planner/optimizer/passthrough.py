"""Zero-overhead PassthroughOptimizer for baseline evaluation without an external solver."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.state import TrajectoryBatch
from ..core.types import BoolArray, HomotopySeed
from ..env.map_types import SceneSnapshot
from ..prediction.types import MultiModalPredictions


class PassthroughOptimizer:
    """Stacks HomotopySeed coarse trajectories directly into a TrajectoryBatch."""

    def optimize(
        self,
        seeds: Sequence[HomotopySeed],
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
    ) -> tuple[TrajectoryBatch, BoolArray]:
        if not seeds:
            raise ValueError("PassthroughOptimizer requires at least one HomotopySeed")
        base_stack = np.concatenate([s.coarse_trajectory.base_states for s in seeds], axis=0)
        aux_stack = np.concatenate([s.coarse_trajectory.aux_states for s in seeds], axis=0)
        dt = seeds[0].coarse_trajectory.dt
        frame = seeds[0].coarse_trajectory.frame
        converged = np.ones(len(seeds), dtype=bool)
        return TrajectoryBatch(base_states=base_stack, aux_states=aux_stack, dt=dt, frame=frame), converged
