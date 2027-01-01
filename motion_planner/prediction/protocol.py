"""Predictor protocol enabling drop-in replacement (CV / Bayesian / Reachability / NN)."""

from __future__ import annotations

from typing import Protocol

from ..env.map_types import SceneSnapshot
from .types import MultiModalPredictions


class Predictor(Protocol):
    """Predict future trajectories (and optional uncertainty radii) for dynamic agents."""

    def predict(
        self,
        scene: SceneSnapshot,
        horizon_steps: int,
        dt: float,
    ) -> MultiModalPredictions: ...
