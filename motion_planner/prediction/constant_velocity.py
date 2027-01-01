"""Zero-learning constant-velocity (with optional uncertainty growth) baseline predictor."""

from __future__ import annotations

import numpy as np

from ..env.map_types import SceneSnapshot
from .types import MultiModalPredictions


class ConstantVelocityPredictor:
    """Predicts dynamic agents along constant-velocity rays with optional linear padding."""

    def __init__(
        self,
        lon_uncertainty_rate: float = 0.0,
        lat_uncertainty_rate: float = 0.0,
    ) -> None:
        self.lon_uncertainty_rate = lon_uncertainty_rate
        self.lat_uncertainty_rate = lat_uncertainty_rate

    def predict(
        self,
        scene: SceneSnapshot,
        horizon_steps: int,
        dt: float,
    ) -> MultiModalPredictions:
        agents = scene.dynamic_agents
        num_steps = horizon_steps + 1  # includes t = 0 .. horizon_steps
        num_agents = len(agents)

        if num_agents == 0:
            return MultiModalPredictions(
                agent_ids=(),
                shapes=np.zeros((0, 2), dtype=np.float64),
                categories=(),
                poses=np.zeros((0, 1, num_steps, 3), dtype=np.float64),
                velocities=np.zeros((0, 1, num_steps, 2), dtype=np.float64),
                mode_probs=np.zeros((0, 1), dtype=np.float64),
                uncertainty_radii=None,
            )

        times = np.arange(num_steps, dtype=np.float64) * dt  # (T,)
        poses = np.zeros((num_agents, 1, num_steps, 3), dtype=np.float64)
        velocities = np.zeros((num_agents, 1, num_steps, 2), dtype=np.float64)
        shapes = np.zeros((num_agents, 2), dtype=np.float64)

        for i, ag in enumerate(agents):
            poses[i, 0, :, 0] = ag.x + ag.vx * times
            poses[i, 0, :, 1] = ag.y + ag.vy * times
            poses[i, 0, :, 2] = ag.heading
            velocities[i, 0, :, 0] = ag.vx
            velocities[i, 0, :, 1] = ag.vy
            shapes[i, 0] = ag.width
            shapes[i, 1] = ag.length

        uncertainty_radii = None
        if self.lon_uncertainty_rate > 0.0 or self.lat_uncertainty_rate > 0.0:
            radii = np.zeros((num_agents, 1, num_steps, 2), dtype=np.float64)
            radii[..., 0] = self.lon_uncertainty_rate * times[None, None, :]
            radii[..., 1] = self.lat_uncertainty_rate * times[None, None, :]
            uncertainty_radii = radii

        return MultiModalPredictions(
            agent_ids=tuple(ag.agent_id for ag in agents),
            shapes=shapes,
            categories=tuple(ag.category for ag in agents),
            poses=poses,
            velocities=velocities,
            mode_probs=np.ones((num_agents, 1), dtype=np.float64),
            uncertainty_radii=uncertainty_radii,
        )
