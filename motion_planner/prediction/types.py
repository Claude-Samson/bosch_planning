"""Unified multi-modal / reachable-set prediction data types."""

from __future__ import annotations

from dataclasses import dataclass

from ..core.types import F64Array


@dataclass(frozen=True)
class AgentHistory:
    """Tracked dynamic traffic participant state at current planning cycle."""

    agent_id: str
    x: float
    y: float
    heading: float
    vx: float
    vy: float
    width: float
    length: float
    category: str = "vehicle"
    # Optional history tensor (H, 5) [x, y, heading, vx, vy] for learning/Bayesian predictors
    past_states: F64Array | None = None


@dataclass(frozen=True)
class MultiModalPredictions:
    """Pluggable multi-modal prediction output consumed by TreeSearch and SafetyEvaluator.

    Supports:
    - Constant-velocity / constant-acceleration baselines (M = 1, uncertainty_radii = None)
    - Multi-modal Bayesian / NN interaction predictors (M >= 1, mode_probs summing to 1)
    - Reachable-set / conformal safety envelopes (uncertainty_radii: (A, M, T, 2) [lon, lat])
    """

    agent_ids: tuple[str, ...]
    shapes: F64Array                          # (A, 2) [width, length]
    categories: tuple[str, ...]               # (A,)
    poses: F64Array                           # (A, M, T, 3) [x, y, yaw] global frame
    velocities: F64Array                      # (A, M, T, 2) [vx, vy] global frame
    mode_probs: F64Array                      # (A, M)
    uncertainty_radii: F64Array | None = None  # (A, M, T, 2) [lon_pad, lat_pad]

    @property
    def num_agents(self) -> int:
        return len(self.agent_ids)

    @property
    def num_modes(self) -> int:
        return int(self.poses.shape[1]) if self.poses.ndim == 4 else 0

    @property
    def num_steps(self) -> int:
        return int(self.poses.shape[2]) if self.poses.ndim == 4 else 0
