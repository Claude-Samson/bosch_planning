"""Pluggable NodeScorer protocol + zero-learning heuristic rule scorer."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import F64Array
from ..env.map_types import SceneSnapshot
from ..prediction.types import MultiModalPredictions


class NodeScorer(Protocol):
    """Scores a batch of tree candidates (higher is better; infeasible may be -inf)."""

    def score(
        self,
        candidates: TrajectoryBatch,
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
    ) -> F64Array: ...


class HeuristicRuleScorer:
    """Learning-independent fast node scorer for tree expansion & pruning.

    Balances forward progress, obstacle clearance (static + predicted dynamic agents),
    speed-limit adherence, and lateral/longitudinal smoothness.
    """

    def __init__(
        self,
        progress_weight: float = 1.0,
        clearance_weight: float = 3.0,
        comfort_weight: float = 0.5,
        speed_limit_weight: float = 1.0,
        min_clearance_radius: float = 3.5,
    ) -> None:
        self.progress_weight = progress_weight
        self.clearance_weight = clearance_weight
        self.comfort_weight = comfort_weight
        self.speed_limit_weight = speed_limit_weight
        self.min_clearance_radius = min_clearance_radius

    def score(
        self,
        candidates: TrajectoryBatch,
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
    ) -> F64Array:
        b = candidates.base_states  # (N, T, 9)
        n_batch, n_steps, _ = b.shape
        xy = b[..., :2]
        v = b[..., BaseStateIndex.V]
        a = b[..., BaseStateIndex.A]
        curv = b[..., BaseStateIndex.CURVATURE]

        # 1. Normalized arc-length progress
        step_disp = np.linalg.norm(np.diff(xy, axis=1), axis=-1) if n_steps > 1 else np.zeros((n_batch, 1))
        progress = step_disp.sum(axis=-1)
        max_prog = max(float(np.max(progress)), 1.0)
        prog_score = progress / max_prog

        # 2. Risk-aware clearance to predicted multi-modal dynamic agents & static obstacles
        dyn_clearance_pen = np.zeros(n_batch, dtype=np.float64)
        dyn_collision_pen = np.zeros(n_batch, dtype=np.float64)

        if predictions.num_agents > 0 and predictions.num_steps > 0:
            t_cmp = min(n_steps, predictions.num_steps)
            pred_xy = predictions.poses[:, :, :t_cmp, :2]  # (A, M, t_cmp, 2)
            diff = xy[:, None, None, :t_cmp, :] - pred_xy[None, :, :, :, :]
            dists = np.linalg.norm(diff, axis=-1)  # (N, A, M, t_cmp)
            agent_rad = 0.5 * np.hypot(predictions.shapes[:, 0], predictions.shapes[:, 1])
            adj_dists = dists - agent_rad[None, :, None, None]
            if predictions.uncertainty_radii is not None:
                u_rad = np.max(predictions.uncertainty_radii[:, :, :t_cmp, :], axis=-1)
                adj_dists = adj_dists - u_rad[None, :, :, :]

            min_d_am = adj_dists.min(axis=-1)  # (N, A, M)
            probs = np.clip(predictions.mode_probs, 0.0, 1.0)  # (A, M)
            active = probs > 0.0

            mode_clear_pen = np.where(
                active[None, :, :] & (min_d_am < self.min_clearance_radius),
                np.clip((self.min_clearance_radius - min_d_am) / self.min_clearance_radius, 0.0, 1.0),
                0.0,
            )
            mode_hit = np.where(active[None, :, :] & (min_d_am < 1.0), 1.0, 0.0)

            dyn_clearance_pen = np.minimum(
                (mode_clear_pen * probs[None, :, :]).sum(axis=(1, 2)), 2.0
            )
            dyn_collision_pen = 10.0 * np.minimum(
                (mode_hit * probs[None, :, :]).sum(axis=(1, 2)), 1.5
            )

        static_clearance_pen = np.zeros(n_batch, dtype=np.float64)
        static_collision_pen = np.zeros(n_batch, dtype=np.float64)
        if scene.static_obstacles:
            obs_xy = np.array([[o.x, o.y] for o in scene.static_obstacles], dtype=np.float64)
            obs_rad = np.array(
                [0.5 * np.hypot(o.width, o.length) for o in scene.static_obstacles],
                dtype=np.float64,
            )
            diff_s = xy[:, :, None, :] - obs_xy[None, None, :, :]  # (N, T, S, 2)
            d_s = (np.linalg.norm(diff_s, axis=-1) - obs_rad[None, None, :]).min(axis=(1, 2))
            static_clearance_pen = np.where(
                d_s < self.min_clearance_radius,
                np.clip((self.min_clearance_radius - d_s) / self.min_clearance_radius, 0.0, 1.0),
                0.0,
            )
            static_collision_pen = np.where(d_s < 1.0, 10.0, 0.0)

        clearance_penalty = dyn_clearance_pen + static_clearance_pen
        hard_collision_penalty = dyn_collision_pen + static_collision_pen

        # 3. Comfort penalty (longitudinal accel + lateral accel)
        lat_acc = np.abs((v**2) * curv)
        comfort_cost = np.mean(np.abs(a), axis=-1) / max(scene.vehicle_params.max_lon_accel, 1.0) + (
            np.mean(lat_acc, axis=-1) / max(scene.vehicle_params.max_lat_accel, 1.0)
        )

        # 4. Speed limit penalty
        overspeed = np.maximum(v - scene.vehicle_params.max_speed, 0.0)
        speed_pen = np.mean(overspeed, axis=-1)

        return (
            self.progress_weight * prog_score
            - self.clearance_weight * clearance_penalty
            - hard_collision_penalty
            - self.comfort_weight * comfort_cost
            - self.speed_limit_weight * speed_pen
        )
