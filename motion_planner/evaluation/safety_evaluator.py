"""Vehicle-agnostic SafetyEvaluator with HardSafetyMask, K-body SAT, and fixed TTC.

Fixes verified upstream bugs in src/post_processing/trajectory_evaluator.py:
1. TTC evaluation bug (L330-360): queries world at exact future frame `t + step`
   (NOT `t` or `i + step`) and evaluates ego state at exact frame `t` (NOT `i`).
2. Strict separation of physical HardSafetyMask vs soft ranking scores (no longer
   ignores rear/lateral collisions via NuPlan `no_at_fault` competition heuristics).
3. Works identically for any K-body VehicleEnvelope (K=1 car, K=2 tractor-semitrailer, etc.).
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from ..core.state import BaseStateIndex, TrajectoryBatch, VehicleEnvelope
from ..core.types import BoolArray, EvaluationReport, F64Array, HardSafetyMask
from ..dynamics.forward_simulator import ForwardSimulator
from ..dynamics.protocol import MotionModel
from ..env.map_types import ReferenceLine, SceneSnapshot
from ..prediction.types import MultiModalPredictions
from .comfort import ComfortLimits, evaluate_comfort
from .sat_collision import sat_obb_intersect
from .world_model import WorldModel


class SafetyEvaluator:
    """Evaluates N candidate trajectories via closed-loop rollout + K-body geometric safety."""

    def __init__(
        self,
        motion_model: MotionModel,
        simulator: ForwardSimulator,
        ttc_lookahead_steps: Sequence[int] = (2, 4, 6, 8, 12, 16),
        comfort_limits: ComfortLimits | None = None,
        weights: dict[str, float] | None = None,
        min_mode_prob: float = 0.05,
        hard_collision_mode_prob: float = 0.35,
        driving_direction_violation_dist: float = 4.0,
        max_overspeed_threshold: float = 2.23,
    ) -> None:
        self.motion_model = motion_model
        self.simulator = simulator
        self.ttc_lookahead_steps = tuple(int(s) for s in ttc_lookahead_steps)
        self.comfort_limits = comfort_limits or ComfortLimits.from_vehicle_params(
            motion_model.params
        )
        self.weights = weights or {
            "progress": 5.0,
            "ttc_margin": 5.0,
            "interaction_safety": 4.0,
            "speed_limit": 2.0,
            "comfort": 2.0,
        }
        self.min_mode_prob = float(min_mode_prob)
        self.hard_collision_mode_prob = float(hard_collision_mode_prob)
        self.world_model = WorldModel(min_mode_prob=self.min_mode_prob)
        self.driving_direction_violation_dist = float(driving_direction_violation_dist)
        self.max_overspeed_threshold = float(max_overspeed_threshold)

    def evaluate(
        self,
        candidates: TrajectoryBatch,
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
        skip_forward_sim: bool = False,
    ) -> EvaluationReport:
        """Roll out candidates (unless already rolled out), compute HardSafetyMask & soft scores."""
        if skip_forward_sim:
            rollout = candidates
        else:
            rollout = self.simulator.forward(
                reference_poses=candidates.poses,
                init_base_state=scene.ego_base_state,
                init_aux_state=scene.ego_aux_state,
            )

        envelope = self.motion_model.compute_envelope(rollout, include_margin=True)
        frames = self.world_model.build(scene, predictions, rollout.num_steps)

        # 1. Hard collision gate (prob >= hard_collision_mode_prob) + probabilistic tail risk
        collision_free, time_to_collision, interaction_risk = self._evaluate_physical_collisions(
            envelope, frames, rollout.dt
        )

        # 2. K-body drivable area, oncoming traffic & speed-limit footprint check
        (
            drivable_area_ok,
            driving_direction_ok,
            footprint_speed_limit,
        ) = self._evaluate_drivable_area_and_direction(rollout, envelope, scene)

        # 3. Vehicle-specific kinematics + stability (e.g., lateral rollover / jackknife)
        kinematics_ok, stability_ok = self.motion_model.check_feasibility(
            rollout, allow_emergency_decel=False
        )

        hard_mask = HardSafetyMask(
            collision_free=collision_free,
            drivable_area_ok=drivable_area_ok,
            driving_direction_ok=driving_direction_ok,
            kinematics_ok=kinematics_ok,
            stability_ok=stability_ok,
        )

        # 4. Fixed TTC evaluation (exact t + step world lookup & exact t ego state)
        min_ttc, ttc_margin_score = self._evaluate_ttc_fixed(
            rollout, envelope, frames
        )

        # 5. Soft metrics: progress, interaction_safety, speed_limit, comfort
        progress_score = self._evaluate_progress(rollout, scene.reference_lines, hard_mask.is_feasible)
        speed_limit_score = self._evaluate_speed_limit(rollout, footprint_speed_limit)
        _, comfort_score = evaluate_comfort(rollout, self.comfort_limits)

        soft_scores = {
            "progress": progress_score,
            "ttc_margin": ttc_margin_score,
            "interaction_safety": np.clip(1.0 - interaction_risk, 0.0, 1.0),
            "speed_limit": speed_limit_score,
            "comfort": comfort_score,
        }

        weight_sum = sum(self.weights.values())
        weighted = np.zeros(rollout.batch_size, dtype=np.float64)
        for key, w in self.weights.items():
            weighted += w * soft_scores[key]
        weighted /= max(weight_sum, 1e-6)

        # Hard gate: infeasible candidates receive -inf so they can never outrank a feasible one
        total_score = np.where(hard_mask.is_feasible, weighted, -np.inf)

        return EvaluationReport(
            rollout=rollout,
            envelope=envelope,
            hard_mask=hard_mask,
            time_to_collision=time_to_collision,
            min_ttc=min_ttc,
            soft_scores=soft_scores,
            total_score=total_score,
        )

    def _evaluate_physical_collisions(
        self,
        envelope: VehicleEnvelope,
        frames: list,
        dt: float,
    ) -> tuple[BoolArray, F64Array, F64Array]:
        n_batch = envelope.batch_size
        n_steps = envelope.num_steps
        n_bodies = envelope.num_bodies

        collision_free = np.ones(n_batch, dtype=bool)
        time_to_collision = np.full(n_batch, np.inf, dtype=np.float64)
        # Track unique hit tokens -> probability per rollout to compute union risk across horizon
        hit_token_probs: list[dict[str, float]] = [{} for _ in range(n_batch)]

        for t in range(1, n_steps):
            frame = frames[t]
            ego_t = envelope.body_corners[:, t]  # (N, K, 4, 2)
            hard_hit_t = np.zeros(n_batch, dtype=bool)

            # Fast vectorized K-body SAT against all static + dynamic OBBs at frame t
            if len(frame.obb_corners) > 0:
                sat_hits = sat_obb_intersect(ego_t, frame.obb_corners)  # (N, K, O)
                obj_hits = sat_hits.any(axis=1)  # (N, O)

                hard_obj_mask = frame.obb_probs >= self.hard_collision_mode_prob
                if np.any(hard_obj_mask):
                    hard_hit_t |= (obj_hits & hard_obj_mask[None, :]).any(axis=-1)

                # Record unique hit (token, prob) pairs for soft probabilistic risk aggregation
                hit_rows, hit_cols = np.where(obj_hits)
                for n_idx, o_idx in zip(hit_rows, hit_cols):
                    tok = frame.obb_tokens[int(o_idx)]
                    prob = float(frame.obb_probs[int(o_idx)])
                    prev = hit_token_probs[int(n_idx)].get(tok, 0.0)
                    if prob > prev:
                        hit_token_probs[int(n_idx)][tok] = prob

            # Red-light polygon check via STRtree across all K bodies (always hard, prob=1.0)
            if len(frame.red_light_map) > 0:
                flat_polys = shapely.polygons(ego_t.reshape(n_batch * n_bodies, 4, 2))
                res = frame.red_light_map.query(flat_polys, predicate="intersects")
                if len(res) > 0 and len(res[0]) > 0:
                    hit_flat = np.asarray(res[0], dtype=np.int64)
                    hit_rollouts = hit_flat // n_bodies
                    hard_hit_t[hit_rollouts] = True
                    for r_idx in np.unique(hit_rollouts):
                        hit_token_probs[int(r_idx)]["__red_light__"] = 1.0

            if np.any(hard_hit_t):
                collision_free[hard_hit_t] = False
                time_to_collision[hard_hit_t] = np.minimum(time_to_collision[hard_hit_t], t * dt)

        # Compute union risk per rollout: 1 - prod(1 - p_tok)
        interaction_risk = np.zeros(n_batch, dtype=np.float64)
        for n_idx, tok_map in enumerate(hit_token_probs):
            if tok_map:
                surv = 1.0
                for prob in tok_map.values():
                    surv *= 1.0 - min(max(prob, 0.0), 1.0)
                interaction_risk[n_idx] = 1.0 - surv

        return collision_free, time_to_collision, interaction_risk

    def _evaluate_ttc_fixed(
        self,
        rollout: TrajectoryBatch,
        envelope: VehicleEnvelope,
        frames: list,
    ) -> tuple[F64Array, F64Array]:
        """Fixed constant-velocity forward-extrapolated TTC across all K bodies.

        At each frame t in 1..T-1 and each lookahead `step`:
        - Translates ego K-body corners at frame `t` by v(t) * step * dt along heading(t)
        - Checks SAT intersection against world OBBs at exact future frame `t + step`
        """
        n_batch = envelope.batch_size
        n_steps = envelope.num_steps
        dt = rollout.dt

        min_ttc = np.full(n_batch, np.inf, dtype=np.float64)
        max_lookahead_s = max(self.ttc_lookahead_steps) * dt if self.ttc_lookahead_steps else 1.0

        headings = rollout.base_states[..., BaseStateIndex.HEADING]  # (N, T)
        speeds = rollout.base_states[..., BaseStateIndex.V]          # (N, T)
        vel_vec = np.stack([np.cos(headings), np.sin(headings)], axis=-1) * speeds[..., None]

        for t in range(1, n_steps):
            moving_mask = speeds[:, t] > 0.05
            if not np.any(moving_mask):
                continue

            ego_corners_t = envelope.body_corners[:, t]  # (N, K, 4, 2)
            v_t = vel_vec[:, t]                          # (N, 2)

            for step in self.ttc_lookahead_steps:
                future_t = t + step
                if future_t >= n_steps:
                    break
                future_frame = frames[future_t]
                if len(future_frame.obb_corners) == 0:
                    continue
                hard_mask_f = future_frame.obb_probs >= self.hard_collision_mode_prob
                if not np.any(hard_mask_f):
                    continue
                hard_obbs = future_frame.obb_corners[hard_mask_f]

                lookahead_s = step * dt
                extrap_corners = (
                    ego_corners_t + (v_t * lookahead_s)[:, None, None, :]
                )  # (N, K, 4, 2)
                hits = sat_obb_intersect(extrap_corners, hard_obbs).any(axis=(1, 2))
                hits &= moving_mask
                if np.any(hits):
                    min_ttc[hits] = np.minimum(min_ttc[hits], lookahead_s)

        # Normalize TTC margin score into [0, 1]
        ttc_margin = np.clip(min_ttc / max(max_lookahead_s, 1e-3), 0.0, 1.0)
        return min_ttc, ttc_margin

    def _evaluate_drivable_area_and_direction(
        self,
        rollout: TrajectoryBatch,
        envelope: VehicleEnvelope,
        scene: SceneSnapshot,
    ) -> tuple[BoolArray, BoolArray, F64Array]:
        n_batch, n_steps, n_bodies = (
            envelope.batch_size,
            envelope.num_steps,
            envelope.num_bodies,
        )
        da_map = scene.drivable_area_map
        default_speed = np.full(
            (n_batch, n_steps), scene.vehicle_params.max_speed, dtype=np.float64
        )

        # Reverse check applies regardless of drivable map availability
        reverse_mask = (rollout.base_states[..., BaseStateIndex.V] < -0.05).sum(axis=-1) > 3

        if len(da_map) == 0:
            return (
                np.ones(n_batch, dtype=bool),
                ~reverse_mask,
                default_speed,
            )

        # Flatten all K*4 corners + base rear-axle center -> (N, T, K*4 + 1, 2)
        corners_flat = envelope.body_corners.reshape(n_batch, n_steps, n_bodies * 4, 2)
        center_pt = rollout.base_states[:, :, None, :2]
        keypoints = np.concatenate([corners_flat, center_pt], axis=-2)
        p_count = n_bodies * 4 + 1

        pts_2d = keypoints.reshape(n_batch * n_steps * p_count, 2)
        has_speed = "speed_limit" in da_map._attributes
        if has_speed:
            in_polys, speed_attr = da_map.points_in_polygons_with_attribute(pts_2d, "speed_limit")
            speed_attr = speed_attr.reshape(len(da_map), n_batch, n_steps, p_count).transpose(
                1, 2, 0, 3
            )[..., -1]
        else:
            in_polys = da_map.points_in_polygons(pts_2d)
            speed_attr = None

        # (N, T, num_polys, p_count)
        in_polys = in_polys.reshape(len(da_map), n_batch, n_steps, p_count).transpose(1, 2, 0, 3)
        corners_in = in_polys[..., :-1]   # (N, T, num_polys, K*4)
        center_in = in_polys[..., -1]     # (N, T, num_polys)

        # Every corner of every body must lie in at least one drivable polygon
        all_corners_inside = corners_in.any(axis=-2).all(axis=-1)  # (N, T)
        non_da = ~all_corners_inside

        drivable_ok = np.ones(n_batch, dtype=bool)
        if not non_da[:, : min(3, n_steps)].any(axis=-1).all():
            drivable_ok[non_da.any(axis=-1)] = False

        # On-route driving direction check (if is_on_route attribute provided)
        direction_ok = ~reverse_mask
        if "is_on_route" in da_map._attributes:
            on_route_flags = np.asarray(da_map.get_attribute("is_on_route"), dtype=bool)
            if np.any(on_route_flags):
                oncoming_mask = ~center_in[..., on_route_flags].any(axis=-1)  # (N, T)
                disp = np.linalg.norm(np.diff(rollout.base_states[..., :2], axis=1), axis=-1)
                off_route_disp = np.where(oncoming_mask[:, 1:], disp, 0.0).sum(axis=-1)
                direction_ok &= off_route_disp < self.driving_direction_violation_dist

        if speed_attr is not None:
            masked_speed = np.where(center_in, speed_attr, 0.0).max(axis=-1)
            footprint_speed_limit = np.where(
                masked_speed > 0.0, masked_speed, scene.vehicle_params.max_speed
            )
        else:
            footprint_speed_limit = default_speed

        return drivable_ok, direction_ok, footprint_speed_limit

    def _evaluate_progress(
        self,
        rollout: TrajectoryBatch,
        reference_lines: Sequence[ReferenceLine],
        feasible_mask: BoolArray,
    ) -> F64Array:
        n_batch = rollout.batch_size
        if not reference_lines:
            disp = np.linalg.norm(np.diff(rollout.base_states[..., :2], axis=1), axis=-1).sum(axis=-1)
            max_d = max(float(np.max(disp)), 0.1)
            return np.clip(disp / max_d, 0.0, 1.0)

        # Pick nearest reference line to initial ego position
        init_xy = rollout.base_states[0, 0, :2]
        nearest_ref = min(
            reference_lines,
            key=lambda r: float(np.min(np.linalg.norm(r.xy - init_xy[None, :], axis=-1))),
        )
        baseline = LineString(nearest_ref.xy)

        progress = np.zeros(n_batch, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s0 = float(baseline.project(Point(float(init_xy[0]), float(init_xy[1]))))
            for i in range(n_batch):
                end_xy = rollout.base_states[i, -1, :2]
                s_end = float(baseline.project(Point(float(end_xy[0]), float(end_xy[1]))))
                progress[i] = max(s_end - s0, 0.0)

        ref_prog = progress * feasible_mask.astype(np.float64)
        max_prog = float(np.max(ref_prog)) if np.any(feasible_mask) else float(np.max(progress))
        if max_prog > 0.1:
            return np.clip(progress / max_prog, 0.0, 1.0)
        return np.ones(n_batch, dtype=np.float64)

    def _evaluate_speed_limit(
        self, rollout: TrajectoryBatch, speed_limit: F64Array
    ) -> F64Array:
        v = rollout.base_states[..., BaseStateIndex.V]
        overspeed = np.maximum(v - speed_limit, 0.0)
        violation = overspeed.mean(axis=-1) / max(self.max_overspeed_threshold, 1e-3)
        return np.clip(1.0 - violation, 0.0, 1.0)
