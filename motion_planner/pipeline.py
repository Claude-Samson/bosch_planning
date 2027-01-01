"""Top-level vehicle-agnostic, learning-independent MotionPlanningPipeline."""

from __future__ import annotations

import time

import numpy as np

from .core.state import BaseStateIndex, TrajectoryBatch
from .core.types import PlanningResult, PlanStatus, ShieldMode
from .dynamics.forward_simulator import ForwardSimulator
from .dynamics.protocol import MotionModel
from .env.map_types import SceneSnapshot
from .evaluation.safety_evaluator import SafetyEvaluator
from .optimizer.passthrough import PassthroughOptimizer
from .optimizer.protocol import TrajectoryOptimizer
from .prediction.constant_velocity import ConstantVelocityPredictor
from .prediction.protocol import Predictor
from .search.speed_sampler import SplineSpeedSampler
from .search.tree_search import TreeSearch
from .shield.safety_shield import SafetyShield
from .topology.path_generator import PathGenerator
from .topology.route_graph import RouteGraphExtractor


class MotionPlanningPipeline:
    """Dependency-injected interactive planning pipeline working for any MotionModel."""

    def __init__(
        self,
        motion_model: MotionModel,
        predictor: Predictor | None = None,
        route_extractor: RouteGraphExtractor | None = None,
        path_generator: PathGenerator | None = None,
        tree_search: TreeSearch | None = None,
        optimizer: TrajectoryOptimizer | None = None,
        evaluator: SafetyEvaluator | None = None,
        shield: SafetyShield | None = None,
        dt: float = 0.1,
        horizon_s: float = 8.0,
    ) -> None:
        self.motion_model = motion_model
        self.dt = float(dt)
        self.horizon_s = float(horizon_s)
        self.horizon_steps = int(round(self.horizon_s / self.dt))

        self.simulator = ForwardSimulator(motion_model=motion_model, dt=self.dt)
        self.predictor: Predictor = predictor or ConstantVelocityPredictor()
        self.route_extractor = route_extractor or RouteGraphExtractor()
        self.path_generator = path_generator or PathGenerator()

        if tree_search is None:
            sampler = SplineSpeedSampler(
                params=motion_model.params,
                wheelbase=motion_model.wheelbase,
                dt=self.dt,
                dyn_filter=True,
            )
            self.tree_search = TreeSearch(
                speed_sampler=sampler,
                aux_dim=motion_model.aux_dim,
                first_stage_horizon=min(3.0, self.horizon_s * 0.5),
                total_horizon=self.horizon_s,
            )
        else:
            self.tree_search = tree_search

        self.optimizer: TrajectoryOptimizer = optimizer or PassthroughOptimizer()
        self.evaluator = evaluator or SafetyEvaluator(
            motion_model=motion_model,
            simulator=self.simulator,
        )
        self.shield = shield or SafetyShield(
            motion_model=motion_model,
            simulator=self.simulator,
        )

    def plan(self, scene: SceneSnapshot) -> PlanningResult:
        """Execute one deterministic planning cycle over an immutable SceneSnapshot."""
        t0 = time.perf_counter()

        # 1. Reference lines: use pre-populated lines or extract from LaneGraph
        ref_lines = list(scene.reference_lines)
        if not ref_lines and scene.lane_graph is not None:
            ref_lines = self.route_extractor.extract_reference_lines(
                graph=scene.lane_graph,
                ego_xy=scene.ego_base_state[:2],
                ego_heading=float(scene.ego_base_state[BaseStateIndex.HEADING]),
            )

        # 2. Geometric candidate path generation (Bezier + CubicSpline)
        vehicle_width = getattr(
            scene.vehicle_params,
            "tractor_width",
            getattr(scene.vehicle_params, "width", 2.5),
        )
        candidate_paths = self.path_generator.generate_candidates(
            ego_x=float(scene.ego_base_state[BaseStateIndex.X]),
            ego_y=float(scene.ego_base_state[BaseStateIndex.Y]),
            ego_heading=float(scene.ego_base_state[BaseStateIndex.HEADING]),
            reference_lines=ref_lines,
            static_obstacles=scene.static_obstacles,
            vehicle_width=float(vehicle_width) + 2.0 * scene.vehicle_params.safety_margin_lat,
            ego_speed=float(max(scene.ego_base_state[BaseStateIndex.V], 0.0)),
        )

        # 3. Pluggable prediction
        predictions = self.predictor.predict(scene, self.horizon_steps, self.dt)

        # 4. Hierarchical trajectory tree search -> Top-K HomotopySeeds
        seeds, _ = self.tree_search.search(scene, candidate_paths, predictions)
        if not seeds:
            fallback_traj = self._synthesize_stop_trajectory(scene)
            return PlanningResult(
                status=PlanStatus.INFEASIBLE,
                shield_mode=ShieldMode.FALLBACK_MRM,
                trajectory=fallback_traj,
                selected_seed_id=None,
                evaluation=None,
                diagnostics={
                    "runtime_ms": (time.perf_counter() - t0) * 1000.0,
                    "num_seeds": 0.0,
                    "num_feasible": 0.0,
                },
            )

        # 5. Continuous trajectory optimization (MINCO / OT-MPC / Passthrough)
        opt_batch, converged_mask = self.optimizer.optimize(seeds, scene, predictions)
        used_fallback_seeds = False
        if not np.any(converged_mask):
            used_fallback_seeds = True
            eval_batch = TrajectoryBatch(
                base_states=np.concatenate([s.coarse_trajectory.base_states for s in seeds], axis=0),
                aux_states=np.concatenate([s.coarse_trajectory.aux_states for s in seeds], axis=0),
                dt=self.dt,
                frame="global",
            )
            seed_ids = [s.seed_id for s in seeds]
        else:
            conv_indices = [i for i, ok in enumerate(converged_mask) if ok]
            eval_batch = opt_batch.slice_batch(conv_indices)
            seed_ids = [seeds[i].seed_id for i in conv_indices]

        # 6. Closed-loop forward simulation + K-body safety evaluation
        report = self.evaluator.evaluate(eval_batch, scene, predictions)
        feasible_mask = report.hard_mask.is_feasible

        if np.any(feasible_mask):
            best_idx = int(np.argmax(report.total_score))
        else:
            # Pick candidate with longest time-to-collision as braking reference
            best_idx = int(np.argmax(report.time_to_collision))

        # 7. Independent SafetyShield gate
        shield_mode, final_traj = self.shield.filter(best_idx, report, scene)

        if shield_mode == ShieldMode.PASS_THROUGH:
            status = PlanStatus.FEASIBLE_FALLBACK if used_fallback_seeds else PlanStatus.OPTIMAL
        else:
            status = PlanStatus.SHIELD_OVERRIDE

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return PlanningResult(
            status=status,
            shield_mode=shield_mode,
            trajectory=final_traj,
            selected_seed_id=seed_ids[best_idx] if best_idx < len(seed_ids) else None,
            evaluation=report,
            diagnostics={
                "runtime_ms": runtime_ms,
                "num_candidates": float(report.rollout.batch_size),
                "num_feasible": float(np.sum(feasible_mask)),
                "best_min_ttc": float(report.min_ttc[best_idx]),
                "best_time_to_collision": float(report.time_to_collision[best_idx]),
            },
        )

    def _synthesize_stop_trajectory(self, scene: SceneSnapshot) -> TrajectoryBatch:
        n_steps = self.horizon_steps + 1
        t = np.arange(n_steps, dtype=np.float64) * self.dt
        x0 = float(scene.ego_base_state[BaseStateIndex.X])
        y0 = float(scene.ego_base_state[BaseStateIndex.Y])
        h0 = float(scene.ego_base_state[BaseStateIndex.HEADING])
        v0 = float(max(scene.ego_base_state[BaseStateIndex.V], 0.0))
        ref = np.zeros((1, n_steps, 3), dtype=np.float64)
        ref[0, :, 0] = x0 + v0 * np.cos(h0) * t
        ref[0, :, 1] = y0 + v0 * np.sin(h0) * t
        ref[0, :, 2] = h0
        return self.simulator.forward(
            reference_poses=ref,
            init_base_state=scene.ego_base_state,
            init_aux_state=scene.ego_aux_state,
            override_target_speed=np.zeros((1,), dtype=np.float64),
            override_min_accel=self.motion_model.params.min_lon_accel,
        )
