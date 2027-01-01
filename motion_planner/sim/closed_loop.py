"""Receding-horizon offline closed-loop simulator with independent K-body ground-truth checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core.math_utils import oriented_box_corners, wrap_to_pi
from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import ArticulatedParams, F64Array, PlanStatus, ShieldMode
from ..dynamics.articulated_model import ArticulatedAuxIndex
from ..env.esdf_map import ESDFMap
from ..env.map_types import LaneGraph, ObstacleBox, ReferenceLine, SceneSnapshot
from ..env.occupancy_map import OccupancyMap
from ..evaluation.sat_collision import sat_obb_intersect
from ..pipeline import MotionPlanningPipeline
from ..prediction.types import AgentHistory


@dataclass(frozen=True)
class SimAgent:
    """Scripted dynamic background agent for closed-loop evaluation."""

    agent_id: str
    width: float
    length: float
    category: str
    # Function state_fn(t_s) -> (x, y, heading, vx, vy)
    state_fn: Callable[[float], tuple[float, float, float, float, float]]

    def at_time(self, t_s: float) -> AgentHistory:
        x, y, h, vx, vy = self.state_fn(t_s)
        return AgentHistory(
            agent_id=self.agent_id,
            x=float(x),
            y=float(y),
            heading=float(h),
            vx=float(vx),
            vy=float(vy),
            width=self.width,
            length=self.length,
            category=self.category,
        )


@dataclass(frozen=True)
class ScenarioSpec:
    """Self-contained closed-loop benchmark scenario specification."""

    name: str
    init_ego_base: F64Array
    init_ego_aux: F64Array
    reference_lines: tuple[ReferenceLine, ...]
    drivable_area_map: OccupancyMap
    static_obstacles: tuple[ObstacleBox, ...] = ()
    red_light_polygons: tuple[tuple[str, object], ...] = ()
    sim_agents: tuple[SimAgent, ...] = ()
    esdf_map: ESDFMap | None = None
    lane_graph: LaneGraph | None = None
    duration_s: float = 5.0
    sim_dt: float = 0.1
    replan_steps: int = 2  # Replan every replan_steps * sim_dt (e.g., 5 Hz when 2 * 0.1s)


@dataclass(frozen=True)
class StepRecord:
    """Ground-truth state and planner decision snapshot at one simulation tick."""

    time_s: float
    ego_base: F64Array                # (9,)
    ego_aux: F64Array                 # (D_aux,)
    ego_body_corners: F64Array        # (K, 4, 2)
    agent_corners: F64Array           # (A, 4, 2)
    planned_xy: F64Array              # (T_plan, 2)
    plan_status: PlanStatus
    shield_mode: ShieldMode
    collided: bool
    off_road: bool
    min_clearance_m: float
    plan_runtime_ms: float


@dataclass(frozen=True)
class ClosedLoopMetrics:
    scenario_name: str
    vehicle_type: str
    completed_steps: int
    total_distance_m: float
    mean_speed_mps: float
    max_lat_accel_mps2: float
    max_abs_jerk_mps3: float
    max_articulation_deg: float
    min_clearance_m: float
    collision_count: int
    off_road_steps: int
    shield_interventions: int
    mean_plan_ms: float
    p95_plan_ms: float

    @property
    def passed(self) -> bool:
        return self.collision_count == 0 and self.off_road_steps == 0


@dataclass(frozen=True)
class ClosedLoopResult:
    scenario: ScenarioSpec
    metrics: ClosedLoopMetrics
    records: tuple[StepRecord, ...] = field(default_factory=tuple)


class ClosedLoopSimulator:
    """Executes receding-horizon closed-loop rollouts of any MotionPlanningPipeline."""

    def run(
        self,
        pipeline: MotionPlanningPipeline,
        scenario: ScenarioSpec,
    ) -> ClosedLoopResult:
        dt = scenario.sim_dt
        total_steps = max(int(round(scenario.duration_s / dt)), 1)
        replan_every = max(int(scenario.replan_steps), 1)
        model = pipeline.motion_model
        params = model.params

        # Adapt aux_state length cleanly to match the chosen MotionModel
        ego_base = scenario.init_ego_base.astype(np.float64).copy()
        if model.aux_dim == len(scenario.init_ego_aux):
            ego_aux = scenario.init_ego_aux.astype(np.float64).copy()
        elif model.aux_dim > 0:
            ego_aux = np.zeros((model.aux_dim,), dtype=np.float64)
            ego_aux[0] = ego_base[BaseStateIndex.HEADING]
        else:
            ego_aux = np.zeros((0,), dtype=np.float64)

        static_corners = (
            np.stack(
                [
                    oriented_box_corners(
                        np.array([o.x, o.y], dtype=np.float64),
                        np.array(o.heading, dtype=np.float64),
                        o.width,
                        o.length,
                    )
                    for o in scenario.static_obstacles
                ],
                axis=0,
            )
            if scenario.static_obstacles
            else np.zeros((0, 4, 2), dtype=np.float64)
        )

        records: list[StepRecord] = []
        plan_times_ms: list[float] = []
        active_plan: TrajectoryBatch | None = None
        active_status = PlanStatus.OPTIMAL
        active_shield = ShieldMode.PASS_THROUGH
        plan_cursor = 0

        for step in range(total_steps):
            t_s = step * dt
            agents_now = tuple(sa.at_time(t_s) for sa in scenario.sim_agents)

            # Replan on schedule (or if previous plan is exhausted)
            if active_plan is None or (step % replan_every == 0) or (plan_cursor + 1 >= active_plan.num_steps):
                scene = SceneSnapshot(
                    timestamp_s=t_s,
                    ego_base_state=ego_base.copy(),
                    ego_aux_state=ego_aux.copy(),
                    vehicle_params=params,
                    reference_lines=scenario.reference_lines,
                    drivable_area_map=scenario.drivable_area_map,
                    static_obstacles=scenario.static_obstacles,
                    red_light_polygons=scenario.red_light_polygons,
                    dynamic_agents=agents_now,
                    esdf_map=scenario.esdf_map,
                    lane_graph=scenario.lane_graph,
                )
                res = pipeline.plan(scene)
                active_plan = res.trajectory
                active_status = res.status
                active_shield = res.shield_mode
                plan_cursor = 0
                rt_ms = float(res.diagnostics.get("runtime_ms", 0.0))
                plan_times_ms.append(rt_ms)
            else:
                rt_ms = 0.0

            # Compute independent ground-truth K-body physical envelope (zero inflation margin)
            ego_batch = TrajectoryBatch(
                base_states=ego_base[None, None, :],
                aux_states=ego_aux[None, None, :],
                dt=dt,
                frame="global",
            )
            env = model.compute_envelope(ego_batch, include_margin=False)
            ego_corners = env.body_corners[0, 0]  # (K, 4, 2)

            # Dynamic agent ground-truth OBBs
            agent_corners = (
                np.stack(
                    [
                        oriented_box_corners(
                            np.array([a.x, a.y], dtype=np.float64),
                            np.array(a.heading, dtype=np.float64),
                            a.width,
                            a.length,
                        )
                        for a in agents_now
                    ],
                    axis=0,
                )
                if agents_now
                else np.zeros((0, 4, 2), dtype=np.float64)
            )

            all_obs_corners = (
                np.concatenate([static_corners, agent_corners], axis=0)
                if (len(static_corners) > 0 and len(agent_corners) > 0)
                else (static_corners if len(static_corners) > 0 else agent_corners)
            )

            collided = False
            min_clear = float("inf")
            if len(all_obs_corners) > 0:
                hits = sat_obb_intersect(ego_corners, all_obs_corners)  # (K, O)
                collided = bool(np.any(hits))
                # Corner-to-corner approximate clearance (0.0 on collision)
                if collided:
                    min_clear = 0.0
                else:
                    ego_pts = ego_corners.reshape(-1, 2)
                    obs_pts = all_obs_corners.reshape(-1, 2)
                    dmat = np.linalg.norm(ego_pts[:, None, :] - obs_pts[None, :, :], axis=-1)
                    min_clear = float(np.min(dmat))

            off_road = False
            if len(scenario.drivable_area_map) > 0:
                pts_check = ego_corners.reshape(-1, 2)
                in_poly = scenario.drivable_area_map.points_in_polygons(pts_check)
                off_road = not bool(np.all(np.any(in_poly, axis=0)))

            records.append(
                StepRecord(
                    time_s=t_s,
                    ego_base=ego_base.copy(),
                    ego_aux=ego_aux.copy(),
                    ego_body_corners=ego_corners.copy(),
                    agent_corners=agent_corners.copy(),
                    planned_xy=active_plan.base_states[0, :, :2].copy(),
                    plan_status=active_status,
                    shield_mode=active_shield,
                    collided=collided,
                    off_road=off_road,
                    min_clearance_m=min_clear,
                    plan_runtime_ms=rt_ms,
                )
            )

            # Advance ego state by 1 step along the closed-loop rolled-out trajectory
            if plan_cursor + 1 < active_plan.num_steps:
                ego_base = active_plan.base_states[0, plan_cursor + 1].copy()
                ego_aux = active_plan.aux_states[0, plan_cursor + 1].copy()
                plan_cursor += 1

        metrics = self._summarize_metrics(scenario, model, records, plan_times_ms, dt)
        return ClosedLoopResult(scenario=scenario, metrics=metrics, records=tuple(records))

    @staticmethod
    def _summarize_metrics(
        scenario: ScenarioSpec,
        model,
        records: list[StepRecord],
        plan_times_ms: list[float],
        dt: float,
    ) -> ClosedLoopMetrics:
        bases = np.stack([r.ego_base for r in records], axis=0)
        xy = bases[:, :2]
        v = bases[:, BaseStateIndex.V]
        a = bases[:, BaseStateIndex.A]
        curv = bases[:, BaseStateIndex.CURVATURE]

        total_dist = (
            float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum())
            if len(xy) > 1
            else 0.0
        )
        mean_speed = float(np.mean(v))
        max_lat_acc = float(np.max(np.abs((v**2) * curv)))
        jerk = np.diff(a) / dt if len(a) > 1 else np.zeros(1)
        max_jerk = float(np.max(np.abs(jerk)))

        max_art_deg = 0.0
        if isinstance(model.params, ArticulatedParams) and model.aux_dim >= 1:
            th1 = bases[:, BaseStateIndex.HEADING]
            th2 = np.array([r.ego_aux[ArticulatedAuxIndex.THETA2] for r in records])
            gammas = np.abs(wrap_to_pi(th1 - th2))
            max_art_deg = float(np.rad2deg(np.max(gammas)))

        clearances = [r.min_clearance_m for r in records if np.isfinite(r.min_clearance_m)]
        min_clear = float(min(clearances)) if clearances else float("inf")
        collisions = sum(1 for r in records if r.collided)
        off_road = sum(1 for r in records if r.off_road)
        shield_hits = sum(
            1
            for r in records
            if r.plan_runtime_ms > 0.0 and r.shield_mode != ShieldMode.PASS_THROUGH
        )
        mean_ms = float(np.mean(plan_times_ms)) if plan_times_ms else 0.0
        p95_ms = float(np.percentile(plan_times_ms, 95)) if plan_times_ms else 0.0

        veh_label = f"{type(model).__name__}(K={model.num_bodies})"
        return ClosedLoopMetrics(
            scenario_name=scenario.name,
            vehicle_type=veh_label,
            completed_steps=len(records),
            total_distance_m=total_dist,
            mean_speed_mps=mean_speed,
            max_lat_accel_mps2=max_lat_acc,
            max_abs_jerk_mps3=max_jerk,
            max_articulation_deg=max_art_deg,
            min_clearance_m=min_clear,
            collision_count=collisions,
            off_road_steps=off_road,
            shield_interventions=shield_hits,
            mean_plan_ms=mean_ms,
            p95_plan_ms=p95_ms,
        )
