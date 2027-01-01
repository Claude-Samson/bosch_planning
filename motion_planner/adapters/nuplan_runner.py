"""NuPlan real-data closed-loop evaluation runner and AbstractPlanner bridge.

Loads real NuPlan SQLite `.db` scenarios (e.g. nuplan-v1.1_mini) + HD maps via
`NuPlanScenarioBuilder`, executes receding-horizon closed-loop rollouts of any
`MotionPlanningPipeline` preset (`cv_passthrough` vs `reachable_minco`), and
evaluates ground-truth K-body physical collision, drivable-area compliance,
progress, comfort, and runtime.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core.math_utils import oriented_box_corners
from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import ShieldMode, SingleBodyParams
from ..dynamics.bicycle_model import KinematicBicycleModel
from ..evaluation.sat_collision import sat_obb_intersect
from ..pipeline import MotionPlanningPipeline
from ..sim.benchmark import build_pipeline_by_preset
from .nuplan_adapter import NuPlanAdapter


@dataclass(frozen=True)
class NuPlanEvalMetrics:
    preset: str
    scenario_name: str
    scenario_type: str
    steps: int
    distance_m: float
    mean_speed_mps: float
    max_lat_accel_mps2: float
    collisions: int
    off_road_steps: int
    shield_overrides: int
    mean_plan_ms: float
    p95_plan_ms: float

    @property
    def passed(self) -> bool:
        return self.collisions == 0 and self.off_road_steps == 0


def load_nuplan_scenarios(
    db_files: Sequence[str],
    maps_root: str,
    max_scenarios: int = 3,
    map_version: str = "nuplan-maps-v1.0",
) -> list:
    """Load up to `max_scenarios` real NuPlan scenarios from SQLite `.db` files."""
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import (
        NuPlanScenarioBuilder,
    )
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    builder = NuPlanScenarioBuilder(
        data_root=str(Path(db_files[0]).parent),
        map_root=maps_root,
        sensor_root=None,
        db_files=list(db_files),
        map_version=map_version,
    )
    scenario_filter = ScenarioFilter(
        scenario_types=None,
        scenario_tokens=None,
        log_names=None,
        map_names=None,
        num_scenarios_per_type=None,
        limit_total_scenarios=max_scenarios,
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=5.0,
        expand_scenarios=False,
        remove_invalid_goals=True,
        shuffle=False,
    )
    worker = Sequential()
    return builder.get_scenarios(scenario_filter, worker)


def run_nuplan_scenario_closed_loop(
    scenario,
    preset: str = "reachable_minco",
    num_steps: int = 25,
    replan_every: int = 2,
    horizon_s: float = 5.0,
) -> NuPlanEvalMetrics:
    """Execute a receding-horizon closed-loop rollout on a real NuPlan scenario."""
    init_ego = scenario.initial_ego_state
    veh_params = NuPlanAdapter.vehicle_params_from_ego_state(init_ego)
    adapter = NuPlanAdapter(vehicle_params=veh_params, radius=80.0)
    model = KinematicBicycleModel(veh_params)
    pipeline = build_pipeline_by_preset(preset, model)
    pipeline.horizon_s = horizon_s
    pipeline.horizon_steps = int(round(horizon_s / pipeline.dt))
    pipeline.tree_search.total_horizon = horizon_s
    pipeline.tree_search.first_stage_horizon = min(2.0, horizon_s * 0.5)

    dt = float(scenario.database_interval)
    max_iters = min(num_steps, scenario.get_number_of_iterations())
    route_rbs = scenario.get_route_roadblock_ids()
    map_api = scenario.map_api

    # Start from real scenario initial ego state
    init_snap = adapter.to_scene_snapshot(
        ego_state=init_ego,
        detections=scenario.get_tracked_objects_at_iteration(0),
        traffic_light_data=list(scenario.get_traffic_light_status_at_iteration(0)),
        map_api=map_api,
        route_roadblock_ids=route_rbs,
    )
    ego_base = init_snap.ego_base_state.copy()
    ego_aux = np.zeros((model.aux_dim,), dtype=np.float64)

    active_plan: TrajectoryBatch | None = None
    active_shield = ShieldMode.PASS_THROUGH
    plan_cursor = 0

    bases: list[np.ndarray] = []
    plan_times: list[float] = []
    collisions = 0
    off_road = 0
    shield_overrides = 0

    for it in range(max_iters):
        detections = scenario.get_tracked_objects_at_iteration(it)
        tl_data = list(scenario.get_traffic_light_status_at_iteration(it))

        # Re-query NuPlan map & detections around our CLOSED-LOOP ego pose
        ego_stub = _update_ego_state_pose(init_ego, ego_base, scenario.get_time_point(it))
        snap = adapter.to_scene_snapshot(
            ego_state=ego_stub,
            detections=detections,
            traffic_light_data=tl_data,
            map_api=map_api,
            route_roadblock_ids=route_rbs,
            ego_aux_state=ego_aux,
        )

        if active_plan is None or (it % replan_every == 0) or (plan_cursor + 1 >= active_plan.num_steps):
            res = pipeline.plan(snap)
            active_plan = res.trajectory
            active_shield = res.shield_mode
            plan_cursor = 0
            plan_times.append(float(res.diagnostics.get("runtime_ms", 0.0)))
            if active_shield != ShieldMode.PASS_THROUGH:
                shield_overrides += 1

        # Ground-truth physical K-body collision & drivable area check at current closed-loop pose
        ego_batch = TrajectoryBatch(ego_base[None, None, :], ego_aux[None, None, :], dt=dt)
        ego_corners = model.compute_envelope(ego_batch, include_margin=False).body_corners[0, 0]

        obs_list = []
        for o in snap.static_obstacles:
            obs_list.append(
                oriented_box_corners(np.array([o.x, o.y]), np.array(o.heading), o.width, o.length)
            )
        for a in snap.dynamic_agents:
            obs_list.append(
                oriented_box_corners(np.array([a.x, a.y]), np.array(a.heading), a.width, a.length)
            )
        if obs_list:
            obs_arr = np.stack(obs_list, axis=0)
            if bool(np.any(sat_obb_intersect(ego_corners, obs_arr))):
                collisions += 1

        if len(snap.drivable_area_map) > 0:
            in_da = snap.drivable_area_map.points_in_polygons(ego_corners.reshape(-1, 2))
            if not bool(np.all(np.any(in_da, axis=0))):
                off_road += 1

        bases.append(ego_base.copy())
        if plan_cursor + 1 < active_plan.num_steps:
            ego_base = active_plan.base_states[0, plan_cursor + 1].copy()
            ego_aux = active_plan.aux_states[0, plan_cursor + 1].copy()
            plan_cursor += 1

    b_arr = np.stack(bases, axis=0)
    dist = float(np.linalg.norm(np.diff(b_arr[:, :2], axis=0), axis=-1).sum()) if len(b_arr) > 1 else 0.0
    v = b_arr[:, BaseStateIndex.V]
    curv = b_arr[:, BaseStateIndex.CURVATURE]
    return NuPlanEvalMetrics(
        preset=preset,
        scenario_name=str(scenario.scenario_name),
        scenario_type=str(scenario.scenario_type),
        steps=len(bases),
        distance_m=dist,
        mean_speed_mps=float(np.mean(v)),
        max_lat_accel_mps2=float(np.max(np.abs((v**2) * curv))),
        collisions=collisions,
        off_road_steps=off_road,
        shield_overrides=shield_overrides,
        mean_plan_ms=float(np.mean(plan_times)) if plan_times else 0.0,
        p95_plan_ms=float(np.percentile(plan_times, 95)) if plan_times else 0.0,
    )


def _update_ego_state_pose(template_ego_state, base_state: np.ndarray, time_point):
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D

    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(
            float(base_state[BaseStateIndex.X]),
            float(base_state[BaseStateIndex.Y]),
            float(base_state[BaseStateIndex.HEADING]),
        ),
        rear_axle_velocity_2d=StateVector2D(float(base_state[BaseStateIndex.V]), 0.0),
        rear_axle_acceleration_2d=StateVector2D(float(base_state[BaseStateIndex.A]), 0.0),
        tire_steering_angle=float(base_state[BaseStateIndex.DELTA]),
        time_point=time_point,
        vehicle_parameters=template_ego_state.car_footprint.vehicle_parameters,
    )


def format_nuplan_report_md(results: Sequence[NuPlanEvalMetrics]) -> str:
    rows = [
        "| 配置 | NuPlan 场景 | 场景类型 | 步数 | 通过 | 里程 (m) | 均速 (m/s) | 最大横加 (m/s²) | 碰撞 | 越界 | 屏蔽触发 | 均耗时 (ms) |",
        "| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        rows.append(
            f"| {r.preset} | {r.scenario_name} | {r.scenario_type} | {r.steps} | "
            f"{'PASS' if r.passed else 'FAIL'} | {r.distance_m:.1f} | {r.mean_speed_mps:.1f} | "
            f"{r.max_lat_accel_mps2:.2f} | {r.collisions} | {r.off_road_steps} | "
            f"{r.shield_overrides} | {r.mean_plan_ms:.1f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run motion_planner closed-loop eval on real NuPlan DBs.")
    parser.add_argument(
        "--db-dir",
        default="/data/datasets/nuplan/dataset/nuplan-v1.1_mini/splits/mini",
        help="Directory containing NuPlan .db files",
    )
    parser.add_argument(
        "--maps-root",
        default="/data/datasets/nuplan/maps",
        help="NuPlan maps root directory",
    )
    parser.add_argument("--max-scenarios", type=int, default=3)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--presets", nargs="+", default=["cv_passthrough", "reachable_minco"])
    args = parser.parse_args()

    db_files = sorted(str(p) for p in Path(args.db_dir).glob("*.db"))[:2]
    if not db_files:
        raise FileNotFoundError(f"No .db files found under {args.db_dir}")

    scenarios = load_nuplan_scenarios(db_files, args.maps_root, max_scenarios=args.max_scenarios)
    results: list[NuPlanEvalMetrics] = []
    for preset in args.presets:
        for sc in scenarios:
            results.append(
                run_nuplan_scenario_closed_loop(
                    sc, preset=preset, num_steps=args.num_steps
                )
            )
    print(format_nuplan_report_md(results))


if __name__ == "__main__":
    main()
