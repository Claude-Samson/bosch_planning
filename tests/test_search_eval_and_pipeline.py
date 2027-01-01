"""Regression & end-to-end integration tests for Search, Evaluation, Shield, and Pipeline."""

from __future__ import annotations

import numpy as np
from shapely.geometry import box

from motion_planner.core.math_utils import compute_arc_length
from motion_planner.core.state import BaseStateIndex, TrajectoryBatch
from motion_planner.core.types import (
    ArticulatedParams,
    PlanStatus,
    ShieldMode,
    SingleBodyParams,
)
from motion_planner.dynamics.articulated_model import ArticulatedTruckModel
from motion_planner.dynamics.bicycle_model import KinematicBicycleModel
from motion_planner.dynamics.forward_simulator import ForwardSimulator
from motion_planner.env.map_types import ObstacleBox, ReferenceLine, SceneSnapshot
from motion_planner.env.occupancy_map import OccupancyMap, OccupancyType
from motion_planner.evaluation.safety_evaluator import SafetyEvaluator
from motion_planner.pipeline import MotionPlanningPipeline
from motion_planner.prediction.constant_velocity import ConstantVelocityPredictor
from motion_planner.prediction.types import AgentHistory
from motion_planner.search.speed_sampler import SplineSpeedSampler
from motion_planner.search.tree_search import TreeSearch


def _make_straight_ref(line_id: str, y_offset: float, length: float = 220.0, speed_limit: float = 22.0) -> ReferenceLine:
    xs = np.linspace(-10.0, length, int(length * 2) + 21)
    xy = np.column_stack([xs, np.full_like(xs, y_offset)])
    return ReferenceLine(
        line_id=line_id,
        xy=xy,
        yaw=np.zeros_like(xs),
        curvature=np.zeros_like(xs),
        s=compute_arc_length(xy),
        speed_limit=np.full_like(xs, speed_limit),
        left_width=np.full_like(xs, 1.85),
        right_width=np.full_like(xs, 1.85),
    )


def _make_two_lane_drivable_map(speed_limit: float = 22.0) -> OccupancyMap:
    lane0 = box(-30.0, -2.2, 240.0, 1.9)
    lane1 = box(-30.0, 1.8, 240.0, 5.8)
    return OccupancyMap(
        tokens=["lane_0", "lane_1"],
        geometries=[lane0, lane1],
        types=[OccupancyType.DRIVABLE, OccupancyType.DRIVABLE],
        attributes={"speed_limit": [speed_limit, speed_limit], "is_on_route": [True, True]},
    )


def test_speed_sampler_enforces_dyn_filter_and_fixes_stage2_timestamps() -> None:
    """Regression test for spline_planner.py L142/147 (dyn_filter=False) and L151 (+5s bug)."""
    params = SingleBodyParams(max_lat_accel=2.0, max_curvature=0.3)
    sampler = SplineSpeedSampler(params=params, wheelbase=params.wheelbase, dt=0.1, dyn_filter=True)

    # Sharp constant-curvature circle R=12m (k=0.0833): at v=18m/s, a_y = 27 m/s^2 >> 2.0
    theta = np.linspace(0.0, np.pi * 0.75, 160)
    r = 12.0
    xy = np.column_stack([r * np.sin(theta), r * (1.0 - np.cos(theta))])
    curve_ref = ReferenceLine(
        line_id="tight_curve",
        xy=xy,
        yaw=theta,
        curvature=np.full_like(theta, 1.0 / r),
        s=compute_arc_length(xy),
        speed_limit=np.full_like(theta, 20.0),
        left_width=np.full_like(theta, 2.0),
        right_width=np.full_like(theta, 2.0),
    )

    x0 = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    x0[BaseStateIndex.V] = 5.0
    branches = sampler.sample_branches(x0, [curve_ref], duration_s=3.0, t_offset_s=0.0, is_root=True)
    assert len(branches) > 0
    # Every feasible branch must satisfy a_y = v^2*|k| <= max_lat_accel
    for br in branches:
        if br.feasible:
            lat_a = np.max(br.base_states[:, BaseStateIndex.V] ** 2 * np.abs(br.base_states[:, BaseStateIndex.CURVATURE]))
            assert lat_a <= params.max_lat_accel + 0.05

    # Stage 2 timestamp regression check: must start at 3.1s (3.0 + dt), NOT 5.1s
    straight_ref = _make_straight_ref("straight", 0.0)
    stage2 = sampler.sample_branches(
        x0, [straight_ref], duration_s=5.0, t_offset_s=3.0, s_offset=20.0, is_root=False
    )
    assert len(stage2) > 0
    assert abs(float(stage2[0].times[0]) - 3.1) < 1e-6
    assert abs(float(stage2[0].times[-1]) - 8.0) < 1e-6


def test_tree_search_is_deterministic_with_no_random_sampling() -> None:
    params = SingleBodyParams()
    sampler = SplineSpeedSampler(params=params, wheelbase=params.wheelbase, dt=0.1, dyn_filter=True)
    search = TreeSearch(speed_sampler=sampler, aux_dim=0, n_expand=5, n_max_leaves=15, top_k_seeds=4)

    refs = (_make_straight_ref("lane_0", 0.0), _make_straight_ref("lane_1", 3.6))
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    ego[BaseStateIndex.V] = 12.0
    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=ego,
        ego_aux_state=np.zeros((0,), dtype=np.float64),
        vehicle_params=params,
        reference_lines=refs,
        drivable_area_map=_make_two_lane_drivable_map(),
    )
    preds = ConstantVelocityPredictor().predict(scene, horizon_steps=80, dt=0.1)

    seeds1, _ = search.search(scene, refs, preds)
    seeds2, _ = search.search(scene, refs, preds)
    assert len(seeds1) == len(seeds2) and len(seeds1) > 0
    for s1, s2 in zip(seeds1, seeds2):
        assert np.allclose(s1.coarse_trajectory.base_states, s2.coarse_trajectory.base_states)


def test_evaluator_ttc_fixed_future_frame_indexing() -> None:
    """Regression test for trajectory_evaluator.py L330-360 TTC t/i indexing bug.

    Ego cruises at 10 m/s along x. A moving agent starts at x=25m moving at 5 m/s along x.
    Relative closing speed is 5 m/s, initial center gap is 25m, half-lengths sum ~5m ->
    bumper gap ~20m -> collision at t ~= 4.0s. Therefore at t=3.2s..3.8s, TTC lookahead
    steps (0.2s..0.8s) MUST detect finite TTC ~= 0.2s..0.8s (specifically min_ttc <= 0.4s)
    when querying future frame t + step!
    """
    params = SingleBodyParams()
    model = KinematicBicycleModel(params)
    sim = ForwardSimulator(model, dt=0.1)
    evaluator = SafetyEvaluator(
        motion_model=model,
        simulator=sim,
        ttc_lookahead_steps=(2, 4, 6, 8),
    )

    t = np.arange(51, dtype=np.float64) * 0.1  # 5.0s
    base = np.zeros((1, 51, BaseStateIndex.size()), dtype=np.float64)
    base[0, :, BaseStateIndex.X] = 10.0 * t
    base[0, :, BaseStateIndex.V] = 10.0
    cand = TrajectoryBatch(base_states=base, aux_states=np.zeros((1, 51, 0)), dt=0.1)

    agent = AgentHistory(
        agent_id="lead_slow",
        x=25.0,
        y=0.0,
        heading=0.0,
        vx=5.0,
        vy=0.0,
        width=2.0,
        length=4.5,
    )
    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=base[0, 0],
        ego_aux_state=np.zeros((0,), dtype=np.float64),
        vehicle_params=params,
        reference_lines=(_make_straight_ref("lane_0", 0.0),),
        drivable_area_map=_make_two_lane_drivable_map(),
        dynamic_agents=(agent,),
    )
    preds = ConstantVelocityPredictor().predict(scene, horizon_steps=50, dt=0.1)
    report = evaluator.evaluate(cand, scene, preds, skip_forward_sim=True)

    assert not bool(report.hard_mask.collision_free[0])
    assert 3.5 <= float(report.time_to_collision[0]) <= 4.3
    assert 0.15 <= float(report.min_ttc[0]) <= 0.45


def test_end_to_end_pipeline_passenger_car_and_high_speed_articulated_truck() -> None:
    """Verify same pipeline runs cleanly on BOTH K=1 car and K=2 72 km/h semi-trailer truck."""
    # 1) Passenger car (K=1) avoiding a blocked lane by switching to adjacent lane
    car_params = SingleBodyParams()
    car_model = KinematicBicycleModel(car_params)
    car_pipe = MotionPlanningPipeline(motion_model=car_model, dt=0.1, horizon_s=6.0)

    car_ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    car_ego[BaseStateIndex.V] = 12.0
    car_scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=car_ego,
        ego_aux_state=np.zeros((0,), dtype=np.float64),
        vehicle_params=car_params,
        reference_lines=(_make_straight_ref("lane_0", 0.0), _make_straight_ref("lane_1", 3.6)),
        drivable_area_map=_make_two_lane_drivable_map(),
        static_obstacles=(
            ObstacleBox("blocker", 35.0, 0.0, 0.0, 2.2, 5.0, polygon=box(32.5, -1.1, 37.5, 1.1)),
        ),
    )
    car_res = car_pipe.plan(car_scene)
    assert car_res.status == PlanStatus.OPTIMAL
    assert car_res.shield_mode == ShieldMode.PASS_THROUGH
    assert car_res.evaluation is not None
    assert car_res.evaluation.envelope.num_bodies == 1
    # Final y should move into lane_1 (~3.6m) to avoid blocker at y=0
    assert float(car_res.trajectory.base_states[0, -1, BaseStateIndex.Y]) > 2.0

    # 2) Articulated semi-trailer truck (K=2) at 20 m/s (72 km/h) with clear highway lane change
    truck_params = ArticulatedParams()
    truck_model = ArticulatedTruckModel(truck_params)
    truck_pipe = MotionPlanningPipeline(motion_model=truck_model, dt=0.1, horizon_s=6.0)

    truck_ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    truck_ego[BaseStateIndex.V] = 20.0
    truck_scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=truck_ego,
        ego_aux_state=np.zeros((2,), dtype=np.float64),
        vehicle_params=truck_params,
        reference_lines=(_make_straight_ref("lane_0", 0.0), _make_straight_ref("lane_1", 3.8)),
        drivable_area_map=_make_two_lane_drivable_map(speed_limit=22.2),
        dynamic_agents=(
            AgentHistory("slow_truck", 55.0, 0.0, 0.0, 8.0, 0.0, 2.5, 12.0, category="truck"),
        ),
    )
    truck_res = truck_pipe.plan(truck_scene)
    assert truck_res.evaluation is not None
    assert truck_res.evaluation.envelope.num_bodies == 2
    assert truck_res.status in (PlanStatus.OPTIMAL, PlanStatus.SHIELD_OVERRIDE)


def test_safety_shield_activates_at_highway_speed_72kmh() -> None:
    """Regression test: old EmergencyBrake ignored speeds > 8 m/s; new SafetyShield must brake at 20 m/s."""
    truck_params = ArticulatedParams()
    truck_model = ArticulatedTruckModel(truck_params)
    pipe = MotionPlanningPipeline(motion_model=truck_model, dt=0.1, horizon_s=5.0)

    # Single-lane road completely blocked ahead at x=22m while traveling at 20 m/s (72 km/h)
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    ego[BaseStateIndex.V] = 20.0
    single_lane_da = OccupancyMap(
        tokens=["only_lane"],
        geometries=[box(-30.0, -2.0, 200.0, 2.0)],
        types=[OccupancyType.DRIVABLE],
        attributes={"speed_limit": [22.2], "is_on_route": [True]},
    )
    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=ego,
        ego_aux_state=np.zeros((2,), dtype=np.float64),
        vehicle_params=truck_params,
        reference_lines=(_make_straight_ref("only_lane", 0.0, speed_limit=22.2),),
        drivable_area_map=single_lane_da,
        static_obstacles=(
            ObstacleBox("wall", 25.0, 0.0, 0.0, 3.8, 3.0, polygon=box(23.5, -1.9, 26.5, 1.9)),
        ),
    )
    res = pipe.plan(scene)
    assert res.status == PlanStatus.SHIELD_OVERRIDE
    assert res.shield_mode in (ShieldMode.HARD_EMERGENCY_BRAKE, ShieldMode.SOFT_BRAKE, ShieldMode.FALLBACK_MRM)
    # Braking trajectory must decelerate substantially from 20 m/s
    v_start = float(res.trajectory.base_states[0, 0, BaseStateIndex.V])
    v_end = float(res.trajectory.base_states[0, -1, BaseStateIndex.V])
    assert v_end < v_start - 10.0, f"Expected strong braking from {v_start} m/s, ended at {v_end} m/s"
