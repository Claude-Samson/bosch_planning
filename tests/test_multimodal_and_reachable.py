"""Wave 2 tests: map-aware multimodal prediction, reachable-set tubes, and risk-aware evaluation."""

from __future__ import annotations

import numpy as np
from shapely.geometry import box

from motion_planner.core.math_utils import compute_arc_length
from motion_planner.core.state import BaseStateIndex, TrajectoryBatch
from motion_planner.core.types import (
    ArticulatedParams,
    PlanStatus,
    SingleBodyParams,
)
from motion_planner.dynamics.articulated_model import ArticulatedTruckModel
from motion_planner.dynamics.bicycle_model import KinematicBicycleModel
from motion_planner.dynamics.forward_simulator import ForwardSimulator
from motion_planner.env.map_types import LaneGraph, LaneNode, ReferenceLine, SceneSnapshot
from motion_planner.env.occupancy_map import OccupancyMap, OccupancyType
from motion_planner.evaluation.safety_evaluator import SafetyEvaluator
from motion_planner.pipeline import MotionPlanningPipeline
from motion_planner.prediction.map_aware_predictor import (
    MapAwareMultiModalPredictor,
    MapPredictorConfig,
)
from motion_planner.prediction.reachable_set_predictor import (
    DEFAULT_CATEGORY_BOUNDS,
    ReachableSetPredictor,
)
from motion_planner.prediction.types import AgentHistory, MultiModalPredictions
from motion_planner.search.scorer_protocol import HeuristicRuleScorer


def _make_ref(line_id: str, y_offset: float, length: float = 200.0, speed_limit: float = 20.0) -> ReferenceLine:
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


def _make_three_lane_da() -> OccupancyMap:
    return OccupancyMap(
        tokens=["lane_0", "lane_1", "lane_2"],
        geometries=[
            box(-30.0, -2.0, 220.0, 1.9),
            box(-30.0, 1.8, 220.0, 5.5),
            box(-30.0, 5.4, 220.0, 9.2),
        ],
        types=[OccupancyType.DRIVABLE] * 3,
        attributes={"speed_limit": [20.0, 20.0, 20.0], "is_on_route": [True, True, True]},
    )


def test_map_aware_predictor_follows_junction_branches_with_bayesian_probs() -> None:
    xs0 = np.linspace(0.0, 20.0, 21)
    xs_s = np.linspace(20.0, 80.0, 61)
    theta = np.linspace(0.0, np.pi * 0.45, 50)
    r = 30.0
    left_xy = np.column_stack([20.0 + r * np.sin(theta), r * (1.0 - np.cos(theta))])

    graph = LaneGraph(
        nodes={
            "trunk": LaneNode("trunk", "rb0", np.column_stack([xs0, np.zeros_like(xs0)]), 15.0, ("straight", "left")),
            "straight": LaneNode("straight", "rb1", np.column_stack([xs_s, np.zeros_like(xs_s)]), 15.0, ()),
            "left": LaneNode("left", "rb2", left_xy, 12.0, ()),
        },
        route_roadblock_ids=("rb0", "rb1", "rb2"),
    )

    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    straight_agent = AgentHistory("a1", 15.0, 0.0, 0.0, 10.0, 0.0, 2.0, 4.5)
    turning_agent = AgentHistory("a1", 15.0, 0.0, 0.25, 9.7, 2.5, 2.0, 4.5)

    predictor = MapAwareMultiModalPredictor(MapPredictorConfig(max_modes=3))

    scene_s = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=ego,
        ego_aux_state=np.zeros((0,)),
        vehicle_params=SingleBodyParams(),
        reference_lines=(),
        drivable_area_map=OccupancyMap([], []),
        dynamic_agents=(straight_agent,),
        lane_graph=graph,
    )
    preds_s = predictor.predict(scene_s, horizon_steps=40, dt=0.1)
    assert preds_s.poses.shape == (1, 3, 41, 3)
    assert abs(float(preds_s.mode_probs[0].sum()) - 1.0) < 1e-6
    active_modes = np.where(preds_s.mode_probs[0] > 0.0)[0]
    assert len(active_modes) == 2
    # One mode goes straight (y ~ 0), the other curves left (y > 5m)
    end_ys = [float(preds_s.poses[0, m, -1, 1]) for m in active_modes]
    assert min(end_ys) < 1.0 and max(end_ys) > 5.0

    # When agent pitches left (+0.25 rad), left-turn mode probability must rise
    left_idx_s = active_modes[int(np.argmax(end_ys))]
    p_left_when_straight = float(preds_s.mode_probs[0, left_idx_s])

    scene_t = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=ego,
        ego_aux_state=np.zeros((0,)),
        vehicle_params=SingleBodyParams(),
        reference_lines=(),
        drivable_area_map=OccupancyMap([], []),
        dynamic_agents=(turning_agent,),
        lane_graph=graph,
    )
    preds_t = predictor.predict(scene_t, horizon_steps=40, dt=0.1)
    active_t = np.where(preds_t.mode_probs[0] > 0.0)[0]
    end_ys_t = [float(preds_t.poses[0, m, -1, 1]) for m in active_t]
    left_idx_t = active_t[int(np.argmax(end_ys_t))]
    p_left_when_turning = float(preds_t.mode_probs[0, left_idx_t])

    assert p_left_when_turning > p_left_when_straight


def test_map_aware_predictor_elevates_cutin_probability_when_drifting() -> None:
    refs = (_make_ref("lane_0", 0.0), _make_ref("lane_1", 3.6))
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)

    steady_adj = AgentHistory("adj", 20.0, 3.6, 0.0, 12.0, 0.0, 2.0, 4.5)
    drifting_adj = AgentHistory("adj", 20.0, 3.1, -0.12, 11.9, -1.4, 2.0, 4.5)

    predictor = MapAwareMultiModalPredictor(MapPredictorConfig(max_modes=2))

    def _cutin_prob(agent: AgentHistory) -> float:
        scene = SceneSnapshot(
            timestamp_s=0.0,
            ego_base_state=ego,
            ego_aux_state=np.zeros((0,)),
            vehicle_params=SingleBodyParams(),
            reference_lines=refs,
            drivable_area_map=OccupancyMap([], []),
            dynamic_agents=(agent,),
        )
        preds = predictor.predict(scene, horizon_steps=40, dt=0.1)
        # Identify mode ending closest to lane_0 (y=0)
        end_ys = np.abs(preds.poses[0, :, -1, 1])
        cutin_m = int(np.argmin(end_ys))
        return float(preds.mode_probs[0, cutin_m])

    p_steady = _cutin_prob(steady_adj)
    p_drifting = _cutin_prob(drifting_adj)
    assert p_drifting > p_steady + 0.15, f"Expected higher cut-in prob: drifting={p_drifting}, steady={p_steady}"


def test_reachable_set_predictor_category_aware_monotonic_and_capped() -> None:
    refs = (_make_ref("lane_0", 0.0),)
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    agents = (
        AgentHistory("car", 20.0, 0.0, 0.0, 12.0, 0.0, 2.0, 4.5, category="vehicle"),
        AgentHistory("semi", 45.0, 0.0, 0.0, 12.0, 0.0, 2.55, 16.0, category="truck"),
        AgentHistory("ped", 15.0, 4.0, -1.5, 0.0, -1.2, 0.6, 0.6, category="pedestrian"),
    )
    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=ego,
        ego_aux_state=np.zeros((0,)),
        vehicle_params=SingleBodyParams(),
        reference_lines=refs,
        drivable_area_map=OccupancyMap([], []),
        dynamic_agents=agents,
    )
    pred = ReachableSetPredictor(
        base_predictor=MapAwareMultiModalPredictor(MapPredictorConfig(max_modes=3)),
        conservatism_scale=0.6,
    ).predict(scene, horizon_steps=60, dt=0.1)

    assert pred.uncertainty_radii is not None
    assert pred.uncertainty_radii.shape == (3, 3, 61, 2)

    for a_idx, cat in enumerate(["vehicle", "truck", "pedestrian"]):
        bounds = DEFAULT_CATEGORY_BOUNDS[cat]
        for m_idx in range(3):
            r_lon = pred.uncertainty_radii[a_idx, m_idx, :, 0]
            r_lat = pred.uncertainty_radii[a_idx, m_idx, :, 1]
            if pred.mode_probs[a_idx, m_idx] == 0.0:
                assert np.all(r_lon == 0.0) and np.all(r_lat == 0.0)
            else:
                assert np.all(np.diff(r_lon) >= -1e-9)
                assert np.all(np.diff(r_lat) >= -1e-9)
                assert float(r_lon[-1]) <= bounds.max_lon_pad + 1e-6
                assert float(r_lat[-1]) <= bounds.max_lat_pad + 1e-6

    # Truck lateral uncertainty at t=2s should be tighter than passenger vehicle
    assert float(pred.uncertainty_radii[1, 0, 20, 1]) < float(pred.uncertainty_radii[0, 0, 20, 1])
    # Pedestrian grows isotropically
    assert abs(float(pred.uncertainty_radii[2, 0, 10, 0] - pred.uncertainty_radii[2, 0, 10, 1])) < 1e-6


def test_safety_evaluator_separates_hard_dominant_mode_from_soft_tail_risk() -> None:
    params = SingleBodyParams()
    model = KinematicBicycleModel(params)
    sim = ForwardSimulator(model, dt=0.1)

    n_steps = 41
    t = np.arange(n_steps, dtype=np.float64) * 0.1

    # 3 candidate trajectories cruising at 10 m/s along y = 0.0, y = 3.6, y = 7.2
    base = np.zeros((3, n_steps, BaseStateIndex.size()), dtype=np.float64)
    for i, y_val in enumerate([0.0, 3.6, 7.2]):
        base[i, :, BaseStateIndex.X] = 10.0 * t
        base[i, :, BaseStateIndex.Y] = y_val
        base[i, :, BaseStateIndex.V] = 10.0
    cands = TrajectoryBatch(base_states=base, aux_states=np.zeros((3, n_steps, 0)), dt=0.1)

    # 2-mode dynamic agent: Mode 0 (prob=0.80) collides on lane_0 (y=0); Mode 1 (prob=0.15) collides on lane_1 (y=3.6)
    poses = np.zeros((1, 2, n_steps, 3), dtype=np.float64)
    poses[0, 0, :, 0] = 20.0
    poses[0, 0, :, 1] = 0.0
    poses[0, 1, :, 0] = 20.0
    poses[0, 1, :, 1] = 3.6
    preds = MultiModalPredictions(
        agent_ids=("a_mm",),
        shapes=np.array([[2.0, 4.5]], dtype=np.float64),
        categories=("vehicle",),
        poses=poses,
        velocities=np.zeros((1, 2, n_steps, 2), dtype=np.float64),
        mode_probs=np.array([[0.80, 0.15]], dtype=np.float64),
    )

    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=base[0, 0],
        ego_aux_state=np.zeros((0,)),
        vehicle_params=params,
        reference_lines=(_make_ref("lane_0", 0.0), _make_ref("lane_1", 3.6), _make_ref("lane_2", 7.2)),
        drivable_area_map=_make_three_lane_da(),
    )

    # Standard risk-aware evaluator (hard >= 0.35, soft tail >= 0.05)
    eval_risk = SafetyEvaluator(model, sim, hard_collision_mode_prob=0.35, min_mode_prob=0.05)
    rep = eval_risk.evaluate(cands, scene, preds, skip_forward_sim=True)

    assert not bool(rep.hard_mask.collision_free[0]), "Dominant 0.80 mode must be a hard collision"
    assert bool(rep.hard_mask.collision_free[1]), "Low-prob 0.15 tail mode should not freeze feasibility"
    assert bool(rep.hard_mask.collision_free[2]), "Clear lane_2 must be collision-free"
    assert abs(float(rep.soft_scores["interaction_safety"][1]) - 0.85) < 1e-6
    assert abs(float(rep.soft_scores["interaction_safety"][2]) - 1.0) < 1e-6
    assert float(rep.total_score[2]) > float(rep.total_score[1])
    assert np.isneginf(rep.total_score[0])

    # Strict worst-case reachable-set mode (hard >= 0.10) rejects tail mode too
    eval_strict = SafetyEvaluator(model, sim, hard_collision_mode_prob=0.10, min_mode_prob=0.05)
    rep_strict = eval_strict.evaluate(cands, scene, preds, skip_forward_sim=True)
    assert not bool(rep_strict.hard_mask.collision_free[1])
    assert bool(rep_strict.hard_mask.collision_free[2])


def test_heuristic_scorer_ignores_zero_prob_padded_modes() -> None:
    params = SingleBodyParams()
    scorer = HeuristicRuleScorer()

    t = np.arange(21, dtype=np.float64) * 0.1
    base = np.zeros((1, 21, BaseStateIndex.size()), dtype=np.float64)
    base[0, :, BaseStateIndex.X] = 10.0 * t
    base[0, :, BaseStateIndex.V] = 10.0
    cand = TrajectoryBatch(base, np.zeros((1, 21, 0)), dt=0.1)

    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=base[0, 0],
        ego_aux_state=np.zeros((0,)),
        vehicle_params=params,
        reference_lines=(_make_ref("lane_0", 0.0),),
        drivable_area_map=OccupancyMap([], []),
    )

    # Mode 0 is far away (x=200m, prob=1.0); Mode 1 is zero-padded at (0, 0) with prob=0.0!
    poses = np.zeros((1, 2, 21, 3), dtype=np.float64)
    poses[0, 0, :, 0] = 200.0
    preds_with_pad = MultiModalPredictions(
        agent_ids=("far",),
        shapes=np.array([[2.0, 4.5]]),
        categories=("vehicle",),
        poses=poses,
        velocities=np.zeros((1, 2, 21, 2)),
        mode_probs=np.array([[1.0, 0.0]]),
    )
    preds_no_agent = MultiModalPredictions(
        agent_ids=(),
        shapes=np.zeros((0, 2)),
        categories=(),
        poses=np.zeros((0, 1, 21, 3)),
        velocities=np.zeros((0, 1, 21, 2)),
        mode_probs=np.zeros((0, 1)),
    )

    s_pad = float(scorer.score(cand, scene, preds_with_pad)[0])
    s_empty = float(scorer.score(cand, scene, preds_no_agent)[0])
    assert abs(s_pad - s_empty) < 1e-6, "Zero-prob padded mode must not penalize ego score"


def test_end_to_end_pipeline_with_reachable_map_aware_predictor_car_and_truck() -> None:
    predictor = ReachableSetPredictor(
        base_predictor=MapAwareMultiModalPredictor(MapPredictorConfig(max_modes=3)),
        conservatism_scale=0.4,
    )
    refs = (_make_ref("lane_0", 0.0, speed_limit=22.0), _make_ref("lane_1", 3.6, speed_limit=22.0))
    da_map = OccupancyMap(
        tokens=["lane_0", "lane_1"],
        geometries=[box(-30.0, -2.2, 220.0, 1.9), box(-30.0, 1.8, 220.0, 5.8)],
        types=[OccupancyType.DRIVABLE, OccupancyType.DRIVABLE],
        attributes={"speed_limit": [22.0, 22.0], "is_on_route": [True, True]},
    )

    # 1. Passenger car (K=1)
    car_params = SingleBodyParams()
    car_pipe = MotionPlanningPipeline(
        motion_model=KinematicBicycleModel(car_params),
        predictor=predictor,
        dt=0.1,
        horizon_s=6.0,
    )
    car_ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    car_ego[BaseStateIndex.V] = 12.0
    car_scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=car_ego,
        ego_aux_state=np.zeros((0,)),
        vehicle_params=car_params,
        reference_lines=refs,
        drivable_area_map=da_map,
        dynamic_agents=(AgentHistory("slow_car", 35.0, 0.0, 0.0, 3.0, 0.0, 2.0, 4.5),),
    )
    car_res = car_pipe.plan(car_scene)
    assert car_res.status == PlanStatus.OPTIMAL
    assert car_res.evaluation is not None
    assert car_res.evaluation.envelope.num_bodies == 1
    assert "interaction_safety" in car_res.evaluation.soft_scores

    # 2. Semi-trailer truck (K=2) at 18 m/s (~65 km/h)
    truck_params = ArticulatedParams()
    truck_pipe = MotionPlanningPipeline(
        motion_model=ArticulatedTruckModel(truck_params),
        predictor=predictor,
        dt=0.1,
        horizon_s=6.0,
    )
    truck_ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    truck_ego[BaseStateIndex.V] = 18.0
    truck_scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=truck_ego,
        ego_aux_state=np.zeros((2,)),
        vehicle_params=truck_params,
        reference_lines=refs,
        drivable_area_map=da_map,
        dynamic_agents=(AgentHistory("slow_lead", 60.0, 0.0, 0.0, 8.0, 0.0, 2.5, 12.0, category="truck"),),
    )
    truck_res = truck_pipe.plan(truck_scene)
    assert truck_res.evaluation is not None
    assert truck_res.evaluation.envelope.num_bodies == 2
    assert truck_res.status in (PlanStatus.OPTIMAL, PlanStatus.SHIELD_OVERRIDE)
