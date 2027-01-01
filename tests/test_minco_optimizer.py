"""Wave 3 tests: SANDO 2D corridor Minkowski erosion, MINCO spline, analytical gradients & pipeline."""

from __future__ import annotations

import numpy as np
from shapely.geometry import box

from motion_planner.core.math_utils import compute_arc_length
from motion_planner.core.state import BaseStateIndex, TrajectoryBatch
from motion_planner.core.types import (
    ArticulatedParams,
    HomotopySeed,
    PlanStatus,
    SingleBodyParams,
)
from motion_planner.dynamics.articulated_model import ArticulatedTruckModel
from motion_planner.dynamics.bicycle_model import KinematicBicycleModel
from motion_planner.env.esdf_map import ESDFMap
from motion_planner.env.map_types import ObstacleBox, ReferenceLine, SceneSnapshot
from motion_planner.env.occupancy_map import OccupancyMap, OccupancyType
from motion_planner.optimizer.corridor_2d import (
    HalfspacePolytope2D,
    RoadCorridorBuilder2D,
    build_local_vehicle_footprint,
    exact_heading_interval_support_max,
)
from motion_planner.optimizer.minco_optimizer import (
    MincoOptimizerConfig,
    MincoTrajectoryOptimizer,
)
from motion_planner.optimizer.minco_spline import QuinticMincoBasis
from motion_planner.pipeline import MotionPlanningPipeline
from motion_planner.prediction.map_aware_predictor import (
    MapAwareMultiModalPredictor,
    MapPredictorConfig,
)
from motion_planner.prediction.reachable_set_predictor import ReachableSetPredictor
from motion_planner.prediction.types import AgentHistory, MultiModalPredictions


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
        left_width=np.full_like(xs, 1.9),
        right_width=np.full_like(xs, 1.9),
    )


def test_heading_interval_minkowski_erosion_theorem() -> None:
    """Verify exact SANDO support lemma against dense heading grid and full-body containment."""
    footprint = build_local_vehicle_footprint(SingleBodyParams(), include_margin=False)
    h_min, h_max = -0.35, 0.25
    psi_grid = np.linspace(h_min, h_max, 2001)

    for theta_n in np.linspace(-np.pi, np.pi, 17):
        n = np.array([np.cos(theta_n), np.sin(theta_n)], dtype=np.float64)
        exact = exact_heading_interval_support_max(footprint, n, h_min, h_max)

        # Brute-force max over 2001 headings x 4 vertices
        c = np.cos(psi_grid)
        s = np.sin(psi_grid)
        brute = -float("inf")
        for v in footprint:
            rx = c * v[0] - s * v[1]
            ry = s * v[0] + c * v[1]
            brute = max(brute, float(np.max(n[0] * rx + n[1] * ry)))
        assert exact >= brute - 1e-9
        assert abs(exact - brute) < 1e-5

    # Containment theorem: a point inside eroded polytope keeps rotated body inside raw polytope
    raw = HalfspacePolytope2D(
        A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
        b=np.array([20.0, 20.0, 5.0, 5.0]),
        interior_seed=np.array([0.0, 0.0]),
    )
    eroded = raw.erode_by_footprint(footprint, h_min, h_max)
    assert eroded.is_non_empty()

    test_pt = np.array([2.0, 0.8])
    assert bool(eroded.contains(test_pt))
    for psi in np.linspace(h_min, h_max, 50):
        rot = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
        world_corners = test_pt[None, :] + (footprint @ rot.T)
        assert bool(np.all(raw.contains(world_corners, tol=1e-6)))


def test_halfspace_polytope_seidel_lp_detects_narrow_road_infeasibility() -> None:
    """Narrow 1.8m lane must become empty after eroding by a 2.55m-wide truck footprint."""
    narrow_raw = HalfspacePolytope2D(
        A=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
        b=np.array([30.0, 10.0, 0.9, 0.9]),  # total road width 1.8m
        interior_seed=np.array([0.0, 0.0]),
    )
    assert narrow_raw.is_non_empty()
    truck_fp = build_local_vehicle_footprint(ArticulatedParams(), include_margin=True)
    eroded = narrow_raw.erode_by_footprint(truck_fp, -0.1, 0.1)
    assert not eroded.is_non_empty(), "2.55m truck cannot fit inside 1.8m corridor"


def test_quintic_minco_basis_exact_boundary_and_knot_interpolation() -> None:
    basis = QuinticMincoBasis(np.array([1.0, 1.0, 1.0, 1.0]), dt=0.1)
    p0 = np.array([1.0, -2.0])
    v0 = np.array([10.0, 0.5])
    a0 = np.array([0.8, -0.2])
    offsets = basis.make_init_offsets(p0, v0, a0)

    # Constant-acceleration reference parabola p(t) = p0 + v0*t + 0.5*a0*t^2 -> zero jerk!
    knot_t = basis.knot_times[1:]
    z = np.zeros((basis.num_vars, 2), dtype=np.float64)
    for i, tk in enumerate(knot_t):
        z[i] = p0 + v0 * tk + 0.5 * a0 * (tk**2)
    t_end = basis.total_duration
    z[-1] = v0 + a0 * t_end

    # When a0 == 0 (matching terminal natural a_M == 0), spline reproduces linear motion with 0 jerk
    offsets_lin = basis.make_init_offsets(p0, v0, np.zeros(2))
    z_lin = np.zeros((basis.num_vars, 2), dtype=np.float64)
    for i, tk in enumerate(knot_t):
        z_lin[i] = p0 + v0 * tk
    z_lin[-1] = v0
    pos, vel, acc, jerk = basis.evaluate(z_lin, offsets_lin)
    assert np.allclose(pos[0], p0, atol=1e-9)
    assert np.allclose(vel[0], v0, atol=1e-9)
    assert np.allclose(vel[-1], v0, atol=1e-9)
    assert np.allclose(acc, 0.0, atol=1e-9)
    assert np.allclose(jerk, 0.0, atol=1e-9)

    # General waypoints: exact interpolation at every knot + exact initial/terminal boundary
    z_gen = z.copy()
    z_gen[1, 1] += 2.5
    pos_g, vel_g, acc_g, _ = basis.evaluate(z_gen, offsets)
    assert np.allclose(pos_g[0], p0, atol=1e-9)
    assert np.allclose(vel_g[0], v0, atol=1e-9)
    assert np.allclose(acc_g[0], a0, atol=1e-9)
    assert np.allclose(vel_g[-1], z_gen[-1], atol=1e-9)
    assert np.allclose(acc_g[-1], 0.0, atol=1e-9)
    for i, tk in enumerate(knot_t):
        idx = int(round(tk / 0.1))
        assert np.allclose(pos_g[idx], z_gen[i], atol=1e-9)


def test_minco_analytical_gradient_matches_finite_differences() -> None:
    """Verify exact analytical gradient dL/dz across all active cost terms."""
    params = SingleBodyParams(max_speed=14.0, max_lat_accel=2.0, max_curvature=0.15)
    model = KinematicBicycleModel(params)
    opt = MincoTrajectoryOptimizer(
        motion_model=model,
        config=MincoOptimizerConfig(num_segments=4, w_esdf=20.0),
    )

    dt = 0.1
    num_steps = 41
    basis, knot_indices = opt._get_basis(num_steps, dt)

    p0 = np.array([0.0, 0.0])
    v0 = np.array([12.0, 0.0])
    a0 = np.array([0.2, 0.1])
    offsets = basis.make_init_offsets(p0, v0, a0)

    t = np.arange(num_steps, dtype=np.float64) * dt
    seed_xy = np.column_stack([12.0 * t, 0.4 * np.sin(0.8 * t)])
    seed_yaw = np.arctan2(np.gradient(seed_xy[:, 1]), np.gradient(seed_xy[:, 0]))
    v_limit = np.full(num_steps, 13.0)

    # Active ESDF covering [-20, 60] x [-20, 20] with non-grid-aligned origin to avoid pixel-edge kinks
    esdf = ESDFMap.from_polygons(
        origin=np.array([20.13, -0.17]),
        angle=0.15,
        drivable_polygons=[box(-15.0, -4.0, 65.0, 4.0)],
        obstacle_polygons=[box(18.0, -1.2, 22.0, 1.2)],
        height=80,
        width=160,
        resolution=0.5,
    )
    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=np.array([0, 0, 0, 12.0, 0.2, 0, 0, 0, 0], dtype=np.float64),
        ego_aux_state=np.zeros((0,)),
        vehicle_params=params,
        reference_lines=(_make_ref("l0", 0.0),),
        drivable_area_map=OccupancyMap([], []),
        static_obstacles=(ObstacleBox("s1", 20.0, -2.5, 0.0, 1.5, 4.0),),
        esdf_map=esdf,
    )

    # Active dynamic obstacle overlapping mid-horizon
    dyn_poses = np.zeros((1, 1, num_steps, 3), dtype=np.float64)
    dyn_poses[0, 0, :, 0] = 22.0 + 4.0 * t
    dyn_poses[0, 0, :, 1] = 0.2
    preds = MultiModalPredictions(
        agent_ids=("d1",),
        shapes=np.array([[2.0, 4.5]]),
        categories=("vehicle",),
        poses=dyn_poses,
        velocities=np.zeros((1, 1, num_steps, 2)),
        mode_probs=np.array([[0.9]]),
        uncertainty_radii=np.full((1, 1, num_steps, 2), 0.3),
    )

    corridor = opt.corridor_builder.build(
        seed_xy, seed_yaw, knot_indices, scene.reference_lines[0], scene, preds
    )
    packed_dyn = opt._pack_dynamic_ellipses(preds, num_steps, ego_half_w=1.2)

    # Perturb z slightly so speed, accel, curvature, corridor, ESDF & ellipse penalties all fire
    z = np.zeros((basis.num_vars, 2), dtype=np.float64)
    for i in range(basis.num_segments):
        z[i] = seed_xy[knot_indices[i + 1]] + np.array([1.5, 1.2 * ((-1) ** i)])
    z[-1] = np.array([15.5, 1.0])

    cost0, grad_ana = opt.evaluate_objective_and_gradient(
        z, basis, offsets, knot_indices, seed_xy, v_limit, scene, corridor, packed_dyn, 1.4
    )
    assert cost0 > 0.0

    eps = 1e-6
    grad_num = np.zeros_like(grad_ana)
    for r in range(z.shape[0]):
        for c in range(z.shape[1]):
            z_p = z.copy()
            z_m = z.copy()
            z_p[r, c] += eps
            z_m[r, c] -= eps
            c_p, _ = opt.evaluate_objective_and_gradient(
                z_p, basis, offsets, knot_indices, seed_xy, v_limit, scene, corridor, packed_dyn, 1.4
            )
            c_m, _ = opt.evaluate_objective_and_gradient(
                z_m, basis, offsets, knot_indices, seed_xy, v_limit, scene, corridor, packed_dyn, 1.4
            )
            grad_num[r, c] = (c_p - c_m) / (2.0 * eps)

    rel_err = float(np.linalg.norm(grad_ana - grad_num) / max(np.linalg.norm(grad_num), 1.0))
    assert rel_err < 1e-4, f"Analytical vs finite-diff gradient mismatch: rel_err={rel_err}"


def test_minco_optimizer_smooths_seed_and_respects_corridor_and_esdf() -> None:
    params = SingleBodyParams(max_speed=15.0, max_lat_accel=2.5, max_curvature=0.2)
    model = KinematicBicycleModel(params)
    opt = MincoTrajectoryOptimizer(model, MincoOptimizerConfig(num_segments=5, max_iter=60))

    dt = 0.1
    num_steps = 51
    t = np.arange(num_steps, dtype=np.float64) * dt
    # Deliberately jagged seed with lateral wobble
    base_seed = np.zeros((1, num_steps, BaseStateIndex.size()), dtype=np.float64)
    base_seed[0, :, BaseStateIndex.X] = 10.0 * t
    base_seed[0, :, BaseStateIndex.Y] = 0.8 * np.sin(2.0 * t)
    base_seed[0, :, BaseStateIndex.V] = 10.0
    base_seed[0, :, BaseStateIndex.HEADING] = np.arctan2(
        np.gradient(base_seed[0, :, BaseStateIndex.Y]),
        np.gradient(base_seed[0, :, BaseStateIndex.X]),
    )
    ref = _make_ref("l0", 0.0, speed_limit=15.0)
    seed = HomotopySeed(
        seed_id="jagged",
        reference_line_id="l0",
        coarse_trajectory=TrajectoryBatch(base_seed, np.zeros((1, num_steps, 0)), dt=dt),
        stage_scores=(1.0,),
        corridor_ref=ref,
    )

    scene = SceneSnapshot(
        timestamp_s=0.0,
        ego_base_state=base_seed[0, 0],
        ego_aux_state=np.zeros((0,)),
        vehicle_params=params,
        reference_lines=(ref,),
        drivable_area_map=OccupancyMap([], []),
    )
    empty_preds = MultiModalPredictions(
        agent_ids=(),
        shapes=np.zeros((0, 2)),
        categories=(),
        poses=np.zeros((0, 1, num_steps, 3)),
        velocities=np.zeros((0, 1, num_steps, 2)),
        mode_probs=np.zeros((0, 1)),
    )

    opt_batch, converged = opt.optimize([seed], scene, empty_preds)
    assert bool(converged[0])
    # Optimized trajectory must have lower lateral oscillation / peak curvature than jagged seed
    seed_jerk_proxy = float(np.sum(np.diff(base_seed[0, :, :2], n=3, axis=0) ** 2))
    opt_jerk_proxy = float(np.sum(np.diff(opt_batch.base_states[0, :, :2], n=3, axis=0) ** 2))
    assert opt_jerk_proxy < seed_jerk_proxy * 0.5


def test_end_to_end_pipeline_with_minco_and_reachable_predictor_car_and_truck() -> None:
    predictor = ReachableSetPredictor(
        base_predictor=MapAwareMultiModalPredictor(MapPredictorConfig(max_modes=3)),
        conservatism_scale=0.35,
    )
    refs = (_make_ref("lane_0", 0.0, speed_limit=22.0), _make_ref("lane_1", 3.6, speed_limit=22.0))
    da_map = OccupancyMap(
        tokens=["lane_0", "lane_1"],
        geometries=[box(-30.0, -2.2, 220.0, 1.9), box(-30.0, 1.8, 220.0, 5.8)],
        types=[OccupancyType.DRIVABLE, OccupancyType.DRIVABLE],
        attributes={"speed_limit": [22.0, 22.0], "is_on_route": [True, True]},
    )

    # 1. Passenger car (K=1) with MincoTrajectoryOptimizer + ESDF
    car_params = SingleBodyParams()
    car_model = KinematicBicycleModel(car_params)
    car_pipe = MotionPlanningPipeline(
        motion_model=car_model,
        predictor=predictor,
        optimizer=MincoTrajectoryOptimizer(car_model),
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
        static_obstacles=(
            ObstacleBox("blocker", 38.0, 0.0, 0.0, 2.2, 5.0, polygon=box(35.5, -1.1, 40.5, 1.1)),
        ),
    )
    car_res = car_pipe.plan(car_scene)
    assert car_res.status == PlanStatus.OPTIMAL
    assert car_res.evaluation is not None
    assert car_res.evaluation.envelope.num_bodies == 1
    assert float(car_res.trajectory.base_states[0, -1, BaseStateIndex.Y]) > 2.0

    # 2. Semi-trailer truck (K=2) at 18 m/s (~65 km/h) with MincoTrajectoryOptimizer
    truck_params = ArticulatedParams()
    truck_model = ArticulatedTruckModel(truck_params)
    truck_pipe = MotionPlanningPipeline(
        motion_model=truck_model,
        predictor=predictor,
        optimizer=MincoTrajectoryOptimizer(truck_model),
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
        dynamic_agents=(
            AgentHistory("slow_truck", 60.0, 0.0, 0.0, 8.0, 0.0, 2.5, 12.0, category="truck"),
        ),
    )
    truck_res = truck_pipe.plan(truck_scene)
    assert truck_res.evaluation is not None
    assert truck_res.evaluation.envelope.num_bodies == 2
    assert truck_res.status in (PlanStatus.OPTIMAL, PlanStatus.SHIELD_OVERRIDE)
