"""Tests for vehicle-agnostic dynamics plugins (K=1 car & K=2 articulated truck) and SAT."""

from __future__ import annotations

import numpy as np

from motion_planner.core.math_utils import oriented_box_corners, wrap_to_pi
from motion_planner.core.state import BaseStateIndex, ControlIndex, TrajectoryBatch
from motion_planner.core.types import ArticulatedParams, SingleBodyParams
from motion_planner.dynamics.articulated_model import ArticulatedAuxIndex, ArticulatedTruckModel
from motion_planner.dynamics.bicycle_model import KinematicBicycleModel
from motion_planner.dynamics.forward_simulator import ForwardSimulator
from motion_planner.evaluation.sat_collision import check_envelope_vs_boxes_sat, sat_obb_intersect


def test_kinematic_bicycle_straight_and_turn_envelope() -> None:
    model = KinematicBicycleModel(SingleBodyParams())
    sim = ForwardSimulator(model, dt=0.1)

    t = np.arange(41, dtype=np.float64) * 0.1
    ref = np.zeros((1, 41, 3), dtype=np.float64)
    ref[0, :, 0] = 10.0 * t

    init_base = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    init_base[BaseStateIndex.V] = 10.0
    init_aux = np.zeros((0,), dtype=np.float64)

    rollout = sim.forward(ref, init_base, init_aux)
    assert rollout.base_states.shape == (1, 41, 9)
    assert rollout.aux_states.shape == (1, 41, 0)
    assert abs(float(rollout.base_states[0, -1, BaseStateIndex.X]) - 40.0) < 2.0

    env = model.compute_envelope(rollout)
    assert env.body_corners.shape == (1, 41, 1, 4, 2)
    kin_ok, stab_ok = model.check_feasibility(rollout)
    assert bool(kin_ok[0]) and bool(stab_ok[0])


def test_articulated_truck_off_tracking_geometry_and_jackknife_check() -> None:
    params = ArticulatedParams()
    model = ArticulatedTruckModel(params)

    base = np.zeros((1, BaseStateIndex.size()), dtype=np.float64)
    base[0, BaseStateIndex.V] = 10.0
    base[0, BaseStateIndex.DELTA] = 0.15  # left turn
    aux = np.zeros((1, 2), dtype=np.float64)

    bases = [base[0].copy()]
    auxs = [aux[0].copy()]
    ctrl = np.zeros((1, ControlIndex.size()), dtype=np.float64)
    for _ in range(30):
        base, aux = model.propagate(base, aux, ctrl, dt=0.1)
        bases.append(base[0].copy())
        auxs.append(aux[0].copy())

    rollout = TrajectoryBatch(
        base_states=np.stack(bases, axis=0)[None, ...],
        aux_states=np.stack(auxs, axis=0)[None, ...],
        dt=0.1,
    )
    # Left turn: tractor heading increases faster than trailer heading (positive articulation angle)
    theta1_end = float(rollout.base_states[0, -1, BaseStateIndex.HEADING])
    theta2_end = float(rollout.aux_states[0, -1, ArticulatedAuxIndex.THETA2])
    assert theta1_end > theta2_end > 0.0

    # Envelope has K=2 bodies (tractor + trailer)
    env = model.compute_envelope(rollout, include_margin=False)
    assert env.body_corners.shape == (1, 31, 2, 4, 2)

    # Verify kingpin-to-trailer-axle geometric distance matches L2 exactly
    xy1 = rollout.base_states[0, -1, :2]
    dir1 = np.array([np.cos(theta1_end), np.sin(theta1_end)])
    dir2 = np.array([np.cos(theta2_end), np.sin(theta2_end)])
    hitch = xy1 - dir1 * params.hitch_offset
    trailer_center = env.body_centers[0, -1, 1]
    trailer_axle = trailer_center - dir2 * params.trailer_axle_to_center
    assert abs(float(np.linalg.norm(hitch - trailer_axle)) - params.trailer_wheelbase) < 1e-6

    # Artificially exceed max articulation angle -> stability_ok must be False
    bad_aux = rollout.aux_states.copy()
    bad_aux[0, -1, ArticulatedAuxIndex.THETA2] = wrap_to_pi(theta1_end - 1.2)
    bad_rollout = TrajectoryBatch(rollout.base_states, bad_aux, dt=0.1)
    _, stab_ok = model.check_feasibility(bad_rollout, allow_emergency_decel=False)
    assert not bool(stab_ok[0]), "Articulation angle > max_articulation_angle must fail stability_ok"


def test_sat_collision_detects_trailer_only_hit_for_k2_envelope() -> None:
    params = ArticulatedParams()
    model = ArticulatedTruckModel(params)

    base = np.zeros((1, 2, BaseStateIndex.size()), dtype=np.float64)
    aux = np.zeros((1, 2, 2), dtype=np.float64)
    # Straight truck at origin: tractor is around x in [-1, 5.2], trailer is behind around x in [-12, -1]
    rollout = TrajectoryBatch(base, aux, dt=0.1)
    env = model.compute_envelope(rollout, include_margin=False)

    # Place obstacle directly on the trailer body only (x = -7.0, y = 0.0)
    obs_box = oriented_box_corners(np.array([[-7.0, 0.0]]), np.array([0.0]), 1.5, 1.5)  # (1, 4, 2)
    hits = check_envelope_vs_boxes_sat(env, obs_box)  # (1, 2, 2, 1)
    assert not bool(hits[0, 0, 0, 0]), "Tractor should NOT hit rear obstacle"
    assert bool(hits[0, 0, 1, 0]), "Trailer MUST hit obstacle at x=-7m"

    # Non-overlapping rotated OBB sanity check
    box_a = oriented_box_corners(np.array([[0.0, 0.0]]), np.array([0.4]), 2.0, 4.0)
    box_b = oriented_box_corners(np.array([[5.0, 0.0]]), np.array([-0.4]), 2.0, 4.0)
    assert not bool(sat_obb_intersect(box_a, box_b)[0, 0])
