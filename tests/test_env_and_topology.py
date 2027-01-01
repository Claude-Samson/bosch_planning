"""Tests for core, env (OccupancyMap, ESDFMap), and topology (RouteGraph, PathGenerator)."""

from __future__ import annotations

import numpy as np
from shapely.geometry import box

from motion_planner.core.math_utils import compute_arc_length
from motion_planner.env.esdf_map import ESDFMap
from motion_planner.env.map_types import LaneGraph, LaneNode, ObstacleBox, ReferenceLine
from motion_planner.env.occupancy_map import OccupancyMap, OccupancyType
from motion_planner.topology.path_generator import PathGenerator
from motion_planner.topology.route_graph import RouteGraphExtractor


def test_occupancy_map_subsets_preserve_token_alignment() -> None:
    """Regression test for upstream occupancy_map.py L89-100 token/geometry mismatch."""
    polys = [box(0, 0, 2, 2), box(10, 0, 12, 2), box(20, 0, 22, 2)]
    tokens = ["a", "b", "c"]
    types = [OccupancyType.STATIC, OccupancyType.DYNAMIC, OccupancyType.STATIC]
    occ = OccupancyMap(
        tokens=tokens,
        geometries=polys,
        types=types,
        attributes={"speed_limit": [10.0, 20.0, 30.0]},
    )

    sub_inter = occ.get_subset_by_intersection(box(9.5, -1, 12.5, 3))
    assert len(sub_inter) == 1
    assert sub_inter.tokens == ("b",)
    assert sub_inter.get_type("b") == OccupancyType.DYNAMIC
    assert float(sub_inter.get_attribute("speed_limit")[0]) == 20.0

    sub_type = occ.get_subset_by_type(OccupancyType.STATIC)
    assert sub_type.tokens == ("a", "c")
    assert list(sub_type.get_attribute("speed_limit")) == [10.0, 30.0]


def test_esdf_map_signed_distances() -> None:
    road = box(-5.0, -4.0, 45.0, 4.0)
    obs = box(18.0, -1.0, 22.0, 1.0)
    esdf = ESDFMap.from_polygons(
        origin=np.array([20.0, 0.0]),
        angle=0.0,
        drivable_polygons=[road],
        obstacle_polygons=[obs],
        height=100,
        width=100,
        resolution=0.5,
    )
    pts = np.array([[5.0, 0.0], [20.0, 0.0], [20.0, 10.0]], dtype=np.float64)
    dists = esdf.query_distance(pts)
    assert dists[0] > 2.0, f"Expected positive clearance inside free road, got {dists[0]}"
    assert dists[1] < 0.0, f"Expected negative distance inside obstacle, got {dists[1]}"
    assert dists[2] < 0.0, f"Expected negative distance off-road, got {dists[2]}"


def test_route_graph_dfs_handles_cycles_branches_and_dijkstra() -> None:
    # Build a 2-branch lane graph with an intentional cycle back-edge
    xs1 = np.linspace(0.0, 40.0, 41)
    xs2 = np.linspace(40.0, 100.0, 61)
    n0 = LaneNode("l0", "rb0", np.column_stack([xs1, np.zeros_like(xs1)]), 15.0, ("l1", "l2"))
    n1 = LaneNode("l1", "rb1", np.column_stack([xs2, np.zeros_like(xs2)]), 15.0, ("l0",))  # cycle!
    n2 = LaneNode("l2", "rb1", np.column_stack([xs2, np.full_like(xs2, 3.5)]), 15.0, ())
    graph = LaneGraph(nodes={"l0": n0, "l1": n1, "l2": n2}, route_roadblock_ids=("rb0", "rb1"))

    extractor = RouteGraphExtractor(max_length=100.0, max_depth=10)
    refs = extractor.extract_reference_lines(graph, np.array([2.0, 0.0]), 0.0)
    assert len(refs) == 2
    assert all(r.length > 80.0 for r in refs)

    shortest = extractor.dijkstra_route(graph, "l0", "rb1")
    assert shortest[0].lane_id == "l0"
    assert shortest[-1].roadblock_id == "rb1"


def test_path_generator_keeps_both_current_and_adjacent_lanes_without_mutating_base() -> None:
    """Regression test for trajectory_tree_planner.py:298 & hydra:260 bugs."""
    xs = np.linspace(0.0, 100.0, 201)
    s = compute_arc_length(np.column_stack([xs, np.zeros_like(xs)]))
    cur_ref = ReferenceLine(
        line_id="lane_cur",
        xy=np.column_stack([xs, np.zeros_like(xs)]),
        yaw=np.zeros_like(xs),
        curvature=np.zeros_like(xs),
        s=s,
        speed_limit=np.full_like(xs, 20.0),
        left_width=np.full_like(xs, 1.8),
        right_width=np.full_like(xs, 1.8),
    )
    adj_ref = ReferenceLine(
        line_id="lane_adj",
        xy=np.column_stack([xs, np.full_like(xs, 3.6)]),
        yaw=np.zeros_like(xs),
        curvature=np.zeros_like(xs),
        s=s,
        speed_limit=np.full_like(xs, 20.0),
        left_width=np.full_like(xs, 1.8),
        right_width=np.full_like(xs, 1.8),
    )
    adj_xy_snapshot = adj_ref.xy.copy()

    gen = PathGenerator(max_candidates=3, max_current_lane=1)
    candidates = gen.generate_candidates(
        ego_x=0.0,
        ego_y=0.0,
        ego_heading=0.0,
        reference_lines=[cur_ref, adj_ref],
        static_obstacles=[ObstacleBox("obs", 25.0, 0.0, 0.0, 2.0, 4.0, polygon=box(23, -1, 27, 1))],
        vehicle_width=2.5,
    )
    assert np.array_equal(adj_ref.xy, adj_xy_snapshot), "Reference line must remain immutable"
    assert len(candidates) >= 2
    assert any(c.line_id.startswith("lane_cur") for c in candidates)
    assert any(c.line_id.startswith("lane_adj") for c in candidates), (
        "Adjacent lane candidates must not be dropped when ego is on current lane"
    )
    # Adjacent candidate should end near y = 3.6m (proving uncorrupted Bezier + tail splice)
    adj_cand = next(c for c in candidates if c.line_id.startswith("lane_adj"))
    assert abs(float(adj_cand.xy[-1, 1]) - 3.6) < 0.25
