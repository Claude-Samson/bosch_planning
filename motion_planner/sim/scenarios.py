"""Canonical closed-loop benchmark scenarios for both single-body and articulated vehicles."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, box

from ..core.math_utils import compute_arc_length
from ..core.state import BaseStateIndex
from ..env.esdf_map import ESDFMap
from ..env.map_types import ObstacleBox, ReferenceLine
from ..env.occupancy_map import OccupancyMap, OccupancyType
from .closed_loop import ScenarioSpec, SimAgent


def _straight_ref(
    line_id: str,
    y_offset: float,
    length: float = 260.0,
    speed_limit: float = 22.0,
    half_width: float = 1.9,
) -> ReferenceLine:
    xs = np.linspace(-20.0, length, int((length + 20.0) * 2) + 1)
    xy = np.column_stack([xs, np.full_like(xs, y_offset)])
    return ReferenceLine(
        line_id=line_id,
        xy=xy,
        yaw=np.zeros_like(xs),
        curvature=np.zeros_like(xs),
        s=compute_arc_length(xy),
        speed_limit=np.full_like(xs, speed_limit),
        left_width=np.full_like(xs, half_width),
        right_width=np.full_like(xs, half_width),
    )


def _two_lane_da(
    y0: float = 0.0,
    y1: float = 3.8,
    lane_half_w: float = 2.0,
    speed_limit: float = 22.0,
) -> OccupancyMap:
    return OccupancyMap(
        tokens=["lane_0", "lane_1"],
        geometries=[
            box(-40.0, y0 - lane_half_w, 280.0, y0 + lane_half_w),
            box(-40.0, y1 - lane_half_w, 280.0, y1 + lane_half_w),
        ],
        types=[OccupancyType.DRIVABLE, OccupancyType.DRIVABLE],
        attributes={"speed_limit": [speed_limit, speed_limit], "is_on_route": [True, True]},
    )


def make_blocked_lane_scenario(init_speed: float = 12.0, duration_s: float = 4.0) -> ScenarioSpec:
    """2-lane road with a stationary vehicle blocking lane_0 at x=42m."""
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    ego[BaseStateIndex.V] = init_speed
    blocker_poly = box(39.5, -1.1, 44.5, 1.1)
    da_map = _two_lane_da(speed_limit=20.0)
    esdf = ESDFMap.from_polygons(
        origin=np.array([40.0, 1.9]),
        angle=0.0,
        drivable_polygons=list(da_map.geometries),
        obstacle_polygons=[blocker_poly],
        height=40,
        width=200,
        resolution=0.5,
    )
    return ScenarioSpec(
        name="blocked_lane_overtake",
        init_ego_base=ego,
        init_ego_aux=np.zeros((0,), dtype=np.float64),
        reference_lines=(
            _straight_ref("lane_0", 0.0, speed_limit=20.0),
            _straight_ref("lane_1", 3.8, speed_limit=20.0),
        ),
        drivable_area_map=da_map,
        static_obstacles=(
            ObstacleBox("stalled_car", 42.0, 0.0, 0.0, 2.2, 5.0, polygon=blocker_poly),
        ),
        esdf_map=esdf,
        duration_s=duration_s,
    )


def make_highway_pass_scenario(init_speed: float = 18.0, duration_s: float = 4.0) -> ScenarioSpec:
    """2-lane highway (~65 km/h) with a slower lead vehicle cruising in lane_0."""
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    ego[BaseStateIndex.V] = init_speed
    lead = SimAgent(
        agent_id="slow_lead",
        width=2.3,
        length=8.0,
        category="truck",
        state_fn=lambda t: (55.0 + 9.0 * t, 0.0, 0.0, 9.0, 0.0),
    )
    return ScenarioSpec(
        name="highway_slow_lead_pass",
        init_ego_base=ego,
        init_ego_aux=np.zeros((0,), dtype=np.float64),
        reference_lines=(
            _straight_ref("lane_0", 0.0, speed_limit=22.2),
            _straight_ref("lane_1", 3.8, speed_limit=22.2),
        ),
        drivable_area_map=_two_lane_da(speed_limit=22.2),
        sim_agents=(lead,),
        duration_s=duration_s,
    )


def make_adjacent_cutin_scenario(init_speed: float = 13.0, duration_s: float = 4.0) -> ScenarioSpec:
    """2-lane road where an adjacent vehicle smoothly cuts from lane_1 into lane_0 ahead."""
    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    ego[BaseStateIndex.V] = init_speed

    def _cutin_state(t: float) -> tuple[float, float, float, float, float]:
        vx = 10.5
        x = 26.0 + vx * t
        # Smooth cosine merge from y=3.8 to y=0.0 over t in [0.5, 3.5]
        if t <= 0.5:
            y, vy = 3.8, 0.0
        elif t >= 3.5:
            y, vy = 0.0, 0.0
        else:
            tau = (t - 0.5) / 3.0
            y = 1.9 * (1.0 + np.cos(np.pi * tau))
            vy = -1.9 * (np.pi / 3.0) * np.sin(np.pi * tau)
        heading = float(np.arctan2(vy, vx))
        return x, float(y), heading, vx, float(vy)

    cutter = SimAgent(
        agent_id="cutin_car",
        width=2.0,
        length=4.6,
        category="vehicle",
        state_fn=_cutin_state,
    )
    return ScenarioSpec(
        name="adjacent_cutin_interaction",
        init_ego_base=ego,
        init_ego_aux=np.zeros((0,), dtype=np.float64),
        reference_lines=(
            _straight_ref("lane_0", 0.0, speed_limit=20.0),
            _straight_ref("lane_1", 3.8, speed_limit=20.0),
        ),
        drivable_area_map=_two_lane_da(speed_limit=20.0),
        sim_agents=(cutter,),
        duration_s=duration_s,
    )


def make_curved_road_scenario(init_speed: float = 11.0, duration_s: float = 3.5) -> ScenarioSpec:
    """Gentle curved road (R=80m) with a 7.6m wide drivable band."""
    r = 80.0
    theta = np.linspace(-0.25, 1.1, 180)
    xy = np.column_stack([r * np.sin(theta), r * (1.0 - np.cos(theta))])
    ref = ReferenceLine(
        line_id="curve_main",
        xy=xy,
        yaw=theta,
        curvature=np.full_like(theta, 1.0 / r),
        s=compute_arc_length(xy),
        speed_limit=np.full_like(theta, 16.0),
        left_width=np.full_like(theta, 3.8),
        right_width=np.full_like(theta, 3.8),
    )

    # Construct curved road polygon from outer & inner arcs
    r_in = r - 3.8
    r_out = r + 3.8
    outer_arc = np.column_stack([r_out * np.sin(theta), r - r_out * np.cos(theta)])
    inner_arc = np.column_stack([r_in * np.sin(theta[::-1]), r - r_in * np.cos(theta[::-1])])
    road_poly = Polygon(np.vstack([outer_arc, inner_arc]))
    da_map = OccupancyMap(
        tokens=["curve_road"],
        geometries=[road_poly],
        types=[OccupancyType.DRIVABLE],
        attributes={"speed_limit": [16.0], "is_on_route": [True]},
    )

    ego = np.zeros(BaseStateIndex.size(), dtype=np.float64)
    ego[BaseStateIndex.V] = init_speed
    ego[BaseStateIndex.CURVATURE] = 1.0 / r

    return ScenarioSpec(
        name="curved_road_corridor",
        init_ego_base=ego,
        init_ego_aux=np.zeros((0,), dtype=np.float64),
        reference_lines=(ref,),
        drivable_area_map=da_map,
        duration_s=duration_s,
    )
