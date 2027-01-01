"""Thin boundary adapter translating NuPlan simulation objects to/from SceneSnapshot.

This is the ONLY file in motion_planner allowed to import `nuplan.*`, and imports are
performed lazily inside methods so the core package runs without NuPlan installed.
Fixes scenario_manager.py:110 leaked `lane` variable bug when reading carpark speed limits.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import BaseVehicleParams, F64Array, SingleBodyParams
from ..env.map_types import LaneGraph, LaneNode, ObstacleBox, SceneSnapshot
from ..env.occupancy_map import OccupancyMap, OccupancyType
from ..prediction.types import AgentHistory


class NuPlanAdapter:
    """Boundary converter & validator between NuPlan simulation types and SceneSnapshot."""

    def __init__(
        self,
        vehicle_params: BaseVehicleParams | None = None,
        radius: float = 80.0,
        default_speed_limit: float = 15.0,
    ) -> None:
        self.vehicle_params = vehicle_params or SingleBodyParams()
        self.radius = float(radius)
        self.default_speed_limit = float(default_speed_limit)

    def to_scene_snapshot(
        self,
        ego_state: Any,
        detections: Any,
        traffic_light_data: Sequence[Any],
        map_api: Any,
        route_roadblock_ids: Sequence[str],
        ego_aux_state: F64Array | None = None,
    ) -> SceneSnapshot:
        """Convert NuPlan inputs into a validated immutable SceneSnapshot."""
        from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
        from nuplan.common.maps.maps_datatypes import (
            SemanticMapLayer,
            TrafficLightStatusType,
        )

        # 1. Ego base state (9,)
        base = np.zeros(BaseStateIndex.size(), dtype=np.float64)
        base[BaseStateIndex.X] = float(ego_state.rear_axle.x)
        base[BaseStateIndex.Y] = float(ego_state.rear_axle.y)
        base[BaseStateIndex.HEADING] = float(ego_state.rear_axle.heading)
        base[BaseStateIndex.V] = float(ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
        base[BaseStateIndex.A] = float(ego_state.dynamic_car_state.rear_axle_acceleration_2d.x)
        base[BaseStateIndex.DELTA] = float(ego_state.tire_steering_angle)
        base[BaseStateIndex.DELTA_DOT] = float(ego_state.dynamic_car_state.tire_steering_rate)
        base[BaseStateIndex.YAW_RATE] = float(ego_state.dynamic_car_state.angular_velocity)
        if abs(base[BaseStateIndex.V]) > 1e-3:
            base[BaseStateIndex.CURVATURE] = base[BaseStateIndex.YAW_RATE] / base[BaseStateIndex.V]

        aux = (
            np.asarray(ego_aux_state, dtype=np.float64)
            if ego_aux_state is not None
            else np.zeros((0,), dtype=np.float64)
        )

        # 2. Drivable area + lane graph
        drivable_layers = {
            SemanticMapLayer.ROADBLOCK,
            SemanticMapLayer.ROADBLOCK_CONNECTOR,
            SemanticMapLayer.CARPARK_AREA,
        }
        proximal = map_api.get_proximal_map_objects(
            ego_state.center.point, self.radius, drivable_layers
        )
        route_rb_set = set(str(rid) for rid in route_roadblock_ids)

        da_tokens: list[str] = []
        da_polys: list[Any] = []
        da_speeds: list[float] = []
        da_on_route: list[bool] = []
        lane_nodes: dict[str, LaneNode] = {}

        for layer in (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.ROADBLOCK_CONNECTOR):
            for rb in proximal[layer]:
                rb_id = str(rb.id)
                on_route = rb_id in route_rb_set
                for lane in rb.interior_edges:
                    lid = str(lane.id)
                    spd = float(lane.speed_limit_mps) if lane.speed_limit_mps else self.default_speed_limit
                    da_tokens.append(lid)
                    da_polys.append(lane.polygon)
                    da_speeds.append(spd)
                    da_on_route.append(on_route)

                    pts = np.array(
                        [[p.x, p.y] for p in lane.baseline_path.discrete_path],
                        dtype=np.float64,
                    )
                    lane_nodes[lid] = LaneNode(
                        lane_id=lid,
                        roadblock_id=rb_id,
                        centerline=pts,
                        speed_limit=spd,
                        outgoing_ids=tuple(str(e.id) for e in lane.outgoing_edges),
                        polygon=lane.polygon,
                    )

        # Fixed bug from scenario_manager.py:110 — use explicit default speed for carparks
        for carpark in proximal[SemanticMapLayer.CARPARK_AREA]:
            da_tokens.append(str(carpark.id))
            da_polys.append(carpark.polygon)
            da_speeds.append(self.default_speed_limit)
            da_on_route.append(False)

        drivable_map = OccupancyMap(
            tokens=da_tokens,
            geometries=da_polys,
            types=[OccupancyType.DRIVABLE] * len(da_tokens),
            attributes={"speed_limit": da_speeds, "is_on_route": da_on_route},
        )
        lane_graph = LaneGraph(
            nodes=lane_nodes,
            route_roadblock_ids=tuple(str(r) for r in route_roadblock_ids),
        )

        # 3. Static & dynamic tracked objects
        dynamic_types = {
            TrackedObjectType.VEHICLE,
            TrackedObjectType.BICYCLE,
            TrackedObjectType.PEDESTRIAN,
        }
        static_obs: list[ObstacleBox] = []
        dynamic_agents: list[AgentHistory] = []
        ego_xy = base[:2]

        for obj in detections.tracked_objects:
            dist = float(np.hypot(obj.center.x - ego_xy[0], obj.center.y - ego_xy[1]))
            if dist > self.radius:
                continue
            if obj.tracked_object_type in dynamic_types:
                dynamic_agents.append(
                    AgentHistory(
                        agent_id=str(obj.track_token),
                        x=float(obj.center.x),
                        y=float(obj.center.y),
                        heading=float(obj.center.heading),
                        vx=float(obj.velocity.x),
                        vy=float(obj.velocity.y),
                        width=float(obj.box.width),
                        length=float(obj.box.length),
                        category=str(obj.tracked_object_type.name).lower(),
                    )
                )
            else:
                static_obs.append(
                    ObstacleBox(
                        token=str(obj.track_token),
                        x=float(obj.center.x),
                        y=float(obj.center.y),
                        heading=float(obj.center.heading),
                        width=float(obj.box.width),
                        length=float(obj.box.length),
                        category=str(obj.tracked_object_type.name).lower(),
                        polygon=obj.box.geometry,
                    )
                )

        # 4. Red traffic lights on route
        red_lights: list[tuple[str, Any]] = []
        route_lane_ids = lane_graph.route_lane_ids
        for tl in traffic_light_data:
            if tl.status != TrafficLightStatusType.RED:
                continue
            lc_id = str(tl.lane_connector_id)
            if lc_id in route_lane_ids and lc_id in lane_nodes and lane_nodes[lc_id].polygon is not None:
                red_lights.append((lc_id, lane_nodes[lc_id].polygon))

        return SceneSnapshot(
            timestamp_s=float(ego_state.time_point.time_s),
            ego_base_state=base,
            ego_aux_state=aux,
            vehicle_params=self.vehicle_params,
            reference_lines=(),
            drivable_area_map=drivable_map,
            static_obstacles=tuple(static_obs),
            red_light_polygons=tuple(red_lights),
            dynamic_agents=tuple(dynamic_agents),
            lane_graph=lane_graph,
        )

    @staticmethod
    def to_global_poses(trajectory: TrajectoryBatch) -> F64Array:
        """Extract (T, 3) global [x, y, heading] array for NuPlan InterpolatedTrajectory conversion."""
        return trajectory.poses[0].copy()
