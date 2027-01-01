"""Thin boundary adapter translating NuPlan simulation objects to/from SceneSnapshot.

This package (`motion_planner/adapters/`) is the ONLY place allowed to import `nuplan.*`,
and all NuPlan imports are performed lazily so the core package runs without NuPlan installed.
Fixes scenario_manager.py:110 leaked `lane` variable bug when reading carpark speed limits.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.math_utils import wrap_to_pi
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
        self.vehicle_params = vehicle_params
        self.radius = float(radius)
        self.default_speed_limit = float(default_speed_limit)

    @staticmethod
    def vehicle_params_from_ego_state(ego_state: Any) -> SingleBodyParams:
        """Build SingleBodyParams directly from NuPlan VehicleParameters."""
        vp = ego_state.car_footprint.vehicle_parameters
        return SingleBodyParams(
            wheelbase=float(vp.wheel_base),
            front_overhang=float(vp.front_length - vp.wheel_base),
            rear_overhang=float(vp.rear_length),
            width=float(vp.width),
        )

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
        base[BaseStateIndex.HEADING] = float(wrap_to_pi(ego_state.rear_axle.heading))
        base[BaseStateIndex.V] = float(max(ego_state.dynamic_car_state.rear_axle_velocity_2d.x, 0.0))
        base[BaseStateIndex.A] = float(ego_state.dynamic_car_state.rear_axle_acceleration_2d.x)
        base[BaseStateIndex.DELTA] = float(ego_state.tire_steering_angle)
        base[BaseStateIndex.DELTA_DOT] = float(ego_state.dynamic_car_state.tire_steering_rate)
        base[BaseStateIndex.YAW_RATE] = float(ego_state.dynamic_car_state.angular_velocity)
        if abs(base[BaseStateIndex.V]) > 0.2:
            base[BaseStateIndex.CURVATURE] = float(
                np.clip(base[BaseStateIndex.YAW_RATE] / base[BaseStateIndex.V], -0.5, 0.5)
            )

        aux = (
            np.asarray(ego_aux_state, dtype=np.float64)
            if ego_aux_state is not None
            else np.zeros((0,), dtype=np.float64)
        )

        veh_params = (
            self.vehicle_params
            if self.vehicle_params is not None
            else self.vehicle_params_from_ego_state(ego_state)
        )

        # 2. Drivable area + lane graph
        drivable_layers = [
            SemanticMapLayer.ROADBLOCK,
            SemanticMapLayer.ROADBLOCK_CONNECTOR,
            SemanticMapLayer.CARPARK_AREA,
        ]
        proximal = map_api.get_proximal_map_objects(
            ego_state.center.point, self.radius, drivable_layers
        )
        route_rb_set = {str(rid) for rid in route_roadblock_ids}

        da_tokens: list[str] = []
        da_polys: list[Any] = []
        da_speeds: list[float] = []
        da_on_route: list[bool] = []
        lane_nodes: dict[str, LaneNode] = {}

        for layer in (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.ROADBLOCK_CONNECTOR):
            for rb in proximal.get(layer, ()):
                rb_id = str(rb.id)
                on_route = rb_id in route_rb_set
                for lane in rb.interior_edges:
                    lid = str(lane.id)
                    poly = lane.polygon
                    if poly is None or poly.is_empty:
                        continue
                    spd = (
                        float(lane.speed_limit_mps)
                        if lane.speed_limit_mps is not None and lane.speed_limit_mps > 0
                        else self.default_speed_limit
                    )
                    if lid not in lane_nodes:
                        da_tokens.append(lid)
                        da_polys.append(poly)
                        da_speeds.append(spd)
                        da_on_route.append(on_route)

                        disc = lane.baseline_path.discrete_path
                        if len(disc) >= 2:
                            pts = np.array([[p.x, p.y] for p in disc], dtype=np.float64)
                            lane_nodes[lid] = LaneNode(
                                lane_id=lid,
                                roadblock_id=rb_id,
                                centerline=pts,
                                speed_limit=spd,
                                outgoing_ids=tuple(str(e.id) for e in lane.outgoing_edges),
                                polygon=poly,
                            )

        # Fixed bug from scenario_manager.py:110 — explicit default speed for carparks
        for carpark in proximal.get(SemanticMapLayer.CARPARK_AREA, ()):
            poly = carpark.polygon
            if poly is None or poly.is_empty:
                continue
            da_tokens.append(f"carpark_{carpark.id}")
            da_polys.append(poly)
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

        tracked_iter = (
            detections.tracked_objects
            if hasattr(detections, "tracked_objects")
            else detections
        )
        for obj in tracked_iter:
            dist = float(np.hypot(obj.center.x - ego_xy[0], obj.center.y - ego_xy[1]))
            if dist > self.radius:
                continue
            if obj.tracked_object_type in dynamic_types:
                vel_obj = getattr(obj, "velocity", None)
                vx = float(vel_obj.x) if vel_obj is not None else 0.0
                vy = float(vel_obj.y) if vel_obj is not None else 0.0
                cat = str(obj.tracked_object_type.name).lower()
                if cat == "bicycle":
                    cat = "cyclist"
                dynamic_agents.append(
                    AgentHistory(
                        agent_id=str(obj.track_token),
                        x=float(obj.center.x),
                        y=float(obj.center.y),
                        heading=float(wrap_to_pi(obj.center.heading)),
                        vx=vx,
                        vy=vy,
                        width=float(obj.box.width),
                        length=float(obj.box.length),
                        category=cat,
                    )
                )
            else:
                static_obs.append(
                    ObstacleBox(
                        token=str(obj.track_token),
                        x=float(obj.center.x),
                        y=float(obj.center.y),
                        heading=float(wrap_to_pi(obj.center.heading)),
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
            if (
                lc_id in route_lane_ids
                and lc_id in lane_nodes
                and lane_nodes[lc_id].polygon is not None
            ):
                red_lights.append((lc_id, lane_nodes[lc_id].polygon))

        return SceneSnapshot(
            timestamp_s=float(ego_state.time_point.time_s),
            ego_base_state=base,
            ego_aux_state=aux,
            vehicle_params=veh_params,
            reference_lines=(),
            drivable_area_map=drivable_map,
            static_obstacles=tuple(static_obs),
            red_light_polygons=tuple(red_lights),
            dynamic_agents=tuple(dynamic_agents),
            lane_graph=lane_graph,
        )

    @staticmethod
    def to_global_poses(trajectory: TrajectoryBatch) -> F64Array:
        """Extract (T, 3) global [x, y, heading] array."""
        return trajectory.poses[0].copy()

    @staticmethod
    def to_interpolated_trajectory(trajectory: TrajectoryBatch, init_ego_state: Any) -> Any:
        """Convert TrajectoryBatch (N=1) directly to a NuPlan InterpolatedTrajectory."""
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.state_representation import (
            StateSE2,
            StateVector2D,
            TimePoint,
        )
        from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
            InterpolatedTrajectory,
        )

        states_arr = trajectory.base_states[0]
        dt_us = int(round(trajectory.dt * 1e6))
        t_cur = init_ego_state.time_point
        vp = init_ego_state.car_footprint.vehicle_parameters

        ego_states = []
        for row in states_arr:
            ego_states.append(
                EgoState.build_from_rear_axle(
                    rear_axle_pose=StateSE2(
                        float(row[BaseStateIndex.X]),
                        float(row[BaseStateIndex.Y]),
                        float(row[BaseStateIndex.HEADING]),
                    ),
                    rear_axle_velocity_2d=StateVector2D(float(row[BaseStateIndex.V]), 0.0),
                    rear_axle_acceleration_2d=StateVector2D(float(row[BaseStateIndex.A]), 0.0),
                    tire_steering_angle=float(row[BaseStateIndex.DELTA]),
                    time_point=t_cur,
                    vehicle_parameters=vp,
                )
            )
            t_cur = TimePoint(t_cur.time_us + dt_us)

        return InterpolatedTrajectory(ego_states)
