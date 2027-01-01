"""Simulator-agnostic environment and map data containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.types import BaseVehicleParams, F64Array

if TYPE_CHECKING:
    from ..prediction.types import AgentHistory
    from .esdf_map import ESDFMap
    from .occupancy_map import OccupancyMap


@dataclass(frozen=True)
class ObstacleBox:
    """Static or tracked oriented bounding box obstacle."""

    token: str
    x: float
    y: float
    heading: float
    width: float
    length: float
    category: str = "static"
    polygon: Any = None


@dataclass(frozen=True)
class LaneNode:
    """Simulator-independent lane graph edge/node."""

    lane_id: str
    roadblock_id: str
    centerline: F64Array             # (M, 2)
    speed_limit: float               # [m/s]
    outgoing_ids: tuple[str, ...] = ()
    left_width: float = 1.75
    right_width: float = 1.75
    polygon: Any = None

    @property
    def length(self) -> float:
        if len(self.centerline) < 2:
            return 0.0
        diffs = np.diff(self.centerline, axis=0)
        return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


@dataclass(frozen=True)
class LaneGraph:
    """Directed lane topology graph."""

    nodes: dict[str, LaneNode]
    route_roadblock_ids: tuple[str, ...] = ()

    def get(self, lane_id: str) -> LaneNode | None:
        return self.nodes.get(lane_id)

    @property
    def route_lane_ids(self) -> set[str]:
        if not self.route_roadblock_ids:
            return set(self.nodes.keys())
        rb_set = set(self.route_roadblock_ids)
        return {lid for lid, node in self.nodes.items() if node.roadblock_id in rb_set}


@dataclass(frozen=True)
class ReferenceLine:
    """Resampled geometric reference line with curvature, arc length, and corridor widths."""

    line_id: str
    xy: F64Array           # (M, 2)
    yaw: F64Array          # (M,)
    curvature: F64Array    # (M,)
    s: F64Array            # (M,)
    speed_limit: F64Array  # (M,)
    left_width: F64Array   # (M,)
    right_width: F64Array  # (M,)

    @property
    def length(self) -> float:
        return float(self.s[-1] - self.s[0]) if len(self.s) > 0 else 0.0


@dataclass(frozen=True)
class SceneSnapshot:
    """Immutable snapshot of a single planning cycle (validated at adapter boundary)."""

    timestamp_s: float
    ego_base_state: F64Array                     # (9,) BaseStateIndex
    ego_aux_state: F64Array                      # (D_aux,)
    vehicle_params: BaseVehicleParams
    reference_lines: tuple[ReferenceLine, ...]
    drivable_area_map: "OccupancyMap"
    static_obstacles: tuple[ObstacleBox, ...] = ()
    red_light_polygons: tuple[tuple[str, Any], ...] = ()
    dynamic_agents: tuple["AgentHistory", ...] = ()
    esdf_map: "ESDFMap | None" = None
    lane_graph: LaneGraph | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
