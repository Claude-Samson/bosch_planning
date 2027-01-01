"""Simulator-independent lane graph routing and multi-branch reference-line extraction.

Distilled from src/scenario_manager/route_manager.py with explicit cycle protection,
depth bounds, Dijkstra shortest-path lookup, and geometric deduplication.
"""

from __future__ import annotations

import heapq
from typing import Sequence

import numpy as np

from ..core.math_utils import (
    compute_arc_length,
    compute_path_curvature,
    compute_path_heading,
    wrap_to_pi,
)
from ..core.types import F64Array
from ..env.map_types import LaneGraph, LaneNode, ReferenceLine


def deduplicate_polyline(xy: F64Array, min_step: float = 0.1) -> F64Array:
    """Remove consecutive points closer than min_step [m]."""
    if len(xy) <= 1:
        return xy.copy()
    kept = [xy[0]]
    for pt in xy[1:]:
        if float(np.linalg.norm(pt - kept[-1])) >= min_step:
            kept.append(pt)
    if len(kept) == 1 and len(xy) > 1:
        kept.append(xy[-1])
    return np.asarray(kept, dtype=np.float64)


class RouteGraphExtractor:
    """Extracts candidate reference lines from a directed LaneGraph."""

    def __init__(
        self,
        max_length: float = 120.0,
        max_depth: int = 15,
        start_search_radius: float = 4.0,
        max_heading_diff: float = np.pi / 2.0,
        dedup_threshold: float = 0.5,
    ) -> None:
        self.max_length = max_length
        self.max_depth = max_depth
        self.start_search_radius = start_search_radius
        self.max_heading_diff = max_heading_diff
        self.dedup_threshold = dedup_threshold

    def get_candidate_starting_lanes(
        self,
        graph: LaneGraph,
        ego_xy: F64Array,
        ego_heading: float,
    ) -> list[LaneNode]:
        """Find on-route lanes within start_search_radius with aligned heading."""
        route_ids = graph.route_lane_ids
        candidates: list[tuple[float, LaneNode]] = []
        fallback: list[tuple[float, LaneNode]] = []

        for lid in route_ids:
            node = graph.get(lid)
            if node is None or len(node.centerline) < 2:
                continue
            dists = np.linalg.norm(node.centerline - ego_xy[None, :], axis=-1)
            min_idx = int(np.argmin(dists))
            min_dist = float(dists[min_idx])
            headings = compute_path_heading(node.centerline)
            angle_err = abs(float(wrap_to_pi(headings[min_idx] - ego_heading)))

            fallback.append((min_dist, node))
            if min_dist <= self.start_search_radius and angle_err < self.max_heading_diff:
                candidates.append((min_dist, node))

        if not candidates:
            if not fallback:
                return []
            fallback.sort(key=lambda item: item[0])
            return [fallback[0][1]]

        candidates.sort(key=lambda item: item[0])
        selected_nodes = [node for _, node in candidates]
        selected_ids = {node.lane_id for node in selected_nodes}

        # Prune lanes that are direct successors of another selected starting lane
        successor_ids: set[str] = set()
        for node in selected_nodes:
            for nxt in node.outgoing_ids:
                if nxt in selected_ids:
                    successor_ids.add(nxt)

        pruned = [node for node in selected_nodes if node.lane_id not in successor_ids]
        return pruned if pruned else selected_nodes

    def find_all_candidate_routes(
        self,
        graph: LaneGraph,
        start_lane: LaneNode,
        ego_xy: F64Array,
    ) -> list[list[LaneNode]]:
        """Cycle-safe, depth- and length-bounded DFS over on-route lane edges."""
        route_ids = graph.route_lane_ids
        routes: list[list[LaneNode]] = []

        # Offset initial length by progress already traversed on start_lane
        s_start = compute_arc_length(start_lane.centerline)
        dists = np.linalg.norm(start_lane.centerline - ego_xy[None, :], axis=-1)
        init_offset = -float(s_start[int(np.argmin(dists))])

        def dfs(cur: LaneNode, path: list[LaneNode], visited_ids: set[str], acc_len: float) -> None:
            next_path = path + [cur]
            next_visited = visited_ids | {cur.lane_id}
            new_len = acc_len + cur.length

            next_nodes = [
                graph.nodes[nid]
                for nid in cur.outgoing_ids
                if nid in route_ids and nid in graph.nodes and nid not in next_visited
            ]
            if not next_nodes or len(next_path) >= self.max_depth or new_len >= self.max_length:
                routes.append(next_path)
                return

            for nxt in next_nodes:
                dfs(nxt, next_path, next_visited, new_len)

        dfs(start_lane, [], set(), init_offset)
        return routes

    def dijkstra_route(
        self,
        graph: LaneGraph,
        start_lane_id: str,
        target_roadblock_id: str,
    ) -> list[LaneNode]:
        """Shortest-length lane sequence from start_lane_id to target_roadblock_id."""
        route_ids = graph.route_lane_ids
        if start_lane_id not in graph.nodes:
            return []

        pq: list[tuple[float, str, list[str]]] = [(0.0, start_lane_id, [start_lane_id])]
        best_cost: dict[str, float] = {start_lane_id: 0.0}

        while pq:
            cost, cur_id, path_ids = heapq.heappop(pq)
            if cost > best_cost.get(cur_id, np.inf):
                continue
            cur_node = graph.nodes[cur_id]
            if cur_node.roadblock_id == target_roadblock_id:
                return [graph.nodes[lid] for lid in path_ids]

            for nxt_id in cur_node.outgoing_ids:
                if nxt_id not in route_ids or nxt_id not in graph.nodes:
                    continue
                nxt_cost = cost + graph.nodes[nxt_id].length
                if nxt_cost < best_cost.get(nxt_id, np.inf):
                    best_cost[nxt_id] = nxt_cost
                    heapq.heappush(pq, (nxt_cost, nxt_id, path_ids + [nxt_id]))

        return [graph.nodes[start_lane_id]]

    def extract_reference_lines(
        self,
        graph: LaneGraph,
        ego_xy: F64Array,
        ego_heading: float,
    ) -> list[ReferenceLine]:
        """Build deduplicated, length-trimmed ReferenceLines ahead of ego."""
        ego_xy = np.asarray(ego_xy, dtype=np.float64)
        start_lanes = self.get_candidate_starting_lanes(graph, ego_xy, ego_heading)
        if not start_lanes:
            return []

        raw_lines: list[ReferenceLine] = []
        for start_lane in start_lanes:
            for lane_seq in self.find_all_candidate_routes(graph, start_lane, ego_xy):
                ref = self._lane_seq_to_reference_line(lane_seq, ego_xy)
                if ref is not None:
                    raw_lines.append(ref)

        if not raw_lines:
            return []

        max_len = max(line.length for line in raw_lines)
        min_acceptable = min(0.5 * self.max_length, 0.8 * max_len)
        filtered = [line for line in raw_lines if line.length >= min_acceptable]
        if not filtered:
            filtered = raw_lines

        return self._deduplicate_reference_lines(filtered)

    def _lane_seq_to_reference_line(
        self, lane_seq: Sequence[LaneNode], ego_xy: F64Array
    ) -> ReferenceLine | None:
        pts_list: list[F64Array] = []
        speed_list: list[F64Array] = []
        lw_list: list[F64Array] = []
        rw_list: list[F64Array] = []

        for lane in lane_seq:
            n = len(lane.centerline)
            if n == 0:
                continue
            pts_list.append(lane.centerline)
            speed_list.append(np.full(n, lane.speed_limit, dtype=np.float64))
            lw_list.append(np.full(n, lane.left_width, dtype=np.float64))
            rw_list.append(np.full(n, lane.right_width, dtype=np.float64))

        if not pts_list:
            return None

        raw_xy = np.concatenate(pts_list, axis=0)
        raw_speed = np.concatenate(speed_list, axis=0)
        raw_lw = np.concatenate(lw_list, axis=0)
        raw_rw = np.concatenate(rw_list, axis=0)

        # Deduplicate consecutive overlapping vertices across lane boundaries
        keep_idx = [0]
        for idx in range(1, len(raw_xy)):
            if float(np.linalg.norm(raw_xy[idx] - raw_xy[keep_idx[-1]])) >= 0.1:
                keep_idx.append(idx)
        if len(keep_idx) < 3:
            return None

        xy = raw_xy[keep_idx]
        speed = raw_speed[keep_idx]
        lw = raw_lw[keep_idx]
        rw = raw_rw[keep_idx]

        # Trim to start at point nearest ego and cap at max_length
        dists = np.linalg.norm(xy - ego_xy[None, :], axis=-1)
        start_idx = int(np.argmin(dists))
        xy = xy[start_idx:]
        speed = speed[start_idx:]
        lw = lw[start_idx:]
        rw = rw[start_idx:]
        if len(xy) < 3:
            return None

        s = compute_arc_length(xy)
        end_mask = s <= self.max_length
        if int(np.sum(end_mask)) >= 3:
            xy = xy[end_mask]
            s = s[end_mask]
            speed = speed[end_mask]
            lw = lw[end_mask]
            rw = rw[end_mask]

        yaw = compute_path_heading(xy)
        curv = compute_path_curvature(xy)
        line_id = "->".join(lane.lane_id for lane in lane_seq)
        return ReferenceLine(
            line_id=line_id,
            xy=xy,
            yaw=yaw,
            curvature=curv,
            s=s,
            speed_limit=speed,
            left_width=lw,
            right_width=rw,
        )

    def _deduplicate_reference_lines(
        self, lines: Sequence[ReferenceLine]
    ) -> list[ReferenceLine]:
        removed: set[int] = set()
        for i in range(len(lines)):
            if i in removed:
                continue
            for j in range(i + 1, len(lines)):
                if j in removed:
                    continue
                n = min(len(lines[i].xy), len(lines[j].xy))
                max_diff = float(np.max(np.linalg.norm(lines[i].xy[:n] - lines[j].xy[:n], axis=-1)))
                if max_diff < self.dedup_threshold:
                    removed.add(j)
        return [lines[i] for i in range(len(lines)) if i not in removed]
