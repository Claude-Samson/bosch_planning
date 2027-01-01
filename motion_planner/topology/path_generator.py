"""Bezier + CubicSpline candidate geometric path generation with upstream bug fixes.

Fixes verified upstream bugs in trajectory_tree_planner.py and trajectory_tree_planner_hydra.py:
1. Never overwrites the base reference polyline variable inside the target-anchor loop
   (trajectory_tree_planner.py:298).
2. Replaces float-keyed cost dict with deterministic tuple sorting (no silent ties overwrite).
3. Retains both current-lane and adjacent-lane candidate paths (fixes hydra:260 bug where
   `if selected == []:` dropped all adjacent lanes whenever ego was on a current lane).
4. Uses configurable vehicle width + margin instead of hardcoded Pacifica WIDTH.
"""

from __future__ import annotations

import bisect
import math
from typing import Sequence

import numpy as np
from shapely.geometry import LineString
from shapely.geometry.base import CAP_STYLE

from ..core.math_utils import compute_arc_length, compute_path_curvature
from ..core.types import F64Array
from ..env.map_types import ObstacleBox, ReferenceLine


def calc_4points_bezier_path(
    sx: float,
    sy: float,
    syaw: float,
    ex: float,
    ey: float,
    eyaw: float,
    offset: float = 3.0,
    n_points: int = 40,
) -> tuple[F64Array, F64Array]:
    """Generate a C1-continuous 4-point cubic Bezier curve connecting start/end SE(2) poses."""
    dist = math.hypot(sx - ex, sy - ey) / max(offset, 1e-3)
    ctrl = np.array(
        [
            [sx, sy],
            [sx + dist * math.cos(syaw), sy + dist * math.sin(syaw)],
            [ex - dist * math.cos(eyaw), ey - dist * math.sin(eyaw)],
            [ex, ey],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, max(int(n_points), 2))
    omt = 1.0 - t
    basis = np.stack(
        [omt**3, 3.0 * omt**2 * t, 3.0 * omt * t**2, t**3],
        axis=-1,
    )
    path = basis @ ctrl
    return path, ctrl


class CubicSpline1D:
    """Natural 1D cubic spline interpolator."""

    def __init__(self, x: Sequence[float] | F64Array, y: Sequence[float] | F64Array) -> None:
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        h = np.diff(self.x)
        if np.any(h <= 0.0):
            raise ValueError("Spline x coordinates must be strictly increasing")
        self.nx = len(self.x)
        self.a = self.y.copy()

        mat_a = np.zeros((self.nx, self.nx), dtype=np.float64)
        mat_a[0, 0] = 1.0
        mat_a[-1, -1] = 1.0
        for i in range(1, self.nx - 1):
            mat_a[i, i - 1] = h[i - 1]
            mat_a[i, i] = 2.0 * (h[i - 1] + h[i])
            mat_a[i, i + 1] = h[i]

        vec_b = np.zeros(self.nx, dtype=np.float64)
        for i in range(self.nx - 2):
            vec_b[i + 1] = (
                3.0 * (self.a[i + 2] - self.a[i + 1]) / h[i + 1]
                - 3.0 * (self.a[i + 1] - self.a[i]) / h[i]
            )

        self.c = np.linalg.solve(mat_a, vec_b)
        self.d = (self.c[1:] - self.c[:-1]) / (3.0 * h)
        self.b = (self.a[1:] - self.a[:-1]) / h - h / 3.0 * (2.0 * self.c[:-1] + self.c[1:])

    def _seg_index(self, x: float) -> int:
        idx = bisect.bisect(self.x, x) - 1
        return min(max(idx, 0), self.nx - 2)

    def calc_position(self, x: float) -> float:
        i = self._seg_index(x)
        dx = x - self.x[i]
        return float(self.a[i] + self.b[i] * dx + self.c[i] * dx**2 + self.d[i] * dx**3)

    def calc_first_derivative(self, x: float) -> float:
        i = self._seg_index(x)
        dx = x - self.x[i]
        return float(self.b[i] + 2.0 * self.c[i] * dx + 3.0 * self.d[i] * dx**2)

    def calc_second_derivative(self, x: float) -> float:
        i = self._seg_index(x)
        dx = x - self.x[i]
        return float(2.0 * self.c[i] + 6.0 * self.d[i] * dx)


class CubicSpline2D:
    """2D arc-length parameterized natural cubic spline."""

    def __init__(self, x: Sequence[float] | F64Array, y: Sequence[float] | F64Array) -> None:
        xy = np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
        # Filter near-duplicate control points so arc length is strictly increasing
        kept = [xy[0]]
        for pt in xy[1:]:
            if float(np.linalg.norm(pt - kept[-1])) > 1e-3:
                kept.append(pt)
        xy = np.asarray(kept, dtype=np.float64)
        if len(xy) < 2:
            raise ValueError("CubicSpline2D requires at least 2 distinct points")
        self.s = compute_arc_length(xy)
        self.sx = CubicSpline1D(self.s, xy[:, 0])
        self.sy = CubicSpline1D(self.s, xy[:, 1])

    def calc_position(self, s: float) -> tuple[float, float]:
        return self.sx.calc_position(s), self.sy.calc_position(s)

    def calc_yaw(self, s: float) -> float:
        return math.atan2(self.sy.calc_first_derivative(s), self.sx.calc_first_derivative(s))

    def calc_curvature(self, s: float) -> float:
        dx = self.sx.calc_first_derivative(s)
        ddx = self.sx.calc_second_derivative(s)
        dy = self.sy.calc_first_derivative(s)
        ddy = self.sy.calc_second_derivative(s)
        denom = (dx * dx + dy * dy) ** 1.5
        return float((ddy * dx - ddx * dy) / max(denom, 1e-9))


def calc_spline_course(
    x: Sequence[float] | F64Array,
    y: Sequence[float] | F64Array,
    ds: float = 0.1,
) -> tuple[F64Array, F64Array, F64Array, F64Array, F64Array]:
    """Resample 2D waypoints via CubicSpline2D at uniform arc-length step ds."""
    sp = CubicSpline2D(x, y)
    s_grid = np.arange(0.0, sp.s[-1], ds, dtype=np.float64)
    if len(s_grid) == 0 or sp.s[-1] - s_grid[-1] > 1e-3:
        s_grid = np.append(s_grid, sp.s[-1])

    rx = np.empty_like(s_grid)
    ry = np.empty_like(s_grid)
    ryaw = np.empty_like(s_grid)
    rk = np.empty_like(s_grid)
    for idx, s_val in enumerate(s_grid):
        rx[idx], ry[idx] = sp.calc_position(float(s_val))
        ryaw[idx] = sp.calc_yaw(float(s_val))
        rk[idx] = sp.calc_curvature(float(s_val))
    return rx, ry, ryaw, rk, s_grid


class PathGenerator:
    """Generates smooth, vehicle-width-aware candidate ReferenceLines from lane centerlines."""

    def __init__(
        self,
        anchor_distances: Sequence[float] = (10.0, 15.0, 20.0, 30.0),
        ds: float = 0.1,
        max_path_len: float = 120.0,
        current_lane_dist_th: float = 0.5,
        max_candidates: int = 3,
        max_current_lane: int = 1,
        bezier_offset: float = 3.0,
        subsample_stride_m: float = 2.0,
    ) -> None:
        self.anchor_distances = tuple(anchor_distances)
        self.ds = ds
        self.max_path_len = max_path_len
        self.current_lane_dist_th = current_lane_dist_th
        self.max_candidates = max_candidates
        self.max_current_lane = max_current_lane
        self.bezier_offset = bezier_offset
        self.subsample_stride_m = subsample_stride_m

    def generate_candidates(
        self,
        ego_x: float,
        ego_y: float,
        ego_heading: float,
        reference_lines: Sequence[ReferenceLine],
        static_obstacles: Sequence[ObstacleBox] = (),
        vehicle_width: float = 2.5,
        ego_speed: float = 0.0,
    ) -> list[ReferenceLine]:
        """Connect ego pose to each reference line via Bezier + CubicSpline and rank top-K."""
        if not reference_lines:
            return []

        # Combine base geometric anchors with speed-adaptive lane-change lookahead distances
        # so higher speeds (urban 12 m/s -> highway 22+ m/s) always get low-curvature merges.
        anchor_set = set(float(d) for d in self.anchor_distances)
        if ego_speed > 5.0:
            for horizon_s in (2.5, 3.5, 4.5):
                anchor_set.add(round(float(ego_speed * horizon_s), 1))
        effective_anchors = sorted(anchor_set)
        lookahead_obs_m = max(40.0, float(ego_speed) * 4.0)

        ego_xy = np.array([ego_x, ego_y], dtype=np.float64)
        scored: list[tuple[float, float, int, F64Array, ReferenceLine]] = []
        seq_id = 0

        for ref in reference_lines:
            if len(ref.xy) < 2:
                continue
            dists = np.linalg.norm(ref.xy - ego_xy[None, :], axis=-1)
            nearest_idx = int(np.argmin(dists))
            lateral_dist = float(dists[nearest_idx])
            s0 = float(ref.s[nearest_idx])

            valid_anchors = [d for d in effective_anchors if s0 + d < float(ref.s[-1]) - 0.5]
            if not valid_anchors:
                valid_anchors = [max(float(ref.s[-1]) - s0, 1.0)]

            # Keep base reference arrays strictly immutable across anchor iterations
            base_xy = ref.xy
            base_yaw = ref.yaw
            base_s = ref.s

            for anchor_dist in valid_anchors:
                target_s = min(s0 + anchor_dist, float(base_s[-1]))
                target_idx = int(np.searchsorted(base_s, target_s))
                target_idx = min(max(target_idx, nearest_idx + 1), len(base_xy) - 1)
                tx, ty = float(base_xy[target_idx, 0]), float(base_xy[target_idx, 1])
                tyaw = float(base_yaw[target_idx])

                n_bez = max(int(round(anchor_dist / 0.5)), 8)
                first_stage, _ = calc_4points_bezier_path(
                    ego_x,
                    ego_y,
                    ego_heading,
                    tx,
                    ty,
                    tyaw,
                    offset=self.bezier_offset,
                    n_points=n_bez,
                )
                tail = base_xy[target_idx + 1 :]
                stitched = (
                    np.concatenate([first_stage, tail], axis=0)
                    if len(tail) > 0
                    else first_stage
                )
                cost = self._calculate_cost(
                    stitched, lateral_dist, static_obstacles, vehicle_width, lookahead_obs_m
                )
                scored.append((cost, lateral_dist, seq_id, stitched, ref))
                seq_id += 1

        if not scored:
            return []

        current_lane = [item for item in scored if item[1] < self.current_lane_dist_th]
        adjacent_lanes = [item for item in scored if item[1] >= self.current_lane_dist_th]
        current_lane.sort(key=lambda x: (x[0], x[2]))
        adjacent_lanes.sort(key=lambda x: (x[0], x[2]))

        # Fixed selection logic: keep up to max_current_lane from current lane AND fill
        # remaining slots from adjacent lanes (or vice versa if adjacent is empty).
        selected: list[tuple[float, float, int, F64Array, ReferenceLine]] = []
        selected.extend(current_lane[: self.max_current_lane])
        remaining = self.max_candidates - len(selected)
        if remaining > 0:
            selected.extend(adjacent_lanes[:remaining])
        if len(selected) < self.max_candidates:
            extra = current_lane[self.max_current_lane : self.max_current_lane + (self.max_candidates - len(selected))]
            selected.extend(extra)

        candidates: list[ReferenceLine] = []
        for idx, (_, _, _, stitched_xy, src_ref) in enumerate(selected):
            smoothed = self._smooth_and_resample(stitched_xy, src_ref, idx)
            if smoothed is not None:
                candidates.append(smoothed)
        return candidates

    def _calculate_cost(
        self,
        path_xy: F64Array,
        lateral_dist: float,
        static_obstacles: Sequence[ObstacleBox],
        vehicle_width: float,
        lookahead_m: float = 40.0,
    ) -> float:
        s = compute_arc_length(path_xy)
        near_mask = s <= lookahead_m
        near_xy = path_xy[near_mask] if int(np.sum(near_mask)) >= 3 else path_xy

        max_curv = float(np.max(np.abs(compute_path_curvature(near_xy)))) if len(near_xy) >= 3 else 0.0
        obs_hit = self._check_obstacles(near_xy, static_obstacles, vehicle_width)
        return 10.0 * obs_hit + 1.0 * lateral_dist + 0.1 * max_curv

    @staticmethod
    def _check_obstacles(
        path_xy: F64Array,
        static_obstacles: Sequence[ObstacleBox],
        vehicle_width: float,
    ) -> float:
        if not static_obstacles or len(path_xy) < 2:
            return 0.0
        expanded = LineString(path_xy).buffer(vehicle_width * 0.5, cap_style=CAP_STYLE.square)
        for obs in static_obstacles:
            poly = obs.polygon
            if poly is not None and expanded.intersects(poly):
                return 1.0
        return 0.0

    def _smooth_and_resample(
        self, path_xy: F64Array, src_ref: ReferenceLine, candidate_idx: int
    ) -> ReferenceLine | None:
        s_raw = compute_arc_length(path_xy)
        if len(s_raw) < 2 or s_raw[-1] < 0.5:
            return None

        # Subsample control knots by arc length for smooth spline fitting
        knot_s = np.arange(0.0, s_raw[-1], self.subsample_stride_m, dtype=np.float64)
        if len(knot_s) < 2 or s_raw[-1] - knot_s[-1] > 0.5:
            knot_s = np.append(knot_s, s_raw[-1])
        knot_x = np.interp(knot_s, s_raw, path_xy[:, 0])
        knot_y = np.interp(knot_s, s_raw, path_xy[:, 1])

        rx, ry, ryaw, rk, s_grid = calc_spline_course(knot_x, knot_y, ds=self.ds)
        keep = s_grid <= self.max_path_len
        if int(np.sum(keep)) >= 2:
            rx, ry, ryaw, rk, s_grid = rx[keep], ry[keep], ryaw[keep], rk[keep], s_grid[keep]

        # Interpolate corridor speed limit and widths from source reference line
        src_s_clamped = np.clip(s_grid, src_ref.s[0], src_ref.s[-1])
        speed_limit = np.interp(src_s_clamped, src_ref.s, src_ref.speed_limit)
        left_w = np.interp(src_s_clamped, src_ref.s, src_ref.left_width)
        right_w = np.interp(src_s_clamped, src_ref.s, src_ref.right_width)

        return ReferenceLine(
            line_id=f"{src_ref.line_id}#cand{candidate_idx}",
            xy=np.column_stack([rx, ry]),
            yaw=ryaw,
            curvature=rk,
            s=s_grid,
            speed_limit=speed_limit,
            left_width=left_w,
            right_width=right_w,
        )
