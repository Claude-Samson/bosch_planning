"""SANDO-inspired 2D Time-Layered Road Safety Corridor Builder.

Implements the exact geometric corridor primitives inspired by `sando_core/road_corridor_2d`:
1. `HalfspacePolytope2D`: 2D convex polytope A x <= b (unit normals) with deterministic
   exact 2D Seidel LP feasibility (`is_non_empty`) and exact Heading-Interval Minkowski
   Erosion (`erode_by_footprint`).
2. `RoadCorridorBuilder2D`: for each trajectory segment [t_i, t_{i+1}], constructs a
   raw free-space halfspace polytope separating the seed segment from road curbs
   (`ReferenceLine.left_width/right_width`), static obstacle OBBs, and dynamic
   reachable-set OBBs, then erodes it into the reference-point configuration space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.math_utils import oriented_box_corners, wrap_to_pi
from ..core.types import ArticulatedParams, BaseVehicleParams, F64Array, SingleBodyParams
from ..env.map_types import ReferenceLine, SceneSnapshot
from ..prediction.types import MultiModalPredictions

_ZERO_EPS = 1e-12
_GEOM_EPS = 1e-9
_LP_BOX_BOUND = 1e6


def _closest_point_on_segment(p: F64Array, s0: F64Array, s1: F64Array) -> F64Array:
    d = s1 - s0
    len2 = float(np.dot(d, d))
    if len2 <= 1e-24:
        return s0.copy()
    t = float(np.clip(np.dot(p - s0, d) / len2, 0.0, 1.0))
    return s0 + t * d


def _cross2d(u: F64Array, v: F64Array) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _segments_intersect(a0: F64Array, a1: F64Array, b0: F64Array, b1: F64Array) -> bool:
    def _orient(p: F64Array, q: F64Array, r: F64Array) -> float:
        return _cross2d(q - p, r - p)

    def _on_seg(p: F64Array, q: F64Array, r: F64Array) -> bool:
        return (
            min(p[0], r[0]) - _GEOM_EPS <= q[0] <= max(p[0], r[0]) + _GEOM_EPS
            and min(p[1], r[1]) - _GEOM_EPS <= q[1] <= max(p[1], r[1]) + _GEOM_EPS
        )

    o1 = _orient(a0, a1, b0)
    o2 = _orient(a0, a1, b1)
    o3 = _orient(b0, b1, a0)
    o4 = _orient(b0, b1, a1)
    if (o1 * o2 < -_GEOM_EPS) and (o3 * o4 < -_GEOM_EPS):
        return True
    if abs(o1) <= _GEOM_EPS and _on_seg(a0, b0, a1):
        return True
    if abs(o2) <= _GEOM_EPS and _on_seg(a0, b1, a1):
        return True
    if abs(o3) <= _GEOM_EPS and _on_seg(b0, a0, b1):
        return True
    if abs(o4) <= _GEOM_EPS and _on_seg(b0, a1, b1):
        return True
    return False


def _closest_segment_to_segment(
    a0: F64Array, a1: F64Array, b0: F64Array, b1: F64Array
) -> tuple[float, F64Array, F64Array]:
    if _segments_intersect(a0, a1, b0, b1):
        mid = 0.5 * (a0 + a1)
        return 0.0, mid, mid

    candidates = [
        (a0, _closest_point_on_segment(a0, b0, b1)),
        (a1, _closest_point_on_segment(a1, b0, b1)),
        (_closest_point_on_segment(b0, a0, a1), b0),
        (_closest_point_on_segment(b1, a0, a1), b1),
    ]
    best_d = float("inf")
    best_pa, best_pb = a0, b0
    for pa, pb in candidates:
        d = float(np.linalg.norm(pb - pa))
        if d < best_d:
            best_d, best_pa, best_pb = d, pa, pb
    return best_d, best_pa, best_pb


def _point_in_convex_polygon(p: F64Array, verts: F64Array) -> bool:
    """Check if point p lies inside/on a convex polygon (either CW or CCW vertex order)."""
    n = len(verts)
    pos = False
    neg = False
    for i in range(n):
        e = verts[(i + 1) % n] - verts[i]
        c = _cross2d(e, p - verts[i])
        if c > _GEOM_EPS:
            pos = True
        elif c < -_GEOM_EPS:
            neg = True
        if pos and neg:
            return False
    return True


def _closest_segment_to_polygon(
    s0: F64Array, s1: F64Array, verts: F64Array
) -> tuple[float, F64Array, F64Array]:
    if _point_in_convex_polygon(s0, verts):
        return 0.0, s0.copy(), s0.copy()
    if _point_in_convex_polygon(s1, verts):
        return 0.0, s1.copy(), s1.copy()

    best_d = float("inf")
    best_ps, best_pq = s0.copy(), verts[0].copy()
    n = len(verts)
    for i in range(n):
        d, ps, pq = _closest_segment_to_segment(s0, s1, verts[i], verts[(i + 1) % n])
        if d < best_d:
            best_d, best_ps, best_pq = d, ps, pq
            if best_d <= _GEOM_EPS:
                return 0.0, best_ps, best_pq
    return best_d, best_ps, best_pq


def _solve_low_dim_lp_2d(
    a_rows: list[tuple[float, float]],
    b_vals: list[float],
    obj: tuple[float, float] = (0.0, 0.0),
    box_bound: float = _LP_BOX_BOUND,
    tol: float = 1e-8,
) -> tuple[bool, F64Array]:
    """Deterministic exact 2D Seidel LP matching sando_core::solveLowDimLP2D."""
    def _solve_1d(
        a1: list[float], b1: list[float], c1: float
    ) -> tuple[bool, float]:
        lo, hi = -box_bound, box_bound
        for ai, bi in zip(a1, b1):
            if abs(ai) <= _ZERO_EPS:
                if bi < -tol:
                    return False, 0.0
                continue
            if ai > 0.0:
                hi = min(hi, bi / ai)
            else:
                lo = max(lo, bi / ai)
        if lo > hi + tol:
            return False, 0.0
        if lo > hi:
            val = 0.5 * (lo + hi)
        else:
            val = lo if c1 >= 0.0 else hi
        return bool(np.isfinite(val)), float(val)

    x = [
        -box_bound if obj[0] >= 0.0 else box_bound,
        -box_bound if obj[1] >= 0.0 else box_bound,
    ]
    for i, ((a0, a1), bi) in enumerate(zip(a_rows, b_vals)):
        if a0 * x[0] + a1 * x[1] <= bi + tol:
            continue
        pivot = 0 if abs(a0) >= abs(a1) else 1
        other = 1 - pivot
        ak = a0 if pivot == 0 else a1
        ao = a1 if pivot == 0 else a0
        if abs(ak) <= _ZERO_EPS:
            if bi < -tol:
                return False, np.zeros(2, dtype=np.float64)
            continue

        alpha0 = bi / ak
        alpha1 = ao / ak
        obj_sub = obj[other] - obj[pivot] * alpha1

        a_sub: list[float] = []
        b_sub: list[float] = []
        for p in range(i):
            ap_piv = a_rows[p][pivot]
            ap_oth = a_rows[p][other]
            a_sub.append(ap_oth - ap_piv * alpha1)
            b_sub.append(b_vals[p] - ap_piv * alpha0)
        # Box bounds on x_pivot = alpha0 - alpha1 * y
        a_sub.extend([-alpha1, alpha1])
        b_sub.extend([box_bound - alpha0, box_bound + alpha0])

        ok, y_val = _solve_1d(a_sub, b_sub, obj_sub)
        if not ok:
            return False, np.zeros(2, dtype=np.float64)
        x[other] = y_val
        x[pivot] = alpha0 - alpha1 * y_val

    for (a0, a1), bi in zip(a_rows, b_vals):
        lhs = a0 * x[0] + a1 * x[1]
        if not np.isfinite(lhs) or lhs > bi + 10.0 * tol:
            return False, np.zeros(2, dtype=np.float64)
    return True, np.array(x, dtype=np.float64)


def exact_heading_interval_support_max(
    footprint_local: F64Array,
    unit_normal: F64Array,
    heading_min_rad: float,
    heading_max_rad: float,
) -> float:
    """Exact SANDO Heading-Interval Minkowski Support Lemma.

    Computes sup_{psi in [heading_min, heading_max]} max_k (unit_normal^T R(psi) v_k)
    analytically over polar vertex coordinates (rho_k, phi_k).
    """
    delta = 0.5 * (heading_max_rad - heading_min_rad)
    psi0 = 0.5 * (heading_min_rad + heading_max_rad)
    theta_n = float(np.arctan2(unit_normal[1], unit_normal[0]))

    max_sup = -float("inf")
    for v in footprint_local:
        rho = float(np.hypot(v[0], v[1]))
        if rho <= 1e-15:
            max_sup = max(max_sup, 0.0)
            continue
        if delta >= np.pi - 1e-12:
            max_sup = max(max_sup, rho)
            continue
        phi = float(np.arctan2(v[1], v[0]))
        alpha0 = float(wrap_to_pi(psi0 + phi - theta_n))
        if abs(alpha0) <= delta:
            val = rho
        else:
            val = rho * max(float(np.cos(alpha0 - delta)), float(np.cos(alpha0 + delta)))
        max_sup = max(max_sup, val)
    return max_sup


@dataclass(frozen=True)
class HalfspacePolytope2D:
    """2D convex halfspace polytope {x in R^2 : A @ x <= b} with unit-norm rows."""

    A: F64Array              # (H, 2) unit outward normals
    b: F64Array              # (H,) offsets
    interior_seed: F64Array  # (2,) reference seed point

    @property
    def num_planes(self) -> int:
        return int(self.A.shape[0])

    def is_valid(self) -> bool:
        return (
            self.A.ndim == 2
            and self.A.shape[1] == 2
            and self.b.ndim == 1
            and self.A.shape[0] == self.b.shape[0]
            and self.A.shape[0] > 0
            and bool(np.all(np.isfinite(self.A)))
            and bool(np.all(np.isfinite(self.b)))
        )

    def contains(self, points: F64Array, tol: float = 1e-7) -> np.ndarray:
        """Check A @ p <= b + tol for points of shape (..., 2)."""
        # (..., 2) @ (2, H) -> (..., H)
        margins = np.matmul(points, self.A.T) - self.b
        return np.all(margins <= tol, axis=-1)

    def max_violation(self, points: F64Array) -> F64Array:
        """Return max_j max(0, a_j^T p - b_j) for points (..., 2)."""
        margins = np.matmul(points, self.A.T) - self.b
        return np.maximum(np.max(margins, axis=-1), 0.0)

    def find_feasible_point(self, tol: float = 1e-7) -> F64Array | None:
        """Return a deterministic feasible point x with A @ x <= b, or None if empty."""
        if not self.is_valid():
            return None
        a_rows = [(float(row[0]), float(row[1])) for row in self.A]
        b_vals = [float(val) for val in self.b]
        ok, x = _solve_low_dim_lp_2d(a_rows, b_vals, tol=tol)
        return x if ok else None

    def is_non_empty(self, tol: float = 1e-7) -> bool:
        return self.find_feasible_point(tol=tol) is not None

    def erode_by_footprint(
        self,
        footprint_local: F64Array,
        heading_min_rad: float,
        heading_max_rad: float,
    ) -> "HalfspacePolytope2D":
        """Erode each halfspace by the exact heading-interval support of footprint_local."""
        b_eroded = self.b.copy()
        for j in range(self.num_planes):
            sup = exact_heading_interval_support_max(
                footprint_local, self.A[j], heading_min_rad, heading_max_rad
            )
            b_eroded[j] -= sup
        return HalfspacePolytope2D(
            A=self.A.copy(),
            b=b_eroded,
            interior_seed=self.interior_seed.copy(),
        )


@dataclass(frozen=True)
class TimeLayeredCorridor2D:
    """Segment-wise 2D spatiotemporal safety corridor supporting K >= 1 rigid bodies.

    - `raw_polytopes` / `ego_ref_polytopes` / `segment_feasibility` / `heading_intervals`
      correspond to Body 0 (base body / tractor) for backward compatibility.
    - `body_raw_polytopes[k][seg]`, `body_ref_polytopes[k][seg]`, `body_feasibility[k][seg]`,
      and `body_heading_intervals[k][seg]` hold the per-body corridors for all k in 0..K-1.
    """

    raw_polytopes: tuple[HalfspacePolytope2D, ...]
    ego_ref_polytopes: tuple[HalfspacePolytope2D, ...]
    segment_feasibility: tuple[bool, ...]
    heading_intervals: tuple[tuple[float, float], ...]
    body_raw_polytopes: tuple[tuple[HalfspacePolytope2D, ...], ...] = ()
    body_ref_polytopes: tuple[tuple[HalfspacePolytope2D, ...], ...] = ()
    body_feasibility: tuple[tuple[bool, ...], ...] = ()
    body_heading_intervals: tuple[tuple[tuple[float, float], ...], ...] = ()

    @property
    def num_bodies(self) -> int:
        return len(self.body_ref_polytopes) if self.body_ref_polytopes else 1

    @property
    def num_segments(self) -> int:
        return len(self.ego_ref_polytopes)


@dataclass(frozen=True)
class RoadCorridorConfig2D:
    local_lon_margin_m: float = 8.0
    local_lat_margin_m: float = 8.0
    safety_margin_m: float = 0.05
    heading_tol_rad: float = 0.15
    hard_mode_prob: float = 0.35
    curb_sample_stride_m: float = 4.0


def build_local_body_footprints(
    params: BaseVehicleParams, include_margin: bool = True
) -> tuple[F64Array, ...]:
    """Return tuple of K local rigid-body footprints (4, 2) around each body's reference axle.

    - SingleBodyParams (K=1): (car footprint around rear axle,)
    - ArticulatedParams (K=2): (tractor footprint around tractor rear axle,
                                trailer footprint around trailer axle)
    """
    m_lon = params.safety_margin_lon if include_margin else 0.0
    m_lat = params.safety_margin_lat if include_margin else 0.0

    if isinstance(params, ArticulatedParams):
        t_front = params.tractor_wheelbase + params.tractor_front_overhang + m_lon
        t_rear = params.tractor_rear_overhang + m_lon
        t_hw = 0.5 * params.tractor_width + m_lat
        tractor_fp = np.array(
            [
                [t_front, t_hw],
                [-t_rear, t_hw],
                [-t_rear, -t_hw],
                [t_front, -t_hw],
            ],
            dtype=np.float64,
        )

        tr_front = params.trailer_wheelbase + params.trailer_front_overhang + m_lon
        tr_rear = params.trailer_rear_overhang + m_lon
        tr_hw = 0.5 * params.trailer_width + m_lat
        trailer_fp = np.array(
            [
                [tr_front, tr_hw],
                [-tr_rear, tr_hw],
                [-tr_rear, -tr_hw],
                [tr_front, -tr_hw],
            ],
            dtype=np.float64,
        )
        return (tractor_fp, trailer_fp)

    if isinstance(params, SingleBodyParams):
        front = params.wheelbase + params.front_overhang + m_lon
        rear = params.rear_overhang + m_lon
        half_w = 0.5 * params.width + m_lat
    else:
        front = 3.5 + m_lon
        rear = 1.0 + m_lon
        half_w = 1.25 + m_lat

    body0 = np.array(
        [
            [front, half_w],
            [-rear, half_w],
            [-rear, -half_w],
            [front, -half_w],
        ],
        dtype=np.float64,
    )
    return (body0,)


def build_local_vehicle_footprint(
    params: BaseVehicleParams, include_margin: bool = True
) -> F64Array:
    """Return local Body-0 footprint corners (4, 2) around base reference point (rear axle)."""
    return build_local_body_footprints(params, include_margin=include_margin)[0]


class RoadCorridorBuilder2D:
    """Builds SANDO-style time-layered 2D halfspace safety corridors per MINCO segment."""

    def __init__(self, config: RoadCorridorConfig2D | None = None) -> None:
        self.config = config or RoadCorridorConfig2D()

    def build(
        self,
        seed_xy: F64Array,
        seed_yaw: F64Array,
        knot_indices: Sequence[int],
        corridor_ref: ReferenceLine,
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
        footprint_local: F64Array | None = None,
        extra_body_seeds: Sequence[tuple[F64Array, F64Array, F64Array]] = (),
    ) -> TimeLayeredCorridor2D:
        """Build segment-wise raw and footprint-eroded halfspace polytopes for K >= 1 bodies.

        Args:
            seed_xy: (T, 2) Body-0 seed reference-point trajectory.
            seed_yaw: (T,) Body-0 seed headings.
            extra_body_seeds: Optional sequence of `(body_xy (T,2), body_yaw (T,), body_footprint (4,2))`
                for bodies k = 1 .. K-1 (e.g., semi-trailer axle trajectory & trailer footprint).
        """
        cfg = self.config
        footprint0 = (
            footprint_local
            if footprint_local is not None
            else build_local_vehicle_footprint(scene.vehicle_params, include_margin=True)
        )

        # Extract road curb segments from ReferenceLine left/right corridor boundaries
        curb_edges = self._extract_curb_edges(corridor_ref, scene)

        # Precompute static obstacle OBB vertices
        static_polys: list[tuple[int, F64Array]] = []
        for idx, obs in enumerate(scene.static_obstacles):
            verts = oriented_box_corners(
                np.array([obs.x, obs.y], dtype=np.float64),
                np.array(obs.heading, dtype=np.float64),
                obs.width,
                obs.length,
            )
            static_polys.append((idx, verts))

        num_segments = len(knot_indices) - 1
        # Pre-collect dynamic polygons once per segment time window [t0, t1]
        window_obs: list[list[tuple[int, F64Array]]] = []
        for seg_i in range(num_segments):
            t0 = int(knot_indices[seg_i])
            t1 = int(knot_indices[seg_i + 1])
            dyn_polys = self._collect_dynamic_polygons_for_window(
                predictions, t0, t1, id_offset=len(static_polys)
            )
            window_obs.append(static_polys + dyn_polys)

        all_bodies: list[tuple[F64Array, F64Array, F64Array]] = [
            (seed_xy, seed_yaw, footprint0),
            *extra_body_seeds,
        ]

        body_raw_all: list[tuple[HalfspacePolytope2D, ...]] = []
        body_eroded_all: list[tuple[HalfspacePolytope2D, ...]] = []
        body_feas_all: list[tuple[bool, ...]] = []
        body_h_all: list[tuple[tuple[float, float], ...]] = []

        for b_xy, b_yaw, b_fp in all_bodies:
            # Ensure local bounding window accommodates long bodies (e.g. semi-trailer front reach)
            body_reach = float(np.max(np.linalg.norm(b_fp, axis=-1)))
            body_cfg = (
                RoadCorridorConfig2D(
                    local_lon_margin_m=max(cfg.local_lon_margin_m, body_reach + 3.0),
                    local_lat_margin_m=max(cfg.local_lat_margin_m, body_reach * 0.5 + 3.0),
                    safety_margin_m=cfg.safety_margin_m,
                    heading_tol_rad=cfg.heading_tol_rad,
                    hard_mode_prob=cfg.hard_mode_prob,
                    curb_sample_stride_m=cfg.curb_sample_stride_m,
                )
                if body_reach + 3.0 > cfg.local_lon_margin_m
                else cfg
            )

            raw_list: list[HalfspacePolytope2D] = []
            eroded_list: list[HalfspacePolytope2D] = []
            feas_list: list[bool] = []
            h_intervals: list[tuple[float, float]] = []

            for seg_i in range(num_segments):
                t0 = int(knot_indices[seg_i])
                t1 = int(knot_indices[seg_i + 1])
                raw_poly = self._build_segment_raw_polytope(
                    b_xy[t0], b_xy[t1], curb_edges, window_obs[seg_i], body_cfg
                )
                seg_yaws = np.unwrap(b_yaw[t0 : t1 + 1])
                h_min = float(np.min(seg_yaws)) - cfg.heading_tol_rad
                h_max = float(np.max(seg_yaws)) + cfg.heading_tol_rad
                h_intervals.append((h_min, h_max))

                eroded_poly = raw_poly.erode_by_footprint(b_fp, h_min, h_max)
                feasible = eroded_poly.is_non_empty()

                raw_list.append(raw_poly)
                eroded_list.append(eroded_poly)
                feas_list.append(feasible)

            body_raw_all.append(tuple(raw_list))
            body_eroded_all.append(tuple(eroded_list))
            body_feas_all.append(tuple(feas_list))
            body_h_all.append(tuple(h_intervals))

        return TimeLayeredCorridor2D(
            raw_polytopes=body_raw_all[0],
            ego_ref_polytopes=body_eroded_all[0],
            segment_feasibility=body_feas_all[0],
            heading_intervals=body_h_all[0],
            body_raw_polytopes=tuple(body_raw_all),
            body_ref_polytopes=tuple(body_eroded_all),
            body_feasibility=tuple(body_feas_all),
            body_heading_intervals=tuple(body_h_all),
        )

    def _extract_curb_edges(
        self, corridor_ref: ReferenceLine, scene: SceneSnapshot
    ) -> list[tuple[F64Array, F64Array]]:
        """Extract road outer left/right boundary edges around the drivable road envelope."""
        if len(corridor_ref.xy) < 2:
            return []

        # Compute outer lateral bounds across all reference lines in the scene if multiple lanes exist
        # so lane-change segments don't get clipped by an inner lane divider!
        s = corridor_ref.s
        stride = max(self.config.curb_sample_stride_m, 1.0)
        sample_s = np.arange(float(s[0]), float(s[-1]), stride, dtype=np.float64)
        if len(sample_s) < 2 or float(s[-1]) - float(sample_s[-1]) > 0.5:
            sample_s = np.append(sample_s, float(s[-1]))

        yaw_unw = np.unwrap(corridor_ref.yaw)
        cx = np.interp(sample_s, s, corridor_ref.xy[:, 0])
        cy = np.interp(sample_s, s, corridor_ref.xy[:, 1])
        cyaw = wrap_to_pi(np.interp(sample_s, s, yaw_unw))
        lw = np.interp(sample_s, s, corridor_ref.left_width)
        rw = np.interp(sample_s, s, corridor_ref.right_width)

        # Widen corridor bounds to include neighboring scene reference lines if present
        if len(scene.reference_lines) > 1:
            centers = np.column_stack([cx, cy])  # (P, 2)
            normals = np.column_stack([-np.sin(cyaw), np.cos(cyaw)])  # (P, 2)
            for other in scene.reference_lines:
                if len(other.xy) < 2:
                    continue
                sub_step = max(len(other.xy) // 120, 1)
                o_xy = other.xy[::sub_step]
                o_lw = other.left_width[::sub_step]
                o_rw = other.right_width[::sub_step]
                diff = o_xy[None, :, :] - centers[:, None, :]  # (P, Q, 2)
                d2 = np.sum(diff * diff, axis=-1)              # (P, Q)
                nearest_j = np.argmin(d2, axis=-1)
                min_d2 = d2[np.arange(len(centers)), nearest_j]
                close = min_d2 < 100.0
                if np.any(close):
                    idx_c = np.where(close)[0]
                    j_c = nearest_j[idx_c]
                    lat = np.sum((o_xy[j_c] - centers[idx_c]) * normals[idx_c], axis=-1)
                    lw[idx_c] = np.maximum(lw[idx_c], lat + o_lw[j_c])
                    rw[idx_c] = np.maximum(rw[idx_c], -lat + o_rw[j_c])

        nx = -np.sin(cyaw)
        ny = np.cos(cyaw)
        left_pts = np.column_stack([cx + nx * lw, cy + ny * lw])
        right_pts = np.column_stack([cx - nx * rw, cy - ny * rw])

        edges: list[tuple[F64Array, F64Array]] = []
        for k in range(len(left_pts) - 1):
            edges.append((left_pts[k], left_pts[k + 1]))
            edges.append((right_pts[k], right_pts[k + 1]))
        return edges

    def _collect_dynamic_polygons_for_window(
        self,
        predictions: MultiModalPredictions,
        t0: int,
        t1: int,
        id_offset: int,
    ) -> list[tuple[int, F64Array]]:
        polys: list[tuple[int, F64Array]] = []
        if predictions.num_agents == 0 or predictions.num_steps == 0:
            return polys

        # Sample start, middle, end of the time layer window
        t_samples = sorted(
            {
                min(t0, predictions.num_steps - 1),
                min((t0 + t1) // 2, predictions.num_steps - 1),
                min(t1, predictions.num_steps - 1),
            }
        )
        obs_id = id_offset
        for a_idx in range(predictions.num_agents):
            base_w = float(predictions.shapes[a_idx, 0])
            base_l = float(predictions.shapes[a_idx, 1])
            for m_idx in range(predictions.num_modes):
                if float(predictions.mode_probs[a_idx, m_idx]) < self.config.hard_mode_prob:
                    continue
                for ts in t_samples:
                    pose = predictions.poses[a_idx, m_idx, ts]
                    w, l = base_w, base_l
                    if predictions.uncertainty_radii is not None:
                        l += 2.0 * float(predictions.uncertainty_radii[a_idx, m_idx, ts, 0])
                        w += 2.0 * float(predictions.uncertainty_radii[a_idx, m_idx, ts, 1])
                    verts = oriented_box_corners(pose[:2], pose[2], w, l)
                    polys.append((obs_id, verts))
                    obs_id += 1
        return polys

    @staticmethod
    def _build_segment_raw_polytope(
        seg_start: F64Array,
        seg_end: F64Array,
        curb_edges: Sequence[tuple[F64Array, F64Array]],
        obstacles: Sequence[tuple[int, F64Array]],
        cfg: RoadCorridorConfig2D,
    ) -> HalfspacePolytope2D:
        midpoint = 0.5 * (seg_start + seg_end)
        seg_vec = seg_end - seg_start
        seg_len = float(np.linalg.norm(seg_vec))
        tangent = (
            seg_vec / seg_len if seg_len > _GEOM_EPS else np.array([1.0, 0.0], dtype=np.float64)
        )
        left_normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

        half_lon = 0.5 * seg_len + cfg.local_lon_margin_m
        half_lat = cfg.local_lat_margin_m

        planes: list[tuple[F64Array, float]] = [
            (tangent, float(np.dot(tangent, midpoint)) + half_lon),
            (-tangent, float(np.dot(-tangent, midpoint)) + half_lon),
            (left_normal, float(np.dot(left_normal, midpoint)) + half_lat),
            (-left_normal, float(np.dot(-left_normal, midpoint)) + half_lat),
        ]
        local_radius = float(np.hypot(half_lon, half_lat)) + cfg.safety_margin_m + 1.0

        # Collect nearby entities: (dist, sort_group, entity_id, x_seg, q_obs, verts, is_poly)
        ranked: list[tuple[float, int, int, F64Array, F64Array, F64Array, bool]] = []

        if curb_edges:
            e0_arr = np.array([e[0] for e in curb_edges], dtype=np.float64)
            e1_arr = np.array([e[1] for e in curb_edges], dtype=np.float64)
            e_mid = 0.5 * (e0_arr + e1_arr)
            e_half = 0.5 * np.linalg.norm(e1_arr - e0_arr, axis=-1)
            d_mid = np.linalg.norm(e_mid - midpoint[None, :], axis=-1)
            near_curb_idx = np.where(d_mid <= local_radius + 0.5 * seg_len + e_half)[0]
            for idx in near_curb_idx:
                e0 = e0_arr[int(idx)]
                e1 = e1_arr[int(idx)]
                d, x_seg, q_obs = _closest_segment_to_segment(seg_start, seg_end, e0, e1)
                if d <= local_radius:
                    ranked.append((d, 1, int(idx), x_seg, q_obs, np.stack([e0, e1], axis=0), False))

        for obs_id, verts in obstacles:
            d_rough = float(np.linalg.norm(np.mean(verts, axis=0) - midpoint))
            if d_rough > local_radius + 15.0:
                continue
            d, x_seg, q_obs = _closest_segment_to_polygon(seg_start, seg_end, verts)
            if d > local_radius:
                continue
            ranked.append((d, 0, obs_id, x_seg, q_obs, verts, True))

        ranked.sort(key=lambda item: (round(item[0], 9), item[1], item[2]))

        for d, _, _, x_seg, q_obs, verts, is_poly in ranked:
            # Skip if already separated by an existing halfspace
            already_sep = False
            for n_hp, b_hp in planes:
                if float(np.min(verts @ n_hp)) >= b_hp + cfg.safety_margin_m - 1e-9:
                    already_sep = True
                    break
            if already_sep:
                continue

            if d > _GEOM_EPS:
                n = (q_obs - x_seg) / d
                b = float(np.min(verts @ n)) - cfg.safety_margin_m
                planes.append((n, b))
            else:
                # Fallback to midpoint separation when seed segment grazes an entity
                if is_poly:
                    d_m, _, q_m = _closest_segment_to_polygon(midpoint, midpoint, verts)
                else:
                    q_m = _closest_point_on_segment(midpoint, verts[0], verts[1])
                    d_m = float(np.linalg.norm(q_m - midpoint))
                if d_m > _GEOM_EPS:
                    n = (q_m - midpoint) / d_m
                    b = float(np.min(verts @ n)) - cfg.safety_margin_m
                    planes.append((n, b))

        mat_a = np.stack([p[0] for p in planes], axis=0)
        vec_b = np.array([p[1] for p in planes], dtype=np.float64)
        return HalfspacePolytope2D(A=mat_a, b=vec_b, interior_seed=midpoint)
