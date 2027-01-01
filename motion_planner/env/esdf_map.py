"""2D Euclidean Signed Distance Field (ESDF) extracted and decoupled from CostMapManager.

Positive values lie inside free drivable space; negative values lie outside drivable
area or inside static obstacles. Directly usable by corridor/MINCO/OT-MPC optimizers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry.base import BaseGeometry

from ..core.types import F64Array

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover - fallback when OpenCV is absent
    _cv2 = None

try:
    from shapely import vectorized as _shapely_vectorized
except ImportError:
    _shapely_vectorized = None


@dataclass(frozen=True)
class ESDFMap:
    """Ego-centered 2D signed distance field [m]."""

    sdf: F64Array            # (H, W) float64, >0 free drivable, <=0 obstacle/off-road
    origin: F64Array         # (2,) world [x, y] at grid center
    angle: float             # [rad] heading of grid x-axis in world frame
    resolution: float        # [m/pixel]

    @property
    def height(self) -> int:
        return int(self.sdf.shape[0])

    @property
    def width(self) -> int:
        return int(self.sdf.shape[1])

    def world_to_pixel(self, xy: F64Array) -> F64Array:
        """Convert world coordinates (..., 2) to floating-point pixel coordinates (col, row)."""
        c, s = np.cos(self.angle), np.sin(self.angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        local = np.matmul(xy - self.origin, rot)
        col = local[..., 0] / self.resolution + self.width * 0.5
        row = -local[..., 1] / self.resolution + self.height * 0.5
        return np.stack([col, row], axis=-1)

    def query_distance(self, xy: F64Array, out_of_bounds_value: float = -10.0) -> F64Array:
        """Bilinearly interpolate signed distance at world coordinates (..., 2)."""
        orig_shape = xy.shape[:-1]
        pts = xy.reshape(-1, 2)
        px = self.world_to_pixel(pts)
        cols = px[:, 0]
        rows = px[:, 1]

        in_bounds = (
            (cols >= 0.0)
            & (cols <= self.width - 1.0)
            & (rows >= 0.0)
            & (rows <= self.height - 1.0)
        )
        out = np.full(len(pts), out_of_bounds_value, dtype=np.float64)
        if np.any(in_bounds):
            c = cols[in_bounds]
            r = rows[in_bounds]
            c0 = np.floor(c).astype(np.int64)
            r0 = np.floor(r).astype(np.int64)
            c1 = np.minimum(c0 + 1, self.width - 1)
            r1 = np.minimum(r0 + 1, self.height - 1)
            wc = c - c0
            wr = r - r0
            val = (
                (1.0 - wr) * (1.0 - wc) * self.sdf[r0, c0]
                + (1.0 - wr) * wc * self.sdf[r0, c1]
                + wr * (1.0 - wc) * self.sdf[r1, c0]
                + wr * wc * self.sdf[r1, c1]
            )
            out[in_bounds] = val
        return out.reshape(orig_shape)

    @classmethod
    def from_polygons(
        cls,
        origin: F64Array,
        angle: float,
        drivable_polygons: Sequence[BaseGeometry],
        obstacle_polygons: Sequence[BaseGeometry] = (),
        height: int = 200,
        width: int = 200,
        resolution: float = 0.5,
    ) -> "ESDFMap":
        """Rasterize drivable polygons minus obstacle polygons and compute 2D EDT SDF."""
        origin = np.asarray(origin, dtype=np.float64)
        mask = np.zeros((height, width), dtype=np.uint8)

        c, s = np.cos(angle), np.sin(angle)
        rot_world_to_local = np.array([[c, -s], [s, c]], dtype=np.float64)

        if _cv2 is not None:
            def _to_px(poly: BaseGeometry) -> np.ndarray:
                coords = np.asarray(poly.exterior.coords, dtype=np.float64)
                local = np.matmul(coords - origin, rot_world_to_local)
                col = local[:, 0] / resolution + width * 0.5
                row = -local[:, 1] / resolution + height * 0.5
                return np.round(np.stack([col, row], axis=-1)).astype(np.int32)

            for poly in drivable_polygons:
                if poly is not None and not poly.is_empty:
                    _cv2.fillPoly(mask, [_to_px(poly)], 1)
            for poly in obstacle_polygons:
                if poly is not None and not poly.is_empty:
                    _cv2.fillPoly(mask, [_to_px(poly)], 0)
        else:
            # Pure NumPy + Shapely fallback (zero OpenCV dependency)
            cols = (np.arange(width, dtype=np.float64) - width * 0.5 + 0.5) * resolution
            rows = -(np.arange(height, dtype=np.float64) - height * 0.5 + 0.5) * resolution
            grid_x, grid_y = np.meshgrid(cols, rows)
            local_pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
            rot_local_to_world = np.array([[c, s], [-s, c]], dtype=np.float64)
            world_pts = np.matmul(local_pts, rot_local_to_world) + origin
            wx, wy = world_pts[:, 0], world_pts[:, 1]

            free = np.zeros(len(wx), dtype=bool)
            for poly in drivable_polygons:
                if poly is not None and not poly.is_empty:
                    free |= _contains_xy(poly, wx, wy)
            for poly in obstacle_polygons:
                if poly is not None and not poly.is_empty:
                    free &= ~_contains_xy(poly, wx, wy)
            mask = free.reshape(height, width).astype(np.uint8)

        dist_in = ndimage.distance_transform_edt(mask)
        dist_out = ndimage.distance_transform_edt(1 - mask)
        sdf = (dist_in - dist_out).astype(np.float64) * resolution
        return cls(sdf=sdf, origin=origin, angle=angle, resolution=resolution)


def _contains_xy(poly: BaseGeometry, xs: F64Array, ys: F64Array) -> np.ndarray:
    if hasattr(shapely, "contains_xy"):
        return shapely.contains_xy(poly, xs, ys)
    if _shapely_vectorized is not None:
        return _shapely_vectorized.contains(poly, xs, ys)
    from shapely.geometry import Point

    return np.array([poly.contains(Point(float(x), float(y))) for x, y in zip(xs, ys)], dtype=bool)
