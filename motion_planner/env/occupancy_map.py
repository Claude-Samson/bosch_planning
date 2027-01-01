"""Fixed, NuPlan-free STRtree OccupancyMap with attribute queries.

Fixes upstream bugs in src/scenario_manager/occupancy_map.py:
- get_subset_by_intersection() and get_subset_by_type() now filter tokens, types,
  and per-polygon attributes alongside geometries (preventing token/geometry mismatch).
- Compatible with Shapely 2.x (uses shapely.contains_xy when available).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

try:
    from shapely import vectorized as _shapely_vectorized
except ImportError:
    _shapely_vectorized = None

from ..core.types import BoolArray, F64Array


class OccupancyType(Enum):
    DYNAMIC = 0
    STATIC = 1
    RED_LIGHT = 2
    DRIVABLE = 3


class OccupancyMap:
    """Immutable spatial index over named Shapely geometries."""

    def __init__(
        self,
        tokens: Sequence[str],
        geometries: Sequence[BaseGeometry],
        types: Sequence[OccupancyType] | None = None,
        node_capacity: int = 10,
        attributes: Mapping[str, Sequence[Any]] | None = None,
    ) -> None:
        if len(tokens) != len(geometries):
            raise ValueError(
                f"tokens length ({len(tokens)}) != geometries length ({len(geometries)})"
            )
        if types is not None and len(types) != len(tokens):
            raise ValueError(
                f"types length ({len(types)}) != tokens length ({len(tokens)})"
            )
        if attributes is not None:
            for key, vals in attributes.items():
                if len(vals) != len(tokens):
                    raise ValueError(
                        f"attribute '{key}' length ({len(vals)}) != tokens length ({len(tokens)})"
                    )

        self._tokens: tuple[str, ...] = tuple(tokens)
        self._geometries = np.array(list(geometries), dtype=np.object_)
        self._types: tuple[OccupancyType, ...] | None = (
            tuple(types) if types is not None else None
        )
        self._attributes: dict[str, np.ndarray] = (
            {k: np.asarray(v) for k, v in attributes.items()} if attributes else {}
        )
        self._token_to_idx: dict[str, int] = {
            token: idx for idx, token in enumerate(self._tokens)
        }
        self._node_capacity = node_capacity
        self._str_tree = STRtree(self._geometries, node_capacity=node_capacity)

    def __getitem__(self, token: str) -> BaseGeometry:
        return self._geometries[self._token_to_idx[token]]

    def __len__(self) -> int:
        return len(self._tokens)

    @property
    def tokens(self) -> tuple[str, ...]:
        return self._tokens

    @property
    def geometries(self) -> np.ndarray:
        return self._geometries

    @property
    def token_to_idx(self) -> dict[str, int]:
        return self._token_to_idx

    def get_type(self, token: str) -> OccupancyType:
        if self._types is None:
            raise ValueError("OccupancyMap has no types defined")
        return self._types[self._token_to_idx[token]]

    def get_attribute(self, attribute_name: str) -> np.ndarray:
        return self._attributes[attribute_name]

    def query(self, geometry: Any, predicate: str | None = None) -> np.ndarray:
        return self._str_tree.query(geometry, predicate=predicate)

    def intersects(self, geometry: BaseGeometry) -> list[str]:
        if len(self._tokens) == 0:
            return []
        indices = self.query(geometry, predicate="intersects")
        return [self._tokens[int(idx)] for idx in indices]

    def _subset_by_indices(self, indices: Sequence[int]) -> "OccupancyMap":
        idx_list = [int(i) for i in indices]
        sub_tokens = [self._tokens[i] for i in idx_list]
        sub_geoms = [self._geometries[i] for i in idx_list]
        sub_types = (
            [self._types[i] for i in idx_list] if self._types is not None else None
        )
        sub_attrs = (
            {k: [v[i] for i in idx_list] for k, v in self._attributes.items()}
            if self._attributes
            else None
        )
        return OccupancyMap(
            tokens=sub_tokens,
            geometries=sub_geoms,
            types=sub_types,
            node_capacity=self._node_capacity,
            attributes=sub_attrs,
        )

    def get_subset_by_intersection(self, geometry: BaseGeometry) -> "OccupancyMap":
        if len(self._tokens) == 0:
            return OccupancyMap([], [], types=[] if self._types is not None else None)
        indices = self.query(geometry, predicate="intersects")
        return self._subset_by_indices(indices)

    def get_subset_by_type(self, occ_type: OccupancyType) -> "OccupancyMap":
        if self._types is None:
            raise ValueError("OccupancyMap has no types defined")
        indices = [i for i, t in enumerate(self._types) if t == occ_type]
        return self._subset_by_indices(indices)

    def points_in_polygons(self, points: F64Array) -> BoolArray:
        """Return boolean mask of shape (num_polygons, num_points)."""
        num_polys = len(self._geometries)
        num_pts = len(points)
        output = np.zeros((num_polys, num_pts), dtype=bool)
        if num_polys == 0 or num_pts == 0:
            return output
        xs = points[:, 0]
        ys = points[:, 1]
        if hasattr(shapely, "contains_xy"):
            for i, poly in enumerate(self._geometries):
                output[i] = shapely.contains_xy(poly, xs, ys)
        elif _shapely_vectorized is not None:
            for i, poly in enumerate(self._geometries):
                output[i] = _shapely_vectorized.contains(poly, xs, ys)
        else:
            from shapely.geometry import Point

            pts = [Point(float(x), float(y)) for x, y in zip(xs, ys)]
            for i, poly in enumerate(self._geometries):
                output[i] = [poly.contains(pt) for pt in pts]
        return output

    def points_in_polygons_with_attribute(
        self, points: F64Array, attribute_name: str
    ) -> tuple[BoolArray, F64Array]:
        """Return containment mask (num_polygons, num_points) and broadcast attribute values."""
        mask = self.points_in_polygons(points)
        attr_vals = np.asarray(self._attributes[attribute_name], dtype=np.float64)
        attr_grid = np.broadcast_to(attr_vals[:, None], mask.shape).copy()
        return mask, attr_grid
