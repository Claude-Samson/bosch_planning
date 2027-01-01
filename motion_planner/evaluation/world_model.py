"""Per-frame dynamic & static occupancy world with multi-modal & reachable-set support.

Distilled and decoupled from src/post_processing/observation/world_from_prediction.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..core.math_utils import oriented_box_corners
from ..core.types import F64Array
from ..env.map_types import SceneSnapshot
from ..env.occupancy_map import OccupancyMap, OccupancyType
from ..prediction.types import MultiModalPredictions


@dataclass(frozen=True)
class WorldFrameObjects:
    """Packed OBB corners and polygon occupancy map for a single discrete frame."""

    obb_corners: F64Array        # (O_obb, 4, 2) static + dynamic agent OBBs (for fast SAT)
    obb_tokens: tuple[str, ...]
    obb_probs: F64Array          # (O_obb,) 1.0 for static, mode_prob for dynamic modes
    red_light_map: OccupancyMap  # STRtree for red-light lane connector polygons
    full_occupancy_map: OccupancyMap  # STRtree over all static + dynamic + red-light polygons


class WorldModel:
    """Builds per-frame occupancy maps and packed SAT OBB arrays over a planning horizon."""

    def __init__(
        self,
        min_mode_prob: float = 0.05,
        red_light_prefix: str = "red_light",
    ) -> None:
        self.min_mode_prob = float(min_mode_prob)
        self.red_light_prefix = red_light_prefix
        self.frames: list[WorldFrameObjects] = []

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, frame_idx: int) -> WorldFrameObjects:
        return self.frames[frame_idx]

    def build(
        self,
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
        num_steps: int,
    ) -> list[WorldFrameObjects]:
        """Build WorldFrameObjects for frames t = 0 .. num_steps - 1."""
        # 1. Static obstacle OBBs
        static_corners_list: list[F64Array] = []
        static_tokens: list[str] = []
        static_polys: list[Any] = []

        for obs in scene.static_obstacles:
            corners = oriented_box_corners(
                centers=np.array([obs.x, obs.y], dtype=np.float64),
                headings=np.array(obs.heading, dtype=np.float64),
                widths=obs.width,
                lengths=obs.length,
            )
            static_corners_list.append(corners)
            static_tokens.append(obs.token)
            static_polys.append(obs.polygon if obs.polygon is not None else Polygon(corners))

        static_corners = (
            np.stack(static_corners_list, axis=0)
            if static_corners_list
            else np.zeros((0, 4, 2), dtype=np.float64)
        )
        static_probs = np.ones(len(static_tokens), dtype=np.float64)

        # 2. Red-light polygons (constant over horizon)
        rl_tokens = [
            tok if tok.startswith(self.red_light_prefix) else f"{self.red_light_prefix}_{tok}"
            for tok, _ in scene.red_light_polygons
        ]
        rl_polys = [poly for _, poly in scene.red_light_polygons]
        red_light_map = OccupancyMap(
            tokens=rl_tokens,
            geometries=rl_polys,
            types=[OccupancyType.RED_LIGHT] * len(rl_tokens),
        )

        # 3. Expand dynamic agents across active prediction modes
        # Keep (agent_idx, mode_idx) pairs with mode_prob >= min_mode_prob
        active_pairs: list[tuple[int, int, float]] = []
        for a_idx in range(predictions.num_agents):
            for m_idx in range(predictions.num_modes):
                prob = float(predictions.mode_probs[a_idx, m_idx])
                if prob >= self.min_mode_prob:
                    active_pairs.append((a_idx, m_idx, prob))

        frames: list[WorldFrameObjects] = []
        pred_steps = predictions.num_steps

        for t in range(num_steps):
            dyn_corners_list: list[F64Array] = []
            dyn_tokens: list[str] = []
            dyn_probs_list: list[float] = []

            if active_pairs and pred_steps > 0:
                t_p = min(t, pred_steps - 1)
                for a_idx, m_idx, prob in active_pairs:
                    pose = predictions.poses[a_idx, m_idx, t_p]
                    w = float(predictions.shapes[a_idx, 0])
                    l = float(predictions.shapes[a_idx, 1])
                    if predictions.uncertainty_radii is not None:
                        l += 2.0 * float(predictions.uncertainty_radii[a_idx, m_idx, t_p, 0])
                        w += 2.0 * float(predictions.uncertainty_radii[a_idx, m_idx, t_p, 1])
                    corners = oriented_box_corners(pose[:2], pose[2], w, l)
                    dyn_corners_list.append(corners)
                    dyn_tokens.append(f"{predictions.agent_ids[a_idx]}#m{m_idx}")
                    dyn_probs_list.append(prob)

            dyn_corners = (
                np.stack(dyn_corners_list, axis=0)
                if dyn_corners_list
                else np.zeros((0, 4, 2), dtype=np.float64)
            )
            dyn_probs = np.asarray(dyn_probs_list, dtype=np.float64)

            if len(static_corners) > 0 and len(dyn_corners) > 0:
                obb_corners = np.concatenate([static_corners, dyn_corners], axis=0)
                obb_probs = np.concatenate([static_probs, dyn_probs], axis=0)
            elif len(static_corners) > 0:
                obb_corners = static_corners
                obb_probs = static_probs
            else:
                obb_corners = dyn_corners
                obb_probs = dyn_probs

            obb_tokens = tuple(static_tokens + dyn_tokens)
            dyn_polys = (
                list(shapely.polygons(dyn_corners))
                if len(dyn_corners) > 0
                else []
            )
            all_tokens = list(obb_tokens) + rl_tokens
            all_polys = static_polys + dyn_polys + rl_polys
            all_types = (
                [OccupancyType.STATIC] * len(static_tokens)
                + [OccupancyType.DYNAMIC] * len(dyn_tokens)
                + [OccupancyType.RED_LIGHT] * len(rl_tokens)
            )
            full_map = OccupancyMap(tokens=all_tokens, geometries=all_polys, types=all_types)

            frames.append(
                WorldFrameObjects(
                    obb_corners=obb_corners,
                    obb_tokens=obb_tokens,
                    obb_probs=obb_probs,
                    red_light_map=red_light_map,
                    full_occupancy_map=full_map,
                )
            )

        self.frames = frames
        return frames
