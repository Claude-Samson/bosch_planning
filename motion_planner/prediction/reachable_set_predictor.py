"""Kinematic reachable-set / uncertainty-tube predictor wrapper.

Wraps any base Predictor (MapAwareMultiModalPredictor, ConstantVelocityPredictor, or NN)
and computes category-aware, bounded kinematic uncertainty tubes `uncertainty_radii`
(A, M, T, 2) = [lon_half_pad, lat_half_pad] over time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..env.map_types import SceneSnapshot
from .map_aware_predictor import MapAwareMultiModalPredictor
from .protocol import Predictor
from .types import MultiModalPredictions


@dataclass(frozen=True)
class CategoryKinematicBounds:
    """Bounded disturbance & perception-uncertainty parameters per agent category."""

    lon_accel_bound: float    # [m/s^2] bounded longitudinal acceleration perturbation
    lat_accel_bound: float    # [m/s^2] bounded lateral maneuver acceleration perturbation
    pos_std_0: float          # [m] initial localization/detection uncertainty
    vel_std_0: float          # [m/s] initial speed estimation uncertainty
    heading_std_0: float      # [rad] initial heading uncertainty
    max_lon_pad: float        # [m] horizon cap on longitudinal half-inflation
    max_lat_pad: float        # [m] horizon cap on lateral half-inflation
    isotropic_speed: float = 0.0  # [m/s] if > 0 (e.g., pedestrian), use isotropic speed growth


DEFAULT_CATEGORY_BOUNDS: dict[str, CategoryKinematicBounds] = {
    "vehicle": CategoryKinematicBounds(
        lon_accel_bound=2.0,
        lat_accel_bound=0.7,
        pos_std_0=0.10,
        vel_std_0=0.30,
        heading_std_0=0.03,
        max_lon_pad=6.0,
        max_lat_pad=1.1,
    ),
    "truck": CategoryKinematicBounds(
        lon_accel_bound=1.2,
        lat_accel_bound=0.35,
        pos_std_0=0.15,
        vel_std_0=0.25,
        heading_std_0=0.02,
        max_lon_pad=4.5,
        max_lat_pad=0.85,
    ),
    "cyclist": CategoryKinematicBounds(
        lon_accel_bound=1.5,
        lat_accel_bound=0.9,
        pos_std_0=0.15,
        vel_std_0=0.40,
        heading_std_0=0.08,
        max_lon_pad=4.0,
        max_lat_pad=1.4,
    ),
    "pedestrian": CategoryKinematicBounds(
        lon_accel_bound=0.0,
        lat_accel_bound=0.0,
        pos_std_0=0.20,
        vel_std_0=0.0,
        heading_std_0=0.0,
        max_lon_pad=3.5,
        max_lat_pad=3.5,
        isotropic_speed=1.6,
    ),
}


class ReachableSetPredictor:
    """Computes bounded kinematic reachable-set inflation tubes around any base Predictor."""

    def __init__(
        self,
        base_predictor: Predictor | None = None,
        conservatism_scale: float = 0.5,
        category_bounds: dict[str, CategoryKinematicBounds] | None = None,
    ) -> None:
        if conservatism_scale < 0.0:
            raise ValueError(f"conservatism_scale must be non-negative, got {conservatism_scale}")
        self.base_predictor: Predictor = base_predictor or MapAwareMultiModalPredictor()
        self.conservatism_scale = float(conservatism_scale)
        self.category_bounds = dict(DEFAULT_CATEGORY_BOUNDS)
        if category_bounds:
            self.category_bounds.update(category_bounds)

    def predict(
        self,
        scene: SceneSnapshot,
        horizon_steps: int,
        dt: float,
    ) -> MultiModalPredictions:
        base = self.base_predictor.predict(scene, horizon_steps, dt)
        if base.num_agents == 0:
            return base

        num_agents, num_modes, num_steps, _ = base.poses.shape
        times = np.arange(num_steps, dtype=np.float64) * dt
        t_sq = times * times
        alpha = self.conservatism_scale

        radii = np.zeros((num_agents, num_modes, num_steps, 2), dtype=np.float64)
        fallback_bounds = self.category_bounds["vehicle"]

        for a_idx in range(num_agents):
            cat = base.categories[a_idx].lower()
            bounds = self.category_bounds.get(cat, fallback_bounds)

            for m_idx in range(num_modes):
                if float(base.mode_probs[a_idx, m_idx]) <= 0.0:
                    continue

                if bounds.isotropic_speed > 0.0:
                    iso = np.minimum(
                        bounds.max_lon_pad,
                        bounds.pos_std_0 + alpha * bounds.isotropic_speed * times,
                    )
                    radii[a_idx, m_idx, :, 0] = iso
                    radii[a_idx, m_idx, :, 1] = np.minimum(iso, bounds.max_lat_pad)
                else:
                    # Speed profile along this mode drives lateral heading-error spread
                    speeds = np.hypot(
                        base.velocities[a_idx, m_idx, :, 0],
                        base.velocities[a_idx, m_idx, :, 1],
                    )
                    lon_pad = (
                        bounds.pos_std_0
                        + alpha * bounds.vel_std_0 * times
                        + 0.5 * alpha * bounds.lon_accel_bound * t_sq
                    )
                    lat_pad = (
                        bounds.pos_std_0
                        + alpha * speeds * np.sin(bounds.heading_std_0) * times
                        + 0.5 * alpha * bounds.lat_accel_bound * t_sq
                    )
                    radii[a_idx, m_idx, :, 0] = np.minimum(lon_pad, bounds.max_lon_pad)
                    radii[a_idx, m_idx, :, 1] = np.minimum(lat_pad, bounds.max_lat_pad)

        if base.uncertainty_radii is not None:
            radii = np.maximum(radii, base.uncertainty_radii)

        return MultiModalPredictions(
            agent_ids=base.agent_ids,
            shapes=base.shapes,
            categories=base.categories,
            poses=base.poses,
            velocities=base.velocities,
            mode_probs=base.mode_probs,
            uncertainty_radii=radii,
        )
