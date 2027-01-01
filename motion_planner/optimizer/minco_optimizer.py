"""Vehicle-agnostic Minimum-Jerk Spatiotemporal Corridor Trajectory Optimizer (MINCO + SANDO).

Combines:
1. Exact C4-interior / C2-boundary piecewise quintic MINCO spline (`QuinticMincoBasis`).
2. SANDO-inspired 2D time-layered halfspace corridors with exact heading-interval
   Minkowski footprint erosion (`RoadCorridorBuilder2D`).
3. Optional 2D ESDF distance-field corridor gradients (`ESDFMap.query_distance_and_gradient`).
4. Oriented-ellipse multi-modal + reachable-set probabilistic obstacle avoidance.
5. Exact analytical gradients for all terms solved via SciPy L-BFGS-B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from ..core.math_utils import wrap_to_pi
from ..core.state import BaseStateIndex, TrajectoryBatch
from ..core.types import ArticulatedParams, BoolArray, F64Array, HomotopySeed
from ..dynamics.articulated_model import ArticulatedAuxIndex
from ..dynamics.protocol import MotionModel
from ..env.map_types import SceneSnapshot
from ..prediction.types import MultiModalPredictions
from .corridor_2d import (
    RoadCorridorBuilder2D,
    RoadCorridorConfig2D,
    TimeLayeredCorridor2D,
    build_local_body_footprints,
)
from .minco_spline import QuinticMincoBasis


@dataclass(frozen=True)
class MincoOptimizerConfig:
    num_segments: int = 6
    max_iter: int = 60
    ftol: float = 1e-7
    w_jerk: float = 0.25
    w_ref: float = 0.60
    w_corridor: float = 80.0
    w_trailer_corridor: float = 80.0
    w_articulation: float = 60.0
    w_esdf: float = 40.0
    w_dynamic_obs: float = 60.0
    w_speed: float = 15.0
    w_accel: float = 20.0
    w_lat_accel: float = 35.0
    w_curvature: float = 50.0
    min_mode_prob: float = 0.05
    hard_mode_prob: float = 0.35
    esdf_clearance_extra_m: float = 0.20
    use_corridor_polytopes: bool = True
    corridor_config: RoadCorridorConfig2D = RoadCorridorConfig2D()


class MincoTrajectoryOptimizer:
    """Optimizes Top-K HomotopySeeds into C2-smooth, corridor-constrained trajectories."""

    def __init__(
        self,
        motion_model: MotionModel,
        config: MincoOptimizerConfig | None = None,
    ) -> None:
        self.motion_model = motion_model
        self.config = config or MincoOptimizerConfig()
        self.corridor_builder = RoadCorridorBuilder2D(self.config.corridor_config)
        self._basis_cache: dict[tuple[int, int, float], QuinticMincoBasis] = {}

    def _get_basis(self, num_steps: int, dt: float) -> tuple[QuinticMincoBasis, list[int]]:
        total_duration = (num_steps - 1) * dt
        m = min(max(self.config.num_segments, 2), max(num_steps - 2, 2))
        key = (m, num_steps, round(dt, 6))
        if key not in self._basis_cache:
            # Partition discrete step indices cleanly across M segments
            knot_idx = np.linspace(0, num_steps - 1, m + 1).round().astype(int).tolist()
            # Ensure strictly increasing indices
            for i in range(1, len(knot_idx)):
                if knot_idx[i] <= knot_idx[i - 1]:
                    knot_idx[i] = knot_idx[i - 1] + 1
            knot_idx[-1] = num_steps - 1
            seg_durs = np.diff(knot_idx).astype(np.float64) * dt
            self._basis_cache[key] = QuinticMincoBasis(seg_durs, dt)

        basis = self._basis_cache[key]
        knot_indices = [
            min(int(round(t_k / dt)), num_steps - 1) for t_k in basis.knot_times
        ]
        knot_indices[0] = 0
        knot_indices[-1] = num_steps - 1
        return basis, knot_indices

    def optimize(
        self,
        seeds: Sequence[HomotopySeed],
        scene: SceneSnapshot,
        predictions: MultiModalPredictions,
    ) -> tuple[TrajectoryBatch, BoolArray]:
        """Optimize each HomotopySeed independently and return (TrajectoryBatch, converged_mask)."""
        if not seeds:
            raise ValueError("MincoTrajectoryOptimizer requires at least one HomotopySeed")

        dt = seeds[0].coarse_trajectory.dt
        num_steps = seeds[0].coarse_trajectory.num_steps
        basis, knot_indices = self._get_basis(num_steps, dt)
        footprints = build_local_body_footprints(scene.vehicle_params, include_margin=True)
        footprint0 = footprints[0]
        is_articulated = (
            isinstance(scene.vehicle_params, ArticulatedParams)
            and self.motion_model.aux_dim >= 2
            and len(footprints) >= 2
        )

        # Pre-extract ego initial Cartesian kinematics (p0, v0, a0)
        b0 = scene.ego_base_state
        p0 = np.array([b0[BaseStateIndex.X], b0[BaseStateIndex.Y]], dtype=np.float64)
        h0 = float(b0[BaseStateIndex.HEADING])
        v0_mag = float(max(b0[BaseStateIndex.V], 0.0))
        a0_lon = float(b0[BaseStateIndex.A])
        curv0 = float(b0[BaseStateIndex.CURVATURE])
        t_hat0 = np.array([np.cos(h0), np.sin(h0)], dtype=np.float64)
        n_hat0 = np.array([-np.sin(h0), np.cos(h0)], dtype=np.float64)
        v0 = v0_mag * t_hat0
        a0 = a0_lon * t_hat0 + (v0_mag * v0_mag * curv0) * n_hat0
        offsets = basis.make_init_offsets(p0, v0, a0)

        # Precompute ego body half-width / radius for ESDF & oriented-ellipse clearance
        ego_half_w = float(np.max(np.abs(footprint0[:, 1])))
        ego_radius_buf = ego_half_w + self.config.esdf_clearance_extra_m
        trailer_radius_buf = (
            float(np.max(np.abs(footprints[1][:, 1]))) + self.config.esdf_clearance_extra_m
            if is_articulated
            else ego_radius_buf
        )

        # Pre-pack active dynamic agent modes (A_act, T, ...) for vectorized ellipse gradients
        packed_dyn = self._pack_dynamic_ellipses(predictions, num_steps, ego_half_w)
        packed_dyn_trailer = (
            self._pack_dynamic_ellipses(
                predictions, num_steps, float(np.max(np.abs(footprints[1][:, 1])))
            )
            if is_articulated
            else None
        )

        base_out: list[F64Array] = []
        aux_out: list[F64Array] = []
        converged_list: list[bool] = []

        for seed in seeds:
            seed_base = seed.coarse_trajectory.base_states[0]  # (T, 9)
            seed_xy = seed_base[:, :2]
            seed_yaw = seed_base[:, BaseStateIndex.HEADING]
            seed_v = seed_base[:, BaseStateIndex.V]

            # Build SANDO-style 2D time-layered halfspace corridor for Body 0 (+ Body 1 trailer if articulated)
            corridor: TimeLayeredCorridor2D | None = None
            if self.config.use_corridor_polytopes:
                extra_bodies: list[tuple[F64Array, F64Array, F64Array]] = []
                if is_articulated:
                    assert isinstance(scene.vehicle_params, ArticulatedParams)
                    theta2_0 = (
                        float(scene.ego_aux_state[ArticulatedAuxIndex.THETA2])
                        if len(scene.ego_aux_state) >= 1
                        else h0
                    )
                    tr_xy, tr_yaw = self._rollout_trailer_seed(
                        seed_base, scene.vehicle_params, theta2_0, dt
                    )
                    extra_bodies.append((tr_xy, tr_yaw, footprints[1]))

                corridor = self.corridor_builder.build(
                    seed_xy=seed_xy,
                    seed_yaw=seed_yaw,
                    knot_indices=knot_indices,
                    corridor_ref=seed.corridor_ref,
                    scene=scene,
                    predictions=predictions,
                    footprint_local=footprint0,
                    extra_body_seeds=extra_bodies,
                )

            # Initialize z0 = [q_1..q_M, v_M] directly from seed knot positions & terminal velocity
            z0 = np.zeros((basis.num_vars, 2), dtype=np.float64)
            for seg_i in range(basis.num_segments):
                z0[seg_i] = seed_xy[knot_indices[seg_i + 1]]
            end_v = float(max(seed_v[-1], 0.0))
            end_h = float(seed_yaw[-1])
            z0[-1] = np.array([end_v * np.cos(end_h), end_v * np.sin(end_h)], dtype=np.float64)

            # Speed limit along seed
            v_limit = self._seed_speed_limits(seed_xy, seed.corridor_ref, scene.vehicle_params.max_speed)

            def _obj_and_grad(z_flat: F64Array) -> tuple[float, F64Array]:
                z_mat = z_flat.reshape(basis.num_vars, 2)
                cost, grad_z = self.evaluate_objective_and_gradient(
                    z=z_mat,
                    basis=basis,
                    offsets=offsets,
                    knot_indices=knot_indices,
                    seed_xy=seed_xy,
                    v_limit=v_limit,
                    scene=scene,
                    corridor=corridor,
                    packed_dyn=packed_dyn,
                    ego_esdf_radius=ego_radius_buf,
                    packed_dyn_trailer=packed_dyn_trailer,
                    trailer_esdf_radius=trailer_radius_buf,
                )
                return cost, grad_z.ravel()

            res = minimize(
                _obj_and_grad,
                z0.ravel(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.config.max_iter, "ftol": self.config.ftol},
            )

            z_opt = res.x.reshape(basis.num_vars, 2)
            ok = bool(np.all(np.isfinite(z_opt)))
            if not ok:
                base_out.append(seed_base.copy())
                aux_out.append(seed.coarse_trajectory.aux_states[0].copy())
                converged_list.append(False)
                continue

            pos, vel, acc, _ = basis.evaluate(z_opt, offsets)
            recon_base, recon_aux = self._reconstruct_states(
                pos, vel, acc, scene, dt
            )
            base_out.append(recon_base)
            aux_out.append(recon_aux)
            converged_list.append(True)

        return (
            TrajectoryBatch(
                base_states=np.stack(base_out, axis=0),
                aux_states=np.stack(aux_out, axis=0),
                dt=dt,
                frame="global",
            ),
            np.array(converged_list, dtype=bool),
        )

    def evaluate_objective_and_gradient(
        self,
        z: F64Array,
        basis: QuinticMincoBasis,
        offsets: tuple[F64Array, F64Array, F64Array, F64Array],
        knot_indices: Sequence[int],
        seed_xy: F64Array,
        v_limit: F64Array,
        scene: SceneSnapshot,
        corridor: TimeLayeredCorridor2D | None,
        packed_dyn: dict[str, F64Array] | None,
        ego_esdf_radius: float,
        packed_dyn_trailer: dict[str, F64Array] | None = None,
        trailer_esdf_radius: float | None = None,
    ) -> tuple[float, F64Array]:
        """Compute total scalar objective and exact analytical gradient dL/dz (M+1, 2)."""
        cfg = self.config
        p = scene.vehicle_params
        dt = basis.dt
        pos, vel, acc, jerk = basis.evaluate(z, offsets)
        n_steps = len(pos)

        grad_p = np.zeros_like(pos)
        grad_v = np.zeros_like(vel)
        grad_a = np.zeros_like(acc)
        grad_j = np.zeros_like(jerk)
        total_cost = 0.0

        # 1. Minimum-jerk smoothness energy
        total_cost += cfg.w_jerk * dt * float(np.sum(jerk * jerk))
        grad_j += (2.0 * cfg.w_jerk * dt) * jerk

        # 2. Homotopy seed guidance (skip t=0 which is fixed)
        diff_ref = pos[1:] - seed_xy[1:]
        total_cost += cfg.w_ref * dt * float(np.sum(diff_ref * diff_ref))
        grad_p[1:] += (2.0 * cfg.w_ref * dt) * diff_ref

        # 3. SANDO Time-Layered Halfspace Corridor Penalty: sum_j max(0, a_j^T p_t - b_j)^3
        if corridor is not None and cfg.w_corridor > 0.0:
            for seg_i, poly in enumerate(corridor.ego_ref_polytopes):
                if not corridor.segment_feasibility[seg_i] or not poly.is_valid():
                    continue
                t0 = max(int(knot_indices[seg_i]), 1)
                t1 = int(knot_indices[seg_i + 1]) + 1
                if t0 >= t1:
                    continue
                seg_pts = pos[t0:t1]  # (S, 2)
                viol = seg_pts @ poly.A.T - poly.b[None, :]  # (S, H)
                pos_v = np.maximum(viol, 0.0)
                if np.any(pos_v > 0.0):
                    total_cost += cfg.w_corridor * dt * float(np.sum(pos_v**3))
                    grad_p[t0:t1] += (3.0 * cfg.w_corridor * dt) * ((pos_v**2) @ poly.A)

        # 4. 2D ESDF Corridor Penalty (when ESDFMap is provided)
        if scene.esdf_map is not None and cfg.w_esdf > 0.0:
            dists, esdf_grad = scene.esdf_map.query_distance_and_gradient(
                pos[1:], clamp_to_border=True
            )
            esdf_viol = np.maximum(ego_esdf_radius - dists, 0.0)
            if np.any(esdf_viol > 0.0):
                total_cost += cfg.w_esdf * dt * float(np.sum(esdf_viol**3))
                grad_p[1:] -= (3.0 * cfg.w_esdf * dt) * (esdf_viol**2)[:, None] * esdf_grad

        # 5. Dynamic multi-modal + reachable-set oriented-ellipse avoidance (all active modes)
        if packed_dyn is not None and cfg.w_dynamic_obs > 0.0:
            # packed shapes: (O, T, ...)
            centers = packed_dyn["centers"][:, 1:]   # (O, T-1, 2)
            cos_h = packed_dyn["cos_h"][:, 1:]       # (O, T-1)
            sin_h = packed_dyn["sin_h"][:, 1:]       # (O, T-1)
            inv_rlon2 = packed_dyn["inv_rlon2"][:, 1:]  # (O, T-1)
            inv_rlat2 = packed_dyn["inv_rlat2"][:, 1:]  # (O, T-1)
            weights = packed_dyn["weights"]          # (O,)

            dxy = pos[None, 1:, :] - centers         # (O, T-1, 2)
            dx = dxy[..., 0]
            dy = dxy[..., 1]
            # Transform into each obstacle's oriented frame
            lx = cos_h * dx + sin_h * dy
            ly = -sin_h * dx + cos_h * dy

            rho2 = (lx * lx) * inv_rlon2 + (ly * ly) * inv_rlat2
            viol = np.maximum(1.0 - rho2, 0.0)  # (O, T-1)
            if np.any(viol > 0.0):
                w_scale = (cfg.w_dynamic_obs * dt) * weights[:, None]
                total_cost += float(np.sum(w_scale * (viol**3)))
                # d(viol^3)/d(rho2) = -3 * viol^2
                coeff = -3.0 * w_scale * (viol**2)
                d_lx = 2.0 * lx * inv_rlon2
                d_ly = 2.0 * ly * inv_rlat2
                gx = coeff * (cos_h * d_lx - sin_h * d_ly)
                gy = coeff * (sin_h * d_lx + cos_h * d_ly)
                grad_p[1:, 0] += np.sum(gx, axis=0)
                grad_p[1:, 1] += np.sum(gy, axis=0)

        # 6. Speed upper bound: max(0, ||v||^2 - v_lim^2)^3
        v_sub = vel[1:]
        v2 = np.sum(v_sub * v_sub, axis=-1)
        v_viol = np.maximum(v2 - v_limit[1:] ** 2, 0.0)
        if np.any(v_viol > 0.0):
            total_cost += cfg.w_speed * dt * float(np.sum(v_viol**3))
            grad_v[1:] += (6.0 * cfg.w_speed * dt) * (v_viol**2)[:, None] * v_sub

        # 7. Total acceleration magnitude bound: max(0, ||a||^2 - a_max^2)^3
        a_sub = acc[1:]
        a_lim = max(abs(p.min_lon_accel), abs(p.max_lon_accel))
        a2 = np.sum(a_sub * a_sub, axis=-1)
        a_viol = np.maximum(a2 - a_lim**2, 0.0)
        if np.any(a_viol > 0.0):
            total_cost += cfg.w_accel * dt * float(np.sum(a_viol**3))
            grad_a[1:] += (6.0 * cfg.w_accel * dt) * (a_viol**2)[:, None] * a_sub

        # 8. Lateral acceleration a_lat = (vx*ay - vy*ax) / sqrt(v^2 + eps) and curvature kappa
        eps_v = 0.25  # smooth low-speed regularizer [m^2/s^2]
        vx, vy = v_sub[:, 0], v_sub[:, 1]
        ax, ay = a_sub[:, 0], a_sub[:, 1]
        cross = vx * ay - vy * ax
        v_norm = np.sqrt(v2 + eps_v)

        # 8a. Lateral acceleration bound |a_lat| <= max_lat_accel  <=>  a_lat^2 <= a_lat_max^2
        a_lat = cross / v_norm
        alat_viol = np.maximum(a_lat * a_lat - p.max_lat_accel**2, 0.0)
        if np.any(alat_viol > 0.0):
            total_cost += cfg.w_lat_accel * dt * float(np.sum(alat_viol**3))
            # dL/d(a_lat) = 6 * w * dt * alat_viol^2 * a_lat
            dl_dalat = (6.0 * cfg.w_lat_accel * dt) * (alat_viol**2) * a_lat
            inv_vn = 1.0 / v_norm
            inv_vn3 = inv_vn / (v2 + eps_v)
            grad_v[1:, 0] += dl_dalat * (ay * inv_vn - cross * vx * inv_vn3)
            grad_v[1:, 1] += dl_dalat * (-ax * inv_vn - cross * vy * inv_vn3)
            grad_a[1:, 0] += dl_dalat * (-vy * inv_vn)
            grad_a[1:, 1] += dl_dalat * (vx * inv_vn)

        # 8b. Curvature bound |kappa| <= max_curvature  <=>  kappa^2 <= k_max^2
        v_norm3 = v_norm * (v2 + eps_v)
        kappa = cross / v_norm3
        k_viol = np.maximum(kappa * kappa - p.max_curvature**2, 0.0)
        if np.any(k_viol > 0.0):
            total_cost += cfg.w_curvature * dt * float(np.sum(k_viol**3))
            dl_dk = (6.0 * cfg.w_curvature * dt) * (k_viol**2) * kappa
            inv_vn3 = 1.0 / v_norm3
            inv_vn5 = inv_vn3 / (v2 + eps_v)
            grad_v[1:, 0] += dl_dk * (ay * inv_vn3 - 3.0 * cross * vx * inv_vn5)
            grad_v[1:, 1] += dl_dk * (-ax * inv_vn3 - 3.0 * cross * vy * inv_vn5)
            grad_a[1:, 0] += dl_dk * (-vy * inv_vn3)
            grad_a[1:, 1] += dl_dk * (vx * inv_vn3)

        # 9. Coupled multi-body articulated trailer constraints + exact reverse-mode adjoint
        if isinstance(p, ArticulatedParams) and self.motion_model.aux_dim >= 2:
            tr_cost, tr_gp, tr_gv, tr_ga = self._evaluate_articulated_trailer_adjoint(
                pos=pos,
                vel=vel,
                acc=acc,
                params=p,
                scene=scene,
                knot_indices=knot_indices,
                corridor=corridor,
                packed_dyn_trailer=packed_dyn_trailer if packed_dyn_trailer is not None else packed_dyn,
                trailer_esdf_radius=trailer_esdf_radius if trailer_esdf_radius is not None else ego_esdf_radius,
                dt=dt,
            )
            total_cost += tr_cost
            grad_p += tr_gp
            grad_v += tr_gv
            grad_a += tr_ga

        grad_z = basis.backprop(grad_p, grad_v, grad_a, grad_j)
        return float(total_cost), grad_z

    def _evaluate_articulated_trailer_adjoint(
        self,
        pos: F64Array,
        vel: F64Array,
        acc: F64Array,
        params: ArticulatedParams,
        scene: SceneSnapshot,
        knot_indices: Sequence[int],
        corridor: TimeLayeredCorridor2D | None,
        packed_dyn_trailer: dict[str, F64Array] | None,
        trailer_esdf_radius: float,
        dt: float,
    ) -> tuple[float, F64Array, F64Array, F64Array]:
        """Forward trailer ODE + exact reverse-mode adjoint backprop to tractor (pos, vel, acc).

        Evaluates trailer corridor, trailer ESDF, trailer dynamic oriented-ellipse avoidance,
        and articulation/anti-jackknife constraint, propagating gradients backward in time
        so the tractor naturally swings wide before tight turns/obstacles.
        """
        cfg = self.config
        n_steps = len(pos)
        h_off = float(params.hitch_offset)
        l2 = float(params.trailer_wheelbase)
        dc = float(params.trailer_axle_to_center)
        eps_v = 0.25

        vx = vel[:, 0]
        vy = vel[:, 1]
        ax = acc[:, 0]
        ay = acc[:, 1]
        v2 = vx * vx + vy * vy + eps_v
        v_norm = np.sqrt(v2)
        c1 = vx / v_norm
        s1 = vy / v_norm
        cross = vx * ay - vy * ax
        omega1 = cross / v2

        # 1. Forward Euler rollout of exact articulated trailer ODE
        theta2 = np.empty(n_steps, dtype=np.float64)
        theta2[0] = (
            float(scene.ego_aux_state[ArticulatedAuxIndex.THETA2])
            if len(scene.ego_aux_state) >= 1
            else float(scene.ego_base_state[BaseStateIndex.HEADING])
        )
        c2 = np.empty(n_steps, dtype=np.float64)
        s2 = np.empty(n_steps, dtype=np.float64)
        sin_g = np.empty(n_steps, dtype=np.float64)
        cos_g = np.empty(n_steps, dtype=np.float64)

        for t in range(n_steps - 1):
            c2[t] = float(np.cos(theta2[t]))
            s2[t] = float(np.sin(theta2[t]))
            sin_g[t] = s1[t] * c2[t] - c1[t] * s2[t]
            cos_g[t] = c1[t] * c2[t] + s1[t] * s2[t]
            theta2_dot = (v_norm[t] / l2) * sin_g[t] - (h_off / l2) * omega1[t] * cos_g[t]
            theta2[t + 1] = theta2[t] + dt * theta2_dot

        c2[-1] = float(np.cos(theta2[-1]))
        s2[-1] = float(np.sin(theta2[-1]))
        sin_g[-1] = s1[-1] * c2[-1] - c1[-1] * s2[-1]
        cos_g[-1] = c1[-1] * c2[-1] + s1[-1] * s2[-1]

        # Trailer axle position p2 and box center p2c
        p2 = np.empty_like(pos)
        p2[:, 0] = pos[:, 0] - h_off * c1 - l2 * c2
        p2[:, 1] = pos[:, 1] - h_off * s1 - l2 * s2

        p2c = np.empty_like(pos)
        p2c[:, 0] = p2[:, 0] + dc * c2
        p2c[:, 1] = p2[:, 1] + dc * s2

        # 2. Evaluate trailer costs & accumulate direct partials (bar_p2, bar_p2c, bar_cos_g)
        total_cost = 0.0
        bar_p2 = np.zeros_like(pos)
        bar_p2c = np.zeros_like(pos)
        bar_cos_g = np.zeros(n_steps, dtype=np.float64)
        bar_sin_g = np.zeros(n_steps, dtype=np.float64)

        # 2a. Trailer SANDO Halfspace Corridor (Body 1)
        if (
            corridor is not None
            and corridor.num_bodies >= 2
            and cfg.w_trailer_corridor > 0.0
        ):
            tr_polys = corridor.body_ref_polytopes[1]
            tr_feas = corridor.body_feasibility[1]
            for seg_i, poly in enumerate(tr_polys):
                if not tr_feas[seg_i] or not poly.is_valid():
                    continue
                t0 = max(int(knot_indices[seg_i]), 1)
                t1 = int(knot_indices[seg_i + 1]) + 1
                if t0 >= t1:
                    continue
                viol = p2[t0:t1] @ poly.A.T - poly.b[None, :]
                pos_v = np.maximum(viol, 0.0)
                if np.any(pos_v > 0.0):
                    total_cost += cfg.w_trailer_corridor * dt * float(np.sum(pos_v**3))
                    bar_p2[t0:t1] += (3.0 * cfg.w_trailer_corridor * dt) * ((pos_v**2) @ poly.A)

        # 2b. Trailer 2D ESDF constraint at trailer center
        if scene.esdf_map is not None and cfg.w_esdf > 0.0:
            dists, esdf_grad = scene.esdf_map.query_distance_and_gradient(
                p2c[1:], clamp_to_border=True
            )
            esdf_viol = np.maximum(trailer_esdf_radius - dists, 0.0)
            if np.any(esdf_viol > 0.0):
                total_cost += cfg.w_esdf * dt * float(np.sum(esdf_viol**3))
                bar_p2c[1:] -= (3.0 * cfg.w_esdf * dt) * (esdf_viol**2)[:, None] * esdf_grad

        # 2c. Trailer oriented-ellipse dynamic obstacle avoidance at trailer center
        if packed_dyn_trailer is not None and cfg.w_dynamic_obs > 0.0:
            centers = packed_dyn_trailer["centers"][:, 1:]
            cos_h = packed_dyn_trailer["cos_h"][:, 1:]
            sin_h = packed_dyn_trailer["sin_h"][:, 1:]
            inv_rlon2 = packed_dyn_trailer["inv_rlon2"][:, 1:]
            inv_rlat2 = packed_dyn_trailer["inv_rlat2"][:, 1:]
            weights = packed_dyn_trailer["weights"]

            dxy = p2c[None, 1:, :] - centers
            dx = dxy[..., 0]
            dy = dxy[..., 1]
            lx = cos_h * dx + sin_h * dy
            ly = -sin_h * dx + cos_h * dy
            rho2 = (lx * lx) * inv_rlon2 + (ly * ly) * inv_rlat2
            viol = np.maximum(1.0 - rho2, 0.0)
            if np.any(viol > 0.0):
                w_scale = (cfg.w_dynamic_obs * dt) * weights[:, None]
                total_cost += float(np.sum(w_scale * (viol**3)))
                coeff = -3.0 * w_scale * (viol**2)
                d_lx = 2.0 * lx * inv_rlon2
                d_ly = 2.0 * ly * inv_rlat2
                bar_p2c[1:, 0] += np.sum(coeff * (cos_h * d_lx - sin_h * d_ly), axis=0)
                bar_p2c[1:, 1] += np.sum(coeff * (sin_h * d_lx + cos_h * d_ly), axis=0)

        # 2d. Articulation / anti-jackknife constraint: cos(gamma) >= cos(max_articulation_angle)
        if cfg.w_articulation > 0.0:
            cos_lim = float(np.cos(params.max_articulation_angle))
            art_viol = np.maximum(cos_lim - cos_g[1:], 0.0)
            if np.any(art_viol > 0.0):
                total_cost += cfg.w_articulation * dt * float(np.sum(art_viol**3))
                bar_cos_g[1:] += (-3.0 * cfg.w_articulation * dt) * (art_viol**2)

        # 3. Exact reverse-mode adjoint backprop
        bar_theta2 = np.zeros(n_steps, dtype=np.float64)
        bar_p2 += bar_p2c
        bar_theta2 += dc * (-s2 * bar_p2c[:, 0] + c2 * bar_p2c[:, 1])

        grad_p = bar_p2.copy()
        bar_c1 = -h_off * bar_p2[:, 0]
        bar_s1 = -h_off * bar_p2[:, 1]
        bar_theta2 += -l2 * (-s2 * bar_p2[:, 0] + c2 * bar_p2[:, 1])

        bar_v_scalar = np.zeros(n_steps, dtype=np.float64)
        bar_omega1 = np.zeros(n_steps, dtype=np.float64)

        for t in range(n_steps - 1, -1, -1):
            if t < n_steps - 1:
                lam = bar_theta2[t + 1] * dt
                bar_v_scalar[t] += lam * sin_g[t] / l2
                bar_omega1[t] += -lam * h_off * cos_g[t] / l2
                bar_sin_g[t] += lam * v_norm[t] / l2
                bar_cos_g[t] += -lam * h_off * omega1[t] / l2
                bar_theta2[t] += bar_theta2[t + 1]

            bsg = bar_sin_g[t]
            bcg = bar_cos_g[t]
            if bsg != 0.0 or bcg != 0.0:
                bar_c1[t] += -s2[t] * bsg + c2[t] * bcg
                bar_s1[t] += c2[t] * bsg + s2[t] * bcg
                bar_c2 = s1[t] * bsg + c1[t] * bcg
                bar_s2 = -c1[t] * bsg + s1[t] * bcg
                bar_theta2[t] += -s2[t] * bar_c2 + c2[t] * bar_s2

        # 4. Map (bar_c1, bar_s1, bar_v_scalar, bar_omega1) -> (grad_v, grad_a)
        inv_v = 1.0 / v_norm
        inv_v2 = 1.0 / v2
        inv_v3 = inv_v * inv_v2
        inv_v4 = inv_v2 * inv_v2

        grad_v = np.zeros_like(vel)
        grad_a = np.zeros_like(acc)

        grad_v[:, 0] += bar_c1 * (inv_v - vx * vx * inv_v3) + bar_s1 * (-vx * vy * inv_v3)
        grad_v[:, 1] += bar_c1 * (-vx * vy * inv_v3) + bar_s1 * (inv_v - vy * vy * inv_v3)

        grad_v[:, 0] += bar_v_scalar * (vx * inv_v)
        grad_v[:, 1] += bar_v_scalar * (vy * inv_v)

        grad_v[:, 0] += bar_omega1 * (ay * inv_v2 - 2.0 * cross * vx * inv_v4)
        grad_v[:, 1] += bar_omega1 * (-ax * inv_v2 - 2.0 * cross * vy * inv_v4)
        grad_a[:, 0] += bar_omega1 * (-vy * inv_v2)
        grad_a[:, 1] += bar_omega1 * (vx * inv_v2)

        return total_cost, grad_p, grad_v, grad_a

    @staticmethod
    def _rollout_trailer_seed(
        seed_base: F64Array,
        params: ArticulatedParams,
        theta2_0: float,
        dt: float,
    ) -> tuple[F64Array, F64Array]:
        """Compute trailer axle seed trajectory (T, 2) and headings (T,) from tractor seed."""
        n_steps = len(seed_base)
        xy1 = seed_base[:, :2]
        th1 = seed_base[:, BaseStateIndex.HEADING]
        v = seed_base[:, BaseStateIndex.V]
        yr1 = seed_base[:, BaseStateIndex.YAW_RATE]

        th2 = np.empty(n_steps, dtype=np.float64)
        th2[0] = theta2_0
        for t in range(1, n_steps):
            gamma = float(wrap_to_pi(th1[t - 1] - th2[t - 1]))
            yr2 = (
                (float(v[t - 1]) / params.trailer_wheelbase) * np.sin(gamma)
                - (params.hitch_offset / params.trailer_wheelbase)
                * float(yr1[t - 1])
                * np.cos(gamma)
            )
            th2[t] = float(wrap_to_pi(th2[t - 1] + yr2 * dt))

        tr_xy = np.empty((n_steps, 2), dtype=np.float64)
        tr_xy[:, 0] = xy1[:, 0] - params.hitch_offset * np.cos(th1) - params.trailer_wheelbase * np.cos(th2)
        tr_xy[:, 1] = xy1[:, 1] - params.hitch_offset * np.sin(th1) - params.trailer_wheelbase * np.sin(th2)
        return tr_xy, th2

    def _pack_dynamic_ellipses(
        self,
        predictions: MultiModalPredictions,
        num_steps: int,
        ego_half_w: float,
    ) -> dict[str, F64Array] | None:
        if predictions.num_agents == 0 or predictions.num_steps == 0:
            return None

        centers_list: list[F64Array] = []
        cos_list: list[F64Array] = []
        sin_list: list[F64Array] = []
        inv_rlon2_list: list[F64Array] = []
        inv_rlat2_list: list[F64Array] = []
        weights_list: list[float] = []

        t_idx = np.minimum(np.arange(num_steps), predictions.num_steps - 1)
        for a_idx in range(predictions.num_agents):
            half_w = 0.5 * float(predictions.shapes[a_idx, 0])
            half_l = 0.5 * float(predictions.shapes[a_idx, 1])
            for m_idx in range(predictions.num_modes):
                prob = float(predictions.mode_probs[a_idx, m_idx])
                if prob < self.config.min_mode_prob:
                    continue
                poses_m = predictions.poses[a_idx, m_idx, t_idx]  # (T, 3)
                rlon = np.full(num_steps, half_l + ego_half_w + 0.3, dtype=np.float64)
                rlat = np.full(num_steps, half_w + ego_half_w + 0.2, dtype=np.float64)
                if predictions.uncertainty_radii is not None:
                    rlon += predictions.uncertainty_radii[a_idx, m_idx, t_idx, 0]
                    rlat += predictions.uncertainty_radii[a_idx, m_idx, t_idx, 1]

                centers_list.append(poses_m[:, :2])
                cos_list.append(np.cos(poses_m[:, 2]))
                sin_list.append(np.sin(poses_m[:, 2]))
                inv_rlon2_list.append(1.0 / np.maximum(rlon * rlon, 0.25))
                inv_rlat2_list.append(1.0 / np.maximum(rlat * rlat, 0.25))
                # Dominant modes carry stronger avoidance weight than low-prob tail modes
                w_eff = prob * (2.0 if prob >= self.config.hard_mode_prob else 1.0)
                weights_list.append(w_eff)

        if not centers_list:
            return None

        return {
            "centers": np.stack(centers_list, axis=0),
            "cos_h": np.stack(cos_list, axis=0),
            "sin_h": np.stack(sin_list, axis=0),
            "inv_rlon2": np.stack(inv_rlon2_list, axis=0),
            "inv_rlat2": np.stack(inv_rlat2_list, axis=0),
            "weights": np.asarray(weights_list, dtype=np.float64),
        }

    @staticmethod
    def _seed_speed_limits(
        seed_xy: F64Array, corridor_ref, vehicle_max_speed: float
    ) -> F64Array:
        if len(corridor_ref.xy) == 0:
            return np.full(len(seed_xy), vehicle_max_speed, dtype=np.float64)
        stride = max(len(corridor_ref.xy) // 160, 1)
        r_xy = corridor_ref.xy[::stride]
        r_spd = corridor_ref.speed_limit[::stride]
        diff = seed_xy[:, None, :] - r_xy[None, :, :]
        j = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
        return np.minimum(r_spd[j], vehicle_max_speed)

    def _reconstruct_states(
        self,
        pos: F64Array,
        vel: F64Array,
        acc: F64Array,
        scene: SceneSnapshot,
        dt: float,
    ) -> tuple[F64Array, F64Array]:
        """Reconstruct 9-DoF base_states and model-consistent aux_states from smooth (p, v, a)."""
        p = self.motion_model.params
        wb = self.motion_model.wheelbase
        n_steps = len(pos)

        base = np.zeros((n_steps, BaseStateIndex.size()), dtype=np.float64)
        v_mag = np.hypot(vel[:, 0], vel[:, 1])

        headings = np.empty(n_steps, dtype=np.float64)
        headings[0] = float(scene.ego_base_state[BaseStateIndex.HEADING])
        for t in range(1, n_steps):
            if v_mag[t] > 0.15:
                headings[t] = float(np.arctan2(vel[t, 1], vel[t, 0]))
            else:
                headings[t] = headings[t - 1]
        headings = wrap_to_pi(headings)

        a_lon = acc[:, 0] * np.cos(headings) + acc[:, 1] * np.sin(headings)
        cross = vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]
        curv = np.where(v_mag > 0.3, cross / np.maximum(v_mag**3, 0.027), 0.0)
        curv = np.clip(curv, -p.max_curvature, p.max_curvature)
        delta = np.clip(np.arctan(wb * curv), -p.max_steer_angle, p.max_steer_angle)
        delta_dot = np.gradient(delta, dt) if n_steps > 1 else np.zeros_like(delta)
        yaw_rate = v_mag * curv

        base[:, BaseStateIndex.X] = pos[:, 0]
        base[:, BaseStateIndex.Y] = pos[:, 1]
        base[:, BaseStateIndex.HEADING] = headings
        base[:, BaseStateIndex.V] = v_mag
        base[:, BaseStateIndex.A] = a_lon
        base[:, BaseStateIndex.DELTA] = delta
        base[:, BaseStateIndex.DELTA_DOT] = delta_dot
        base[:, BaseStateIndex.YAW_RATE] = yaw_rate
        base[:, BaseStateIndex.CURVATURE] = curv

        # Reconstruct aux_states consistently (e.g., integrate trailer heading ODE for K=2 truck)
        aux_dim = self.motion_model.aux_dim
        aux = np.zeros((n_steps, aux_dim), dtype=np.float64)
        if aux_dim > 0 and len(scene.ego_aux_state) == aux_dim:
            aux[0] = scene.ego_aux_state
            if isinstance(p, ArticulatedParams) and aux_dim >= 2:
                theta2 = float(scene.ego_aux_state[ArticulatedAuxIndex.THETA2])
                for t in range(1, n_steps):
                    gamma = float(wrap_to_pi(headings[t - 1] - theta2))
                    yr2 = (
                        (v_mag[t - 1] / p.trailer_wheelbase) * np.sin(gamma)
                        - (p.hitch_offset / p.trailer_wheelbase)
                        * yaw_rate[t - 1]
                        * np.cos(gamma)
                    )
                    theta2 = float(wrap_to_pi(theta2 + yr2 * dt))
                    aux[t, ArticulatedAuxIndex.THETA2] = theta2
                    aux[t, ArticulatedAuxIndex.YAW_RATE2] = yr2
            else:
                aux[1:] = scene.ego_aux_state[None, :]

        return base, aux
