"""Map-aware multi-modal trajectory predictor with Bayesian intent likelihoods.

Matches each dynamic traffic participant to the SceneSnapshot's LaneGraph (or ReferenceLines),
enumerates plausible downstream topological branches + optional adjacent-lane cut-in merges,
and scores modes via Gaussian lateral/heading/velocity likelihoods. Zero learning dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.math_utils import (
    compute_arc_length,
    compute_path_heading,
    wrap_to_pi,
)
from ..core.types import F64Array
from ..env.map_types import LaneGraph, LaneNode, ReferenceLine, SceneSnapshot
from ..topology.path_generator import calc_4points_bezier_path
from .types import AgentHistory, MultiModalPredictions


@dataclass(frozen=True)
class MapPredictorConfig:
    max_modes: int = 3
    lane_match_radius: float = 4.5
    max_heading_diff: float = float(np.pi / 2.0)
    max_dfs_depth: int = 8
    sigma_lat: float = 1.2          # [m] lateral offset likelihood scale
    sigma_heading: float = 0.35     # [rad] heading alignment likelihood scale
    sigma_lat_vel: float = 1.0      # [m/s] lateral velocity likelihood scale
    cutin_lat_vel_threshold: float = 0.25  # [m/s] threshold to elevate adjacent cut-in prior
    cutin_prior_penalty: float = 1.8       # log-prior penalty for spontaneous cut-in
    cutin_merge_time_s: float = 3.0        # nominal duration to complete adjacent merge
    default_speed_limit: float = 18.0      # [m/s]
    comfort_accel: float = 1.0             # [m/s^2] gentle longitudinal relaxation


@dataclass
class _CandidateBranch:
    xy: F64Array            # (P, 2)
    s: F64Array             # (P,)
    yaw: F64Array           # (P,)
    speed_limit: float
    log_likelihood: float


class MapAwareMultiModalPredictor:
    """Zero-learning, map-topology-aware Bayesian multi-modal agent predictor."""

    def __init__(self, config: MapPredictorConfig | None = None) -> None:
        self.config = config or MapPredictorConfig()

    def predict(
        self,
        scene: SceneSnapshot,
        horizon_steps: int,
        dt: float,
    ) -> MultiModalPredictions:
        agents = scene.dynamic_agents
        num_agents = len(agents)
        num_steps = horizon_steps + 1
        max_modes = max(int(self.config.max_modes), 1)

        if num_agents == 0:
            return MultiModalPredictions(
                agent_ids=(),
                shapes=np.zeros((0, 2), dtype=np.float64),
                categories=(),
                poses=np.zeros((0, max_modes, num_steps, 3), dtype=np.float64),
                velocities=np.zeros((0, max_modes, num_steps, 2), dtype=np.float64),
                mode_probs=np.zeros((0, max_modes), dtype=np.float64),
                uncertainty_radii=None,
            )

        poses = np.zeros((num_agents, max_modes, num_steps, 3), dtype=np.float64)
        velocities = np.zeros((num_agents, max_modes, num_steps, 2), dtype=np.float64)
        mode_probs = np.zeros((num_agents, max_modes), dtype=np.float64)
        shapes = np.zeros((num_agents, 2), dtype=np.float64)

        for a_idx, agent in enumerate(agents):
            shapes[a_idx, 0] = agent.width
            shapes[a_idx, 1] = agent.length
            agent_poses, agent_vels, agent_probs = self._predict_single_agent(
                agent, scene, horizon_steps, dt, max_modes
            )
            poses[a_idx] = agent_poses
            velocities[a_idx] = agent_vels
            mode_probs[a_idx] = agent_probs

        return MultiModalPredictions(
            agent_ids=tuple(a.agent_id for a in agents),
            shapes=shapes,
            categories=tuple(a.category for a in agents),
            poses=poses,
            velocities=velocities,
            mode_probs=mode_probs,
            uncertainty_radii=None,
        )

    def _predict_single_agent(
        self,
        agent: AgentHistory,
        scene: SceneSnapshot,
        horizon_steps: int,
        dt: float,
        max_modes: int,
    ) -> tuple[F64Array, F64Array, F64Array]:
        num_steps = horizon_steps + 1
        horizon_s = horizon_steps * dt
        speed = float(np.hypot(agent.vx, agent.vy))

        # Pedestrians or non-road agents fall back to kinematic multi-modal rays
        if agent.category == "pedestrian":
            return self._kinematic_fallback(agent, num_steps, dt, max_modes)

        branches: list[_CandidateBranch] = []
        if scene.lane_graph is not None and scene.lane_graph.nodes:
            branches = self._branches_from_lane_graph(agent, scene.lane_graph, speed, horizon_s)
        elif scene.reference_lines:
            branches = self._branches_from_reference_lines(agent, scene.reference_lines, speed)

        if not branches:
            return self._kinematic_fallback(agent, num_steps, dt, max_modes)

        # Keep top max_modes by Bayesian log-likelihood
        branches.sort(key=lambda b: -b.log_likelihood)
        selected = branches[:max_modes]

        logits = np.array([b.log_likelihood for b in selected], dtype=np.float64)
        logits -= float(np.max(logits))
        probs_active = np.exp(logits)
        probs_active /= max(float(np.sum(probs_active)), 1e-12)

        poses = np.zeros((max_modes, num_steps, 3), dtype=np.float64)
        vels = np.zeros((max_modes, num_steps, 2), dtype=np.float64)
        probs = np.zeros((max_modes,), dtype=np.float64)

        for m_idx, (br, prob) in enumerate(zip(selected, probs_active)):
            m_poses, m_vels = self._rollout_along_branch(agent, br, num_steps, dt)
            poses[m_idx] = m_poses
            vels[m_idx] = m_vels
            probs[m_idx] = float(prob)

        return poses, vels, probs

    def _branches_from_lane_graph(
        self,
        agent: AgentHistory,
        graph: LaneGraph,
        speed: float,
        horizon_s: float,
    ) -> list[_CandidateBranch]:
        cfg = self.config
        agent_xy = np.array([agent.x, agent.y], dtype=np.float64)
        target_len = max(speed * horizon_s + 25.0, 45.0)

        matched_lanes: list[tuple[float, float, int, LaneNode]] = []
        for node in graph.nodes.values():
            if len(node.centerline) < 2:
                continue
            dists = np.linalg.norm(node.centerline - agent_xy[None, :], axis=-1)
            min_idx = int(np.argmin(dists))
            min_dist = float(dists[min_idx])
            if min_dist > cfg.lane_match_radius:
                continue
            headings = compute_path_heading(node.centerline)
            h_err = abs(float(wrap_to_pi(agent.heading - headings[min_idx])))
            if h_err > cfg.max_heading_diff:
                continue
            matched_lanes.append((min_dist, h_err, min_idx, node))

        if not matched_lanes:
            return []

        matched_lanes.sort(key=lambda item: (item[0], item[1]))
        matched_ids = {item[3].lane_id for item in matched_lanes}

        # Filter out direct successors of an already matched starting lane
        succ_ids: set[str] = set()
        for _, _, _, node in matched_lanes:
            for nxt in node.outgoing_ids:
                if nxt in matched_ids:
                    succ_ids.add(nxt)
        start_candidates = [item for item in matched_lanes if item[3].lane_id not in succ_ids]
        if not start_candidates:
            start_candidates = matched_lanes

        # Closest lane is treated as current lane; other matched lanes are adjacent cut-in targets
        best_dist = start_candidates[0][0]
        branches: list[_CandidateBranch] = []
        seen_signatures: list[F64Array] = []

        for dist, _, _, start_node in start_candidates:
            is_adjacent = (dist - best_dist) > 1.5
            lane_seqs = self._dfs_lane_sequences(graph, start_node, agent_xy, target_len)
            for seq in lane_seqs:
                br = self._build_branch_from_nodes(
                    agent, seq, is_adjacent=is_adjacent, speed=speed
                )
                if br is None:
                    continue
                if self._is_duplicate_branch(br.xy, seen_signatures):
                    continue
                seen_signatures.append(br.xy)
                branches.append(br)

        return branches

    def _dfs_lane_sequences(
        self,
        graph: LaneGraph,
        start_node: LaneNode,
        agent_xy: F64Array,
        target_len: float,
    ) -> list[list[LaneNode]]:
        results: list[list[LaneNode]] = []
        s_start = compute_arc_length(start_node.centerline)
        dists = np.linalg.norm(start_node.centerline - agent_xy[None, :], axis=-1)
        init_offset = -float(s_start[int(np.argmin(dists))])

        def dfs(cur: LaneNode, path: list[LaneNode], visited: set[str], acc_len: float) -> None:
            next_path = path + [cur]
            next_visited = visited | {cur.lane_id}
            new_len = acc_len + cur.length
            next_nodes = [
                graph.nodes[nid]
                for nid in cur.outgoing_ids
                if nid in graph.nodes and nid not in next_visited
            ]
            if not next_nodes or len(next_path) >= self.config.max_dfs_depth or new_len >= target_len:
                results.append(next_path)
                return
            for nxt in next_nodes:
                dfs(nxt, next_path, next_visited, new_len)

        dfs(start_node, [], set(), init_offset)
        return results

    def _branches_from_reference_lines(
        self,
        agent: AgentHistory,
        ref_lines: Sequence[ReferenceLine],
        speed: float,
    ) -> list[_CandidateBranch]:
        cfg = self.config
        agent_xy = np.array([agent.x, agent.y], dtype=np.float64)
        matched: list[tuple[float, int, ReferenceLine]] = []
        for ref in ref_lines:
            if len(ref.xy) < 2:
                continue
            dists = np.linalg.norm(ref.xy - agent_xy[None, :], axis=-1)
            min_idx = int(np.argmin(dists))
            min_dist = float(dists[min_idx])
            if min_dist > cfg.lane_match_radius:
                continue
            h_err = abs(float(wrap_to_pi(agent.heading - ref.yaw[min_idx])))
            if h_err > cfg.max_heading_diff:
                continue
            matched.append((min_dist, min_idx, ref))

        if not matched:
            return []

        matched.sort(key=lambda item: item[0])
        best_dist = matched[0][0]
        branches: list[_CandidateBranch] = []
        for dist, min_idx, ref in matched:
            is_adjacent = (dist - best_dist) > 1.5
            xy_ahead = ref.xy[min_idx:]
            if len(xy_ahead) < 2:
                continue
            spd_lim = float(ref.speed_limit[min_idx]) if len(ref.speed_limit) > min_idx else cfg.default_speed_limit
            br = self._build_branch_from_polyline(
                agent, xy_ahead, spd_lim, is_adjacent=is_adjacent, speed=speed
            )
            if br is not None:
                branches.append(br)
        return branches

    def _build_branch_from_nodes(
        self,
        agent: AgentHistory,
        seq: Sequence[LaneNode],
        is_adjacent: bool,
        speed: float,
    ) -> _CandidateBranch | None:
        raw_xy = np.concatenate([n.centerline for n in seq if len(n.centerline) > 0], axis=0)
        if len(raw_xy) < 2:
            return None
        # Deduplicate seam vertices
        kept = [raw_xy[0]]
        for pt in raw_xy[1:]:
            if float(np.linalg.norm(pt - kept[-1])) >= 0.1:
                kept.append(pt)
        xy = np.asarray(kept, dtype=np.float64)
        if len(xy) < 2:
            return None

        agent_xy = np.array([agent.x, agent.y], dtype=np.float64)
        dists = np.linalg.norm(xy - agent_xy[None, :], axis=-1)
        start_idx = int(np.argmin(dists))
        xy_ahead = xy[start_idx:]
        if len(xy_ahead) < 2:
            return None

        spd_lim = seq[0].speed_limit if seq[0].speed_limit > 0 else self.config.default_speed_limit
        return self._build_branch_from_polyline(
            agent, xy_ahead, spd_lim, is_adjacent=is_adjacent, speed=speed
        )

    def _build_branch_from_polyline(
        self,
        agent: AgentHistory,
        xy_ahead: F64Array,
        speed_limit: float,
        is_adjacent: bool,
        speed: float,
    ) -> _CandidateBranch | None:
        cfg = self.config
        agent_xy = np.array([agent.x, agent.y], dtype=np.float64)
        yaw_ahead = compute_path_heading(xy_ahead)
        s_ahead = compute_arc_length(xy_ahead)

        # Signed lateral offset of agent relative to branch tangent at nearest point
        t_vec = np.array([np.cos(yaw_ahead[0]), np.sin(yaw_ahead[0])], dtype=np.float64)
        n_vec = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
        rel = agent_xy - xy_ahead[0]
        signed_lat = float(np.dot(rel, n_vec))
        abs_lat = abs(signed_lat)

        # Heading & lateral-velocity alignment toward this branch
        heading_err = float(wrap_to_pi(agent.heading - yaw_ahead[0]))
        vel_vec = np.array([agent.vx, agent.vy], dtype=np.float64)
        v_lat = float(np.dot(vel_vec, n_vec))

        # For adjacent-lane merge mode, evaluate whether agent is actively steering/moving toward it
        if is_adjacent:
            # Moving toward target lane means signed_lat and v_lat have opposite signs
            approaching_speed = -np.sign(signed_lat) * v_lat if abs_lat > 1e-3 else 0.0
            heading_toward = -np.sign(signed_lat) * heading_err if abs_lat > 1e-3 else 0.0
            merge_dist = max(speed * cfg.cutin_merge_time_s, 12.0)
            target_idx = int(np.searchsorted(s_ahead, min(merge_dist, float(s_ahead[-1]))))
            target_idx = min(max(target_idx, 1), len(xy_ahead) - 1)
            merge_xy, _ = calc_4points_bezier_path(
                agent.x,
                agent.y,
                agent.heading,
                float(xy_ahead[target_idx, 0]),
                float(xy_ahead[target_idx, 1]),
                float(yaw_ahead[target_idx]),
                offset=3.0,
                n_points=25,
            )
            tail = xy_ahead[target_idx + 1 :]
            path_xy = np.concatenate([merge_xy, tail], axis=0) if len(tail) > 0 else merge_xy

            # Higher likelihood when agent has clear lateral velocity or heading angled into adjacent lane
            intent_bonus = 0.0
            if approaching_speed > cfg.cutin_lat_vel_threshold:
                intent_bonus += 2.0 * min(approaching_speed / cfg.sigma_lat_vel, 2.5)
            if heading_toward > 0.05:
                intent_bonus += 1.5 * min(heading_toward / cfg.sigma_heading, 2.0)

            log_lik = (
                -0.5 * (abs_lat / (1.8 * cfg.sigma_lat)) ** 2
                - cfg.cutin_prior_penalty
                + intent_bonus
            )
        else:
            # Smoothly anchor branch at agent position over short merge if offset > 0.2m
            if abs_lat > 0.2 and float(s_ahead[-1]) > 6.0:
                anchor_s = min(max(speed * 1.5, 8.0), float(s_ahead[-1]))
                target_idx = int(np.searchsorted(s_ahead, anchor_s))
                target_idx = min(max(target_idx, 1), len(xy_ahead) - 1)
                merge_xy, _ = calc_4points_bezier_path(
                    agent.x,
                    agent.y,
                    agent.heading,
                    float(xy_ahead[target_idx, 0]),
                    float(xy_ahead[target_idx, 1]),
                    float(yaw_ahead[target_idx]),
                    offset=3.0,
                    n_points=16,
                )
                tail = xy_ahead[target_idx + 1 :]
                path_xy = np.concatenate([merge_xy, tail], axis=0) if len(tail) > 0 else merge_xy
            else:
                # Shift centerline slightly so t=0 starts exactly at agent_xy
                shift = agent_xy - xy_ahead[0]
                decay = np.exp(-s_ahead / 10.0)[:, None]
                path_xy = xy_ahead + shift[None, :] * decay

            # Penalize branch if agent is actively turning/drifting strongly away from it
            # Check downstream heading alignment ~8m ahead to distinguish junction turn branches
            look_s = min(8.0, float(s_ahead[-1]))
            look_idx = min(int(np.searchsorted(s_ahead, look_s)), len(yaw_ahead) - 1)
            look_heading_err = float(wrap_to_pi(agent.heading - yaw_ahead[look_idx]))

            log_lik = (
                -0.5 * (abs_lat / cfg.sigma_lat) ** 2
                - 0.5 * (heading_err / cfg.sigma_heading) ** 2
                - 0.35 * (look_heading_err / cfg.sigma_heading) ** 2
                - 0.5 * (v_lat / cfg.sigma_lat_vel) ** 2
            )

        s_path = compute_arc_length(path_xy)
        yaw_path = compute_path_heading(path_xy)
        return _CandidateBranch(
            xy=path_xy,
            s=s_path,
            yaw=yaw_path,
            speed_limit=speed_limit,
            log_likelihood=float(log_lik),
        )

    def _rollout_along_branch(
        self,
        agent: AgentHistory,
        branch: _CandidateBranch,
        num_steps: int,
        dt: float,
    ) -> tuple[F64Array, F64Array]:
        poses = np.zeros((num_steps, 3), dtype=np.float64)
        vels = np.zeros((num_steps, 2), dtype=np.float64)

        v_cur = float(np.hypot(agent.vx, agent.vy))
        v_target = min(max(v_cur, 0.0), branch.speed_limit)
        s_vals = np.zeros(num_steps, dtype=np.float64)
        v_vals = np.zeros(num_steps, dtype=np.float64)
        v_vals[0] = v_cur

        for t in range(1, num_steps):
            dv = np.clip(
                v_target - v_vals[t - 1],
                -self.config.comfort_accel * dt,
                self.config.comfort_accel * dt,
            )
            v_vals[t] = max(v_vals[t - 1] + dv, 0.0)
            s_vals[t] = s_vals[t - 1] + 0.5 * (v_vals[t - 1] + v_vals[t]) * dt

        max_s = float(branch.s[-1])
        yaw_unwrapped = np.unwrap(branch.yaw)
        in_range = s_vals <= max_s
        s_clamped = np.clip(s_vals, 0.0, max_s)

        x = np.interp(s_clamped, branch.s, branch.xy[:, 0])
        y = np.interp(s_clamped, branch.s, branch.xy[:, 1])
        yaw = wrap_to_pi(np.interp(s_clamped, branch.s, yaw_unwrapped))

        # Linear tangent extrapolation if agent travels past branch end
        if not np.all(in_range):
            extra_s = s_vals[~in_range] - max_s
            end_yaw = float(branch.yaw[-1])
            x[~in_range] = branch.xy[-1, 0] + extra_s * np.cos(end_yaw)
            y[~in_range] = branch.xy[-1, 1] + extra_s * np.sin(end_yaw)
            yaw[~in_range] = end_yaw

        poses[:, 0] = x
        poses[:, 1] = y
        poses[:, 2] = yaw
        # Preserve exact initial pose at t=0
        poses[0] = [agent.x, agent.y, agent.heading]

        vels[:, 0] = v_vals * np.cos(yaw)
        vels[:, 1] = v_vals * np.sin(yaw)
        vels[0] = [agent.vx, agent.vy]
        return poses, vels

    def _kinematic_fallback(
        self,
        agent: AgentHistory,
        num_steps: int,
        dt: float,
        max_modes: int,
    ) -> tuple[F64Array, F64Array, F64Array]:
        """Constant-velocity + mild yaw-rate multimodal fallback for unmapped / pedestrian agents."""
        times = np.arange(num_steps, dtype=np.float64) * dt
        speed = float(np.hypot(agent.vx, agent.vy))

        yaw_rates = [0.0]
        base_probs = [1.0]
        if max_modes >= 3 and speed > 0.3:
            omega = 0.08 if agent.category != "pedestrian" else 0.15
            yaw_rates = [0.0, omega, -omega]
            base_probs = [0.7, 0.15, 0.15]
        elif max_modes == 2 and speed > 0.3:
            yaw_rates = [0.0, 0.08]
            base_probs = [0.8, 0.2]

        poses = np.zeros((max_modes, num_steps, 3), dtype=np.float64)
        vels = np.zeros((max_modes, num_steps, 2), dtype=np.float64)
        probs = np.zeros((max_modes,), dtype=np.float64)

        for m_idx, (omega, p) in enumerate(zip(yaw_rates, base_probs)):
            if abs(omega) < 1e-6:
                poses[m_idx, :, 0] = agent.x + agent.vx * times
                poses[m_idx, :, 1] = agent.y + agent.vy * times
                poses[m_idx, :, 2] = agent.heading
                vels[m_idx, :, 0] = agent.vx
                vels[m_idx, :, 1] = agent.vy
            else:
                headings = wrap_to_pi(agent.heading + omega * times)
                dx = (speed / omega) * (np.sin(agent.heading + omega * times) - np.sin(agent.heading))
                dy = (speed / omega) * (-np.cos(agent.heading + omega * times) + np.cos(agent.heading))
                poses[m_idx, :, 0] = agent.x + dx
                poses[m_idx, :, 1] = agent.y + dy
                poses[m_idx, :, 2] = headings
                vels[m_idx, :, 0] = speed * np.cos(headings)
                vels[m_idx, :, 1] = speed * np.sin(headings)
            probs[m_idx] = p

        return poses, vels, probs

    @staticmethod
    def _is_duplicate_branch(xy: F64Array, seen: Sequence[F64Array], tol: float = 1.0) -> bool:
        s_new = compute_arc_length(xy)
        if float(s_new[-1]) < 1.0:
            return False
        sample_s = np.linspace(0.0, min(float(s_new[-1]), 30.0), 10)
        new_pts = np.column_stack([np.interp(sample_s, s_new, xy[:, 0]), np.interp(sample_s, s_new, xy[:, 1])])
        for prev in seen:
            s_prev = compute_arc_length(prev)
            if float(s_prev[-1]) < 1.0:
                continue
            p_s = np.minimum(sample_s, float(s_prev[-1]))
            prev_pts = np.column_stack([np.interp(p_s, s_prev, prev[:, 0]), np.interp(p_s, s_prev, prev[:, 1])])
            if float(np.max(np.linalg.norm(new_pts - prev_pts, axis=-1))) < tol:
                return True
        return False
