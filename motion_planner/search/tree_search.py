"""Deterministic hierarchical 2-stage Trajectory Tree Search.

Refactored from trajectory_tree_planner.py TreePlanner:
- Replaces random.sample truncation with deterministic Top-K pruning.
- Fixes parent/child score index alignment bug (trajectory_tree_planner.py:466-497).
- Emits Top-K diversified HomotopySeeds ready for downstream continuous optimizers.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.state import TrajectoryBatch
from ..core.types import HomotopySeed
from ..env.map_types import ReferenceLine, SceneSnapshot
from ..prediction.types import MultiModalPredictions
from .scorer_protocol import HeuristicRuleScorer, NodeScorer
from .speed_sampler import SplineSpeedSampler
from .traj_tree import TrajTreeNode


class TreeSearch:
    """Two-stage hierarchical trajectory tree search with pluggable NodeScorer."""

    def __init__(
        self,
        speed_sampler: SplineSpeedSampler,
        scorer: NodeScorer | None = None,
        aux_dim: int = 0,
        first_stage_horizon: float = 3.0,
        total_horizon: float = 8.0,
        n_expand: int = 5,
        n_max_leaves: int = 30,
        top_k_seeds: int = 5,
        parent_score_weight: float = 0.3,
    ) -> None:
        if first_stage_horizon <= 0.0 or total_horizon <= first_stage_horizon:
            raise ValueError(
                f"Require 0 < first_stage_horizon ({first_stage_horizon}) < total_horizon ({total_horizon})"
            )
        self.speed_sampler = speed_sampler
        self.scorer: NodeScorer = scorer or HeuristicRuleScorer()
        self.aux_dim = int(aux_dim)
        self.first_stage_horizon = float(first_stage_horizon)
        self.total_horizon = float(total_horizon)
        self.n_expand = int(n_expand)
        self.n_max_leaves = int(n_max_leaves)
        self.top_k_seeds = int(top_k_seeds)
        self.parent_score_weight = float(parent_score_weight)

    def search(
        self,
        scene: SceneSnapshot,
        candidate_paths: Sequence[ReferenceLine],
        predictions: MultiModalPredictions,
    ) -> tuple[list[HomotopySeed], TrajTreeNode]:
        """Run 2-stage search and return (Top-K HomotopySeeds, tree_root)."""
        root = TrajTreeNode(
            segment_states=scene.ego_base_state[None, :],
            times=np.array([0.0], dtype=np.float64),
            parent=None,
            depth=0,
        )
        if not candidate_paths:
            return [], root

        dt = self.speed_sampler.dt

        # Stage 1: expand 0 -> first_stage_horizon
        stage1_branches = self.speed_sampler.sample_branches(
            start_state=scene.ego_base_state,
            ref_lines=candidate_paths,
            duration_s=self.first_stage_horizon,
            t_offset_s=0.0,
            s_offset=None,
            is_root=True,
        )
        stage1_nodes = root.add_children_from_branches(stage1_branches)
        if not stage1_nodes:
            return [], root

        stage1_batch = self._nodes_to_batch(stage1_nodes, scene, dt)
        stage1_scores = self.scorer.score(stage1_batch, scene, predictions)
        # Preserve homotopy diversity at Stage 1: keep best branch per distinct candidate
        # reference line before filling remaining beam slots by global score.
        ranked_stage1 = TrajTreeNode.prune_top_k(stage1_nodes, stage1_scores, len(stage1_nodes))
        pruned_parents: list[TrajTreeNode] = []
        seen_s1_refs: set[str] = set()
        for node in ranked_stage1:
            rid = node.ref_line.line_id if node.ref_line is not None else ""
            if rid not in seen_s1_refs:
                pruned_parents.append(node)
                seen_s1_refs.add(rid)
                if len(pruned_parents) >= self.n_expand:
                    break
        if len(pruned_parents) < self.n_expand:
            picked = {id(n) for n in pruned_parents}
            for node in ranked_stage1:
                if id(node) not in picked:
                    pruned_parents.append(node)
                    picked.add(id(node))
                    if len(pruned_parents) >= self.n_expand:
                        break

        # Stage 2: expand each surviving parent over remaining horizon
        stage2_duration = self.total_horizon - self.first_stage_horizon
        all_leaves: list[TrajTreeNode] = []
        for parent in pruned_parents:
            # Continue along parent's reference line (and allow compatible alternatives if desired)
            parent_refs = [parent.ref_line] if parent.ref_line is not None else list(candidate_paths)
            child_branches = self.speed_sampler.sample_branches(
                start_state=parent.end_state,
                ref_lines=parent_refs,
                duration_s=stage2_duration,
                t_offset_s=self.first_stage_horizon,
                s_offset=parent.s_end,
                is_root=False,
            )
            children = parent.add_children_from_branches(child_branches)
            all_leaves.extend(children)

        if not all_leaves:
            # Graceful fallback: return stage-1 pruned nodes as seeds if stage-2 ran out of path
            seeds = self._nodes_to_seeds(pruned_parents[: self.top_k_seeds], scene, dt)
            return seeds, root

        # Deterministic cap if total leaves exceed n_max_leaves (never random.sample!)
        if len(all_leaves) > self.n_max_leaves:
            all_leaves.sort(
                key=lambda leaf: (
                    -(leaf.parent.score if leaf.parent is not None else 0.0),
                    -leaf.s_end,
                )
            )
            all_leaves = all_leaves[: self.n_max_leaves]

        # Score full 8s trajectories (t = 0 .. total_horizon)
        leaf_batch = self._nodes_to_batch(all_leaves, scene, dt)
        leaf_scores = self.scorer.score(leaf_batch, scene, predictions)

        combined_scores = np.array(
            [
                float(sc)
                + self.parent_score_weight
                * (leaf.parent.score if leaf.parent is not None else 0.0)
                for leaf, sc in zip(all_leaves, leaf_scores)
            ],
            dtype=np.float64,
        )
        for leaf, comb_sc in zip(all_leaves, combined_scores):
            leaf.score = float(comb_sc)

        # Diversified Top-K selection: pick best per distinct reference line first, then fill by score
        ranked_leaves = TrajTreeNode.prune_top_k(all_leaves, combined_scores, len(all_leaves))
        selected_leaves: list[TrajTreeNode] = []
        seen_ref_ids: set[str] = set()
        for leaf in ranked_leaves:
            rid = leaf.ref_line.line_id if leaf.ref_line is not None else ""
            if rid not in seen_ref_ids:
                selected_leaves.append(leaf)
                seen_ref_ids.add(rid)
                if len(selected_leaves) >= self.top_k_seeds:
                    break
        if len(selected_leaves) < self.top_k_seeds:
            selected_set = set(id(n) for n in selected_leaves)
            for leaf in ranked_leaves:
                if id(leaf) not in selected_set:
                    selected_leaves.append(leaf)
                    selected_set.add(id(leaf))
                    if len(selected_leaves) >= self.top_k_seeds:
                        break

        seeds = self._nodes_to_seeds(selected_leaves, scene, dt)
        return seeds, root

    def _nodes_to_batch(
        self,
        nodes: Sequence[TrajTreeNode],
        scene: SceneSnapshot,
        dt: float,
    ) -> TrajectoryBatch:
        base_stack = np.stack([n.total_states for n in nodes], axis=0)
        n_batch, n_steps, _ = base_stack.shape
        aux_stack = np.zeros((n_batch, n_steps, self.aux_dim), dtype=np.float64)
        if self.aux_dim > 0 and len(scene.ego_aux_state) == self.aux_dim:
            aux_stack[:, :, :] = scene.ego_aux_state[None, None, :]
        return TrajectoryBatch(base_states=base_stack, aux_states=aux_stack, dt=dt, frame="global")

    def _nodes_to_seeds(
        self,
        nodes: Sequence[TrajTreeNode],
        scene: SceneSnapshot,
        dt: float,
    ) -> list[HomotopySeed]:
        seeds: list[HomotopySeed] = []
        for idx, node in enumerate(nodes):
            batch = self._nodes_to_batch([node], scene, dt)
            stage_scores = (
                (node.parent.score, node.score)
                if node.parent is not None and not node.parent.is_root
                else (node.score,)
            )
            ref = node.ref_line or scene.reference_lines[0]
            seeds.append(
                HomotopySeed(
                    seed_id=f"seed_{idx}_{ref.line_id}",
                    reference_line_id=ref.line_id,
                    coarse_trajectory=batch,
                    stage_scores=stage_scores,
                    corridor_ref=ref,
                )
            )
        return seeds
