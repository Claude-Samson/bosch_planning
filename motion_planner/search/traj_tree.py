"""Deterministic hierarchical trajectory tree data structure.

Refactored from trajectory_tree_planner.py TrajTree:
- Pure NumPy (no PyTorch dependency).
- Avoids mutable default arguments (original `get_all_leaves(self, leaf_set=[])` bug).
- Preserves exact node-to-score alignment under deterministic Top-K pruning.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.types import F64Array
from ..env.map_types import ReferenceLine
from .speed_sampler import SampledBranch


class TrajTreeNode:
    """Node in a multi-stage trajectory search tree."""

    def __init__(
        self,
        segment_states: F64Array,
        times: F64Array,
        parent: "TrajTreeNode | None",
        depth: int,
        ref_line: ReferenceLine | None = None,
        s_end: float = 0.0,
    ) -> None:
        self.segment_states = np.asarray(segment_states, dtype=np.float64)
        self.times = np.asarray(times, dtype=np.float64)
        self.parent = parent
        self.depth = int(depth)
        self.ref_line = ref_line
        self.s_end = float(s_end)
        self.children: list[TrajTreeNode] = []
        self.score: float = -np.inf

        if parent is not None:
            self.total_states = np.concatenate(
                [parent.total_states, self.segment_states], axis=0
            )
            self.total_times = np.concatenate([parent.total_times, self.times], axis=0)
        else:
            self.total_states = self.segment_states.copy()
            self.total_times = self.times.copy()

    @property
    def end_state(self) -> F64Array:
        return self.segment_states[-1]

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def add_children_from_branches(
        self, branches: Sequence[SampledBranch]
    ) -> list["TrajTreeNode"]:
        new_nodes = [
            TrajTreeNode(
                segment_states=br.base_states,
                times=br.times,
                parent=self,
                depth=self.depth + 1,
                ref_line=br.ref_line,
                s_end=br.s_end,
            )
            for br in branches
        ]
        self.children.extend(new_nodes)
        return new_nodes

    def get_all_leaves(self) -> list["TrajTreeNode"]:
        if self.is_leaf:
            return [self]
        leaves: list[TrajTreeNode] = []
        for child in self.children:
            leaves.extend(child.get_all_leaves())
        return leaves

    @staticmethod
    def prune_top_k(
        nodes: Sequence["TrajTreeNode"],
        scores: F64Array,
        k: int,
    ) -> list["TrajTreeNode"]:
        """Deterministically select Top-K nodes by descending score (stable tie-breaking)."""
        if not nodes or k <= 0:
            return []
        if len(nodes) != len(scores):
            raise ValueError(f"nodes ({len(nodes)}) != scores ({len(scores)})")
        for node, sc in zip(nodes, scores):
            node.score = float(sc)
        ranked = sorted(
            enumerate(nodes),
            key=lambda item: (-item[1].score, item[0]),
        )
        return [node for _, node in ranked[:k]]
