"""Tests for NuPlanAdapter and real NuPlan mini closed-loop integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from motion_planner.adapters.nuplan_adapter import NuPlanAdapter
from motion_planner.adapters.nuplan_runner import (
    format_nuplan_report_md,
    load_nuplan_scenarios,
    run_nuplan_scenario_closed_loop,
)
from motion_planner.core.state import BaseStateIndex, TrajectoryBatch

_DEFAULT_DB_DIR = Path("/data/datasets/nuplan/dataset/nuplan-v1.1_mini/splits/mini")
_DEFAULT_MAPS_ROOT = Path("/data/datasets/nuplan/maps")


def _has_nuplan_and_data() -> bool:
    try:
        import nuplan  # noqa: F401
    except ImportError:
        return False
    return _DEFAULT_DB_DIR.is_dir() and _DEFAULT_MAPS_ROOT.is_dir() and any(_DEFAULT_DB_DIR.glob("*.db"))


def test_nuplan_adapter_import_and_global_pose_extraction_without_nuplan() -> None:
    """Core adapter module must import and extract poses cleanly even without nuplan installed."""
    base = np.zeros((1, 5, BaseStateIndex.size()), dtype=np.float64)
    base[0, :, BaseStateIndex.X] = np.arange(5, dtype=np.float64)
    base[0, :, BaseStateIndex.HEADING] = 0.2
    traj = TrajectoryBatch(base, np.zeros((1, 5, 0)), dt=0.1)

    poses = NuPlanAdapter.to_global_poses(traj)
    assert poses.shape == (5, 3)
    assert np.allclose(poses[:, 0], np.arange(5, dtype=np.float64))
    assert np.allclose(poses[:, 2], 0.2)


@pytest.mark.skipif(
    not _has_nuplan_and_data(),
    reason="Requires nuplan-devkit and /data/datasets/nuplan mini DB + maps",
)
def test_real_nuplan_mini_scenario_closed_loop_both_presets() -> None:
    """End-to-end closed-loop smoke test on a real NuPlan v1.1 mini SQLite scenario."""
    db_files = sorted(str(p) for p in _DEFAULT_DB_DIR.glob("*.db"))[:1]
    scenarios = load_nuplan_scenarios(
        db_files=db_files,
        maps_root=str(_DEFAULT_MAPS_ROOT),
        max_scenarios=1,
    )
    assert len(scenarios) == 1
    sc = scenarios[0]

    m_cv = run_nuplan_scenario_closed_loop(sc, preset="cv_passthrough", num_steps=12, replan_every=3)
    m_minco = run_nuplan_scenario_closed_loop(sc, preset="reachable_minco", num_steps=12, replan_every=3)

    assert m_cv.steps == 12
    assert m_minco.steps == 12
    assert m_cv.collisions == 0
    assert m_minco.collisions == 0

    # Also verify NuPlan InterpolatedTrajectory conversion works cleanly
    init_ego = sc.initial_ego_state
    base = np.zeros((1, 10, BaseStateIndex.size()), dtype=np.float64)
    base[0, :, BaseStateIndex.X] = init_ego.rear_axle.x + np.arange(10) * 0.5
    base[0, :, BaseStateIndex.Y] = init_ego.rear_axle.y
    base[0, :, BaseStateIndex.V] = 5.0
    interp_traj = NuPlanAdapter.to_interpolated_trajectory(
        TrajectoryBatch(base, np.zeros((1, 10, 0)), dt=0.1), init_ego
    )
    assert len(interp_traj.get_sampled_trajectory()) == 10

    md = format_nuplan_report_md([m_cv, m_minco])
    assert "cv_passthrough" in md and "reachable_minco" in md
