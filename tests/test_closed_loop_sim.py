"""Wave 5 tests: receding-horizon closed-loop simulation, SVG visualization, and benchmark suite."""

from __future__ import annotations

from pathlib import Path

from motion_planner.core.types import ArticulatedParams, SingleBodyParams
from motion_planner.dynamics.articulated_model import ArticulatedTruckModel
from motion_planner.dynamics.bicycle_model import KinematicBicycleModel
from motion_planner.sim.benchmark import build_pipeline_by_preset, run_benchmark_suite
from motion_planner.sim.closed_loop import ClosedLoopSimulator
from motion_planner.sim.scenarios import (
    make_adjacent_cutin_scenario,
    make_blocked_lane_scenario,
    make_curved_road_scenario,
    make_highway_pass_scenario,
)
from motion_planner.sim.visualizer import export_benchmark_report_md, render_rollout_svg


def test_closed_loop_blocked_lane_car_passes_collision_free() -> None:
    sim = ClosedLoopSimulator()
    pipe = build_pipeline_by_preset("reachable_minco", KinematicBicycleModel(SingleBodyParams()))
    scenario = make_blocked_lane_scenario(init_speed=12.0, duration_s=3.5)

    res = sim.run(pipe, scenario)
    m = res.metrics
    assert m.completed_steps == 35
    assert m.collision_count == 0
    assert m.off_road_steps == 0
    assert m.total_distance_m > 25.0
    assert m.passed


def test_closed_loop_highway_and_curve_articulated_truck_zero_collision() -> None:
    sim = ClosedLoopSimulator()
    truck_model = ArticulatedTruckModel(ArticulatedParams())
    pipe = build_pipeline_by_preset("reachable_minco", truck_model)

    # 1. Highway slow-lead pass at 18 m/s (~65 km/h)
    res_hwy = sim.run(pipe, make_highway_pass_scenario(init_speed=18.0, duration_s=3.0))
    assert res_hwy.metrics.collision_count == 0
    assert res_hwy.metrics.off_road_steps == 0
    assert res_hwy.metrics.total_distance_m > 35.0
    assert res_hwy.records[0].ego_body_corners.shape == (2, 4, 2)

    # 2. Curved road (R=80m) with K=2 articulated truck tracking & bounded articulation angle
    res_curv = sim.run(pipe, make_curved_road_scenario(init_speed=11.0, duration_s=2.5))
    assert res_curv.metrics.collision_count == 0
    assert res_curv.metrics.off_road_steps == 0
    assert res_curv.metrics.max_articulation_deg < 35.0


def test_closed_loop_adjacent_cutin_interaction_zero_collision() -> None:
    sim = ClosedLoopSimulator()
    pipe = build_pipeline_by_preset("reachable_minco", KinematicBicycleModel(SingleBodyParams()))
    res = sim.run(pipe, make_adjacent_cutin_scenario(init_speed=13.0, duration_s=3.0))
    assert res.metrics.collision_count == 0
    assert res.metrics.off_road_steps == 0
    assert res.metrics.passed


def test_svg_visualizer_and_benchmark_suite_export(tmp_path: Path) -> None:
    entries = run_benchmark_suite(
        presets=("cv_passthrough", "reachable_minco"),
        scenarios=(make_blocked_lane_scenario(duration_s=1.5),),
        models=(
            KinematicBicycleModel(SingleBodyParams()),
            ArticulatedTruckModel(ArticulatedParams()),
        ),
        svg_dir=tmp_path,
    )
    assert len(entries) == 4
    for entry in entries:
        assert entry.svg_path is not None and entry.svg_path.exists()
        svg_text = entry.svg_path.read_text(encoding="utf-8")
        assert svg_text.startswith("<svg ")
        assert "</svg>" in svg_text
        assert "<polygon" in svg_text

    # Also test in-memory SVG rendering without writing to disk
    inline_svg = render_rollout_svg(entries[0].result)
    assert "<polyline" in inline_svg

    md_table = export_benchmark_report_md([(e.config_name, e.result.metrics) for e in entries])
    assert "| 配置 | 场景 | 车型 |" in md_table
    assert "cv_passthrough" in md_table
    assert "reachable_minco" in md_table
