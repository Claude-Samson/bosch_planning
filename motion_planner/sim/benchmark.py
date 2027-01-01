"""Closed-loop benchmark matrix comparing planner configurations across vehicles & scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..core.types import ArticulatedParams, SingleBodyParams
from ..dynamics.articulated_model import ArticulatedTruckModel
from ..dynamics.bicycle_model import KinematicBicycleModel
from ..dynamics.protocol import MotionModel
from ..optimizer.minco_optimizer import MincoOptimizerConfig, MincoTrajectoryOptimizer
from ..optimizer.passthrough import PassthroughOptimizer
from ..pipeline import MotionPlanningPipeline
from ..prediction.constant_velocity import ConstantVelocityPredictor
from ..prediction.map_aware_predictor import MapAwareMultiModalPredictor, MapPredictorConfig
from ..prediction.reachable_set_predictor import ReachableSetPredictor
from .closed_loop import ClosedLoopResult, ClosedLoopSimulator, ScenarioSpec
from .scenarios import (
    make_adjacent_cutin_scenario,
    make_blocked_lane_scenario,
    make_curved_road_scenario,
    make_highway_pass_scenario,
)
from .visualizer import export_benchmark_report_md, render_rollout_svg


@dataclass(frozen=True)
class BenchmarkEntry:
    config_name: str
    result: ClosedLoopResult
    svg_path: Path | None = None


def build_pipeline_by_preset(preset: str, motion_model: MotionModel) -> MotionPlanningPipeline:
    """Construct standard benchmark pipeline presets on any MotionModel."""
    if preset == "cv_passthrough":
        return MotionPlanningPipeline(
            motion_model=motion_model,
            predictor=ConstantVelocityPredictor(),
            optimizer=PassthroughOptimizer(),
            dt=0.1,
            horizon_s=6.0,
        )
    if preset == "reachable_minco":
        predictor = ReachableSetPredictor(
            base_predictor=MapAwareMultiModalPredictor(MapPredictorConfig(max_modes=3)),
            conservatism_scale=0.35,
        )
        optimizer = MincoTrajectoryOptimizer(
            motion_model=motion_model,
            config=MincoOptimizerConfig(num_segments=5, max_iter=40),
        )
        return MotionPlanningPipeline(
            motion_model=motion_model,
            predictor=predictor,
            optimizer=optimizer,
            dt=0.1,
            horizon_s=6.0,
        )
    raise ValueError(f"Unknown preset '{preset}'. Expected 'cv_passthrough' or 'reachable_minco'.")


def run_benchmark_suite(
    presets: Sequence[str] = ("cv_passthrough", "reachable_minco"),
    scenarios: Sequence[ScenarioSpec] | None = None,
    models: Sequence[MotionModel] | None = None,
    svg_dir: str | Path | None = None,
) -> list[BenchmarkEntry]:
    """Run closed-loop benchmark matrix over (presets x models x scenarios)."""
    sim = ClosedLoopSimulator()
    active_scenarios = list(
        scenarios
        if scenarios is not None
        else [
            make_blocked_lane_scenario(duration_s=3.5),
            make_highway_pass_scenario(duration_s=3.5),
            make_adjacent_cutin_scenario(duration_s=3.5),
            make_curved_road_scenario(duration_s=3.0),
        ]
    )
    active_models = list(
        models
        if models is not None
        else [
            KinematicBicycleModel(SingleBodyParams()),
            ArticulatedTruckModel(ArticulatedParams()),
        ]
    )

    entries: list[BenchmarkEntry] = []
    out_dir = Path(svg_dir) if svg_dir is not None else None

    for preset in presets:
        for model in active_models:
            pipeline = build_pipeline_by_preset(preset, model)
            for scenario in active_scenarios:
                res = sim.run(pipeline, scenario)
                svg_path = None
                if out_dir is not None:
                    fname = f"{preset}__{type(model).__name__}__{scenario.name}.svg"
                    svg_path = out_dir / fname
                    render_rollout_svg(res, output_path=svg_path, title=f"{preset} | {scenario.name} | {res.metrics.vehicle_type}")
                entries.append(BenchmarkEntry(config_name=preset, result=res, svg_path=svg_path))

    return entries


def main() -> None:
    entries = run_benchmark_suite()
    table = export_benchmark_report_md([(e.config_name, e.result.metrics) for e in entries])
    print(table)


if __name__ == "__main__":
    main()
