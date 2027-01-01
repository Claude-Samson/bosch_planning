"""Zero-dependency pure-Python SVG 2D closed-loop visualizer & Markdown benchmark reporter."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core.math_utils import oriented_box_corners
from ..core.types import F64Array
from .closed_loop import ClosedLoopMetrics, ClosedLoopResult


def render_rollout_svg(
    result: ClosedLoopResult,
    output_path: str | Path | None = None,
    width_px: int = 1000,
    height_px: int = 420,
    footprint_stride: int = 5,
    title: str | None = None,
) -> str:
    """Render a standalone 2D top-down vector SVG of the closed-loop rollout & K-body footprints."""
    records = result.records
    scenario = result.scenario
    m = result.metrics

    # Collect bounding box over ego path, static obstacles, and agent trajectories
    all_pts: list[F64Array] = []
    for rec in records:
        all_pts.append(rec.ego_body_corners.reshape(-1, 2))
        if len(rec.agent_corners) > 0:
            all_pts.append(rec.agent_corners.reshape(-1, 2))
    for obs in scenario.static_obstacles:
        all_pts.append(
            oriented_box_corners(
                np.array([obs.x, obs.y]), np.array(obs.heading), obs.width, obs.length
            )
        )
    stacked = np.vstack(all_pts) if all_pts else np.array([[0.0, -5.0], [80.0, 5.0]])
    x_min = float(np.min(stacked[:, 0])) - 10.0
    x_max = float(np.max(stacked[:, 0])) + 15.0
    y_min = float(np.min(stacked[:, 1])) - 8.0
    y_max = float(np.max(stacked[:, 1])) + 8.0

    span_x = max(x_max - x_min, 10.0)
    span_y = max(y_max - y_min, 6.0)
    pad = 36.0
    scale = min((width_px - 2.0 * pad) / span_x, (height_px - 2.0 * pad - 44.0) / span_y)
    cx_w = 0.5 * (x_min + x_max)
    cy_w = 0.5 * (y_min + y_max)
    cx_px = 0.5 * width_px
    cy_px = 0.5 * (height_px + 44.0)

    def _to_px(pts: F64Array) -> str:
        coords = []
        for pt in pts:
            sx = cx_px + (float(pt[0]) - cx_w) * scale
            sy = cy_px - (float(pt[1]) - cy_w) * scale
            coords.append(f"{sx:.1f},{sy:.1f}")
        return " ".join(coords)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" style="background:#0f172a;font-family:monospace;">',
    ]

    # 1. Drivable area polygons
    for poly in scenario.drivable_area_map.geometries:
        if poly is None or poly.is_empty:
            continue
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        lines.append(
            f'  <polygon points="{_to_px(ext)}" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>'
        )

    # 2. Reference lines
    for ref in scenario.reference_lines:
        if len(ref.xy) >= 2:
            sub = ref.xy[:: max(len(ref.xy) // 120, 1)]
            lines.append(
                f'  <polyline points="{_to_px(sub)}" fill="none" stroke="#64748b" '
                f'stroke-width="1.2" stroke-dasharray="6,6"/>'
            )

    # 3. Static obstacles
    for obs in scenario.static_obstacles:
        corners = oriented_box_corners(
            np.array([obs.x, obs.y]), np.array(obs.heading), obs.width, obs.length
        )
        lines.append(
            f'  <polygon points="{_to_px(corners)}" fill="#ef4444" fill-opacity="0.75" '
            f'stroke="#fecaca" stroke-width="1.5"/>'
        )

    # 4. Dynamic agent ghost snapshots + final pose
    stride = max(int(footprint_stride), 1)
    for idx, rec in enumerate(records):
        is_last = idx == len(records) - 1
        if idx % stride != 0 and not is_last:
            continue
        opacity = "0.75" if is_last else "0.22"
        for ag_box in rec.agent_corners:
            lines.append(
                f'  <polygon points="{_to_px(ag_box)}" fill="#f59e0b" fill-opacity="{opacity}" '
                f'stroke="#fde68a" stroke-width="1.0"/>'
            )

    # 5. Ego K-body swept footprints (body 0 = tractor/car cyan, body 1+ = trailer indigo)
    body_fills = ("#06b6d4", "#818cf8", "#a855f7")
    body_strokes = ("#cffafe", "#e0e7ff", "#f3e8ff")
    for idx, rec in enumerate(records):
        is_last = idx == len(records) - 1
        if idx % stride != 0 and not is_last:
            continue
        opacity = "0.80" if is_last else "0.24"
        for k_idx, b_box in enumerate(rec.ego_body_corners):
            fill = body_fills[min(k_idx, len(body_fills) - 1)]
            stroke = body_strokes[min(k_idx, len(body_strokes) - 1)]
            lines.append(
                f'  <polygon points="{_to_px(b_box)}" fill="{fill}" fill-opacity="{opacity}" '
                f'stroke="{stroke}" stroke-width="1.2"/>'
            )

    # 6. Executed ego path
    if len(records) >= 2:
        ego_path = np.stack([r.ego_base[:2] for r in records], axis=0)
        lines.append(
            f'  <polyline points="{_to_px(ego_path)}" fill="none" stroke="#22d3ee" stroke-width="2.5"/>'
        )

    # 7. HUD banner
    hdr = title or f"{m.scenario_name} | {m.vehicle_type}"
    status_badge = "PASS" if m.passed else f"FAIL(col={m.collision_count},off={m.off_road_steps})"
    badge_color = "#22c55e" if m.passed else "#ef4444"
    hud_stats = (
        f"dist={m.total_distance_m:.1f}m | v_avg={m.mean_speed_mps:.1f}m/s | "
        f"a_lat_max={m.max_lat_accel_mps2:.2f} | gamma_max={m.max_articulation_deg:.1f}deg | "
        f"min_clr={m.min_clearance_m:.2f}m | plan={m.mean_plan_ms:.1f}ms | shield={m.shield_interventions}"
    )
    lines.append(
        f'  <rect x="0" y="0" width="{width_px}" height="44" fill="#020617" fill-opacity="0.9"/>'
    )
    lines.append(
        f'  <text x="14" y="18" fill="#f8fafc" font-size="13" font-weight="bold">{escape(hdr)}</text>'
    )
    lines.append(
        f'  <text x="{width_px - 14}" y="18" text-anchor="end" fill="{badge_color}" '
        f'font-size="13" font-weight="bold">{escape(status_badge)}</text>'
    )
    lines.append(
        f'  <text x="14" y="36" fill="#94a3b8" font-size="11">{escape(hud_stats)}</text>'
    )
    lines.append("</svg>")

    svg_text = "\n".join(lines)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg_text, encoding="utf-8")
    return svg_text


def export_benchmark_report_md(
    entries: Sequence[tuple[str, ClosedLoopMetrics]],
) -> str:
    """Format closed-loop benchmark metrics into a Chinese Markdown comparison table."""
    rows = [
        "| 配置 | 场景 | 车型 | 通过 | 里程 (m) | 均速 (m/s) | 最大横加 (m/s²) | 最大铰接角 (°) | 最小间隙 (m) | 碰撞 | 越界 | 屏蔽触发 | 均耗时 (ms) |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg_name, m in entries:
        ok_str = "PASS" if m.passed else "FAIL"
        clr_str = f"{m.min_clearance_m:.2f}" if np.isfinite(m.min_clearance_m) else "inf"
        rows.append(
            f"| {cfg_name} | {m.scenario_name} | {m.vehicle_type} | {ok_str} | "
            f"{m.total_distance_m:.1f} | {m.mean_speed_mps:.1f} | {m.max_lat_accel_mps2:.2f} | "
            f"{m.max_articulation_deg:.1f} | {clr_str} | {m.collision_count} | "
            f"{m.off_road_steps} | {m.shield_interventions} | {m.mean_plan_ms:.1f} |"
        )
    return "\n".join(rows)
