"""Per-job heatmap and trajectory payloads (demo defaults).

Open client questions are recorded next to each choice.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .schemas import AnalysisConfig
from .services import (
    _compute_revised_axes,
    _oft_center_radius_mm,
    _rectangle_bounds_mm,
    _reference_center_border_mm,
    _zone_ratio,
)
from .smoothing import _contiguous_ranges

VIZ_FILENAME = "viz.json"
HEATMAP_FILENAME = "heatmap.csv"
# No thinning by default. Cap points so the viz JSON stays browser-friendly.
MAX_TRAJECTORY_POINTS = 4000


def write_viz_artifacts(
    output_dir: Path,
    processed: pd.DataFrame,
    features: pd.DataFrame,
    config: AnalysisConfig,
) -> Dict[str, Any]:
    payload = build_viz_payload(processed, features, config)
    (output_dir / VIZ_FILENAME).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _write_heatmap_csv(output_dir / HEATMAP_FILENAME, payload["heatmap"])
    return payload


def build_viz_payload(
    processed: pd.DataFrame,
    features: pd.DataFrame,
    config: AnalysisConfig,
) -> Dict[str, Any]:
    heatmap = _build_heatmap(features, config)
    trajectory = _build_trajectory(processed, features, config)
    return {
        "version": 1,
        "smoothingEnabled": bool(config.smoothing_enabled),
        "choices": {
            # Frame counts are the primary unit.
            "heatmapUnit": "frames",
            # Relative scale: the busiest cell = 1.
            "relativeDefinition": "max_cell_equals_1",
            # Heatmap and Trajectory have independent start/end in the UI.
            "timeRange": "independent_viewers",
            # Show every Enter/Out plus start/end.
            "eventMarks": "all_enter_out",
            # The viewer can toggle raw vs smoothed when smoothing was ON.
            "gaussianViewer": "toggle_if_smoothed",
            # Stride 1 unless the series is long.
            "thinning": "auto_cap",
            # PNG export is done client-side from the canvas.
            "png": "client_canvas",
        },
        "tank": _tank_geometry(config),
        "eventBoundary": _event_boundary(config),
        "timeSpan": _time_span(features, config),
        "heatmap": heatmap,
        "gridHits": _build_grid_hits(features, config),
        "trajectory": trajectory,
    }


def _build_heatmap(features: pd.DataFrame, config: AnalysisConfig) -> Dict[str, Any]:
    in_tank = _in_tank_mask(features, config)
    if config.tank_shape == "CIRCLE":
        rows = int(config.circle_radial_divisions)
        cols = int(config.circle_angular_divisions)
        row_ids = features["regionRadial"]
        col_ids = features["regionAngular"]
        kind = "polar"
        row_name = "radial"
        col_name = "angular"
    else:
        rows = int(config.square_y_divisions)
        cols = int(config.square_x_divisions)
        row_ids = features["regionY"]
        col_ids = features["regionX"]
        kind = "cartesian"
        row_name = "y"
        col_name = "x"

    frames = np.zeros((rows, cols), dtype=float)
    valid = in_tank & row_ids.notna() & col_ids.notna()
    for row_id, col_id in zip(row_ids.loc[valid].astype(int), col_ids.loc[valid].astype(int)):
        r = row_id - 1
        c = col_id - 1
        if 0 <= r < rows and 0 <= c < cols:
            frames[r, c] += 1.0
    frame_rate = max(int(config.frame_rate), 1)
    seconds = frames / frame_rate
    peak_frames = float(frames.max()) if frames.size else 0.0
    peak_seconds = float(seconds.max()) if seconds.size else 0.0
    relative = (frames / peak_frames) if peak_frames > 0 else frames
    payload: Dict[str, Any] = {
        "type": kind,
        "rowName": row_name,
        "colName": col_name,
        "rows": rows,
        "cols": cols,
        "frames": frames.tolist(),
        "seconds": seconds.tolist(),
        "relative": relative.tolist(),
        "maxFrames": peak_frames,
        "minFrames": float(frames.min()) if frames.size else 0.0,
        "maxSeconds": peak_seconds,
        "minSeconds": float(seconds.min()) if seconds.size else 0.0,
        "countedFrames": int(valid.sum()),
    }
    if kind == "cartesian" and config.rectangle_tank is not None:
        x_edges, y_edges = _cartesian_heatmap_edges(config)
        payload["xEdges"] = x_edges
        payload["yEdges"] = y_edges
    return payload


def _build_grid_hits(features: pd.DataFrame, config: AnalysisConfig) -> List[List[int]]:
    """Compact [elapsedFrame, row, col] hits for client-side time-window heatmaps.

    elapsedFrame is 0 at the first analysis frame so it matches timeSec * fps.
    """
    in_tank = _in_tank_mask(features, config)
    if config.tank_shape == "CIRCLE":
        row_ids = features["regionRadial"]
        col_ids = features["regionAngular"]
    else:
        row_ids = features["regionY"]
        col_ids = features["regionX"]
    valid = in_tank & row_ids.notna() & col_ids.notna()
    hits: List[List[int]] = []
    frames = features["frame"].astype(int)
    origin = int(frames.iloc[0]) if len(features) else 0
    for idx in features.index[valid]:
        row_id = int(row_ids.loc[idx])
        col_id = int(col_ids.loc[idx])
        hits.append([int(frames.loc[idx]) - origin, row_id - 1, col_id - 1])
    return hits


def _time_span(features: pd.DataFrame, config: AnalysisConfig) -> Dict[str, float]:
    if features.empty:
        return {"startSec": 0.0, "endSec": 0.0, "frameRate": float(config.frame_rate)}
    return {
        "startSec": float(features["timeSec"].iloc[0]),
        "endSec": float(features["timeSec"].iloc[-1]),
        "frameRate": float(config.frame_rate),
    }


def _build_trajectory(
    processed: pd.DataFrame,
    features: pd.DataFrame,
    config: AnalysisConfig,
) -> Dict[str, Any]:
    revised_x, revised_y = _compute_revised_axes(features, config)
    raw_x = processed.get("xMmRaw", features["xMm"])
    raw_y = processed.get("yMmRaw", features["yMm"])
    center_mm, border_mm = _reference_center_border_mm(config)
    revised_raw_x = raw_x - center_mm
    revised_raw_y = border_mm - raw_y

    n = len(features)
    stride = 1 if n <= MAX_TRAJECTORY_POINTS else int(math.ceil(n / MAX_TRAJECTORY_POINTS))
    event_flags = features.get("eventTransition", pd.Series(0, index=features.index)).fillna(0).astype(int)
    freeze_flags = features.get("isFreezing", pd.Series(0, index=features.index)).fillna(0).astype(int)
    segment_ids = _trajectory_segment_ids(features)
    keep = np.zeros(n, dtype=bool)
    keep[::stride] = True
    if n:
        keep[0] = True
        keep[-1] = True
    keep |= event_flags.to_numpy() != 0
    for start, end in _contiguous_ranges(segment_ids >= 0):
        keep[start] = True
        keep[end - 1] = True

    points: List[Dict[str, Any]] = []
    for idx in np.flatnonzero(keep):
        x = revised_x.iloc[idx]
        y = revised_y.iloc[idx]
        xr = revised_raw_x.iloc[idx]
        yr = revised_raw_y.iloc[idx]
        points.append(
            {
                "i": int(idx),
                "frame": _json_num(features["frame"].iloc[idx]),
                "t": _json_num(features["timeSec"].iloc[idx]),
                "x": _json_num(x),
                "y": _json_num(y),
                "xRaw": _json_num(xr),
                "yRaw": _json_num(yr),
                "seg": int(segment_ids[idx]),
                "freeze": int(freeze_flags.iloc[idx]),
                "event": int(event_flags.iloc[idx]),
            }
        )
    start = points[0] if points else None
    end = points[-1] if points else None
    return {
        "stride": stride,
        "count": n,
        "points": points,
        "start": start,
        "end": end,
    }


def _cartesian_heatmap_edges(config: AnalysisConfig) -> tuple[list[float], list[float]]:
    """Bin edges in revised-mm, matching CSV regionX/regionY (tank frame split evenly)."""
    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
    center_mm, border_mm = _reference_center_border_mm(config)
    cols = max(int(config.square_x_divisions), 1)
    rows = max(int(config.square_y_divisions), 1)
    x_mm = np.linspace(bounds["left"], bounds["right"], cols + 1)
    y_mm = np.linspace(bounds["top"], bounds["bottom"], rows + 1)
    x_edges = (x_mm - center_mm).tolist()
    y_edges = (border_mm - y_mm).tolist()
    return x_edges, y_edges


def _trajectory_segment_ids(features: pd.DataFrame) -> np.ndarray:
    finite = features["xMm"].notna() & features["yMm"].notna()
    long_gap = features.get("isLongGap", pd.Series(0, index=features.index)).fillna(0).astype(int)
    valid = finite.to_numpy() & (long_gap.to_numpy() == 0)
    segments = np.full(len(features), -1, dtype=int)
    for seg, (start, end) in enumerate(_contiguous_ranges(valid)):
        segments[start:end] = seg
    return segments


def _event_boundary(config: AnalysisConfig) -> Dict[str, Any]:
    """Event line in the same revised-mm space as the trajectory.

    NNT is a horizontal line. OFT is a circle around the tank center.
    Revised Y's zero stays the tank midpoint; this line moves with Zone Definition.
    """
    ratio = _zone_ratio(config)
    if config.test_type == "OFT":
        center = _oft_center_radius_mm(config)
        if center is None:
            return {"kind": "none"}
        return {"kind": "circle", "radius": float(center[2] * ratio)}
    if config.rectangle_tank is None:
        return {"kind": "none"}
    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
    _, border_mm = _reference_center_border_mm(config)
    threshold = bounds["top"] + (bounds["bottom"] - bounds["top"]) * ratio
    return {"kind": "hline", "y": float(border_mm - threshold)}


def _tank_geometry(config: AnalysisConfig) -> Dict[str, Any]:
    if config.tank_shape == "CIRCLE" and config.circle_tank:
        circle = config.circle_tank
        radius = (circle.diameter / 2) / config.pixel_per_mm
        return {
            "shape": "CIRCLE",
            "centerX": 0.0,
            "centerY": 0.0,
            "radius": float(radius),
        }
    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
    center_mm, border_mm = _reference_center_border_mm(config)
    return {
        "shape": "RECTANGLE",
        "left": float(bounds["left"] - center_mm),
        "right": float(bounds["right"] - center_mm),
        "top": float(border_mm - bounds["top"]),
        "bottom": float(border_mm - bounds["bottom"]),
    }


def _in_tank_mask(df: pd.DataFrame, config: AnalysisConfig) -> pd.Series:
    finite = df["xMm"].notna() & df["yMm"].notna()
    if config.tank_shape == "CIRCLE" and config.circle_tank:
        circle = config.circle_tank
        cx = (circle.center_x - config.origin_x) / config.pixel_per_mm
        cy = (circle.center_y - config.origin_y) / config.pixel_per_mm
        radius = (circle.diameter / 2) / config.pixel_per_mm
        dist = np.sqrt((df["xMm"] - cx) ** 2 + (df["yMm"] - cy) ** 2)
        return finite & (dist <= radius)
    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
    return (
        finite
        & df["xMm"].between(bounds["left"], bounds["right"])
        & df["yMm"].between(bounds["top"], bounds["bottom"])
    )


def _write_heatmap_csv(path: Path, heatmap: Dict[str, Any]) -> None:
    row_name = heatmap["rowName"]
    col_name = heatmap["colName"]
    frames = heatmap["frames"]
    seconds = heatmap["seconds"]
    relative = heatmap["relative"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([row_name, col_name, "frames", "seconds", "relative"])
        for r, row in enumerate(frames, start=1):
            for c, frame_count in enumerate(row, start=1):
                writer.writerow([r, c, frame_count, seconds[r - 1][c - 1], relative[r - 1][c - 1]])


def _json_num(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if pd.isna(value):
        return None
    return float(value)
