"""Feature extraction pipeline."""
from __future__ import annotations

import csv
import json
import logging
import math
from decimal import Decimal
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .schemas import MAX_ANALYSIS_SECONDS, AnalysisConfig, TankRectangle
from .smoothing import apply_gaussian_segments, attach_freezing, freezing_stats_from_features

RAW_FILENAME = "raw_features.csv"
AG_FILENAME = "ag_features.csv"
ZONE_SUMMARY_FILENAME = "zone_summary.csv"
EVENT_TIMING_FILENAME = "event_timing.csv"
LOG_FILENAME = "job.log"
ACTIVE_PHASE_VELOCITY_LABEL = "Active Phase Velocity"
AG_PROTECTED_COLUMNS = {"Frame", "Time", "X Pix", "Y Pix"}
AG_CHANGE_METRIC_COLUMNS = {
    "X Movement",
    "Y Movement",
    "Distance",
    "Acm. Distance",
    "Speed",
    "X Velocity",
    "Y Velocity",
    "Acceleration",
    "X Acceleration",
    "Y Acceleration",
    "Cos Theta",
    "Sin Theta",
    "Movement Direction (Left/Right)",
    "Movement Angle (rad)",
    "Turning Angle (rad)",
}


@dataclass
class SummaryWindow:
    minutes: int
    path: Path
    preview: List[Dict[str, Any]]


@dataclass
class AnalysisResult:
    job_dir: Path
    raw_path: Path
    ag_path: Path
    zone_summary_path: Path
    summaries: List[SummaryWindow]
    log_path: Path
    stats: Dict[str, Any]


def run_pipeline(csv_path: Path, config: AnalysisConfig, output_dir: Path, created_time: str | None = None, original_filename: str | None = None, output_filename: str | None = None) -> AnalysisResult:
    """Read the CSV, extract features and write the aggregates."""
    logger = _setup_logger(output_dir / LOG_FILENAME)
    logger.info("Analysis started: frame_rate=%s, aggregation=%s", config.frame_rate, config.aggregation_minutes)

    try:
        df = _load_and_validate(csv_path)
        df = _slice_time_range(df, config)
        processed = _apply_transforms(df, config)
        features = _compute_features(processed, config)
        features = attach_freezing(features, config, processed)
        summaries = _aggregate(features, config)
        output_features = _prepare_output_features(features, config)

        stats = _build_stats(features, config.frame_rate)
        stats.update(freezing_stats_from_features(features))
        stats["smoothingEnabled"] = bool(config.smoothing_enabled)

        raw_path = output_dir / RAW_FILENAME
        metadata_rows = _build_metadata_rows(
            csv_path, config, created_time, output_filename or original_filename, stats=stats
        )
        _write_with_metadata(raw_path, metadata_rows, output_features)

        ag_path = output_dir / AG_FILENAME
        ag_df = _build_ag_dataframe(processed, output_features, config)
        _write_with_metadata(ag_path, metadata_rows, ag_df)

        summary_windows = []
        for minutes, summary_df in summaries.items():
            summary_path = output_dir / f"summary_{minutes}min.csv"
            summary_df.to_csv(summary_path, index=False)
            preview_rows = summary_df.head(8).to_dict(orient="records")
            summary_windows.append(SummaryWindow(minutes=minutes, path=summary_path, preview=preview_rows))
            logger.info("Wrote summary_%smin.csv (%s rows)", minutes, len(summary_df))

        from .viz import write_viz_artifacts

        write_viz_artifacts(output_dir, processed, features, config)
        zone_summary_path = output_dir / ZONE_SUMMARY_FILENAME
        _write_zone_summary(zone_summary_path, csv_path.name, stats)
        event_timing_path = output_dir / EVENT_TIMING_FILENAME
        _write_event_timing_csv(event_timing_path, features)
        _log_processing_summary(
            logger,
            source=csv_path.name,
            total_frames=len(features),
            missing_frames=int(processed["wasMissing"].sum()),
            long_gap_frames=int(processed["isLongGap"].sum()),
            outliers=int(features["isOutlier"].sum()),
            top_events=int(features.get("eventTransition", pd.Series(dtype=int)).abs().sum()),
        )
        logger.info("Key stats: %s", json.dumps(stats, ensure_ascii=False))

        return AnalysisResult(
            job_dir=output_dir,
            raw_path=raw_path,
            ag_path=ag_path,
            zone_summary_path=zone_summary_path,
            summaries=sorted(summary_windows, key=lambda s: s.minutes),
            log_path=output_dir / LOG_FILENAME,
            stats=stats,
        )
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"feature_app.job.{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def _load_and_validate(csv_path: Path) -> pd.DataFrame:
    read_kwargs: Dict[str, Any] = {}
    try:
        df = pd.read_csv(csv_path, **read_kwargs)
    except Exception as exc:  # pragma: no cover - surface the pandas error
        raise ValueError("Failed to read CSV file") from exc

    if len(df.columns) == 1:
        # trajectory.txt: allow tab / whitespace separated columns
        read_kwargs = {"sep": r"[\t\s,]+", "engine": "python"}
        try:
            df = pd.read_csv(csv_path, **read_kwargs)
        except Exception as exc:
            raise ValueError("Failed to parse text input") from exc

    if df.empty or len(df.columns) < 2:
        raise ValueError("CSV missing required columns")

    if _named_coordinate_column_all_nan(df):
        raise ValueError("x/y columns contain only NaN values")

    df_before_dropna = df
    # Drop all-NaN columns, e.g. trailing empty columns from idTracker txt
    df = df.dropna(axis=1, how="all")
    if len(df.columns) < 2:
        if _columns_x_y_all_nan(df_before_dropna):
            raise ValueError("x/y columns contain only NaN values")
        raise ValueError("CSV missing required columns")

    first_header = str(df.columns[0]).strip()
    if _looks_like_numeric(first_header):
        try:
            df = pd.read_csv(csv_path, header=None, **read_kwargs)
        except Exception as exc:
            raise ValueError("failed to read headerless CSV") from exc

    raw_columns = list(df.columns)
    if len(raw_columns) < 2:
        raise ValueError("CSV missing required columns")

    lowered = {str(col).strip().lower(): col for col in raw_columns}
    x_key = "x" if "x" in lowered else ("x1" if "x1" in lowered else None)
    y_key = "y" if "y" in lowered else ("y1" if "y1" in lowered else None)
    has_named_xyz = x_key is not None and y_key is not None
    has_named_frame = "frame" in lowered

    if has_named_xyz:
        x_series = df[lowered[x_key]]
        y_series = df[lowered[y_key]]
        frame_series = pd.to_numeric(df[lowered["frame"]], errors="coerce") if has_named_frame else pd.Series(
            range(len(df)), name="frame", dtype=float
        )
    else:
        if len(raw_columns) > 2:
            raise ValueError("CSV missing required columns")
        x_series = df[raw_columns[0]]
        y_series = df[raw_columns[1]]
        frame_series = pd.Series(range(len(df)), name="frame", dtype=float)

    df_valid = pd.DataFrame(
        {
            "frame": frame_series,
            "x": pd.to_numeric(x_series.replace("NaN", np.nan), errors="coerce"),
            "y": pd.to_numeric(y_series.replace("NaN", np.nan), errors="coerce"),
        }
    )

    if df_valid["frame"].isna().any():
        raise ValueError("frame column contains non-numeric values")
    if not np.isfinite(df_valid["frame"].to_numpy(dtype=float)).all():
        raise ValueError("frame column contains non-finite values")
    for axis in ("x", "y"):
        if np.isinf(df_valid[axis].to_numpy(dtype=float)).any():
            raise ValueError(f"{axis} column contains non-finite values")
    if df_valid["x"].isna().all() and df_valid["y"].isna().all():
        raise ValueError("x/y columns contain only NaN values")

    df_valid = df_valid.sort_values("frame").reset_index(drop=True)
    if df_valid.iloc[-1][["x", "y"]].isna().any():
        raise ValueError("NaN values found in final coordinates")

    frame_values = df_valid["frame"].astype(int)
    if not np.all(np.diff(frame_values) == 1):
        raise ValueError("frame sequence has gaps or duplicates")
    df_valid["frame"] = frame_values
    return df_valid


def _looks_like_numeric(value: str) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _named_coordinate_column_all_nan(df: pd.DataFrame) -> bool:
    """A named x/y column of only NaN must not be dropped and reread as another axis."""
    lowered = {str(col).strip().lower(): col for col in df.columns}
    keys = [lowered.get("x") or lowered.get("x1"), lowered.get("y") or lowered.get("y1")]
    named = [key for key in keys if key is not None]
    if not named:
        return False
    for key in named:
        series = pd.to_numeric(df[key].replace("NaN", np.nan), errors="coerce")
        if series.isna().all():
            return True
    return False


def _columns_x_y_all_nan(df: pd.DataFrame) -> bool:
    if df.empty or len(df.columns) < 2:
        return False

    lowered = {str(col).strip().lower(): col for col in df.columns}
    x_key = lowered.get("x") or lowered.get("x1")
    y_key = lowered.get("y") or lowered.get("y1")

    if x_key is not None and y_key is not None:
        x_series = pd.to_numeric(df[x_key], errors="coerce")
        y_series = pd.to_numeric(df[y_key], errors="coerce")
    else:
        x_series = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        y_series = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    return x_series.isna().all() and y_series.isna().all()


def _slice_time_range(df: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    if df.empty:
        return df
    frame0 = int(df["frame"].iloc[0])
    elapsed_sec = (df["frame"] - frame0) / config.frame_rate
    start_sec = config.start_time_sec_total
    end_sec = config.end_time_sec_total
    if end_sec is None:
        end_sec = MAX_ANALYSIS_SECONDS
    end_sec = min(float(end_sec), MAX_ANALYSIS_SECONDS)
    mask = (elapsed_sec >= start_sec) & (elapsed_sec <= end_sec)
    sliced = df.loc[mask].reset_index(drop=True)
    if sliced.empty:
        raise ValueError("no frames found in analysis time range")
    valid_mask = ~sliced[["x", "y"]].isna().any(axis=1)
    if not valid_mask.any():
        raise ValueError("no valid coordinates found in analysis time range")
    if not valid_mask.iloc[0] or not valid_mask.iloc[-1]:
        valid_indices = valid_mask[valid_mask].index
        sliced = sliced.loc[valid_indices[0] : valid_indices[-1]].reset_index(drop=True)
    return sliced


def _apply_transforms(df: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    x_rot, y_rot = _rotate_to_analysis_px(df["x"], df["y"], config)

    coords_base = pd.DataFrame(
        {
            "xMm": x_rot / config.pixel_per_mm,
            "yMm": y_rot / config.pixel_per_mm,
        }
    )
    raw_dx = coords_base["xMm"].diff()
    raw_dy = coords_base["yMm"].diff()
    raw_displacement = np.sqrt(raw_dx**2 + raw_dy**2)
    outlier_mask = (raw_displacement > config.outlier_threshold_mm).fillna(False)

    coords = coords_base.copy()
    if outlier_mask.any():
        coords.loc[outlier_mask, ["xMm", "yMm"]] = np.nan

    missing_mask = coords.isna().any(axis=1)
    interpolated_coords = coords.interpolate(method="linear").ffill().bfill()
    if interpolated_coords.isna().any().any():
        raise ValueError("missing data cannot be interpolated")

    group_ids = (missing_mask != missing_mask.shift()).cumsum()
    gap_lengths = missing_mask.groupby(group_ids).transform("sum")
    gap_lengths = gap_lengths.fillna(0)
    long_gap_threshold = config.long_gap_threshold_frames
    if long_gap_threshold == 0:
        if missing_mask.any():
            raise ValueError("data containing NaN cannot be analyzed when long gap threshold is 0")
        long_gap_mask = pd.Series(False, index=coords.index)
    elif long_gap_threshold is None:
        long_gap_mask = pd.Series(False, index=coords.index)
    else:
        long_gap_mask = missing_mask & (gap_lengths >= long_gap_threshold)

    filled_coords = interpolated_coords.copy()
    unsmoothed = filled_coords.copy()
    # Smooth while long gaps still hold interpolated coordinates. The Gaussian
    # itself stays inside each non-gap segment. Freezing reads xMmFreeze/yMmFreeze
    # before those gap frames are set back to NaN below.
    filled_coords = apply_gaussian_segments(filled_coords, long_gap_mask, config)

    interpolated_mask = missing_mask & ~long_gap_mask

    processed = pd.DataFrame(
        {
            "frame": df["frame"],
            "timeSec": (df["frame"] - df["frame"].iloc[0]) / config.frame_rate,
            "xPx": df["x"],
            "yPx": df["y"],
            "xMm": filled_coords["xMm"],
            "yMm": filled_coords["yMm"],
            "xMmRaw": unsmoothed["xMm"],
            "yMmRaw": unsmoothed["yMm"],
            "xMmFreeze": filled_coords["xMm"],
            "yMmFreeze": filled_coords["yMm"],
            "rawXMm": coords_base["xMm"],
            "rawYMm": coords_base["yMm"],
            "wasMissing": missing_mask.astype(int),
            "isLongGap": long_gap_mask.astype(int),
            "wasInterpolated": interpolated_mask.astype(int),
            "isOutlier": outlier_mask.astype(int),
        }
    )
    if long_gap_mask.any():
        # Freezing already has xMmFreeze/yMmFreeze. Output coordinates treat long gaps as missing.
        processed.loc[long_gap_mask, ["xMm", "yMm", "xMmRaw", "yMmRaw"]] = np.nan
    return processed


def _compute_features(processed: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    df = processed.copy()
    dx = df["xMm"].diff()
    # Align Y-axis direction with "Revised Y Axis" (upward-positive).
    dy = df["yMm"].shift(1) - df["yMm"]
    displacement = np.sqrt(dx**2 + dy**2)
    displacement.iloc[0] = 0.0

    is_outlier = processed.get("isOutlier", pd.Series(0, index=df.index)).astype(int)
    displacement_clean = displacement

    velocity = displacement_clean * config.frame_rate
    acceleration = velocity.diff().fillna(0.0) * config.frame_rate
    cumulative = displacement_clean.cumsum()

    df["deltaXMm"] = dx.fillna(0.0)
    df["deltaYMm"] = dy.fillna(0.0)
    df["displacementMm"] = displacement_clean
    df["velocityMmPerSec"] = velocity
    df["accelerationMmPerSec2"] = acceleration
    df["cumulativeDistanceMm"] = cumulative
    df["isOutlier"] = is_outlier
    interpolated_flag = processed.get("wasInterpolated", processed["wasMissing"])
    df["isInterpolated"] = interpolated_flag
    df["isLongGap"] = processed["isLongGap"]

    velocity_x = dx.fillna(0.0) * config.frame_rate
    velocity_y = dy.fillna(0.0) * config.frame_rate
    df["velocityXMmPerSec"] = velocity_x
    df["velocityYMmPerSec"] = velocity_y

    acceleration_x = velocity_x.diff().fillna(0.0) * config.frame_rate
    acceleration_y = velocity_y.diff().fillna(0.0) * config.frame_rate
    df["accelerationXMmPerSec2"] = acceleration_x
    df["accelerationYMmPerSec2"] = acceleration_y

    cos_theta, sin_theta, course, course_angle, course_arg = _compute_course_features(dx, dy)
    df["cosTheta"] = cos_theta
    df["sinTheta"] = sin_theta
    df["course"] = course
    df["courseAngleDeg"] = course_angle  # Now in radians as per specification
    df["courseArgument"] = course_arg

    top_signals = _compute_top_signals(df, config)
    df["eventZoneFlag"] = top_signals["stable_top"]
    df["firstTouch"] = top_signals["first_touch"]
    df["secondTouch"] = top_signals["second_touch"]
    df["eventTransition"] = top_signals["events"]
    df["topStaySeconds"] = top_signals["cumulative_seconds"]

    regions = _compute_regions(df, config)
    df["regionX"] = regions.get("regionX")
    df["regionY"] = regions.get("regionY")
    df["regionId"] = regions.get("regionId")
    df["regionRadial"] = regions.get("regionRadial")
    df["regionAngular"] = regions.get("regionAngular")

    column_order = [
        "frame",
        "timeSec",
        "xMm",
        "yMm",
        "displacementMm",
        "velocityMmPerSec",
        "accelerationMmPerSec2",
        "cumulativeDistanceMm",
        "deltaXMm",
        "deltaYMm",
        "velocityXMmPerSec",
        "velocityYMmPerSec",
        "accelerationXMmPerSec2",
        "accelerationYMmPerSec2",
        "cosTheta",
        "sinTheta",
        "course",
        "courseAngleDeg",
        "courseArgument",
        "eventZoneFlag",
        "firstTouch",
        "secondTouch",
        "eventTransition",
        "topStaySeconds",
        "regionX",
        "regionY",
        "regionId",
        "regionRadial",
        "regionAngular",
        "isInterpolated",
        "isLongGap",
        "isOutlier",
    ]
    return df[column_order]


def _prepare_output_features(features: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    return features.copy()


def _build_ag_dataframe(processed: pd.DataFrame, features: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    revised_x, revised_y = _compute_revised_axes(features, config)
    grid_x_label, grid_x_values, grid_y_label, grid_y_values = _resolve_grid_columns(features, config)

    ag_map = [
        ("Frame", ("features", "frame")),
        ("Time", ("features", "timeSec")),
        ("X Pix", ("processed", "xPx")),
        ("Y Pix", ("processed", "yPx")),
        ("Revised X Axis", ("derived", revised_x)),
        ("Revised Y Axis", ("derived", revised_y)),
        ("X Movement", ("features", "deltaXMm")),
        ("Y Movement", ("features", "deltaYMm")),
        ("Distance", ("features", "displacementMm")),
        ("Acm. Distance", ("features", "cumulativeDistanceMm")),
        ("Speed", ("features", "velocityMmPerSec")),
        ("X Velocity", ("features", "velocityXMmPerSec")),
        ("Y Velocity", ("features", "velocityYMmPerSec")),
        ("Acceleration", ("features", "accelerationMmPerSec2")),
        ("X Acceleration", ("features", "accelerationXMmPerSec2")),
        ("Y Acceleration", ("features", "accelerationYMmPerSec2")),
        ("Cos Theta", ("features", "cosTheta")),
        ("Sin Theta", ("features", "sinTheta")),
        ("Movement Direction (Left/Right)", ("features", "course")),
        ("Movement Angle (rad)", ("features", "courseAngleDeg")),
        ("Turning Angle (rad)", ("features", "courseArgument")),
        (grid_x_label, ("derived", grid_x_values)),
        (grid_y_label, ("derived", grid_y_values)),
        ("In Event Area", ("features", "eventZoneFlag")),
        ("Enter/Out", ("features", "eventTransition")),
        ("Accumulated Duration in Event Area", ("features", "topStaySeconds")),
    ]
    # The per-frame freezing flag is added only when smoothing (and therefore freezing) ran.
    if config.smoothing_enabled:
        ag_map.append(("Is Freezing", ("features", "isFreezing")))
    data = {}
    for label, (source, column) in ag_map:
        if source == "processed":
            data[label] = processed.get(column)
        elif source == "derived":
            data[label] = column
        else:
            data[label] = features.get(column)
    ag_df = pd.DataFrame(data)
    return _apply_ag_display_rules(ag_df, processed)


def _compute_revised_axes(features: pd.DataFrame, config: AnalysisConfig) -> tuple[pd.Series, pd.Series]:
    center_mm, border_mm = _reference_center_border_mm(config)
    revised_x = features["xMm"] - center_mm
    revised_y = border_mm - features["yMm"]
    return revised_x, revised_y


def _resolve_grid_columns(
    features: pd.DataFrame, config: AnalysisConfig
) -> tuple[str, pd.Series, str, pd.Series]:
    if config.tank_shape == "CIRCLE":
        return (
            "Grid Radial",
            features.get("regionRadial", pd.Series([pd.NA] * len(features), index=features.index)),
            "Grid Angular",
            features.get("regionAngular", pd.Series([pd.NA] * len(features), index=features.index)),
        )
    return (
        "X Grid",
        features.get("regionX", pd.Series([pd.NA] * len(features), index=features.index)),
        "Y Grid",
        features.get("regionY", pd.Series([pd.NA] * len(features), index=features.index)),
    )


def _reference_center_border_mm(config: AnalysisConfig) -> tuple[float, float]:
    if config.rectangle_tank:
        bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
        center_mm = (bounds["left"] + bounds["right"]) / 2
        border_mm = (bounds["top"] + bounds["bottom"]) / 2
        return center_mm, border_mm
    if config.circle_tank:
        circle = config.circle_tank
        center_mm = (circle.center_x - config.origin_x) / config.pixel_per_mm
        border_mm = (circle.center_y - config.origin_y) / config.pixel_per_mm
        return center_mm, border_mm
    return 0.0, 0.0


def _apply_ag_display_rules(ag_df: pd.DataFrame, processed: pd.DataFrame) -> pd.DataFrame:
    if ag_df.empty:
        return ag_df

    formatted = ag_df.copy()
    long_gap_mask = processed.get("isLongGap", pd.Series(0, index=formatted.index)).fillna(0).astype(int).eq(1)
    target_columns = [col for col in formatted.columns if col not in AG_PROTECTED_COLUMNS]

    # For non-coordinate/identifier columns, long-gap rows must remain NaN.
    if long_gap_mask.any():
        for col in target_columns:
            formatted[col] = formatted[col].astype("object")
            formatted.loc[long_gap_mask, col] = np.nan

    # Non-long-gap NaN values should be blank.
    for col in target_columns:
        series = formatted[col]
        blank_mask = series.isna() & ~long_gap_mask
        if blank_mask.any():
            formatted[col] = series.astype("object")
            formatted.loc[blank_mask, col] = ""

    # Change-based metrics are blank on the first frame.
    first_idx = formatted.index[0]
    if not bool(long_gap_mask.iloc[0]):
        for col in AG_CHANGE_METRIC_COLUMNS:
            if col in formatted.columns:
                formatted[col] = formatted[col].astype("object")
                formatted.at[first_idx, col] = ""

    # Enter/Out should be blank where the value is exactly zero.
    if "Enter/Out" in formatted.columns:
        event_series = formatted["Enter/Out"]
        numeric_events = pd.to_numeric(event_series, errors="coerce")
        zero_mask = numeric_events.eq(0.0) & ~long_gap_mask
        if zero_mask.any():
            formatted["Enter/Out"] = event_series.astype("object")
            formatted.loc[zero_mask, "Enter/Out"] = ""

    return formatted


def _write_with_metadata(path: Path, metadata_rows: List[List[Any]], df: pd.DataFrame) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        for row in metadata_rows:
            writer.writerow(row)
        df.to_csv(f, index=False, na_rep="NaN")


def _write_event_timing_csv(path: Path, features: pd.DataFrame) -> None:
    rows = _event_timing_rows(features)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["event", "in(frame)", "out(frame)"])
        writer.writeheader()
        writer.writerows(rows)


def _event_timing_rows(features: pd.DataFrame) -> List[Dict[str, int]]:
    if features.empty:
        return []
    frames = features["frame"].astype(int).to_numpy()
    transitions = features.get("eventTransition", pd.Series(0, index=features.index)).fillna(0).astype(int).to_numpy()
    zone = features.get("eventZoneFlag", pd.Series(0, index=features.index)).fillna(0).astype(int).to_numpy()
    open_in: int | None = 0 if int(zone[0]) == 1 else None
    rows: List[Dict[str, int]] = []
    for idx, flag in enumerate(transitions):
        if flag > 0:
            if open_in is None:
                open_in = 0 if idx == 0 else int(frames[idx])
        elif flag < 0 and open_in is not None:
            rows.append({"event": len(rows) + 1, "in(frame)": open_in, "out(frame)": int(frames[idx])})
            open_in = None
    if open_in is not None:
        rows.append({"event": len(rows) + 1, "in(frame)": open_in, "out(frame)": int(frames[-1])})
    return rows


def _write_zone_summary(path: Path, source_name: str, stats: Dict[str, Any]) -> None:
    row = {
        "fileName": source_name,
        "eventCount": stats.get("eventCount", 0),
        "timeSeconds": stats.get("zoneTimeSeconds", 0.0),
        "firstTouchSeconds": stats.get("firstTouchSeconds") if stats.get("firstTouchSeconds") is not None else "",
        "secondTouchSeconds": stats.get("secondTouchSeconds") if stats.get("secondTouchSeconds") is not None else "",
    }
    pd.DataFrame([row]).to_csv(path, index=False)


def _build_metadata_rows(
    csv_path: Path,
    config: AnalysisConfig,
    created_time: str | None = None,
    original_filename: str | None = None,
    stats: Dict[str, Any] | None = None,
) -> List[List[Any]]:
    # A1: filename, B1: creation time
    first_row = [original_filename or csv_path.name]
    if created_time:
        first_row.append(created_time)
    rows: List[List[Any]] = [first_row]
    conversion = 1.0 / config.pixel_per_mm
    rows.append(["Scaling Factor", conversion, "mm/pix"])

    tank_meta = _tank_metadata(config)
    if tank_meta:
        rows.append(
            [
                "Border(pix)",
                tank_meta["border"],
                "Center(pix)",
                tank_meta["center"],
                "Bottom(pix)",
                tank_meta["bottom"],
                "Left(pix)",
                tank_meta["left"],
            ]
        )
    # Grid divisions in metadata: rectangle → X/Y, circle → Radial/Angular.
    if config.tank_shape == "CIRCLE":
        rows.append(
            [
                "Radial Divisions",
                config.circle_radial_divisions,
                "Angular Divisions",
                config.circle_angular_divisions,
            ]
        )
    else:
        rows.append(
            [
                "X Divisions",
                config.square_x_divisions,
                "Y Divisions",
                config.square_y_divisions,
            ]
        )
    rows.append(
        [
            "Smoothing",
            "ON" if config.smoothing_enabled else "OFF",
            "Smoothing Window",
            config.smoothing_window,
            "Window Unit",
            config.smoothing_window_unit,
            "Sigma",
            config.smoothing_sigma,
        ]
    )
    if stats and config.smoothing_enabled:
        rows.append(
            [
                "Freezing Seconds",
                stats.get("freezingSeconds"),
                "Freezing Count",
                stats.get("freezingCount"),
                "Freezing Mean Duration",
                stats.get("freezingMeanDuration"),
            ]
        )
    if stats and stats.get("activePhaseVelocity") is not None:
        rows.append(
            [
                ACTIVE_PHASE_VELOCITY_LABEL,
                stats.get("activePhaseVelocity"),
            ]
        )
    rows.extend(_analysis_setting_rows(config))
    return rows


def _decimal_setting(value: float, digits: int | None = None) -> str:
    """Write a setting as a decimal.

    Zone Definition passes digits=3 so 1/2 is 0.5 and 1/3 is 0.333.
    Other settings keep a round-trip decimal, so 0.0001 is not recorded as 0.
    """
    if digits is None:
        text = format(Decimal(str(value)), "f")
    else:
        text = f"{float(value):.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _analysis_setting_rows(config: AnalysisConfig) -> List[List[Any]]:
    rows: List[List[Any]] = []
    if config.rectangle_tank:
        tank = config.rectangle_tank
        rows.append(
            [
                "Border Left(pix)",
                _decimal_setting(tank.left),
                "Border Right(pix)",
                _decimal_setting(tank.right),
                "Border Top(pix)",
                _decimal_setting(tank.top),
                "Border Bottom(pix)",
                _decimal_setting(tank.bottom),
            ]
        )
    elif config.circle_tank:
        circle = config.circle_tank
        rows.append(
            [
                "Border Center X(pix)",
                _decimal_setting(circle.center_x),
                "Border Center Y(pix)",
                _decimal_setting(circle.center_y),
                "Border Diameter(pix)",
                _decimal_setting(circle.diameter),
            ]
        )
    zone_ratio = _zone_ratio(config)
    end_sec = config.end_time_sec_total
    if end_sec is None:
        end_sec = MAX_ANALYSIS_SECONDS
    end_sec = min(float(end_sec), MAX_ANALYSIS_SECONDS)
    rows.append(
        [
            "Frame Rate",
            config.frame_rate,
            "Outlier Threshold(mm)",
            _decimal_setting(config.outlier_threshold_mm),
            "Long-term Missing Data Threshold(frame)",
            "" if config.long_gap_threshold_frames is None else config.long_gap_threshold_frames,
            "Zone Duration Threshold(frame)",
            config.event_judge_frames,
            "Zone Definition",
            _decimal_setting(zone_ratio, digits=3),
            "Analysis Start(s)",
            _decimal_setting(config.start_time_sec_total),
            "Analysis End(s)",
            _decimal_setting(end_sec),
        ]
    )
    if config.smoothing_enabled:
        rows.append(
            [
                "Instantaneous Rate of Freezing Exclusion(mm/s)",
                _decimal_setting(config.freezing_distance_mm),
                "Freeze Exclusion Duration(s)",
                _decimal_setting(config.freezing_duration_sec),
            ]
        )
    return rows


def _zone_ratio(config: AnalysisConfig) -> float:
    return min(max(config.event_area_b / config.event_area_a, 0.0), 1.0)


def _tank_metadata(config: AnalysisConfig) -> Dict[str, float] | None:
    if config.rectangle_tank:
        bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
        # NNT Border(pix) is the event line, not Revised Y's zero.
        # Revised Y still uses the top/bottom midpoint in _reference_center_border_mm.
        if config.test_type == "NNT":
            border_mm = bounds["top"] + (bounds["bottom"] - bounds["top"]) * _zone_ratio(config)
        else:
            border_mm = (bounds["top"] + bounds["bottom"]) / 2
        return {
            "border": border_mm * config.pixel_per_mm,
            "center": ((bounds["left"] + bounds["right"]) / 2) * config.pixel_per_mm,
            "bottom": bounds["bottom"] * config.pixel_per_mm,
            "left": bounds["left"] * config.pixel_per_mm,
        }
    if config.circle_tank:
        circle = config.circle_tank
        center_x = circle.center_x - config.origin_x
        center_y = circle.center_y - config.origin_y
        radius = circle.diameter / 2
        return {
            "border": center_y,
            "center": center_x,
            "bottom": center_y + radius,
            "left": center_x - radius,
        }
    return None


def _compute_top_signals(df: pd.DataFrame, config: AnalysisConfig) -> Dict[str, pd.Series]:
    base_top = _zone_mask(df, config)
    judge_frames = max(int(config.event_judge_frames), 1)
    signals = _replicate_vba_top_logic(base_top, judge_frames)
    cumulative_seconds = np.cumsum(signals["revised_top"]) / config.frame_rate

    return {
        "base_top": pd.Series(base_top, index=df.index),
        "stable_top": pd.Series(signals["revised_top"], index=df.index),
        "events": pd.Series(signals["events"], index=df.index),
        "first_touch": pd.Series(signals["first_touch"], index=df.index),
        "second_touch": pd.Series(signals["second_touch"], index=df.index),
        "cumulative_seconds": pd.Series(cumulative_seconds, index=df.index),
    }


def _zone_mask(df: pd.DataFrame, config: AnalysisConfig) -> np.ndarray:
    ratio = _zone_ratio(config)
    if config.test_type == "OFT":
        center = _oft_center_radius_mm(config)
        if center is not None:
            center_x_mm, center_y_mm, radius_mm = center
            target_radius = radius_mm * ratio
            valid = df["xMm"].notna() & df["yMm"].notna()
            distance = np.sqrt((df["xMm"] - center_x_mm) ** 2 + (df["yMm"] - center_y_mm) ** 2)
            in_circle = distance <= target_radius
            if config.tank_shape == "RECTANGLE" and config.rectangle_tank:
                bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
                in_tank = df["xMm"].between(bounds["left"], bounds["right"]) & df["yMm"].between(
                    bounds["top"], bounds["bottom"]
                )
                in_circle = in_circle & in_tank
            base = pd.Series(np.nan, index=df.index, dtype=float)
            base.loc[valid] = in_circle.loc[valid].astype(int)
            return base.ffill().bfill().fillna(0).astype(int).to_numpy()

    threshold = _top_threshold(df, config)
    valid = df["yMm"].notna()
    base = pd.Series(np.nan, index=df.index, dtype=float)
    base.loc[valid] = (df.loc[valid, "yMm"] <= threshold).astype(int)
    return base.ffill().bfill().fillna(0).astype(int).to_numpy()


def _oft_center_radius_mm(config: AnalysisConfig) -> tuple[float, float, float] | None:
    if config.circle_tank:
        circle = config.circle_tank
        center_x_mm = (circle.center_x - config.origin_x) / config.pixel_per_mm
        center_y_mm = (circle.center_y - config.origin_y) / config.pixel_per_mm
        radius_mm = (circle.diameter / 2) / config.pixel_per_mm
        return center_x_mm, center_y_mm, radius_mm
    if config.rectangle_tank:
        bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
        center_x_mm = (bounds["left"] + bounds["right"]) / 2
        center_y_mm = (bounds["top"] + bounds["bottom"]) / 2
        width = bounds["right"] - bounds["left"]
        height = bounds["bottom"] - bounds["top"]
        radius_mm = math.hypot(width, height) / 2
        return center_x_mm, center_y_mm, radius_mm
    return None


def _top_threshold(df: pd.DataFrame, config: AnalysisConfig) -> float:
    if config.test_type == "NNT" and config.rectangle_tank:
        bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
        return bounds["top"] + (bounds["bottom"] - bounds["top"]) * _zone_ratio(config)
    return float(df["yMm"].quantile(0.3))


def _replicate_vba_top_logic(base_top: np.ndarray, judge: int) -> Dict[str, np.ndarray]:
    """Validate zone stays the way the original Excel macro does.

    An entry counts when the fish stays in the zone for ``judge`` consecutive
    frames, and an exit when it stays out for ``judge`` frames. The last full
    window starts at ``length - judge``. The ``judge - 1`` frames after it are
    too short to validate a new entry or exit, so they keep the state of the
    last validated frame.
    """
    length = len(base_top)
    if length == 0:
        return {
            "revised_top": base_top,
            "events": base_top,
            "first_touch": base_top,
            "second_touch": base_top,
        }
    if length <= judge:
        revised = base_top.astype(int).copy()
        events = np.zeros(length, dtype=int)
        first_touch = np.zeros(length, dtype=int)
        second_touch = np.zeros(length, dtype=int)
        if np.any(revised == 1):
            first_touch[int(np.argmax(revised == 1))] = 1
        return {
            "revised_top": revised,
            "events": events,
            "first_touch": first_touch,
            "second_touch": second_touch,
        }

    revised = np.zeros(length, dtype=int)
    events = np.zeros(length, dtype=int)
    first_touch = np.zeros(length, dtype=int)
    second_touch = np.zeros(length, dtype=int)

    sw = False

    # Special case for the first frame
    if base_top[0] == 1 and length > judge:
        if np.all(base_top[1 : judge + 1] == 1):
            revised[0] = 1
            events[0] = 1
            sw = True
            # A valid stay from the first frame counts as the first touch
            first_touch[0] = 1

    last_window_start = length - judge
    for t in range(1, last_window_start + 1):
        prev = revised[t - 1]
        curr = base_top[t]

        if not sw:
            if prev == curr:
                route = 1
            else:
                route = 3
        else:
            if prev == curr:
                route = 2
            else:
                route = 4

        if route in (1, 2):
            revised[t] = prev
            continue

        window = base_top[t : t + judge]
        if route == 3:
            if np.all(window == 1):
                revised[t : t + judge] = 1
                events[t] = 1
                sw = True
                if first_touch.sum() == 0:
                    first_touch[t] = 1
                elif second_touch.sum() == 0:
                    second_touch[t] = 1
            else:
                revised[t] = prev
        elif route == 4:
            if np.all(window == 0):
                revised[t : t + judge] = 0
                events[t] = -1
                sw = False
            else:
                revised[t] = prev

    revised[last_window_start + 1 :] = revised[last_window_start]

    return {
        "revised_top": revised,
        "events": events,
        "first_touch": first_touch,
        "second_touch": second_touch,
    }


def _rotation_pivot_px(config: AnalysisConfig) -> tuple[float, float]:
    """Point the Degree correction turns about, in input pixels.

    A rectangle tank turns about its lower-left corner (Left, Bottom), as in the
    original deg input definition. Otherwise the input origin is the pivot.
    """
    if config.rectangle_tank:
        return config.rectangle_tank.left, config.rectangle_tank.bottom
    return config.origin_x, config.origin_y


def _rotate_to_analysis_px(x: Any, y: Any, config: AnalysisConfig) -> tuple[Any, Any]:
    """Rotate input pixels (floats or Series) by Degree, then shift by the origin.

    The pivot keeps its position, so Degree 90 leaves every point where it was.
    """
    # The original Excel VBA always applied (deg - 90) to the ImageJ angle.
    # Apply the same conversion to keep the rotation direction compatible.
    rad = math.radians(config.rotation_deg - 90)
    cos_r = math.cos(rad)
    sin_r = math.sin(rad)
    pivot_x, pivot_y = _rotation_pivot_px(config)
    x_shift = x - pivot_x
    y_shift = y - pivot_y
    x_rot = x_shift * cos_r - y_shift * sin_r + pivot_x - config.origin_x
    y_rot = x_shift * sin_r + y_shift * cos_r + pivot_y - config.origin_y
    return x_rot, y_rot


def _rectangle_bounds_mm(rect: TankRectangle, config: AnalysisConfig) -> Dict[str, float]:
    """Tank frame after the Degree correction, in mm.

    Left and Bottom are the lower-left corner of the tilted tank, Top is its
    upper-left y and Right its lower-right x, as in the original deg input
    definition. On a tilted tank, Right - Left and Bottom - Top are the side
    lengths times cos(Degree - 90), so dividing by it gives the sides back.
    The lower-left corner is the pivot, so the frame grows right and up from it.
    """
    cos_r = math.cos(math.radians(config.rotation_deg - 90))
    corner_x, corner_y = _rotate_to_analysis_px(rect.left, rect.bottom, config)
    width = (rect.right - rect.left) / cos_r
    height = (rect.bottom - rect.top) / cos_r
    return {
        "left": corner_x / config.pixel_per_mm,
        "right": (corner_x + width) / config.pixel_per_mm,
        "top": (corner_y - height) / config.pixel_per_mm,
        "bottom": corner_y / config.pixel_per_mm,
    }


def _compute_course_features(dx: pd.Series, dy: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    length = len(dx)
    dx_vals = dx.to_numpy()
    dy_vals = dy.to_numpy()
    displacement = np.sqrt(dx_vals**2 + dy_vals**2)

    cos_theta = np.zeros(length)
    sin_theta = np.zeros(length)
    nonzero = displacement > 0
    cos_theta[nonzero] = dx_vals[nonzero] / displacement[nonzero]
    sin_theta[nonzero] = dy_vals[nonzero] / displacement[nonzero]

    course = np.array(["" for _ in range(length)], dtype=object)
    course_angle = np.zeros(length)
    course_arg = np.zeros(length)

    for idx in range(1, length - 1):
        ax = dx_vals[idx]
        ay = dy_vals[idx]
        bx = dx_vals[idx + 1]
        by = dy_vals[idx + 1]

        # Skip missing data (preserve empty course for NaN values)
        if ax == 0 and ay == 0:
            continue
        
        # Check for NaN values (missing/outlier frames)
        if math.isnan(ax) or math.isnan(ay):
            # Preserve NaN in angle and argument to distinguish from true zero movement
            course_angle[idx] = math.nan
            course_arg[idx] = math.nan
            continue  # Leave course[idx] as empty string

        # Angle in radians (3 o'clock = 0)
        angle_radians = math.atan2(ay, ax)  # Note: atan2(y, x) for correct orientation
        
        # Course determination based on radian ranges
        # Right: -90° < angle < 90° (excluding exact boundaries)
        if -math.pi/2 < angle_radians < math.pi/2:
            name = "Right"
        else:
            name = "Left"

        course[idx] = name
        # Store angle in radians as per specification
        course_angle[idx] = angle_radians

        if bx == 0 and by == 0:
            continue
        
        # Check for NaN in next movement vector
        if math.isnan(bx) or math.isnan(by):
            course_arg[idx] = math.nan  # Preserve NaN for missing next movement
            continue
        
        # Argument calculation using VBA-compatible formula
        dot_product = ax * bx + ay * by
        norm_a = math.hypot(ax, ay)
        norm_b = math.hypot(bx, by)
        if norm_a == 0 or norm_b == 0:
            continue
        
        # Normalize dot product and clamp for acos (preventing domain errors)
        cosine = max(min(dot_product / (norm_a * norm_b), 1.0), -1.0)
        course_arg[idx] = math.acos(cosine)  # Output in radians

    return (
        pd.Series(cos_theta, index=dx.index),
        pd.Series(sin_theta, index=dx.index),
        pd.Series(course, index=dx.index, dtype=object),
        pd.Series(course_angle, index=dx.index),
        pd.Series(course_arg, index=dx.index),
    )


def _compute_regions(df: pd.DataFrame, config: AnalysisConfig) -> Dict[str, pd.Series]:
    if config.rectangle_tank and config.tank_shape == "RECTANGLE":
        bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
        region_x = _bucketize(
            df["xMm"], bounds["left"], bounds["right"], segments=config.square_x_divisions
        )
        region_y = _bucketize(
            df["yMm"], bounds["top"], bounds["bottom"], segments=config.square_y_divisions
        )
        return {
            "regionX": region_x,
            "regionY": region_y,
            "regionId": pd.Series([pd.NA] * len(df)),
            "regionRadial": pd.Series([pd.NA] * len(df)),
            "regionAngular": pd.Series([pd.NA] * len(df)),
        }

    if config.circle_tank and config.tank_shape == "CIRCLE":
        circle = config.circle_tank
        center_x = (circle.center_x - config.origin_x) / config.pixel_per_mm
        center_y = (circle.center_y - config.origin_y) / config.pixel_per_mm
        radius = (circle.diameter / 2) / config.pixel_per_mm
        valid = df["xMm"].notna() & df["yMm"].notna()
        region_ids = pd.Series(pd.NA, index=df.index, dtype="Int64")
        if valid.any():
            # Keep 3 o'clock as sector start, but increase sector IDs counterclockwise.
            # Screen coordinates use +Y downward, so invert dy for CCW angle progression.
            angles = np.degrees(
                np.arctan2(-(df.loc[valid, "yMm"] - center_y), df.loc[valid, "xMm"] - center_x)
            ) % 360
            bins = np.linspace(0, 360, num=config.circle_angular_divisions + 1)
            digitized = np.digitize(angles, bins, right=False)
            digitized = ((digitized - 1) % config.circle_angular_divisions) + 1
            region_ids.loc[valid] = pd.Series(digitized, index=df.index[valid], dtype="Int64")
        distance = np.sqrt((df["xMm"] - center_x) ** 2 + (df["yMm"] - center_y) ** 2)
        radial = _bucketize(distance, 0.0, radius, segments=config.circle_radial_divisions)
        return {
            "regionX": pd.Series([pd.NA] * len(df)),
            "regionY": pd.Series([pd.NA] * len(df)),
            "regionId": region_ids,
            "regionRadial": radial,
            "regionAngular": region_ids.copy(),
        }

    return {
        "regionX": pd.Series([pd.NA] * len(df)),
        "regionY": pd.Series([pd.NA] * len(df)),
        "regionId": pd.Series([pd.NA] * len(df)),
        "regionRadial": pd.Series([pd.NA] * len(df)),
        "regionAngular": pd.Series([pd.NA] * len(df)),
    }


def _bucketize(series: pd.Series, start: float, end: float, segments: int) -> pd.Series:
    span = max(end - start, 1e-6)
    normalized = (series - start) / span
    normalized = normalized.clip(0, 0.999999)
    indices = pd.Series(pd.NA, index=series.index, dtype="Int64")
    valid = normalized.notna()
    if valid.any():
        bucketed = (normalized.loc[valid] * segments).astype(int) + 1
        indices.loc[valid] = bucketed.clip(1, segments).astype("Int64")
    return indices


def _aggregate(features: pd.DataFrame, config: AnalysisConfig) -> Dict[int, pd.DataFrame]:
    summaries: Dict[int, pd.DataFrame] = {}
    for minutes in sorted(config.aggregation_minutes):
        window_sec = minutes * 60
        frames_per_window = window_sec * config.frame_rate
        frame_offset = features["frame"] - features["frame"].iloc[0]
        index_series = (frame_offset // frames_per_window).astype(int)
        windowed = features.assign(window=index_series)
        grouped = windowed.groupby("window", as_index=False)
        summary = grouped.agg(
            windowStartSec=("timeSec", "min"),
            windowEndSec=("timeSec", "max"),
            frameCount=("frame", "count"),
            averageVelocity=("velocityMmPerSec", "mean"),
            maxVelocity=("velocityMmPerSec", "max"),
            cumulativeDistance=("displacementMm", "sum"),
            topStayFrames=("eventZoneFlag", "sum"),
            outlierCount=("isOutlier", "sum"),
            interpolatedRatio=("isInterpolated", "mean"),
            meanAcceleration=("accelerationMmPerSec2", "mean"),
        )
        summary["topStaySeconds"] = summary["topStayFrames"] / config.frame_rate
        summary = summary.drop(columns=["topStayFrames"])
        summary["isCompleteWindow"] = summary["frameCount"] >= frames_per_window
        summaries[minutes] = summary
    return summaries


def _build_stats(features: pd.DataFrame, frame_rate: int) -> Dict[str, Any]:
    # Sum skips long-gap NaN, so a range ending in a gap still reports the last Acm. Distance.
    total_distance = float(features["displacementMm"].sum()) if not features.empty else 0.0
    total_analysis_seconds = float(features["timeSec"].iloc[-1]) if not features.empty else 0.0
    long_gap_frames = int(features["isLongGap"].sum())
    valid_duration_seconds = max(total_analysis_seconds - (long_gap_frames / frame_rate), 0.0)
    stats = {
        "averageVelocity": float(features["velocityMmPerSec"].mean()),
        "maxVelocity": float(features["velocityMmPerSec"].max()),
        "totalDistance": total_distance,
        "totalAnalysisSeconds": total_analysis_seconds,
        "validDurationSeconds": valid_duration_seconds,
        "topStaySeconds": float(features["eventZoneFlag"].sum() / frame_rate),
        "outlierCount": int(features["isOutlier"].sum()),
        "longGapFrames": long_gap_frames,
        "longGapInTimeFrames": int(((features["eventZoneFlag"] == 1) & (features["isLongGap"] == 1)).sum()),
    }
    event_count = int((features.get("eventTransition", pd.Series(dtype=int)) > 0).sum())
    time_seconds = stats["topStaySeconds"]
    first_touch_series = features.loc[features.get("firstTouch", pd.Series(dtype=int)) == 1, "timeSec"]
    first_touch = float(first_touch_series.iloc[0]) if not first_touch_series.empty else None
    second_touch_series = features.loc[features.get("secondTouch", pd.Series(dtype=int)) == 1, "timeSec"]
    second_touch = float(second_touch_series.iloc[0]) if not second_touch_series.empty else None
    stats.update(
        {
            "eventCount": event_count,
            "zoneTimeSeconds": time_seconds,
            "firstTouchSeconds": first_touch,
            "secondTouchSeconds": second_touch,
        }
    )
    return stats


def _log_processing_summary(
    logger: logging.Logger,
    *,
    source: str,
    total_frames: int,
    missing_frames: int,
    long_gap_frames: int,
    outliers: int,
    top_events: int,
) -> None:
    logger.info("=== Processing summary ===")
    logger.info("Input file: %s", source)
    logger.info("Total frames: %s", total_frames)
    logger.info("Missing frames: %s", missing_frames)
    logger.info("Long-gap frames: %s", long_gap_frames)
    logger.info("Outlier frames: %s", outliers)
    logger.info("Zone enter/exit events: %s", top_events)
