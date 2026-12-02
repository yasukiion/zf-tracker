"""Gaussian smoothing and freezing detection.

Smoothing defaults to OFF so output matches the unsmoothed baseline.
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from .schemas import AnalysisConfig


def apply_gaussian_segments(
    coords: pd.DataFrame,
    long_gap_mask: pd.Series,
    config: AnalysisConfig,
) -> pd.DataFrame:
    """Smooth xMm/yMm on contiguous valid segments only.

    Never smooths across long gaps. Window size (sec or frame) + dimensionless sigma.
    """
    if not config.smoothing_enabled:
        return coords
    sigma = float(config.smoothing_sigma)
    window_frames = _window_in_frames(config)
    if sigma <= 0 or window_frames < 2:
        return coords
    filled = coords.copy()
    valid = ~long_gap_mask.to_numpy() & filled["xMm"].notna().to_numpy() & filled["yMm"].notna().to_numpy()
    for start, end in _contiguous_ranges(valid):
        if end - start < 2:
            continue
        filled.iloc[start:end, filled.columns.get_loc("xMm")] = _gaussian_1d(
            filled["xMm"].iloc[start:end].to_numpy(dtype=float),
            sigma,
            window_frames,
        )
        filled.iloc[start:end, filled.columns.get_loc("yMm")] = _gaussian_1d(
            filled["yMm"].iloc[start:end].to_numpy(dtype=float),
            sigma,
            window_frames,
        )
    return filled


def attach_freezing(
    features: pd.DataFrame,
    config: AnalysisConfig,
    processed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach freezing flags and Active Phase Velocity stats.

    Smoothing ON: Instantaneous Rate on smoothed coordinates, then Is Freezing.
    Smoothing OFF: no Is Freezing column, and APV does not exclude freeze bouts.
    """
    df = features.copy()
    n = len(df)
    is_freezing = np.zeros(n, dtype=int)
    if config.smoothing_enabled and n:
        is_freezing, freeze_stats = _detect_freezing(df, config, processed)
        df["isFreezing"] = is_freezing
        df.attrs["freezing_ran"] = True
        stats = dict(freeze_stats)
    else:
        df.attrs["freezing_ran"] = False
        stats = _empty_freezing_stats()

    stats["activePhaseVelocity"] = _active_phase_velocity(df, is_freezing, config.frame_rate)
    df.attrs["freezing_stats"] = stats
    return df


def freezing_stats_from_features(features: pd.DataFrame) -> Dict[str, Any]:
    return dict(features.attrs.get("freezing_stats") or _empty_freezing_stats())


def _window_in_frames(config: AnalysisConfig) -> int:
    if config.smoothing_window_unit == "sec":
        return max(1, int(round(float(config.smoothing_window) * config.frame_rate)))
    return max(1, int(round(float(config.smoothing_window))))


def _gaussian_1d(values: np.ndarray, sigma: float, window_frames: int) -> np.ndarray:
    # scipy.ndimage.gaussian_filter1d equivalent (nearest, window-capped truncate).
    max_radius = max(1, window_frames // 2)
    radius = max(1, min(int(math.ceil(float(sigma) * 4.0)), max_radius))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / max(float(sigma), 1e-6)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _contiguous_ranges(valid: np.ndarray) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(valid):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            ranges.append((start, idx))
            start = None
    if start is not None:
        ranges.append((start, len(valid)))
    return ranges


def _instantaneous_half_frames(frame_rate: int) -> int:
    """Frames covering 1/6 second on each side of the current frame."""
    return int(round(float(frame_rate) / 6.0))


def _detect_freezing(
    df: pd.DataFrame,
    config: AnalysisConfig,
    processed: pd.DataFrame | None = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Instantaneous Rate from the chord across ±1/6 second.

    Speed = straight-line distance between those endpoints / the time between them
    (10 frame steps, 1/3 s, at 30 fps). A frame is a candidate when that speed is
    at or below the threshold. A candidate run becomes freezing only after it
    lasts at least Freeze Exclusion Duration. Frames without a full window,
    and long-gap frames, are not candidates.
    Coordinates are the smoothed values from before long gaps are set back to NaN.
    """
    n = len(df)
    is_freezing = np.zeros(n, dtype=int)
    source = processed if processed is not None else df
    if "xMmFreeze" in source.columns and "yMmFreeze" in source.columns:
        x = source["xMmFreeze"].to_numpy(dtype=float)
        y = source["yMmFreeze"].to_numpy(dtype=float)
    else:
        x = source["xMm"].to_numpy(dtype=float)
        y = source["yMm"].to_numpy(dtype=float)
    long_gap = df.get("isLongGap", pd.Series(0, index=df.index)).fillna(0).to_numpy() == 1
    half = _instantaneous_half_frames(int(config.frame_rate))
    thresh = float(config.freezing_distance_mm)
    candidates = np.zeros(n, dtype=bool)
    if half >= 1 and n > 2 * half:
        dt = (2 * half) / float(config.frame_rate)
        for i in range(half, n - half):
            if long_gap[i]:
                continue
            x0, y0 = x[i - half], y[i - half]
            x1, y1 = x[i + half], y[i + half]
            if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
                continue
            speed = math.hypot(x1 - x0, y1 - y0) / dt
            # Inclusive. A few ulps above the threshold are the same speed.
            if speed <= thresh + 1e-6:
                candidates[i] = True

    min_seconds = float(config.freezing_duration_sec)
    start = None
    for i, flag in enumerate(candidates):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if (i - start) / float(config.frame_rate) >= min_seconds - 1e-9:
                is_freezing[start:i] = 1
            start = None
    if start is not None and (n - start) / float(config.frame_rate) >= min_seconds - 1e-9:
        is_freezing[start:] = 1

    bouts = _freezing_bouts(is_freezing, int(config.frame_rate))
    stats = {
        "freezingSeconds": float(is_freezing.sum() / config.frame_rate),
        "freezingCount": len(bouts),
        "freezingMeanDuration": float(sum(bouts) / len(bouts)) if bouts else 0.0,
    }
    return is_freezing, stats


def _freezing_bouts(flags: np.ndarray, frame_rate: int) -> list[float]:
    # Bouts are consecutive isFreezing==1 runs; duration = frames / fps.
    bouts: list[float] = []
    run = 0
    for flag in flags:
        if flag:
            run += 1
        elif run:
            bouts.append(run / frame_rate)
            run = 0
    if run:
        bouts.append(run / frame_rate)
    return bouts


def _active_phase_velocity(
    features: pd.DataFrame,
    is_freezing: np.ndarray,
    frame_rate: int,
) -> float | None:
    """Non-freezing distance / non-freezing time."""
    if len(features) == 0:
        return None
    long_gap = (
        features.get("isLongGap", pd.Series(0, index=features.index)).fillna(0).astype(int).to_numpy()
    )
    x = features["xMm"].to_numpy(dtype=float)
    y = features["yMm"].to_numpy(dtype=float)
    displacement = features["displacementMm"].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    active = (is_freezing == 0) & (long_gap == 0) & finite
    interval_mask = np.zeros(len(features), dtype=bool)
    if len(features) > 1:
        interval_mask[1:] = active[:-1] & active[1:] & np.isfinite(displacement[1:])
    duration = float(interval_mask.sum() / max(frame_rate, 1))
    if duration <= 0:
        return 0.0
    distance = float(np.sum(displacement[interval_mask]))
    return distance / duration


def _empty_freezing_stats() -> Dict[str, Any]:
    return {
        "freezingSeconds": None,
        "freezingCount": None,
        "freezingMeanDuration": None,
        "activePhaseVelocity": None,
    }
