import numpy as np
import pandas as pd

from app.schemas import AnalysisConfig, TankRectangle
from app.services import _apply_transforms, _build_stats, _compute_features, _replicate_vba_top_logic

JUDGE = 30


def zone_flags(length: int, inside: range) -> np.ndarray:
    flags = np.zeros(length, dtype=int)
    flags[list(inside)] = 1
    return flags


def test_stay_for_whole_recording_counts_every_frame():
    signals = _replicate_vba_top_logic(np.ones(300, dtype=int), JUDGE)

    assert int(signals["revised_top"].sum()) == 300
    assert int((signals["events"] == 1).sum()) == 1
    assert int(signals["first_touch"][0]) == 1


def test_entry_in_last_full_window_is_counted():
    signals = _replicate_vba_top_logic(zone_flags(60, range(30, 60)), JUDGE)

    assert int(signals["events"][30]) == 1
    assert int(signals["first_touch"][30]) == 1
    assert int(signals["revised_top"].sum()) == 30


def test_entry_shorter_than_judge_at_end_is_not_counted():
    signals = _replicate_vba_top_logic(zone_flags(60, range(31, 60)), JUDGE)

    assert int((signals["events"] == 1).sum()) == 0
    assert int(signals["revised_top"].sum()) == 0


def test_exit_in_last_full_window_is_counted():
    signals = _replicate_vba_top_logic(zone_flags(100, range(0, 70)), JUDGE)

    assert int(signals["events"][70]) == -1
    assert int(signals["revised_top"].sum()) == 70


def test_exit_shorter_than_judge_at_end_keeps_the_stay():
    signals = _replicate_vba_top_logic(zone_flags(100, range(0, 90)), JUDGE)

    assert int((signals["events"] == -1).sum()) == 0
    assert int(signals["revised_top"].sum()) == 100


def test_accumulated_duration_ends_at_summary_time_in_zone():
    df = pd.DataFrame({"frame": list(range(10)), "x": [0.0] * 10, "y": [10.0] * 10})
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=1,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
        event_judge_frames=3,
        event_area_a=2,
        event_area_b=1,
    )

    features = _compute_features(_apply_transforms(df, config), config)
    stats = _build_stats(features, config.frame_rate)

    assert stats["topStaySeconds"] == 10.0
    assert float(features["topStaySeconds"].iloc[-1]) == 10.0
