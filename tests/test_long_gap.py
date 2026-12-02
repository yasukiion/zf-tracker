import math

import pandas as pd
import pytest

from app.schemas import AnalysisConfig, TankRectangle
from app.services import _apply_transforms, _build_ag_dataframe, _build_stats, _compute_features, _compute_regions, _slice_time_range


def make_config() -> AnalysisConfig:
    return AnalysisConfig(
        test_type="NNT",
        frame_rate=2,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
    )


def test_long_gap_frames_not_marked_as_interpolated():
    df = pd.DataFrame(
        {
            "frame": list(range(9)),
            "x": [0.0, 1.0, float("nan"), float("nan"), 5.0, 6.0, float("nan"), 7.0, 8.0],
            "y": [0.0] * 9,
        }
    )
    config = make_config()

    processed = _apply_transforms(df, config)

    long_gap_frames = processed[processed["frame"].isin([2, 3])]
    assert long_gap_frames["isLongGap"].eq(1).all()
    assert long_gap_frames["wasInterpolated"].eq(0).all()
    assert long_gap_frames["xMm"].isna().all()
    assert long_gap_frames["yMm"].isna().all()

    short_gap_frame = processed[processed["frame"] == 6]
    assert short_gap_frame["isLongGap"].eq(0).all()
    assert short_gap_frame["wasInterpolated"].eq(1).all()

    features = _compute_features(processed, config)

    assert features.loc[features["frame"].isin([2, 3]), "isInterpolated"].eq(0).all()
    assert features.loc[features["frame"] == 6, "isInterpolated"].eq(1).all()
    assert features.loc[features["frame"].isin([2, 3]), "xMm"].isna().all()
    assert features.loc[features["frame"].isin([2, 3]), "yMm"].isna().all()


def test_outlier_is_nanized_before_interpolation_and_spike_is_removed():
    df = pd.DataFrame(
        {
            "frame": list(range(5)),
            "x": [0.0, 1.0, 100.0, 3.0, 4.0],
            "y": [0.0] * 5,
        }
    )
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=2,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=10.0,
        long_gap_threshold_frames=3,
    )

    processed = _apply_transforms(df, config)
    assert processed.loc[processed["frame"] == 2, "isOutlier"].eq(1).all()
    assert processed.loc[processed["frame"] == 2, "xMm"].iloc[0] == 2.0

    features = _compute_features(processed, config)
    assert features.loc[features["frame"] == 2, "isOutlier"].eq(1).all()
    # The velocity spike is gone; the interpolated steps are smooth.
    assert features["velocityXMmPerSec"].max() <= 2.0


def test_blank_long_gap_threshold_treats_all_missing_as_interpolatable():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [0.0, 1.0, float("nan"), float("nan"), 4.0, 5.0],
            "y": [0.0] * 6,
        }
    )
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=2,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=None,
    )

    processed = _apply_transforms(df, config)
    assert processed["isLongGap"].sum() == 0
    assert processed.loc[processed["frame"].isin([2, 3]), "wasInterpolated"].eq(1).all()


def test_zero_long_gap_threshold_rejects_any_missing_value():
    df = pd.DataFrame(
        {
            "frame": list(range(5)),
            "x": [0.0, 1.0, float("nan"), 3.0, 4.0],
            "y": [0.0] * 5,
        }
    )
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=2,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=0,
    )

    with pytest.raises(ValueError, match="long gap threshold is 0"):
        _apply_transforms(df, config)


def test_oft_region_ids_are_na_for_long_gap_frames():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [10.0, 11.0, float("nan"), float("nan"), 14.0, 15.0],
            "y": [10.0, 10.0, float("nan"), float("nan"), 10.0, 10.0],
        }
    )
    config = AnalysisConfig(
        test_type="OFT",
        frame_rate=2,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        circle_tank={"centerX": 10.0, "centerY": 10.0, "diameter": 20.0},
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)

    gap_rows = features[features["frame"].isin([2, 3])]
    assert gap_rows["isLongGap"].eq(1).all()
    assert gap_rows["regionId"].isna().all()
    assert gap_rows["regionAngular"].isna().all()


def test_oft_long_gap_inside_zone_does_not_create_artificial_reentry():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [10.0, 10.0, float("nan"), float("nan"), 10.0, 10.0],
            "y": [10.0, 10.0, float("nan"), float("nan"), 10.0, 10.0],
        }
    )
    config = AnalysisConfig(
        test_type="OFT",
        frame_rate=1,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        circle_tank={"centerX": 10.0, "centerY": 10.0, "diameter": 30.0},
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
        event_area_a=3,
        event_area_b=1,
        event_judge_frames=1,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    stats = _build_stats(features, config.frame_rate)

    # A long gap must not cause an extra re-entry (only the initial entry is allowed).
    assert int((features["eventTransition"] > 0).sum()) == 1
    assert int(features.loc[0, "eventTransition"]) == 1
    assert stats["eventCount"] == 1
    assert stats["longGapInTimeFrames"] == 2


def test_second_touch_is_recorded_after_reentry():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [0.0] * 6,
            "y": [10.0, 10.0, 80.0, 80.0, 10.0, 10.0],
        }
    )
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
        event_judge_frames=1,
        event_area_a=2,
        event_area_b=1,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    stats = _build_stats(features, config.frame_rate)

    assert int(features.loc[0, "firstTouch"]) == 1
    assert int(features.loc[4, "secondTouch"]) == 1
    assert stats["firstTouchSeconds"] == 0.0
    assert stats["secondTouchSeconds"] == 4.0


def test_enter_out_and_in_event_area_change_on_same_frame_for_reentry():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [0.0] * 6,
            "y": [10.0, 10.0, 80.0, 80.0, 10.0, 10.0],
        }
    )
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
        event_judge_frames=1,
        event_area_a=2,
        event_area_b=1,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)

    # Re-entry point should align: no one-frame lead on In Event Area.
    assert int(features.loc[3, "eventZoneFlag"]) == 0
    assert int(features.loc[4, "eventZoneFlag"]) == 1
    assert int(features.loc[4, "eventTransition"]) == 1


def test_initial_entry_is_recorded_on_first_row_when_threshold_is_met():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [0.0] * 6,
            "y": [10.0, 10.0, 10.0, 80.0, 80.0, 80.0],
        }
    )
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
        event_judge_frames=2,
        event_area_a=2,
        event_area_b=1,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    stats = _build_stats(features, config.frame_rate)
    ag_df = _build_ag_dataframe(processed, features, config)

    assert int(features.loc[0, "eventTransition"]) == 1
    assert int(features.loc[0, "firstTouch"]) == 1
    assert stats["eventCount"] == 1
    assert int(ag_df.loc[0, "Enter/Out"]) == 1
    assert ag_df.loc[1, "Enter/Out"] == ""


def test_initial_entry_stays_blank_when_threshold_is_not_met():
    df = pd.DataFrame(
        {
            "frame": list(range(6)),
            "x": [0.0] * 6,
            "y": [10.0, 10.0, 80.0, 80.0, 80.0, 80.0],
        }
    )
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
        event_judge_frames=2,
        event_area_a=2,
        event_area_b=1,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    stats = _build_stats(features, config.frame_rate)
    ag_df = _build_ag_dataframe(processed, features, config)

    assert int((features["eventTransition"] > 0).sum()) == 0
    assert stats["eventCount"] == 0
    assert ag_df.loc[0, "Enter/Out"] == ""
    assert all(value == "" for value in ag_df["Enter/Out"].tolist())


def test_ag_uses_blank_for_first_frame_and_nan_for_long_gap():
    df = pd.DataFrame(
        {
            "frame": list(range(9)),
            "x": [0.0, 1.0, float("nan"), float("nan"), 5.0, 6.0, float("nan"), 7.0, 8.0],
            "y": [0.0] * 9,
        }
    )
    config = make_config()

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    ag_df = _build_ag_dataframe(processed, features, config)

    assert ag_df.loc[0, "Speed"] == ""
    assert ag_df.loc[0, "Enter/Out"] == ""
    assert pd.isna(ag_df.loc[2, "Speed"])
    assert pd.isna(ag_df.loc[2, "In Event Area"])
    assert pd.isna(ag_df.loc[2, "X Pix"])


def test_slice_time_range_trims_nan_edges_after_slicing():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3, 4, 5],
            "x": [0.0, 1.0, float("nan"), float("nan"), 4.0, 5.0],
            "y": [0.0, 0.0, float("nan"), float("nan"), 0.0, 0.0],
        }
    )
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
        start_time_sec_total=2,
        end_time_sec_total=5,
    )

    sliced = _slice_time_range(df, config)
    assert sliced["frame"].tolist() == [4, 5]
    assert sliced.iloc[0][["x", "y"]].notna().all()
    assert sliced.iloc[-1][["x", "y"]].notna().all()


def test_slice_time_range_raises_when_window_has_no_valid_coordinates():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3],
            "x": [0.0, float("nan"), float("nan"), 3.0],
            "y": [0.0, float("nan"), float("nan"), 0.0],
        }
    )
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
        start_time_sec_total=1,
        end_time_sec_total=2,
    )

    with pytest.raises(ValueError, match="no valid coordinates found in analysis time range"):
        _slice_time_range(df, config)


def test_oft_revised_axes_are_center_relative_and_grid_labels_switch():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "x": [100.0, 101.0, 102.0],
            "y": [350.0, 350.0, 350.0],
        }
    )
    config = AnalysisConfig(
        test_type="OFT",
        frame_rate=30,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        circle_tank={"centerX": 350.0, "centerY": 350.0, "diameter": 700.0},
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    ag_df = _build_ag_dataframe(processed, features, config)

    assert ag_df.loc[0, "Revised X Axis"] == pytest.approx(-250.0)
    assert ag_df.loc[0, "Revised Y Axis"] == pytest.approx(0.0)
    assert "Grid Radial" in ag_df.columns
    assert "Grid Angular" in ag_df.columns
    assert "Grid X" not in ag_df.columns
    assert "Grid Y" not in ag_df.columns


def test_oft_grid_angular_is_counterclockwise_from_three_oclock():
    df = pd.DataFrame(
        {
            "xMm": [1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0],
            "yMm": [0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0],
        }
    )
    config = AnalysisConfig(
        test_type="OFT",
        frame_rate=30,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        circle_tank={"centerX": 0.0, "centerY": 0.0, "diameter": 10.0},
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
        circle_radial_divisions=3,
        circle_angular_divisions=8,
    )

    regions = _compute_regions(df, config)
    angular = regions["regionAngular"].astype("Int64").tolist()

    assert angular == [1, 2, 3, 4, 5, 6, 7, 8]


def test_acceleration_uses_frame_diff_formula():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "x": [100.0, 101.0, 102.0],
            "y": [350.0, 350.0, 350.0],
        }
    )
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=30,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=700.0, top=0.0, bottom=700.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)

    assert features.loc[1, "velocityMmPerSec"] == pytest.approx(30.0)
    assert features.loc[1, "accelerationMmPerSec2"] == pytest.approx(900.0)
    assert features.loc[1, "accelerationXMmPerSec2"] == pytest.approx(900.0)
    assert features.loc[1, "accelerationYMmPerSec2"] == pytest.approx(0.0)
    assert features.loc[2, "accelerationMmPerSec2"] == pytest.approx(0.0)
    assert features.loc[2, "accelerationXMmPerSec2"] == pytest.approx(0.0)
    assert features.loc[2, "accelerationYMmPerSec2"] == pytest.approx(0.0)


def test_y_axis_metrics_align_with_revised_y_direction():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "x": [0.0, 1.0, 2.0],
            "y": [10.0, 9.0, 8.0],
        }
    )
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=10,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=2,
    )

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)

    # y decreases on screen coordinates, so revised-y direction movement is positive.
    assert features.loc[1, "deltaYMm"] == pytest.approx(1.0)
    assert features.loc[1, "velocityYMmPerSec"] == pytest.approx(10.0)
    assert features.loc[1, "accelerationYMmPerSec2"] == pytest.approx(100.0)
    assert features.loc[1, "sinTheta"] == pytest.approx(1 / math.sqrt(2))
    assert features.loc[1, "courseAngleDeg"] == pytest.approx(math.pi / 4)

    # Distance/speed magnitudes remain unchanged under Y sign inversion.
    assert features.loc[1, "displacementMm"] == pytest.approx(math.sqrt(2))
    assert features.loc[1, "velocityMmPerSec"] == pytest.approx(math.sqrt(2) * 10)


def test_total_distance_stays_finite_when_range_ends_in_long_gap():
    # The last three frames jump past the outlier threshold, so they end as a long gap.
    df = pd.DataFrame(
        {
            "frame": list(range(8)),
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 60.0, 120.0, 180.0],
            "y": [0.0] * 8,
        }
    )
    config = make_config().model_copy(update={"outlier_threshold_mm": 10.0})

    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    stats = _build_stats(features, config.frame_rate)

    assert features["cumulativeDistanceMm"].iloc[-1] != features["cumulativeDistanceMm"].iloc[-1]  # NaN
    assert stats["totalDistance"] == pytest.approx(features["cumulativeDistanceMm"].dropna().iloc[-1])
    assert stats["totalDistance"] == pytest.approx(4.0)
