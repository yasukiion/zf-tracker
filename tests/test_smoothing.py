"""Gaussian smoothing, freezing, heatmap, and trajectory demo tests."""
import io
import json
import math
import re

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import MAX_ANALYSIS_SECONDS, AnalysisConfig, TankCircle, TankRectangle
from app.services import (
    ACTIVE_PHASE_VELOCITY_LABEL,
    _apply_transforms,
    _build_ag_dataframe,
    _compute_features,
    _compute_regions,
    _slice_time_range,
)
from app.smoothing import attach_freezing
from app.viz import build_viz_payload


@pytest.fixture
def client():
    return TestClient(app)


def _rect_config(**overrides) -> AnalysisConfig:
    payload = dict(
        test_type="NNT",
        frame_rate=10,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=TankRectangle(left=0.0, right=100.0, top=0.0, bottom=100.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        long_gap_threshold_frames=3,
        smoothing_enabled=False,
        smoothing_sigma=1.0,
        freezing_distance_mm=10.0,
        freezing_duration_sec=0.2,
    )
    payload.update(overrides)
    return AnalysisConfig(**payload)


def test_smoothing_off_keeps_coords_and_skips_freezing_column():
    df = pd.DataFrame({"frame": [0, 1, 2, 3], "x": [0.0, 1.0, 2.0, 3.0], "y": [0.0] * 4})
    config = _rect_config(smoothing_enabled=False)
    processed = _apply_transforms(df, config)
    assert processed["xMm"].equals(processed["xMmRaw"])
    features = attach_freezing(_compute_features(processed, config), config)
    assert "isFreezing" not in features.columns
    assert features.attrs["freezing_stats"]["freezingCount"] is None
    assert features.attrs["freezing_stats"]["activePhaseVelocity"] is not None
    ag = _build_ag_dataframe(processed, features, config)
    assert "Is Freezing" not in ag.columns


def test_smoothing_off_still_computes_active_phase_velocity():
    df = pd.DataFrame({"frame": [0, 1, 2, 3], "x": [0.0, 5.0, 10.0, 15.0], "y": [0.0] * 4})
    config = _rect_config(
        smoothing_enabled=False,
        frame_rate=10,
        freezing_distance_mm=1.0,
        freezing_duration_sec=0.2,
    )
    processed = _apply_transforms(df, config)
    features = attach_freezing(_compute_features(processed, config), config)
    assert features.attrs["freezing_stats"]["activePhaseVelocity"] > 0


def test_gaussian_does_not_smooth_across_long_gap():
    df = pd.DataFrame(
        {
            "frame": list(range(8)),
            "x": [0.0, 1.0, float("nan"), float("nan"), float("nan"), 20.0, 21.0, 22.0],
            "y": [0.0] * 8,
        }
    )
    config = _rect_config(smoothing_enabled=True, smoothing_sigma=5.0, long_gap_threshold_frames=3)
    processed = _apply_transforms(df, config)
    long_gap = processed[processed["frame"].isin([2, 3, 4])]
    assert long_gap["xMm"].isna().all()
    left_end = float(processed.loc[processed["frame"] == 1, "xMm"].iloc[0])
    right_start = float(processed.loc[processed["frame"] == 5, "xMm"].iloc[0])
    # If the kernel crossed the gap, the 0/1 segment would be pulled toward 20+.
    assert left_end < 5
    assert right_start > 15


def _freeze_features(df: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    processed = _apply_transforms(df, config)
    return attach_freezing(_compute_features(processed, config), config, processed)


def test_freezing_requires_rate_to_last_the_full_duration():
    # 30 fps → ±5 frames. 46 samples give 36 candidate frames = 1.2 s.
    n = 46
    df = pd.DataFrame({"frame": list(range(n)), "x": [0.0] * n, "y": [0.0] * n})
    config = _rect_config(
        smoothing_enabled=True,
        smoothing_window=1,
        smoothing_window_unit="frame",
        smoothing_sigma=0.01,
        frame_rate=30,
        freezing_distance_mm=10.0,
        freezing_duration_sec=1.2,
    )
    features = _freeze_features(df, config)
    assert features.loc[features["frame"] < 5, "isFreezing"].eq(0).all()
    assert features.loc[features["frame"] >= n - 5, "isFreezing"].eq(0).all()
    assert features.loc[(features["frame"] >= 5) & (features["frame"] < n - 5), "isFreezing"].eq(1).all()
    assert features.attrs["freezing_stats"]["freezingCount"] == 1
    assert features.attrs["freezing_stats"]["freezingSeconds"] == pytest.approx(1.2)

    short = df.iloc[:-1].copy()
    short_features = _freeze_features(short, config)
    assert short_features["isFreezing"].eq(0).all()
    assert short_features.attrs["freezing_stats"]["freezingCount"] == 0


def test_freezing_threshold_is_inclusive_and_ignores_fast_motion():
    n = 46
    # 1/3 mm per frame at 30 fps → chord over 10 frames is 10/3 mm in 1/3 s = 10 mm/s.
    config = _rect_config(
        smoothing_enabled=True,
        smoothing_window=1,
        smoothing_window_unit="frame",
        smoothing_sigma=0.01,
        frame_rate=30,
        freezing_distance_mm=10.0,
        freezing_duration_sec=1.2,
    )
    exact = pd.DataFrame({"frame": list(range(n)), "x": [i / 3.0 for i in range(n)], "y": [0.0] * n})
    exact_features = _freeze_features(exact, config)
    assert exact_features.loc[(exact_features["frame"] >= 5) & (exact_features["frame"] < n - 5), "isFreezing"].eq(1).all()

    fast = pd.DataFrame({"frame": list(range(n)), "x": [i * 10.0 for i in range(n)], "y": [0.0] * n})
    fast_features = _freeze_features(fast, config)
    assert fast_features["isFreezing"].eq(0).all()


def test_smoothing_off_does_not_exclude_still_time_from_apv():
    # 20 frames of travel, 46 still, 20 of travel. Only the inner 36 still
    # frames have both ±5-frame endpoints inside the stop, so the bout is 1.2 s.
    pre = [100.0 - i * 10.0 for i in range(20)]
    still = [0.0] * 46
    post = [(i + 1) * 10.0 for i in range(20)]
    x = pre + still + post
    df = pd.DataFrame({"frame": list(range(len(x))), "x": x, "y": [0.0] * len(x)})
    common = dict(
        smoothing_window=1,
        smoothing_window_unit="frame",
        smoothing_sigma=0.01,
        frame_rate=30,
        freezing_distance_mm=10.0,
        freezing_duration_sec=1.2,
    )
    on = _freeze_features(df, _rect_config(smoothing_enabled=True, **common))
    off = _freeze_features(df, _rect_config(smoothing_enabled=False, **common))
    assert on.attrs["freezing_stats"]["freezingSeconds"] == pytest.approx(1.2)
    assert "isFreezing" not in off.columns
    assert off.attrs["freezing_stats"]["freezingCount"] is None
    assert off.attrs["freezing_stats"]["activePhaseVelocity"] < on.attrs["freezing_stats"]["activePhaseVelocity"]


def test_rectangular_oft_uses_xy_grid_headers():
    df = pd.DataFrame({"frame": [0, 1, 2], "x": [10.0, 11.0, 12.0], "y": [10.0, 10.0, 10.0]})
    config = _rect_config(test_type="OFT", tank_shape="RECTANGLE")
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    ag = _build_ag_dataframe(processed, features, config)
    assert "X Grid" in ag.columns
    assert "Y Grid" in ag.columns
    assert "Grid Radial" not in ag.columns


def test_rectangular_oft_event_zone_uses_center_circle_clipped_to_tank():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "x": [50.0, 0.0, 50.0],
            "y": [50.0, 0.0, -5.0],
        }
    )
    config = _rect_config(
        test_type="OFT",
        tank_shape="RECTANGLE",
        event_area_a=1,
        event_area_b=1,
        event_judge_frames=30,
    )
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    # Center and rectangle corner are inside the circumcircle ∩ tank.
    assert int(features.loc[0, "eventZoneFlag"]) == 1
    assert int(features.loc[1, "eventZoneFlag"]) == 1
    # Below the tank is inside the unclipped circle, but must be excluded.
    assert int(features.loc[2, "eventZoneFlag"]) == 0


def test_heatmap_counts_frames_and_excludes_nan():
    df = pd.DataFrame({"frame": list(range(10)), "x": [10.0] * 10, "y": [10.0] * 10})
    config = _rect_config(frame_rate=10, square_x_divisions=2, square_y_divisions=2)
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    payload = build_viz_payload(processed, features, config)
    frames = payload["heatmap"]["frames"]
    assert payload["heatmap"]["type"] == "cartesian"
    assert sum(sum(row) for row in frames) == 10
    assert payload["heatmap"]["maxFrames"] > 0
    assert len(payload["gridHits"]) == 10
    assert payload["gridHits"][0][0] == 0
    assert payload["trajectory"]["start"] is not None
    assert payload["trajectory"]["end"] is not None


def test_heatmap_grid_hits_are_elapsed_from_analysis_start():
    df = pd.DataFrame({"frame": list(range(1800, 1810)), "x": [10.0] * 10, "y": [10.0] * 10})
    config = _rect_config(frame_rate=10, square_x_divisions=2, square_y_divisions=2)
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    payload = build_viz_payload(processed, features, config)
    assert payload["timeSpan"]["startSec"] == 0.0
    assert [hit[0] for hit in payload["gridHits"]] == list(range(10))


def test_active_phase_velocity_uses_inter_frame_duration():
    df = pd.DataFrame({"frame": [0, 1, 2, 3], "x": [0.0, 5.0, 10.0, 15.0], "y": [0.0] * 4})
    config = _rect_config(
        smoothing_enabled=False,
        frame_rate=10,
        freezing_distance_mm=1.0,
        freezing_duration_sec=0.2,
    )
    processed = _apply_transforms(df, config)
    features = attach_freezing(_compute_features(processed, config), config)
    # 5 mm/frame at 10 fps → 50 mm/s over 3 intervals, not 4 samples.
    assert features.attrs["freezing_stats"]["activePhaseVelocity"] == pytest.approx(50.0)


def test_active_phase_velocity_ignores_interval_after_long_gap():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3, 4],
            "x": [0.0, 5.0, float("nan"), 20.0, 25.0],
            "y": [0.0] * 5,
        }
    )
    config = _rect_config(
        smoothing_enabled=False,
        frame_rate=10,
        freezing_distance_mm=1.0,
        freezing_duration_sec=0.2,
        long_gap_threshold_frames=1,
        outlier_threshold_mm=1000.0,
    )
    processed = _apply_transforms(df, config)
    features = attach_freezing(_compute_features(processed, config), config)
    # Valid intervals are 0→5 and 20→25 only (5 mm each at 10 fps) → 50 mm/s,
    # not 33.33 mm/s from counting the post-gap interval as 0 mm over 0.1 s.
    assert features.attrs["freezing_stats"]["activePhaseVelocity"] == pytest.approx(50.0)


def test_cartesian_heatmap_edges_split_tank_evenly():
    df = pd.DataFrame({"frame": [0], "x": [45.0], "y": [55.0]})
    config = _rect_config(square_x_divisions=2, square_y_divisions=2)
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    assert int(features["regionX"].iloc[0]) == 1
    assert int(features["regionY"].iloc[0]) == 2
    payload = build_viz_payload(processed, features, config)
    # 100 mm tank split in two: no extra margin past Right / Bottom.
    assert payload["heatmap"]["xEdges"] == pytest.approx([-50.0, 0.0, 50.0])
    assert payload["heatmap"]["yEdges"] == pytest.approx([50.0, 0.0, -50.0])


def test_rectangle_grid_splits_tank_evenly_and_clamps_outside_points():
    df = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3, 4],
            # left of tank, first cell, boundary, last cell, right of tank
            "x": [-10.0, 9.9, 10.0, 99.0, 130.0],
            "y": [-10.0, 9.9, 10.0, 99.0, 130.0],
        }
    )
    config = _rect_config(square_x_divisions=10, square_y_divisions=10)
    regions = _compute_regions(_apply_transforms(df, config), config)
    assert regions["regionX"].astype("Int64").tolist() == [1, 1, 2, 10, 10]
    assert regions["regionY"].astype("Int64").tolist() == [1, 1, 2, 10, 10]


def test_trajectory_keeps_segment_ids_across_long_gap():
    n = 8000
    x = [float(i) for i in range(n)]
    for i in range(100, 300):
        x[i] = float("nan")
    df = pd.DataFrame({"frame": list(range(n)), "x": x, "y": [0.0] * n})
    config = _rect_config(long_gap_threshold_frames=1, outlier_threshold_mm=10000.0)
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    payload = build_viz_payload(processed, features, config)
    points = payload["trajectory"]["points"]
    assert payload["trajectory"]["stride"] > 1
    valid = [p for p in points if p["x"] is not None and p["seg"] >= 0]
    assert {p["seg"] for p in valid} == {0, 1}
    assert max(p["i"] for p in valid if p["seg"] == 0) == 99
    assert min(p["i"] for p in valid if p["seg"] == 1) == 300


def test_analyze_writes_viz_and_omits_freezing_when_smoothing_off(client):
    csv_content = "frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "viz_check",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)
    viz = client.get(f"/viz/{job_id}")
    assert viz.status_code == 200
    payload = viz.json()
    assert payload["smoothingEnabled"] is False
    heatmap = client.get(f"/download/{job_id}/heatmap")
    assert heatmap.status_code == 200
    ag = client.get(f"/download/{job_id}/ag")
    assert "Is Freezing" not in ag.text
    assert ACTIVE_PHASE_VELOCITY_LABEL in ag.text
    assert json.loads(json.dumps(payload["heatmap"]["frames"]))


def test_analyze_with_smoothing_adds_freezing_column(client):
    csv_content = "frame,x,y\n" + "\n".join(f"{i},{i * 0.1},0" for i in range(60))
    files = {"data_file": ("slow.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "freeze_check",
        "frame_rate": "30",
        "pixel_per_mm": "1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "outlier_threshold_mm": "1000",
        "smoothing_enabled": "1",
        "smoothing_sigma": "1.0",
        "freezing_distance_mm": "10",
        "freezing_duration_sec": "1.2",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)
    ag = client.get(f"/download/{job_id}/ag")
    assert ag.status_code == 200
    assert "Is Freezing" in ag.text
    assert "Smoothing Window" in ag.text
    assert "Sigma" in ag.text
    assert "Window Unit" in ag.text
    assert ACTIVE_PHASE_VELOCITY_LABEL in ag.text
    assert "Freezing Seconds" in response.text


def test_viz_and_downloads_require_owning_session(client):
    csv_content = "frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "owner_check",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)
    assert "heatmap-start-sec" in response.text
    assert "traj-start-sec" in response.text
    assert "heatmap-start-range" in response.text
    assert "traj-start-range" in response.text
    assert "Start of displayed range" in response.text
    assert "Event Marks" in response.text
    assert "Smoothed Path" in response.text
    outsider = TestClient(app)
    assert outsider.get(f"/viz/{job_id}").status_code == 404
    assert outsider.get(f"/download/{job_id}/heatmap").status_code == 404
    assert outsider.get(f"/download/{job_id}/events").status_code == 404
    assert outsider.get(f"/download/{job_id}/ag").status_code == 404
    assert client.get(f"/download/{job_id}/ag").status_code == 200


def _analyze_named(client, name: str):
    csv_content = "frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"
    files = {"data_file": (f"{name}.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": name,
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    return response, match.group(1)


def test_history_view_keeps_previous_heatmap_link(client):
    home = client.get("/")
    assert 'id="viz-root"' in home.text
    assert "Choose View in the history table" in home.text

    _, first_job = _analyze_named(client, "viz_keep_a")
    second, second_job = _analyze_named(client, "viz_keep_b")
    assert f'data-viz-url="/viz/{second_job}"' in second.text
    assert f'data-viz-url="/viz/{first_job}"' in second.text
    assert 'data-output-name="viz_keep_a"' in second.text
    assert 'class="history-view"' in second.text
    assert 'type="button"' in second.text

    reloaded = client.get("/")
    assert f'data-viz-url="/viz/{first_job}"' in reloaded.text
    assert f'data-viz-url="/viz/{second_job}"' in reloaded.text
    assert "Choose View in the history table" in reloaded.text


def test_received_demo_csvs_are_downloadable(client):
    ntt = client.get("/static/demo/NTT_Demo_vol.2.csv")
    oft = client.get("/static/demo/OF_Demo.csv")
    home = client.get("/")
    assert ntt.status_code == 200
    assert oft.status_code == 200
    assert "X1,Y1" in ntt.text.splitlines()[0]
    assert "Download demo CSV" in home.text
    assert "OFT_RECT" in home.text
    assert "Smoothing Window" in home.text
    assert "<label>Sigma</label>" in home.text
    assert "Gaussian sigma" not in home.text
    assert "ZF-Tracker" in home.text
    assert "How to Cite" in home.text
    assert 'data-about-open="cite"' in home.text
    # The old HTML manual page stays removed; the PDF manuals are linked instead.
    assert 'href="/manual"' not in home.text
    assert 'name="square_x_divisions"' in home.text
    zone_row = home.text.split("<label>Zone Duration Threshold</label>", 1)[1].split("<label>Zone Definition</label>", 1)[0]
    toggle_at = zone_row.index('class="unit-toggle"')
    assert zone_row[:toggle_at].count("<div") > zone_row[:toggle_at].count("</div>")
    assert home.text.count('max="200"') >= 4
    assert 'id="duration-end-range" min="0" max="9000"' in home.text


def test_square_oft_reuses_ntt_demo():
    from app.main import DEMO_DATA

    assert DEMO_DATA["OFT_RECT"]["csv_url"] == DEMO_DATA["NNT"]["csv_url"]
    assert DEMO_DATA["OFT_RECT"]["fields"] == DEMO_DATA["NNT"]["fields"]


def test_heatmap_builds_at_200_by_200():
    df = pd.DataFrame({"frame": [0, 1], "x": [10.0, 20.0], "y": [10.0, 20.0]})
    config = _rect_config(square_x_divisions=200, square_y_divisions=200)
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    payload = build_viz_payload(processed, features, config)
    assert payload["heatmap"]["rows"] == 200
    assert payload["heatmap"]["cols"] == 200
    assert len(payload["heatmap"]["xEdges"]) == 201


def test_analysis_window_covers_150_minutes():
    fps = 2
    n = 150 * 60 * fps
    df = pd.DataFrame(
        {
            "frame": list(range(n)),
            "x": [10.0 + (i % 40) for i in range(n)],
            "y": [10.0] * n,
        }
    )
    config = _rect_config(
        frame_rate=fps,
        end_time_sec_total=150 * 60,
        outlier_threshold_mm=10000.0,
    )
    processed = _apply_transforms(df, config)
    features = _compute_features(processed, config)
    payload = build_viz_payload(processed, features, config)
    assert len(processed) == n
    assert payload["timeSpan"]["endSec"] == pytest.approx((n - 1) / fps)


def test_omitted_end_time_caps_at_150_minutes():
    fps = 2
    n = (150 * 60 + 30) * fps
    df = pd.DataFrame({"frame": list(range(n)), "x": [10.0] * n, "y": [10.0] * n})
    config = _rect_config(
        frame_rate=fps,
        end_time_sec_total=None,
        outlier_threshold_mm=10000.0,
    )
    assert config.end_time_sec_total == MAX_ANALYSIS_SECONDS
    sliced = _slice_time_range(df, config)
    processed = _apply_transforms(sliced, config)
    assert processed["timeSec"].iloc[-1] == pytest.approx(MAX_ANALYSIS_SECONDS)
    assert len(processed) == 150 * 60 * fps + 1

    uncapped = config.model_construct(**{**config.model_dump(), "end_time_sec_total": None})
    assert uncapped.end_time_sec_total is None
    hard_capped = _slice_time_range(df, uncapped)
    assert (hard_capped["frame"].iloc[-1] - hard_capped["frame"].iloc[0]) / fps == pytest.approx(
        MAX_ANALYSIS_SECONDS
    )


def test_build_config_blank_end_time_uses_150_minute_cap():
    from app.main import _build_config

    config = _build_config(
        {
            "test_type": "NNT",
            "tank_shape": "RECTANGLE",
            "frame_rate": "30",
            "pixel_per_mm": "1",
            "outlier_threshold_mm": "80",
            "origin_x": "0",
            "origin_y": "0",
            "rect_left": "0",
            "rect_right": "100",
            "rect_top": "0",
            "rect_bottom": "100",
            "start_time_min": "0",
            "start_time_sec": "0",
            "end_time_min": "",
            "end_time_sec": "",
            "event_judge_value": "30",
            "event_judge_unit": "frame",
        }
    )
    assert config.end_time_sec_total == MAX_ANALYSIS_SECONDS


def test_trajectory_event_boundary_follows_zone_definition():
    df = pd.DataFrame({"frame": [0], "x": [50.0], "y": [50.0]})
    half = _rect_config(event_area_a=2, event_area_b=1)
    processed = _apply_transforms(df, half)
    features = _compute_features(processed, half)
    boundary = build_viz_payload(processed, features, half)["eventBoundary"]
    assert boundary["kind"] == "hline"
    assert boundary["y"] == pytest.approx(0.0)

    third = _rect_config(event_area_a=3, event_area_b=1)
    boundary = build_viz_payload(processed, features, third)["eventBoundary"]
    assert boundary["kind"] == "hline"
    assert boundary["y"] == pytest.approx(50.0 - 100.0 / 3.0)

    oft = AnalysisConfig(
        test_type="OFT",
        tank_shape="CIRCLE",
        frame_rate=10,
        pixel_per_mm=1.0,
        rotation_deg=90.0,
        origin_x=0.0,
        origin_y=0.0,
        circle_tank=TankCircle(centerX=10.0, centerY=20.0, diameter=200.0),
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
        event_area_a=2,
        event_area_b=1,
        smoothing_enabled=False,
    )
    boundary = build_viz_payload(processed, features, oft)["eventBoundary"]
    assert boundary["kind"] == "circle"
    assert boundary["radius"] == pytest.approx(50.0)
