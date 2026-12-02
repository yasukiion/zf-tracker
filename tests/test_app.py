import csv
import io
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import JOB_ROOT, SESSION_ROOT, app


@pytest.fixture
def client():
    return TestClient(app)


def test_healthcheck(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.text == "ok"


def test_download_by_job_id_requires_original_session_cookie():
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "sample_output",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    with TestClient(app) as client_a, TestClient(app) as client_b:
        analyze_response = client_a.post("/analyze", data=data, files=files)
        assert analyze_response.status_code == 200
        match = re.search(r"Job ID: ([0-9a-f]+)", analyze_response.text)
        assert match
        job_id = match.group(1)

        # Another session must not download the results, whatever the file type.
        for file_type in ("raw", "ag", "zone", "log", "events", "heatmap"):
            assert client_b.get(f"/download/{job_id}/{file_type}").status_code == 404
        assert client_b.get(f"/download/{job_id}/summary", params={"minutes": 5}).status_code == 404
        # The session that ran the analysis still can.
        for file_type in ("raw", "ag", "zone", "log"):
            assert client_a.get(f"/download/{job_id}/{file_type}").status_code == 200
        assert client_a.get(f"/download/{job_id}/summary", params={"minutes": 5}).status_code == 200


def test_ttl_cleanup_runs_periodically(monkeypatch):
    calls = []

    def fake_cleanup_old_jobs(_):
        calls.append("jobs")

    def fake_cleanup_expired_dirs(path):
        calls.append(str(path))

    monkeypatch.setattr(main_module, "cleanup_old_jobs", fake_cleanup_old_jobs)
    monkeypatch.setattr(main_module, "cleanup_expired_dirs", fake_cleanup_expired_dirs)
    monkeypatch.setattr(main_module, "_last_ttl_cleanup_at_utc", None)

    base = datetime(2026, 2, 26, 0, 0, 0)
    main_module._maybe_run_ttl_cleanup(now=base)
    assert len(calls) == 3

    calls.clear()
    main_module._maybe_run_ttl_cleanup(
        now=base + timedelta(seconds=main_module.TTL_CLEANUP_INTERVAL_SECONDS - 1)
    )
    assert calls == []

    main_module._maybe_run_ttl_cleanup(
        now=base + timedelta(seconds=main_module.TTL_CLEANUP_INTERVAL_SECONDS)
    )
    assert len(calls) == 3


def test_analyze_creates_outputs(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "sample_output",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Result" in response.text
    assert 'id="analysis-result"' in response.text

    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)
    job_dir = JOB_ROOT / job_id
    assert job_dir.exists()
    assert (job_dir / "raw_features.csv").exists()

    raw_download = client.get(f"/download/{job_id}/raw")
    assert raw_download.status_code == 200

    ag_download = client.get(f"/download/{job_id}/ag")
    assert ag_download.status_code == 200

    zone_download = client.get(f"/download/{job_id}/zone")
    assert zone_download.status_code == 200

    summary_download = client.get(f"/download/{job_id}/summary", params={"minutes": 5})
    assert summary_download.status_code == 200

    log_download = client.get(f"/download/{job_id}/log")
    assert log_download.status_code == 200
    shutil.rmtree(job_dir, ignore_errors=True)


def test_analyze_validation_error(client):
    csv_content = """x\n0\n1\n"""
    files = {"data_file": ("bad.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "sample_output",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "CSV missing required columns" in response.text
    assert 'id="analysis-errors"' in response.text


def test_analyze_rejects_all_nan_coordinates(client):
    csv_content = """frame,x,y\n0,NaN,NaN\n1,NaN,NaN\n2,NaN,NaN\n"""
    files = {"data_file": ("all_nan.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "all_nan_case",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "x/y columns contain only NaN values" in response.text
    assert "Internal server error occurred" not in response.text


def test_create_output_list_from_history(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "compare_target",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)

    output_list_response = client.post("/output-list", data={"selected_jobs": [job_id]})
    assert output_list_response.status_code == 200
    assert "Output_List" in output_list_response.text

    download_match = re.search(r'href="(/download-output-list/[^"]+)"', output_list_response.text)
    assert download_match
    download_response = client.get(download_match.group(1))
    assert download_response.status_code == 200
    csv_text = download_response.text
    assert "Latency to Enter the Upper Half (s)" in csv_text
    assert "(Center Area)" not in csv_text
    header, first_row = list(csv.reader(io.StringIO(csv_text)))[:2]
    distance = first_row[header.index("Total Distance (mm)")]
    assert float(distance) > 0
    assert "Second Validated Entry (s)" in csv_text
    assert "Total Analysis (s)" in csv_text
    assert "Valid Duration (s)" in csv_text
    assert "Entry Duration (s)" in csv_text
    assert "Number of Entries" in csv_text
    assert "Long Gap in Time (frame)" in csv_text
    assert "Average Velocity(mm/s)" in csv_text
    assert "Long-term Missing Data (frame)" in csv_text
    assert "Created" in csv_text


def test_ag_header_uses_requested_labels(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "ag_header_check",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)

    ag_download = client.get(f"/download/{job_id}/ag")
    assert ag_download.status_code == 200
    lines = ag_download.text.splitlines()
    assert len(lines) >= 4
    header = next((line for line in lines if line.startswith("Frame,Time,")), "")
    assert header

    assert "Frame,Time,X Pix,Y Pix,Revised X Axis,Revised Y Axis,X Movement,Y Movement,Distance,Acm. Distance,Speed" in header
    assert "X Velocity,Y Velocity,Acceleration,X Acceleration,Y Acceleration,Cos Theta,Sin Theta" in header
    assert "Movement Direction (Left/Right),Movement Angle (rad),Turning Angle (rad),X Grid,Y Grid,In Event Area,Enter/Out,Accumulated Duration in Event Area" in header
    assert "Second Validated Entry" not in header
    assert "Region_Radial" not in header
    assert "Region_Angular" not in header
    assert "Velosity" not in header


def test_oft_ag_uses_radial_angular_headers_and_center_relative_revised_axes(client):
    csv_content = """frame,x,y\n0,100,350\n1,101,350\n2,102,350\n"""
    files = {"data_file": ("circular_sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "OFT",
        "output_file_name": "circular_header_check",
        "frame_rate": "30",
        "pixel_per_mm": "1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "0",
        "rect_top": "0",
        "rect_bottom": "0",
        "circle_center_x": "350",
        "circle_center_y": "350",
        "circle_diameter": "700",
        "outlier_threshold_mm": "1000",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)

    ag_download = client.get(f"/download/{job_id}/ag")
    assert ag_download.status_code == 200
    lines = ag_download.text.splitlines()
    assert len(lines) >= 5
    assert lines[2].startswith("Border(pix),350")
    assert ",Center(pix),350" in lines[2]
    assert ",Bottom(pix),700" in lines[2]
    assert ",Left(pix),0" in lines[2]
    assert lines[1].startswith("Scaling Factor,")

    header = next((line for line in lines if line.startswith("Frame,Time,")), "")
    assert "Grid Radial,Grid Angular" in header
    assert "X Grid,Y Grid" not in header

    columns = header.split(",")
    first_data_line = lines[lines.index(header) + 1]
    values = first_data_line.split(",")
    revised_x = float(values[columns.index("Revised X Axis")])
    revised_y = float(values[columns.index("Revised Y Axis")])
    assert revised_x == -250.0
    assert revised_y == 0.0


def test_ag_file_is_written_with_utf8_bom(client):
    csv_content = """frame,x,y\n0,0,0\n1,1,0\n2,2,0\n"""
    files = {"data_file": ("bom_check.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "bom_check",
        "frame_rate": "30",
        "pixel_per_mm": "1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "0",
        "circle_center_y": "0",
        "circle_diameter": "0",
        "outlier_threshold_mm": "1000",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)

    ag_bytes = (JOB_ROOT / job_id / "ag_features.csv").read_bytes()
    assert ag_bytes.startswith(b"\xef\xbb\xbf")


def test_tank_calibration_presets_default_to_zero():
    for preset in ("NNT", "OFT", "OFT_RECT"):
        values = main_module.PRESETS[preset]
        assert values["rotation_deg"] == "0"
        assert values["rect_left"] == "0"
        assert values["rect_right"] == "0"
        assert values["rect_top"] == "0"
        assert values["rect_bottom"] == "0"
        assert values["circle_center_x"] == "0"
        assert values["circle_center_y"] == "0"
        assert values["circle_diameter"] == "0"


def test_js_retains_test_type_on_new_analysis():
    js_path = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "'test_type'," in js_text
    assert "'tank_shape'," in js_text
    assert "section.querySelectorAll('input, select, textarea').forEach((element) => {" in js_text
    assert "element.disabled = !enabled;" in js_text
    assert "updateRetainedHighlights" in js_text


def test_output_history_table_uses_fixed_layout_class(client):
    response = client.get("/")
    assert response.status_code == 200
    assert '<table class="output-history-table">' in response.text
    assert '<th class="history-name-col">Name</th>' in response.text


def test_output_history_uses_dash_for_none_touch_values(client, monkeypatch):
    history_row = {
        "job_id": "dummy-job",
        "output_name": "none_case",
        "firstTouchSec": None,
        "secondTouchSec": None,
        "totalAnalysisSec": 10.0,
        "validDurationSec": 9.0,
        "timeSec": 1.0,
        "eventCount": 1,
        "longGapFrames": 0,
        "longGapInTimeFrames": 0,
        "tankShape": "Circular",
        "created_at": "2026/03/26 12:00:00",
    }

    monkeypatch.setattr(main_module, "sync_history_with_existing_jobs", lambda *_args, **_kwargs: [history_row])

    response = client.get("/")
    assert response.status_code == 200
    assert 'class="history-name-col">none_case</td>' in response.text
    assert response.text.count("<td>-</td>") >= 2


def test_output_history_keeps_full_name_in_wrapping_cell(client, monkeypatch):
    long_name = "very_long_output_name_that_must_remain_fully_visible_when_wrapped"
    history_row = {
        "job_id": "dummy-job-long-name",
        "output_name": long_name,
        "firstTouchSec": 1.0,
        "secondTouchSec": 2.0,
        "totalAnalysisSec": 10.0,
        "validDurationSec": 9.0,
        "timeSec": 1.0,
        "eventCount": 1,
        "longGapFrames": 0,
        "longGapInTimeFrames": 0,
        "tankShape": "Circular",
        "created_at": "2026/03/26 12:00:00",
    }
    monkeypatch.setattr(main_module, "sync_history_with_existing_jobs", lambda *_args, **_kwargs: [history_row])
    css = (Path(__file__).resolve().parents[1] / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    response = client.get("/")
    assert response.status_code == 200
    assert f'class="history-name-col">{long_name}</td>' in response.text
    name_col_css = css.split("td.history-name-col", 1)[1].split("}", 1)[0]
    assert "white-space: normal" in name_col_css
    assert "overflow-wrap: anywhere" in name_col_css


def test_analysis_details_download_name_uses_output_name(client):
    csv_content = """frame,x,y\n0,0,0\n1,1,0\n2,2,0\n"""
    files = {"data_file": ("display_name_case.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "ignored_for_csv",
        "frame_rate": "30",
        "pixel_per_mm": "1",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "0",
        "circle_center_y": "0",
        "circle_diameter": "1",
        "outlier_threshold_mm": "1000",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Details: display_name_case" in response.text
    assert "<td>display_name_case.csv</td>" in response.text

    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)
    ag_download = client.get(f"/download/{job_id}/ag")
    assert ag_download.status_code == 200
    assert 'filename="display_name_case.csv"' in ag_download.headers.get("content-disposition", "")


def test_analyze_with_scale_pairs_without_direct_pixel_per_mm(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "scale_pair_only",
        "frame_rate": "30",
        "pixel_per_mm": "",
        "scale_mm_1": "10",
        "scale_px_1": "80",
        "scale_mm_2": "20",
        "scale_px_2": "160",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Result" in response.text


def test_csv_upload_uses_filename_stem_without_daily_prefix(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n"""
    files = {"data_file": ("fish_data.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Details: fish_data" in response.text
    assert "output_fish_data" not in response.text


def test_csv_upload_overrides_manual_output_name(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n"""
    files = {"data_file": ("override_name.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "manual_name_should_be_ignored",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Details: override_name" in response.text
    assert "manual_name_should_be_ignored" not in response.text


def test_txt_multi_individuals_add_multiple_history_records(client):
    txt_content = (
        "X1\tY1\tProbId1\tX2\tY2\tProbId2\n"
        "10\t20\tNaN\t40\t50\tNaN\n"
        "11\t21\tNaN\t41\t51\tNaN\n"
        "12\t22\tNaN\t42\t52\tNaN\n"
    )
    files = {"data_file": ("trajectories.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")}
    data = {
        "test_type": "NNT",
        "output_file_name": "school",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Batch completed: 2 individuals" in response.text
    assert "_1" in response.text
    assert "_2" in response.text


def test_txt_single_individual_does_not_append_index_suffix(client):
    txt_content = (
        "X1\tY1\tProbId1\n"
        "10\t20\tNaN\n"
        "11\t21\tNaN\n"
        "12\t22\tNaN\n"
    )
    files = {"data_file": ("trajectory.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")}
    data = {
        "test_type": "NNT",
        "output_file_name": "singlefish",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Batch completed:" not in response.text
    assert "singlefish_1" not in response.text


def test_txt_headerless_multi_individuals_are_split(client):
    txt_content = (
        "10\t20\tNaN\t40\t50\tNaN\n"
        "11\t21\tNaN\t41\t51\tNaN\n"
        "12\t22\tNaN\t42\t52\tNaN\n"
    )
    files = {"data_file": ("trajectory.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")}
    data = {
        "test_type": "NNT",
        "output_file_name": "headerless_school",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Batch completed: 2 individuals" in response.text


def test_txt_generic_six_columns_is_not_split(client):
    txt_content = (
        "frame,x,y,vx,vy,id\n"
        "0,10,20,0.1,0.2,1\n"
        "1,11,21,0.1,0.2,1\n"
        "2,12,22,0.1,0.2,1\n"
    )
    files = {"data_file": ("trajectory.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")}
    data = {
        "test_type": "NNT",
        "output_file_name": "generic6",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Result" in response.text
    assert "Batch completed:" not in response.text


def test_txt_non_multiple_of_three_columns_is_error(client):
    txt_content = "X1\tY1\tProbId1\tX2\n10\t20\tNaN\t40\n"
    files = {"data_file": ("trajectories.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")}
    data = {
        "test_type": "NNT",
        "output_file_name": "bad_school",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "trajectory.txt column count must be a multiple of 3" in response.text


def test_txt_frame_xy_format_is_not_split_as_idtracker(client):
    txt_content = "frame,x,y\n0,10,20\n1,11,21\n2,12,22\n"
    files = {"data_file": ("trajectory.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")}
    data = {
        "test_type": "NNT",
        "output_file_name": "frame_xy",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Result" in response.text
    assert "Batch completed:" not in response.text


def test_analyze_with_blank_long_gap_threshold(client):
    csv_content = """frame,x,y\n0,0,0\n1,1,0\n2,NaN,0\n3,3,0\n4,4,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "blank_long_gap",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
        "long_gap_threshold_frames": "",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Result" in response.text


def test_analyze_with_zero_long_gap_threshold_and_missing_is_error(client):
    csv_content = """frame,x,y\n0,0,0\n1,1,0\n2,NaN,0\n3,3,0\n4,4,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "zero_long_gap",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
        "long_gap_threshold_frames": "0",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "long gap threshold is 0" in response.text


def test_manual_page_is_removed(client):
    response = client.get("/manual")
    assert response.status_code == 404


def test_terms_page(client):
    response = client.get("/terms")
    assert response.status_code == 200
    assert "Terms of use" in response.text
    assert "academic research purposes" in response.text


def test_home_shows_zf_tracker_credits(client):
    response = client.get("/")
    assert response.status_code == 200
    assert 'class="app-brand">ZF-Tracker</p>' in response.text
    assert "Behavioral Analysis Platform for Small Laboratory Fish" in response.text
    assert "PERSOL TEMPSTAFF CO., LTD." in response.text
    assert "Ion Yasuki" in response.text
    assert "Mie University Zebrafish Research Center" in response.text
    assert "A manuscript describing this application is in preparation." in response.text
    assert 'id="about-dialog"' in response.text
    assert 'id="about-cite"' in response.text
    assert "shimada.yasuhito@mie-u.ac.jp" in response.text
    assert "MIT License" in response.text


def test_footer_shows_host_copyright_and_both_licenses(client):
    response = client.get("/")
    assert response.status_code == 200
    footer = response.text.split('<footer class="site-footer">', 1)[1].split("</footer>", 1)[0]
    assert "Developed by PERSOL TEMPSTAFF CO., LTD. (Programmer: Ion Yasuki)" in footer
    assert "for the Mie University Zebrafish Research Center." in footer
    assert "Hosted and operated by Zebra Innovate LLC." in footer
    assert "© 2026 Mie University</p>" in footer
    assert "Source code: " in footer and ">MIT License</a>" in footer
    assert "Documentation: " in footer and ">CC BY 4.0</a>" in footer
    # The manual stays split into Japanese and English links.
    assert "User Manual (日本語)" in footer
    assert "User Manual (English)" in footer


def test_history_created_timestamp_uses_readable_format(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "created_at_format",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200

    page = client.get("/")
    assert page.status_code == 200
    assert re.search(r"\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}", page.text)


def test_history_is_isolated_per_session():
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "isolated_history",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }

    with TestClient(app) as client_a, TestClient(app) as client_b:
        response = client_a.post("/analyze", data=data, files=files)
        assert response.status_code == 200
        assert "sample" in response.text

        page_a = client_a.get("/")
        page_b = client_b.get("/")
        assert page_a.status_code == 200
        assert page_b.status_code == 200
        assert "sample" in page_a.text
        assert "sample" not in page_b.text


def test_history_links_point_to_ag_download(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "history_link_target",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    analyze_response = client.post("/analyze", data=data, files=files)
    assert analyze_response.status_code == 200
    page = client.get("/")
    assert page.status_code == 200
    assert "/download/" in page.text
    assert "/ag" in page.text


def test_download_does_not_create_new_session_dir_for_cookie_less_client():
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "download_cookie_less",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "aggregation_minutes": "1",
        "outlier_threshold_mm": "100",
    }
    with TestClient(app) as client_a, TestClient(app) as client_b:
        response = client_a.post("/analyze", data=data, files=files)
        assert response.status_code == 200
        match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
        assert match
        job_id = match.group(1)

        before = {p.name for p in SESSION_ROOT.iterdir() if p.is_dir()}
        download_response = client_b.get(f"/download/{job_id}/raw")
        assert download_response.status_code == 404
        after = {p.name for p in SESSION_ROOT.iterdir() if p.is_dir()}
        assert after - before == set()


def test_analyze_rejects_reversed_rectangle(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "reversed_rect",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "100",
        "rect_right": "50",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "rect_left must be less than rect_right" in response.text


def test_analyze_rejects_non_positive_circle_diameter(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "OFT",
        "output_file_name": "bad_diameter",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "0",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "greater than 0" in response.text


def test_analyze_rejects_division_upper_bound(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "bad_division",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "square_y_divisions": "201",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "less than or equal to 200" in response.text


def test_analyze_rejects_zero_scale_factor_without_scale_pairs(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "zero_scale",
        "frame_rate": "30",
        "pixel_per_mm": "0",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "100",
        "rect_top": "0",
        "rect_bottom": "100",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "mm/pix must be positive value" in response.text


def test_index_shows_three_experiment_presets(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Square NTT" in response.text
    assert "Square OFT" in response.text
    assert "Circular OFT" in response.text
    assert "【Square】Novel Tank Diving Test Analysis" in response.text


def test_analyze_rectangular_oft_completes(client):
    csv_content = """frame,x,y\n0,50,50\n1,50,50\n2,50,50\n3,50,50\n4,50,50\n"""
    files = {"data_file": ("oft_rect.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "preset": "OFT_RECT",
        "test_type": "OFT",
        "tank_shape": "RECTANGLE",
        "output_file_name": "oft_rect",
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
    assert "Analysis Result" in response.text
    assert "NNT + CIRCLE is not supported" not in response.text
    match = re.search(r"Job ID: ([0-9a-f]+)", response.text)
    assert match
    job_id = match.group(1)
    job_dir = JOB_ROOT / job_id
    assert (job_dir / "event_timing.csv").exists()
    events_download = client.get(f"/download/{job_id}/events")
    assert events_download.status_code == 200
    assert "in(frame)" in events_download.text
    assert "out(frame)" in events_download.text
    shutil.rmtree(job_dir, ignore_errors=True)


def test_analyze_rejects_nnt_circle(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "tank_shape": "CIRCLE",
        "output_file_name": "nnt_circle",
        "frame_rate": "30",
        "pixel_per_mm": "0.1",
        "rotation_deg": "90",
        "origin_x": "0",
        "origin_y": "0",
        "circle_center_x": "50",
        "circle_center_y": "50",
        "circle_diameter": "100",
        "outlier_threshold_mm": "100",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "NNT + CIRCLE is not supported" in response.text


def test_zone_duration_seconds_round_trip(client):
    csv_content = """frame,x,y\n0,0,0\n1,10,0\n2,20,0\n3,30,0\n4,40,5\n"""
    files = {"data_file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    data = {
        "test_type": "NNT",
        "output_file_name": "zone_sec",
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
        "event_judge_unit": "sec",
        "event_judge_value": "1",
    }
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == 200
    assert "Analysis Result" in response.text


def test_metadata_writes_border_and_decimal_settings():
    from app.schemas import AnalysisConfig, TankCircle, TankRectangle
    from app.services import _build_metadata_rows

    half = AnalysisConfig(
        test_type="NNT",
        frame_rate=30,
        pixel_per_mm=1,
        rotation_deg=90,
        originX=0,
        originY=0,
        outlier_threshold_mm=80,
        event_area_a=2,
        event_area_b=1,
        rectangle_tank=TankRectangle(left=1.5, right=10, top=0, bottom=20),
        start_time_sec_total=0,
        end_time_sec_total=181.234,
    )
    half_text = "\n".join(",".join(str(cell) for cell in row) for row in _build_metadata_rows(Path("demo.csv"), half))
    assert "Border Left(pix),1.5,Border Right(pix),10,Border Top(pix),0,Border Bottom(pix),20" in half_text
    assert "Border(pix),10.0," in half_text
    assert "Zone Definition,0.5" in half_text
    assert "Analysis End(s),181.234" in half_text
    assert "1/2" not in half_text
    assert "Instantaneous Rate of Freezing Exclusion" not in half_text

    third = half.model_copy(update={"event_area_a": 3})
    third_text = "\n".join(",".join(str(cell) for cell in row) for row in _build_metadata_rows(Path("demo.csv"), third))
    assert "Zone Definition,0.333" in third_text
    assert "Border(pix),6.666666666666666," in third_text
    assert "1/3" not in third_text

    circle = AnalysisConfig(
        test_type="OFT",
        tank_shape="CIRCLE",
        frame_rate=30,
        pixel_per_mm=1,
        originX=0,
        originY=0,
        outlier_threshold_mm=80,
        event_area_a=3,
        event_area_b=1,
        circle_tank=TankCircle(centerX=350, centerY=350, diameter=700),
        smoothing_enabled=True,
        freezing_distance_mm=10,
        freezing_duration_sec=1.2,
    )
    circle_text = "\n".join(
        ",".join(str(cell) for cell in row) for row in _build_metadata_rows(Path("circle.csv"), circle)
    )
    assert "Border Center X(pix),350,Border Center Y(pix),350,Border Diameter(pix),700" in circle_text
    assert "Zone Definition,0.333" in circle_text
    assert "Instantaneous Rate of Freezing Exclusion(mm/s),10" in circle_text
    assert "Freeze Exclusion Duration(s),1.2" in circle_text

    wide = half.model_copy(update={"event_area_a": 2, "event_area_b": 3})
    wide_text = "\n".join(",".join(str(cell) for cell in row) for row in _build_metadata_rows(Path("demo.csv"), wide))
    assert "Zone Definition,1" in wide_text
    assert "Zone Definition,1.5" not in wide_text

    tiny = circle.model_copy(update={"freezing_distance_mm": 0.0001})
    tiny = tiny.model_copy(update={"circle_tank": TankCircle(centerX=350, centerY=350, diameter=0.000001)})
    tiny_text = "\n".join(",".join(str(cell) for cell in row) for row in _build_metadata_rows(Path("tiny.csv"), tiny))
    assert "Border Diameter(pix),0.000001" in tiny_text
    assert "Instantaneous Rate of Freezing Exclusion(mm/s),0.0001" in tiny_text
    assert "Instantaneous Rate of Freezing Exclusion(mm/s),0," not in tiny_text

    open_ended = half.model_copy(update={"end_time_sec_total": None})
    open_text = "\n".join(
        ",".join(str(cell) for cell in row) for row in _build_metadata_rows(Path("demo.csv"), open_ended)
    )
    assert "Analysis End(s),9000" in open_text

