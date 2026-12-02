from __future__ import annotations

import csv
import json
import os
import re
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .files import (
    MAX_HISTORY_ITEMS,
    build_output_list_base_name,
    cleanup_expired_dirs,
    cleanup_old_jobs,
    create_job_dir,
    reserve_output_name_and_append_history,
    sanitize_output_name,
    sync_history_with_existing_jobs,
)
from .schemas import MAX_ANALYSIS_SECONDS, AnalysisConfig
from .services import ACTIVE_PHASE_VELOCITY_LABEL, AnalysisResult, run_pipeline
from .site_meta import SITE

BASE_DIR = Path(__file__).resolve().parent
JOB_ROOT = (BASE_DIR.parent / "tmp" / "jobs").resolve()
JOB_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_LIST_ROOT = (BASE_DIR.parent / "tmp" / "output_lists").resolve()
OUTPUT_LIST_ROOT.mkdir(parents=True, exist_ok=True)
SESSION_ROOT = (BASE_DIR.parent / "tmp" / "sessions").resolve()
SESSION_ROOT.mkdir(parents=True, exist_ok=True)
SESSION_TTL_SECONDS = 24 * 60 * 60
SESSION_COOKIE_NAME = "feature_session_id"
TTL_CLEANUP_INTERVAL_SECONDS = 15 * 60
_last_ttl_cleanup_at_utc: datetime | None = None
_ttl_cleanup_lock = Lock()

TEMPLATES = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# The latency zone depends on the test: NNT counts the upper part, OFT the center area.
LATENCY_LABELS = {
    "NNT": "Latency to Enter the Upper Half (s)",
    "OFT": "Latency to Enter the Center Area (s)",
}
# Used when rows mix test types, or come from history saved without one.
LATENCY_LABEL_MIXED = "Latency to Enter the Upper Half (Center Area) (s)"
TOTAL_DISTANCE_LABEL = "Total Distance (mm)"


@asynccontextmanager
async def lifespan(_: FastAPI):
    cleanup_old_jobs(JOB_ROOT)
    cleanup_expired_dirs(SESSION_ROOT)
    cleanup_expired_dirs(OUTPUT_LIST_ROOT)
    yield


app = FastAPI(title="Feature Extraction Web App", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


FORM_FIELDS = [
    "test_type",
    "tank_shape",
    "output_file_name",
    "frame_rate",
    "pixel_per_mm",
    "rotation_deg",
    "origin_x",
    "origin_y",
    "rect_left",
    "rect_right",
    "rect_top",
    "rect_bottom",
    "circle_center_x",
    "circle_center_y",
    "circle_diameter",
    "start_time_min",
    "start_time_sec",
    "end_time_min",
    "end_time_sec",
    "outlier_threshold_mm",
    "long_gap_threshold_frames",
    "event_judge_frames",
    "event_judge_unit",
    "event_judge_value",
    "event_area_a",
    "event_area_b",
    "square_x_divisions",
    "square_y_divisions",
    "circle_radial_divisions",
    "circle_angular_divisions",
    "scale_mm_1",
    "scale_px_1",
    "scale_mm_2",
    "scale_px_2",
    "client_timezone",
    "smoothing_enabled",
    "smoothing_window",
    "smoothing_window_unit",
    "smoothing_sigma",
    "freezing_distance_mm",
    "freezing_duration_sec",
]

PRESETS = {
    "NNT": {
        "test_type": "NNT",
        "tank_shape": "RECTANGLE",
        "output_file_name": "",
        "frame_rate": "30",
        "pixel_per_mm": "0",
        "scale_mm_1": "",
        "scale_px_1": "",
        "scale_mm_2": "",
        "scale_px_2": "",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "0",
        "rect_top": "0",
        "rect_bottom": "0",
        "circle_center_x": "0",
        "circle_center_y": "0",
        "circle_diameter": "0",
        "start_time_min": "0",
        "start_time_sec": "0",
        "end_time_min": "5",
        "end_time_sec": "0",
        "outlier_threshold_mm": "80",
        "long_gap_threshold_frames": "30",
        "event_judge_frames": "30",
        "event_judge_unit": "frame",
        "event_judge_value": "30",
        "event_area_a": "2",
        "event_area_b": "1",
        "square_x_divisions": "11",
        "square_y_divisions": "7",
        "circle_radial_divisions": "3",
        "circle_angular_divisions": "8",
        "smoothing_enabled": "0",
        "smoothing_window": "1.0",
        "smoothing_window_unit": "sec",
        "smoothing_sigma": "1.0",
        "freezing_distance_mm": "10",
        "freezing_duration_sec": "1.2",
    },
    "OFT_RECT": {
        "test_type": "OFT",
        "tank_shape": "RECTANGLE",
        "output_file_name": "",
        "frame_rate": "30",
        "pixel_per_mm": "0",
        "scale_mm_1": "",
        "scale_px_1": "",
        "scale_mm_2": "",
        "scale_px_2": "",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "0",
        "rect_top": "0",
        "rect_bottom": "0",
        "circle_center_x": "0",
        "circle_center_y": "0",
        "circle_diameter": "0",
        "start_time_min": "0",
        "start_time_sec": "0",
        "end_time_min": "5",
        "end_time_sec": "0",
        "outlier_threshold_mm": "80",
        "long_gap_threshold_frames": "30",
        "event_judge_frames": "30",
        "event_judge_unit": "frame",
        "event_judge_value": "30",
        "event_area_a": "2",
        "event_area_b": "1",
        "square_x_divisions": "11",
        "square_y_divisions": "7",
        "circle_radial_divisions": "3",
        "circle_angular_divisions": "8",
        "smoothing_enabled": "0",
        "smoothing_window": "1.0",
        "smoothing_window_unit": "sec",
        "smoothing_sigma": "1.0",
        "freezing_distance_mm": "10",
        "freezing_duration_sec": "1.2",
    },
    "OFT": {
        "test_type": "OFT",
        "tank_shape": "CIRCLE",
        "output_file_name": "",
        "frame_rate": "30",
        "pixel_per_mm": "0",
        "scale_mm_1": "",
        "scale_px_1": "",
        "scale_mm_2": "",
        "scale_px_2": "",
        "rotation_deg": "0",
        "origin_x": "0",
        "origin_y": "0",
        "rect_left": "0",
        "rect_right": "0",
        "rect_top": "0",
        "rect_bottom": "0",
        "circle_center_x": "0",
        "circle_center_y": "0",
        "circle_diameter": "0",
        "start_time_min": "0",
        "start_time_sec": "0",
        "end_time_min": "5",
        "end_time_sec": "0",
        "outlier_threshold_mm": "80",
        "long_gap_threshold_frames": "30",
        "event_judge_frames": "30",
        "event_judge_unit": "frame",
        "event_judge_value": "30",
        "event_area_a": "2",
        "event_area_b": "1",
        "square_x_divisions": "11",
        "square_y_divisions": "7",
        "circle_radial_divisions": "3",
        "circle_angular_divisions": "8",
        "smoothing_enabled": "0",
        "smoothing_window": "1.0",
        "smoothing_window_unit": "sec",
        "smoothing_sigma": "1.0",
        "freezing_distance_mm": "10",
        "freezing_duration_sec": "1.2",
    },
}

PAGE_TITLES = {
    "NNT": "【Square】Novel Tank Diving Test Analysis",
    "OFT_RECT": "【Square】Open Field Test Analysis",
    "OFT": "【Circular】Open Field Test Analysis",
}

# Demo tank geometry for the bundled demo trajectories.
# Square OFT reuses the NTT demo trajectory and tank size.
_NTT_DEMO = {
    "csv_url": "/static/demo/NTT_Demo_vol.2.csv",
    "filename": "NTT_Demo_vol.2.csv",
    "fields": {
        "rect_left": "350",
        "rect_right": "1617",
        "rect_top": "179",
        "rect_bottom": "1002",
        "rotation_deg": "0",
        "scale_mm_1": "140",
        "scale_px_1": "1263",
        "scale_mm_2": "120",
        "scale_px_2": "942",
    },
}
DEMO_DATA = {
    "NNT": _NTT_DEMO,
    "OFT_RECT": _NTT_DEMO,
    "OFT": {
        "csv_url": "/static/demo/OF_Demo.csv",
        "filename": "OF_Demo.csv",
        "fields": {
            "circle_center_x": "1012",
            "circle_center_y": "541",
            "circle_diameter": "1038",
            "scale_mm_1": "140",
            "scale_px_1": "1038",
            "scale_mm_2": "",
            "scale_px_2": "",
        },
    },
}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    _maybe_run_ttl_cleanup()
    form_values = _initial_form_values()
    context = _base_context(request, form_values)
    response = TEMPLATES.TemplateResponse(request, "index.html", context)
    return _with_session_cookie(request, response)


@app.get("/terms", response_class=HTMLResponse)
async def terms(request: Request) -> HTMLResponse:
    _maybe_run_ttl_cleanup()
    response = TEMPLATES.TemplateResponse(
        request, "terms.html", {"request": request, "site": SITE}
    )
    return _with_session_cookie(request, response)


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(request: Request, data_file: UploadFile = File(...)) -> HTMLResponse:
    _maybe_run_ttl_cleanup()
    form = await request.form()
    form_values = _initial_form_values(form.get("preset") or form.get("test_type") or "NNT")
    for key in FORM_FIELDS:
        if key in form and not isinstance(form[key], UploadFile):
            form_values[key] = str(form[key]).strip()

    errors: List[str] = []
    upload_name = data_file.filename or ""
    is_csv_upload = upload_name.lower().endswith(".csv")
    is_txt_upload = upload_name.lower().endswith(".txt")
    if data_file.filename is None or data_file.filename == "":
        errors.append("trajectory file is required")

    output_file_name_raw = str(form_values.get("output_file_name", "")).strip()
    if is_csv_upload:
        output_file_name_raw = Path(upload_name).stem
        form_values["output_file_name"] = output_file_name_raw
    output_file_name = sanitize_output_name(output_file_name_raw)
    if not output_file_name_raw and not is_csv_upload:
        errors.append("output file name is required")

    if errors:
        context = _base_context(request, form_values, errors)
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)

    now_utc = datetime.now(timezone.utc)
    history_dir = _session_history_dir(request, now=now_utc)
    _session_output_list_dir(request, now=now_utc)
    try:
        contents = await data_file.read()
        if not contents:
            raise ValueError("CSV file is empty")
        config = _build_config(form_values)

        run_targets: List[Dict[str, Any]] = []
        if is_txt_upload:
            fish_inputs = _prepare_txt_inputs(contents)
            use_index_suffix = len(fish_inputs) > 1
            for idx, fish_csv in enumerate(fish_inputs, start=1):
                suffix = f"_{idx}" if use_index_suffix else ""
                run_targets.append({"suffix": suffix, "bytes": fish_csv})
        else:
            run_targets.append({"suffix": "", "bytes": contents})

        completed_jobs: List[Path] = []
        result_contexts: List[Dict[str, Any]] = []
        timezone_name = _resolve_client_timezone(form_values.get("client_timezone"))
        created_at_str = _format_timestamp_for_display(now_utc, timezone_name)
        for target in run_targets:
            job_dir = create_job_dir(JOB_ROOT)
            completed_jobs.append(job_dir)
            input_path = job_dir / "input.csv"
            input_path.write_bytes(target["bytes"])

            requested_name = output_file_name + target["suffix"]
            analysis_result = run_pipeline(input_path, config, job_dir, created_at_str, upload_name, output_file_name)
            tank_shape = _tank_shape_label(config)
            
            history_entry = {
                "job_id": job_dir.name,
                "input_filename": data_file.filename,
                "created_at": created_at_str,
                "eventCount": analysis_result.stats.get("eventCount", 0),
                "timeSec": analysis_result.stats.get("zoneTimeSeconds", 0.0),
                "totalAnalysisSec": analysis_result.stats.get("totalAnalysisSeconds", 0.0),
                "validDurationSec": analysis_result.stats.get("validDurationSeconds", 0.0),
                "firstTouchSec": analysis_result.stats.get("firstTouchSeconds"),
                "secondTouchSec": analysis_result.stats.get("secondTouchSeconds"),
                "longGapFrames": analysis_result.stats.get("longGapFrames", 0),
                "longGapInTimeFrames": analysis_result.stats.get("longGapInTimeFrames", 0),
                "totalDistance": analysis_result.stats.get("totalDistance"),
                "averageVelocity": analysis_result.stats.get("averageVelocity"),
                "freezingSeconds": analysis_result.stats.get("freezingSeconds"),
                "freezingCount": analysis_result.stats.get("freezingCount"),
                "freezingMeanDuration": analysis_result.stats.get("freezingMeanDuration"),
                "activePhaseVelocity": analysis_result.stats.get("activePhaseVelocity"),
                "tankShape": tank_shape,
                "testType": config.test_type,
            }
            final_output_name = reserve_output_name_and_append_history(
                history_dir,
                requested_name=requested_name,
                entry=history_entry,
                now=now_utc,
                use_daily_prefix=not is_csv_upload,
            )
            result_contexts.append(_build_result_context(analysis_result, final_output_name, config.test_type))

        result_context = result_contexts[-1]
        if len(result_contexts) > 1:
            result_context["batchCount"] = len(result_contexts)

        cleanup_old_jobs(JOB_ROOT)
        sync_history_with_existing_jobs(history_dir, JOB_ROOT)
        context = _base_context(request, form_values, result=result_context)
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)
    except ValueError as exc:
        for path in locals().get("completed_jobs", []):
            shutil.rmtree(path, ignore_errors=True)
        errors = [str(exc)]
        context = _base_context(request, form_values, errors)
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)
    except Exception as exc:  # pragma: no cover - catch-all for unexpected errors
        for path in locals().get("completed_jobs", []):
            shutil.rmtree(path, ignore_errors=True)
        errors = ["Internal server error occurred"]
        context = _base_context(request, form_values, errors)
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)


@app.post("/output-list", response_class=HTMLResponse)
async def create_output_list(request: Request) -> HTMLResponse:
    _maybe_run_ttl_cleanup()
    form = await request.form()
    selected_ids = [str(v) for v in form.getlist("selected_jobs") if str(v).strip()]
    form_values = _initial_form_values(form.get("preset") or form.get("test_type") or "NNT")

    if not selected_ids:
        context = _base_context(request, form_values, errors=["Select at least one feature set for Output_List."])
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)

    if len(selected_ids) > MAX_HISTORY_ITEMS:
        context = _base_context(
            request, form_values, errors=[f"You can select up to {MAX_HISTORY_ITEMS} files for Output_List."]
        )
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)

    history = sync_history_with_existing_jobs(_session_history_dir(request), JOB_ROOT)
    history_map = {str(row.get("job_id")): row for row in history}
    rows = [history_map[job_id] for job_id in selected_ids if job_id in history_map]
    if not rows:
        context = _base_context(request, form_values, errors=["Selected history entries were not found."])
        response = TEMPLATES.TemplateResponse(request, "index.html", context)
        return _with_session_cookie(request, response)

    filename = _write_output_list(rows, _session_output_list_dir(request))
    output_result = {"file_name": filename, "url": f"/download-output-list/{filename}"}
    context = _base_context(request, form_values, output_list_result=output_result)
    response = TEMPLATES.TemplateResponse(request, "index.html", context)
    return _with_session_cookie(request, response)


@app.get("/download/{job_id}/{file_type}")
async def download(request: Request, job_id: str, file_type: str, minutes: Optional[int] = None) -> FileResponse:
    _maybe_run_ttl_cleanup()
    if not job_id.isalnum():
        raise HTTPException(status_code=404, detail="Job not found")
    # Only the session that ran the analysis may download its files.
    history_entry = _find_history_entry(request, job_id, create_if_missing=False)
    if history_entry is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job_dir = JOB_ROOT / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    base_name = history_entry.get("output_name", job_id)

    if file_type == "raw":
        path = job_dir / "raw_features.csv"
        download_name = f"{base_name}_feature.csv"
    elif file_type == "ag":
        path = job_dir / "ag_features.csv"
        download_name = f"{base_name}.csv"
    elif file_type == "events":
        path = job_dir / "event_timing.csv"
        download_name = f"{base_name}_events.csv"
    elif file_type == "zone":
        path = job_dir / "zone_summary.csv"
        download_name = f"{base_name}_zone_summary.csv"
    elif file_type == "heatmap":
        path = job_dir / "heatmap.csv"
        download_name = f"{base_name}_heatmap.csv"
    elif file_type == "log":
        path = job_dir / "job.log"
        download_name = f"{base_name}.log"
    elif file_type == "summary":
        if minutes is None:
            raise HTTPException(status_code=400, detail="minutes parameter is required")
        path = job_dir / f"summary_{minutes}min.csv"
        download_name = f"{base_name}_summary_{minutes}min.csv"
    else:
        raise HTTPException(status_code=404, detail="invalid file type")

    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, filename=download_name)


@app.get("/download-output-list/{filename}")
async def download_output_list(request: Request, filename: str) -> FileResponse:
    _maybe_run_ttl_cleanup()
    if "/" in filename or "\\" in filename:
        raise HTTPException(status_code=404, detail="invalid filename")
    if filename in {".", ".."}:
        raise HTTPException(status_code=404, detail="invalid filename")
    output_list_dir = _session_output_list_dir(request, create=False)
    if output_list_dir is None:
        raise HTTPException(status_code=404, detail="file not found")
    path = output_list_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, filename=filename)


@app.get("/viz/{job_id}")
async def viz_payload(request: Request, job_id: str) -> JSONResponse:
    _maybe_run_ttl_cleanup()
    if not job_id.isalnum():
        raise HTTPException(status_code=404, detail="Job not found")
    _require_job_owner(request, job_id)
    path = JOB_ROOT / job_id / "viz.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Visualization not found")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return JSONResponse(payload)


def _require_job_owner(request: Request, job_id: str) -> None:
    if _find_history_entry(request, job_id, create_if_missing=False) is None:
        raise HTTPException(status_code=404, detail="Job not found")


@app.get("/health", response_class=HTMLResponse)
async def healthcheck() -> HTMLResponse:
    _maybe_run_ttl_cleanup()
    return HTMLResponse("ok")


def _maybe_run_ttl_cleanup(now: datetime | None = None) -> None:
    """Periodically enforce TTL for session/output-list directories during runtime."""
    global _last_ttl_cleanup_at_utc
    current = now or datetime.utcnow()
    with _ttl_cleanup_lock:
        if _last_ttl_cleanup_at_utc is not None:
            if (current - _last_ttl_cleanup_at_utc) < timedelta(seconds=TTL_CLEANUP_INTERVAL_SECONDS):
                return
        cleanup_old_jobs(JOB_ROOT)
        cleanup_expired_dirs(SESSION_ROOT)
        cleanup_expired_dirs(OUTPUT_LIST_ROOT)
        _last_ttl_cleanup_at_utc = current


def _as_bool(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "on", "yes"}


def _tank_shape_label(config: AnalysisConfig) -> str:
    return "Circular" if config.tank_shape == "CIRCLE" else "Rectangular"


def _latency_label(test_types: List[str | None]) -> str:
    """Name the latency column for one test type; fall back to both zones otherwise."""
    kinds = set(test_types)
    if len(kinds) != 1:
        return LATENCY_LABEL_MIXED
    return LATENCY_LABELS.get(kinds.pop() or "", LATENCY_LABEL_MIXED)


def _format_optional_float(value: Any) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.2f}"


def _resolve_preset_name(form_values: Dict[str, str]) -> str:
    preset = (form_values.get("preset") or "").strip()
    if preset in PRESETS:
        return preset
    test_type = form_values.get("test_type") or "NNT"
    tank_shape = form_values.get("tank_shape") or ""
    if test_type == "NNT":
        return "NNT"
    if test_type == "OFT" and tank_shape == "RECTANGLE":
        return "OFT_RECT"
    if test_type == "OFT":
        return "OFT"
    return "NNT"


def _resolve_event_judge_frames(form_values: Dict[str, str], frame_rate: int) -> int:
    unit = (form_values.get("event_judge_unit") or "frame").strip().lower()
    if unit in {"sec", "second", "seconds"}:
        raw = form_values.get("event_judge_value") or form_values.get("event_judge_seconds") or "0"
        seconds = float(raw)
        return max(1, int(round(seconds * frame_rate)))
    raw = form_values.get("event_judge_value") or form_values.get("event_judge_frames") or "30"
    return max(1, int(float(raw)))


def _initial_form_values(preset: str = "NNT") -> Dict[str, str]:
    values = {field: "" for field in FORM_FIELDS}
    preset_values = PRESETS.get(preset, PRESETS["NNT"])
    values.update(preset_values)
    return values


def _base_context(
    request: Request,
    form_values: Dict[str, str],
    errors: List[str] | None = None,
    result: Dict[str, Any] | None = None,
    output_list_result: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    presets_json = json.dumps(PRESETS, ensure_ascii=False)
    history = sync_history_with_existing_jobs(_session_history_dir(request), JOB_ROOT)
    preset_name = _resolve_preset_name(form_values)
    return {
        "request": request,
        "form_values": form_values,
        "errors": errors or [],
        "result": result,
        "presets": presets_json,
        "page_title": PAGE_TITLES.get(preset_name, PAGE_TITLES["NNT"]),
        "active_preset": preset_name,
        "page_titles": json.dumps(PAGE_TITLES, ensure_ascii=False),
        "demo_data": json.dumps(DEMO_DATA, ensure_ascii=False),
        "history": history,
        "history_latency_label": _latency_label([row.get("testType") for row in history]),
        "history_limit": MAX_HISTORY_ITEMS,
        "output_list_result": output_list_result,
        "site": SITE,
    }


def _build_config(form_values: Dict[str, str]) -> AnalysisConfig:
    try:
        test_type = form_values["test_type"] or "NNT"
        long_gap_raw = (form_values.get("long_gap_threshold_frames") or "").strip()
        start_min_raw = (form_values.get("start_time_min") or "").strip()
        start_sec_raw = (form_values.get("start_time_sec") or "").strip()
        end_min_raw = (form_values.get("end_time_min") or "").strip()
        end_sec_raw = (form_values.get("end_time_sec") or "").strip()

        start_total_sec = float(start_min_raw or 0) * 60.0 + float(start_sec_raw or 0)
        if not end_min_raw and not end_sec_raw:
            end_total_sec = float(MAX_ANALYSIS_SECONDS)
        else:
            end_total_sec = float(end_min_raw or 0) * 60.0 + float(end_sec_raw or 0)

        payload: Dict[str, Any] = {
            "test_type": test_type,
            "tank_shape": form_values.get("tank_shape") or ("CIRCLE" if test_type == "OFT" else "RECTANGLE"),
            "frame_rate": int(form_values["frame_rate"]),
            "pixel_per_mm": _resolve_pixel_per_mm(form_values),
            "rotation_deg": form_values.get("rotation_deg"),
            "originX": float(form_values.get("origin_x", 0) or 0),
            "originY": float(form_values.get("origin_y", 0) or 0),
            "aggregation_minutes": [5],
            "outlier_threshold_mm": float(form_values["outlier_threshold_mm"]),
            "long_gap_threshold_frames": int(long_gap_raw) if long_gap_raw else None,
            "event_judge_frames": _resolve_event_judge_frames(form_values, int(form_values["frame_rate"])),
            "event_area_a": int(form_values.get("event_area_a") or 2),
            "event_area_b": int(form_values.get("event_area_b") or 1),
            "square_x_divisions": int(form_values.get("square_x_divisions") or 11),
            "square_y_divisions": int(form_values.get("square_y_divisions") or 7),
            "circle_radial_divisions": int(form_values.get("circle_radial_divisions") or 3),
            "circle_angular_divisions": int(form_values.get("circle_angular_divisions") or 8),
            "start_time_sec_total": start_total_sec,
            "end_time_sec_total": end_total_sec,
            "smoothing_enabled": _as_bool(form_values.get("smoothing_enabled")),
            "smoothing_window": float(form_values.get("smoothing_window") or 1.0),
            "smoothing_window_unit": (
                "sec"
                if (form_values.get("smoothing_window_unit") or "").strip().lower() in {"sec", "second", "seconds"}
                else "frame"
            ),
            "smoothing_sigma": float(form_values.get("smoothing_sigma") or 1.0),
            "freezing_distance_mm": float(form_values.get("freezing_distance_mm") or 10.0),
            "freezing_duration_sec": float(form_values.get("freezing_duration_sec") or 1.2),
        }

        tank_shape = payload["tank_shape"]
        if tank_shape == "RECTANGLE":
            payload["rectangle_tank"] = {
                "left": float(form_values["rect_left"]),
                "right": float(form_values["rect_right"]),
                "top": float(form_values["rect_top"]),
                "bottom": float(form_values["rect_bottom"]),
            }
            payload["circle_tank"] = None
        else:
            payload["circle_tank"] = {
                "centerX": float(form_values["circle_center_x"]),
                "centerY": float(form_values["circle_center_y"]),
                "diameter": float(form_values["circle_diameter"]),
            }
            payload["rectangle_tank"] = None

        return AnalysisConfig(**payload)
    except ValueError:
        raise
    except Exception as exc:  # pragma: no cover - collect ValidationError details
        raise ValueError(f"Failed to parse input values: {exc}") from exc


def _resolve_pixel_per_mm(form_values: Dict[str, str]) -> float:
    pairs = [
        (form_values.get("scale_mm_1", "").strip(), form_values.get("scale_px_1", "").strip()),
        (form_values.get("scale_mm_2", "").strip(), form_values.get("scale_px_2", "").strip()),
    ]
    mm_per_pix_ratios: List[float] = []
    for mm_raw, px_raw in pairs:
        if not mm_raw and not px_raw:
            continue
        if not mm_raw or not px_raw:
            raise ValueError("scale requires both mm and pix values")
        mm = float(mm_raw)
        px = float(px_raw)
        if mm <= 0 or px <= 0:
            raise ValueError("scale mm/pix must be positive values")
        mm_per_pix_ratios.append(mm / px)

    if mm_per_pix_ratios:
        mm_per_pix = sum(mm_per_pix_ratios) / len(mm_per_pix_ratios)
        return 1.0 / mm_per_pix

    direct = (form_values.get("pixel_per_mm") or "").strip()
    if not direct:
        raise ValueError("scale(mm/pix) or mm/pix measurement values required")
    mm_per_pix = float(direct)
    if mm_per_pix <= 0:
        raise ValueError("mm/pix must be positive value")
    return 1.0 / mm_per_pix


def _build_result_context(
    result: AnalysisResult, output_name: str | None = None, test_type: str | None = None
) -> Dict[str, Any]:
    job_id = result.job_dir.name
    return {
        "job_id": job_id,
        "output_name": output_name or job_id,
        "latency_label": _latency_label([test_type]),
        "stats": result.stats,
        "downloads": {
            "ag": f"/download/{job_id}/ag",
            "events": f"/download/{job_id}/events",
            "heatmap": f"/download/{job_id}/heatmap",
        },
        "viz_url": f"/viz/{job_id}",
    }


def _write_output_list(rows: List[Dict[str, Any]], output_list_root: Path) -> str:
    output_list_root.mkdir(parents=True, exist_ok=True)
    base = build_output_list_base_name(now=datetime.now())
    n = 1
    while True:
        candidate = base if n == 1 else f"{base}_({n})"
        path = output_list_root / f"{candidate}.csv"
        try:
            with path.open("x", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "Name",
                        _latency_label([row.get("testType") for row in rows]),
                        "Second Validated Entry (s)",
                        "Total Analysis (s)",
                        "Valid Duration (s)",
                        "Entry Duration (s)",
                        "Number of Entries",
                        "Long-term Missing Data (frame)",
                        "Long Gap in Time (frame)",
                        TOTAL_DISTANCE_LABEL,
                        "Average Velocity(mm/s)",
                        "Freezing Seconds",
                        "Freezing Count",
                        "Freezing Mean Duration (s)",
                        ACTIVE_PHASE_VELOCITY_LABEL,
                        "Tank Shape",
                        "Created",
                    ]
                )
                for row in rows:
                    writer.writerow(
                        [
                            row.get("output_name", ""),
                            row.get("firstTouchSec", ""),
                            row.get("secondTouchSec", ""),
                            row.get("totalAnalysisSec", 0.0),
                            row.get("validDurationSec", ""),
                            row.get("timeSec", ""),
                            row.get("eventCount", 0),
                            row.get("longGapFrames", 0),
                            row.get("longGapInTimeFrames", 0),
                            _format_optional_float(row.get("totalDistance")),
                            _format_optional_float(row.get("averageVelocity")),
                            _format_optional_float(row.get("freezingSeconds")),
                            row.get("freezingCount", "") if row.get("freezingCount") is not None else "",
                            _format_optional_float(row.get("freezingMeanDuration")),
                            _format_optional_float(row.get("activePhaseVelocity")),
                            row.get("tankShape", ""),
                            row.get("created_at", ""),
                        ]
                    )
            return path.name
        except FileExistsError:
            n += 1


def _resolve_client_timezone(raw_timezone: str | None) -> str:
    candidate = (raw_timezone or "").strip()
    if candidate:
        try:
            ZoneInfo(candidate)
            return candidate
        except ZoneInfoNotFoundError:
            pass
    return "Asia/Tokyo"


def _format_timestamp_for_display(dt_utc: datetime, timezone_name: str) -> str:
    tz = ZoneInfo(timezone_name)
    return dt_utc.astimezone(tz).strftime("%Y/%m/%d %H:%M:%S")


def _find_history_entry(request: Request, job_id: str, *, create_if_missing: bool = True) -> Dict[str, Any] | None:
    history_dir = _session_history_dir(request, create=create_if_missing)
    if history_dir is None:
        return None
    for row in sync_history_with_existing_jobs(history_dir, JOB_ROOT):
        if str(row.get("job_id")) == job_id:
            return row
    return None


def _get_or_create_session_id(request: Request, now: datetime | None = None) -> str:
    existing = getattr(request.state, "session_id", None)
    if isinstance(existing, str) and existing:
        return existing
    sid_raw = request.cookies.get(SESSION_COOKIE_NAME, "")
    sid = sid_raw if re.fullmatch(r"[0-9a-f]{32}", sid_raw) else uuid4().hex
    request.state.session_id = sid
    return sid


def _get_valid_session_id(request: Request) -> str | None:
    sid_raw = request.cookies.get(SESSION_COOKIE_NAME, "")
    if not re.fullmatch(r"[0-9a-f]{32}", sid_raw):
        return None
    return sid_raw


def _session_history_dir(request: Request, now: datetime | None = None, *, create: bool = True) -> Path | None:
    sid = _get_or_create_session_id(request, now=now) if create else _get_valid_session_id(request)
    if not sid:
        return None
    path = SESSION_ROOT / sid
    if create:
        path.mkdir(parents=True, exist_ok=True)
    elif not path.is_dir():
        return None
    _refresh_dir_mtime(path)
    return path


def _session_output_list_dir(request: Request, now: datetime | None = None, *, create: bool = True) -> Path | None:
    sid = _get_or_create_session_id(request, now=now) if create else _get_valid_session_id(request)
    if not sid:
        return None
    path = OUTPUT_LIST_ROOT / sid
    if create:
        path.mkdir(parents=True, exist_ok=True)
    elif not path.is_dir():
        return None
    _refresh_dir_mtime(path)
    return path


def _refresh_dir_mtime(path: Path) -> None:
    """Refresh directory mtime so active sessions are not purged as stale."""
    try:
        os.utime(path, None)
    except FileNotFoundError:
        # If directory disappeared between mkdir and utime, recreate once.
        path.mkdir(parents=True, exist_ok=True)
        os.utime(path, None)


def _split_tracker_txt_into_individuals(contents: bytes) -> List[bytes]:
    text = contents.decode("utf-8-sig", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("trajectory.txt is empty")

    rows = [_tokenize_tracker_line(line) for line in lines]
    if not rows or not rows[0]:
        raise ValueError("trajectory.txt format is invalid")
    width = len(rows[0])
    if width % 3 != 0:
        raise ValueError("trajectory.txt column count must be a multiple of 3")
    if any(len(row) != width for row in rows):
        raise ValueError("trajectory.txt column count is inconsistent across rows")

    if _is_tracker_header(rows[0]):
        rows = rows[1:]
    if not rows:
        raise ValueError("trajectory.txt has no data rows")

    fish_count = width // 3
    outputs: List[bytes] = []
    for fish_idx in range(fish_count):
        out_lines = ["x,y"]
        x_col = fish_idx * 3
        y_col = x_col + 1
        for row in rows:
            out_lines.append(f"{row[x_col]},{row[y_col]}")
        outputs.append(("\n".join(out_lines) + "\n").encode("utf-8"))
    return outputs


def _prepare_txt_inputs(contents: bytes) -> List[bytes]:
    """
    Split only idTracker multi-fish TXT (Xn,Yn,ProbIdn header).
    For generic TXT (including frame,x,y), keep the original input path.
    """
    text = contents.decode("utf-8-sig", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("trajectory.txt is empty")
    rows = [_tokenize_tracker_line(line) for line in lines]
    if not rows or not rows[0]:
        raise ValueError("trajectory.txt format is invalid")

    first_tokens = _tokenize_tracker_line(lines[0])
    has_probid_header = any(token.lower().startswith("probid") for token in first_tokens)
    if has_probid_header or _is_tracker_header(first_tokens):
        return _split_tracker_txt_into_individuals(contents)

    # Headerless idTracker text is treated as multi-individual only when it
    # looks like repeated X,Y,Prob triples (Prob in [0,1] or NaN).
    width = len(rows[0])
    if width >= 6 and width % 3 == 0 and all(len(row) == width for row in rows) and _looks_like_idtracker_prob_columns(
        rows
    ):
        return _split_tracker_txt_into_individuals(contents)

    return [contents]


def _looks_like_idtracker_prob_columns(rows: List[List[str]]) -> bool:
    if not rows:
        return False
    width = len(rows[0])
    prob_col_indices = list(range(2, width, 3))
    if not prob_col_indices:
        return False
    checked = 0
    for row in rows:
        for idx in prob_col_indices:
            token = row[idx].strip().lower()
            if token in {"nan", ""}:
                checked += 1
                continue
            try:
                value = float(token)
            except ValueError:
                return False
            if not (0.0 <= value <= 1.0):
                return False
            checked += 1
    return checked > 0


def _tokenize_tracker_line(line: str) -> List[str]:
    return [token for token in re.split(r"[\t,\s]+", line.strip()) if token]


def _is_tracker_header(tokens: List[str]) -> bool:
    if len(tokens) % 3 != 0:
        return False
    for idx in range(0, len(tokens), 3):
        x = tokens[idx].lower()
        y = tokens[idx + 1].lower()
        p = tokens[idx + 2].lower()
        if not (x.startswith("x") and y.startswith("y") and p.startswith("probid")):
            return False
    return True


def _with_session_cookie(request: Request, response: HTMLResponse) -> HTMLResponse:
    sid = _get_or_create_session_id(request)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=sid,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return response
