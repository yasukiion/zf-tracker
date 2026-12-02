"""Regenerate the example outputs in examples/output/ from the bundled demo data.

The script drives the application exactly as a browser does: it posts the demo
CSVs to /analyze with the demo tank size and default settings, downloads each
per-frame CSV, and builds one Output_List.csv from the session history.

Run from the repository root:

    python examples/generate_examples.py
"""

import re
import shutil
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.main import DEMO_DATA, PRESETS, app  # noqa: E402

DEMO_DIR = REPO_ROOT / "app" / "static" / "demo"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TIMEZONE = "Asia/Tokyo"
FRAME_RATE = 30
JOB_LINK = re.compile(r"/download/([0-9a-f]+)/ag")
OUTPUT_LIST_LINK = re.compile(r"/download-output-list/([^\"']+\.csv)")

# (preset, demo CSV, smoothing on?, file name for the per-frame CSV)
RUNS = [
    ("NNT", "NTT_Demo_vol.2.csv", True, "NTT_Demo_vol.2.csv"),
    ("NNT", "NTT_Demo_vol.2.csv", False, "NTT_Demo_vol.2_smoothing_off.csv"),
    ("OFT", "OF_Demo.csv", True, "OF_Demo.csv"),
    ("OFT", "OF_Demo.csv", False, "OF_Demo_smoothing_off.csv"),
]


def _end_time_fields(csv_path: Path) -> dict[str, str]:
    """Match the browser: the window ends at the file length, rounded up to a second."""
    frame_span = sum(1 for _ in csv_path.open()) - 2
    end_seconds = -(-frame_span // FRAME_RATE)
    minutes, seconds = divmod(end_seconds, 60)
    return {"end_time_min": str(minutes), "end_time_sec": str(seconds)}


def _form_values(preset: str, csv_path: Path, smoothing_on: bool) -> dict[str, str]:
    return {
        **PRESETS[preset],
        **DEMO_DATA[preset]["fields"],
        **_end_time_fields(csv_path),
        "preset": preset,
        "smoothing_enabled": "1" if smoothing_on else "0",
        "client_timezone": TIMEZONE,
    }


def _analyze(client: TestClient, preset: str, csv_name: str, smoothing_on: bool) -> str:
    csv_path = DEMO_DIR / csv_name
    response = client.post(
        "/analyze",
        data=_form_values(preset, csv_path, smoothing_on),
        files={"data_file": (csv_name, csv_path.read_bytes(), "text/csv")},
    )
    response.raise_for_status()
    match = JOB_LINK.search(response.text)
    if match is None:
        raise RuntimeError(f"analysis of {csv_name} returned no result")
    return match.group(1)


def _download(client: TestClient, url: str, target: Path) -> None:
    response = client.get(url)
    response.raise_for_status()
    target.write_bytes(response.content)


def main() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    client = TestClient(app)
    job_ids = []
    for preset, csv_name, smoothing_on, output_name in RUNS:
        job_id = _analyze(client, preset, csv_name, smoothing_on)
        job_ids.append(job_id)
        _download(client, f"/download/{job_id}/ag", OUTPUT_DIR / output_name)

    response = client.post("/output-list", data={"selected_jobs": job_ids, "preset": "NNT"})
    response.raise_for_status()
    match = OUTPUT_LIST_LINK.search(response.text)
    if match is None:
        raise RuntimeError("Output_List was not created")
    _download(client, f"/download-output-list/{match.group(1)}", OUTPUT_DIR / "Output_List.csv")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
