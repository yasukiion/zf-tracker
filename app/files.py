from __future__ import annotations

"""Create and clean up job directories."""
from contextlib import contextmanager
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import re
from typing import Any, Dict, List
import uuid

try:
    import fcntl  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Windows
    fcntl = None
    import msvcrt  # type: ignore[import-not-found]

RETENTION_HOURS = 24
MAX_HISTORY_ITEMS = 250
HISTORY_INDEX_NAME = "index.json"
HISTORY_LOCK_NAME = ".index.lock"


def create_job_dir(base_dir: Path) -> Path:
    job_id = uuid.uuid4().hex
    job_dir = base_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    return job_dir


def cleanup_old_jobs(base_dir: Path) -> None:
    cutoff = datetime.utcnow() - timedelta(hours=RETENTION_HOURS)
    for path in base_dir.glob("*/job.log"):
        completed_at = datetime.utcfromtimestamp(path.stat().st_mtime)
        if completed_at < cutoff:
            shutil.rmtree(path.parent, ignore_errors=True)


def cleanup_expired_dirs(base_dir: Path, *, retention_hours: int = RETENTION_HOURS) -> None:
    cutoff = datetime.utcnow() - timedelta(hours=retention_hours)
    if not base_dir.exists():
        return
    for path in base_dir.iterdir():
        if not path.is_dir():
            continue
        try:
            updated_at = datetime.utcfromtimestamp(path.stat().st_mtime)
        except FileNotFoundError:
            # Another process may remove this directory between iterdir/stat.
            continue
        if updated_at < cutoff:
            shutil.rmtree(path, ignore_errors=True)


def sanitize_output_name(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        return "output"
    value = re.sub(r"[^\w\-]+", "_", value, flags=re.UNICODE).strip("_")
    return value or "output"


def build_daily_output_name(base_name: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%y%m%d")
    return f"{stamp}_output_{sanitize_output_name(base_name)}"


def build_output_list_base_name(now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%y%m%d_%H%M")
    return f"{stamp}_Output_List"


def unique_suffix_name(base_name: str, existing_names: List[str]) -> str:
    existing = set(existing_names)
    if base_name not in existing:
        return base_name
    n = 2
    while True:
        candidate = f"{base_name}_({n})"
        if candidate not in existing:
            return candidate
        n += 1


def _index_path(history_dir: Path) -> Path:
    return history_dir / HISTORY_INDEX_NAME


def _lock_path(history_dir: Path) -> Path:
    return history_dir / HISTORY_LOCK_NAME


@contextmanager
def _history_lock(history_dir: Path):
    history_dir.mkdir(parents=True, exist_ok=True)
    lock_file = _lock_path(history_dir)
    with lock_file.open("a+", encoding="utf-8") as fp:
        _acquire_lock(fp)
        try:
            yield
        finally:
            _release_lock(fp)


def _acquire_lock(fp) -> None:
    if fcntl is not None:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        return
    if os.path.getsize(fp.name) == 0:
        fp.write("0")
        fp.flush()
    fp.seek(0)
    msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)


def _release_lock(fp) -> None:
    if fcntl is not None:
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        return
    fp.seek(0)
    msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)


def load_history(history_dir: Path) -> List[Dict[str, Any]]:
    path = _index_path(history_dir)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    rows: List[Dict[str, Any]] = []
    for item in payload:
        if isinstance(item, dict) and item.get("job_id"):
            rows.append(item)
    return rows


def save_history(history_dir: Path, rows: List[Dict[str, Any]]) -> None:
    path = _index_path(history_dir)
    trimmed = rows[:MAX_HISTORY_ITEMS]
    path.write_text(json.dumps(trimmed, ensure_ascii=False, indent=2), encoding="utf-8")


def next_daily_output_name(history_dir: Path, requested_name: str, now: datetime | None = None) -> str:
    base = build_daily_output_name(requested_name, now=now)
    history = load_history(history_dir)
    existing = [str(row.get("output_name") or "") for row in history]
    return unique_suffix_name(base, existing)


def append_history(history_dir: Path, entry: Dict[str, Any]) -> None:
    with _history_lock(history_dir):
        history = load_history(history_dir)
        history.insert(0, entry)
        save_history(history_dir, history)


def reserve_output_name_and_append_history(
    history_dir: Path,
    requested_name: str,
    entry: Dict[str, Any],
    now: datetime | None = None,
    use_daily_prefix: bool = True,
) -> str:
    with _history_lock(history_dir):
        history = load_history(history_dir)
        if use_daily_prefix:
            base = build_daily_output_name(requested_name, now=now)
        else:
            base = sanitize_output_name(requested_name)
        existing = [str(row.get("output_name") or "") for row in history]
        final_output_name = unique_suffix_name(base, existing)
        with_name = dict(entry)
        with_name["output_name"] = final_output_name
        history.insert(0, with_name)
        save_history(history_dir, history)
    return final_output_name


def sync_history_with_existing_jobs(history_dir: Path, jobs_root: Path) -> List[Dict[str, Any]]:
    with _history_lock(history_dir):
        history = load_history(history_dir)
        filtered = [row for row in history if (jobs_root / str(row.get("job_id") or "")).is_dir()]
        if len(filtered) != len(history):
            save_history(history_dir, filtered)
        return filtered
