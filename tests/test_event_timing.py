import pandas as pd

from app.main import _resolve_event_judge_frames
from app.services import _event_timing_rows


def test_event_timing_start_inside_uses_in_zero():
    features = pd.DataFrame(
        {
            "frame": [10, 11, 12, 13],
            "eventZoneFlag": [1, 1, 0, 0],
            "eventTransition": [1, 0, -1, 0],
        }
    )
    rows = _event_timing_rows(features)
    assert rows == [{"event": 1, "in(frame)": 0, "out(frame)": 12}]


def test_event_timing_open_at_end_uses_last_frame():
    features = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3],
            "eventZoneFlag": [0, 1, 1, 1],
            "eventTransition": [0, 1, 0, 0],
        }
    )
    rows = _event_timing_rows(features)
    assert rows == [{"event": 1, "in(frame)": 1, "out(frame)": 3}]


def test_seconds_to_frames_uses_round():
    assert _resolve_event_judge_frames({"event_judge_unit": "sec", "event_judge_value": "1"}, 30) == 30
    assert _resolve_event_judge_frames({"event_judge_unit": "sec", "event_judge_value": "1.4"}, 30) == 42
    assert _resolve_event_judge_frames({"event_judge_unit": "frame", "event_judge_value": "15"}, 30) == 15
