import csv

from app.main import LATENCY_LABEL_MIXED, TOTAL_DISTANCE_LABEL, _latency_label, _write_output_list


def make_row(name: str, test_type: str | None, total_distance: float | None = 123.456) -> dict:
    row = {"output_name": name, "totalDistance": total_distance, "tankShape": "Rectangular"}
    if test_type is not None:
        row["testType"] = test_type
    return row


def read_output_list(rows: list[dict], tmp_path) -> list[list[str]]:
    filename = _write_output_list(rows, tmp_path)
    with (tmp_path / filename).open(encoding="utf-8") as f:
        return list(csv.reader(f))


def test_latency_label_names_upper_half_for_nnt():
    assert _latency_label(["NNT", "NNT"]) == "Latency to Enter the Upper Half (s)"


def test_latency_label_names_center_area_for_oft():
    assert _latency_label(["OFT"]) == "Latency to Enter the Center Area (s)"


def test_latency_label_with_mixed_test_types_keeps_both_zones():
    assert _latency_label(["NNT", "OFT"]) == LATENCY_LABEL_MIXED


def test_latency_label_without_test_type_keeps_both_zones():
    # History saved before testType was recorded, or an empty history.
    assert _latency_label([None]) == LATENCY_LABEL_MIXED
    assert _latency_label([]) == LATENCY_LABEL_MIXED


def test_output_list_header_follows_selected_test_type(tmp_path):
    header = read_output_list([make_row("a", "OFT"), make_row("b", "OFT")], tmp_path)[0]

    assert header[1] == "Latency to Enter the Center Area (s)"


def test_output_list_header_with_mixed_rows_keeps_both_zones(tmp_path):
    header = read_output_list([make_row("a", "NNT"), make_row("b", "OFT")], tmp_path)[0]

    assert header[1] == LATENCY_LABEL_MIXED


def test_output_list_writes_total_distance(tmp_path):
    header, row = read_output_list([make_row("a", "NNT")], tmp_path)

    assert row[header.index(TOTAL_DISTANCE_LABEL)] == "123.46"


def test_output_list_leaves_total_distance_blank_for_old_history(tmp_path):
    header, row = read_output_list([make_row("a", None, total_distance=None)], tmp_path)

    assert row[header.index(TOTAL_DISTANCE_LABEL)] == ""
