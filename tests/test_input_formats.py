
import pytest
import pandas as pd
from pathlib import Path
from app.services import _load_and_validate

def test_standard_format(tmp_path):
    """frame, x, y header (standard)"""
    csv_path = tmp_path / "standard.csv"
    csv_path.write_text("frame,x,y\n0,10,20\n1,11,21\n2,12,22")
    
    df = _load_and_validate(csv_path)
    assert list(df.columns) == ["frame", "x", "y"]
    assert len(df) == 3
    assert df.iloc[0]["x"] == 10

def test_xy_header(tmp_path):
    """x, y header (idTracker style)"""
    csv_path = tmp_path / "xy.csv"
    csv_path.write_text("x,y\n10,20\n11,21\n12,22")
    
    df = _load_and_validate(csv_path)
    assert list(df.columns) == ["x", "y", "frame"] or list(df.columns) == ["frame", "x", "y"]
    assert len(df) == 3
    assert df.iloc[0]["frame"] == 0
    assert df.iloc[0]["x"] == 10

def test_no_header(tmp_path):
    """No header (just numbers)"""
    csv_path = tmp_path / "no_header.csv"
    csv_path.write_text("10,20\n11,21\n12,22")
    
    df = _load_and_validate(csv_path)
    assert len(df) == 3
    assert df.iloc[0]["frame"] == 0
    assert df.iloc[0]["x"] == 10
    assert df.iloc[0]["y"] == 20


def test_tab_no_header(tmp_path):
    csv_path = tmp_path / "tab_no_header.txt"
    csv_path.write_text("10\t20\n11\t21\n12\t22")

    df = _load_and_validate(csv_path)
    assert len(df) == 3
    assert df.iloc[0]["frame"] == 0
    assert df.iloc[0]["x"] == 10
    assert df.iloc[0]["y"] == 20


def test_space_no_header(tmp_path):
    csv_path = tmp_path / "space_no_header.txt"
    csv_path.write_text("10 20\n11 21\n12 22")

    df = _load_and_validate(csv_path)
    assert len(df) == 3
    assert df.iloc[0]["frame"] == 0
    assert df.iloc[0]["x"] == 10
    assert df.iloc[0]["y"] == 20


def test_idtracker_x1_y1_header_with_prob_column(tmp_path):
    csv_path = tmp_path / "idtracker.txt"
    csv_path.write_text("X1\tY1\tProbId1\t\n1505.9\t518.15\tNaN\t\n1503.9\t517.26\tNaN\t\n")

    df = _load_and_validate(csv_path)
    assert len(df) == 2
    assert list(df.columns) == ["frame", "x", "y"]
    assert df.iloc[0]["x"] == 1505.9
    assert df.iloc[0]["y"] == 518.15

def test_weird_header(tmp_path):
    """Weird header but 2 columns"""
    csv_path = tmp_path / "weird.csv"
    csv_path.write_text("foo,bar\n10,20\n11,21")
    
    df = _load_and_validate(csv_path)
    assert len(df) == 2
    assert df.iloc[0]["frame"] == 0
    assert df.iloc[0]["x"] == 10

def test_missing_columns_error(tmp_path):
    """3 columns but missing frame"""
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("a,b,c\n1,2,3")
    
    with pytest.raises(ValueError, match="CSV missing required columns"):
        _load_and_validate(csv_path)

def test_one_column_error(tmp_path):
    """1 column"""
    csv_path = tmp_path / "one_col.csv"
    csv_path.write_text("x\n10\n11")
    
    with pytest.raises(ValueError, match="CSV missing required columns"):
        _load_and_validate(csv_path)


def test_named_axis_all_nan_is_rejected(tmp_path):
    csv_path = tmp_path / "y_all_nan.csv"
    csv_path.write_text("frame,x,y\n0,50,NaN\n1,51,NaN\n2,52,NaN\n")

    with pytest.raises(ValueError, match="x/y columns contain only NaN values"):
        _load_and_validate(csv_path)


def test_named_x1_axis_all_nan_is_rejected(tmp_path):
    csv_path = tmp_path / "x1_all_nan.txt"
    csv_path.write_text("X1\tY1\tProbId1\nNaN\t20\tNaN\nNaN\t21\tNaN\n")

    with pytest.raises(ValueError, match="x/y columns contain only NaN values"):
        _load_and_validate(csv_path)


def test_inf_x_is_rejected(tmp_path):
    csv_path = tmp_path / "inf_x.csv"
    csv_path.write_text("frame,x,y\n0,0,0\n1,inf,1\n2,2,2\n")

    with pytest.raises(ValueError, match="x column contains non-finite values"):
        _load_and_validate(csv_path)


def test_inf_frame_is_rejected(tmp_path):
    csv_path = tmp_path / "inf_frame.csv"
    csv_path.write_text("frame,x,y\n0,0,0\ninf,1,1\n2,2,2\n")

    with pytest.raises(ValueError, match="frame column contains non-finite values"):
        _load_and_validate(csv_path)
