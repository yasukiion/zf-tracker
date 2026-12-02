import math

import pandas as pd
import pytest

from app.schemas import AnalysisConfig, TankRectangle
from app.services import _apply_transforms, _rectangle_bounds_mm

CORNER_X = 100.0
CORNER_Y = 500.0
TILT_DEG = 10.0
EDGE_LENGTH = 200.0
TANK_HEIGHT = 100.0
DEFAULT_TANK = TankRectangle(left=CORNER_X, right=400.0, top=200.0, bottom=CORNER_Y)


def make_config(
    rotation_deg: float,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    rectangle_tank: TankRectangle = DEFAULT_TANK,
) -> AnalysisConfig:
    return AnalysisConfig(
        test_type="NNT",
        frame_rate=2,
        pixel_per_mm=1.0,
        rotation_deg=rotation_deg,
        origin_x=origin_x,
        origin_y=origin_y,
        rectangle_tank=rectangle_tank,
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
    )


def transform_point(x: float, y: float, config: AnalysisConfig) -> tuple[float, float]:
    df = pd.DataFrame({"frame": [0], "x": [x], "y": [y]})
    processed = _apply_transforms(df, config)
    return float(processed["xMm"].iloc[0]), float(processed["yMm"].iloc[0])


def test_rotation_keeps_tank_lower_left_corner_in_place():
    config = make_config(rotation_deg=90.0 + TILT_DEG)

    x_mm, y_mm = transform_point(CORNER_X, CORNER_Y, config)

    assert x_mm == pytest.approx(CORNER_X)
    assert y_mm == pytest.approx(CORNER_Y)


def test_rotation_levels_tilted_bottom_edge_at_corner_height():
    # Bottom edge rising to the right by TILT_DEG on screen (y grows downward).
    rad = math.radians(TILT_DEG)
    edge_x = CORNER_X + EDGE_LENGTH * math.cos(rad)
    edge_y = CORNER_Y - EDGE_LENGTH * math.sin(rad)
    config = make_config(rotation_deg=90.0 + TILT_DEG)

    x_mm, y_mm = transform_point(edge_x, edge_y, config)

    assert x_mm == pytest.approx(CORNER_X + EDGE_LENGTH)
    assert y_mm == pytest.approx(CORNER_Y)


def test_degree_90_leaves_tank_bounds_unchanged():
    config = make_config(rotation_deg=90.0)

    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)

    assert bounds == pytest.approx({"left": CORNER_X, "right": 400.0, "top": 200.0, "bottom": CORNER_Y})


def test_rotated_bounds_keep_lower_left_corner_and_apply_origin():
    config = make_config(rotation_deg=90.0 + TILT_DEG, origin_x=10.0, origin_y=20.0)

    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)
    corner_x_mm, corner_y_mm = transform_point(CORNER_X, CORNER_Y, config)

    assert (corner_x_mm, corner_y_mm) == pytest.approx((CORNER_X - 10.0, CORNER_Y - 20.0))
    # Clockwise turn about the lower-left corner: that corner stays the leftmost point.
    assert bounds["left"] == pytest.approx(corner_x_mm)


def tilted_tank_corners(tilt_deg: float) -> dict[str, tuple[float, float]]:
    # Tank of EDGE_LENGTH x TANK_HEIGHT whose bottom edge rises to the right by tilt_deg.
    rad = math.radians(tilt_deg)
    lower_right = (CORNER_X + EDGE_LENGTH * math.cos(rad), CORNER_Y - EDGE_LENGTH * math.sin(rad))
    upper_left = (CORNER_X - TANK_HEIGHT * math.sin(rad), CORNER_Y - TANK_HEIGHT * math.cos(rad))
    upper_right = (lower_right[0] + upper_left[0] - CORNER_X, lower_right[1] + upper_left[1] - CORNER_Y)
    return {"lower_right": lower_right, "upper_left": upper_left, "upper_right": upper_right}


def tilted_tank_input(tilt_deg: float) -> TankRectangle:
    # Inputs as in the deg input definition: Left/Bottom from the lower-left corner,
    # Top from the upper-left corner, Right from the lower-right corner.
    corners = tilted_tank_corners(tilt_deg)
    return TankRectangle(
        left=CORNER_X,
        right=corners["lower_right"][0],
        top=corners["upper_left"][1],
        bottom=CORNER_Y,
    )


@pytest.mark.parametrize("tilt_deg", [TILT_DEG, -TILT_DEG])
def test_tilted_tank_bounds_match_the_real_tank(tilt_deg):
    config = make_config(rotation_deg=90.0 + tilt_deg, rectangle_tank=tilted_tank_input(tilt_deg))

    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)

    assert bounds == pytest.approx(
        {
            "left": CORNER_X,
            "right": CORNER_X + EDGE_LENGTH,
            "top": CORNER_Y - TANK_HEIGHT,
            "bottom": CORNER_Y,
        }
    )


@pytest.mark.parametrize("tilt_deg", [TILT_DEG, -TILT_DEG])
def test_tilted_tank_corners_land_on_the_bounds(tilt_deg):
    config = make_config(
        rotation_deg=90.0 + tilt_deg,
        origin_x=10.0,
        origin_y=20.0,
        rectangle_tank=tilted_tank_input(tilt_deg),
    )
    corners = tilted_tank_corners(tilt_deg)

    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)

    assert transform_point(*corners["lower_right"], config) == pytest.approx((bounds["right"], bounds["bottom"]))
    assert transform_point(*corners["upper_left"], config) == pytest.approx((bounds["left"], bounds["top"]))
    assert transform_point(*corners["upper_right"], config) == pytest.approx((bounds["right"], bounds["top"]))


def test_omitted_degree_means_no_tilt():
    config = AnalysisConfig(
        test_type="NNT",
        frame_rate=2,
        pixel_per_mm=1.0,
        origin_x=0.0,
        origin_y=0.0,
        rectangle_tank=DEFAULT_TANK,
        aggregation_minutes=[1],
        outlier_threshold_mm=1000.0,
    )

    bounds = _rectangle_bounds_mm(config.rectangle_tank, config)

    assert config.rotation_deg == 90.0
    assert bounds == pytest.approx({"left": CORNER_X, "right": 400.0, "top": 200.0, "bottom": CORNER_Y})
    assert transform_point(400.0, 200.0, config) == pytest.approx((400.0, 200.0))
