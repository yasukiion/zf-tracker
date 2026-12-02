"""Pydantic models for analysis parameters."""
import math

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from typing import Literal, Optional, List

MAX_ANALYSIS_SECONDS = 150 * 60
MAX_GRID_DIVISIONS = 200


class TankRectangle(BaseModel):
    left: float
    right: float
    top: float
    bottom: float

    @field_validator("left", "right", "top", "bottom")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Rectangle tank values must be finite numbers")
        return value

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.left >= self.right:
            raise ValueError("rect_left must be less than rect_right")
        if self.top >= self.bottom:
            raise ValueError("rect_top must be less than rect_bottom")
        return self


class TankCircle(BaseModel):
    center_x: float = Field(..., alias="centerX")
    center_y: float = Field(..., alias="centerY")
    diameter: float = Field(..., gt=0)

    @field_validator("center_x", "center_y", "diameter")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Circle tank values must be finite numbers")
        return value


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    test_type: Literal["NNT", "OFT"]
    tank_shape: Literal["RECTANGLE", "CIRCLE"] = "RECTANGLE"
    frame_rate: int = Field(..., gt=0)
    pixel_per_mm: float = Field(..., gt=0)
    # 90 means no tilt. The validator turns 0 and blank into 90, but it does not
    # run on defaults, so the default itself must be 90.
    rotation_deg: float = 90.0
    origin_x: float = Field(..., alias="originX")
    origin_y: float = Field(..., alias="originY")
    rectangle_tank: Optional[TankRectangle] = None
    circle_tank: Optional[TankCircle] = Field(None, alias="circleTank")
    aggregation_minutes: List[int] = Field(default_factory=lambda: [5])
    outlier_threshold_mm: float = Field(..., gt=0)
    long_gap_threshold_frames: Optional[int] = Field(30, ge=0)
    event_judge_frames: int = Field(30, ge=1)
    event_area_a: int = Field(3, gt=0)
    event_area_b: int = Field(1, gt=0)
    square_x_divisions: int = Field(11, ge=1, le=MAX_GRID_DIVISIONS)
    square_y_divisions: int = Field(7, ge=1, le=MAX_GRID_DIVISIONS)
    circle_radial_divisions: int = Field(3, ge=1, le=MAX_GRID_DIVISIONS)
    circle_angular_divisions: int = Field(8, ge=1, le=MAX_GRID_DIVISIONS)
    start_time_sec_total: float = Field(0.0, ge=0, le=MAX_ANALYSIS_SECONDS)
    end_time_sec_total: Optional[float] = Field(300.0, gt=0, le=MAX_ANALYSIS_SECONDS)
    # Default OFF so output matches the unsmoothed baseline.
    smoothing_enabled: bool = False
    # Window size (sec or frame) + dimensionless sigma.
    smoothing_window: float = Field(1.0, gt=0)
    smoothing_window_unit: Literal["frame", "sec"] = "sec"
    smoothing_sigma: float = Field(1.0, ge=0.01, le=30)
    # Legacy field; sigma is dimensionless. Kept for preset backward compatibility.
    smoothing_sigma_unit: Literal["frame", "sec"] = "frame"
    # Instantaneous Rate threshold (mm/s). Field name kept so existing forms still post.
    # Used only when smoothing_enabled is True. Default 10 stays.
    freezing_distance_mm: float = Field(10.0, gt=0)
    # Seconds the rate must stay at or below the threshold. Default 1.2 stays.
    freezing_duration_sec: float = Field(1.2, gt=0)

    @model_validator(mode="after")
    def check_freezing_frame_rate(self):
        # round(fps / 6) is zero at 1–3 fps (including round(0.5) == 0).
        # Reject instead of widening the agreed instantaneous-rate window.
        if self.smoothing_enabled and self.frame_rate < 4:
            raise ValueError("Freezing requires a frame rate of at least 4 fps")
        return self

    @field_validator("aggregation_minutes")
    @classmethod
    def validate_intervals(cls, value: List[int]) -> List[int]:
        if not value:
            raise ValueError("at least one aggregation interval must be specified")
        if any(v <= 0 for v in value):
            raise ValueError("aggregation intervals must be positive integers")
        return value

    @model_validator(mode="before")
    @classmethod
    def infer_tank_shape(cls, data):
        if not isinstance(data, dict):
            return data
        test_type = data.get("test_type")
        if not data.get("tank_shape"):
            data["tank_shape"] = "CIRCLE" if test_type == "OFT" else "RECTANGLE"
        return data

    @model_validator(mode="after")
    def check_tank(self):
        if self.test_type == "NNT" and self.tank_shape == "CIRCLE":
            raise ValueError("NNT + CIRCLE is not supported")
        if self.tank_shape == "RECTANGLE" and self.rectangle_tank is None:
            raise ValueError("Rectangle tank information is required")
        if self.tank_shape == "CIRCLE" and self.circle_tank is None:
            raise ValueError("Circle tank information is required")
        return self

    @field_validator("rotation_deg", mode="before")
    @classmethod
    def validate_rotation_deg(cls, value):
        if value in (None, ""):
            return 90.0
        deg = float(value)
        if deg == 0:
            return 90.0
        if deg < 45 or deg > 135:
            raise ValueError("deg must be 45-135, 0, or blank")
        return deg

    @field_validator("end_time_sec_total", mode="before")
    @classmethod
    def normalize_omitted_end_time(cls, value):
        if value is None or value == "":
            return MAX_ANALYSIS_SECONDS
        return value

    @field_validator("end_time_sec_total")
    @classmethod
    def validate_time_range(cls, value, info):
        start = info.data.get("start_time_sec_total", 0.0)
        if value is not None and value <= start:
            raise ValueError("End time must be greater than Start time")
        return value
