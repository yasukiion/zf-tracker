"""Regression coverage for the minimum supported Freezing frame rate."""
import unittest

import pandas as pd
from pydantic import ValidationError

from app.schemas import AnalysisConfig
from app.services import _apply_transforms, _compute_features
from app.smoothing import attach_freezing


def config_for(fps, smoothing):
    return AnalysisConfig(
        test_type="NNT",
        frame_rate=fps,
        pixel_per_mm=1.0,
        rotation_deg=90,
        originX=0,
        originY=0,
        rectangle_tank=dict(left=0, right=100, top=0, bottom=100),
        outlier_threshold_mm=1000,
        smoothing_enabled=smoothing,
    )


def stationary_features(config):
    df = pd.DataFrame({"frame": range(40), "x": [50.0] * 40, "y": [50.0] * 40})
    processed = _apply_transforms(df, config)
    return attach_freezing(_compute_features(processed, config), config, processed)


class FreezingFrameRateTests(unittest.TestCase):
    def test_smoothing_on_rejects_unsupported_frame_rates(self):
        for fps in (1, 2, 3):
            with self.subTest(fps=fps):
                with self.assertRaisesRegex(ValidationError, "Freezing requires a frame rate of at least 4 fps"):
                    config_for(fps, True)

    def test_smoothing_off_still_analyzes_low_frame_rates(self):
        for fps in (1, 2, 3):
            with self.subTest(fps=fps):
                features = stationary_features(config_for(fps, False))
                self.assertNotIn("isFreezing", features.columns)
                self.assertIsNone(features.attrs["freezing_stats"]["freezingSeconds"])
                self.assertEqual(features.attrs["freezing_stats"]["activePhaseVelocity"], 0.0)

    def test_smoothing_on_detects_freezing_at_four_fps(self):
        features = stationary_features(config_for(4, True))
        self.assertEqual(features["isFreezing"].iloc[0], 0)
        self.assertEqual(features["isFreezing"].iloc[-1], 0)
        self.assertTrue(features["isFreezing"].iloc[1:-1].eq(1).all())
        self.assertEqual(features.attrs["freezing_stats"]["freezingSeconds"], 38 / 4)
