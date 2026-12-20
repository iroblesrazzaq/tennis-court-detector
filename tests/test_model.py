"""End-to-end check with the real ONNX model. Set TENNIS_COURT_MODEL to a local model file, or
TENNIS_COURT_TEST_DOWNLOAD=1 to download it; skipped otherwise."""

import os

import numpy as np
import pytest

from tennis_court import CourtDetector

MODEL = os.environ.get("TENNIS_COURT_MODEL")
if not MODEL and not os.environ.get("TENNIS_COURT_TEST_DOWNLOAD"):
    pytest.skip("no model available", allow_module_level=True)


def test_runs_on_blank_frame():
    det = CourtDetector(MODEL)
    court = det.detect(np.zeros((720, 1280, 3), np.uint8))
    assert court.width == 1280 and court.height == 720
    assert not court.ok  # nothing to find


def test_warns_on_non_16_9():
    det = CourtDetector(MODEL)
    with pytest.warns(UserWarning, match="16:9"):
        det.detect(np.zeros((480, 640, 3), np.uint8))
