"""Post-processing tests on synthetic line maps rendered from a known homography (no model weights needed)."""

import numpy as np
import cv2
import pytest

from tennis_court import KEYPOINTS, LINE_NAMES, court_from_maps
from tennis_court.court import DOUBLES_HALF_WIDTH as W, HALF_LENGTH as L, SINGLES_HALF_WIDTH as S, SERVICE_LINE as V

MAP_W, MAP_H = 256, 144
# Court -> image homography for a typical behind-the-baseline view of a 1280x720 frame.
SRC = np.float64([[-W, -L], [W, -L], [W, L], [-W, L]])
DST = np.float64([[180, 690], [1100, 690], [880, 250], [400, 250]])
H_TRUE = cv2.getPerspectiveTransform(SRC.astype(np.float32), DST.astype(np.float32)).astype(np.float64)

LINE_SEGMENTS_M = {
    "near_baseline": ((-W, -L), (W, -L)), "far_baseline": ((-W, L), (W, L)),
    "left_sideline": ((-W, -L), (-W, L)), "right_sideline": ((W, -L), (W, L)),
    "net": ((-W, 0), (W, 0)), "center": ((0, -L), (0, L)),
    "left_singles": ((-S, -L), (-S, L)), "right_singles": ((S, -L), (S, L)),
    "near_service": ((-S, -V), (S, -V)), "far_service": ((-S, V), (S, V)),
}


def project(h, pts):
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), h).reshape(-1, 2)


def render_maps(h, size=(1280, 720), sigma=2.0, drop=()):
    w, hgt = size
    gx, gy = np.meshgrid(np.arange(MAP_W) + 0.5, np.arange(MAP_H) + 0.5)
    maps = np.zeros((len(LINE_NAMES), MAP_H, MAP_W), np.float32)
    for i, name in enumerate(LINE_NAMES):
        if name not in LINE_SEGMENTS_M or name in drop:
            continue
        a, b = project(h, LINE_SEGMENTS_M[name]) * np.array([MAP_W / w, MAP_H / hgt])
        d = b - a
        t = np.clip(((gx - a[0]) * d[0] + (gy - a[1]) * d[1]) / (d @ d), 0, 1)
        dist2 = (gx - a[0] - t * d[0]) ** 2 + (gy - a[1] - t * d[1]) ** 2
        maps[i] = np.exp(-dist2 / (2 * sigma**2))
    return maps


def test_recovers_keypoints_and_homography():
    court = court_from_maps(render_maps(H_TRUE), (1280, 720))
    assert court.ok
    truth = project(H_TRUE, [xy for _a, _b, xy in KEYPOINTS.values()])
    for (name, kp), t in zip(court.keypoints.items(), truth):
        assert kp is not None and kp.detected, name
        assert np.hypot(kp.x - t[0], kp.y - t[1]) < 1.5, name
    # image -> court round trip
    back = court.to_court(truth)
    assert np.abs(back - np.float64([xy for _a, _b, xy in KEYPOINTS.values()])).max() < 0.1


def test_missing_line_is_filled_by_homography():
    court = court_from_maps(render_maps(H_TRUE, drop=("left_sideline",)), (1280, 720))
    assert court.ok
    kp = court.keypoints["near_left"]
    assert kp is not None and not kp.detected and kp.confidence == 0.0
    t = project(H_TRUE, [KEYPOINTS["near_left"][2]])[0]
    assert np.hypot(kp.x - t[0], kp.y - t[1]) < 3.0


def test_off_frame_corner():
    # Shift the court so the near corners fall below the frame.
    shift = np.array([[1, 0, 0], [0, 1, 120], [0, 0, 1]], np.float64) @ H_TRUE
    court = court_from_maps(render_maps(shift), (1280, 720))
    assert court.ok
    kp = court.keypoints["near_left"]
    assert kp.y > 720 and not kp.in_frame


def test_empty_maps_are_not_ok():
    court = court_from_maps(np.zeros((len(LINE_NAMES), MAP_H, MAP_W), np.float32), (1280, 720))
    assert not court.ok and court.homography is None
    with pytest.raises(ValueError):
        court.to_court([[0, 0]])


def test_json_roundtrip():
    import json

    d = json.loads(court_from_maps(render_maps(H_TRUE), (1280, 720)).to_json())
    assert d["format"] == "tennis-court-detector/v1"
    assert set(d["keypoints"]) == set(KEYPOINTS)
    assert len(d["homography_image_to_court"]) == 3
