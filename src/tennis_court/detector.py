"""CourtDetector: frames in, court geometry (homography + keypoints + lines) out."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .court import GROUND_LINES, KEYPOINTS, LINE_NAMES, SEGMENTS
from .lines import fit_line, intersect, map_line_to_image
from .weights import default_model_path

INPUT_W, INPUT_H = 512, 288
INLIER_MAP_PX = 3.0  # RANSAC band in map pixels (1.5 px of the stride-4 maps, scaled to stride 2)
ASPECT = 16 / 9
ASPECT_TOLERANCE = 0.01
MIN_INLIERS = 6
MIN_INLIER_RATIO = 0.6  # share of line intersections that agree with the homography


@dataclass
class Keypoint:
    x: float
    y: float
    confidence: float  # min line-fit confidence of the two lines that meet here; 0 if not directly detected
    in_frame: bool
    detected: bool  # both lines were found and the intersection agreed with the homography


@dataclass
class Court:
    width: int
    height: int
    ok: bool
    homography: np.ndarray | None  # image px -> court meters
    keypoints: dict[str, Keypoint | None]
    lines: dict[str, tuple[np.ndarray, float] | None]  # name -> ((a, b, c) in image px, confidence)
    reprojection_error_px: float | None = None
    inlier_ratio: float = 0.0  # share of detected intersections consistent with the homography
    frames_used: int = 1
    court_to_image: np.ndarray | None = field(default=None, repr=False)

    def to_court(self, points_px) -> np.ndarray:
        """Image pixels [N, 2] -> court meters [N, 2] (ground plane)."""
        return _apply(self._require(self.homography), points_px)

    def to_image(self, points_m) -> np.ndarray:
        """Court meters [N, 2] -> image pixels [N, 2]."""
        return _apply(self._require(self.court_to_image), points_m)

    def _require(self, h: np.ndarray | None) -> np.ndarray:
        if h is None:
            raise ValueError("no court homography for this frame (court.ok is False)")
        return h

    def draw(self, image: np.ndarray, color=(0, 255, 255), thickness: int = 2, labels: bool = False) -> np.ndarray:
        """Copy of `image` (BGR) with the projected court model and keypoints drawn on it."""
        out = image.copy()
        if self.court_to_image is not None:
            rect = (0, 0, out.shape[1], out.shape[0])
            for p, q in SEGMENTS:
                a, b = self.to_image([p, q])
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    continue
                a = np.clip(a, -1e5, 1e5).round().astype(int)
                b = np.clip(b, -1e5, 1e5).round().astype(int)
                visible, a2, b2 = cv2.clipLine(rect, tuple(a.tolist()), tuple(b.tolist()))
                if visible:
                    cv2.line(out, a2, b2, color, thickness, cv2.LINE_AA)
        for name, kp in self.keypoints.items():
            if kp is None or not kp.in_frame:
                continue
            c = (int(round(kp.x)), int(round(kp.y)))
            cv2.circle(out, c, thickness + 3, (0, 0, 255) if kp.detected else (255, 128, 0), -1, cv2.LINE_AA)
            if labels:
                cv2.putText(out, name, (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def to_dict(self) -> dict:
        def mat(m):
            return None if m is None else np.asarray(m).round(10).tolist()

        return {
            "format": "tennis-court-detector/v1",
            "width": self.width,
            "height": self.height,
            "ok": self.ok,
            "frames_used": self.frames_used,
            "court_frame": "meters; origin on the ground at the net center; +x right as seen from the camera; "
            "+y toward the far baseline",
            "homography_image_to_court": mat(self.homography),
            "homography_court_to_image": mat(self.court_to_image),
            "reprojection_error_px": None if self.reprojection_error_px is None else round(self.reprojection_error_px, 3),
            "inlier_ratio": round(self.inlier_ratio, 3),
            "keypoints": {
                n: None if k is None else {
                    "x": round(k.x, 2), "y": round(k.y, 2), "confidence": round(k.confidence, 3),
                    "in_frame": k.in_frame, "detected": k.detected,
                }
                for n, k in self.keypoints.items()
            },
            "lines": {
                n: None if v is None else {"a": float(v[0][0]), "b": float(v[0][1]), "c": float(v[0][2]),
                                           "confidence": round(v[1], 3)}
                for n, v in self.lines.items()
            },
        }

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text + "\n")
        return text


def _apply(h: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(-1, 2)


def _to_rgb(frame, color: str) -> np.ndarray:
    if isinstance(frame, (str, Path)):
        img = cv2.imread(str(frame), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(frame)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if not isinstance(frame, np.ndarray):  # e.g. a PIL image, which is RGB
        return np.asarray(frame.convert("RGB"))
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 image, got shape {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {frame.dtype}")
    if color == "bgr":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if color == "rgb":
        return frame
    raise ValueError("color must be 'bgr' or 'rgb'")


def _convex_quad(pts: np.ndarray) -> bool:
    def cross(u, v):
        return u[0] * v[1] - u[1] * v[0]

    signs = [np.sign(cross(pts[(i + 1) % 4] - pts[i], pts[(i + 2) % 4] - pts[(i + 1) % 4])) for i in range(4)]
    return len(set(signs)) == 1 and signs[0] != 0


class CourtDetector:
    """Tennis court detector.

    >>> det = CourtDetector()
    >>> court = det.detect("frame.jpg")
    >>> court.keypoints["far_left"], court.to_court([[640, 500]])
    """

    def __init__(self, model_path: str | Path | None = None, providers: Sequence[str] | None = None,
                 batch_size: int = 4) -> None:
        import onnxruntime as ort

        path = Path(model_path) if model_path else default_model_path()
        self.session = ort.InferenceSession(str(path), providers=list(providers or ["CPUExecutionProvider"]))
        self.batch_size = batch_size

    # ---- model ------------------------------------------------------------------------------
    def line_maps(self, frames: Iterable, color: str = "bgr") -> tuple[np.ndarray, tuple[int, int], int]:
        """Mean line probability maps [11, 144, 256] over the frames, the frame size (w, h), and the frame count."""
        total, n, size, batch = None, 0, None, []

        def flush():
            nonlocal total
            x = np.ascontiguousarray(np.stack(batch).transpose(0, 3, 1, 2).astype(np.float32))
            s = self.session.run(None, {"rgb": x})[0].sum(0)
            total = s if total is None else total + s
            batch.clear()

        for frame in frames:
            rgb = _to_rgb(frame, color)
            hw = (rgb.shape[1], rgb.shape[0])
            if size is None:
                size = hw
                if abs(hw[0] / hw[1] - ASPECT) > ASPECT * ASPECT_TOLERANCE:
                    warnings.warn(f"frame is {hw[0]}x{hw[1]}; v1 supports landscape 16:9 video only, "
                                  "so results on other aspect ratios are unreliable", stacklevel=3)
            elif hw != size:
                raise ValueError(f"all frames must be the same size ({size} vs {hw})")
            batch.append(cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA))
            n += 1
            if len(batch) == self.batch_size:
                flush()
        if batch:
            flush()
        if n == 0:
            raise ValueError("no frames given")
        return total / n, size, n

    # ---- public API -------------------------------------------------------------------------
    def detect(self, frame, color: str = "bgr") -> Court:
        """Detect the court in one image (path, PIL image, or HxWx3 uint8 array; arrays are BGR by default)."""
        return self.detect_frames([frame], color=color)

    def detect_frames(self, frames: Iterable, color: str = "bgr") -> Court:
        """One court for several frames from a fixed camera (line maps are averaged, so players occlude less)."""
        probs, size, n = self.line_maps(frames, color)
        court = court_from_maps(probs, size)
        court.frames_used = n
        return court

    def detect_video(self, path: str | Path, n_frames: int = 8, start: float = 0.05, end: float = 0.95) -> Court:
        """One court for a fixed-camera video, from `n_frames` frames spread over [start, end] of its length."""
        return self.detect_frames(sample_frames(path, n_frames, start, end))


def sample_frames(path: str | Path, n_frames: int = 8, start: float = 0.05, end: float = 0.95) -> list[np.ndarray]:
    """BGR frames spread evenly over a video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    try:
        if count > 0:
            for idx in np.linspace(start * (count - 1), end * (count - 1), n_frames).round().astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
        if not frames:  # unknown length or seeking failed: take the first frames
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while len(frames) < n_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"could not read frames from {path}")
    return frames


def court_from_maps(probs: np.ndarray, size: tuple[int, int], seed: int = 0) -> Court:
    """Line probability maps [11, H, W] + frame size (w, h) -> Court."""
    w, h = size
    k, map_h, map_w = probs.shape
    rng = np.random.default_rng(seed)
    lines: dict[str, tuple[np.ndarray, float] | None] = {}
    for i, name in enumerate(LINE_NAMES[:k]):
        line, conf = fit_line(probs[i], rng, inlier=INLIER_MAP_PX)
        lines[name] = None if line is None else (map_line_to_image(line, (map_w, map_h), (w, h)), conf)

    # Intersections of detected ground lines.
    names, img_pts, court_pts, confs = [], [], [], []
    for name, (la, lb, xy) in KEYPOINTS.items():
        if lines.get(la) is None or lines.get(lb) is None:
            continue
        p = intersect(lines[la][0], lines[lb][0])
        if p is None or not (-w <= p[0] <= 2 * w and -h <= p[1] <= 2 * h):
            continue
        names.append(name)
        img_pts.append(p)
        court_pts.append(xy)
        confs.append(min(lines[la][1], lines[lb][1]))

    h_c2i, inliers = None, np.zeros(len(names), bool)
    if len(names) >= 4:
        h_c2i, mask = cv2.findHomography(np.float64(court_pts), np.float64(img_pts), cv2.RANSAC,
                                         ransacReprojThreshold=max(3.0, 0.01 * w), maxIters=2000, confidence=0.999)
        if h_c2i is not None:
            inliers = mask.ravel().astype(bool)
            corners = _apply(h_c2i, [KEYPOINTS[n][2] for n in ("near_left", "near_right", "far_right", "far_left")])
            # Reject degenerate fits: the court outline must be a convex quad with the far side above the near side.
            if not (np.isfinite(corners).all() and _convex_quad(corners)
                    and corners[2:, 1].mean() < corners[:2, 1].mean()):
                h_c2i, inliers = None, np.zeros(len(names), bool)

    keypoints: dict[str, Keypoint | None] = {n: None for n in KEYPOINTS}
    reproj = None
    if h_c2i is not None:
        proj = _apply(h_c2i, [xy for _a, _b, xy in KEYPOINTS.values()])
        found = {n: (img_pts[i], confs[i], inliers[i]) for i, n in enumerate(names)}
        for (name, p) in zip(KEYPOINTS, proj):
            det = found.get(name)
            used = bool(det is not None and det[2])
            keypoints[name] = Keypoint(float(p[0]), float(p[1]), float(det[1]) if used else 0.0,
                                       bool(0 <= p[0] < w and 0 <= p[1] < h), used)
        if inliers.any():
            idx = np.flatnonzero(inliers)
            err = np.linalg.norm(np.float64(img_pts)[idx] - _apply(h_c2i, np.float64(court_pts)[idx]), axis=1)
            reproj = float(err.mean())
    else:
        for i, n in enumerate(names):
            p = img_pts[i]
            keypoints[n] = Keypoint(float(p[0]), float(p[1]), float(confs[i]), bool(0 <= p[0] < w and 0 <= p[1] < h), True)

    ratio = float(inliers.sum()) / len(names) if names else 0.0
    ok = h_c2i is not None and int(inliers.sum()) >= MIN_INLIERS and ratio >= MIN_INLIER_RATIO
    return Court(
        width=w, height=h, ok=ok,
        homography=None if h_c2i is None else np.linalg.inv(h_c2i),
        court_to_image=h_c2i,
        keypoints=keypoints, lines=lines, reprojection_error_px=reproj, inlier_ratio=ratio,
    )


__all__ = ["CourtDetector", "Court", "Keypoint", "court_from_maps", "sample_frames", "GROUND_LINES"]
