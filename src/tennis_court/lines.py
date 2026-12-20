"""Fit one straight line to each predicted line map (weighted RANSAC, then total least squares)."""

from __future__ import annotations

import numpy as np


def _tls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted total-least-squares line (a, b, c) with a^2 + b^2 = 1."""
    ws = w.sum()
    cx = (w * x).sum() / ws
    cy = (w * y).sum() / ws
    dx = x - cx
    dy = y - cy
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]])
    _vals, vecs = np.linalg.eigh(cov)
    a, b = vecs[:, 0]
    return np.array([a, b, -(a * cx + b * cy)])


def fit_line(
    prob: np.ndarray, rng: np.random.Generator, thresh: float = 0.25, inlier: float = 3.0, iters: int = 200
) -> tuple[np.ndarray | None, float]:
    """Line (a, b, c) in map pixels and a confidence in [0, 1], or (None, peak) if no line is found.

    Map pixel (i, j) covers [j, j+1] x [i, i+1], so its center is (j + 0.5, i + 0.5).
    """
    peak = float(prob.max())
    if peak < thresh:
        return None, peak
    ys, xs = np.nonzero(prob >= max(thresh, 0.3 * peak))
    if xs.size < 6:
        return None, peak
    x = xs.astype(np.float64) + 0.5
    y = ys.astype(np.float64) + 0.5
    w = prob[ys, xs].astype(np.float64)
    best_score, best_in = -1.0, None
    for i, j in rng.choice(xs.size, size=(iters, 2), p=w / w.sum()):
        if i == j:
            continue
        a, b = y[j] - y[i], x[i] - x[j]
        norm = np.hypot(a, b)
        if norm < 2.0:
            continue
        a, b = a / norm, b / norm
        c = -(a * x[i] + b * y[i])
        inl = np.abs(a * x + b * y + c) < inlier
        score = float(w[inl].sum())
        if score > best_score:
            best_score, best_in = score, inl
    if best_in is None or best_in.sum() < 6:
        return None, peak
    line = _tls(x[best_in], y[best_in], w[best_in])
    inl = np.abs(line[0] * x + line[1] * y + line[2]) < inlier
    if inl.sum() >= 6:
        line = _tls(x[inl], y[inl], w[inl])
    return line, float(w[inl].mean())


def map_line_to_image(line: np.ndarray, map_wh: tuple[int, int], image_wh: tuple[int, int]) -> np.ndarray:
    """Rescale a map-pixel line to image pixels, normalized so a^2 + b^2 = 1."""
    a = line[0] * map_wh[0] / image_wh[0]
    b = line[1] * map_wh[1] / image_wh[1]
    n = np.hypot(a, b)
    return np.array([a / n, b / n, line[2] / n])


def intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]
