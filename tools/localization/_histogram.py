"""2D histogram (grid Bayes) filter with range-to-landmark observations.

Ported from PythonRobotics ``Localization/histogram_filter/histogram_filter.py``.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream:

- the ``GridMap`` object is unpacked into explicit arguments: the belief
  array, ``bounds``, ``resolution`` and the sub-cell motion ``residual``
  (upstream's ``grid_map.dx/dy``) go in and come out;
- the per-cell Python loops are vectorised;
- when an observation is so unlikely that the whole belief underflows to
  zero, the belief is reset to uniform and reported (upstream returns NaN).

Kept from upstream: cell ``(ix, iy)`` stands for the position
``(min_x + ix * resolution, min_y + iy * resolution)``; the belief is shifted
by whole cells only (the remainder is carried in ``residual``); cells vacated
by a shift keep their previous value; the motion blur ``motion_std`` is in
cells and is applied on every step, also when the robot does not move.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter


def grid_shape(bounds, resolution) -> tuple[int, int]:
    min_x, min_y, max_x, max_y = bounds
    return (int(round((max_x - min_x) / resolution)),
            int(round((max_y - min_y) / resolution)))


def uniform_belief(shape) -> np.ndarray:
    return np.full(shape, 1.0 / (shape[0] * shape[1]))


def _shift(data: np.ndarray, sx: int, sy: int) -> np.ndarray:
    """Move the belief by ``(sx, sy)`` cells; vacated cells keep old values."""
    out = data.copy()
    w, h = data.shape
    if abs(sx) >= w or abs(sy) >= h:
        return out
    dst_x = slice(max(sx, 0), w + min(sx, 0))
    src_x = slice(max(-sx, 0), w + min(-sx, 0))
    dst_y = slice(max(sy, 0), h + min(sy, 0))
    src_y = slice(max(-sy, 0), h + min(-sy, 0))
    out[dst_x, dst_y] = data[src_x, src_y]
    return out


def motion_update(belief, residual, v, yaw, dt, resolution, motion_std):
    dx = residual[0] + dt * math.cos(yaw) * v
    dy = residual[1] + dt * math.sin(yaw) * v
    sx = math.floor(dx / resolution)
    sy = math.floor(dy / resolution)
    if abs(sx) >= 1 or abs(sy) >= 1:
        belief = _shift(belief, sx, sy)
        dx -= sx * resolution
        dy -= sy * resolution
    if motion_std > 0:
        belief = gaussian_filter(belief, sigma=motion_std)
    return belief, (dx, dy)


def observation_update(belief, observations, bounds, resolution, range_std):
    """Multiply in the range likelihoods and normalise. Returns (belief, reset)."""
    xs = bounds[0] + np.arange(belief.shape[0]) * resolution
    ys = bounds[1] + np.arange(belief.shape[1]) * resolution
    norm = 1.0 / (math.sqrt(2.0 * math.pi) * range_std)
    for r, lx, ly in observations:
        d = np.hypot(xs[:, None] - lx, ys[None, :] - ly)
        belief = belief * (norm * np.exp(-0.5 * ((d - r) / range_std) ** 2))
    total = belief.sum()
    if not np.isfinite(total) or total <= 0.0:
        return uniform_belief(belief.shape), True
    return belief / total, False


def estimate(belief, bounds, resolution):
    """MAP cell position, probability-weighted mean position, peak probability."""
    xs = bounds[0] + np.arange(belief.shape[0]) * resolution
    ys = bounds[1] + np.arange(belief.shape[1]) * resolution
    ix, iy = np.unravel_index(int(np.argmax(belief)), belief.shape)
    total = belief.sum()
    mean = [float(belief.sum(axis=1) @ xs / total), float(belief.sum(axis=0) @ ys / total)]
    return [float(xs[ix]), float(ys[iy])], mean, float(belief[ix, iy])
