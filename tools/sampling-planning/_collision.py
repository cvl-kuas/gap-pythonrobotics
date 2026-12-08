"""Exact segment collision checks and shortcut path smoothing.

Ported from the collision helpers and ``path_smoothing`` of PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics):

- ``PathPlanning/RRT/rrt.py`` (``RRT.check_collision``)
- ``PathPlanning/RRT/rrt_with_pathsmoothing.py``
- ``PathPlanning/InformedRRTStar/informed_rrt_star.py``
  (``distance_squared_point_to_segment``)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream: every planner uses the exact point-to-segment
distance of the informed RRT* code (upstream RRT / RRT* / smoothing / PRM
test sample points along the edge, which can miss a grazing obstacle), the
check is vectorised over obstacles, and the smoother picks its two shortcut
points by true arc length (upstream's ``get_target_point`` interpolates on
the segment before the one it located and never touches the first segment).
As upstream, touching an inflated obstacle (distance == radius) is a
collision.
"""

from __future__ import annotations

import math

import numpy as np


def inflate(obstacles, robot_radius, columns=3):
    """Read ``[[x, y, radius], ...]`` (or ``[[x, y], ...]`` when ``columns=2``).

    Returns ``(centres (m, 2), radii (m,))`` with the robot radius added.
    """
    if robot_radius < 0:
        raise ValueError("robot_radius must be >= 0")
    obs = np.asarray(obstacles, dtype=float)
    if obs.size == 0:
        return np.empty((0, 2)), np.empty(0)
    if obs.ndim != 2 or obs.shape[1] != columns:
        shape = "[[x, y, radius], ...]" if columns == 3 else "[[x, y], ...]"
        raise ValueError(f"obstacles must be {shape}")
    if not np.all(np.isfinite(obs)):
        raise ValueError("obstacles must be finite")
    radii = obs[:, 2] if columns == 3 else np.zeros(len(obs))
    if np.any(radii < 0):
        raise ValueError("obstacle radii must be >= 0")
    return obs[:, :2].copy(), radii + float(robot_radius)


def point_free(p, centres, radii) -> bool:
    """True iff point ``p`` is strictly outside every inflated circle."""
    if len(centres) == 0:
        return True
    d2 = np.sum((centres - np.asarray(p, dtype=float)) ** 2, axis=1)
    return bool(np.all(d2 > radii**2))


def segments_free(starts, end, centres, radii) -> np.ndarray:
    """For each row of ``starts`` (k, 2): is the segment to ``end`` free?"""
    a = np.asarray(starts, dtype=float).reshape(-1, 2)
    if len(centres) == 0 or len(a) == 0:
        return np.ones(len(a), dtype=bool)
    d = np.asarray(end, dtype=float) - a  # (k, 2)
    l2 = np.sum(d * d, axis=1)  # (k,)
    ap = centres[None, :, :] - a[:, None, :]  # (k, m, 2)
    dot = np.einsum("kmj,kj->km", ap, d)
    t = np.clip(dot / np.where(l2 > 0, l2, 1.0)[:, None], 0.0, 1.0)
    closest = a[:, None, :] + t[:, :, None] * d[:, None, :]
    dist2 = np.sum((centres[None, :, :] - closest) ** 2, axis=2)
    return np.all(dist2 > (radii**2)[None, :], axis=1)


def segment_free(a, b, centres, radii) -> bool:
    return bool(segments_free(np.asarray(a, dtype=float)[None, :], b, centres, radii)[0])


def path_free(path, centres, radii) -> bool:
    """True iff every segment of the polyline clears every inflated circle."""
    if len(path) == 1:
        return point_free(path[0], centres, radii)
    return all(segment_free(a, b, centres, radii) for a, b in zip(path, path[1:], strict=False))


def path_length(path) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False)))


def dedupe(path) -> list[list[float]]:
    """Plain-float copy of ``path`` without consecutive duplicate points."""
    out: list[list[float]] = []
    for p in path:
        q = [float(p[0]), float(p[1])]
        if not out or q != out[-1]:
            out.append(q)
    return out


def shortcut(path, centres, radii, max_iter, rng) -> list[list[float]]:
    """Random shortcut smoothing (upstream ``path_smoothing``).

    Each iteration draws two arc lengths uniformly along the path and, when
    the straight segment between those two points is collision-free, replaces
    everything in between with it. The end points never move and the path
    never gets longer.
    """
    path = dedupe(path)
    cum = None
    for _ in range(max_iter):
        if len(path) <= 2:
            break
        if cum is None:
            pts = np.asarray(path)
            seg = np.hypot(*(pts[1:] - pts[:-1]).T)
            cum = np.cumsum(seg)
        s1, s2 = np.sort(rng.uniform(0.0, cum[-1], size=2))
        i1 = min(int(np.searchsorted(cum, s1)), len(seg) - 1)
        i2 = min(int(np.searchsorted(cum, s2)), len(seg) - 1)
        if i1 == i2:
            continue
        p1 = _along(path, seg, cum, i1, s1)
        p2 = _along(path, seg, cum, i2, s2)
        if not segment_free(p1, p2, centres, radii):
            continue
        path = dedupe(path[: i1 + 1] + [p1, p2] + path[i2 + 1:])
        cum = None
    return path


def _along(path, seg, cum, i, s) -> list[float]:
    """Point at arc length ``s``, which lies on segment ``i`` of ``path``."""
    ratio = (s - (cum[i] - seg[i])) / seg[i] if seg[i] > 0 else 0.0
    a, b = path[i], path[i + 1]
    return [a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio]


def polyline_free(xy, centres, radii, bounds=None) -> bool:
    """True iff the polyline ``xy`` (k, 2) clears every inflated circle along
    all of its segments and, when ``bounds`` is given, stays inside it."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if bounds is not None and len(xy) and (
            xy[:, 0].min() < bounds[0] or xy[:, 1].min() < bounds[1]
            or xy[:, 0].max() > bounds[2] or xy[:, 1].max() > bounds[3]):
        return False
    if len(centres) == 0 or len(xy) == 0:
        return True
    if len(xy) == 1:
        return point_free(xy[0], centres, radii)
    a = xy[:-1]
    d = xy[1:] - a  # (k, 2)
    l2 = np.sum(d * d, axis=1)
    ap = centres[None, :, :] - a[:, None, :]  # (k, m, 2)
    dot = np.einsum("kmj,kj->km", ap, d)
    t = np.clip(dot / np.where(l2 > 0, l2, 1.0)[:, None], 0.0, 1.0)
    closest = a[:, None, :] + t[:, :, None] * d[:, None, :]
    dist2 = np.sum((centres[None, :, :] - closest) ** 2, axis=2)
    return bool(np.all(dist2 > (radii**2)[None, :]))
