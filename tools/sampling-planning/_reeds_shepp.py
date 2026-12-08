"""Reeds-Shepp shortest paths — a private copy of ``tools/curve-paths/_reeds_shepp.py``.

Bundles may not import each other's Python, so the steering function of the
Reeds-Shepp RRT* planners is copied here from the ``curve-paths`` bundle
(keep the two in step). Only :func:`solve` (word and lengths without
sampling, for cheap cost queries) was added.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/ReedsSheppPath/reeds_shepp_path_planning.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same twelve base words, the same timeflip/reflect symmetries, the same
candidate filtering and the same sampling as upstream. Deliberate deviation:
coincident start and goal poses are reported as "no path" (upstream divides
by zero), and a base word whose closed form is undefined for a query is
skipped instead of raising.
"""

from __future__ import annotations

import math

import numpy as np

from ._dubins import angle_mod


def _mod2pi(x: float) -> float:
    # Consistent with C's fmod, as upstream.
    v = float(np.mod(x, np.copysign(2.0 * math.pi, x)))
    if v < -math.pi:
        v += 2.0 * math.pi
    elif v > math.pi:
        v -= 2.0 * math.pi
    return v


def _polar(x, y):
    return math.hypot(x, y), math.atan2(y, x)


def _lsl(x, y, phi):
    u, t = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if 0.0 <= t <= math.pi:
        v = _mod2pi(phi - t)
        if 0.0 <= v <= math.pi:
            return [t, u, v], "LSL"
    return None


def _lsr(x, y, phi):
    u1, t1 = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    u1 = u1 ** 2
    if u1 >= 4.0:
        u = math.sqrt(u1 - 4.0)
        t = _mod2pi(t1 + math.atan2(2.0, u))
        v = _mod2pi(t - phi)
        if t >= 0.0 and v >= 0.0:
            return [t, u, v], "LSR"
    return None


def _lxrxl(x, y, phi):
    u1, theta = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4.0:
        A = math.acos(0.25 * u1)
        t = _mod2pi(A + theta + math.pi / 2)
        u = _mod2pi(math.pi - 2 * A)
        v = _mod2pi(phi - t - u)
        return [t, -u, v], "LRL"
    return None


def _lxrl(x, y, phi):
    u1, theta = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4.0:
        A = math.acos(0.25 * u1)
        t = _mod2pi(A + theta + math.pi / 2)
        u = _mod2pi(math.pi - 2 * A)
        v = _mod2pi(-phi + t + u)
        return [t, -u, -v], "LRL"
    return None


def _lrxl(x, y, phi):
    u1, theta = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4.0:
        u = math.acos(1 - u1 ** 2 * 0.125)
        A = math.asin(2 * math.sin(u) / u1)
        t = _mod2pi(-A + theta + math.pi / 2)
        v = _mod2pi(t - u - phi)
        return [t, u, -v], "LRL"
    return None


def _lrxlr(x, y, phi):
    u1, theta = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 <= 2:
        A = math.acos((u1 + 2) * 0.25)
        t = _mod2pi(theta + A + math.pi / 2)
        u = _mod2pi(A)
        v = _mod2pi(phi - t + 2 * u)
        if t >= 0 and u >= 0 and v >= 0:
            return [t, u, -u, -v], "LRLR"
    return None


def _lxrlxr(x, y, phi):
    u1, theta = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    u2 = (20 - u1 ** 2) / 16
    if 0 <= u2 <= 1:
        u = math.acos(u2)
        A = math.asin(2 * math.sin(u) / u1)
        t = _mod2pi(theta + A + math.pi / 2)
        v = _mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, -u, -u, v], "LRLR"
    return None


def _lxr90sl(x, y, phi):
    u1, theta = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 >= 2.0:
        u = math.sqrt(u1 ** 2 - 4) - 2
        A = math.atan2(2, math.sqrt(u1 ** 2 - 4))
        t = _mod2pi(theta + A + math.pi / 2)
        v = _mod2pi(t - phi + math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -v], "LRSL"
    return None


def _lsr90xl(x, y, phi):
    u1, theta = _polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 >= 2.0:
        u = math.sqrt(u1 ** 2 - 4) - 2
        A = math.atan2(math.sqrt(u1 ** 2 - 4), 2)
        t = _mod2pi(theta - A + math.pi / 2)
        v = _mod2pi(t - phi - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, u, math.pi / 2, -v], "LSRL"
    return None


def _lxr90sr(x, y, phi):
    u1, theta = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 2.0:
        t = _mod2pi(theta + math.pi / 2)
        u = u1 - 2
        v = _mod2pi(phi - t - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -v], "LRSR"
    return None


def _lsl90xr(x, y, phi):
    u1, theta = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 2.0:
        t = _mod2pi(theta)
        u = u1 - 2
        v = _mod2pi(phi - t - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, u, math.pi / 2, -v], "LSLR"
    return None


def _lxr90sl90xr(x, y, phi):
    u1, theta = _polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 4.0:
        u = math.sqrt(u1 ** 2 - 4) - 4
        A = math.atan2(2, math.sqrt(u1 ** 2 - 4))
        t = _mod2pi(theta + A + math.pi / 2)
        v = _mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -math.pi / 2, v], "LRSLR"
    return None


_WORDS = (_lsl, _lsr,                    # CSC
          _lxrxl, _lxrl, _lrxl,          # CCC
          _lrxlr, _lxrlxr,               # CCCC
          _lxr90sl, _lxr90sr,            # CCSC
          _lsr90xl, _lsl90xr,            # CSCC
          _lxr90sl90xr)                  # CCSCC

_REFLECT = str.maketrans("LR", "RL")


class StepTooLarge(Exception):
    """A segment is shorter than the sampling step (upstream gives up here)."""


def _candidates(x, y, phi, step):
    """Candidate ``(lengths, modes)`` in radii, filtered like upstream's set_path."""
    found: list[tuple[list[float], str]] = []
    for word in _WORDS:
        for flip_x, flip_y in ((False, False), (True, False), (False, True), (True, True)):
            qx = -x if flip_x else x
            qy = -y if flip_y else y
            qphi = -phi if flip_x != flip_y else phi
            try:
                sol = word(qx, qy, qphi)
            except (ZeroDivisionError, ValueError):
                continue  # closed form undefined for this query
            if sol is None:
                continue
            lengths, modes = sol
            total = sum(abs(v) for v in lengths)
            if any(0.1 * total < abs(v) < step for v in lengths):
                raise StepTooLarge
            if flip_x:  # timeflip
                lengths = [-v for v in lengths]
            if flip_y:  # reflect
                modes = modes.translate(_REFLECT)
            # upstream's duplicate test (signed, not absolute, difference)
            if any(m == modes and sum(abs(v) for v in ls) - total <= step for ls, m in found):
                continue
            if total <= step:
                continue
            found.append((lengths, modes))
    return found


def _interpolate(dist, mode, curvature, ox, oy, oyaw):
    if mode == "S":
        return ox + dist / curvature * math.cos(oyaw), oy + dist / curvature * math.sin(oyaw), oyaw
    ldx = math.sin(dist) / curvature
    ldy = (1.0 - math.cos(dist)) / (curvature if mode == "L" else -curvature)
    x = ox + math.cos(-oyaw) * ldx + math.sin(-oyaw) * ldy
    y = oy - math.sin(-oyaw) * ldx + math.cos(-oyaw) * ldy
    return x, y, oyaw + (dist if mode == "L" else -dist)


def _local_course(lengths, modes, curvature, step):
    course, directions = [], []
    origin = (0.0, 0.0, 0.0)
    for length, mode in zip(lengths, modes, strict=True):
        dists = np.append(np.arange(0.0, length, step if length >= 0.0 else -step), length)
        for dist in dists:
            course.append(_interpolate(float(dist), mode, curvature, *origin))
            directions.append(1 if length > 0.0 else -1)
        origin = course[-1]
    return np.array(course), directions


def solve(start, goal, curvature: float, step_size: float):
    """Shortest word between two poses, without sampling it.

    Returns ``(lengths in radii (negative = reverse), modes)``, or a ``str``
    reason when upstream would return no path. The path length is
    ``sum(abs(lengths)) / curvature`` metres.
    """
    sx, sy, syaw = start
    gx, gy, gyaw = goal
    c, s = math.cos(syaw), math.sin(syaw)
    dx, dy = gx - sx, gy - sy
    x = (c * dx + s * dy) * curvature
    y = (-s * dx + c * dy) * curvature
    step = step_size * curvature
    if x == 0.0 and y == 0.0 and float(angle_mod(gyaw - syaw)) == 0.0:
        return "start and goal poses coincide"
    try:
        candidates = _candidates(x, y, gyaw - syaw, step)
    except StepTooLarge:
        return "step_size is too large for the segments of this path; reduce it"
    if not candidates:
        return "no path longer than step_size; reduce it"
    return min(candidates, key=lambda cand: sum(abs(v) for v in cand[0]))


def plan(start, goal, curvature: float, step_size: float):
    """Shortest Reeds-Shepp path between two poses.

    Returns ``(xy, yaw, directions, modes, lengths)`` with lengths in metres
    (negative = reverse), or a ``str`` reason when upstream would return no
    path.
    """
    if not curvature > 0.0:
        raise ValueError("curvature must be positive")
    if not step_size > 0.0:
        raise ValueError("step_size must be positive")
    sol = solve(start, goal, curvature, step_size)
    if isinstance(sol, str):
        return sol
    lengths, modes = sol
    sx, sy, syaw = start
    c, s = math.cos(syaw), math.sin(syaw)
    local, directions = _local_course(lengths, modes, curvature, step_size * curvature)
    xy = np.column_stack([local[:, 0] * c - local[:, 1] * s + sx,
                          local[:, 0] * s + local[:, 1] * c + sy])
    yaw = angle_mod(local[:, 2] + syaw)
    return xy, yaw, directions, list(modes), [float(v / curvature) for v in lengths]
