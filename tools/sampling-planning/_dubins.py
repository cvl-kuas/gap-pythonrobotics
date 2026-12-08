"""Dubins shortest paths — a private copy of ``tools/curve-paths/_dubins.py``.

Bundles may not import each other's Python, so the steering function of the
Dubins RRT planners is copied here from the ``curve-paths`` bundle (keep the
two in step). Only :func:`solve` (word and lengths without sampling, for
cheap cost queries) was added.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/DubinsPath/dubins_path_planner.py`` (and ``utils/angle.py``).

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same six words (LSL, RSR, LSR, RSL, RLR, LRL) and the same selection rule.
Deliberate deviation: the sampling step is ``step_size`` metres of arc.
Upstream compares ``step_size`` with segment lengths normalised by the
turning radius, so its spacing is ``step_size / curvature`` metres; the two
agree at ``curvature = 1`` and the geometry is identical either way.
"""

from __future__ import annotations

from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np


def _mod2pi(theta: float) -> float:
    return theta % (2.0 * pi)


def angle_mod(x):
    """Wrap to [-pi, pi)."""
    return (np.asarray(x) + pi) % (2.0 * pi) - pi


def _lsl(alpha, beta, d):
    p_squared = 2 + d ** 2 - 2 * cos(alpha - beta) + 2 * d * (sin(alpha) - sin(beta))
    if p_squared < 0:
        return None
    tmp = atan2(cos(beta) - cos(alpha), d + sin(alpha) - sin(beta))
    return _mod2pi(-alpha + tmp), sqrt(p_squared), _mod2pi(beta - tmp)


def _rsr(alpha, beta, d):
    p_squared = 2 + d ** 2 - 2 * cos(alpha - beta) + 2 * d * (sin(beta) - sin(alpha))
    if p_squared < 0:
        return None
    tmp = atan2(cos(alpha) - cos(beta), d - sin(alpha) + sin(beta))
    return _mod2pi(alpha - tmp), sqrt(p_squared), _mod2pi(-beta + tmp)


def _lsr(alpha, beta, d):
    p_squared = -2 + d ** 2 + 2 * cos(alpha - beta) + 2 * d * (sin(alpha) + sin(beta))
    if p_squared < 0:
        return None
    d1 = sqrt(p_squared)
    tmp = atan2(-cos(alpha) - cos(beta), d + sin(alpha) + sin(beta)) - atan2(-2.0, d1)
    return _mod2pi(-alpha + tmp), d1, _mod2pi(-_mod2pi(beta) + tmp)


def _rsl(alpha, beta, d):
    p_squared = d ** 2 - 2 + 2 * cos(alpha - beta) - 2 * d * (sin(alpha) + sin(beta))
    if p_squared < 0:
        return None
    d1 = sqrt(p_squared)
    tmp = atan2(cos(alpha) + cos(beta), d - sin(alpha) - sin(beta)) - atan2(2.0, d1)
    return _mod2pi(alpha - tmp), d1, _mod2pi(beta - tmp)


def _rlr(alpha, beta, d):
    tmp = (6.0 - d ** 2 + 2.0 * cos(alpha - beta) + 2.0 * d * (sin(alpha) - sin(beta))) / 8.0
    if abs(tmp) > 1.0:
        return None
    d2 = _mod2pi(2 * pi - acos(tmp))
    d1 = _mod2pi(alpha - atan2(cos(alpha) - cos(beta), d - sin(alpha) + sin(beta)) + d2 / 2.0)
    return d1, d2, _mod2pi(alpha - beta - d1 + d2)


def _lrl(alpha, beta, d):
    tmp = (6.0 - d ** 2 + 2.0 * cos(alpha - beta) + 2.0 * d * (-sin(alpha) + sin(beta))) / 8.0
    if abs(tmp) > 1.0:
        return None
    d2 = _mod2pi(2 * pi - acos(tmp))
    d1 = _mod2pi(-alpha - atan2(cos(alpha) - cos(beta), d + sin(alpha) - sin(beta)) + d2 / 2.0)
    return d1, d2, _mod2pi(_mod2pi(beta) - alpha - d1 + _mod2pi(d2))


#: Word → solver, in upstream's evaluation order (ties keep the earlier word).
PATH_TYPES = {"LSL": _lsl, "RSR": _rsr, "LSR": _lsr, "RSL": _rsl, "RLR": _rlr, "LRL": _lrl}


def _interpolate(length, mode, curvature, ox, oy, oyaw):
    if mode == "S":
        return ox + length / curvature * cos(oyaw), oy + length / curvature * sin(oyaw), oyaw
    ldx = sin(length) / curvature
    ldy = (1.0 - cos(length)) / (curvature if mode == "L" else -curvature)
    x = ox + cos(-oyaw) * ldx + sin(-oyaw) * ldy
    y = oy - sin(-oyaw) * ldx + cos(-oyaw) * ldy
    return x, y, oyaw + (length if mode == "L" else -length)


def _local_course(lengths, modes, curvature, step):
    """Sample the word from the origin; ``lengths`` and ``step`` in radii."""
    course = [(0.0, 0.0, 0.0)]
    for mode, length in zip(modes, lengths, strict=True):
        if length == 0.0:
            continue
        origin = course[-1]
        current = step
        while abs(current + step) <= abs(length):
            course.append(_interpolate(current, mode, curvature, *origin))
            current += step
        course.append(_interpolate(length, mode, curvature, *origin))
    return np.array(course)


def solve(start, goal, curvature: float):
    """Shortest word between two poses, without sampling it.

    Returns ``(lengths in radii, modes, cos(start yaw), sin(start yaw))`` or
    ``None``; the path length is ``sum(lengths) / curvature`` metres.
    """
    sx, sy, syaw = start
    gx, gy, gyaw = goal

    # goal in the start frame
    c, s = cos(syaw), sin(syaw)
    ex = (gx - sx) * c + (gy - sy) * s
    ey = -(gx - sx) * s + (gy - sy) * c
    d = hypot(ex, ey) * curvature
    theta = _mod2pi(atan2(ey, ex))
    alpha = _mod2pi(-theta)
    beta = _mod2pi(gyaw - syaw - theta)

    best, best_mode, best_cost = None, None, float("inf")
    for word, solver in PATH_TYPES.items():
        sol = solver(alpha, beta, d)
        if sol is None:
            continue
        cost = sum(abs(v) for v in sol)
        if best_cost > cost:
            best, best_mode, best_cost = sol, list(word), cost
    if best is None:
        return None
    return best, best_mode, c, s


def plan(start, goal, curvature: float, step_size: float):
    """Shortest Dubins word from ``start`` to ``goal`` poses.

    Returns ``(xy, yaw, modes, lengths)`` with lengths in metres, or ``None``
    when no word admits a path.
    """
    if not curvature > 0.0:
        raise ValueError("curvature must be positive")
    if not step_size > 0.0:
        raise ValueError("step_size must be positive")
    sol = solve(start, goal, curvature)
    if sol is None:
        return None
    best, best_mode, c, s = sol
    sx, sy, syaw = start
    local = _local_course(best, best_mode, curvature, step_size * curvature)
    xy = np.column_stack([local[:, 0] * c - local[:, 1] * s + sx,
                          local[:, 0] * s + local[:, 1] * c + sy])
    yaw = angle_mod(local[:, 2] + syaw)
    return xy, yaw, best_mode, [float(v / curvature) for v in best]
