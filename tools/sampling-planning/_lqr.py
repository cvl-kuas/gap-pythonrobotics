"""LQR steering between two points, ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/LQRPlanner/lqr_planner.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The state is the position error ``[x - gx, y - gy]`` and the model is
upstream's ``A = [[dt, 1], [0, dt]]``, ``B = [0, 1]^T`` with ``Q = I``,
``R = 1``. Each step applies ``u = -K x`` until the error is within
``goal_dist``.

Upstream bug, kept selectable: ``LQRPlanner.solve_dare`` iterates the Riccati
equation with ``*`` on numpy arrays, i.e. element-wise products where matrix
products are meant, so its ``X`` (and the gain ``K`` computed from it) is not
the LQR solution. ``riccati="matrix"`` (default) solves the discrete
algebraic Riccati equation properly (``scipy.linalg.solve_discrete_are``);
``riccati="upstream"`` reproduces upstream's iteration exactly.

Other deviations: the gain is computed once instead of at every step (it
does not depend on the state), and "did not converge" is a ``None`` return.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as la

_MAX_ITER = 150  # upstream LQRPlanner.MAX_ITER
_EPS = 0.01  # upstream LQRPlanner.EPS


def gain(dt: float, riccati: str = "matrix") -> np.ndarray:
    """LQR gain ``K`` (1, 2) of upstream's model for time tick ``dt``."""
    a = np.array([[dt, 1.0], [0.0, dt]])
    b = np.array([[0.0], [1.0]])
    q, r = np.eye(2), np.eye(1)
    if riccati == "matrix":
        x = la.solve_discrete_are(a, b, q, r)
    elif riccati == "upstream":
        # Verbatim upstream: element-wise ``*`` (broadcast), not ``@``.
        x = xn = q
        for _ in range(_MAX_ITER):
            xn = a.T * x * a - a.T * x * b * la.inv(r + b.T * x * b) * b.T * x * a + q
            if np.abs(xn - x).max() < _EPS:
                break
            x = xn
        x = xn
    else:
        raise ValueError('riccati must be "matrix" or "upstream"')
    return la.inv(b.T @ x @ b + r) @ (b.T @ x @ a)


def closed_loop(dt: float, k: np.ndarray) -> tuple[float, float, float, float]:
    """Entries of ``A - B K`` as plain floats."""
    return dt, 1.0, -float(k[0, 0]), dt - float(k[0, 1])


def rollout(sx, sy, gx, gy, acl, max_time: float, dt: float, goal_dist: float):
    """Upstream ``lqr_planning``: waypoints ``[[x, y], ...]`` from the start
    to within ``goal_dist`` of the goal, or ``None`` when ``max_time`` runs
    out first."""
    a00, a01, a10, a11 = acl
    ex, ey = sx - gx, sy - gy
    pts = [[float(sx), float(sy)]]
    time = 0.0
    while time <= max_time:
        time += dt
        ex, ey = a00 * ex + a01 * ey, a10 * ex + a11 * ey
        pts.append([ex + gx, ey + gy])
        if not (math.isfinite(ex) and math.isfinite(ey)):
            return None
        if math.hypot(ex, ey) <= goal_dist:
            return pts
    return None
