"""G1 clothoid fitting ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/ClothoidPath/clothoid_path_planner.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same root-finding (``fsolve`` on the G1 residual from the ``3 (phi1 + phi2)``
guess) and the same Fresnel quadrature. Heading and curvature along the path
are added from the clothoid's closed form, and a solver that does not
converge is reported instead of printed.
"""

from __future__ import annotations

from math import atan2, cos, hypot, pi, sin

import numpy as np
from scipy import integrate
from scipy.optimize import fsolve


def _X(a: float, b: float, c: float) -> float:
    return integrate.quad(lambda t: cos((a / 2) * t ** 2 + b * t + c), 0, 1)[0]


def _Y(a: float, b: float, c: float) -> float:
    return integrate.quad(lambda t: sin((a / 2) * t ** 2 + b * t + c), 0, 1)[0]


def _normalize(angle: float) -> float:
    return (angle + pi) % (2 * pi) - pi


def plan(start, goal, n_points: int):
    """Clothoid joining two poses.

    Returns ``(xy, yaw, curvature, length, curvature_rate)`` or a ``str``
    reason when the fit fails.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    sx, sy, syaw = start
    gx, gy, gyaw = goal
    dx, dy = gx - sx, gy - sy
    r = hypot(dx, dy)
    if r == 0.0:
        raise ValueError("start and goal positions must differ")
    phi = atan2(dy, dx)
    phi1 = _normalize(syaw - phi)
    phi2 = _normalize(gyaw - phi)
    delta = phi2 - phi1

    root, _, ier, message = fsolve(lambda A: _Y(2 * float(A[0]), delta - float(A[0]), phi1),
                                   [3 * (phi1 + phi2)], full_output=True)
    if ier != 1:
        return f"clothoid fit did not converge: {' '.join(message.split())}"
    A = float(root[0])
    chord_ratio = _X(2 * A, delta - A, phi1)
    if not chord_ratio > 0.0:
        return "clothoid fit is degenerate for these headings"
    length = r / chord_ratio
    kappa = (delta - A) / length
    rate = 2 * A / length ** 2

    s = np.linspace(0.0, length, n_points)
    xy = np.array([[sx + v * _X(rate * v ** 2, kappa * v, syaw),
                    sy + v * _Y(rate * v ** 2, kappa * v, syaw)] for v in s])
    yaw = (syaw + kappa * s + 0.5 * rate * s ** 2 + pi) % (2 * pi) - pi
    return xy, yaw, kappa + rate * s, float(length), float(rate)
