"""Spline and polynomial curves ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/CubicSpline/cubic_spline_planner.py``
- ``PathPlanning/BSplinePath/bspline_path.py``
- ``PathPlanning/BezierPath/bezier_path.py``
- ``PathPlanning/Catmull_RomSplinePath/catmull_rom_spline_path.py``
- ``PathPlanning/Eta3SplinePath/eta3_spline_path.py``
- ``PathPlanning/QuinticPolynomialsPlanner/quintic_polynomials_planner.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The maths is upstream's; evaluation is vectorised and plotting is removed.
Deliberate deviations:

- B-spline curvature uses the exponent ``3/2``; upstream's ``2/3`` is a typo
  and does not give a curvature.
- Catmull-Rom drops the sample upstream duplicates at every segment join.
- Eta^3 segments without ``eta`` default to ``[d, d, 0, 0, 0, 0]`` with ``d``
  the chord length (upstream defaults to zeros, a degenerate curve with zero
  end tangents).
- The quintic planner reports "no feasible time" instead of silently
  returning the last candidate it tried.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import interpolate
from scipy.integrate import quad
from scipy.special import comb


def as_points(points, name: str = "waypoints", minimum: int = 2) -> np.ndarray:
    """Read ``[[x, y], ...]`` into a float ``(N, 2)`` array, validating shape."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"{name} must be a list of [x, y] points")
    if len(pts) < minimum:
        raise ValueError(f"{name} needs at least {minimum} points, got {len(pts)}")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.hypot(*np.diff(pts, axis=0).T) == 0.0):
        raise ValueError(f"{name} must not repeat a point consecutively")
    return pts


def as_pose(pose, name: str) -> tuple[float, float, float]:
    """Read ``[x, y, yaw]`` into three floats."""
    p = np.asarray(pose, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be a finite [x, y, yaw] pose")
    return float(p[0]), float(p[1]), float(p[2])


def polyline_length(xy: np.ndarray) -> float:
    return float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0


def _curvature(dx, dy, ddx, ddy):
    """Signed curvature from first and second derivatives (0 where speed is 0)."""
    speed2 = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (ddy * dx - ddx * dy) / speed2 ** 1.5
    return np.where(speed2 > 0.0, k, 0.0)


# -- cubic spline ----------------------------------------------------------

class _CubicSpline1D:
    """Natural cubic spline through ``(x, y)`` knots, ``x`` strictly increasing."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        h = np.diff(x)
        n = len(x)
        self.x = x
        self.a = np.asarray(y, dtype=float)
        A = np.zeros((n, n))
        B = np.zeros(n)
        A[0, 0] = 1.0
        A[n - 1, n - 1] = 1.0
        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2.0 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            B[i] = 3.0 * (self.a[i + 1] - self.a[i]) / h[i] \
                - 3.0 * (self.a[i] - self.a[i - 1]) / h[i - 1]
        self.c = np.linalg.solve(A, B)
        self.d = np.diff(self.c) / (3.0 * h)
        self.b = np.diff(self.a) / h - h / 3.0 * (2.0 * self.c[:-1] + self.c[1:])

    def evaluate(self, s: np.ndarray):
        """Position, first and second derivative at parameters ``s``."""
        i = np.clip(np.searchsorted(self.x, s, side="right") - 1, 0, len(self.x) - 2)
        ds = s - self.x[i]
        a, b, c, d = self.a[i], self.b[i], self.c[i], self.d[i]
        pos = a + b * ds + c * ds ** 2 + d * ds ** 3
        first = b + 2.0 * c * ds + 3.0 * d * ds ** 2
        second = 2.0 * c + 6.0 * d * ds
        return pos, first, second


def cubic_spline(waypoints, ds: float):
    """Upstream ``calc_spline_course``: sample every ``ds`` of chord length."""
    pts = as_points(waypoints)
    if not ds > 0.0:
        raise ValueError("ds must be positive")
    knots = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    s = np.arange(0.0, knots[-1], ds)
    x, dx, ddx = _CubicSpline1D(knots, pts[:, 0]).evaluate(s)
    y, dy, ddy = _CubicSpline1D(knots, pts[:, 1]).evaluate(s)
    yaw = np.arctan2(dy, dx)
    return np.column_stack([x, y]), yaw, _curvature(dx, dy, ddx, ddy), s, float(knots[-1])


# -- B-spline --------------------------------------------------------------

def bspline(waypoints, n_points: int, degree: int, smoothing):
    """Upstream ``approximate_b_spline_path`` (``smoothing=0`` interpolates)."""
    if not 1 <= degree <= 5:
        raise ValueError("degree must be between 1 and 5")
    pts = as_points(waypoints, minimum=degree + 1)
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    if smoothing is not None and smoothing < 0.0:
        raise ValueError("smoothing must be non-negative")
    dist = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    dist /= dist[-1]
    spl_x = interpolate.UnivariateSpline(dist, pts[:, 0], k=degree, s=smoothing)
    spl_y = interpolate.UnivariateSpline(dist, pts[:, 1], k=degree, s=smoothing)
    u = np.linspace(0.0, 1.0, n_points)
    dx, dy = spl_x.derivative(1)(u), spl_y.derivative(1)(u)
    if degree >= 2:
        ddx, ddy = spl_x.derivative(2)(u), spl_y.derivative(2)(u)
    else:
        ddx = ddy = np.zeros_like(u)
    return (np.column_stack([spl_x(u), spl_y(u)]), np.arctan2(dy, dx),
            _curvature(dx, dy, ddx, ddy))


# -- Bezier ----------------------------------------------------------------

def _bezier_eval(t: np.ndarray, control_points: np.ndarray) -> np.ndarray:
    n = len(control_points) - 1
    basis = np.stack([comb(n, i) * t ** i * (1.0 - t) ** (n - i) for i in range(n + 1)], axis=1)
    return basis @ control_points


def _bezier_derivative_points(control_points: np.ndarray) -> np.ndarray:
    return (len(control_points) - 1) * np.diff(control_points, axis=0)


def bezier(start, goal, offset: float, n_points: int):
    """Upstream ``calc_4points_bezier_path`` plus heading and curvature."""
    sx, sy, syaw = as_pose(start, "start")
    ex, ey, eyaw = as_pose(goal, "goal")
    if not offset > 0.0:
        raise ValueError("offset must be positive")
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    dist = math.hypot(sx - ex, sy - ey) / offset
    if dist == 0.0:
        raise ValueError("start and goal positions must differ")
    cp = np.array([[sx, sy],
                   [sx + dist * math.cos(syaw), sy + dist * math.sin(syaw)],
                   [ex - dist * math.cos(eyaw), ey - dist * math.sin(eyaw)],
                   [ex, ey]])
    t = np.linspace(0.0, 1.0, n_points)
    d1 = _bezier_derivative_points(cp)
    d2 = _bezier_derivative_points(d1)
    vel, acc = _bezier_eval(t, d1), _bezier_eval(t, d2)
    yaw = np.arctan2(vel[:, 1], vel[:, 0])
    return _bezier_eval(t, cp), yaw, _curvature(vel[:, 0], vel[:, 1], acc[:, 0], acc[:, 1]), cp


# -- Catmull-Rom -----------------------------------------------------------

def catmull_rom(waypoints, n_points: int):
    """Upstream ``catmull_rom_spline``: ``n_points`` samples per segment."""
    pts = as_points(waypoints, minimum=3)
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    t = np.linspace(0.0, 1.0, n_points)[:, None]
    xy, yaw = [], []
    last = len(pts) - 2
    for i in range(len(pts) - 1):
        p1, p2 = pts[i], pts[i + 1]
        p0 = pts[i - 1] if i > 0 else p1
        p3 = pts[i + 2] if i < last else p2
        c1 = -p0 + p2
        c2 = 2 * p0 - 5 * p1 + 4 * p2 - p3
        c3 = -p0 + 3 * p1 - 3 * p2 + p3
        point = 0.5 * (2 * p1 + c1 * t + c2 * t ** 2 + c3 * t ** 3)
        deriv = 0.5 * (c1 + 2 * c2 * t + 3 * c3 * t ** 2)
        keep = slice(0, None) if i == last else slice(0, -1)  # joins are shared
        xy.append(point[keep])
        yaw.append(np.arctan2(deriv[keep, 1], deriv[keep, 0]))
    return np.concatenate(xy), np.concatenate(yaw)


# -- eta^3 spline ----------------------------------------------------------

def _eta3_coeffs(start_pose, end_pose, eta, kappa) -> np.ndarray:
    """The 2x8 septic coefficients of one eta^3 segment (upstream verbatim)."""
    ca, sa = math.cos(start_pose[2]), math.sin(start_pose[2])
    cb, sb = math.cos(end_pose[2]), math.sin(end_pose[2])
    dx = end_pose[0] - start_pose[0]
    dy = end_pose[1] - start_pose[1]
    e0, e1, e2, e3, e4, e5 = eta
    k0, k1, k2, k3 = kappa
    c = np.empty((2, 8))
    c[0, 0] = start_pose[0]
    c[1, 0] = start_pose[1]
    c[0, 1] = e0 * ca
    c[1, 1] = e0 * sa
    c[0, 2] = 0.5 * e2 * ca - 0.5 * e0 ** 2 * k0 * sa
    c[1, 2] = 0.5 * e2 * sa + 0.5 * e0 ** 2 * k0 * ca
    t = e0 ** 3 * k1 + 3.0 * e0 * e2 * k0
    c[0, 3] = e4 * ca / 6.0 - t * sa / 6.0
    c[1, 3] = e4 * sa / 6.0 + t * ca / 6.0
    # quartic
    a = 20.0 * e0 + 5.0 * e2 + 2.0 / 3.0 * e4
    b = 5.0 * e0 ** 2 * k0 + 2.0 / 3.0 * e0 ** 3 * k1 + 2.0 * e0 * e2 * k0
    p = 15.0 * e1 - 2.5 * e3 + e5 / 6.0
    q = 2.5 * e1 ** 2 * k2 - e1 ** 3 * k3 / 6.0 - 0.5 * e1 * e3 * k2
    c[0, 4] = 35.0 * dx - a * ca + b * sa - p * cb - q * sb
    c[1, 4] = 35.0 * dy - a * sa - b * ca - p * sb + q * cb
    # quintic
    a = 45.0 * e0 + 10.0 * e2 + e4
    b = 10.0 * e0 ** 2 * k0 + e0 ** 3 * k1 + 3.0 * e0 * e2 * k0
    p = 39.0 * e1 - 7.0 * e3 + 0.5 * e5
    q = 7.0 * e1 ** 2 * k2 - 0.5 * e1 ** 3 * k3 - 1.5 * e1 * e3 * k2
    c[0, 5] = -84.0 * dx + a * ca - b * sa + p * cb + q * sb
    c[1, 5] = -84.0 * dy + a * sa + b * ca + p * sb - q * cb
    # sextic
    a = 36.0 * e0 + 7.5 * e2 + 2.0 / 3.0 * e4
    b = 7.5 * e0 ** 2 * k0 + 2.0 / 3.0 * e0 ** 3 * k1 + 2.0 * e0 * e2 * k0
    p = 34.0 * e1 - 6.5 * e3 + 0.5 * e5
    q = 6.5 * e1 ** 2 * k2 - 0.5 * e1 ** 3 * k3 - 1.5 * e1 * e3 * k2
    c[0, 6] = 70.0 * dx - a * ca + b * sa - p * cb - q * sb
    c[1, 6] = 70.0 * dy - a * sa - b * ca - p * sb + q * cb
    # septic
    a = 10.0 * e0 + 2.0 * e2 + e4 / 6.0
    b = 2.0 * e0 ** 2 * k0 + e0 ** 3 * k1 / 6.0 + 0.5 * e0 * e2 * k0
    p = 10.0 * e1 - 2.0 * e3 + e5 / 6.0
    q = 2.0 * e1 ** 2 * k2 - e1 ** 3 * k3 / 6.0 - 0.5 * e1 * e3 * k2
    c[0, 7] = -20.0 * dx + a * ca - b * sa + p * cb + q * sb
    c[1, 7] = -20.0 * dy + a * sa + b * ca + p * sb - q * cb
    return c


_POWERS = np.arange(8)


def _eta3_eval(coeffs: np.ndarray, u: np.ndarray, order: int) -> np.ndarray:
    """``order``-th derivative of a segment at ``u`` → ``(len(u), 2)``."""
    c, powers = coeffs, _POWERS
    for _ in range(order):
        c = c[:, 1:] * powers[1:]
        powers = powers[:-1]
    return (u[:, None] ** powers[None, :]) @ c.T


def eta3_spline(poses, eta, kappa, n_points: int):
    """Chain of eta^3 segments through ``poses`` sampled like upstream's demo."""
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 2 or not np.all(np.isfinite(poses)):
        raise ValueError("poses must be a list of at least two finite [x, y, yaw] poses")
    n_seg = len(poses) - 1
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    chords = np.hypot(*np.diff(poses[:, :2], axis=0).T)
    if np.any(chords == 0.0):
        raise ValueError("poses must not repeat a position consecutively")
    if eta is None:
        eta = [[d, d, 0.0, 0.0, 0.0, 0.0] for d in chords]
    if kappa is None:
        kappa = [[0.0] * 4] * n_seg
    eta = np.asarray(eta, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    if eta.shape != (n_seg, 6):
        raise ValueError(f"eta must hold 6 values for each of the {n_seg} segments")
    if kappa.shape != (n_seg, 4):
        raise ValueError(f"kappa must hold 4 values for each of the {n_seg} segments")
    coeffs = [_eta3_coeffs(poses[i], poses[i + 1], eta[i], kappa[i]) for i in range(n_seg)]

    u = np.linspace(0.0, n_seg, n_points)
    seg = np.minimum(np.floor(u).astype(int), n_seg - 1)
    seg[np.isclose(u, n_seg)] = n_seg - 1
    local = np.clip(u - seg, 0.0, 1.0)
    xy = np.empty((n_points, 2))
    d1 = np.empty((n_points, 2))
    d2 = np.empty((n_points, 2))
    for i, c in enumerate(coeffs):
        mask = seg == i
        xy[mask] = _eta3_eval(c, local[mask], 0)
        d1[mask] = _eta3_eval(c, local[mask], 1)
        d2[mask] = _eta3_eval(c, local[mask], 2)
    yaw = np.arctan2(d1[:, 1], d1[:, 0])
    curvature = _curvature(d1[:, 0], d1[:, 1], d2[:, 0], d2[:, 1])

    def speed(c):
        return lambda v: max(float(np.linalg.norm(_eta3_eval(c, np.array([v]), 1))), 1e-6)

    lengths = [float(quad(speed(c), 0.0, 1.0)[0]) for c in coeffs]
    return xy, yaw, curvature, lengths


# -- quintic polynomial ----------------------------------------------------

def _quintic_coeffs(xs, vxs, axs, xe, vxe, axe, T) -> np.ndarray:
    a0, a1, a2 = xs, vxs, axs / 2.0
    A = np.array([[T ** 3, T ** 4, T ** 5],
                  [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
                  [6 * T, 12 * T ** 2, 20 * T ** 3]])
    b = np.array([xe - a0 - a1 * T - a2 * T ** 2, vxe - a1 - 2 * a2 * T, axe - 2 * a2])
    a3, a4, a5 = np.linalg.solve(A, b)
    return np.array([a0, a1, a2, a3, a4, a5])


def _poly_eval(coeffs: np.ndarray, t: np.ndarray, order: int) -> np.ndarray:
    return np.polynomial.polynomial.polyval(t, np.polynomial.polynomial.polyder(coeffs, order)
                                            if order else coeffs)


def quintic_polynomial(start, start_speed, start_accel, goal, goal_speed, goal_accel,
                       max_accel, max_jerk, dt, min_time, max_time, time_step):
    """Upstream ``quintic_polynomials_planner``: first duration within limits.

    Returns ``None`` when no candidate duration satisfies the limits, else
    ``(time, xy, yaw, v, a, jerk)``.
    """
    sx, sy, syaw = as_pose(start, "start")
    gx, gy, gyaw = as_pose(goal, "goal")
    if not dt > 0.0:
        raise ValueError("dt must be positive")
    if not (max_accel > 0.0 and max_jerk > 0.0):
        raise ValueError("max_accel and max_jerk must be positive")
    if time_step is None:
        time_step = min_time
    if not (min_time > 0.0 and time_step > 0.0 and max_time > min_time):
        raise ValueError("need 0 < min_time < max_time and time_step > 0")

    vxs, vys = start_speed * math.cos(syaw), start_speed * math.sin(syaw)
    vxg, vyg = goal_speed * math.cos(gyaw), goal_speed * math.sin(gyaw)
    axs, ays = start_accel * math.cos(syaw), start_accel * math.sin(syaw)
    axg, ayg = goal_accel * math.cos(gyaw), goal_accel * math.sin(gyaw)

    for T in np.arange(min_time, max_time, time_step):
        cx = _quintic_coeffs(sx, vxs, axs, gx, vxg, axg, T)
        cy = _quintic_coeffs(sy, vys, ays, gy, vyg, ayg, T)
        t = np.arange(0.0, T + dt, dt)
        vx, vy = _poly_eval(cx, t, 1), _poly_eval(cy, t, 1)
        v = np.hypot(vx, vy)
        # Upstream signs |a| by whether speed fell since the previous sample,
        # and |jerk| by whether the signed acceleration fell.
        a = np.hypot(_poly_eval(cx, t, 2), _poly_eval(cy, t, 2))
        a[1:][np.diff(v) < 0.0] *= -1.0
        jerk = np.hypot(_poly_eval(cx, t, 3), _poly_eval(cy, t, 3))
        jerk[1:][np.diff(a) < 0.0] *= -1.0
        if np.max(np.abs(a)) <= max_accel and np.max(np.abs(jerk)) <= max_jerk:
            xy = np.column_stack([_poly_eval(cx, t, 0), _poly_eval(cy, t, 0)])
            return t, xy, np.arctan2(vy, vx), v, a, jerk
    return None
