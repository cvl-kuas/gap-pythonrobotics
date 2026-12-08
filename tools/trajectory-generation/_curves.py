"""Reference-curve helpers: cubic spline, quartic/quintic polynomials, eta^3 segments.

COPY of the pieces of ``tools/curve-paths/_splines.py`` this bundle needs
(bundles may not import each other's Python), extended with the third
derivative / curvature rate of the cubic spline, batched quartic and quintic
boundary-value polynomials and arc-length inversion of eta^3 segments.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/CubicSpline/cubic_spline_planner.py``
- ``PathPlanning/Eta3SplinePath/eta3_spline_path.py``
- ``PathPlanning/QuinticPolynomialsPlanner/quintic_polynomials_planner.py``
- ``QuarticPolynomial`` in ``PathPlanning/FrenetOptimalTrajectory/frenet_optimal_trajectory.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad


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


# -- cubic spline (copy of curve-paths/_splines.py, plus third derivative) --

class CubicSpline1D:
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
        """Position and first three derivatives at parameters ``s``."""
        i = np.clip(np.searchsorted(self.x, s, side="right") - 1, 0, len(self.x) - 2)
        ds = s - self.x[i]
        a, b, c, d = self.a[i], self.b[i], self.c[i], self.d[i]
        pos = a + b * ds + c * ds ** 2 + d * ds ** 3
        first = b + 2.0 * c * ds + 3.0 * d * ds ** 2
        second = 2.0 * c + 6.0 * d * ds
        return pos, first, second, 6.0 * d


class CubicSpline2D:
    """Upstream ``CubicSpline2D``: x(s), y(s) splines over chord length ``s``."""

    def __init__(self, waypoints: np.ndarray):
        self.s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(waypoints, axis=0).T))))
        self.length = float(self.s[-1])
        self._sx = CubicSpline1D(self.s, waypoints[:, 0])
        self._sy = CubicSpline1D(self.s, waypoints[:, 1])

    def evaluate(self, s: np.ndarray):
        """``x, y, yaw, curvature, curvature rate`` at arc lengths ``s`` (any shape)."""
        x, dx, ddx, dddx = self._sx.evaluate(s)
        y, dy, ddy, dddy = self._sy.evaluate(s)
        a = dx * ddy - dy * ddx
        b = dx * dddy - dy * dddx
        c = dx * ddx + dy * ddy
        d = dx * dx + dy * dy
        return x, y, np.arctan2(dy, dx), a / d ** 1.5, (b * d - 3.0 * a * c) / d ** 3


# -- quartic / quintic boundary-value polynomials (batched) -----------------

def quartic_coeffs(xs, vxs, axs, vxe, axe, T) -> np.ndarray:
    """Upstream ``QuarticPolynomial``; ``vxe`` may be an array → ``(..., 5)``."""
    vxe = np.asarray(vxe, dtype=float)
    a0, a1, a2 = xs, vxs, axs / 2.0
    A = np.array([[3 * T ** 2, 4 * T ** 3], [6 * T, 12 * T ** 2]])
    b = np.stack([vxe - a1 - 2 * a2 * T, np.full_like(vxe, axe - 2 * a2)], axis=-1)
    x = np.linalg.solve(A, b[..., None])[..., 0]
    lead = np.broadcast_to(np.array([a0, a1, a2]), vxe.shape + (3,))
    return np.concatenate([lead, x], axis=-1)


def quintic_coeffs(xs, vxs, axs, xe, vxe, axe, T) -> np.ndarray:
    """Upstream ``QuinticPolynomial``; ``xe`` and ``T`` broadcast → ``(..., 6)``."""
    xe, T = np.broadcast_arrays(np.asarray(xe, dtype=float), np.asarray(T, dtype=float))
    a0, a1, a2 = xs, vxs, axs / 2.0
    A = np.stack([np.stack([T ** 3, T ** 4, T ** 5], axis=-1),
                  np.stack([3 * T ** 2, 4 * T ** 3, 5 * T ** 4], axis=-1),
                  np.stack([6 * T, 12 * T ** 2, 20 * T ** 3], axis=-1)], axis=-2)
    b = np.stack([xe - a0 - a1 * T - a2 * T ** 2,
                  vxe - a1 - 2 * a2 * T,
                  axe - 2 * a2 + 0.0 * T], axis=-1)
    x = np.linalg.solve(A, b[..., None])[..., 0]
    lead = np.broadcast_to(np.array([a0, a1, a2]), xe.shape + (3,))
    return np.concatenate([lead, x], axis=-1)


def poly_eval(coeffs: np.ndarray, t: np.ndarray, order: int = 0) -> np.ndarray:
    """``order``-th derivative of polynomials ``coeffs (..., K)`` at ``t (..., N)``."""
    powers = np.arange(coeffs.shape[-1])
    c = coeffs
    for _ in range(order):
        c = c[..., 1:] * powers[1:]
        powers = powers[:-1]
    out = np.zeros(np.broadcast_shapes(c.shape[:-1] + (1,), t.shape))
    for k in range(c.shape[-1] - 1, -1, -1):  # Horner
        out = out * t + c[..., k:k + 1]
    return out


# -- eta^3 spline (copy of curve-paths/_splines.py) -------------------------

def eta3_coeffs(start_pose, end_pose, eta, kappa) -> np.ndarray:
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


def eta3_eval(coeffs: np.ndarray, u: np.ndarray, order: int) -> np.ndarray:
    """``order``-th derivative of a segment at ``u`` → ``(len(u), 2)``."""
    c, powers = coeffs, _POWERS
    for _ in range(order):
        c = c[:, 1:] * powers[1:]
        powers = powers[:-1]
    return (u[:, None] ** powers[None, :]) @ c.T


def eta3_segments(poses, eta, kappa):
    """Validate a chain of eta^3 segments → ``(coeffs per segment, lengths)``.

    Argument handling is that of ``curve-paths``' ``eta3_spline``; the lengths
    are upstream's ``segment_length`` (adaptive quadrature of the speed).
    """
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 2 or not np.all(np.isfinite(poses)):
        raise ValueError("poses must be a list of at least two finite [x, y, yaw] poses")
    n_seg = len(poses) - 1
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
    coeffs = [eta3_coeffs(poses[i], poses[i + 1], eta[i], kappa[i]) for i in range(n_seg)]

    def speed(c):
        return lambda v: max(float(np.linalg.norm(eta3_eval(c, np.array([v]), 1))), 1e-6)

    lengths = [float(quad(speed(c), 0.0, 1.0)[0]) for c in coeffs]
    return coeffs, lengths


_GL_X, _GL_W = np.polynomial.legendre.leggauss(5)


def _eta3_arc(coeffs: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Arc length of a segment between parameters ``a`` and ``b`` (5-point Gauss)."""
    half = 0.5 * (b - a)
    u = (0.5 * (a + b))[:, None] + half[:, None] * _GL_X[None, :]
    speed = np.linalg.norm(eta3_eval(coeffs, u.ravel(), 1), axis=1).reshape(u.shape)
    return half * (speed @ _GL_W)


def eta3_param_at_length(coeffs: np.ndarray, length: float, s: np.ndarray,
                         knots: int = 513) -> np.ndarray:
    """Invert the arc-length function of one segment: ``u`` with ``L(u) = s``.

    A cumulative Gauss-Legendre table brackets ``u``; a few Newton steps
    inside the bracket bring the residual to round-off.
    """
    uk = np.linspace(0.0, 1.0, knots)
    table = np.concatenate(([0.0], np.cumsum(_eta3_arc(coeffs, uk[:-1], uk[1:]))))
    scale = length / table[-1]  # agree with the quadrature that defined ``length``
    table *= scale
    s = np.clip(s, 0.0, length)
    k = np.clip(np.searchsorted(table, s, side="right") - 1, 0, knots - 2)
    lo, hi = uk[k], uk[k + 1]
    span = table[k + 1] - table[k]
    u = lo + np.where(span > 0.0, (s - table[k]) / np.where(span > 0.0, span, 1.0), 0.0) * (hi - lo)
    for _ in range(4):
        f = table[k] + scale * _eta3_arc(coeffs, lo, u) - s
        speed = np.linalg.norm(eta3_eval(coeffs, u, 1), axis=1)
        u = np.clip(u - f / np.maximum(speed, 1e-9), lo, hi)
    return u
