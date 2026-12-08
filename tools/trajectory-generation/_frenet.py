"""Frenet-frame optimal trajectory sampling and the Cartesian/Frenet converter.

Ported from PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/FrenetOptimalTrajectory/frenet_optimal_trajectory.py``
- ``PathPlanning/FrenetOptimalTrajectory/cartesian_frenet_converter.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The maths, the sampling grids (upstream's half-open ``numpy.arange`` ranges,
float quirks included), the check order and the tie-break (the *last*
candidate of minimal cost wins) are upstream's, so one planning cycle
reproduces upstream number for number. Deliberate deviations:

- Module-level configuration became arguments; one call is one planning
  cycle and nothing is kept between calls.
- All candidates of one horizon are evaluated as one numpy batch.
- A candidate whose conversion is singular (``1 - kappa_r * d == 0``) is
  rejected with the curvature violations instead of raising.
- Low-speed lateral mode: a longitudinal candidate that does not move
  (``s`` span 0) is dropped instead of raising ``LinAlgError``.
- The returned arrays are cut where the candidate leaves the reference
  course (upstream cuts only the Cartesian ones).
"""

from __future__ import annotations

import math

import numpy as np

from ._curves import CubicSpline2D, as_points, poly_eval, quartic_coeffs, quintic_coeffs

LATERAL_MODES = ("high_speed", "low_speed")
LONGITUDINAL_MODES = ("velocity_keeping", "merging_and_stopping")


def normalize_angle(angle):
    """Upstream ``normalize_angle``: wrap to ``[-pi, pi)``."""
    return np.mod(angle + math.pi, 2.0 * math.pi) - math.pi


def cartesian_to_frenet(rs, rx, ry, rtheta, rkappa, rdkappa, x, y, v, a, theta, kappa):
    """Upstream ``CartesianFrenetConverter.cartesian_to_frenet`` (scalars)."""
    dx = x - rx
    dy = y - ry
    cos_theta_r = math.cos(rtheta)
    sin_theta_r = math.sin(rtheta)
    cross_rd_nd = cos_theta_r * dy - sin_theta_r * dx
    d = math.copysign(math.hypot(dx, dy), cross_rd_nd)

    delta_theta = theta - rtheta
    cos_delta_theta = math.cos(delta_theta)
    one_minus_kappa_r_d = 1 - rkappa * d
    if abs(cos_delta_theta) < 1e-12:
        raise ValueError("heading is perpendicular to the reference: Frenet state is singular")
    if abs(one_minus_kappa_r_d) < 1e-12:
        raise ValueError("point is at the reference's centre of curvature (1 - kappa_r * d = 0)")
    tan_delta_theta = math.tan(delta_theta)
    d_dot = one_minus_kappa_r_d * tan_delta_theta
    kappa_r_d_prime = rdkappa * d + rkappa * d_dot
    d_ddot = (-kappa_r_d_prime * tan_delta_theta
              + one_minus_kappa_r_d / (cos_delta_theta * cos_delta_theta)
              * (kappa * one_minus_kappa_r_d / cos_delta_theta - rkappa))
    s_dot = v * cos_delta_theta / one_minus_kappa_r_d
    delta_theta_prime = one_minus_kappa_r_d / cos_delta_theta * kappa - rkappa
    s_ddot = (a * cos_delta_theta
              - s_dot * s_dot * (d_dot * delta_theta_prime - kappa_r_d_prime)) / one_minus_kappa_r_d
    return [rs, s_dot, s_ddot], [d, d_dot, d_ddot]


def frenet_to_cartesian(rx, ry, rtheta, rkappa, rdkappa, s_d, s_dd, d, d_d, d_dd):
    """Upstream ``CartesianFrenetConverter.frenet_to_cartesian``, vectorised.

    ``d_d``/``d_dd`` are derivatives with respect to ``s``; ``s_d``/``s_dd``
    with respect to time. Returns ``x, y, theta, kappa, v, a``.
    """
    cos_theta_r = np.cos(rtheta)
    sin_theta_r = np.sin(rtheta)
    x = rx - sin_theta_r * d
    y = ry + cos_theta_r * d
    one_minus_kappa_r_d = 1 - rkappa * d
    tan_delta_theta = d_d / one_minus_kappa_r_d
    delta_theta = np.arctan2(d_d, one_minus_kappa_r_d)
    cos_delta_theta = np.cos(delta_theta)
    theta = normalize_angle(delta_theta + rtheta)
    kappa_r_d_prime = rdkappa * d + rkappa * d_d
    kappa = (((d_dd + kappa_r_d_prime * tan_delta_theta)
              * cos_delta_theta * cos_delta_theta) / one_minus_kappa_r_d + rkappa) \
        * cos_delta_theta / one_minus_kappa_r_d
    d_dot = d_d * s_d
    v = np.sqrt(one_minus_kappa_r_d * one_minus_kappa_r_d * s_d * s_d + d_dot * d_dot)
    delta_theta_prime = one_minus_kappa_r_d / cos_delta_theta * kappa - rkappa
    a = (s_dd * one_minus_kappa_r_d / cos_delta_theta
         + s_d * s_d / cos_delta_theta * (d_d * delta_theta_prime - kappa_r_d_prime))
    return x, y, theta, kappa, v, a


def _horizon(Ti, csp, state, obstacles, p):
    """All candidates of prediction horizon ``Ti`` → dict of ``(C, N)`` arrays."""
    s0, c_speed, c_accel, c_d, c_d_d, c_d_dd = state
    t = np.arange(0.0, Ti, p["dt"])

    # longitudinal candidates → (n_lon, 6 or 5)
    if p["longitudinal_mode"] == "velocity_keeping":
        span = p["d_t_s"] * p["n_s_sample"]
        targets = np.arange(p["target_speed"] - span, p["target_speed"] + span, p["d_t_s"])
        lon = quartic_coeffs(s0, c_speed, c_accel, targets, 0.0, Ti)
    else:
        if s0 >= p["stop_s"]:
            return None
        span = p["d_s"] * p["n_stop_s_sample"]
        targets = np.arange(p["stop_s"] - span, p["stop_s"] + span, p["d_s"])
        lon = quintic_coeffs(s0, c_speed, c_accel, targets, 0.0, 0.0, Ti)
    if len(targets) == 0:
        return None
    tt = t[None, :]
    s, s_d, s_dd, s_ddd = (poly_eval(lon, tt, k) for k in range(4))

    # lateral offsets
    if p["longitudinal_mode"] == "velocity_keeping" or s0 < p["stop_s"] / 3:
        offsets = np.arange(-p["max_road_width"], p["max_road_width"], p["d_road_w"])
    else:
        offsets = np.array([0.0])
    if len(offsets) == 0:
        return None
    n_lon, n_d, n_t = len(targets), len(offsets), len(t)

    if p["lateral_mode"] == "high_speed":
        # d'(t) = d'(s) s'(t);  d''(t) = d''(s) s'(t)^2 + d'(s) s''(t)
        lat = quintic_coeffs(c_d, c_d_d * s_d[0, 0], c_d_dd * s_d[0, 0] ** 2 + c_d_d * s_dd[0, 0],
                             offsets, 0.0, 0.0, Ti)
        d_t, dd_t, ddd_t, dddd_t = (poly_eval(lat, tt, k) for k in range(4))  # (n_d, n_t)
        s_d_inv = 1.0 / (s_d + 1e-6) + 1e-6
        d = np.broadcast_to(d_t[None], (n_lon, n_d, n_t))
        d_d = dd_t[None] * s_d_inv[:, None, :]
        d_dd = (ddd_t[None] - d_d * s_dd[:, None, :]) * (s_d_inv * s_d_inv)[:, None, :]
        d_ddd = np.broadcast_to(dddd_t[None], (n_lon, n_d, n_t))
        keep = np.ones(n_lon, dtype=bool)
    else:
        travel = s[:, -1] - s[:, 0]
        keep = np.abs(travel) > 1e-9
        safe = np.where(keep, travel, 1.0)
        lat = quintic_coeffs(c_d, c_d_d, c_d_dd, offsets[None, :], 0.0, 0.0, safe[:, None])
        rel = (s - s[:, :1])[:, None, :]
        d, d_d, d_dd, d_ddd = (poly_eval(lat, rel, k) for k in range(4))

    jp = np.sum(d_ddd ** 2, axis=-1)
    js = np.sum(s_ddd ** 2, axis=-1)[:, None]
    if p["longitudinal_mode"] == "velocity_keeping":
        dest = p["k_s_dot"] * (p["target_speed"] - s_d[:, -1]) ** 2
    else:
        dest = p["k_s"] * (p["stop_s"] - s[:, -1]) ** 2
    lat_cost = p["k_j"] * jp + p["k_t"] * Ti + p["k_d"] * d[..., -1] ** 2
    lon_cost = p["k_j"] * js + p["k_t"] * Ti + dest[:, None]
    cost = p["k_lat"] * lat_cost + p["k_lon"] * lon_cost

    # Cartesian conversion; a candidate is cut where it first leaves the course
    on_course = np.logical_and.accumulate((s >= 0.0) & (s <= csp.length), axis=1)
    rx, ry, ryaw, rk, rdk = (v[:, None, :] for v in csp.evaluate(np.clip(s, 0.0, csp.length)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x, y, yaw, kappa, v, a = frenet_to_cartesian(
            rx, ry, ryaw, rk, rdk, s_d[:, None, :], s_dd[:, None, :], d, d_d, d_dd)
    valid = np.broadcast_to(on_course[:, None, :], x.shape)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(kappa) & np.isfinite(v) & np.isfinite(a)

    # upstream's check order: speed, acceleration, curvature, collision
    speed_bad = np.any(valid & (v > p["max_speed"]), axis=-1)
    accel_bad = np.any(valid & (np.abs(a) > p["max_accel"]), axis=-1)
    curv_bad = np.any(valid & ((np.abs(kappa) > p["max_curvature"]) | ~finite), axis=-1)
    if len(obstacles):
        dist2 = ((x[..., None] - obstacles[:, 0]) ** 2 + (y[..., None] - obstacles[:, 1]) ** 2)
        hit = np.any(valid[..., None] & (dist2 <= p["robot_radius"] ** 2), axis=(-1, -2))
    else:
        hit = np.zeros(x.shape[:2], dtype=bool)
    status = np.select([speed_bad, accel_bad, curv_bad, hit], [1, 2, 3, 4], default=0)

    def flat(arr):
        return np.broadcast_to(arr, (n_lon, n_d, n_t))[keep].reshape(-1, n_t)

    lon3 = [v[:, None, :] for v in (s, s_d, s_dd)]
    return {
        "t": t, "cost": cost[keep].ravel(), "status": status[keep].ravel(),
        "n_valid": flat(valid).sum(axis=1),
        "x": flat(x), "y": flat(y), "yaw": flat(yaw), "curvature": flat(kappa),
        "speed": flat(v), "accel": flat(a),
        "s": flat(lon3[0]), "s_d": flat(lon3[1]), "s_dd": flat(lon3[2]),
        "d": flat(d), "d_d": flat(d_d), "d_dd": flat(d_dd),
    }


_SERIES = ("yaw", "curvature", "speed", "accel", "s", "s_d", "s_dd", "d", "d_d", "d_dd")


def plan(waypoints, state, obstacles, params) -> dict:
    """One Frenet planning cycle (upstream ``frenet_optimal_planning``)."""
    p = dict(params)
    if p["lateral_mode"] not in LATERAL_MODES:
        raise ValueError(f"lateral_mode must be one of {LATERAL_MODES}")
    if p["longitudinal_mode"] not in LONGITUDINAL_MODES:
        raise ValueError(f"longitudinal_mode must be one of {LONGITUDINAL_MODES}")
    for name in ("dt", "d_road_w", "d_t_s", "d_s", "max_speed", "max_accel", "max_curvature",
                 "min_t"):
        if not p[name] > 0.0:
            raise ValueError(f"{name} must be positive")
    if not p["max_t"] > p["min_t"]:
        raise ValueError("max_t must be greater than min_t")
    if p["robot_radius"] < 0.0 or p["max_road_width"] < 0.0:
        raise ValueError("robot_radius and max_road_width must be non-negative")
    if p["n_s_sample"] < 1 or p["n_stop_s_sample"] < 1:
        raise ValueError("n_s_sample and n_stop_s_sample must be at least 1")
    state = np.asarray(state, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("the Frenet state must be six finite numbers")
    obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 2) if len(obstacles) else np.zeros((0, 2))
    csp = CubicSpline2D(as_points(waypoints, "reference"))

    counts = np.zeros(5, dtype=int)
    best = None  # (cost, horizon dict, row)
    for Ti in np.arange(p["min_t"], p["max_t"], p["dt"]):
        h = _horizon(float(Ti), csp, state, obstacles, p)
        if h is None or len(h["cost"]) == 0:
            continue
        counts += np.bincount(h["status"], minlength=5)
        ok = np.flatnonzero(h["status"] == 0)
        if len(ok) == 0:
            continue
        costs = h["cost"][ok]
        row = ok[len(costs) - 1 - int(np.argmin(costs[::-1]))]  # last of the minima
        if best is None or h["cost"][row] <= best[0]:
            best = (float(h["cost"][row]), h, int(row))

    out = {"found": False, "path": [], "time": [], "cost": 0.0,
           "n_candidates": int(counts.sum()), "n_feasible": int(counts[0]),
           "n_rejected_speed": int(counts[1]), "n_rejected_accel": int(counts[2]),
           "n_rejected_curvature": int(counts[3]), "n_rejected_collision": int(counts[4]),
           "course_length": csp.length}
    out.update({k: [] for k in _SERIES})
    if counts.sum() == 0:
        if p["longitudinal_mode"] == "merging_and_stopping" and state[0] >= p["stop_s"]:
            out["reason"] = "s is at or past stop_s: nothing left to plan"
        else:
            out["reason"] = "the sampling ranges are empty: no candidate was generated"
        return out
    if best is None:
        out["reason"] = (
            f"all {out['n_candidates']} candidates rejected: {counts[1]} over max_speed, "
            f"{counts[2]} over max_accel, {counts[3]} over max_curvature, {counts[4]} in collision")
        return out
    cost, h, row = best
    n = int(h["n_valid"][row])
    out["cost"] = cost
    out["path"] = np.column_stack([h["x"][row, :n], h["y"][row, :n]]).tolist()
    out["time"] = h["t"][:n].tolist()
    for k in _SERIES:
        out[k] = h[k][row, :n].tolist()
    if n <= 1:
        out["reason"] = "the best candidate lies beyond the end of the reference course"
        return out
    out["found"] = True
    out["reason"] = "ok"
    return out
