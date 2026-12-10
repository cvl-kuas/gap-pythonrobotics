"""Frenet-frame optimal trajectory sampling and the Cartesian/Frenet converter.

Ported from PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/FrenetOptimalTrajectory/frenet_optimal_trajectory.py``
- ``PathPlanning/FrenetOptimalTrajectory/cartesian_frenet_converter.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The maths, the check order and the tie-break (the *last* candidate of minimal
cost wins) are upstream's. With ``sampling="upstream"``,
``collision_check="upstream"`` and ``standstill="upstream"`` the sampling
grids (half-open ``numpy.arange`` ranges, float quirks included), the
collision test and the regularised division by the speed are upstream's too,
so one planning cycle reproduces upstream number for number. Deliberate
deviations:

- **Closed sampling ranges by default** (``sampling="closed"``). Upstream's
  ``numpy.arange`` grids never contain their upper end: the left road edge
  ``+max_road_width`` (``d`` is positive to the left), the horizon ``max_t``,
  every target speed above ``target_speed`` and the farthest stop point are
  not sampled, so the candidate set is lopsided, and each trajectory stops
  one ``dt`` short of its own end condition (upstream's terminal costs read
  that second-to-last state). The closed grids are built from integer
  counts, not from ``arange`` with an epsilon:

  - lateral offsets ``k * d_road_w`` for every integer ``k`` with
    ``|k * d_road_w| <= max_road_width``, plus ``-/+max_road_width``
    themselves when the width is not a multiple of the step (exactly
    antisymmetric, always contains 0);
  - target speeds ``target_speed + k * d_t_s`` and stop points
    ``stop_s + k * d_s`` for ``k = -n .. n``;
  - horizons ``min_t + k * dt`` up to ``max_t``, plus ``max_t`` itself when
    the span is not a multiple of ``dt``;
  - trajectory times ``k * dt`` up to and including the horizon (when the
    horizon is a multiple of ``dt``), so the terminal costs are evaluated at
    the end condition.
- **Collisions are checked along the path by default**
  (``collision_check="segment"``): a candidate collides when any straight
  chord between consecutive samples comes within ``robot_radius`` of an
  obstacle point. Upstream (``collision_check="upstream"``) tests the
  samples only, so an obstacle between two samples (they are
  ``speed * dt`` apart) is missed when ``robot_radius`` is small.
- **Standstill samples are taken to the limit by default**
  (``standstill="limit"``, high-speed lateral mode). There ``d`` is a
  polynomial of time and the arc-length derivatives are
  ``d' = d_dot / s_dot`` and
  ``d'' = (d_ddot s_dot - d_dot s_ddot) / s_dot^3``. Upstream
  (``standstill="upstream"``) evaluates them with ``1 / (s_dot + 1e-6) +
  1e-6``, which at ``s_dot = 0`` returns ``d' = 0`` (the heading snaps to
  the reference's) and ``d''`` = rounding noise times ``1e12`` (or
  ``d' * s_ddot * 1e12`` when setting off from rest with a heading offset,
  which rejects every candidate), and lets a candidate that slides sideways
  with ``s_dot = 0`` pass as feasible. The default divides without the
  ``1e-6`` while the sample moves (``|s_dot| > STANDSTILL_SPEED``; upstream's
  regulariser biases the result at low speed, ``d''`` by 0.15 % at 0.09 m/s
  on the way into a stop) and otherwise:

  - ``d'`` is still ``d_dot / s_dot`` down to ``1e-9`` m/s and below that
    its limit, i.e. the ratio of the lowest time derivatives that do not
    vanish there (L'Hopital): the direction the motion comes to rest in or
    sets off in, so the heading is continuous. Lateral motion of lower
    order than the longitudinal one is motion square to the reference: the
    Frenet state is singular and the candidate is rejected with the
    curvature violations.
  - ``d''`` has no finite limit in general: two independent polynomials of
    time give a path whose curvature grows like ``1 / (t_stop - t)^2`` into
    a stop (or ``1 / t`` when setting off with an acceleration) although
    the yaw rate stays finite. The moving samples report those true,
    growing values. The standstill sample carries the ``d''`` of the
    nearest moving sample of its candidate (the previous one if there is
    one) and is converted and checked like every other sample.
  - a candidate that never moves keeps the ``d'``/``d''`` of the state it
    was given (its heading is not defined by any motion).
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
SAMPLINGS = ("closed", "upstream")
COLLISION_CHECKS = ("segment", "upstream")
STANDSTILLS = ("limit", "upstream")

#: Below this ``|ds/dt|`` [m/s] a sample counts as standing still (``standstill="limit"``).
STANDSTILL_SPEED = 1e-3
#: Below this ``|ds/dt|`` [m/s] ``d_dot / s_dot`` is rounding noise and the limit replaces it.
_QUOTIENT_FLOOR = 1e-9

#: Relative slack when deciding whether a span is a whole number of steps.
_GRID_TOL = 1e-9


def _whole_steps(span: float, step: float) -> tuple[int, bool]:
    """``(n, exact)``: the steps that fit into ``span`` and whether they fill it.

    A ratio within ``_GRID_TOL`` of an integer counts as that integer, so
    ``1.0 / 0.2`` is five steps whichever way the division rounds.
    """
    ratio = span / step
    nearest = round(ratio)
    if abs(ratio - nearest) <= _GRID_TOL * max(1.0, abs(ratio)):
        return int(nearest), True
    return int(math.floor(ratio)), False


def centred_range(centre: float, n: int, step: float) -> np.ndarray:
    """``centre + k * step`` for ``k = -n .. n`` (``2 n + 1`` values, both ends)."""
    return centre + step * np.arange(-n, n + 1, dtype=float)


def lateral_range(half_width: float, step: float) -> np.ndarray:
    """Closed, exactly antisymmetric offsets on ``[-half_width, half_width]``.

    Multiples of ``step`` about 0; the two ends are always present (appended
    when ``half_width`` is not a multiple of ``step``).
    """
    n, exact = _whole_steps(half_width, step)
    values = step * np.arange(-n, n + 1, dtype=float)
    if exact:
        if n > 0:
            values[0], values[-1] = -half_width, half_width
        return values
    return np.concatenate([[-half_width], values, [half_width]])


def forward_range(start: float, stop: float, step: float) -> np.ndarray:
    """Closed ``start + k * step`` on ``[start, stop]``; ``stop`` is always present."""
    n, exact = _whole_steps(stop - start, step)
    values = start + step * np.arange(n + 1, dtype=float)
    if exact:
        values[-1] = stop
        return values
    return np.append(values, stop)


def time_samples(horizon: float, dt: float) -> np.ndarray:
    """``k * dt`` on ``[0, horizon]`` (uniform; the horizon is included when on the grid)."""
    n, _ = _whole_steps(horizon, dt)
    return dt * np.arange(n + 1, dtype=float)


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


def arc_length_derivatives(lon, lat, tt, horizon, state_d_d, state_d_dd):
    """``d'(s)``, ``d''(s)`` of lateral time polynomials, with the standstill limit.

    ``lon (n_lon, K)`` and ``lat (n_d, 6)`` are polynomial coefficients in
    time, ``tt (1, n_t)`` the sample times. Returns two ``(n_lon, n_d, n_t)``
    arrays. Where ``|s_dot| > STANDSTILL_SPEED`` they are
    ``d_dot / s_dot`` and ``(d_ddot s_dot - d_dot s_ddot) / s_dot^3``;
    elsewhere see the module docstring. A sample moving square to the
    reference gets NaN.
    """
    s_d, s_dd = poly_eval(lon, tt, 1), poly_eval(lon, tt, 2)
    dd_t, ddd_t = poly_eval(lat, tt, 1), poly_eval(lat, tt, 2)
    n_lon, n_d, n_t = len(lon), len(lat), tt.shape[-1]
    moving = np.abs(s_d) > STANDSTILL_SPEED
    safe = np.where(moving, s_d, 1.0)[:, None, :]
    d_d = dd_t[None] / safe
    d_dd = (ddd_t[None] * safe - dd_t[None] * s_dd[:, None, :]) / safe ** 3
    if moving.all():
        return d_d, d_dd

    # Lowest time derivative that matters at each sample. Order k is weighed
    # as the speed it builds up over the horizon, s^(k) * horizon^(k - 1).
    orders = range(1, 6)
    lon_k = np.stack([poly_eval(lon, tt, k) * horizon ** (k - 1) for k in orders])
    lat_k = np.stack([poly_eval(lat, tt, k) * horizon ** (k - 1) for k in orders])
    sig_s = np.abs(lon_k) > STANDSTILL_SPEED
    sig_d = np.abs(lat_k) > STANDSTILL_SPEED
    first_s = np.where(sig_s.any(axis=0), sig_s.argmax(axis=0), len(orders))  # (n_lon, n_t)
    first_d = np.where(sig_d.any(axis=0), sig_d.argmax(axis=0), len(orders))  # (n_d, n_t)
    k = np.minimum(first_s, len(orders) - 1)
    lon_lead = np.take_along_axis(lon_k, k[None], axis=0)[0]
    lat_lead = lat_k[k[:, None, :], np.arange(n_d)[None, :, None], np.arange(n_t)[None, None, :]]
    limit = lat_lead / np.where(lon_lead != 0.0, lon_lead, 1.0)[:, None, :]
    sideways = first_d[None] < first_s[:, None, :]
    at_rest = (first_s == len(orders))[:, None, :] & ~sideways  # no derivative of s or d matters

    # nearest moving sample of the same longitudinal candidate: previous, else next
    idx = np.arange(n_t)
    prev = np.maximum.accumulate(np.where(moving, idx, -1), axis=1)
    nxt = np.minimum.accumulate(np.where(moving, idx, n_t)[:, ::-1], axis=1)[:, ::-1]
    src = np.where(prev >= 0, prev, nxt)
    has_src = (src < n_t)[:, None, :]
    src = np.broadcast_to(np.minimum(src, n_t - 1)[:, None, :], (n_lon, n_d, n_t))
    held_d = np.where(has_src, np.take_along_axis(d_d, src, axis=2), state_d_d)
    held_dd = np.where(has_src, np.take_along_axis(d_dd, src, axis=2), state_d_dd)

    # d' itself divides safely far below the threshold; the limit is for the zero
    creeping = (np.abs(s_d) > _QUOTIENT_FLOOR)[:, None, :]
    quotient = dd_t[None] / np.where(creeping, s_d[:, None, :], 1.0)
    still = ~moving[:, None, :]
    d_d = np.where(still, np.where(sideways, np.nan, np.where(
        creeping, quotient, np.where(at_rest, held_d, limit))), d_d)
    d_dd = np.where(still, np.where(sideways, np.nan, held_dd), d_dd)
    return d_d, d_dd


def _horizon(Ti, csp, state, obstacles, p):
    """All candidates of prediction horizon ``Ti`` → dict of ``(C, N)`` arrays."""
    s0, c_speed, c_accel, c_d, c_d_d, c_d_dd = state
    closed = p["sampling"] == "closed"
    t = time_samples(Ti, p["dt"]) if closed else np.arange(0.0, Ti, p["dt"])

    # longitudinal candidates → (n_lon, 6 or 5)
    if p["longitudinal_mode"] == "velocity_keeping":
        span = p["d_t_s"] * p["n_s_sample"]
        if closed:
            targets = centred_range(p["target_speed"], p["n_s_sample"], p["d_t_s"])
        else:
            targets = np.arange(p["target_speed"] - span, p["target_speed"] + span, p["d_t_s"])
        lon = quartic_coeffs(s0, c_speed, c_accel, targets, 0.0, Ti)
    else:
        if s0 >= p["stop_s"]:
            return None
        span = p["d_s"] * p["n_stop_s_sample"]
        if closed:
            targets = centred_range(p["stop_s"], p["n_stop_s_sample"], p["d_s"])
        else:
            targets = np.arange(p["stop_s"] - span, p["stop_s"] + span, p["d_s"])
        lon = quintic_coeffs(s0, c_speed, c_accel, targets, 0.0, 0.0, Ti)
    if len(targets) == 0:
        return None
    tt = t[None, :]
    s, s_d, s_dd, s_ddd = (poly_eval(lon, tt, k) for k in range(4))

    # lateral offsets
    if p["longitudinal_mode"] == "velocity_keeping" or s0 < p["stop_s"] / 3:
        if closed:
            offsets = lateral_range(p["max_road_width"], p["d_road_w"])
        else:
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
        d = np.broadcast_to(d_t[None], (n_lon, n_d, n_t))
        if p["standstill"] == "upstream":
            s_d_inv = 1.0 / (s_d + 1e-6) + 1e-6
            d_d = dd_t[None] * s_d_inv[:, None, :]
            d_dd = (ddd_t[None] - d_d * s_dd[:, None, :]) * (s_d_inv * s_d_inv)[:, None, :]
        else:
            d_d, d_dd = arc_length_derivatives(lon, lat, tt, Ti, c_d_d, c_d_dd)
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
        r2 = p["robot_radius"] ** 2
        dist2 = ((x[..., None] - obstacles[:, 0]) ** 2 + (y[..., None] - obstacles[:, 1]) ** 2)
        hit = np.any(valid[..., None] & (dist2 <= r2), axis=(-1, -2))
        if p["collision_check"] == "segment" and n_t > 1:
            # closest approach of every chord between consecutive samples
            ax, ay = x[..., :-1], y[..., :-1]
            ex, ey = x[..., 1:] - ax, y[..., 1:] - ay
            both = valid[..., 1:]  # ``valid`` is a prefix, so the chord's start is valid too
            with np.errstate(invalid="ignore", over="ignore"):
                len2 = ex * ex + ey * ey
                safe = np.where(len2 > 0.0, len2, 1.0)
                for ox, oy in obstacles:
                    u = np.clip(((ox - ax) * ex + (oy - ay) * ey) / safe, 0.0, 1.0)
                    near2 = (ax + u * ex - ox) ** 2 + (ay + u * ey - oy) ** 2
                    hit |= np.any(both & (near2 <= r2), axis=-1)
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
    if p["sampling"] not in SAMPLINGS:
        raise ValueError(f"sampling must be one of {SAMPLINGS}")
    if p["collision_check"] not in COLLISION_CHECKS:
        raise ValueError(f"collision_check must be one of {COLLISION_CHECKS}")
    if p["standstill"] not in STANDSTILLS:
        raise ValueError(f"standstill must be one of {STANDSTILLS}")
    closed = p["sampling"] == "closed"
    for name in ("dt", "d_road_w", "d_t_s", "d_s", "max_speed", "max_accel", "max_curvature",
                 "min_t"):
        if not p[name] > 0.0:
            raise ValueError(f"{name} must be positive")
    for name in ("dt", "d_road_w", "d_t_s", "d_s", "min_t", "max_t", "max_road_width",
                 "robot_radius"):
        if not math.isfinite(p[name]):
            raise ValueError(f"{name} must be finite")
    if closed:
        if p["max_t"] < p["min_t"]:
            raise ValueError("max_t must not be smaller than min_t")
    elif not p["max_t"] > p["min_t"]:
        raise ValueError('max_t must be greater than min_t with sampling="upstream"')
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
    if closed:
        horizons = forward_range(p["min_t"], p["max_t"], p["dt"])
    else:
        horizons = np.arange(p["min_t"], p["max_t"], p["dt"])
    for Ti in horizons:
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
