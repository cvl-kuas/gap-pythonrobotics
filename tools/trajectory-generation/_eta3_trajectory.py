"""Time-parameterised eta^3 spline trajectory (jerk-limited velocity profile).

Ported from PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/Eta3SplineTrajectory/eta3_spline_trajectory.py``
- ``PathPlanning/Eta3SplinePath/eta3_spline_path.py`` (via ``_curves.py``)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The seven-section profile (jerk up, constant acceleration, jerk down, cruise,
and the mirror image down to rest) is upstream's. Deliberate deviations:

- **Peak speed without a cruise section.** Upstream solves
  ``v^2/A + v*A/(2J) + c = 0`` for the highest reachable speed; the distance
  actually covered by its own sections is ``v^2/A + v*A/J + ...``. Upstream
  therefore overshoots: the sections add up to more than the path length and
  the robot is still moving when the path ends. The default
  (``velocity_profile="corrected"``) solves the consistent quadratic;
  ``"upstream"`` keeps upstream's.
- **Initial acceleration.** Upstream's section 0 is sized with ``a0`` but
  sampled without it (speed jumps at the end of the section). ``"corrected"``
  samples ``v0 + a0 t + J t^2 / 2``; ``"upstream"`` drops ``a0`` like upstream.
- Without a cruise section upstream leaves the cruise speed at 0 and starts
  the braking sections from it (negative speeds); ``"corrected"`` starts
  them from the peak speed.
- Arc length is inverted with a quadrature table and Newton steps to
  round-off, for all samples at once. Upstream runs a warm-started Newton
  iteration to 1 mm, one sample after the other; positions agree to that
  tolerance.
- Limits that cannot be met (path too short to reach ``max_accel`` and brake
  again) are a clean ``found: False`` instead of an ``AssertionError``.
- Angular velocity is ``v * curvature``, which upstream's longer expression
  reduces to.
"""

from __future__ import annotations

import math

import numpy as np

from ._curves import eta3_eval, eta3_param_at_length, eta3_segments

PROFILES = ("corrected", "upstream")


def velocity_profile(total_length, max_vel, v0, a0, max_accel, max_jerk, mode):
    """Section durations, end speeds and lengths → ``(times, vels, lengths, max_vel)``.

    Returns a reason string instead when the limits cannot be met.
    """
    A, J = max_accel, max_jerk
    t_s1 = (A - a0) / J
    v_s1 = v0 + a0 * t_s1 + J * t_s1 ** 2 / 2.0
    s_s1 = v0 * t_s1 + a0 * t_s1 ** 2 / 2.0 + J * t_s1 ** 3 / 6.0
    t_sf = A / J
    v_sf = J * t_sf ** 2 / 2.0
    s_sf = J * t_sf ** 3 / 6.0

    a = 1.0 / A
    if mode == "upstream":
        b = 3.0 * A / (2.0 * J) + v_s1 / A - (A ** 2 / J + v_s1) / A
        c = s_s1 + s_sf - total_length - 7.0 * A ** 3 / (3.0 * J ** 2) \
            - v_s1 * (A / J + v_s1 / A) + (A ** 2 / J + v_s1 / A) ** 2 / (2.0 * A)
    else:
        # distance of the six non-cruise sections as a function of peak speed v:
        #   v^2/A + v*A/J + s_s1 - v_s1^2/(2A) - A^3/(24 J^2)
        b = A / J
        c = s_s1 - v_s1 ** 2 / (2.0 * A) - A ** 3 / (24.0 * J ** 2) - total_length
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return "path is too short for these acceleration and jerk limits"
    v_max = (-b + math.sqrt(disc)) / (2.0 * a)
    max_vel = min(max_vel, v_max)

    times, vels, lengths = np.zeros(7), np.zeros(7), np.zeros(7)
    times[0], vels[0], lengths[0] = t_s1, v_s1, s_s1
    # 1: constant max acceleration
    times[1] = ((max_vel - J * (A / J) ** 2 / 2.0) - vels[0]) / A
    vels[1] = vels[0] + A * times[1]
    lengths[1] = vels[0] * times[1] + A * times[1] ** 2 / 2.0
    # 2: acceleration ramps down to zero at max_vel
    times[2] = A / J
    vels[2] = vels[1] + A * times[2] - J * times[2] ** 2 / 2.0
    lengths[2] = vels[1] * times[2] + A * times[2] ** 2 / 2.0 - J * times[2] ** 3 / 6.0
    # 4: deceleration ramps up
    times[4] = A / J
    vels[4] = max_vel - J * times[4] ** 2 / 2.0
    lengths[4] = max_vel * times[4] - J * times[4] ** 3 / 6.0
    # 5: constant max deceleration
    times[5] = (vels[4] - v_sf) / A
    vels[5] = vels[4] - A * times[5]
    lengths[5] = vels[4] * times[5] - A * times[5] ** 2 / 2.0
    # 6: deceleration ramps down to rest
    times[6] = t_sf
    vels[6] = vels[5] - J * t_sf ** 2 / 2.0
    lengths[6] = s_sf
    # 3: cruise over whatever length is left
    if lengths.sum() < total_length:
        lengths[3] = total_length - lengths.sum()
        vels[3] = max_vel
        times[3] = lengths[3] / max_vel
    elif mode == "corrected":
        vels[3] = max_vel  # sections 3 and 4 start from the peak speed even without a cruise
    if np.any(times < -1e-12):
        return ("the profile must ramp up to max_accel and back down twice, which this path "
                "length, max_vel and start state do not leave room for: lower max_accel or "
                "raise max_jerk")
    return np.maximum(times, 0.0), vels, lengths, max_vel


def _sample_profile(t, times, vels, lengths, v0, a0, A, J, total_length, mode):
    """Arc length, speed and acceleration at times ``t`` (upstream ``calc_traj_point``)."""
    T = np.concatenate(([0.0], np.cumsum(times)))
    S = np.concatenate(([0.0], np.cumsum(lengths)))
    a_init = a0 if mode == "corrected" else 0.0
    dt = [t - T[k] for k in range(7)]
    conds = [t <= T[1], t <= T[2], t <= T[3], t <= T[4], t <= T[5], t <= T[6], t < T[7]]
    v = np.select(conds, [
        v0 + a_init * t + J * t ** 2 / 2.0,
        vels[0] + A * dt[1],
        vels[1] + A * dt[2] - J * dt[2] ** 2 / 2.0,
        vels[3] + 0.0 * t,
        vels[3] - J * dt[4] ** 2 / 2.0,
        vels[4] - A * dt[5],
        vels[5] - A * dt[6] + J * dt[6] ** 2 / 2.0,
    ], default=0.0)
    s = np.select(conds, [
        v0 * t + a_init * t ** 2 / 2.0 + J * t ** 3 / 6.0,
        S[1] + vels[0] * dt[1] + A * dt[1] ** 2 / 2.0,
        S[2] + vels[1] * dt[2] + A * dt[2] ** 2 / 2.0 - J * dt[2] ** 3 / 6.0,
        S[3] + vels[3] * dt[3],
        S[4] + vels[3] * dt[4] - J * dt[4] ** 3 / 6.0,
        S[5] + vels[4] * dt[5] - A * dt[5] ** 2 / 2.0,
        S[6] + vels[5] * dt[6] - A * dt[6] ** 2 / 2.0 + J * dt[6] ** 3 / 6.0,
    ], default=total_length)
    acc = np.select(conds, [
        a_init + J * t,
        A + 0.0 * t,
        A - J * dt[2],
        0.0 * t,
        -J * dt[4],
        -A + 0.0 * t,
        -A + J * dt[6],
    ], default=0.0)
    return np.clip(s, 0.0, total_length), v, acc


def trajectory(poses, eta, kappa, max_vel, v0, a0, max_accel, max_jerk, dt, n_points, mode):
    """Sample the trajectory; returns a dict (``found`` False when infeasible)."""
    if mode not in PROFILES:
        raise ValueError(f"velocity_profile must be one of {PROFILES}")
    if not (max_vel > 0.0 and max_accel > 0.0 and max_jerk > 0.0):
        raise ValueError("max_vel, max_accel and max_jerk must be positive")
    if not (0.0 <= v0 <= max_vel):
        raise ValueError("initial_speed must lie in [0, max_vel]")
    if not (0.0 <= a0 <= max_accel):
        raise ValueError("initial_accel must lie in [0, max_accel]")
    if n_points is None:
        if not dt > 0.0:
            raise ValueError("dt must be positive")
    elif n_points < 2:
        raise ValueError("n_points must be at least 2")
    coeffs, seg_lengths = eta3_segments(poses, eta, kappa)
    total_length = float(sum(seg_lengths))
    out = {"found": False, "time": [], "path": [], "yaw": [], "v": [], "omega": [], "a": [],
           "s": [], "curvature": [], "total_time": 0.0, "total_length": total_length,
           "peak_speed": 0.0, "section_times": []}

    prof = velocity_profile(total_length, float(max_vel), float(v0), float(a0),
                            float(max_accel), float(max_jerk), mode)
    if isinstance(prof, str):
        out["reason"] = prof
        return out
    times, vels, lengths, peak = prof
    total_time = float(times.sum())
    if n_points is None:
        n_points = max(2, int(math.ceil(total_time / dt - 1e-9)) + 1)
    t = np.linspace(0.0, total_time, n_points)
    s, v, acc = _sample_profile(t, times, vels, lengths, v0, a0, max_accel, max_jerk,
                                total_length, mode)

    cum = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    n_seg = len(coeffs)
    seg = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, n_seg - 1)
    xy = np.empty((n_points, 2))
    d1 = np.empty((n_points, 2))
    d2 = np.empty((n_points, 2))
    for i, c in enumerate(coeffs):
        mask = seg == i
        if not np.any(mask):
            continue
        u = eta3_param_at_length(c, seg_lengths[i], s[mask] - cum[i])
        xy[mask], d1[mask], d2[mask] = (eta3_eval(c, u, k) for k in range(3))
    speed2 = d1[:, 0] ** 2 + d1[:, 1] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = (d2[:, 1] * d1[:, 0] - d2[:, 0] * d1[:, 1]) / speed2 ** 1.5
    curvature = np.where(speed2 > 1e-16, curvature, 0.0)

    out.update({
        "found": True, "reason": "ok",
        "time": t.tolist(), "path": xy.tolist(),
        "yaw": np.arctan2(d1[:, 1], d1[:, 0]).tolist(),
        "v": v.tolist(), "omega": (v * curvature).tolist(), "a": acc.tolist(),
        "s": s.tolist(), "curvature": curvature.tolist(),
        "total_time": total_time, "peak_speed": float(peak),
        "section_times": times.tolist(),
    })
    return out
