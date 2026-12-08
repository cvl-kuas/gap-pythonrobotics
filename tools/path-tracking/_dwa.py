"""Dynamic Window Approach step ported from PythonRobotics.

Source: ``PathPlanning/DynamicWindowApproach/dynamic_window_approach.py``
(https://github.com/AtsushiSakai/PythonRobotics).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same sampling, motion model, costs and tie-breaking as upstream; all sampled
trajectories are rolled out at once with numpy instead of in nested Python
loops. Deviations: when every sample collides upstream silently returns the
last sample, here that is a clean failure with a zero command; an empty
obstacle list is allowed (zero obstacle cost).
"""

from __future__ import annotations

import math

import numpy as np


def dwa_step(state, goal, obstacles, *, max_speed, min_speed, max_yaw_rate, max_accel,
             max_delta_yaw_rate, v_resolution, yaw_rate_resolution, dt, predict_time,
             to_goal_cost_gain, speed_cost_gain, obstacle_cost_gain, robot_stuck_flag_cons,
             robot_type, robot_radius, robot_width, robot_length):
    """Returns ``(found, v, omega, trajectory, cost, reason)``."""
    if robot_type not in ("circle", "rectangle"):
        raise ValueError('robot_type must be "circle" or "rectangle"')
    if min(v_resolution, yaw_rate_resolution, dt, predict_time) <= 0:
        raise ValueError("resolutions, dt and predict_time must be > 0")
    if max_speed < min_speed or max_yaw_rate < 0 or max_accel < 0 or max_delta_yaw_rate < 0:
        raise ValueError("inconsistent speed / acceleration limits")
    ob = np.asarray(obstacles, dtype=float).reshape(-1, 2)
    x0, y0, yaw0, v0, w0 = state

    # Dynamic window: robot limits ∩ what is reachable within one dt.
    window = (max(min_speed, v0 - max_accel * dt), min(max_speed, v0 + max_accel * dt),
              max(-max_yaw_rate, w0 - max_delta_yaw_rate * dt),
              min(max_yaw_rate, w0 + max_delta_yaw_rate * dt))
    vs = np.arange(window[0], window[1], v_resolution)
    ws = np.arange(window[2], window[3], yaw_rate_resolution)
    if len(vs) == 0 or len(ws) == 0:
        return False, 0.0, 0.0, [], math.inf, \
            "empty dynamic window: the current velocity is outside the robot limits"
    v = np.repeat(vs, len(ws))  # v is the outer loop upstream
    w = np.tile(ws, len(vs))

    steps, time = 0, 0.0
    while time <= predict_time:  # upstream's float accumulation, kept verbatim
        time += dt
        steps += 1

    n = len(v)
    yaw = np.cumsum(np.hstack([np.full((n, 1), yaw0), np.tile((w * dt)[:, None], steps)]), axis=1)
    x = np.cumsum(np.hstack([np.full((n, 1), x0), v[:, None] * np.cos(yaw[:, 1:]) * dt]), axis=1)
    y = np.cumsum(np.hstack([np.full((n, 1), y0), v[:, None] * np.sin(yaw[:, 1:]) * dt]), axis=1)

    error_angle = np.arctan2(goal[1] - y[:, -1], goal[0] - x[:, -1]) - yaw[:, -1]
    to_goal = np.abs(np.arctan2(np.sin(error_angle), np.cos(error_angle)))
    cost = to_goal_cost_gain * to_goal + speed_cost_gain * (max_speed - v)

    if len(ob):
        dx = ob[:, 0][None, None, :] - x[:, :, None]
        dy = ob[:, 1][None, None, :] - y[:, :, None]
        r = np.hypot(dx, dy)
        if robot_type == "rectangle":
            c, s = np.cos(yaw)[:, :, None], np.sin(yaw)[:, :, None]
            local_x = dx * c + dy * s
            local_y = -dx * s + dy * c
            hit = (np.abs(local_x) <= robot_length / 2) & (np.abs(local_y) <= robot_width / 2)
        else:
            hit = r <= robot_radius
        collides = hit.any(axis=(1, 2))
        with np.errstate(divide="ignore"):
            ob_cost = np.where(collides, np.inf, 1.0 / r.min(axis=(1, 2)))
        cost = cost + obstacle_cost_gain * ob_cost

    if not np.isfinite(cost).any():
        return False, 0.0, 0.0, [], math.inf, "every sampled trajectory collides with an obstacle"

    best = n - 1 - int(np.argmin(cost[::-1]))  # upstream keeps the last of equal minima
    best_v, best_w = float(v[best]), float(w[best])
    rows = np.column_stack([x[best], y[best], yaw[best],
                            np.full(steps + 1, best_v), np.full(steps + 1, best_w)])
    rows[0, 3:] = (v0, w0)
    if abs(best_v) < robot_stuck_flag_cons and abs(v0) < robot_stuck_flag_cons:
        # Do not sit still in front of an obstacle: turn in place instead.
        best_w = -max_delta_yaw_rate
    return True, best_v, best_w, rows.tolist(), float(cost[best]), "ok"
