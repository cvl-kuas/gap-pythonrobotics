"""Closed-loop feasibility check of a path: pure pursuit on a car model.

Ported from PythonRobotics (https://github.com/AtsushiSakai/PythonRobotics):

- ``PathPlanning/ClosedLoopRRTStar/closed_loop_rrt_star_car.py``
  (``check_tracking_path_is_feasible``, ``search_best_feasible_path``)
- ``PathPlanning/ClosedLoopRRTStar/pure_pursuit.py``
- ``PathPlanning/ClosedLoopRRTStar/unicycle_model.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

A candidate path is extended past its end, given a speed profile that stops
at every change of driving direction, and tracked by a pure-pursuit steering
law with proportional speed control on a kinematic car. The roll-out is
feasible when it reaches the goal, ends with roughly the goal heading, does
not travel much further than the path and hits nothing.

Deliberate deviations from upstream:

- Upstream bug, fixed: ``closed_loop_prediction`` always starts the car at
  the origin with zero heading, whatever the path's start pose (upstream's
  demo starts there). The roll-out starts at the path's first pose.
- Upstream bug, kept selectable (``wrap_yaw=False``): the driving direction
  ``abs(move_direction - yaw) >= pi / 2`` and the final heading error are
  taken without wrapping the angle difference, so a forward stretch heading
  near ``±pi`` can be taken for reversing. ``wrap_yaw=True`` wraps both.
- The state that satisfied the goal test is recorded (upstream drops it and
  appends the goal pose itself, an unsimulated and unchecked hop of up to
  ``GOAL_DIS``), so the roll-out ends within ``GOAL_DIS`` of the goal and all
  returned series have the same length.
- The roll-out is collision-checked along its segments and against the
  bounds (upstream: its points only, no bounds).
- Model constants are arguments instead of module globals; no module state.
"""

from __future__ import annotations

import math

import numpy as np

from ._collision import polyline_free

KP = 2.0  # speed proportional gain [1/s]
MAX_TIME = 100.0  # maximum simulated time [s]
GOAL_DIS = 0.5  # the roll-out stops this close to the goal [m]
STOP_SPEED = 0.5  # [m/s]
MAX_DIS = 0.5  # cross-track error at which the target speed has dropped to 20 % [m]
YAW_TH = math.radians(3.0)  # heading tolerance of a goal node [rad]
XY_TH = 0.5  # position tolerance of a goal node [m]
INVALID_TRAVEL_RATIO = 5.0  # roll-out travel / path length above which it is rejected


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _is_back(move_direction: float, yaw: float, wrap_yaw: bool) -> bool:
    d = move_direction - yaw
    return abs(_wrap(d) if wrap_yaw else d) >= math.pi / 2.0


def extend_path(cx, cy, cyaw, lookahead: float, wrap_yaw: bool):
    """Upstream ``extend_path``: prolong the course by ``lookahead`` along
    its final heading so the look-ahead point exists at the goal."""
    dl = 0.1
    n = int(lookahead / dl) + 1
    back = _is_back(math.atan2(cy[-1] - cy[-3], cx[-1] - cx[-3]), cyaw[-1], wrap_yaw)
    step = -dl if back else dl
    k = np.arange(1, n + 1) * step
    cx = np.concatenate([cx, cx[-1] + k * math.cos(cyaw[-1])])
    cy = np.concatenate([cy, cy[-1] + k * math.sin(cyaw[-1])])
    return cx, cy, np.concatenate([cyaw, np.full(n, cyaw[-1])])


def speed_profile(cx, cy, cyaw, target_speed: float, wrap_yaw: bool) -> list[float]:
    """Upstream ``set_stop_point``: signed target speed per course point,
    zero where the driving direction flips."""
    profile = [target_speed] * len(cx)
    forward = True
    is_back = False
    for i in range(len(cx) - 1):
        dx = cx[i + 1] - cx[i]
        dy = cy[i + 1] - cy[i]
        is_back = _is_back(math.atan2(dy, dx), cyaw[i], wrap_yaw)
        if dx == 0.0 and dy == 0.0:
            continue
        profile[i] = -target_speed if is_back else target_speed
        if is_back and forward:
            profile[i] = 0.0
            forward = False
        elif not is_back and not forward:
            profile[i] = 0.0
            forward = True
    profile[0] = 0.0
    profile[-1] = -STOP_SPEED if is_back else STOP_SPEED
    return profile


def _target_index(x, y, cx, cy, seg, lookahead):
    d = np.hypot(x - cx, y - cy)
    ind = int(np.argmin(d))
    mindis = float(d[ind])
    length = 0.0
    while lookahead > length and ind + 1 < len(cx):
        length += seg[ind]
        ind += 1
    return ind, mindis


def rollout(cx, cy, cyaw, profile, start, goal, *, wheelbase, max_steer, max_accel, lookahead,
            dt):
    """Upstream ``closed_loop_prediction`` from ``start`` ``[x, y, yaw]``.

    Returns ``(t, x, y, yaw, v, a, d, reached)`` lists.
    """
    seg = np.hypot(np.diff(cx), np.diff(cy))
    sx, sy, syaw, sv = float(start[0]), float(start[1]), float(start[2]), 0.0
    time = 0.0
    x, y, yaw, v, t, a, d = [sx], [sy], [syaw], [sv], [0.0], [0.0], [0.0]
    target, _ = _target_index(sx, sy, cx, cy, seg, lookahead)
    reached = False
    last = len(cx) - 1
    while time <= MAX_TIME:
        # pure_pursuit_control
        ind, dis = _target_index(sx, sy, cx, cy, seg, lookahead)
        if target >= ind:
            ind = target
        ind = min(ind, last)
        alpha = math.atan2(cy[ind] - sy, cx[ind] - sx) - syaw
        if sv <= 0.0:  # reversing
            alpha = math.pi - alpha
        di = math.atan2(2.0 * wheelbase * math.sin(alpha) / lookahead, 1.0)
        di = max(-max_steer, min(max_steer, di))
        target = ind

        speed = profile[target] * (MAX_DIS - min(dis, MAX_DIS - 0.1)) / MAX_DIS
        ai = max(-max_accel, min(max_accel, KP * (speed - sv)))

        # unicycle_model.update
        sx, sy, syaw, sv = (sx + sv * math.cos(syaw) * dt, sy + sv * math.sin(syaw) * dt,
                            _wrap(syaw + sv / wheelbase * math.tan(di) * dt), sv + ai * dt)

        if abs(sv) <= STOP_SPEED and target <= len(cx) - 2:
            target += 1
        time += dt
        reached = math.hypot(sx - goal[0], sy - goal[1]) <= GOAL_DIS
        x.append(sx)
        y.append(sy)
        yaw.append(syaw)
        v.append(sv)
        t.append(time)
        a.append(ai)
        d.append(di)
        if reached:
            break
    return t, x, y, yaw, v, a, d, reached


def track(course, start, goal, centres, radii, bounds, *, target_speed, wheelbase, max_steer,
          max_accel, lookahead, dt, wrap_yaw):
    """Upstream ``check_tracking_path_is_feasible`` for one course
    ``(xy, yaw)``. Returns ``(feasible, series dict, reason)``."""
    xy, cyaw = course
    cx, cy = np.asarray(xy[:, 0], dtype=float), np.asarray(xy[:, 1], dtype=float)
    cx, cy, cyaw = extend_path(cx, cy, np.asarray(cyaw, dtype=float), lookahead, wrap_yaw)
    profile = speed_profile(cx, cy, cyaw, target_speed, wrap_yaw)
    t, x, y, yaw, v, a, d, reached = rollout(
        cx, cy, cyaw, profile, start, goal, wheelbase=wheelbase, max_steer=max_steer,
        max_accel=max_accel, lookahead=lookahead, dt=dt)
    series = {"x": x, "y": y, "yaw": yaw, "v": v, "t": t, "a": a, "d": d}
    if not reached:
        return False, series, "tracking did not reach the goal"
    err = yaw[-1] - goal[2]
    if abs(_wrap(err) if wrap_yaw else err) >= YAW_TH * 10.0:
        return False, series, "tracking ends with the wrong heading"
    travel = dt * float(np.sum(np.abs(v)))
    origin_travel = float(np.sum(np.hypot(np.diff(cx), np.diff(cy))))
    if travel / origin_travel >= INVALID_TRAVEL_RATIO:
        return False, series, "tracking travels much further than the path"
    if not polyline_free(np.column_stack([x, y]), centres, radii, bounds):
        return False, series, "tracking collides or leaves the bounds"
    return True, series, "ok"
