"""Closed-loop rollout of the steering controllers on a kinematic bicycle.

Ported from the simulation loops (``main`` / ``closed_loop_prediction`` /
``do_simulation`` / ``simulate``) of the PythonRobotics demos
``PathTracking/{pure_pursuit, stanley_control, rear_wheel_feedback_control,
lqr_steer_control, lqr_speed_steer_control}``
(https://github.com/AtsushiSakai/PythonRobotics).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Each controller keeps its demo's loop: pure pursuit and Stanley stop when the
target index reaches the last path point; the others stop within
``goal_tolerance`` of the goal. The LQR controllers follow the demos' speed
profiles. Deviations: the state at which the goal is detected is appended to
the trajectory (upstream drops it), and the rear-wheel demo's
direction-switching speed logic is not ported (constant target speed).
"""

from __future__ import annotations

import math

import numpy as np

from . import _steering
from ._common import (
    bicycle_step,
    cross_track_errors,
    slowdown_speed_profile,
    switchback_speed_profile,
)

CONTROLLERS = ("pure_pursuit", "stanley", "rear_wheel_feedback", "lqr_steer", "lqr_speed_steer")


def simulate(controller, cx, cy, cyaw, ck, state, *, target_speed, dt, max_time, wheelbase,
             max_steer, goal, goal_tolerance, speed_gain, lqr_feedback="saturate"):
    """Returns ``(trajectory, times, reached_goal)``."""
    last = len(cx) - 1
    time = 0.0
    trajectory, times = [list(state)], [0.0]
    reached = False

    def advance(accel, steer):
        nonlocal state, time
        state = bicycle_step(state, accel, steer, dt, wheelbase, max_steer)
        time += dt
        trajectory.append(state)
        times.append(time)

    if controller == "pure_pursuit":
        gains = dict(lookahead_gain=0.1, lookahead_distance=2.0, wheelbase=wheelbase,
                     max_steer=max_steer)
        _, target, nearest, _ = _steering.pure_pursuit(state, cx, cy, None, None, **gains)
        while max_time >= time and last > target:
            accel = _steering.proportional_accel(target_speed, state[3], speed_gain)
            steer, target, nearest, _ = _steering.pure_pursuit(state, cx, cy, target, nearest,
                                                               **gains)
            advance(accel, steer)
        reached = target >= last
    elif controller == "stanley":
        gains = dict(gain=0.5, wheelbase=wheelbase, max_steer=max_steer)
        _, target, _, _ = _steering.stanley(state, cx, cy, cyaw, None, **gains)
        while max_time >= time and last > target:
            accel = _steering.proportional_accel(target_speed, state[3], speed_gain)
            steer, target, _, _ = _steering.stanley(state, cx, cy, cyaw, target, **gains)
            advance(accel, steer)
        reached = target >= last
    else:
        if controller == "lqr_steer":
            profile = switchback_speed_profile(cyaw, target_speed)
        elif controller == "lqr_speed_steer":
            profile = slowdown_speed_profile(cyaw, target_speed)
        target, e, th_e = None, 0.0, 0.0
        while max_time >= time:
            if controller == "rear_wheel_feedback":
                steer, target, e, th_e = _steering.rear_wheel_feedback(
                    state, cx, cy, cyaw, ck, target, heading_gain=1.0, lateral_gain=0.5,
                    wheelbase=wheelbase, max_steer=max_steer)
                accel = _steering.proportional_accel(target_speed, state[3], speed_gain)
            elif controller == "lqr_steer":
                steer, target, e, th_e = _steering.lqr_steer(
                    state, cx, cy, cyaw, ck, e, th_e, dt=dt, wheelbase=wheelbase,
                    max_steer=max_steer, feedback_mode=lqr_feedback)
                accel = _steering.proportional_accel(profile[target], state[3], speed_gain)
            else:
                steer, accel, target, e, th_e = _steering.lqr_speed_steer(
                    state, cx, cy, cyaw, ck, profile, e, th_e, dt=dt, wheelbase=wheelbase,
                    max_steer=max_steer, feedback_mode=lqr_feedback)
            advance(accel, steer)
            if math.hypot(state[0] - goal[0], state[1] - goal[1]) <= goal_tolerance:
                reached = True
                break
    return trajectory, times, reached


def error_stats(trajectory, cx, cy) -> tuple[float, float]:
    """``(max, rms)`` distance [m] of the trajectory from the path polyline."""
    errors = cross_track_errors([(s[0], s[1]) for s in trajectory], cx, cy)
    return float(errors.max()), float(np.sqrt(np.mean(errors ** 2)))
