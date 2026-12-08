"""Quintic 3D trajectories and quadrotor trajectory following, from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``AerialNavigation/drone_3d_trajectory_following/TrajectoryGenerator.py``
- ``AerialNavigation/drone_3d_trajectory_following/drone_3d_trajectory_following.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The controller is upstream's: thrust from a PD law on altitude plus
acceleration feed-forward, roll/pitch torques proportional to the error from
the tilt that produces the desired horizontal acceleration, yaw torque
proportional to the yaw error. The simulation is upstream's too: torques
drive the Euler-angle rates directly (``rate += torque * dt / inertia``),
everything is integrated by semi-implicit Euler.

Upstream bugs (``formulas="upstream"`` reproduces both, the default fixes
them):

- desired pitch is ``(ax*cos(yaw) - ay*sin(yaw)) / g``; inverting the
  small-angle thrust direction gives ``+ ay*sin(yaw)``. Identical at
  ``yaw = 0`` (upstream's demo), wrong for any other desired yaw;
- the ZYX rotation matrix has ``cos(pitch)*cos(yaw)`` in its last entry
  instead of ``cos(pitch)*cos(roll)``, so the vertical thrust component
  ignores roll (and depends on yaw).

Other deviations: gains, mass, inertia and the waypoints are arguments.
Upstream defines x/y position and velocity gains but its controller never
uses them (horizontal motion is pure acceleration feed-forward); here they
are real arguments that default to zero, and so are attitude-rate damping
gains. With all three at zero the control law is upstream's.
"""

from __future__ import annotations

import math

import numpy as np


def vec3(values, name, positive=False):
    v = np.asarray(values, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be three finite numbers")
    if positive and np.any(v <= 0):
        raise ValueError(f"{name} must be > 0")
    return v


def check_formulas(formulas):
    if formulas not in ("corrected", "upstream"):
        raise ValueError('formulas must be "corrected" or "upstream"')
    return formulas == "upstream"


def check_positive(**values):
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be > 0")


def quintic_coefficients(start_pos, goal_pos, duration, start_vel, goal_vel, start_acc, goal_acc):
    """Upstream ``TrajectoryGenerator.solve``: a ``(3, 6)`` array, highest power first."""
    check_positive(duration=duration)
    t = float(duration)
    a = np.array([[0, 0, 0, 0, 0, 1],
                  [t ** 5, t ** 4, t ** 3, t ** 2, t, 1],
                  [0, 0, 0, 0, 1, 0],
                  [5 * t ** 4, 4 * t ** 3, 3 * t ** 2, 2 * t, 1, 0],
                  [0, 0, 0, 2, 0, 0],
                  [20 * t ** 3, 12 * t ** 2, 6 * t, 2, 0, 0]])
    rhs = np.array([vec3(start_pos, "start_pos"), vec3(goal_pos, "goal_pos"),
                    vec3(start_vel, "start_vel"), vec3(goal_vel, "goal_vel"),
                    vec3(start_acc, "start_acc"), vec3(goal_acc, "goal_acc")])
    return np.linalg.solve(a, rhs).T


def position(c, t):
    return c[0] * t ** 5 + c[1] * t ** 4 + c[2] * t ** 3 + c[3] * t ** 2 + c[4] * t + c[5]


def velocity(c, t):
    return 5 * c[0] * t ** 4 + 4 * c[1] * t ** 3 + 3 * c[2] * t ** 2 + 2 * c[3] * t + c[4]


def acceleration(c, t):
    return 20 * c[0] * t ** 3 + 12 * c[1] * t ** 2 + 6 * c[2] * t + 2 * c[3]


def evaluate(coeffs, t):
    """Position, velocity and acceleration ``(3,)`` vectors at time ``t``."""
    return (np.array([position(c, t) for c in coeffs]),
            np.array([velocity(c, t) for c in coeffs]),
            np.array([acceleration(c, t) for c in coeffs]))


def rotation_matrix(roll, pitch, yaw, upstream=False):
    """ZYX body→world rotation. ``upstream=True`` keeps upstream's last entry."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [[cy * cp, -sy * cr + cy * sp * sr, sy * sr + cy * sp * cr],
         [sy * cp, cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr],
         [-sp, cp * sr, cp * cy if upstream else cp * cr]])


def control(pos, vel, attitude, rates, des_pos, des_vel, des_acc, des_yaw, mass, gravity,
            kp_pos, kd_pos, kp_att, kd_att, upstream=False):
    """Returns ``(thrust, torques (3,), desired attitude (3,))``."""
    # Horizontal feedback is zero with upstream's (default) gains.
    ax = des_acc[0] + kp_pos[0] * (des_pos[0] - pos[0]) + kd_pos[0] * (des_vel[0] - vel[0])
    ay = des_acc[1] + kp_pos[1] * (des_pos[1] - pos[1]) + kd_pos[1] * (des_vel[1] - vel[1])
    thrust = mass * (gravity + des_acc[2] + kp_pos[2] * (des_pos[2] - pos[2])
                     + kd_pos[2] * (des_vel[2] - vel[2]))
    des_roll = (ax * math.sin(des_yaw) - ay * math.cos(des_yaw)) / gravity
    if upstream:
        des_pitch = (ax * math.cos(des_yaw) - ay * math.sin(des_yaw)) / gravity
    else:
        des_pitch = (ax * math.cos(des_yaw) + ay * math.sin(des_yaw)) / gravity
    desired = np.array([des_roll, des_pitch, des_yaw])
    torques = kp_att * (desired - attitude) - kd_att * rates
    return float(thrust), torques, desired


def simulate(waypoints, segment_time, dt, laps, mass, gravity, inertia, des_yaw,
             kp_pos, kd_pos, kp_att, kd_att, upstream=False):
    """Upstream ``quad_sim`` over a closed waypoint loop.

    Returns ``(times, positions, attitudes, references)`` with one row per step.
    """
    pts = np.asarray(waypoints, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise ValueError("waypoints must be at least two [x, y, z] points")
    check_positive(segment_time=segment_time, dt=dt, mass=mass, gravity=gravity)
    if int(laps) != laps or laps < 1:
        raise ValueError("laps must be an integer >= 1")
    zero = np.zeros(3)
    n = len(pts)
    coeffs = [quintic_coefficients(pts[i], pts[(i + 1) % n], segment_time, zero, zero, zero, zero)
              for i in range(n)]

    pos = pts[0].copy()
    vel = np.zeros(3)
    attitude = np.zeros(3)
    rates = np.zeros(3)
    weight = np.array([0.0, 0.0, mass * gravity])
    times, positions, attitudes, references = [], [], [], []
    for segment in range(int(laps) * n):
        c = coeffs[segment % n]
        t = 0.0
        while t <= segment_time:
            des_pos, des_vel, des_acc = evaluate(c, t)
            thrust, torques, _ = control(pos, vel, attitude, rates, des_pos, des_vel, des_acc,
                                         des_yaw, mass, gravity, kp_pos, kd_pos, kp_att, kd_att,
                                         upstream)
            rates = rates + torques * dt / inertia
            attitude = attitude + rates * dt
            rot = rotation_matrix(*attitude, upstream=upstream)
            acc = (rot @ np.array([0.0, 0.0, thrust]) - weight) / mass
            vel = vel + acc * dt
            pos = pos + vel * dt
            t += dt
            times.append((len(times) + 1) * dt)
            positions.append(pos.copy())
            attitudes.append(attitude.copy())
            references.append(des_pos)
    return times, positions, attitudes, references
