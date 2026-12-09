"""Quintic 3D trajectories and quadrotor trajectory following, from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``AerialNavigation/drone_3d_trajectory_following/TrajectoryGenerator.py``
- ``AerialNavigation/drone_3d_trajectory_following/drone_3d_trajectory_following.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The controller is upstream's cascade: thrust from a PD law on altitude plus
acceleration feed-forward, roll/pitch torques proportional to the error from
the tilt that produces the desired horizontal acceleration, yaw torque
proportional to the yaw error. The simulation is upstream's too: torques
drive the Euler-angle rates directly (``rate += torque * dt / inertia``),
everything is integrated by semi-implicit Euler (attitude first, then the
translation with the new attitude).

Upstream defects (``formulas="upstream"`` reproduces all of them, the
default fixes them):

- the ZYX rotation matrix has ``cos(pitch)*cos(yaw)`` in its last entry
  instead of ``cos(pitch)*cos(roll)``, so the vertical thrust component
  ignores roll (and depends on yaw);
- the thrust ``m*(g + az)`` is the *vertical* force wanted, but it is applied
  along the tilted body axis, of which only ``cos(roll)*cos(pitch)`` is
  vertical: the vehicle sinks whenever it tilts (0.26 m on the demo loop
  once the matrix is right). The default divides by that cosine, and the
  simulator evaluates it at the attitude the thrust is applied along, which
  makes the altitude loop independent of the tilt;
- desired roll/pitch are the small-angle ``a/g`` and the pitch is
  ``(ax*cos(yaw) - ay*sin(yaw)) / g`` where inverting the thrust direction
  gives ``+ ay*sin(yaw)`` (identical at ``yaw = 0``, upstream's demo, wrong
  for any other heading). The default inverts the ZYX thrust direction
  exactly: ``pitch = atan(bx / az)``, ``roll = atan(-by*cos(pitch) / az)``
  with ``(bx, by)`` the horizontal acceleration in the heading frame and
  ``az`` the vertical specific force;
- upstream defines x/y position and velocity gains but never uses them
  (horizontal motion is pure acceleration feed-forward) and has no attitude
  damping, so x/y drift and the attitude rings for ever. Gains left at
  ``None`` resolve to ``DEFAULT_GAINS[formulas]``: feedback on by default,
  upstream's zeros in upstream mode.

- each segment is sampled ``while t <= T`` with ``t += dt``: one step more
  than ``T / dt`` (the reference waits a step at every waypoint and a lap
  takes ``dt`` per segment longer than asked), or not, depending on
  floating-point accumulation. The default takes ``ceil(T / dt)`` steps at
  ``t = k*dt``.

Other deviations: gains, mass, inertia, the waypoints and the initial
attitude are arguments.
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


#: Gains used when an argument is left at ``None``: (kp_pos, kd_pos, kp_att, kd_att).
#: "upstream" is what PythonRobotics' loop really applies. "corrected" closes
#: the x/y loop (natural frequency 2 rad/s, critically damped) and damps the
#: attitude loop (ratio 0.7 for kp = 25 and unit inertia).
DEFAULT_GAINS = {
    "corrected": ((4.0, 4.0, 1.0), (4.0, 4.0, 1.0), (25.0, 25.0, 25.0), (7.0, 7.0, 7.0)),
    "upstream": ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (25.0, 25.0, 25.0), (0.0, 0.0, 0.0)),
}
#: Tilt compensation never divides the thrust by less than this (60 deg of
#: tilt): beyond it the vehicle gives up altitude instead of thrust authority.
MIN_TILT_COSINE = 0.5
#: The desired tilt is computed for at least this fraction of ``gravity`` of
#: vertical specific force, so a commanded free fall does not flip the vehicle.
MIN_VERTICAL_FRACTION = 0.1


def resolve_gains(formulas, position_gains, velocity_gains, attitude_gains, attitude_rate_gains):
    """The four gain vectors, ``None`` replaced by the default of the ``formulas`` mode."""
    check_formulas(formulas)
    names = ("position_gains", "velocity_gains", "attitude_gains", "attitude_rate_gains")
    given = (position_gains, velocity_gains, attitude_gains, attitude_rate_gains)
    return tuple(vec3(default if value is None else value, name)
                 for name, value, default in zip(names, given, DEFAULT_GAINS[formulas],
                                                 strict=True))


def control(pos, vel, attitude, rates, des_pos, des_vel, des_acc, des_yaw, mass, gravity,
            kp_pos, kd_pos, kp_att, kd_att, upstream=False):
    """Returns ``(thrust, torques (3,), desired attitude (3,))``."""
    # Commanded world-frame acceleration; x/y feedback is zero with upstream's gains.
    ax = des_acc[0] + kp_pos[0] * (des_pos[0] - pos[0]) + kd_pos[0] * (des_vel[0] - vel[0])
    ay = des_acc[1] + kp_pos[1] * (des_pos[1] - pos[1]) + kd_pos[1] * (des_vel[1] - vel[1])
    # Vertical specific force: gravity + feed-forward + altitude PD.
    az = (gravity + des_acc[2] + kp_pos[2] * (des_pos[2] - pos[2])
          + kd_pos[2] * (des_vel[2] - vel[2]))
    cy, sy = math.cos(des_yaw), math.sin(des_yaw)
    if upstream:
        thrust = mass * az
        des_roll = (ax * sy - ay * cy) / gravity
        des_pitch = (ax * cy - ay * sy) / gravity
    else:
        # Only cos(roll)*cos(pitch) of the body-axis thrust is vertical.
        thrust = mass * az / max(math.cos(attitude[0]) * math.cos(attitude[1]), MIN_TILT_COSINE)
        # Exact inverse of the ZYX thrust direction (s_p*c_r, -s_r, c_p*c_r) in the
        # heading frame, for a vertical component az.
        bx, by = ax * cy + ay * sy, -ax * sy + ay * cy
        vertical = max(az, MIN_VERTICAL_FRACTION * gravity)
        des_pitch = math.atan2(bx, vertical)
        des_roll = math.atan2(-by * math.cos(des_pitch), vertical)
    desired = np.array([des_roll, des_pitch, des_yaw])
    torques = kp_att * (desired - attitude) - kd_att * rates
    return float(thrust), torques, desired


def simulate(waypoints, segment_time, dt, laps, mass, gravity, inertia, des_yaw,
             kp_pos, kd_pos, kp_att, kd_att, upstream=False, initial_attitude=(0.0, 0.0, 0.0)):
    """Upstream ``quad_sim`` over a closed waypoint loop.

    Returns ``(times, positions, attitudes, references)`` with one row per
    step; ``references[k]`` is the desired position the controller used in
    step ``k``, i.e. at the *start* of the step ``positions[k]`` ends.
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
    attitude = vec3(initial_attitude, "initial_attitude").copy()
    rates = np.zeros(3)
    weight = np.array([0.0, 0.0, mass * gravity])
    times, positions, attitudes, references = [], [], [], []
    # Upstream samples t = 0, dt, ... while t <= segment_time, with t accumulated in floating
    # point: one step past the segment (51 for 5 s at 0.1 s), or not, depending on rounding.
    steps = max(1, math.ceil(segment_time / dt - 1e-9))
    for segment in range(int(laps) * n):
        c = coeffs[segment % n]
        t, k = 0.0, 0
        while (t <= segment_time) if upstream else (k < steps):
            des_pos, des_vel, des_acc = evaluate(c, t)
            thrust, torques, _ = control(pos, vel, attitude, rates, des_pos, des_vel, des_acc,
                                         des_yaw, mass, gravity, kp_pos, kd_pos, kp_att, kd_att,
                                         upstream)
            rates = rates + torques * dt / inertia
            attitude = attitude + rates * dt
            if not upstream:
                # The thrust acts along the attitude just reached: compensate for that
                # tilt, not for the one a step earlier (an O(dt) altitude error otherwise).
                thrust = control(pos, vel, attitude, rates, des_pos, des_vel, des_acc, des_yaw,
                                 mass, gravity, kp_pos, kd_pos, kp_att, kd_att)[0]
            rot = rotation_matrix(*attitude, upstream=upstream)
            acc = (rot @ np.array([0.0, 0.0, thrust]) - weight) / mass
            vel = vel + acc * dt
            pos = pos + vel * dt
            k += 1
            t = t + dt if upstream else k * dt
            times.append((len(times) + 1) * dt)
            positions.append(pos.copy())
            attitudes.append(attitude.copy())
            references.append(des_pos)
    return times, positions, attitudes, references
