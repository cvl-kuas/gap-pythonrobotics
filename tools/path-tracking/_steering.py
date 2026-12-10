"""Single-step path-tracking control laws ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics):
- ``PathTracking/pure_pursuit/pure_pursuit.py``
- ``PathTracking/stanley_control/stanley_control.py``
- ``PathTracking/rear_wheel_feedback_control/rear_wheel_feedback_control.py``
- ``PathTracking/lqr_steer_control/lqr_steer_control.py``
- ``PathTracking/lqr_speed_steer_control/lqr_speed_steer_control.py``
- ``PathTracking/move_to_pose/move_to_pose.py``
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Every function is one control step: state and controller memory in, command
and new memory out. Deliberate deviations from upstream:

- pure pursuit: forward driving only (no ``is_reverse`` mode); the nearest
  point walk stops at the last path point instead of indexing past it.
- rear wheel feedback: upstream tracks a continuous scipy spline with a
  conjugate-gradient nearest-point search; here the path is the sampled
  polyline, the nearest point is found by a local index walk plus projection
  on the adjacent segments. The lateral error is the signed distance
  (upstream feeds the *squared* distance), and ``sin(th_e)/th_e`` takes its
  limit 1 at ``th_e == 0`` (upstream returns zero steer there).
- move to pose: the command is zeroed once inside the goal tolerance.
"""

from __future__ import annotations

import math

import numpy as np

from ._common import angle_mod


def proportional_accel(target_speed: float, v: float, gain: float) -> float:
    return gain * (target_speed - v)


def _clip(value: float, limit: float) -> float:
    return min(max(value, -limit), limit)


# --------------------------------------------------------------------------
# pure pursuit
# --------------------------------------------------------------------------

def pure_pursuit(state, cx, cy, last_target_index, nearest_index, *, lookahead_gain,
                 lookahead_distance, wheelbase, max_steer):
    """Returns ``(steer, target_index, nearest_index, lookahead)``."""
    x, y, yaw, v = state
    # Upstream measures from a point half a wheelbase behind (x, y).
    rear_x = x - (wheelbase / 2.0) * math.cos(yaw)
    rear_y = y - (wheelbase / 2.0) * math.sin(yaw)
    n = len(cx)

    def dist(i):
        return math.hypot(rear_x - cx[i], rear_y - cy[i])

    if nearest_index is None:
        ind = int(np.argmin(np.hypot(rear_x - cx, rear_y - cy)))
    else:
        ind = nearest_index
        d_this = dist(ind)
        while ind + 1 < n:
            d_next = dist(ind + 1)
            if d_this < d_next:
                break
            ind += 1
            d_this = d_next
    nearest = ind

    lookahead = lookahead_gain * v + lookahead_distance
    while lookahead > dist(ind):
        if ind + 1 >= n:
            break  # do not run past the goal
        ind += 1
    if last_target_index is not None and last_target_index >= ind:
        ind = last_target_index

    alpha = math.atan2(cy[ind] - rear_y, cx[ind] - rear_x) - yaw
    steer = math.atan2(2.0 * wheelbase * math.sin(alpha) / lookahead, 1.0)
    return _clip(steer, max_steer), ind, nearest, lookahead


# --------------------------------------------------------------------------
# Stanley
# --------------------------------------------------------------------------

def stanley(state, cx, cy, cyaw, last_target_index, *, gain, wheelbase, max_steer):
    """Returns ``(steer, target_index, front_axle_error, heading_error)``."""
    x, y, yaw, v = state
    fx = x + wheelbase * math.cos(yaw)
    fy = y + wheelbase * math.sin(yaw)
    dx, dy = fx - cx, fy - cy
    ind = int(np.argmin(np.hypot(dx, dy)))
    # Signed cross-track error: positive when the path is to the left.
    error = float(dx[ind]) * -math.cos(yaw + math.pi / 2.0) \
        + float(dy[ind]) * -math.sin(yaw + math.pi / 2.0)
    if last_target_index is not None and last_target_index >= ind:
        ind = last_target_index
    theta_e = angle_mod(float(cyaw[ind]) - yaw)
    theta_d = math.atan2(gain * error, v)
    return _clip(theta_e + theta_d, max_steer), ind, error, theta_e


# --------------------------------------------------------------------------
# rear wheel feedback
# --------------------------------------------------------------------------

def _signed_error(ref_yaw, ref_x, ref_y, x, y, distance):
    angle = angle_mod(ref_yaw - math.atan2(ref_y - y, ref_x - x))
    return -distance if angle < 0 else distance


def _project(cx, cy, cyaw, ck, i, x, y):
    """Closest point on segment ``i → i+1``: ``(dist, px, py, yaw, curvature)``."""
    ax, ay = float(cx[i]), float(cy[i])
    dx, dy = float(cx[i + 1]) - ax, float(cy[i + 1]) - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0.0 else min(max(((x - ax) * dx + (y - ay) * dy) / seg2, 0.0), 1.0)
    px, py = ax + t * dx, ay + t * dy
    yaw = float(cyaw[i]) + t * angle_mod(float(cyaw[i + 1]) - float(cyaw[i]))
    k = float(ck[i]) + t * (float(ck[i + 1]) - float(ck[i]))
    return math.hypot(px - x, py - y), px, py, yaw, k


def rear_wheel_feedback(state, cx, cy, cyaw, ck, last_target_index, *, heading_gain,
                        lateral_gain, wheelbase, max_steer):
    """Returns ``(steer, target_index, lateral_error, heading_error)``."""
    x, y, yaw, v = state
    n = len(cx)
    d2 = (cx - x) ** 2 + (cy - y) ** 2
    if last_target_index is None:
        ind = int(np.argmin(d2))
    else:  # local search keeps the right branch where the path crosses itself
        ind = last_target_index
        while ind + 1 < n and d2[ind + 1] <= d2[ind]:
            ind += 1
        while ind > 0 and d2[ind - 1] < d2[ind]:
            ind -= 1
    candidates = [_project(cx, cy, cyaw, ck, i, x, y) for i in (ind - 1, ind) if 0 <= i < n - 1]
    distance, px, py, yaw_ref, k = min(candidates, key=lambda c: c[0])
    e = _signed_error(yaw_ref, px, py, x, y, distance)

    th_e = angle_mod(yaw - yaw_ref)
    sinc = math.sin(th_e) / th_e if th_e != 0.0 else 1.0
    denom = 1.0 - k * e
    if abs(denom) < 1e-9:  # on the path's centre of curvature
        denom = 1e-9
    omega = v * k * math.cos(th_e) / denom \
        - heading_gain * abs(v) * th_e - lateral_gain * v * sinc * e
    if omega == 0.0 or v == 0.0:
        return 0.0, ind, e, th_e
    steer = math.atan2(wheelbase * omega / v, 1.0)
    return _clip(steer, max_steer), ind, e, th_e


# --------------------------------------------------------------------------
# LQR
# --------------------------------------------------------------------------

def _solve_dare(A, B, Q, R):
    """Upstream's fixed-point DARE iteration (150 iterations, tolerance 0.01)."""
    X = Q
    Xn = Q
    for _ in range(150):
        Xn = A.T @ X @ A - A.T @ X @ B @ np.linalg.inv(R + B.T @ X @ B) @ B.T @ X @ A + Q
        if np.abs(Xn - X).max() < 0.01:
            break
        X = Xn
    return Xn


def _dlqr_gain(A, B, Q, R):
    X = _solve_dare(A, B, Q, R)
    return np.linalg.inv(B.T @ X @ B + R) @ (B.T @ X @ A)


def nearest_index(state, cx, cy, cyaw):
    """Globally nearest path point and the signed distance to it."""
    x, y = state[0], state[1]
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    ind = int(np.argmin(d2))
    distance = math.sqrt(float(d2[ind]))
    return ind, _signed_error(float(cyaw[ind]), float(cx[ind]), float(cy[ind]), x, y, distance)


def _weights(diag, n, name):
    if diag is None:
        return np.eye(n)
    arr = np.asarray(diag, dtype=float).ravel()
    if arr.size != n or np.any(arr < 0):
        raise ValueError(f"{name} must be {n} non-negative numbers")
    return np.diag(arr)


LQR_FEEDBACK = ("saturate", "upstream")


def _lqr_feedback(angle, mode):
    """Feedback steering angle before the steering limit is applied.

    Upstream wraps it to [-pi, pi) (``pi_2_pi``). The LQR output is a steering
    command, not a heading, so a large error (several metres off the path)
    wraps to the opposite sign and steers the vehicle away. ``"saturate"``
    leaves it alone and lets the steering limit clip it.
    """
    if mode not in LQR_FEEDBACK:
        raise ValueError(f"feedback must be one of {LQR_FEEDBACK}, got {mode!r}")
    return angle_mod(angle) if mode == "upstream" else angle


def lqr_steer(state, cx, cy, cyaw, ck, prev_error, prev_heading_error, *, dt, wheelbase,
              max_steer, q_diag=None, r_diag=None, feedback_mode="saturate"):
    """Returns ``(steer, target_index, lateral_error, heading_error)``."""
    Q, R = _weights(q_diag, 4, "q_diag"), _weights(r_diag, 1, "r_diag")
    ind, e = nearest_index(state, cx, cy, cyaw)
    v = state[3]
    th_e = angle_mod(state[2] - float(cyaw[ind]))

    A = np.zeros((4, 4))
    A[0, 0] = 1.0
    A[0, 1] = dt
    A[1, 2] = v
    A[2, 2] = 1.0
    A[2, 3] = dt
    B = np.zeros((4, 1))
    B[3, 0] = v / wheelbase
    K = _dlqr_gain(A, B, Q, R)

    err = np.array([[e], [(e - prev_error) / dt], [th_e], [(th_e - prev_heading_error) / dt]])
    feedforward = math.atan2(wheelbase * float(ck[ind]), 1.0)
    feedback = _lqr_feedback(float((-K @ err)[0, 0]), feedback_mode)
    return _clip(feedforward + feedback, max_steer), ind, e, th_e


def lqr_speed_steer(state, cx, cy, cyaw, ck, speed_profile, prev_error, prev_heading_error, *,
                    dt, wheelbase, max_steer, q_diag=None, r_diag=None,
                    feedback_mode="saturate"):
    """Returns ``(steer, accel, target_index, lateral_error, heading_error)``."""
    Q, R = _weights(q_diag, 5, "q_diag"), _weights(r_diag, 2, "r_diag")
    ind, e = nearest_index(state, cx, cy, cyaw)
    v = state[3]
    th_e = angle_mod(state[2] - float(cyaw[ind]))

    A = np.zeros((5, 5))
    A[0, 0] = 1.0
    A[0, 1] = dt
    A[1, 2] = v
    A[2, 2] = 1.0
    A[2, 3] = dt
    A[4, 4] = 1.0
    B = np.zeros((5, 2))
    B[3, 0] = v / wheelbase
    B[4, 1] = dt
    K = _dlqr_gain(A, B, Q, R)

    err = np.array([[e], [(e - prev_error) / dt], [th_e], [(th_e - prev_heading_error) / dt],
                    [v - float(speed_profile[ind])]])
    u = -K @ err
    feedforward = math.atan2(wheelbase * float(ck[ind]), 1.0)
    feedback = _lqr_feedback(float(u[0, 0]), feedback_mode)
    return _clip(feedforward + feedback, max_steer), float(u[1, 0]), ind, e, th_e


# --------------------------------------------------------------------------
# move to pose (unicycle)
# --------------------------------------------------------------------------

def move_to_pose(pose, goal, *, kp_rho, kp_alpha, kp_beta, max_linear_speed,
                 max_angular_speed, goal_tolerance):
    """Returns ``(v, omega, distance, at_goal)``."""
    x_diff, y_diff = goal[0] - pose[0], goal[1] - pose[1]
    theta, theta_goal = pose[2], goal[2]
    rho = math.hypot(x_diff, y_diff)
    if rho <= goal_tolerance:
        return 0.0, 0.0, rho, True
    v = kp_rho * rho
    alpha = angle_mod(math.atan2(y_diff, x_diff) - theta)
    beta = angle_mod(theta_goal - theta - alpha)
    if alpha > math.pi / 2 or alpha < -math.pi / 2:
        # The goal is behind: drive backwards, keeping alpha in [-pi/2, pi/2].
        alpha = angle_mod(math.atan2(-y_diff, -x_diff) - theta)
        beta = angle_mod(theta_goal - theta - alpha)
        v = -v
    omega = kp_alpha * alpha - kp_beta * beta
    return _clip(v, max_linear_speed), _clip(omega, max_angular_speed), rho, False
