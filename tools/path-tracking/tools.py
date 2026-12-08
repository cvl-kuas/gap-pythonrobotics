"""path-tracking tool bundle — path-following controllers from PythonRobotics.

Thin typed ``@tool`` wrappers. The single-step control laws live in
``_steering.py``, the DWA step in ``_dwa.py``, the linearised MPC in
``_mpc.py`` (cvxpy, imported lazily) and the closed-loop rollout in
``_simulate.py``. CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _dwa, _mpc, _simulate, _steering
from ._common import as_index, as_path, as_state, check_positive

_TAGS = ("control", "navigation", "cpu")


class PurePursuitCommand(TypedDict):
    steer: float  # steering angle [rad], clipped to ±max_steer
    accel: float  # acceleration [m/s^2] from the proportional speed loop
    target_index: int  # look-ahead path index; pass back as last_target_index
    nearest_index: int  # nearest path index; pass back as nearest_index
    lookahead: float  # look-ahead distance used [m]
    target_point: list[float]  # [x, y] of the look-ahead point [m]


class SteerCommand(TypedDict):
    steer: float  # steering angle [rad], clipped to ±max_steer
    accel: float  # acceleration [m/s^2]
    target_index: int  # path index the law tracked; pass back as last_target_index where accepted
    cross_track_error: float  # signed lateral error [m]; the LQR tools take it back as prev_cross_track_error
    heading_error: float  # heading error [rad]; the LQR tools take it back as prev_heading_error


class PoseCommand(TypedDict):
    v: float  # linear velocity command [m/s] (negative = reverse); 0 at the goal
    omega: float  # angular velocity command [rad/s]; 0 at the goal
    distance: float  # distance to the goal position [m]
    at_goal: bool  # True iff distance <= goal_tolerance


class DwaCommand(TypedDict):
    found: bool  # True iff a collision-free command exists in the dynamic window
    v: float  # best linear velocity [m/s] (0.0 when not found)
    omega: float  # best yaw rate [rad/s] (0.0 when not found)
    trajectory: list[list[float]]  # predicted [[x, y, yaw, v, omega], ...] under the best command; [] when not found
    cost: float  # cost of the best command (inf when not found)
    at_goal: bool  # True iff the robot is within robot_radius of the goal
    reason: str  # "ok", or why no command was found


class MpcCommand(TypedDict):
    ok: bool  # True iff the QP was solved
    steer: float  # steering angle to apply now [rad] (0.0 when not ok)
    accel: float  # acceleration to apply now [m/s^2] (0.0 when not ok)
    target_index: int  # nearest path index; pass back as last_target_index
    accel_sequence: list[float]  # optimal accelerations over the horizon; pass back as prev_accel
    steer_sequence: list[float]  # optimal steering angles over the horizon; pass back as prev_steer
    predicted: list[list[float]]  # predicted [[x, y, yaw, v], ...] over the horizon ([] when not ok)
    reason: str  # "ok", or the solver failure


class Rollout(TypedDict):
    trajectory: list[list[float]]  # [[x, y, yaw, v], ...], one row per time step, initial state first
    time: list[float]  # time stamp [s] of each row
    reached_goal: bool  # True iff the controller's goal condition was met within max_time
    max_cross_track_error: float  # largest distance [m] of the trajectory from the path
    rms_cross_track_error: float  # RMS distance [m] of the trajectory from the path
    reason: str  # "ok", or why the goal was not reached


def _check_vehicle(wheelbase: float, max_steer: float) -> None:
    check_positive(wheelbase=wheelbase)
    if not 0 < max_steer < math.pi / 2:
        raise ValueError("max_steer must be in (0, pi/2)")


@tool(name="path-tracking.pure_pursuit",
      summary="Pure-pursuit steering step toward a look-ahead point on a 2D path.",
      tags=_TAGS)
def pure_pursuit(
    state: list[float],
    path: list[list[float]],
    last_target_index: int | None = None,
    nearest_index: int | None = None,
    target_speed: float = 10.0 / 3.6,
    lookahead_gain: float = 0.1,
    lookahead_distance: float = 2.0,
    speed_gain: float = 1.0,
    wheelbase: float = 2.9,
    max_steer: float = math.pi / 4,
) -> PurePursuitCommand:
    """One pure-pursuit step for a kinematic bicycle.

    Args:
        state: ``[x, y, yaw, v]`` [m, m, rad, m/s].
        path: Reference ``[[x, y], ...]`` [m], ordered start → goal.
        last_target_index: ``target_index`` of the previous call (``None`` on
            the first); the target never moves backwards.
        nearest_index: ``nearest_index`` of the previous call (``None`` on the
            first, which searches the whole path).
        target_speed: Desired speed [m/s].
        lookahead_gain: Look-ahead growth with speed [s].
        lookahead_distance: Base look-ahead distance [m].
        speed_gain: Proportional speed gain [1/s].
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
    """
    st = as_state(state)
    cx, cy, _, _ = as_path(path)
    _check_vehicle(wheelbase, max_steer)
    if lookahead_distance <= 0 or lookahead_gain < 0:
        raise ValueError("lookahead_distance must be > 0 and lookahead_gain >= 0")
    steer, target, nearest, lookahead = _steering.pure_pursuit(
        st, cx, cy, as_index(last_target_index, len(cx)),
        as_index(nearest_index, len(cx), "nearest_index"), lookahead_gain=lookahead_gain,
        lookahead_distance=lookahead_distance, wheelbase=wheelbase, max_steer=max_steer)
    return {"steer": steer, "accel": _steering.proportional_accel(target_speed, st[3], speed_gain),
            "target_index": target, "nearest_index": nearest, "lookahead": lookahead,
            "target_point": [float(cx[target]), float(cy[target])]}


def _steer_command(steer, accel, target, error, heading_error) -> SteerCommand:
    return {"steer": float(steer), "accel": float(accel), "target_index": int(target),
            "cross_track_error": float(error), "heading_error": float(heading_error)}


@tool(name="path-tracking.stanley",
      summary="Stanley steering step: heading error plus front-axle cross-track term.",
      tags=_TAGS)
def stanley(
    state: list[float],
    path: list[list[float]],
    yaw: list[float],
    last_target_index: int | None = None,
    target_speed: float = 30.0 / 3.6,
    gain: float = 0.5,
    speed_gain: float = 1.0,
    wheelbase: float = 2.9,
    max_steer: float = math.pi / 6,
) -> SteerCommand:
    """One Stanley step for a kinematic bicycle (``[x, y]`` is the rear axle).

    Args:
        state: ``[x, y, yaw, v]`` [m, m, rad, m/s].
        path: Reference ``[[x, y], ...]`` [m].
        yaw: Path heading at each point [rad].
        last_target_index: ``target_index`` of the previous call (``None`` on
            the first); the target never moves backwards.
        target_speed: Desired speed [m/s].
        gain: Cross-track gain ``k`` [1/s].
        speed_gain: Proportional speed gain [1/s].
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
    """
    st = as_state(state)
    cx, cy, cyaw, _ = as_path(path, yaw, need_yaw=True)
    _check_vehicle(wheelbase, max_steer)
    steer, target, error, heading_error = _steering.stanley(
        st, cx, cy, cyaw, as_index(last_target_index, len(cx)), gain=gain, wheelbase=wheelbase,
        max_steer=max_steer)
    accel = _steering.proportional_accel(target_speed, st[3], speed_gain)
    return _steer_command(steer, accel, target, error, heading_error)


@tool(name="path-tracking.rear_wheel_feedback",
      summary="Rear-wheel feedback steering step using path yaw and curvature.",
      tags=_TAGS)
def rear_wheel_feedback(
    state: list[float],
    path: list[list[float]],
    yaw: list[float],
    curvature: list[float],
    last_target_index: int | None = None,
    target_speed: float = 10.0 / 3.6,
    heading_gain: float = 1.0,
    lateral_gain: float = 0.5,
    speed_gain: float = 1.0,
    wheelbase: float = 2.9,
    max_steer: float = math.pi / 4,
) -> SteerCommand:
    """One rear-wheel-feedback step (``[x, y]`` is the rear axle).

    Args:
        state: ``[x, y, yaw, v]`` [m, m, rad, m/s].
        path: Reference ``[[x, y], ...]`` [m].
        yaw: Path heading at each point [rad].
        curvature: Path curvature at each point [1/m].
        last_target_index: ``target_index`` of the previous call; the nearest
            point is then searched locally around it (``None``: whole path).
        target_speed: Desired speed [m/s].
        heading_gain: Heading-error gain ``KTH``.
        lateral_gain: Lateral-error gain ``KE``.
        speed_gain: Proportional speed gain [1/s].
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
    """
    st = as_state(state)
    cx, cy, cyaw, ck = as_path(path, yaw, curvature, need_yaw=True, need_curvature=True)
    _check_vehicle(wheelbase, max_steer)
    steer, target, error, heading_error = _steering.rear_wheel_feedback(
        st, cx, cy, cyaw, ck, as_index(last_target_index, len(cx)), heading_gain=heading_gain,
        lateral_gain=lateral_gain, wheelbase=wheelbase, max_steer=max_steer)
    accel = _steering.proportional_accel(target_speed, st[3], speed_gain)
    return _steer_command(steer, accel, target, error, heading_error)


@tool(name="path-tracking.lqr_steer",
      summary="LQR steering step on lateral/heading error with curvature feedforward.",
      tags=_TAGS)
def lqr_steer(
    state: list[float],
    path: list[list[float]],
    yaw: list[float],
    curvature: list[float],
    prev_cross_track_error: float = 0.0,
    prev_heading_error: float = 0.0,
    target_speed: float = 10.0 / 3.6,
    dt: float = 0.1,
    speed_gain: float = 1.0,
    wheelbase: float = 0.5,
    max_steer: float = math.pi / 4,
    q_diag: list[float] | None = None,
    r_diag: list[float] | None = None,
) -> SteerCommand:
    """One LQR steering step; speed is a separate proportional loop.

    Args:
        state: ``[x, y, yaw, v]`` [m, m, rad, m/s].
        path: Reference ``[[x, y], ...]`` [m].
        yaw: Path heading at each point [rad].
        curvature: Path curvature at each point [1/m].
        prev_cross_track_error: ``cross_track_error`` of the previous call [m]
            (``0.0`` on the first).
        prev_heading_error: ``heading_error`` of the previous call [rad].
        target_speed: Desired speed [m/s].
        dt: Control period [s]; must match the time between calls.
        speed_gain: Proportional speed gain [1/s].
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
        q_diag: 4 state weights for ``[e, de/dt, th_e, dth_e/dt]``
            (default all 1).
        r_diag: 1 steering weight (default 1).
    """
    st = as_state(state)
    cx, cy, cyaw, ck = as_path(path, yaw, curvature, need_yaw=True, need_curvature=True)
    _check_vehicle(wheelbase, max_steer)
    check_positive(dt=dt)
    steer, target, error, heading_error = _steering.lqr_steer(
        st, cx, cy, cyaw, ck, prev_cross_track_error, prev_heading_error, dt=dt,
        wheelbase=wheelbase, max_steer=max_steer, q_diag=q_diag, r_diag=r_diag)
    accel = _steering.proportional_accel(target_speed, st[3], speed_gain)
    return _steer_command(steer, accel, target, error, heading_error)


@tool(name="path-tracking.lqr_speed_steer",
      summary="LQR step that outputs steering and acceleration together.",
      tags=_TAGS)
def lqr_speed_steer(
    state: list[float],
    path: list[list[float]],
    yaw: list[float],
    curvature: list[float],
    prev_cross_track_error: float = 0.0,
    prev_heading_error: float = 0.0,
    target_speed: float = 10.0 / 3.6,
    speed_profile: list[float] | None = None,
    dt: float = 0.1,
    wheelbase: float = 0.5,
    max_steer: float = math.pi / 4,
    q_diag: list[float] | None = None,
    r_diag: list[float] | None = None,
) -> SteerCommand:
    """One combined speed-and-steering LQR step.

    Args:
        state: ``[x, y, yaw, v]`` [m, m, rad, m/s].
        path: Reference ``[[x, y], ...]`` [m].
        yaw: Path heading at each point [rad].
        curvature: Path curvature at each point [1/m].
        prev_cross_track_error: ``cross_track_error`` of the previous call [m]
            (``0.0`` on the first).
        prev_heading_error: ``heading_error`` of the previous call [rad].
        target_speed: Desired speed [m/s], used at every path point unless
            ``speed_profile`` is given.
        speed_profile: Desired speed at each path point [m/s]; overrides
            ``target_speed`` (use it to slow down before the goal).
        dt: Control period [s]; must match the time between calls.
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
        q_diag: 5 state weights for ``[e, de/dt, th_e, dth_e/dt, v - v_ref]``
            (default all 1).
        r_diag: 2 input weights for ``[steer, accel]`` (default all 1).
    """
    st = as_state(state)
    cx, cy, cyaw, ck = as_path(path, yaw, curvature, need_yaw=True, need_curvature=True)
    _check_vehicle(wheelbase, max_steer)
    check_positive(dt=dt)
    profile = _speed_profile(speed_profile, target_speed, len(cx))
    steer, accel, target, error, heading_error = _steering.lqr_speed_steer(
        st, cx, cy, cyaw, ck, profile, prev_cross_track_error, prev_heading_error, dt=dt,
        wheelbase=wheelbase, max_steer=max_steer, q_diag=q_diag, r_diag=r_diag)
    return _steer_command(steer, accel, target, error, heading_error)


def _speed_profile(speed_profile, target_speed: float, n: int):
    if speed_profile is None:
        return np.full(n, float(target_speed))
    profile = np.asarray(speed_profile, dtype=float).ravel()
    if len(profile) != n:
        raise ValueError("speed_profile must have one value per path point")
    return profile


@tool(name="path-tracking.move_to_pose",
      summary="Unicycle (v, omega) step that drives a robot to a goal pose.",
      tags=_TAGS)
def move_to_pose(
    pose: list[float],
    goal: list[float],
    kp_rho: float = 9.0,
    kp_alpha: float = 15.0,
    kp_beta: float = 3.0,
    max_linear_speed: float = 15.0,
    max_angular_speed: float = 7.0,
    goal_tolerance: float = 0.001,
) -> PoseCommand:
    """One step of the polar-coordinate pose regulator (Corke, RVC ch. 4).

    Args:
        pose: Current ``[x, y, yaw]`` [m, m, rad].
        goal: Goal ``[x, y, yaw]`` [m, m, rad].
        kp_rho: Gain on the distance to the goal [1/s].
        kp_alpha: Gain on the bearing to the goal [1/s].
        kp_beta: Gain aligning the approach with the goal yaw [1/s].
        max_linear_speed: Limit on ``|v|`` [m/s].
        max_angular_speed: Limit on ``|omega|`` [rad/s].
        goal_tolerance: Distance [m] at which ``at_goal`` is reported.
    """
    p, g = as_state(pose, 3, "pose"), as_state(goal, 3, "goal")
    check_positive(max_linear_speed=max_linear_speed, max_angular_speed=max_angular_speed)
    if goal_tolerance < 0:
        raise ValueError("goal_tolerance must be >= 0")
    v, omega, distance, at_goal = _steering.move_to_pose(
        p, g, kp_rho=kp_rho, kp_alpha=kp_alpha, kp_beta=kp_beta,
        max_linear_speed=max_linear_speed, max_angular_speed=max_angular_speed,
        goal_tolerance=goal_tolerance)
    return {"v": float(v), "omega": float(omega), "distance": float(distance),
            "at_goal": bool(at_goal)}


@tool(name="path-tracking.dynamic_window",
      summary="Dynamic Window Approach step: best (v, omega) toward a goal past obstacle points.",
      tags=_TAGS)
def dynamic_window(
    state: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    max_speed: float = 1.0,
    min_speed: float = -0.5,
    max_yaw_rate: float = 40.0 * math.pi / 180.0,
    max_accel: float = 0.2,
    max_delta_yaw_rate: float = 40.0 * math.pi / 180.0,
    v_resolution: float = 0.01,
    yaw_rate_resolution: float = 0.1 * math.pi / 180.0,
    dt: float = 0.1,
    predict_time: float = 3.0,
    to_goal_cost_gain: float = 0.15,
    speed_cost_gain: float = 1.0,
    obstacle_cost_gain: float = 1.0,
    robot_stuck_flag_cons: float = 0.001,
    robot_type: str = "circle",
    robot_radius: float = 1.0,
    robot_width: float = 0.5,
    robot_length: float = 1.2,
) -> DwaCommand:
    """One DWA local-planner step for a unicycle robot.

    Args:
        state: ``[x, y, yaw, v, omega]`` [m, m, rad, m/s, rad/s].
        goal: Goal ``[x, y]`` [m].
        obstacles: Obstacle points ``[[x, y], ...]`` [m]; may be empty.
        max_speed: Maximum linear speed [m/s].
        min_speed: Minimum linear speed [m/s] (negative = reversing allowed).
        max_yaw_rate: Maximum ``|omega|`` [rad/s].
        max_accel: Maximum linear acceleration [m/s^2].
        max_delta_yaw_rate: Maximum angular acceleration [rad/s^2].
        v_resolution: Sampling step in speed [m/s].
        yaw_rate_resolution: Sampling step in yaw rate [rad/s].
        dt: Control and prediction time step [s].
        predict_time: Prediction horizon [s].
        to_goal_cost_gain: Weight of the heading-to-goal cost.
        speed_cost_gain: Weight of the ``max_speed - v`` cost.
        obstacle_cost_gain: Weight of the ``1 / clearance`` cost.
        robot_stuck_flag_cons: Speed [m/s] below which the robot counts as
            stuck and is told to rotate.
        robot_type: ``"circle"`` or ``"rectangle"`` collision footprint.
        robot_radius: Circle radius [m]; also the goal-reached distance.
        robot_width: Rectangle width [m].
        robot_length: Rectangle length [m].
    """
    st = as_state(state, 5)
    g = as_state(goal, 2, "goal")
    found, v, omega, trajectory, cost, reason = _dwa.dwa_step(
        st, g, obstacles, max_speed=max_speed, min_speed=min_speed, max_yaw_rate=max_yaw_rate,
        max_accel=max_accel, max_delta_yaw_rate=max_delta_yaw_rate, v_resolution=v_resolution,
        yaw_rate_resolution=yaw_rate_resolution, dt=dt, predict_time=predict_time,
        to_goal_cost_gain=to_goal_cost_gain, speed_cost_gain=speed_cost_gain,
        obstacle_cost_gain=obstacle_cost_gain, robot_stuck_flag_cons=robot_stuck_flag_cons,
        robot_type=robot_type, robot_radius=robot_radius, robot_width=robot_width,
        robot_length=robot_length)
    at_goal = math.hypot(st[0] - g[0], st[1] - g[1]) <= robot_radius
    return {"found": found, "v": v, "omega": omega, "trajectory": trajectory, "cost": cost,
            "at_goal": at_goal, "reason": reason}


@tool(name="path-tracking.mpc_speed_steer",
      summary="Linearised MPC step (cvxpy QP) for speed and steering along a path.",
      tags=_TAGS)
def mpc_speed_steer(
    state: list[float],
    path: list[list[float]],
    yaw: list[float],
    last_target_index: int | None = None,
    prev_accel: list[float] | None = None,
    prev_steer: list[float] | None = None,
    target_speed: float = 10.0 / 3.6,
    speed_profile: list[float] | None = None,
    path_step: float | None = None,
    horizon: int = 5,
    dt: float = 0.2,
    wheelbase: float = 2.5,
    max_steer: float = math.pi / 4,
    max_steer_rate: float = math.pi / 6,
    max_speed: float = 55.0 / 3.6,
    min_speed: float = -20.0 / 3.6,
    max_accel: float = 1.0,
    max_iterations: int = 3,
    du_threshold: float = 0.1,
) -> MpcCommand:
    """One iterative linear MPC step for a kinematic bicycle.

    Args:
        state: ``[x, y, yaw, v]`` [m, m, rad, m/s].
        path: Reference ``[[x, y], ...]`` [m], roughly evenly spaced.
        yaw: Path heading at each point [rad].
        last_target_index: ``target_index`` of the previous call; the nearest
            point is searched in the 10 points from it (``None``: whole path).
        prev_accel: ``accel_sequence`` of the previous call (warm start).
        prev_steer: ``steer_sequence`` of the previous call (warm start).
        target_speed: Desired speed [m/s] for the default speed profile
            (forward, zero at the last point).
        speed_profile: Desired speed at each path point [m/s]; overrides
            ``target_speed``.
        path_step: Spacing of the path points [m]; default: their mean spacing.
        horizon: Prediction horizon [steps].
        dt: Control period [s].
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
        max_steer_rate: Steering-rate limit [rad/s].
        max_speed: Speed upper limit [m/s].
        min_speed: Speed lower limit [m/s].
        max_accel: Limit on ``|accel|`` [m/s^2].
        max_iterations: Re-linearisation iterations per step.
        du_threshold: Input change below which the iteration stops.
    """
    st = as_state(state)
    cx, cy, cyaw, _ = as_path(path, yaw, need_yaw=True)
    _check_vehicle(wheelbase, max_steer)
    check_positive(dt=dt, horizon=horizon, max_iterations=max_iterations, max_accel=max_accel,
                   max_steer_rate=max_steer_rate)
    if max_speed < min_speed:
        raise ValueError("max_speed must be >= min_speed")
    for name, seq in (("prev_accel", prev_accel), ("prev_steer", prev_steer)):
        if seq is not None and len(seq) != horizon:
            raise ValueError(f"{name} must have horizon values")
    if speed_profile is None:
        profile = _mpc.forward_speed_profile(cx, cy, cyaw, float(target_speed))
    else:
        profile = _speed_profile(speed_profile, target_speed, len(cx))
    if path_step is None:
        path_step = float(np.mean(np.hypot(np.diff(cx), np.diff(cy))))
    check_positive(path_step=path_step)
    params = dict(horizon=int(horizon), dt=dt, wheelbase=wheelbase, max_steer=max_steer,
                  max_steer_rate=max_steer_rate, max_speed=max_speed, min_speed=min_speed,
                  max_accel=max_accel, max_iterations=int(max_iterations),
                  du_threshold=du_threshold)
    ok, reason, target, accels, steers, predicted = _mpc.mpc_step(
        st, cx, cy, cyaw, profile, as_index(last_target_index, len(cx)), prev_accel, prev_steer,
        path_step, params)
    return {"ok": ok, "steer": float(steers[0]) if ok else 0.0,
            "accel": float(accels[0]) if ok else 0.0, "target_index": int(target),
            "accel_sequence": accels, "steer_sequence": steers,
            "predicted": predicted.tolist(), "reason": reason}


@tool(name="path-tracking.simulate",
      summary="Closed-loop bicycle rollout of a steering controller along a path, with tracking errors.",
      tags=_TAGS)
def simulate(
    controller: str,
    path: list[list[float]],
    yaw: list[float] | None = None,
    curvature: list[float] | None = None,
    initial_state: list[float] | None = None,
    target_speed: float = 10.0 / 3.6,
    dt: float = 0.1,
    max_time: float = 100.0,
    wheelbase: float = 2.9,
    max_steer: float = math.pi / 4,
    goal: list[float] | None = None,
    goal_tolerance: float = 0.3,
    speed_gain: float = 1.0,
) -> Rollout:
    """Roll a controller out on the kinematic bicycle until it reaches the goal.

    Args:
        controller: ``"pure_pursuit"``, ``"stanley"``,
            ``"rear_wheel_feedback"``, ``"lqr_steer"`` or
            ``"lqr_speed_steer"`` (each with its default gains).
        path: Reference ``[[x, y], ...]`` [m]; the goal is its last point.
        yaw: Path heading at each point [rad]; required except for
            ``pure_pursuit``.
        curvature: Path curvature at each point [1/m]; required for
            ``rear_wheel_feedback`` and the LQR controllers.
        initial_state: ``[x, y, yaw, v]``; default: the first path point,
            heading ``yaw[0]`` (or along the first segment), at rest.
        target_speed: Cruise speed [m/s].
        dt: Simulation and control period [s].
        max_time: Simulated time limit [s].
        wheelbase: Wheelbase [m].
        max_steer: Steering limit [rad].
        goal: Goal ``[x, y]`` [m] of the rear-wheel and LQR rollouts;
            default: the last path point.
        goal_tolerance: Distance to ``goal`` [m] that ends the rear-wheel and
            LQR rollouts (pure pursuit and Stanley end when their target
            index reaches the last path point instead).
        speed_gain: Proportional speed gain [1/s] (unused by
            ``lqr_speed_steer``).
    """
    if controller not in _simulate.CONTROLLERS:
        raise ValueError(f"controller must be one of {', '.join(_simulate.CONTROLLERS)}")
    cx, cy, cyaw, ck = as_path(
        path, yaw, curvature, need_yaw=controller != "pure_pursuit",
        need_curvature=controller in ("rear_wheel_feedback", "lqr_steer", "lqr_speed_steer"))
    _check_vehicle(wheelbase, max_steer)
    check_positive(dt=dt, max_time=max_time, goal_tolerance=goal_tolerance)
    if initial_state is None:
        heading = cyaw[0] if cyaw is not None else math.atan2(cy[1] - cy[0], cx[1] - cx[0])
        initial_state = [cx[0], cy[0], heading, 0.0]
    goal_xy = [float(cx[-1]), float(cy[-1])] if goal is None else as_state(goal, 2, "goal")
    trajectory, times, reached = _simulate.simulate(
        controller, cx, cy, cyaw, ck, as_state(initial_state, 4, "initial_state"),
        target_speed=target_speed, dt=dt, max_time=max_time, wheelbase=wheelbase,
        max_steer=max_steer, goal=goal_xy, goal_tolerance=goal_tolerance, speed_gain=speed_gain)
    max_error, rms_error = _simulate.error_stats(trajectory, cx, cy)
    return {"trajectory": [[float(a) for a in row] for row in trajectory],
            "time": [float(t) for t in times], "reached_goal": bool(reached),
            "max_cross_track_error": max_error, "rms_cross_track_error": rms_error,
            "reason": "ok" if reached else "max_time reached before the goal"}
