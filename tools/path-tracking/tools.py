"""path-tracking tool bundle — path-following controllers from PythonRobotics.

Thin typed ``@tool`` wrappers. The single-step control laws live in
``_steering.py``, the DWA step in ``_dwa.py``, the linearised MPC in
``_mpc.py`` (cvxpy, imported lazily), the closed-loop rollout in
``_simulate.py`` and the C/GMRES nonlinear MPC in ``_cgmres.py``. CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _cgmres, _dwa, _mpc, _simulate, _steering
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


class CgmresCommand(TypedDict):
    ok: bool  # False iff no usable solution was found (or, in upstream mode, it diverged); the command is then zero
    accel: float  # acceleration to apply now [m/s^2], within +-max_accel by default (0.0 when not ok)
    steer: float  # steering input to apply now [rad], within +-max_steer by default; yaw rate = v / wheelbase * sin(steer) (0.0 when not ok)
    solution: list[list[float]]  # horizon to pass back as solution, rows [accel, steer, dummy_accel, dummy_steer, mu_accel, mu_steer] (the input solution, or [], when not ok)
    f_norm: float  # norm of the optimality residual F (0 = optimal and feasible) of the solution the command comes from, at `state`; <= residual_limit by default (inf when not ok)
    iterations: int  # GMRES iterations used, recovery included
    converged: bool  # True iff GMRES met `threshold` in the continuation solve
    horizon_dt: float  # prediction step [s] at this `time`: horizon_time * (1 - exp(-horizon_gain * time)) / horizon
    predicted: list[list[float]]  # predicted [[x, y, yaw, v], ...] over the horizon, current state first ([] when not ok)
    recovery: str  # "none", or how the solution was re-established first: "cold_start", "newton", "descent" or "escape" (a parked vehicle set in motion)
    reason: str  # "ok", or why the update failed


class CgmresRollout(TypedDict):
    ok: bool  # False iff the controller failed before `steps` steps were simulated
    reached: bool  # True iff the final state is within the position and speed tolerances of the reference
    steps: int  # control steps actually simulated
    final_state: list[float]  # [x, y, yaw, v] after the last step
    final_solution: list[list[float]]  # controller solution after the last step (rows as path-tracking.cgmres_nmpc)
    recoveries: int  # steps on which the solution had to be corrected by Newton or descent before predicting (0 in upstream mode)
    escapes: int  # steps on which a parked vehicle was set in motion again because a manoeuvre was cheaper than staying
    restarts: int  # steps on which it was rebuilt from the closed-form start, the first step included
    trajectory: list[list[float]]  # [[x, y, yaw, v], ...] every record_every steps, initial state first, final state last
    time: list[float]  # simulated time [s] of each trajectory row
    commands: list[list[float]]  # [[accel, steer], ...] applied from each trajectory row (one fewer than rows)
    f_norm: list[float]  # optimality residual norm after the update at each recorded command
    max_f_norm: float  # largest residual norm over all steps
    position_error: float  # final distance to the reference position [m]
    reason: str  # "ok", or why the reference was not reached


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
    feedback: str = "saturate",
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
        feedback: ``"saturate"`` (default) lets the steering limit clip the
            LQR feedback angle. ``"upstream"`` first wraps it to [-pi, pi)
            as PythonRobotics does, which reverses the steering when the
            vehicle is several metres off the path.
    """
    st = as_state(state)
    cx, cy, cyaw, ck = as_path(path, yaw, curvature, need_yaw=True, need_curvature=True)
    _check_vehicle(wheelbase, max_steer)
    check_positive(dt=dt)
    steer, target, error, heading_error = _steering.lqr_steer(
        st, cx, cy, cyaw, ck, prev_cross_track_error, prev_heading_error, dt=dt,
        wheelbase=wheelbase, max_steer=max_steer, q_diag=q_diag, r_diag=r_diag,
        feedback_mode=feedback)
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
    feedback: str = "saturate",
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
        feedback: ``"saturate"`` (default) lets the steering limit clip the
            LQR feedback angle. ``"upstream"`` first wraps it to [-pi, pi)
            as PythonRobotics does, which reverses the steering when the
            vehicle is several metres off the path.
    """
    st = as_state(state)
    cx, cy, cyaw, ck = as_path(path, yaw, curvature, need_yaw=True, need_curvature=True)
    _check_vehicle(wheelbase, max_steer)
    check_positive(dt=dt)
    profile = _speed_profile(speed_profile, target_speed, len(cx))
    steer, accel, target, error, heading_error = _steering.lqr_speed_steer(
        st, cx, cy, cyaw, ck, profile, prev_cross_track_error, prev_heading_error, dt=dt,
        wheelbase=wheelbase, max_steer=max_steer, q_diag=q_diag, r_diag=r_diag,
        feedback_mode=feedback)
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
    lqr_feedback: str = "saturate",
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
        lqr_feedback: ``"saturate"`` or ``"upstream"`` for the two LQR
            controllers (see ``lqr_steer``'s ``feedback``).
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
        max_steer=max_steer, goal=goal_xy, goal_tolerance=goal_tolerance, speed_gain=speed_gain,
        lqr_feedback=lqr_feedback)
    max_error, rms_error = _simulate.error_stats(trajectory, cx, cy)
    return {"trajectory": [[float(a) for a in row] for row in trajectory],
            "time": [float(t) for t in times], "reached_goal": bool(reached),
            "max_cross_track_error": max_error, "rms_cross_track_error": rms_error,
            "reason": "ok" if reached else "max_time reached before the goal"}


def _cgmres_params(horizon, zeta, difference_step, horizon_time, horizon_gain, threshold,
                   max_iterations, wheelbase, max_accel, max_steer, dummy_weights,
                   residual_limit, terminal_weight, steer_gradient, gmres_update, cost) -> dict:
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be an integer >= 1")
    check_positive(zeta=zeta, difference_step=difference_step, horizon_time=horizon_time,
                   threshold=threshold, wheelbase=wheelbase, max_accel=max_accel,
                   max_steer=max_steer, residual_limit=residual_limit,
                   terminal_weight=terminal_weight)
    numbers = (zeta, difference_step, horizon_time, horizon_gain, threshold, wheelbase,
               max_accel, max_steer, residual_limit, terminal_weight)
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("the controller parameters must be finite")
    if residual_limit < threshold:
        raise ValueError("residual_limit must be >= threshold")
    if horizon_gain < 0:
        raise ValueError("horizon_gain must be >= 0")
    if max_iterations is not None and max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if steer_gradient not in _cgmres.STEER_GRADIENTS:
        raise ValueError(f"steer_gradient must be one of {', '.join(_cgmres.STEER_GRADIENTS)}")
    if gmres_update not in _cgmres.GMRES_UPDATES:
        raise ValueError(f"gmres_update must be one of {', '.join(_cgmres.GMRES_UPDATES)}")
    if cost not in _cgmres.COSTS:
        raise ValueError(f"cost must be one of {', '.join(_cgmres.COSTS)}")
    phi = as_state(dummy_weights, 2, "dummy_weights")
    if gmres_update == "exact" and min(phi) <= 0:
        raise ValueError("dummy_weights must be > 0")
    return dict(horizon=int(horizon), zeta=float(zeta), difference_step=float(difference_step),
                horizon_time=float(horizon_time), horizon_gain=float(horizon_gain),
                threshold=float(threshold),
                max_iterations=None if max_iterations is None else int(max_iterations),
                wheelbase=float(wheelbase), max_accel=float(max_accel),
                max_steer=float(max_steer), phi_accel=phi[0], phi_steer=phi[1],
                residual_limit=float(residual_limit),
                terminal_weight=float(terminal_weight), steer_gradient=steer_gradient,
                gmres_update=gmres_update,
                cost="upstream" if gmres_update == "upstream" else cost)


@tool(name="path-tracking.cgmres_nmpc",
      summary="C/GMRES nonlinear MPC step driving a two-wheeled vehicle to a reference state.",
      tags=_TAGS)
def cgmres_nmpc(
    state: list[float],
    time: float,
    solution: list[list[float]] | None = None,
    reference: list[float] = (0.0, 0.0, 0.0, 0.0),
    dt: float = 0.01,
    horizon: int = 10,
    horizon_time: float = 3.0,
    horizon_gain: float = 0.5,
    zeta: float = 100.0,
    difference_step: float = 0.01,
    threshold: float = 0.001,
    max_iterations: int | None = None,
    wheelbase: float = 0.25,
    max_accel: float = 1.0,
    max_steer: float = math.pi / 4,
    dummy_weights: list[float] = (0.01, 0.01),
    time_rate: float = 1.0,
    residual_limit: float = 0.1,
    terminal_weight: float = 1.0,
    steer_gradient: str = "exact",
    gmres_update: str = "exact",
    cost: str = "arrival",
) -> CgmresCommand:
    """One continuation/GMRES update of a nonlinear MPC for the model
    ``x' = v cos(yaw)``, ``y' = v sin(yaw)``, ``yaw' = v / wheelbase * sin(steer)``,
    ``v' = accel``. Upstream's cost is ``0.5 terminal_weight |x_N - reference|^2``
    at the end of the horizon plus ``0.5 (accel^2 + steer^2)`` along it; the
    default ``cost="arrival"`` adds what makes the vehicle arrive (see ``cost``).

    By default the command is the first stage of a solution whose optimality
    error at ``state`` is at most ``residual_limit`` (the incoming solution,
    corrected if necessary), clipped to the limits, and the solution handed
    back is that one predicted ``dt`` ahead.

    Args:
        state: Measured ``[x, y, yaw, v]`` [m, m, rad, m/s].
        time: Time since the controller was started [s]; it only sets the
            horizon length, which grows from 0 to ``horizon_time``.
        solution: ``solution`` of the previous call: ``horizon`` rows
            ``[accel, steer, dummy_accel, dummy_steer, mu_accel, mu_steer]``.
            ``None`` on the first call: the optimality condition is then
            solved from the closed-form solution for a zero-length horizon
            (``gmres_update="upstream"``: upstream's guess, inputs and
            dummies 1, multipliers 0).
        reference: Target ``[x, y, yaw, v]`` [m, m, rad, m/s]; yaw is not
            wrapped, so give it on the same turn as the state's.
        dt: Control period [s] over which the solution is advanced.
        horizon: Number of prediction stages.
        horizon_time: Final prediction time [s].
        horizon_gain: Rate [1/s] at which the horizon approaches
            ``horizon_time``.
        zeta: Stabilisation gain [1/s] of the continuation method;
            ``zeta * dt <= 1`` is advisable.
        difference_step: Forward-difference tick [s] of the Jacobian-vector
            products; with ``cost="arrival"`` the default solver uses at
            most 1e-5 (1e-6 for the products).
        threshold: GMRES residual norm at which the linear solve stops; a
            correction aims for the larger of it and ``residual_limit / 10``.
        max_iterations: GMRES iterations per cycle; default ``6 * horizon``
            (the size of the system, i.e. full GMRES). Smaller values
            restart (default) or truncate (``gmres_update="upstream"``).
        wheelbase: Wheel base [m].
        max_accel: Limit on ``|accel|`` [m/s^2].
        max_steer: Limit on ``|steer|`` [rad].
        dummy_weights: Small linear rewards ``[accel, steer]`` on the dummy
            inputs that keep them positive (> 0).
        time_rate: Seconds of ``time`` per second of real time (1 unless the
            controller clock is scaled); used to predict the growth of the
            horizon. Ignored by ``gmres_update="upstream"``.
        residual_limit: Optimality error ``|F|`` of the incoming solution at
            ``state`` above which it is corrected (Newton, then a descent
            on the cost, then a cold start) before predicting. Ignored by
            ``gmres_update="upstream"``.
        terminal_weight: Weight of the quadratic state error against the
            inputs (upstream: 1).
        steer_gradient: ``"exact"``, or ``"upstream"`` for PythonRobotics'
            ``cos(steer)**2`` in dH/d(steer).
        gmres_update: ``"exact"`` (safeguarded C/GMRES), or ``"upstream"``
            for PythonRobotics' solver: its start, its update rule and no
            safeguards.
        cost: ``"arrival"`` charges the state error ``E`` at the end of the
            horizon and, weighted ``1 / horizon_time``, along it, where
            ``E`` is upstream's ``0.5 terminal_weight |x - reference|^2``
            plus ``k |lateral offset|^(2/3)`` and ``k' |heading error|``
            (lateral: across the reference heading; both quadratic below
            0.05 m / 0.05 rad), twice what the inputs to remove such an
            error cost. ``"upstream"`` is PythonRobotics' cost, the
            terminal quadratic alone, with which the vehicle parks beside
            the reference. Ignored by ``gmres_update="upstream"`` (always
            upstream's cost).
    """
    st = as_state(state)
    ref = as_state(reference, 4, "reference")
    check_positive(dt=dt, time_rate=time_rate)
    if not (math.isfinite(time) and time >= 0):
        raise ValueError("time must be >= 0")
    if not (math.isfinite(dt) and math.isfinite(time_rate)):
        raise ValueError("dt and time_rate must be finite")
    params = _cgmres_params(horizon, zeta, difference_step, horizon_time, horizon_gain,
                            threshold, max_iterations, wheelbase, max_accel, max_steer,
                            dummy_weights, residual_limit, terminal_weight, steer_gradient,
                            gmres_update, cost)
    n = params.pop("horizon")
    limit = params.pop("residual_limit")
    sol = None
    if solution is not None:
        sol = np.asarray(solution, dtype=float)
        if sol.shape != (n, _cgmres.STAGE) or not np.all(np.isfinite(sol)):
            raise ValueError(f"solution must be {n} finite rows of {_cgmres.STAGE} numbers")
    given = [] if sol is None else sol.tolist()
    if gmres_update == "upstream":
        if sol is None:
            sol = _cgmres.initial_solution(n)
        new, f_norm, iterations, converged, horizon_dt = _cgmres.cgmres_step(
            st, ref, sol, float(time), dt=float(dt), **params)
        current, recovery, reason = new, "none", "ok"
        command = [float(new[0, 0]), float(new[0, 1])]
        if not (_cgmres.is_sane(new) and math.isfinite(f_norm)):
            new, given = None, sol.tolist()
            reason = "the solution diverged; restart with solution=None"
    else:
        del params["gmres_update"]
        new, command, current, f_norm, iterations, converged, horizon_dt, recovery, reason = \
            _cgmres.robust_step(st, ref, sol, float(time), horizon=n, dt=float(dt),
                                time_rate=float(time_rate), residual_limit=limit, **params)
    if new is None:
        return {"ok": False, "accel": 0.0, "steer": 0.0, "solution": given,
                "f_norm": float("inf"), "iterations": int(iterations), "converged": False,
                "horizon_dt": horizon_dt, "predicted": [], "recovery": recovery,
                "reason": reason}
    predicted = _cgmres.predict(st, current[:, 0].tolist(), current[:, 1].tolist(), horizon_dt,
                                params["wheelbase"])
    return {"ok": True, "accel": command[0], "steer": command[1],
            "solution": new.tolist(), "f_norm": f_norm, "iterations": int(iterations),
            "converged": bool(converged), "horizon_dt": horizon_dt,
            "predicted": [list(row) for row in zip(*predicted, strict=True)],
            "recovery": recovery, "reason": "ok"}


@tool(name="path-tracking.cgmres_simulate",
      summary="Closed-loop rollout of the C/GMRES nonlinear MPC on the two-wheeled model.",
      tags=_TAGS)
def cgmres_simulate(
    initial_state: list[float] = (-4.5, -2.5, math.pi / 4, -1.0),
    reference: list[float] = (0.0, 0.0, 0.0, 0.0),
    steps: int = 1500,
    dt: float = 0.01,
    time_scale: float = 1.0,
    record_every: int = 10,
    position_tolerance: float = 0.1,
    speed_tolerance: float = 0.05,
    horizon: int = 10,
    horizon_time: float = 3.0,
    horizon_gain: float = 0.5,
    zeta: float = 100.0,
    difference_step: float = 0.01,
    threshold: float = 0.001,
    max_iterations: int | None = None,
    wheelbase: float = 0.25,
    max_accel: float = 1.0,
    max_steer: float = math.pi / 4,
    dummy_weights: list[float] = (0.01, 0.01),
    residual_limit: float = 0.1,
    terminal_weight: float = 1.0,
    steer_gradient: str = "exact",
    gmres_update: str = "exact",
    cost: str = "arrival",
) -> CgmresRollout:
    """Run ``path-tracking.cgmres_nmpc`` in closed loop from a cold start.

    Each step updates the controller at time ``k * dt * time_scale``
    (``k = 1, 2, ...``, with ``time_rate = time_scale``) and applies its
    command to the model for ``dt``. The rollout always runs ``steps`` steps
    unless the controller fails.

    Args:
        initial_state: ``[x, y, yaw, v]`` [m, m, rad, m/s]; default: the
            upstream demo's start.
        reference: Target ``[x, y, yaw, v]``.
        steps: Number of control steps (upstream's demo: 1499).
        dt: Control and simulation period [s].
        time_scale: Controller time per simulated second. ``1`` is
            consistent; upstream's demo advances the controller clock by 0.1
            per 0.01 s step, i.e. ``10``.
        record_every: Keep every this-many-th step in ``trajectory`` /
            ``commands`` / ``f_norm`` (the final state is always kept).
        position_tolerance: Final distance to the reference [m] that counts
            as reached.
        speed_tolerance: Final speed error [m/s] that counts as reached.
        horizon: Number of prediction stages.
        horizon_time: Final prediction time [s].
        horizon_gain: Rate [1/s] at which the horizon grows.
        zeta: Stabilisation gain [1/s].
        difference_step: Forward-difference tick [s].
        threshold: GMRES residual norm at which the linear solve stops.
        max_iterations: GMRES iterations per cycle; default ``6 * horizon``.
        wheelbase: Wheel base [m].
        max_accel: Limit on ``|accel|`` [m/s^2].
        max_steer: Limit on ``|steer|`` [rad].
        dummy_weights: Rewards ``[accel, steer]`` on the dummy inputs.
        residual_limit: Optimality error above which the solution is
            corrected (see ``cgmres_nmpc``).
        terminal_weight: Weight of the terminal state error (see
            ``cgmres_nmpc``).
        steer_gradient: ``"exact"`` or ``"upstream"`` (see ``cgmres_nmpc``).
        gmres_update: ``"exact"`` or ``"upstream"`` (see ``cgmres_nmpc``).
        cost: ``"arrival"`` or ``"upstream"`` (see ``cgmres_nmpc``).
    """
    st = as_state(initial_state, 4, "initial_state")
    ref = as_state(reference, 4, "reference")
    check_positive(dt=dt, time_scale=time_scale, steps=steps, record_every=record_every,
                   position_tolerance=position_tolerance, speed_tolerance=speed_tolerance)
    if not (math.isfinite(dt) and math.isfinite(time_scale)):
        raise ValueError("dt and time_scale must be finite")
    params = _cgmres_params(horizon, zeta, difference_step, horizon_time, horizon_gain,
                            threshold, max_iterations, wheelbase, max_accel, max_steer,
                            dummy_weights, residual_limit, terminal_weight, steer_gradient,
                            gmres_update, cost)
    states, commands, f_norms, solution, why, counts = _cgmres.simulate(
        st, ref, int(steps), float(dt), float(time_scale), params)
    ok = why == "ok"
    done = len(commands)
    every = int(record_every)
    keep = list(range(0, done, every))
    final = [float(a) for a in states[-1]]
    position_error = math.hypot(final[0] - ref[0], final[1] - ref[1])
    reached = bool(ok and position_error <= position_tolerance
                   and abs(final[3] - ref[3]) <= speed_tolerance)
    if not ok:
        reason = f"step {done + 1}: {why}"
    elif not reached:
        reason = "the reference was not reached within the tolerances after the last step"
    else:
        reason = "ok"
    rows = keep + [done] if done else [0]
    return {"ok": ok, "reached": reached, "steps": done, "final_state": final,
            "final_solution": [] if solution is None else solution.tolist(),
            "recoveries": counts["newton"] + counts["descent"], "escapes": counts["escape"],
            "restarts": counts["cold_start"],
            "trajectory": [[float(a) for a in states[i]] for i in rows],
            "time": [i * float(dt) for i in rows],
            "commands": [commands[i] for i in keep],
            "f_norm": [f_norms[i] for i in keep],
            "max_f_norm": max(f_norms) if f_norms else 0.0,
            "position_error": position_error, "reason": reason}
