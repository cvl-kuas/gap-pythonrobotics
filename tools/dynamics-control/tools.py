"""dynamics-control tool bundle — dynamics and optimal control from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_pendulum.py``
(cart-pole LQR / MPC), ``_quadrotor.py`` (quintic trajectories and quadrotor
trajectory following), ``_rocket.py`` (powered landing by successive
convexification) and ``_bipedal.py`` (LIPM walking pattern). numpy/scipy,
plus cvxpy (imported lazily) for the MPC and rocket tools. CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _bipedal, _pendulum, _quadrotor, _rocket

_TAGS = ("control", "dynamics", "cpu")


def _floats(values) -> list:
    return np.asarray(values, dtype=float).tolist()


class PendulumLQR(TypedDict):
    u: float  # horizontal force on the cart [N], u = -K · state
    gain: list[float]  # LQR gain K, one entry per state [x, x_dot, theta, theta_dot]


class PendulumMPC(TypedDict):
    ok: bool  # True iff the QP was solved
    u: float  # first optimal force [N] (0.0 when not ok)
    inputs: list[float]  # optimal force sequence over the horizon [N]; [] when not ok
    predicted: list[list[float]]  # [[x, x_dot, theta, theta_dot], ...] horizon + 1 predicted states; [] when not ok
    reason: str  # "ok", or why the solver returned nothing


class PendulumSimulation(TypedDict):
    ok: bool  # False iff the MPC solver failed during the run
    time: list[float]  # time stamps [s], starting at 0
    states: list[list[float]]  # [[x, x_dot, theta, theta_dot], ...] one per time stamp
    inputs: list[float]  # force applied over each step [N] (one fewer than states)
    final_state: list[float]  # last state
    stabilised: bool  # True iff |theta| and |theta_dot| end below angle_tolerance
    reason: str  # "ok", or why the run stopped early


class QuinticTrajectory(TypedDict):
    coefficients: list[list[float]]  # 3 rows (x, y, z) of [c5, c4, c3, c2, c1, c0], highest power first
    time: list[float]  # sample times [s], 0 … duration
    positions: list[list[float]]  # [[x, y, z], ...] at the sample times [m]
    velocities: list[list[float]]  # [[vx, vy, vz], ...] [m/s]
    accelerations: list[list[float]]  # [[ax, ay, az], ...] [m/s^2]


class QuadrotorControl(TypedDict):
    thrust: float  # total thrust along the body z axis [N], compensated for the current tilt
    torques: list[float]  # [roll, pitch, yaw] torques [N·m]
    desired_attitude: list[float]  # [roll, pitch, yaw] the torques steer towards [rad]
    angular_acceleration: list[float]  # torques / inertia [rad/s^2]


class QuadrotorSimulation(TypedDict):
    time: list[float]  # time stamp after each step [s]
    positions: list[list[float]]  # [[x, y, z], ...] after each step [m]
    attitudes: list[list[float]]  # [[roll, pitch, yaw], ...] after each step [rad]
    reference: list[list[float]]  # [[x, y, z], ...] desired position at the start of each step [m]
    final_position: list[float]  # last position [m]
    max_tracking_error: float  # largest distance from positions[k] to reference[k + 1], its target at that instant [m]
    max_altitude_error: float  # largest |z| part of that error [m]


class RocketLanding(TypedDict):
    ok: bool  # True iff at least one convex sub-problem was solved
    converged: bool  # True iff the last iterate met all three tolerances
    X: list[list[float]]  # K states [m, rx, ry, rz, vx, vy, vz, q0, q1, q2, q3, wx, wy, wz], one per node
    U: list[list[float]]  # K thrust vectors [ux, uy, uz] in the body frame, one per node
    time: list[float]  # node times [s], 0 … sigma
    sigma: float  # time of flight [s]
    iterations: int  # successive-convexification iterations performed
    delta_norm: float  # last trust-region size (change of X and U between iterations)
    sigma_norm: float  # last change of sigma between iterations [s]
    nu_norm: float  # last virtual-control norm (dynamics defect; ~0 for a feasible trajectory)
    reason: str  # "ok", or why the result is not a converged trajectory


class BipedalPlan(TypedDict):
    com_trajectory: list[list[float]]  # [[x, y], ...] sampled centre-of-mass positions [m]
    time: list[float]  # time stamp of each CoM sample [s]
    final_com_state: list[float]  # [x, x_dot, y, y_dot] at the end of the last support phase
    reference_footsteps: list[list[float]]  # [[x, y, heading], ...] designated foot placements, initial foot first
    modified_footsteps: list[list[float]]  # [[x, y, heading], ...] foot placements actually used


@tool(name="dynamics-control.inverted_pendulum_lqr",
      summary="LQR force and gain for a cart-pole inverted pendulum about the upright.",
      tags=_TAGS)
def inverted_pendulum_lqr(
    state: list[float],
    bar_length: float = 2.0,
    cart_mass: float = 1.0,
    ball_mass: float = 0.3,
    gravity: float = 9.8,
    q_diag: list[float] = (0.0, 1.0, 1.0, 0.0),
    r: float = 0.01,
    dt: float = 0.1,
    riccati: str = "converged",
) -> PendulumLQR:
    """Discrete-time LQR for the linearised cart-pole.

    Args:
        state: ``[x, x_dot, theta, theta_dot]`` — cart position [m] and speed
            [m/s], pole angle from the upright [rad] and its rate [rad/s].
        bar_length: Pole length [m].
        cart_mass: Cart mass [kg].
        ball_mass: Mass at the pole tip [kg].
        gravity: Gravitational acceleration [m/s^2].
        q_diag: Diagonal of the state cost ``Q``, one weight per state.
        r: Input cost ``R`` (> 0).
        dt: Control period [s] of the Euler-discretised model.
        riccati: ``"converged"`` iterates the Riccati recursion to
            convergence (the LQR gain); ``"upstream"`` stops like
            PythonRobotics, once a sweep changes ``P`` by less than 0.01.

    The default weights do not penalise the cart position, so the cart
    drifts while the pole is balanced; weight ``q_diag[0]`` to hold it.
    """
    x = _pendulum.check_state(state)
    q, r_mat = _pendulum.check_weights(q_diag, r)
    a, b = _pendulum.model_matrices(bar_length, cart_mass, ball_mass, gravity, dt)
    gain = _pendulum.lqr_gain(a, b, q, r_mat, riccati)
    return {"u": float((-gain @ x)[0]), "gain": _floats(gain[0])}


@tool(name="dynamics-control.inverted_pendulum_mpc",
      summary="Linear MPC force and predicted states for a cart-pole inverted pendulum.",
      tags=_TAGS)
def inverted_pendulum_mpc(
    state: list[float],
    horizon: int = 30,
    bar_length: float = 2.0,
    cart_mass: float = 1.0,
    ball_mass: float = 0.3,
    gravity: float = 9.8,
    q_diag: list[float] = (0.0, 1.0, 1.0, 0.0),
    r: float = 0.01,
    dt: float = 0.1,
    max_force: float | None = None,
    max_angle: float | None = None,
) -> PendulumMPC:
    """One receding-horizon step: a QP over ``horizon`` steps of the linear model.

    Args:
        state: ``[x, x_dot, theta, theta_dot]`` as for
            ``dynamics-control.inverted_pendulum_lqr``.
        horizon: Number of prediction steps.
        bar_length: Pole length [m].
        cart_mass: Cart mass [kg].
        ball_mass: Mass at the pole tip [kg].
        gravity: Gravitational acceleration [m/s^2].
        q_diag: Diagonal of the state cost, applied to every predicted state.
        r: Input cost (> 0).
        dt: Control period [s].
        max_force: Optional bound on ``|u|`` [N]; unbounded when omitted
            (PythonRobotics).
        max_angle: Optional bound on ``|theta|`` [rad] for the predicted
            states; unbounded when omitted.

    Apply ``u`` for one period and call again with the new state. An
    infeasible or failed QP returns ``ok: False`` with ``reason``.
    """
    x = _pendulum.check_state(state)
    q, r_mat = _pendulum.check_weights(q_diag, r)
    a, b = _pendulum.model_matrices(bar_length, cart_mass, ball_mass, gravity, dt)
    ok, reason, states, inputs = _pendulum.MpcProblem(
        a, b, q, r_mat, horizon, max_force, max_angle).solve(x)
    if not ok:
        return {"ok": False, "u": 0.0, "inputs": [], "predicted": [], "reason": reason}
    return {"ok": True, "u": float(inputs[0]), "inputs": _floats(inputs),
            "predicted": _floats(states), "reason": "ok"}


@tool(name="dynamics-control.inverted_pendulum_simulate",
      summary="Closed-loop cart-pole simulation under the LQR or MPC controller.",
      tags=_TAGS)
def inverted_pendulum_simulate(
    controller: str = "lqr",
    initial_state: list[float] = (0.0, 0.0, 0.3, 0.0),
    sim_time: float = 5.0,
    dt: float = 0.1,
    bar_length: float = 2.0,
    cart_mass: float = 1.0,
    ball_mass: float = 0.3,
    gravity: float = 9.8,
    q_diag: list[float] = (0.0, 1.0, 1.0, 0.0),
    r: float = 0.01,
    horizon: int = 30,
    riccati: str = "converged",
    max_force: float | None = None,
    max_angle: float | None = None,
    angle_tolerance: float = 0.01,
    time_loop: str = "exact",
) -> PendulumSimulation:
    """Run the controller against the linear cart-pole model (PythonRobotics' demo loop).

    Args:
        controller: ``"lqr"`` or ``"mpc"``.
        initial_state: ``[x, x_dot, theta, theta_dot]`` at ``t = 0``.
        sim_time: Simulated time [s]; ``ceil(sim_time / dt)`` steps.
        dt: Control and integration period [s].
        bar_length: Pole length [m].
        cart_mass: Cart mass [kg].
        ball_mass: Mass at the pole tip [kg].
        gravity: Gravitational acceleration [m/s^2].
        q_diag: Diagonal of the state cost.
        r: Input cost (> 0).
        horizon: MPC horizon in steps (``"mpc"`` only).
        riccati: ``"converged"`` or ``"upstream"`` (``"lqr"`` only), as for
            ``dynamics-control.inverted_pendulum_lqr``.
        max_force: Optional MPC bound on ``|u|`` [N].
        max_angle: Optional MPC bound on ``|theta|`` [rad].
        angle_tolerance: ``stabilised`` is True when the final ``|theta|``
            [rad] and ``|theta_dot|`` [rad/s] are both below this.
        time_loop: ``"exact"``, or ``"upstream"`` for PythonRobotics' loop,
            which accumulates ``t += dt`` in floating point and so takes one
            step too many for some ``sim_time``/``dt`` (51 for 5 s at 0.1 s).

    The plant is the same linear model the controllers use, so the result
    says nothing about large angles.
    """
    x0 = _pendulum.check_state(initial_state, "initial_state")
    q, r_mat = _pendulum.check_weights(q_diag, r)
    if angle_tolerance <= 0:
        raise ValueError("angle_tolerance must be > 0")
    a, b = _pendulum.model_matrices(bar_length, cart_mass, ball_mass, gravity, dt)
    ok, reason, times, states, inputs = _pendulum.simulate(
        controller, x0, a, b, q, r_mat, sim_time, dt, horizon, riccati, max_force, max_angle,
        time_loop)
    final = states[-1]
    stabilised = bool(ok and abs(final[2]) < angle_tolerance and abs(final[3]) < angle_tolerance)
    return {"ok": ok, "time": _floats(times), "states": _floats(states), "inputs": _floats(inputs),
            "final_state": _floats(final), "stabilised": stabilised, "reason": reason}


@tool(name="dynamics-control.quintic_trajectory_3d",
      summary="Quintic polynomial 3D trajectory between two position/velocity/acceleration states.",
      tags=_TAGS)
def quintic_trajectory_3d(
    start_pos: list[float],
    goal_pos: list[float],
    duration: float,
    start_vel: list[float] = (0.0, 0.0, 0.0),
    goal_vel: list[float] = (0.0, 0.0, 0.0),
    start_acc: list[float] = (0.0, 0.0, 0.0),
    goal_acc: list[float] = (0.0, 0.0, 0.0),
    samples: int = 51,
) -> QuinticTrajectory:
    """Per-axis quintic that meets both boundary states exactly.

    Args:
        start_pos: ``[x, y, z]`` at ``t = 0`` [m].
        goal_pos: ``[x, y, z]`` at ``t = duration`` [m].
        duration: Trajectory time [s], > 0.
        start_vel: Velocity at ``t = 0`` [m/s].
        goal_vel: Velocity at ``t = duration`` [m/s].
        start_acc: Acceleration at ``t = 0`` [m/s^2].
        goal_acc: Acceleration at ``t = duration`` [m/s^2].
        samples: Number of evenly spaced samples over ``[0, duration]``
            (>= 2).

    ``coefficients[axis]`` is ``[c5, ..., c0]`` with
    ``p(t) = c5*t^5 + c4*t^4 + c3*t^3 + c2*t^2 + c1*t + c0``.
    """
    if int(samples) != samples or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    coeffs = _quadrotor.quintic_coefficients(start_pos, goal_pos, duration, start_vel, goal_vel,
                                             start_acc, goal_acc)
    times = np.linspace(0.0, float(duration), int(samples))
    pos, vel, acc = zip(*(_quadrotor.evaluate(coeffs, t) for t in times), strict=True)
    return {"coefficients": _floats(coeffs), "time": _floats(times), "positions": _floats(pos),
            "velocities": _floats(vel), "accelerations": _floats(acc)}


@tool(name="dynamics-control.quadrotor_control_step",
      summary="Thrust and roll/pitch/yaw torques for a quadrotor tracking a 3D trajectory point.",
      tags=_TAGS)
def quadrotor_control_step(
    position: list[float],
    velocity: list[float],
    attitude: list[float],
    desired_position: list[float],
    desired_velocity: list[float] = (0.0, 0.0, 0.0),
    desired_acceleration: list[float] = (0.0, 0.0, 0.0),
    desired_yaw: float = 0.0,
    angular_velocity: list[float] = (0.0, 0.0, 0.0),
    mass: float = 0.2,
    gravity: float = 9.81,
    inertia: list[float] = (1.0, 1.0, 1.0),
    position_gains: list[float] | None = None,
    velocity_gains: list[float] | None = None,
    attitude_gains: list[float] | None = None,
    attitude_rate_gains: list[float] | None = None,
    formulas: str = "corrected",
) -> QuadrotorControl:
    """One step of PythonRobotics' quadrotor trajectory-following controller.

    Thrust is the altitude PD plus feed-forward, divided by
    ``cos(roll)*cos(pitch)`` of the measured attitude so that its vertical
    component is what the altitude loop asked for whatever the tilt. The
    desired roll/pitch point the thrust along the commanded acceleration.

    Args:
        position: ``[x, y, z]`` [m], z up.
        velocity: ``[vx, vy, vz]`` [m/s].
        attitude: ``[roll, pitch, yaw]`` ZYX Euler angles [rad].
        desired_position: Trajectory position [m].
        desired_velocity: Trajectory velocity [m/s].
        desired_acceleration: Trajectory acceleration [m/s^2] (feed-forward).
        desired_yaw: Heading to hold [rad].
        angular_velocity: ``[roll, pitch, yaw]`` rates [rad/s], damped by
            ``attitude_rate_gains``.
        mass: Vehicle mass [kg].
        gravity: Gravitational acceleration [m/s^2].
        inertia: ``[Ixx, Iyy, Izz]`` [kg·m^2]; only scales
            ``angular_acceleration``.
        position_gains: ``[kp_x, kp_y, kp_z]`` [1/s^2]. ``None``:
            ``[4, 4, 1]``, or ``[0, 0, 1]`` with ``formulas="upstream"``
            (PythonRobotics never applies its x/y gains).
        velocity_gains: ``[kd_x, kd_y, kd_z]`` [1/s]. ``None``: ``[4, 4, 1]``,
            or ``[0, 0, 1]`` with ``formulas="upstream"``.
        attitude_gains: ``[kp_roll, kp_pitch, kp_yaw]``. ``None``:
            ``[25, 25, 25]``.
        attitude_rate_gains: ``[kd_roll, kd_pitch, kd_yaw]`` damping.
            ``None``: ``[7, 7, 7]``, or zeros with ``formulas="upstream"``
            (PythonRobotics has none).
        formulas: ``"corrected"``, or ``"upstream"`` for PythonRobotics'
            control law: thrust not compensated for tilt, small-angle desired
            roll/pitch with the wrong sign on the pitch's ``sin(yaw)`` term,
            and its gains (x/y open loop, no attitude damping) wherever a
            gain argument is ``None``.
    """
    upstream = _quadrotor.check_formulas(formulas)
    _quadrotor.check_positive(mass=mass, gravity=gravity)
    if not math.isfinite(desired_yaw):
        raise ValueError("desired_yaw must be finite")
    inertia_v = _quadrotor.vec3(inertia, "inertia", positive=True)
    gains = _quadrotor.resolve_gains(formulas, position_gains, velocity_gains, attitude_gains,
                                     attitude_rate_gains)
    thrust, torques, desired = _quadrotor.control(
        _quadrotor.vec3(position, "position"), _quadrotor.vec3(velocity, "velocity"),
        _quadrotor.vec3(attitude, "attitude"),
        _quadrotor.vec3(angular_velocity, "angular_velocity"),
        _quadrotor.vec3(desired_position, "desired_position"),
        _quadrotor.vec3(desired_velocity, "desired_velocity"),
        _quadrotor.vec3(desired_acceleration, "desired_acceleration"), float(desired_yaw),
        mass, gravity, *gains, upstream)
    return {"thrust": thrust, "torques": _floats(torques), "desired_attitude": _floats(desired),
            "angular_acceleration": _floats(torques / inertia_v)}


@tool(name="dynamics-control.quadrotor_simulate",
      summary="Simulate a quadrotor flying quintic segments around a closed 3D waypoint loop.",
      tags=_TAGS)
def quadrotor_simulate(
    waypoints: list[list[float]],
    segment_time: float = 5.0,
    dt: float = 0.1,
    laps: int = 2,
    mass: float = 0.2,
    gravity: float = 9.81,
    inertia: list[float] = (1.0, 1.0, 1.0),
    desired_yaw: float = 0.0,
    position_gains: list[float] | None = None,
    velocity_gains: list[float] | None = None,
    attitude_gains: list[float] | None = None,
    attitude_rate_gains: list[float] | None = None,
    initial_attitude: list[float] = (0.0, 0.0, 0.0),
    formulas: str = "corrected",
) -> QuadrotorSimulation:
    """PythonRobotics' quadrotor demo: rest-to-rest quintics between waypoints, tracked in closed loop.

    Args:
        waypoints: ``[[x, y, z], ...]`` [m], at least two; flown in order and
            back to the first. The vehicle starts at rest on the first.
        segment_time: Duration of each waypoint-to-waypoint quintic [s].
        dt: Control and integration period [s].
        laps: Times round the loop (PythonRobotics: 2).
        mass: Vehicle mass [kg].
        gravity: Gravitational acceleration [m/s^2].
        inertia: ``[Ixx, Iyy, Izz]`` [kg·m^2].
        desired_yaw: Heading to hold [rad].
        position_gains: ``[kp_x, kp_y, kp_z]``; ``None`` as for
            ``dynamics-control.quadrotor_control_step``.
        velocity_gains: ``[kd_x, kd_y, kd_z]``, likewise.
        attitude_gains: ``[kp_roll, kp_pitch, kp_yaw]``, likewise.
        attitude_rate_gains: ``[kd_roll, kd_pitch, kd_yaw]``, likewise.
        initial_attitude: ``[roll, pitch, yaw]`` at the start [rad]
            (PythonRobotics: level), e.g. to see a tilt disturbance rejected.
        formulas: ``"corrected"``, or ``"upstream"`` for PythonRobotics'
            control law and gains (see
            ``dynamics-control.quadrotor_control_step``) and its rotation
            matrix, whose vertical thrust component ignores roll.

    Each segment runs while ``t <= segment_time``, so it takes one step more
    than ``segment_time / dt``, as upstream.
    """
    upstream = _quadrotor.check_formulas(formulas)
    if not math.isfinite(desired_yaw):
        raise ValueError("desired_yaw must be finite")
    gains = _quadrotor.resolve_gains(formulas, position_gains, velocity_gains, attitude_gains,
                                     attitude_rate_gains)
    times, positions, attitudes, references = _quadrotor.simulate(
        waypoints, segment_time, dt, laps, mass, gravity,
        _quadrotor.vec3(inertia, "inertia", positive=True), float(desired_yaw),
        *gains, upstream, initial_attitude)
    # positions[k] is the state after step k, reference[k] the target at its start:
    # compare each position with the next target (the first waypoint after the last step).
    target = np.vstack([np.asarray(references)[1:], np.asarray(waypoints, dtype=float)[:1]])
    error = np.linalg.norm(np.asarray(positions) - target, axis=1)
    return {"time": _floats(times), "positions": _floats(positions),
            "attitudes": _floats(attitudes), "reference": _floats(references),
            "final_position": _floats(positions[-1]), "max_tracking_error": float(error.max()),
            "max_altitude_error": float(np.abs(np.asarray(positions)[:, 2] - target[:, 2]).max())}


@tool(name="dynamics-control.rocket_landing",
      summary="Fuel/time-optimal 6-DoF rocket powered-descent trajectory by successive convexification.",
      tags=_TAGS)
def rocket_landing(
    initial_state: list[float],
    final_state: list[float] | None = None,
    dry_mass: float = 2.2,
    max_thrust: float = 5.0,
    min_thrust: float = 0.3,
    max_gimbal: float = math.radians(20.0),
    max_tilt: float = math.radians(90.0),
    glideslope: float = math.radians(20.0),
    max_angular_rate: float = math.radians(60.0),
    gravity: float = 1.0,
    fuel_rate: float = 0.01,
    thrust_arm: float = 0.01,
    inertia: float = 0.01,
    time_guess: float = 10.0,
    nodes: int = 50,
    max_iterations: int = 30,
    weight_sigma: float = 1.0,
    weight_delta: float = 1e-3,
    weight_delta_sigma: float = 1e-1,
    weight_nu: float = 1e5,
    delta_tolerance: float = 1e-3,
    sigma_tolerance: float = 1e-3,
    nu_tolerance: float = 1e-7,
    free_initial_attitude: bool = True,
) -> RocketLanding:
    """Free-final-time 6-DoF powered landing (Szmuk & Acikmese) on PythonRobotics' rocket model.

    Args:
        initial_state: ``[m, rx, ry, rz, vx, vy, vz, q0, q1, q2, q3, wx, wy,
            wz]`` — wet mass, position and velocity in the inertial frame
            (x up), body←inertial quaternion (scalar first), body angular
            velocity [rad/s]. The quaternion is only a boundary condition
            when ``free_initial_attitude`` is False.
        final_state: Same layout; the mass entry is only an initial guess
            (final mass is free). Defaults to PythonRobotics' touchdown:
            the origin, upright, sinking at 0.1.
        dry_mass: Lower bound on the mass.
        max_thrust: Upper bound on the thrust magnitude.
        min_thrust: Lower bound on the thrust magnitude (linearised).
        max_gimbal: Largest angle between thrust and body x axis [rad].
        max_tilt: Largest angle between body x axis and vertical [rad].
        glideslope: Minimum elevation of the vehicle seen from the landing
            point [rad].
        max_angular_rate: Bound on the angular-velocity norm [rad/s].
        gravity: Gravitational acceleration, along inertial -x.
        fuel_rate: Mass flow per unit thrust.
        thrust_arm: Distance from the engine gimbal to the centre of mass.
        inertia: Moment of inertia (isotropic).
        time_guess: Initial guess of the time of flight.
        nodes: Number of trajectory nodes ``K`` (>= 3); cost grows quickly
            with it.
        max_iterations: Maximum successive-convexification iterations.
        weight_sigma: Objective weight on the time of flight.
        weight_delta: Initial trust-region weight (grows 1.5x per iteration).
        weight_delta_sigma: Weight on the change of the time of flight.
        weight_nu: Weight on the virtual control (dynamics slack).
        delta_tolerance: Converged when the trajectory change is below this …
        sigma_tolerance: … the time-of-flight change is below this …
        nu_tolerance: … and the virtual control is below this.
        free_initial_attitude: Leave the initial quaternion free
            (PythonRobotics) or pin it to ``initial_state``.

    Quantities are PythonRobotics' normalised ones (gravity 1, lengths of a
    few units, masses 2-3); use any consistent unit system. ``X``/``U`` are
    the optimised nodes; between nodes the thrust is linearly interpolated.
    """
    x_init = np.asarray(initial_state, dtype=float)
    if x_init.shape != (_rocket.N_X,) or not np.all(np.isfinite(x_init)):
        raise ValueError("initial_state must be 14 finite numbers [m, r(3), v(3), q(4), w(3)]")
    if final_state is None:
        x_final = np.zeros(_rocket.N_X)
        x_final[0], x_final[4], x_final[7] = dry_mass, -0.1, 1.0
    else:
        x_final = np.asarray(final_state, dtype=float)
        if x_final.shape != (_rocket.N_X,) or not np.all(np.isfinite(x_final)):
            raise ValueError("final_state must be 14 finite numbers [m, r(3), v(3), q(4), w(3)]")
    params = dict(dry_mass=dry_mass, max_thrust=max_thrust, min_thrust=min_thrust,
                  max_gimbal=max_gimbal, max_tilt=max_tilt, glideslope=glideslope,
                  max_angular_rate=max_angular_rate, gravity=gravity, fuel_rate=fuel_rate,
                  thrust_arm=thrust_arm, inertia=inertia, time_guess=time_guess,
                  weight_sigma=weight_sigma, weight_delta=weight_delta,
                  weight_delta_sigma=weight_delta_sigma, weight_nu=weight_nu,
                  delta_tolerance=delta_tolerance, sigma_tolerance=sigma_tolerance,
                  nu_tolerance=nu_tolerance)
    for name, value in params.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be > 0")
    if x_init[0] <= dry_mass:
        raise ValueError("the initial mass must exceed dry_mass")
    if min_thrust >= max_thrust:
        raise ValueError("min_thrust must be below max_thrust")
    if max_gimbal >= math.pi / 2 or glideslope >= math.pi / 2 or max_tilt > math.pi:
        raise ValueError("max_gimbal and glideslope must be < pi/2 and max_tilt <= pi")
    if int(nodes) != nodes or nodes < 3:
        raise ValueError("nodes must be an integer >= 3")
    if int(max_iterations) != max_iterations or max_iterations < 0:
        raise ValueError("max_iterations must be an integer >= 0")
    params.update(nodes=int(nodes), max_iterations=int(max_iterations),
                  free_initial_attitude=bool(free_initial_attitude))

    out = _rocket.solve(x_init, x_final, params)
    return {"ok": out["ok"], "converged": out["converged"], "X": _floats(out["X"].T),
            "U": _floats(out["U"].T),
            "time": _floats(np.linspace(0.0, out["sigma"], int(nodes))),
            "sigma": float(out["sigma"]), "iterations": int(out["iterations"]),
            "delta_norm": float(out["delta_norm"]), "sigma_norm": float(out["sigma_norm"]),
            "nu_norm": float(out["nu_norm"]), "reason": out["reason"]}


@tool(name="dynamics-control.bipedal_planner",
      summary="Biped centre-of-mass trajectory and adjusted footsteps from a linear inverted pendulum walking pattern.",
      tags=_TAGS)
def bipedal_planner(
    footsteps: list[list[float]],
    com_state: list[float] = (0.0, 0.0, 0.01, 0.0),
    z_c: float = 0.8,
    t_sup: float = 0.8,
    a: float = 10.0,
    b: float = 1.0,
    gravity: float = 9.8,
    time_split: int = 100,
    sample_every: int = 10,
    initial_foot: list[float] = (0.0, 0.0),
    walk_primitive: str = "corrected",
    com_integration: str = "analytic",
) -> BipedalPlan:
    """Kajita's LIPM walking pattern with footstep modification.

    Args:
        footsteps: ``[[step_x, step_y, heading], ...]`` — for each step, the
            forward stride [m], the lateral foot spacing [m] (positive; the
            side alternates, first step to +y) and the heading of the step
            [rad].
        com_state: ``[x, x_dot, y, y_dot]`` of the centre of mass at the
            start [m, m/s].
        z_c: Constant CoM height [m].
        t_sup: Support (step) period [s].
        a: Weight on the CoM position error at the end of a step.
        b: Weight on the CoM velocity error at the end of a step.
        gravity: Gravitational acceleration [m/s^2].
        time_split: Sub-steps per support period (the CoM sampling grid, and
            the Euler step of ``com_integration="upstream"``).
        sample_every: Keep one CoM sample every this many sub-steps.
        initial_foot: ``[x, y]`` of the first support foot [m].
        walk_primitive: ``"corrected"``, or ``"upstream"`` for
            PythonRobotics' terminal velocity, which is rotated by the
            heading twice (same result while every heading is 0).
        com_integration: ``"analytic"`` for the exact pendulum solution over
            each support phase, or ``"upstream"`` for PythonRobotics'
            explicit Euler, which drifts from it (millimetres to centimetres
            at ``time_split=100``).

    ``modified_footsteps[i]`` is where the foot is actually placed for
    support phase ``i``; the CoM trajectory covers ``len(footsteps)``
    phases, the last placement is computed but not walked on.
    """
    times, com, final, reference, modified = _bipedal.walk(
        footsteps, com_state, z_c, t_sup, a, b, gravity, time_split, sample_every,
        initial_foot, walk_primitive, com_integration)
    return {"com_trajectory": _floats(com), "time": _floats(times),
            "final_com_state": _floats(final), "reference_footsteps": _floats(reference),
            "modified_footsteps": _floats(modified)}
