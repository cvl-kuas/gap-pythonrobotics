"""trajectory-generation tool bundle — trajectory generators from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_frenet.py``,
``_eta3_trajectory.py``, ``_dmp.py``, ``_elastic_bands.py`` and ``_pso.py``
(shared curve helpers in ``_curves.py``). Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _dmp, _elastic_bands, _eta3_trajectory, _frenet, _pso

_TAGS = ("planning", "trajectory", "cpu")


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _point(value, name: str) -> np.ndarray:
    p = np.asarray(value, dtype=float)
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be a finite [x, y] point")
    return p


# -- Frenet optimal trajectory ----------------------------------------------

class FrenetTrajectory(TypedDict):
    found: bool  # True iff a candidate passed every check and has at least two points on the course
    path: list[list[float]]  # [[x, y], ...] of the best candidate [m], one point per dt; path[0] is the current position
    yaw: list[float]  # heading at each point [rad]; at a standstill sample the direction the path arrives/leaves in
    curvature: list[float]  # path curvature at each point [1/m]; at a standstill sample that of d_dd carried from the nearest moving sample
    speed: list[float]  # Cartesian speed at each point [m/s]
    accel: list[float]  # Cartesian tangential acceleration at each point [m/s^2]
    time: list[float]  # time of each point from now [s]
    s: list[float]  # arc length along the reference [m]
    s_d: list[float]  # ds/dt [m/s]
    s_dd: list[float]  # d2s/dt2 [m/s^2]
    d: list[float]  # lateral offset, positive to the left of the reference [m]
    d_d: list[float]  # dd/ds [-]
    d_dd: list[float]  # d2d/ds2 [1/m]
    cost: float  # cost of the best candidate (0.0 when none)
    n_candidates: int  # candidates sampled
    n_feasible: int  # candidates that passed every check
    n_rejected_speed: int  # candidates over max_speed
    n_rejected_accel: int  # candidates over max_accel (and under max_speed)
    n_rejected_curvature: int  # candidates over max_curvature (and under the limits above)
    n_rejected_collision: int  # candidates within robot_radius of an obstacle (and under the limits above)
    course_length: float  # length of the reference spline [m]
    reason: str  # "ok", or why no trajectory was returned


@tool(name="trajectory-generation.frenet_optimal",
      summary="One cycle of Frenet-frame optimal trajectory sampling along a reference path around obstacle points.",
      tags=_TAGS)
def frenet_optimal(
    reference: list[list[float]],
    s: float = 0.0,
    speed: float = 10.0 / 3.6,
    accel: float = 0.0,
    d: float = 0.0,
    d_d: float = 0.0,
    d_dd: float = 0.0,
    obstacles: list[list[float]] | None = None,
    target_speed: float = 30.0 / 3.6,
    robot_radius: float = 2.0,
    lateral_mode: str = "high_speed",
    longitudinal_mode: str = "velocity_keeping",
    max_speed: float = 50.0 / 3.6,
    max_accel: float = 5.0,
    max_curvature: float = 1.0,
    max_road_width: float = 7.0,
    d_road_w: float = 1.0,
    dt: float = 0.2,
    max_t: float = 5.0,
    min_t: float = 4.0,
    d_t_s: float = 5.0 / 3.6,
    n_s_sample: int = 1,
    stop_s: float = 25.0,
    d_s: float = 2.0,
    n_stop_s_sample: int = 4,
    k_j: float = 0.1,
    k_t: float = 0.1,
    k_s_dot: float = 1.0,
    k_d: float = 1.0,
    k_s: float = 1.0,
    k_lat: float = 1.0,
    k_lon: float = 1.0,
    sampling: str = "closed",
    collision_check: str = "segment",
    standstill: str = "limit",
) -> FrenetTrajectory:
    """Sample quintic/quartic Frenet trajectories and return the cheapest feasible one.

    One planning cycle, stateless. To drive along the reference, execute the
    step to index 1 and call again with ``s=out["s"][1]``,
    ``speed=out["s_d"][1]``, ``accel=out["s_dd"][1]``, ``d=out["d"][1]``,
    ``d_d=out["d_d"][1]``, ``d_dd=out["d_dd"][1]``.

    Args:
        reference: ``[[x, y], ...]`` waypoints [m]; a cubic spline through
            them is the reference line (arc length ``s``, offset ``d``).
        s: Current arc length along the reference [m].
        speed: Current ds/dt [m/s].
        accel: Current d2s/dt2 [m/s^2].
        d: Current lateral offset, positive left [m].
        d_d: Current dd/ds [-] (derivative with respect to ``s``, not time).
        d_dd: Current d2d/ds2 [1/m].
        obstacles: ``[[x, y], ...]`` obstacle points [m].
        target_speed: Speed to keep (``velocity_keeping``) [m/s].
        robot_radius: The path collides where it comes within this distance
            of an obstacle [m] (see ``collision_check``).
        lateral_mode: ``"high_speed"`` (d as a quintic of time) or
            ``"low_speed"`` (d as a quintic of arc length).
        longitudinal_mode: ``"velocity_keeping"`` or
            ``"merging_and_stopping"`` (stop at ``stop_s``).
        max_speed: Speed limit [m/s].
        max_accel: Acceleration limit [m/s^2].
        max_curvature: Curvature limit [1/m].
        max_road_width: Lateral offsets are sampled in
            ``[-max_road_width, max_road_width]`` [m] (see ``sampling``).
        d_road_w: Lateral sampling step [m].
        dt: Time step of the trajectory [s]; also the horizon sampling step.
        max_t: Horizons are sampled in ``[min_t, max_t]`` [s] (see
            ``sampling``).
        min_t: Shortest prediction horizon [s].
        d_t_s: Target-speed sampling step [m/s].
        n_s_sample: Target speeds are sampled ``n_s_sample`` steps below
            and above ``target_speed`` (see ``sampling``).
        stop_s: Arc length to stop at (``merging_and_stopping``) [m].
        d_s: Stop-point sampling step [m].
        n_stop_s_sample: Stop points are sampled this many steps before
            and beyond ``stop_s`` (see ``sampling``).
        k_j: Cost weight on squared jerk.
        k_t: Cost weight on the horizon.
        k_s_dot: Cost weight on the final speed error (``velocity_keeping``).
        k_d: Cost weight on the final squared lateral offset.
        k_s: Cost weight on the final stop-position error
            (``merging_and_stopping``).
        k_lat: Weight of the lateral cost.
        k_lon: Weight of the longitudinal cost.
        sampling: ``"closed"`` (default) samples both ends of every range:
            offsets ``k * d_road_w`` within ``[-max_road_width,
            max_road_width]`` plus the two road edges, horizons ``min_t``,
            ``min_t + dt``, ... plus ``max_t``, ``2 * n + 1`` target speeds
            or stop points centred on the target, and trajectory times up to
            and including the horizon. ``"upstream"`` reproduces
            PythonRobotics' half-open ``numpy.arange`` grids, which leave
            out the upper end of each range (see the SKILL.md gotcha).
        collision_check: ``"segment"`` (default) rejects a candidate when a
            straight chord between consecutive samples comes within
            ``robot_radius`` of an obstacle; ``"upstream"`` tests the
            samples only.
        standstill: How ``lateral_mode="high_speed"`` turns its time
            polynomial into ``d_d``/``d_dd`` (and so yaw and curvature)
            where ``ds/dt`` is zero, e.g. at the last sample of a stop or
            the first one when setting off from rest. ``"limit"``
            (default): ``d_d`` is the limit of ``(dd/dt) / (ds/dt)``, so
            the heading is the direction the path arrives or leaves in,
            and ``d_dd`` (which has no finite limit) is carried over from
            the nearest moving sample; a candidate that slides sideways
            without moving along the reference is rejected. ``"upstream"``
            reproduces PythonRobotics' ``1 / (ds/dt + 1e-6)``, which
            returns ``d_d = 0`` and noise for ``d_dd`` there (see the
            SKILL.md gotcha). No effect in ``"low_speed"`` mode.
    """
    params = dict(
        target_speed=_finite(target_speed, "target_speed"), robot_radius=float(robot_radius),
        lateral_mode=lateral_mode, longitudinal_mode=longitudinal_mode,
        max_speed=float(max_speed), max_accel=float(max_accel),
        max_curvature=float(max_curvature), max_road_width=float(max_road_width),
        d_road_w=float(d_road_w), dt=float(dt), max_t=float(max_t), min_t=float(min_t),
        d_t_s=float(d_t_s), n_s_sample=int(n_s_sample), stop_s=_finite(stop_s, "stop_s"),
        d_s=float(d_s), n_stop_s_sample=int(n_stop_s_sample), k_j=float(k_j), k_t=float(k_t),
        k_s_dot=float(k_s_dot), k_d=float(k_d), k_s=float(k_s), k_lat=float(k_lat),
        k_lon=float(k_lon), sampling=sampling, collision_check=collision_check,
        standstill=standstill)
    return _frenet.plan(reference, [s, speed, accel, d, d_d, d_dd],
                        [] if obstacles is None else obstacles, params)


class FrenetState(TypedDict):
    s_condition: list[float]  # [s, ds/dt, d2s/dt2] in [m, m/s, m/s^2]
    d_condition: list[float]  # [d, dd/ds, d2d/ds2] in [m, -, 1/m]; d is positive to the left of the reference


class CartesianState(TypedDict):
    x: float  # position x [m]
    y: float  # position y [m]
    yaw: float  # heading in [-pi, pi) [rad]
    curvature: float  # path curvature [1/m]
    speed: float  # speed [m/s]
    accel: float  # tangential acceleration [m/s^2]


@tool(name="trajectory-generation.cartesian_to_frenet",
      summary="Convert a Cartesian vehicle state to Frenet coordinates about a reference-line point.",
      tags=_TAGS)
def cartesian_to_frenet(
    x: float,
    y: float,
    yaw: float,
    speed: float,
    ref_s: float,
    ref_x: float,
    ref_y: float,
    ref_yaw: float,
    accel: float = 0.0,
    curvature: float = 0.0,
    ref_curvature: float = 0.0,
    ref_curvature_rate: float = 0.0,
) -> FrenetState:
    """Frenet state of a vehicle relative to its projection on the reference.

    Args:
        x: Vehicle position x [m].
        y: Vehicle position y [m].
        yaw: Vehicle heading [rad].
        speed: Vehicle speed [m/s].
        ref_s: Arc length of the reference point [m].
        ref_x: Reference point x [m]; must be the projection of the vehicle
            onto the reference line (the foot of the perpendicular).
        ref_y: Reference point y [m].
        ref_yaw: Reference heading at that point [rad].
        accel: Vehicle tangential acceleration [m/s^2].
        curvature: Curvature of the vehicle's path [1/m].
        ref_curvature: Reference curvature at that point [1/m].
        ref_curvature_rate: Reference curvature derivative d(kappa)/ds [1/m^2].
    """
    args = [_finite(v, n) for v, n in (
        (ref_s, "ref_s"), (ref_x, "ref_x"), (ref_y, "ref_y"), (ref_yaw, "ref_yaw"),
        (ref_curvature, "ref_curvature"), (ref_curvature_rate, "ref_curvature_rate"),
        (x, "x"), (y, "y"), (speed, "speed"), (accel, "accel"), (yaw, "yaw"),
        (curvature, "curvature"))]
    s_cond, d_cond = _frenet.cartesian_to_frenet(*args)
    return {"s_condition": [float(v) for v in s_cond], "d_condition": [float(v) for v in d_cond]}


@tool(name="trajectory-generation.frenet_to_cartesian",
      summary="Convert a Frenet state about a reference-line point to a Cartesian vehicle state.",
      tags=_TAGS)
def frenet_to_cartesian(
    s_condition: list[float],
    d_condition: list[float],
    ref_s: float,
    ref_x: float,
    ref_y: float,
    ref_yaw: float,
    ref_curvature: float = 0.0,
    ref_curvature_rate: float = 0.0,
) -> CartesianState:
    """Cartesian position, heading, curvature, speed and acceleration of a Frenet state.

    Args:
        s_condition: ``[s, ds/dt, d2s/dt2]`` [m, m/s, m/s^2].
        d_condition: ``[d, dd/ds, d2d/ds2]`` [m, -, 1/m] (derivatives with
            respect to ``s``).
        ref_s: Arc length of the reference point [m]; must equal
            ``s_condition[0]``.
        ref_x: Reference point x [m].
        ref_y: Reference point y [m].
        ref_yaw: Reference heading at that point [rad].
        ref_curvature: Reference curvature at that point [1/m].
        ref_curvature_rate: Reference curvature derivative d(kappa)/ds [1/m^2].
    """
    sc = np.asarray(s_condition, dtype=float)
    dc = np.asarray(d_condition, dtype=float)
    if sc.shape != (3,) or dc.shape != (3,) or not (np.all(np.isfinite(sc)) and np.all(np.isfinite(dc))):
        raise ValueError("s_condition and d_condition must each be three finite numbers")
    ref = [_finite(v, n) for v, n in ((ref_x, "ref_x"), (ref_y, "ref_y"), (ref_yaw, "ref_yaw"),
                                      (ref_curvature, "ref_curvature"),
                                      (ref_curvature_rate, "ref_curvature_rate"))]
    if abs(_finite(ref_s, "ref_s") - sc[0]) >= 1.0e-6:
        raise ValueError("The reference point s and s_condition[0] don't match")
    if abs(1.0 - ref[3] * dc[0]) < 1e-12:
        raise ValueError("point is at the reference's centre of curvature (1 - kappa_r * d = 0)")
    x, y, yaw, kappa, v, a = _frenet.frenet_to_cartesian(*ref, sc[1], sc[2], dc[0], dc[1], dc[2])
    return {"x": float(x), "y": float(y), "yaw": float(yaw), "curvature": float(kappa),
            "speed": float(v), "accel": float(a)}


# -- eta^3 spline trajectory --------------------------------------------------

class Eta3Trajectory(TypedDict):
    found: bool  # True iff the limits admit a profile over this path
    time: list[float]  # sample times, 0 .. total_time [s]
    path: list[list[float]]  # [[x, y], ...] position at each time [m]
    yaw: list[float]  # heading at each time [rad]
    v: list[float]  # linear speed at each time [m/s]
    omega: list[float]  # angular velocity at each time [rad/s]
    a: list[float]  # tangential acceleration at each time [m/s^2]
    s: list[float]  # arc length travelled at each time [m]
    curvature: list[float]  # path curvature at each time [1/m]
    total_time: float  # duration of the trajectory [s]
    total_length: float  # length of the path [m]
    peak_speed: float  # highest speed of the profile (max_vel, or less on a short path) [m/s]
    section_times: list[float]  # durations of the 7 profile sections [s]
    reason: str  # "ok", or why no profile exists


@tool(name="trajectory-generation.eta3_trajectory",
      summary="Time-parameterise an eta^3 spline through poses with a jerk-, acceleration- and speed-limited profile.",
      tags=_TAGS)
def eta3_trajectory(
    poses: list[list[float]],
    max_vel: float,
    eta: list[list[float]] | None = None,
    kappa: list[list[float]] | None = None,
    max_accel: float = 2.0,
    max_jerk: float = 5.0,
    initial_speed: float = 0.0,
    initial_accel: float = 0.0,
    dt: float = 0.1,
    n_points: int | None = None,
    velocity_profile: str = "corrected",
) -> Eta3Trajectory:
    """Eta^3 spline path with a seven-section velocity profile ending at rest.

    Args:
        poses: ``[[x, y, yaw], ...]`` poses the path passes through [m, rad];
            one eta^3 segment joins each consecutive pair.
        max_vel: Speed limit [m/s].
        eta: Per segment, six shaping parameters ``[eta1 .. eta6]``; defaults
            to ``[c, c, 0, 0, 0, 0]`` with ``c`` the segment's chord length.
        kappa: Per segment ``[kappa_start, dkappa_start, kappa_end,
            dkappa_end]`` (curvature [1/m] and its arc-length derivative);
            defaults to zeros.
        max_accel: Acceleration limit [m/s^2].
        max_jerk: Jerk limit [m/s^3].
        initial_speed: Speed at the first pose [m/s], in ``[0, max_vel]``.
        initial_accel: Acceleration at the first pose [m/s^2], in
            ``[0, max_accel]``.
        dt: Largest spacing of the time samples [s]; the samples are evenly
            spaced and end exactly at ``total_time``.
        n_points: Number of samples instead of ``dt`` (upstream's demos use
            101 or 1001).
        velocity_profile: ``"corrected"`` (default) or ``"upstream"`` to
            reproduce upstream's profile including its errors (see Gotchas).
    """
    return _eta3_trajectory.trajectory(
        poses, eta, kappa, float(max_vel), float(initial_speed), float(initial_accel),
        float(max_accel), float(max_jerk), float(dt), n_points, velocity_profile)


# -- dynamic movement primitives ----------------------------------------------

class DmpModel(TypedDict):
    weights: list[list[float]]  # forcing-term weights, one row of n_basis values per dimension
    n_basis: int  # number of Gaussian basis functions
    dt: float  # time step of the demonstration [s]
    duration: float  # duration of the demonstration [s]
    n_samples: int  # number of demonstration samples
    start: list[float]  # first demonstration sample
    goal: list[float]  # last demonstration sample
    scaling: str  # forcing-term scaling the weights were fitted with; pass it to dmp_rollout
    fit_rmse: float  # RMS residual of the least-squares fit of the forcing term


class DmpRollout(TypedDict):
    path: list[list[float]]  # [[x, y, ...], ...] positions, path[0] is start
    time: list[float]  # time of each position [s]
    goal_error: float  # distance from the last position to goal


@tool(name="trajectory-generation.dmp_fit",
      summary="Fit dynamic-movement-primitive weights to a demonstrated trajectory.",
      tags=_TAGS)
def dmp_fit(
    demonstration: list[list[float]],
    duration: float,
    n_basis: int = 10,
    spring_constant: float = 156.25,
    damping: float = 25.0,
    dt: float | None = None,
    scaling: str = "goal_start",
) -> DmpModel:
    """Learn the forcing term that makes a spring-damper system retrace a demonstration.

    Args:
        demonstration: ``[[x, y, ...], ...]`` evenly sampled positions (any
            number of dimensions, at least 3 samples).
        duration: Time the demonstration covers [s].
        n_basis: Number of Gaussian basis functions per dimension.
        spring_constant: Virtual spring constant K.
        damping: Virtual damper coefficient B (``2 * sqrt(K)`` is critical).
        dt: Sample spacing [s]; defaults to ``duration / len(demonstration)``.
        scaling: ``"goal_start"`` (upstream): the forcing term is scaled by
            ``goal - start``, so a replay towards a farther goal stretches the
            motion; every dimension must then start and end at different
            values. ``"none"``: unscaled, the shape is replayed at its
            demonstrated size plus the spring's smooth response to the goal
            change; allows dimensions that return to their start.
    """
    weights, dt_used = _dmp.fit(demonstration, float(duration), int(n_basis),
                                float(spring_constant), float(damping), dt, scaling)
    data = np.asarray(demonstration, dtype=float)
    # residual of the fit, evaluated by replaying the forcing term;
    # replay[k] is the state at t = k dt, like data[k] (replay[1:] would lag one step)
    _, replay = _dmp.rollout(weights, data[0], data[-1], float(duration), dt_used, len(data),
                             float(spring_constant), float(damping), scaling)
    rmse = float(np.sqrt(np.mean(np.sum((replay[:-1] - data) ** 2, axis=1))))
    return {"weights": weights.tolist(), "n_basis": int(n_basis), "dt": dt_used,
            "duration": float(duration), "n_samples": int(len(data)),
            "start": data[0].tolist(), "goal": data[-1].tolist(), "fit_rmse": rmse,
            "scaling": scaling}


@tool(name="trajectory-generation.dmp_rollout",
      summary="Replay fitted dynamic-movement-primitive weights between a new start and goal.",
      tags=_TAGS)
def dmp_rollout(
    weights: list[list[float]],
    start: list[float],
    goal: list[float],
    duration: float,
    dt: float,
    n_steps: int | None = None,
    spring_constant: float = 156.25,
    damping: float = 25.0,
    scaling: str = "goal_start",
) -> DmpRollout:
    """Integrate the DMP from ``start`` towards ``goal`` over ``duration``.

    Args:
        weights: ``weights`` from ``trajectory-generation.dmp_fit``.
        start: Start position, one value per weight row.
        goal: Goal position, one value per weight row.
        duration: Time to travel from start to goal [s]; stretches or
            compresses the demonstrated motion.
        dt: Integration step [s]; use the ``dt`` returned by ``dmp_fit``.
        n_steps: Number of steps; defaults to ``ceil(duration / dt)``.
            Upstream always uses the demonstration's ``n_samples``.
        spring_constant: Virtual spring constant K used for the fit.
        damping: Virtual damper coefficient B used for the fit.
        scaling: The ``scaling`` the weights were fitted with.
    """
    time, positions = _dmp.rollout(weights, start, goal, float(duration), float(dt), n_steps,
                                   float(spring_constant), float(damping), scaling)
    error = float(np.linalg.norm(positions[-1] - np.asarray(goal, dtype=float)))
    return {"path": positions.tolist(), "time": time.tolist(), "goal_error": error}


# -- elastic bands ---------------------------------------------------------------

class ElasticBand(TypedDict):
    collision_free: bool  # True iff every band point lies in a free cell
    path: list[list[float]]  # [[x, y], ...] bubble centres, first and last are the initial path's ends [cells]
    radii: list[float]  # bubble radius at each path point [cells]
    min_clearance: float  # smallest signed distance from a path point to an obstacle [cells]
    length: float  # length of the path [cells]
    iterations: int  # band updates performed
    reason: str  # "ok", or why the band is not collision free


@tool(name="trajectory-generation.elastic_bands",
      summary="Deform a rough 2D path into a smooth, obstacle-clearing one with an elastic band of bubbles.",
      tags=_TAGS)
def elastic_bands(
    initial_path: list[list[float]],
    obstacles: list[list[float]] | None = None,
    occupancy_grid: list[list[int]] | None = None,
    grid_size: list[int] | None = None,
    obstacle_size: int = 30,
    rho0: float = 20.0,
    kc: float = 0.05,
    kr: float = -0.1,
    overlap_factor: float = 0.7,
    step_size: float = 3.0,
    max_bubble_radius: float = 100.0,
    min_bubble_radius: float = 10.0,
    max_iterations: int = 50,
    tolerance: float = 0.0,
    tangential_projection: str = "vector",
) -> ElasticBand:
    """Elastic band on a grid map. All lengths are in grid cells.

    Args:
        initial_path: ``[[x, y], ...]`` rough path [cells]; its ends stay fixed.
        obstacles: ``[[x, y], ...]`` obstacle centres [cells]; each becomes an
            ``obstacle_size`` square. Use this or ``occupancy_grid``.
        occupancy_grid: ``grid[ix][iy]`` non-zero where occupied; cell
            ``(ix, iy)`` covers ``[ix, ix+1) x [iy, iy+1)``.
        grid_size: ``[nx, ny]`` map size [cells] when ``obstacles`` is used;
            default ``[500, 500]``.
        obstacle_size: Side of the square drawn around each obstacle point [cells].
        rho0: Clearance below which the repulsive force acts [cells].
        kc: Contraction force gain.
        kr: Repulsive force gain (negative pushes away from obstacles).
        overlap_factor: Neighbouring bubbles must be within
            ``overlap_factor * (r_i + r_j)``; bubbles are inserted or removed
            to keep it so.
        step_size: Finite-difference step for the clearance gradient [cells].
        max_bubble_radius: Upper clamp on a bubble's radius [cells].
        min_bubble_radius: Lower clamp on a bubble's radius [cells].
        max_iterations: Number of band updates.
        tolerance: Stop early when no bubble moved more than this [cells] and
            none was inserted or removed; ``0`` always runs ``max_iterations``.
        tangential_projection: ``"vector"`` (default) or ``"upstream"`` (see
            Gotchas).
    """
    if (obstacles is None) == (occupancy_grid is None):
        raise ValueError("pass exactly one of obstacles and occupancy_grid")
    if occupancy_grid is not None:
        if grid_size is not None:
            raise ValueError("grid_size only applies to obstacles given as points")
        grid = np.asarray(occupancy_grid, dtype=float)
    else:
        size = [500, 500] if grid_size is None else list(grid_size)
        if len(size) != 2 or min(size) < 1:
            raise ValueError("grid_size must be [nx, ny] with positive entries")
        if obstacle_size < 1:
            raise ValueError("obstacle_size must be at least 1")
        pts = np.asarray(obstacles, dtype=float)
        if pts.size and (pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts))):
            raise ValueError("obstacles must be a list of finite [x, y] points")
        grid = _elastic_bands.occupancy_from_points(pts, size, obstacle_size)
    pos, radii, clearance, iterations = _elastic_bands.optimise(
        initial_path, grid, float(rho0), float(kc), float(kr), float(overlap_factor),
        float(step_size), float(min_bubble_radius), float(max_bubble_radius),
        int(max_iterations), float(tolerance), tangential_projection)
    free = bool(np.all(clearance > 0.0))
    return {"collision_free": free, "path": pos.tolist(), "radii": radii.tolist(),
            "min_clearance": float(clearance.min()),
            "length": float(np.sum(np.hypot(*np.diff(pos, axis=0).T))),
            "iterations": int(iterations),
            "reason": "ok" if free else
            f"{int(np.sum(clearance <= 0.0))} path point(s) still inside an obstacle "
            f"after {iterations} iterations"}


# -- particle swarm ------------------------------------------------------------

class SwarmPath(TypedDict):
    found: bool  # True iff the swarm's best position reached the goal and the path crosses no obstacle
    path: list[list[float]]  # [[x, y], ...] start, then the successive global-best positions [m]
    best_position: list[float]  # final global-best position [x, y] [m]
    best_cost: float  # fitness of the best position (distance to goal + obstacle penalties)
    iterations: int  # swarm iterations run
    cost_history: list[float]  # best fitness after each iteration
    length: float  # path length [m]
    reason: str  # "ok", or why found is False


@tool(name="trajectory-generation.particle_swarm",
      summary="Seek a goal among circular obstacles with a particle swarm and return the trail of its best position.",
      tags=_TAGS)
def particle_swarm(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]] | None = None,
    bounds: list[float] | None = None,
    n_particles: int = 15,
    max_iterations: int = 150,
    spawn_radius: float = 5.0,
    goal_tolerance: float = 1.0,
    w_start: float = 0.9,
    w_end: float = 0.4,
    c1: float = 1.5,
    c2: float = 1.5,
    max_velocity_fraction: float = 0.05,
    obstacle_penalty: float = 1000.0,
    clearance_margin: float = 5.0,
    clearance_gain: float = 50.0,
    seed: int | None = None,
) -> SwarmPath:
    """Particle swarm optimisation of "distance to goal + obstacle penalty".

    Args:
        start: ``[x, y]`` centre of the square the particles spawn in [m].
        goal: ``[x, y]`` target position [m].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` search space [m]; defaults to
            the bounding box of start, goal and obstacles grown by 10 m.
        n_particles: Swarm size.
        max_iterations: Iterations to run (the swarm never stops early).
        spawn_radius: Half-width of the spawn square around ``start`` [m].
        goal_tolerance: The best position must end within this distance of
            ``goal`` for ``found`` [m].
        w_start: Inertia weight at the first iteration.
        w_end: Inertia weight the linear decay ends at.
        c1: Cognitive coefficient (pull towards a particle's own best).
        c2: Social coefficient (pull towards the swarm's best).
        max_velocity_fraction: Per-step velocity limit as a fraction of the
            search-space extent on each axis.
        obstacle_penalty: Fitness penalty for a position inside an obstacle.
        clearance_margin: Positions closer than this to an obstacle's edge
            pay ``clearance_gain / (clearance + 0.1)`` [m].
        clearance_gain: Gain of the proximity penalty.
        seed: Seed of ``numpy.random.default_rng``; ``None`` is not
            reproducible.
    """
    s, g = _point(start, "start"), _point(goal, "goal")
    obs = np.zeros((0, 3)) if obstacles is None or len(obstacles) == 0 \
        else np.asarray(obstacles, dtype=float)
    if obs.ndim != 2 or obs.shape[1] != 3 or not np.all(np.isfinite(obs)) or np.any(obs[:, 2] < 0):
        raise ValueError("obstacles must be a list of finite [x, y, radius] circles, radius >= 0")
    if bounds is None:
        pts = np.vstack([s, g, obs[:, :2] - obs[:, 2:], obs[:, :2] + obs[:, 2:]])
        box = np.concatenate([pts.min(axis=0) - 10.0, pts.max(axis=0) + 10.0])
    else:
        box = np.asarray(bounds, dtype=float)
        if box.shape != (4,) or not np.all(np.isfinite(box)) or np.any(box[2:] <= box[:2]):
            raise ValueError("bounds must be [min_x, min_y, max_x, max_y] with max > min")
    if n_particles < 1 or max_iterations < 1:
        raise ValueError("n_particles and max_iterations must be at least 1")
    if spawn_radius < 0.0 or goal_tolerance < 0.0 or not max_velocity_fraction > 0.0:
        raise ValueError("spawn_radius and goal_tolerance must be >= 0, max_velocity_fraction > 0")

    trail, best, best_value, history = _pso.optimise(
        s, g, obs, box, int(n_particles), int(max_iterations), float(spawn_radius),
        float(w_start), float(w_end), float(c1), float(c2), float(max_velocity_fraction),
        float(obstacle_penalty), float(clearance_margin), float(clearance_gain), seed)
    pts = np.vstack([s, trail])
    pts = pts[np.concatenate(([True], np.any(np.diff(pts, axis=0) != 0.0, axis=1)))]
    crossing = int(np.sum(_pso.segments_hit(pts[:-1], pts[1:], obs))) if len(pts) > 1 else 0
    miss = float(np.linalg.norm(best - g))
    if miss > goal_tolerance:
        reason = (f"best position is {miss:.3g} m from the goal after {max_iterations} iterations "
                  f"(goal_tolerance {goal_tolerance:g} m)")
    elif crossing:
        reason = f"{crossing} segment(s) of the best-position trail cross an obstacle"
    else:
        reason = "ok"
    return {"found": reason == "ok", "path": pts.tolist(), "best_position": best.tolist(),
            "best_cost": float(best_value), "iterations": int(max_iterations),
            "cost_history": [float(v) for v in history],
            "length": float(np.sum(np.hypot(*np.diff(pts, axis=0).T))), "reason": reason}
