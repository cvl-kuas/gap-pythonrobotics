"""vehicle-planning tool bundle — car-like planners from PythonRobotics.

Thin typed ``@tool`` wrappers; Hybrid A* lives in ``_hybrid_a_star.py`` (with
a private copy of the Reeds-Shepp words in ``_reeds_shepp.py``), the model
predictive trajectory generator, lookup table and state lattice sampling in
``_trajectory.py``. Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _hybrid_a_star, _trajectory
from ._lookup_table import LOOKUP_TABLE

_TAGS = ("planning", "navigation", "cpu")


class HybridAStarPath(TypedDict):
    found: bool  # True iff a collision-free path reaching the goal pose was found
    path: list[list[float]]  # [[x, y], ...] rear-axle positions in metres, start → goal; [] when not found
    yaw: list[float]  # heading [rad] at each path sample, in [-pi, pi)
    directions: list[int]  # 1 = driving forward, -1 = reversing, per path sample
    length: float  # driven path length in metres (0.0 when not found)
    cost: float  # search cost of the path (length plus steering / reversing penalties)
    expanded: int  # number of search nodes expanded
    reason: str  # "ok", or why no path was returned


class GeneratedTrajectory(TypedDict):
    converged: bool  # True iff the terminal pose error dropped to cost_threshold
    params: list[float]  # [s, km, kf]: arc length [m], mid and final steering [rad] (last iterate when not converged)
    path: list[list[float]]  # [[x, y], ...] in the vehicle frame, from the origin; [] when not converged
    yaw: list[float]  # heading [rad] at each path sample
    final_error: float  # norm of [dx (m), dy (m), dyaw (rad)] between target and path end
    iterations: int  # Newton updates performed
    reason: str  # "ok", or why the optimisation stopped


class LookupTable(TypedDict):
    table: list[list[float]]  # rows [x, y, yaw, s, km, kf]: end pose reached and the parameters reaching it
    n_requested: int  # number of target states tried
    n_converged: int  # number that converged (rows added after the seed row)


class LatticePath(TypedDict):
    target: list[float]  # sampled terminal pose [x, y, yaw] in the vehicle frame
    params: list[float]  # optimised [s, km, kf]
    path: list[list[float]]  # [[x, y], ...] in the vehicle frame, from the origin
    yaw: list[float]  # heading [rad] at each path sample


class StateLattice(TypedDict):
    paths: list[LatticePath]  # one entry per terminal state whose trajectory converged
    n_requested: int  # number of terminal states sampled
    n_converged: int  # len(paths)


def _pose(value, name: str) -> list[float]:
    arr = np.asarray(value, dtype=float).ravel()
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite [x, y, yaw]")
    return [float(v) for v in arr]


def _xy(xs, ys) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in zip(xs, ys, strict=True)]


def _floats(values) -> list[float]:
    return [float(v) for v in values]


@tool(name="vehicle-planning.hybrid_a_star",
      summary="Collision-free car path between two poses with Hybrid A* (steering limit, reversing).",
      tags=_TAGS)
def hybrid_a_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    xy_resolution: float = 2.0,
    yaw_resolution: float = math.radians(15.0),
    motion_resolution: float = 0.1,
    n_steer: int = 20,
    wheelbase: float = 3.0,
    width: float = 2.0,
    front_length: float = 3.3,
    rear_length: float = 1.0,
    max_steer: float = 0.6,
    switch_back_cost: float = 100.0,
    back_cost: float = 5.0,
    steer_change_cost: float = 5.0,
    steer_cost: float = 1.0,
    heuristic_weight: float = 5.0,
    max_expansions: int | None = None,
) -> HybridAStarPath:
    """Hybrid A* for a rectangular car with a steering limit.

    Args:
        start: ``[x, y, yaw]`` of the rear-axle centre [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad]; reached exactly.
        obstacles: ``[[x, y], ...]`` obstacle points [m]. Their bounding box is
            the search area, so include the walls of the scene.
        xy_resolution: Search grid cell size [m]; a motion primitive is
            ``1.5 * xy_resolution`` long.
        yaw_resolution: Heading bin size of the search grid [rad].
        motion_resolution: Spacing of the path samples and of the collision
            checks [m].
        n_steer: Number of steering angles sampled in
            ``[-max_steer, max_steer]`` (straight ahead is always added).
        wheelbase: Rear to front axle distance [m].
        width: Vehicle width [m].
        front_length: Rear axle to front end [m].
        rear_length: Rear axle to back end [m].
        max_steer: Maximum steering angle [rad].
        switch_back_cost: Penalty for each forward/reverse change.
        back_cost: Cost per metre driven in reverse on the final Reeds-Shepp
            segment.
        steer_change_cost: Penalty per radian of steering change between
            consecutive segments.
        steer_cost: Penalty per radian of steering angle of a segment.
        heuristic_weight: Weight of the obstacle-aware distance heuristic
            (counted in grid cells).
        max_expansions: Stop with ``found: False`` after this many expanded
            nodes; ``None`` searches until the open set is empty.
    """
    start, goal = _pose(start, "start"), _pose(goal, "goal")
    obs = np.asarray(obstacles, dtype=float)
    if obs.ndim != 2 or obs.shape[1] != 2 or len(obs) == 0 or not np.all(np.isfinite(obs)):
        raise ValueError("obstacles must be a non-empty list of finite [x, y] points")
    if not xy_resolution > 0.0:
        raise ValueError("xy_resolution must be > 0")
    if not yaw_resolution > 0.0:
        raise ValueError("yaw_resolution must be > 0")
    if not 0.0 < motion_resolution <= 1.5 * xy_resolution:
        raise ValueError("motion_resolution must be in (0, 1.5 * xy_resolution]")
    if n_steer < 2:
        raise ValueError("n_steer must be >= 2")
    if max_expansions is not None and max_expansions < 0:
        raise ValueError("max_expansions must be >= 0")
    car = _hybrid_a_star.Car(wheelbase, width, front_length, rear_length, max_steer)
    planner = _hybrid_a_star.Planner(
        obs, xy_resolution, yaw_resolution, motion_resolution, int(n_steer), car,
        switch_back_cost, back_cost, steer_change_cost, steer_cost, heuristic_weight)
    xs, ys, yaws, dirs, cost, expanded, reason = planner.plan(start, goal, max_expansions)
    if xs is None:
        return {"found": False, "path": [], "yaw": [], "directions": [], "length": 0.0,
                "cost": 0.0, "expanded": expanded, "reason": reason}
    length = float(np.hypot(np.diff(xs), np.diff(ys)).sum())
    return {"found": True, "path": _xy(xs, ys), "yaw": _floats(yaws),
            "directions": [1 if d else -1 for d in dirs], "length": length, "cost": cost,
            "expanded": expanded, "reason": reason}


@tool(name="vehicle-planning.trajectory_generator",
      summary="Bicycle-model trajectory from the vehicle origin to a target pose (model predictive).",
      tags=_TAGS)
def trajectory_generator(
    target: list[float],
    k0: float = 0.0,
    initial_params: list[float] | None = None,
    v: float = 10.0 / 3.6,
    wheelbase: float = 1.0,
    ds: float = 0.1,
    max_iter: int = 100,
    cost_threshold: float = 0.1,
    sampling_distance: list[float] | None = None,
    yaw_jacobian: str = "wrapped",
) -> GeneratedTrajectory:
    """Model predictive trajectory generator (Newton iteration on ``[s, km, kf]``).

    Args:
        target: ``[x, y, yaw]`` target pose in the vehicle frame [m, m, rad]
            (the vehicle starts at the origin heading along +x).
        k0: Steering angle at the start [rad].
        initial_params: Initial guess ``[s, km, kf]``: arc length [m] and
            steering at the middle / end [rad]. Defaults to
            ``[hypot(x, y), 0, 0]``.
        v: Speed used to integrate the model [m/s]; it sets the time step
            ``ds / v`` and does not change the path shape.
        wheelbase: Wheelbase of the bicycle model [m].
        ds: Arc-length integration step [m].
        max_iter: Maximum Newton iterations.
        cost_threshold: Converged when the norm of
            ``[dx (m), dy (m), dyaw (rad)]`` at the path end is at most this.
        sampling_distance: Finite-difference steps ``[ds, dkm, dkf]`` of the
            Jacobian; defaults to upstream's ``[0.5, 0.02, 0.02]``.
        yaw_jacobian: ``"wrapped"`` wraps the yaw difference in the Jacobian;
            ``"upstream"`` reproduces PythonRobotics, which does not.
    """
    target = _pose(target, "target")
    if not math.isfinite(k0):
        raise ValueError("k0 must be finite")
    if initial_params is None:
        init = [math.hypot(target[0], target[1]), 0.0, 0.0]
    else:
        init = np.asarray(initial_params, dtype=float).ravel()
        if init.shape != (3,) or not np.all(np.isfinite(init)):
            raise ValueError("initial_params must be a finite [s, km, kf]")
    model = _trajectory.Model(wheelbase, ds, v, max_iter, cost_threshold,
                              sampling_distance or (0.5, 0.02, 0.02), yaw_jacobian)
    ok, p, (xs, ys, yaws), error, iterations, reason = model.optimize(target, float(k0), init)
    return {"converged": ok, "params": _floats(p.ravel()),
            "path": _xy(xs, ys) if ok else [], "yaw": _floats(yaws) if ok else [],
            "final_error": float(error), "iterations": iterations, "reason": reason}


@tool(name="vehicle-planning.lookup_table",
      summary="Table of trajectory parameters for a grid of target poses (seeds for state_lattice).",
      tags=_TAGS)
def lookup_table(
    x_values: list[float] | None = None,
    y_values: list[float] | None = None,
    yaw_values: list[float] | None = None,
    k0: float = 0.0,
    v: float = 10.0 / 3.6,
    wheelbase: float = 1.0,
    ds: float = 0.1,
    max_iter: int = 100,
    cost_threshold: float = 0.1,
    yaw_jacobian: str = "wrapped",
) -> LookupTable:
    """Lookup table generator of the model predictive trajectory generator.

    Solves one trajectory for every combination of the given target
    coordinates (yaw outermost, then y, then x), seeding each from the nearest
    row found so far. The defaults reproduce upstream's 80-state table; pass
    shorter lists for a quick table.

    Args:
        x_values: Target x coordinates [m]; default ``[10, 15, 20, 25]``.
        y_values: Target y coordinates [m]; default ``[0, 2, ..., 18]``.
        yaw_values: Target headings [rad]; default ``[radians(30), 0]``.
        k0: Steering angle at the start [rad].
        v: Model speed [m/s].
        wheelbase: Wheelbase [m].
        ds: Arc-length integration step [m].
        max_iter: Maximum Newton iterations per state.
        cost_threshold: Convergence threshold on the terminal pose error.
        yaw_jacobian: See ``vehicle-planning.trajectory_generator``.
    """
    xs = np.arange(10.0, 30.0, 5.0) if x_values is None else np.asarray(x_values, dtype=float)
    ys = np.arange(0.0, 20.0, 2.0) if y_values is None else np.asarray(y_values, dtype=float)
    if yaw_values is None:
        max_yaw = np.deg2rad(-30.0)
        yaws = np.arange(-max_yaw, max_yaw, max_yaw)  # upstream: [30 deg, 0]
    else:
        yaws = np.asarray(yaw_values, dtype=float)
    for name, arr in (("x_values", xs), ("y_values", ys), ("yaw_values", yaws)):
        if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a non-empty list of finite numbers")
    if not math.isfinite(k0):
        raise ValueError("k0 must be finite")
    model = _trajectory.Model(wheelbase, ds, v, max_iter, cost_threshold,
                              yaw_jacobian=yaw_jacobian)
    states = [[float(x), float(y), float(yaw)] for yaw in yaws for y in ys for x in xs]
    table = [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]  # upstream's seed row
    _trajectory.solve_states(model, states, float(k0), table, grow_table=True)
    return {"table": [_floats(row) for row in table], "n_requested": len(states),
            "n_converged": len(table) - 1}


@tool(name="vehicle-planning.state_lattice",
      summary="Fan of feasible trajectories to sampled terminal poses (state lattice planner).",
      tags=_TAGS)
def state_lattice(
    mode: str = "uniform_polar",
    k0: float = 0.0,
    nxy: int = 5,
    nh: int = 3,
    d: float = 20.0,
    a_min: float = -math.radians(45.0),
    a_max: float = math.radians(45.0),
    p_min: float = -math.radians(45.0),
    p_max: float = math.radians(45.0),
    ns: int = 100,
    goal_angle: float = 0.0,
    l_center: float = 10.0,
    l_heading: float = 0.0,
    l_width: float = 3.0,
    v_width: float = 1.0,
    lookup_table: list[list[float]] | None = None,
    v: float = 10.0 / 3.6,
    wheelbase: float = 1.0,
    ds: float = 0.1,
    max_iter: int = 100,
    cost_threshold: float = 0.1,
    single_heading: str = "centre",
    yaw_jacobian: str = "wrapped",
) -> StateLattice:
    """State lattice planner: sample terminal poses, solve a trajectory to each.

    Args:
        mode: ``"uniform_polar"`` (positions evenly spread on an arc),
            ``"biased_polar"`` (positions on the arc concentrated towards
            ``goal_angle``) or ``"lane"`` (positions across a lane).
        k0: Steering angle at the start [rad].
        nxy: Number of terminal positions (>= 2).
        nh: Polar modes: number of headings per position.
        d: Polar modes: distance of the terminal positions [m]. Lane mode:
            their longitudinal position [m].
        a_min: Polar modes: smallest bearing of the terminal positions [rad].
        a_max: Polar modes: largest bearing [rad].
        p_min: Polar modes: smallest heading offset from the bearing [rad].
        p_max: Polar modes: largest heading offset [rad].
        ns: Biased mode: number of bins of the bias distribution (>= 3).
        goal_angle: Biased mode: bearing the samples concentrate on [rad].
        l_center: Lane mode: lateral position of the lane centre [m].
        l_heading: Lane mode: lane heading [rad].
        l_width: Lane mode: lane width [m].
        v_width: Lane mode: vehicle width [m]; samples span
            ``l_width - v_width``.
        lookup_table: Rows ``[x, y, yaw, s, km, kf]`` used as initial guesses
            (from ``vehicle-planning.lookup_table``); defaults to upstream's
            table, generated for ``wheelbase=1``, ``k0=0``.
        v: Model speed [m/s].
        wheelbase: Wheelbase [m].
        ds: Arc-length integration step [m].
        max_iter: Maximum Newton iterations per terminal state.
        cost_threshold: Convergence threshold on the terminal pose error.
        single_heading: Heading offset when ``nh == 1``: ``"centre"`` is
            ``(p_min + p_max) / 2``; ``"upstream"`` reproduces PythonRobotics'
            ``(p_max - p_min) / 2``.
        yaw_jacobian: See ``vehicle-planning.trajectory_generator``.
    """
    if mode not in ("uniform_polar", "biased_polar", "lane"):
        raise ValueError('mode must be "uniform_polar", "biased_polar" or "lane"')
    if single_heading not in ("centre", "upstream"):
        raise ValueError('single_heading must be "centre" or "upstream"')
    if nxy < 2:
        raise ValueError("nxy must be >= 2")
    scalars = (k0, d, a_min, a_max, p_min, p_max, goal_angle, l_center, l_heading, l_width,
               v_width)
    if not all(math.isfinite(val) for val in scalars):
        raise ValueError("sampling parameters must be finite")
    if mode == "lane":
        states = _trajectory.lane_states(l_center, l_heading, l_width, v_width, d, nxy)
    else:
        if nh < 1:
            raise ValueError("nh must be >= 1")
        if not d > 0.0:
            raise ValueError("d must be > 0")
        if mode == "uniform_polar":
            states = _trajectory.uniform_polar_states(nxy, nh, d, a_min, a_max, p_min, p_max,
                                                      single_heading)
        else:
            if ns < 3:
                raise ValueError("ns must be >= 3")
            states = _trajectory.biased_polar_states(goal_angle, ns, nxy, nh, d, a_min, a_max,
                                                     p_min, p_max, single_heading)
    table = _trajectory.check_table(LOOKUP_TABLE if lookup_table is None else lookup_table)
    model = _trajectory.Model(wheelbase, ds, v, max_iter, cost_threshold,
                              yaw_jacobian=yaw_jacobian)
    solved = _trajectory.solve_states(model, states, float(k0), table)
    paths: list[LatticePath] = [
        {"target": _floats(state), "params": _floats(p.ravel()), "path": _xy(xs, ys),
         "yaw": _floats(yaws)}
        for state, p, (xs, ys, yaws) in solved]
    return {"paths": paths, "n_requested": len(states), "n_converged": len(paths)}
