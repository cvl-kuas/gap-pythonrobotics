"""sampling-planning tool bundle — sampling-based 2D planners from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_rrt.py``, ``_prm.py``,
``_steer_rrt.py`` (Dubins / Reeds-Shepp / LQR steering), ``_lqr.py``,
``_bit_star.py`` and ``_closed_loop.py``, collision checking and shortcut
smoothing in ``_collision.py``. Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _bit_star, _closed_loop, _collision, _lqr, _prm, _rrt, _steer_rrt

_TAGS = ("planning", "navigation", "cpu")


class SampledPath(TypedDict):
    found: bool  # True iff a collision-free path from start to goal was found
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal; [] when not found
    length: float  # path length in metres (0.0 when not found)
    iterations: int  # sampling iterations run (prm: road-map nodes expanded by Dijkstra)
    reason: str  # "ok", or why no path was returned


class SmoothedPath(TypedDict):
    path: list[list[float]]  # [[x, y], ...] in metres; same first and last point as the input
    length: float  # smoothed path length in metres
    original_length: float  # input path length in metres
    collision_free: bool  # True iff every segment of the returned path clears every obstacle


def _fail(reason: str, iterations: int = 0) -> SampledPath:
    return {"found": False, "path": [], "length": 0.0, "iterations": iterations,
            "reason": reason}


def _ok(path, iterations: int) -> SampledPath:
    path = _collision.dedupe(path)
    return {"found": True, "path": path, "length": _collision.path_length(path),
            "iterations": int(iterations), "reason": "ok"}


def _point(value, name: str) -> np.ndarray:
    p = np.asarray(value, dtype=float)
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be a finite [x, y]")
    return p


def _bounds(bounds) -> list[float]:
    b = np.asarray(bounds, dtype=float)
    if b.shape != (4,) or not np.all(np.isfinite(b)):
        raise ValueError("bounds must be [min_x, min_y, max_x, max_y]")
    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError("bounds must satisfy min < max")
    return [float(v) for v in b]


def _blocked(start, goal, centres, radii, bounds) -> str | None:
    """Reason the query is unsolvable before any sampling, or None."""
    for p in (start, goal):
        if not (bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]):
            return "start or goal is outside the bounds"
    if not _collision.point_free(start, centres, radii):
        return "start is inside an inflated obstacle"
    if not _collision.point_free(goal, centres, radii):
        return "goal is inside an inflated obstacle"
    return None


def _check_tree_args(expand_dis, max_iter, goal_sample_rate, smooth_iterations,
                     path_resolution=None) -> None:
    if expand_dis <= 0:
        raise ValueError("expand_dis must be > 0")
    if path_resolution is not None and not 0 < path_resolution <= expand_dis:
        raise ValueError("path_resolution must be > 0 and <= expand_dis")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if not 0 <= goal_sample_rate <= 100:
        raise ValueError("goal_sample_rate must be in [0, 100] percent")
    if smooth_iterations < 0:
        raise ValueError("smooth_iterations must be >= 0")


def _plan_tree(planner, start, goal, obstacles, bounds, robot_radius, seed, smooth,
               smooth_iterations, **kwargs) -> SampledPath:
    start, goal = _point(start, "start"), _point(goal, "goal")
    bounds = _bounds(bounds)
    centres, radii = _collision.inflate(obstacles, robot_radius)
    reason = _blocked(start, goal, centres, radii, bounds)
    if reason:
        return _fail(reason)
    rng = np.random.default_rng(seed)
    path, iterations = planner(start, goal, centres, radii, bounds, rng=rng, **kwargs)
    if path is None:
        return _fail(f"no path found within {iterations} iterations", iterations)
    if smooth:
        path = _collision.shortcut(path, centres, radii, smooth_iterations, rng)
    return _ok(path, iterations)


@tool(name="sampling-planning.rrt",
      summary="2D path around circular obstacles with a rapidly-exploring random tree (RRT).",
      tags=_TAGS)
def rrt(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    expand_dis: float = 3.0,
    path_resolution: float = 0.5,
    goal_sample_rate: int = 5,
    max_iter: int = 500,
    robot_radius: float = 0.0,
    seed: int | None = None,
    smooth: bool = False,
    smooth_iterations: int = 1000,
    sampler: str = "uniform",
) -> SampledPath:
    """RRT: grow a random tree from ``start`` until it can be joined to ``goal``.

    Fast and feasible, not optimal — the raw path zigzags; pass
    ``smooth=True`` to shortcut it.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the path
            stays inside it, so start and goal must be inside too.
        expand_dis: Maximum length of one tree extension [m].
        path_resolution: Step along an extension [m]; node positions are
            whole multiples of it from their parent. Must be <= expand_dis.
        goal_sample_rate: Chance [%] of sampling the goal instead of a
            random point.
        max_iter: Maximum number of samples before giving up.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        seed: Seed of the random generator; ``None`` is non-deterministic.
        smooth: Apply random shortcut smoothing to the path found.
        smooth_iterations: Number of shortcut attempts when ``smooth``.
        sampler: ``"uniform"`` draws exploring samples uniformly at random;
            ``"sobol"`` takes them from the 2D Sobol low-discrepancy sequence
            (upstream's ``rrt_with_sobol_sampler``), which covers the area
            evenly. With ``"sobol"`` only the goal bias is random, so seeds
            change the path little.
    """
    _check_tree_args(expand_dis, max_iter, goal_sample_rate, smooth_iterations, path_resolution)
    if sampler not in ("uniform", "sobol"):
        raise ValueError('sampler must be "uniform" or "sobol"')
    return _plan_tree(_rrt.rrt, start, goal, obstacles, bounds, robot_radius, seed, smooth,
                      smooth_iterations, expand_dis=expand_dis,
                      path_resolution=path_resolution, goal_sample_rate=goal_sample_rate,
                      max_iter=max_iter, sobol=sampler == "sobol")


@tool(name="sampling-planning.rrt_star",
      summary="Shorter 2D path around circular obstacles with RRT* (rewiring tree).",
      tags=_TAGS)
def rrt_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    expand_dis: float = 30.0,
    path_resolution: float = 1.0,
    goal_sample_rate: int = 20,
    max_iter: int = 300,
    connect_circle_dist: float = 50.0,
    search_until_max_iter: bool = False,
    robot_radius: float = 0.0,
    seed: int | None = None,
    smooth: bool = False,
    smooth_iterations: int = 1000,
) -> SampledPath:
    """RRT*: RRT that re-parents nodes to shorten the tree as it grows.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the path
            stays inside it, so start and goal must be inside too.
        expand_dis: Maximum length of one tree extension [m]; also the
            distance from which a node may be joined to the goal and a cap on
            the rewiring radius. Upstream's default (30) suits large scenes;
            use about a tenth of the scene size.
        path_resolution: Step along an extension [m]. Must be <= expand_dis.
        goal_sample_rate: Chance [%] of sampling the goal.
        max_iter: Maximum number of samples.
        connect_circle_dist: Gain of the rewiring radius
            ``connect_circle_dist * sqrt(log(n) / n)`` [m], n = tree size.
        search_until_max_iter: ``False`` returns the first path found;
            ``True`` keeps refining for all ``max_iter`` samples and returns
            the best.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        seed: Seed of the random generator; ``None`` is non-deterministic.
        smooth: Apply random shortcut smoothing to the path found.
        smooth_iterations: Number of shortcut attempts when ``smooth``.
    """
    _check_tree_args(expand_dis, max_iter, goal_sample_rate, smooth_iterations, path_resolution)
    if connect_circle_dist <= 0:
        raise ValueError("connect_circle_dist must be > 0")
    return _plan_tree(_rrt.rrt_star, start, goal, obstacles, bounds, robot_radius, seed,
                      smooth, smooth_iterations, expand_dis=expand_dis,
                      path_resolution=path_resolution, goal_sample_rate=goal_sample_rate,
                      max_iter=max_iter, connect_circle_dist=connect_circle_dist,
                      search_until_max_iter=search_until_max_iter)


@tool(name="sampling-planning.informed_rrt_star",
      summary="Near-optimal 2D path with informed RRT* (ellipse-focused sampling).",
      tags=_TAGS)
def informed_rrt_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    expand_dis: float = 0.5,
    goal_sample_rate: int = 10,
    max_iter: int = 200,
    connect_circle_dist: float = 50.0,
    robot_radius: float = 0.0,
    seed: int | None = None,
    smooth: bool = False,
    smooth_iterations: int = 1000,
) -> SampledPath:
    """Informed RRT*: RRT* that, after a first solution, samples only the
    ellipse that can still contain a shorter path.

    Always spends the full ``max_iter`` budget; more iterations give a
    shorter path.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the path
            stays inside it, so start and goal must be inside too.
        expand_dis: Length of every tree extension [m]; also the distance
            from which a node may be joined to the goal.
        goal_sample_rate: Chance [%] of sampling the goal (before the first
            solution).
        max_iter: Number of samples.
        connect_circle_dist: Gain of the rewiring radius
            ``connect_circle_dist * sqrt(log(n) / n)`` [m], n = tree size.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        seed: Seed of the random generator; ``None`` is non-deterministic.
        smooth: Apply random shortcut smoothing to the path found.
        smooth_iterations: Number of shortcut attempts when ``smooth``.
    """
    _check_tree_args(expand_dis, max_iter, goal_sample_rate, smooth_iterations)
    if connect_circle_dist <= 0:
        raise ValueError("connect_circle_dist must be > 0")
    return _plan_tree(_rrt.informed_rrt_star, start, goal, obstacles, bounds, robot_radius,
                      seed, smooth, smooth_iterations, expand_dis=expand_dis,
                      goal_sample_rate=goal_sample_rate, max_iter=max_iter,
                      connect_circle_dist=connect_circle_dist)


@tool(name="sampling-planning.prm",
      summary="2D path around obstacle points with a probabilistic road map (PRM) and Dijkstra.",
      tags=_TAGS)
def prm(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    robot_radius: float,
    n_samples: int = 500,
    n_neighbors: int = 10,
    max_edge_len: float = 30.0,
    bounds: list[float] | None = None,
    seed: int | None = None,
) -> SampledPath:
    """PRM: sample free points, link near neighbours, search the road map.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m] (not circles).
        robot_radius: Clearance [m] the path keeps from every obstacle point.
        n_samples: Number of free sample points in the road map.
        n_neighbors: Collision-free edges tried per sample point.
        max_edge_len: Maximum road-map edge length [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling box [m]; defaults
            to the bounding box of the obstacle points, as upstream. Required
            when there are no obstacles.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    if n_samples < 1 or n_neighbors < 1:
        raise ValueError("n_samples and n_neighbors must be >= 1")
    if max_edge_len <= 0:
        raise ValueError("max_edge_len must be > 0")
    start, goal = _point(start, "start"), _point(goal, "goal")
    centres, radii = _collision.inflate(obstacles, robot_radius, columns=2)
    if bounds is None:
        if len(centres) == 0:
            raise ValueError("bounds is required when there are no obstacles")
        bounds = [*centres.min(axis=0), *centres.max(axis=0)]
    bounds = _bounds(bounds)
    if not _collision.point_free(start, centres, radii):
        return _fail("start is inside an inflated obstacle")
    if not _collision.point_free(goal, centres, radii):
        return _fail("goal is inside an inflated obstacle")
    path, expanded, reason = _prm.prm(
        start, goal, centres, radii, bounds, robot_radius=float(robot_radius),
        n_samples=n_samples, n_neighbors=n_neighbors, max_edge_len=max_edge_len,
        rng=np.random.default_rng(seed))
    if path is None:
        return _fail(reason, expanded)
    return _ok(path, expanded)


@tool(name="sampling-planning.smooth_path",
      summary="Shorten a 2D polyline by random collision-free shortcuts around circular obstacles.",
      tags=_TAGS)
def smooth_path(
    path: list[list[float]],
    obstacles: list[list[float]],
    robot_radius: float = 0.0,
    max_iter: int = 1000,
    seed: int | None = None,
) -> SmoothedPath:
    """Random shortcut smoothing of a polyline.

    Repeatedly picks two random points on the path and replaces the stretch
    between them with a straight segment when that segment is collision-free.
    The end points never move and the path never gets longer.

    Args:
        path: ``[[x, y], ...]`` polyline [m], at least two points.
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        robot_radius: Robot body radius [m], added to every obstacle radius.
        max_iter: Number of shortcut attempts.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    pts = np.asarray(path, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.all(np.isfinite(pts)):
        raise ValueError("path must be [[x, y], ...] with at least two finite points")
    if max_iter < 0:
        raise ValueError("max_iter must be >= 0")
    centres, radii = _collision.inflate(obstacles, robot_radius)
    original = pts.tolist()
    out = _collision.shortcut(original, centres, radii, max_iter, np.random.default_rng(seed))
    return {"path": out, "length": _collision.path_length(out),
            "original_length": _collision.path_length(original),
            "collision_free": _collision.path_free(out, centres, radii)}


# --------------------------------------------------------------------------
# Steering-function planners: Dubins, Reeds-Shepp, LQR, closed-loop car.
# --------------------------------------------------------------------------


class CurvePath(TypedDict):
    found: bool  # True iff a collision-free curve from the start pose to the goal pose was found
    path: list[list[float]]  # [[x, y], ...] in metres, sampled every step_size along the curve; [] when not found
    yaw: list[float]  # heading [rad] in [-pi, pi) at each path point
    length: float  # polyline length of path in metres (0.0 when not found)
    iterations: int  # sampling iterations run
    reason: str  # "ok", or why no path was returned


class ReedsSheppPath(TypedDict):
    found: bool  # True iff a collision-free curve from the start pose to the goal pose was found
    path: list[list[float]]  # [[x, y], ...] in metres, sampled every step_size along the curve; [] when not found
    yaw: list[float]  # heading [rad] in [-pi, pi) at each path point
    directions: list[int]  # per path point: 1 if it is reached driving forward, -1 if reversing
    length: float  # polyline length of path in metres (0.0 when not found)
    iterations: int  # sampling iterations run
    reason: str  # "ok", or why no path was returned


class LqrPath(TypedDict):
    found: bool  # True iff the roll-out came within goal_dist of the goal
    path: list[list[float]]  # [[x, y], ...] in metres, one point per time tick, start first; [] when not found
    length: float  # polyline length of path in metres (0.0 when not found)
    iterations: int  # time ticks simulated
    gain: list[float]  # LQR feedback gain [k_x, k_y] used (u = -gain . error)
    reason: str  # "ok", or why no path was returned


class TrackedPath(TypedDict):
    found: bool  # True iff a Reeds-Shepp path was found that the car model can track to the goal
    path: list[list[float]]  # [[x, y], ...] simulated car positions in metres, one per dt; [] when not found
    yaw: list[float]  # simulated heading [rad] in [-pi, pi) at each path point
    v: list[float]  # simulated speed [m/s] at each path point (negative = reversing)
    time: list[float]  # time stamp [s] of each path point
    accel: list[float]  # acceleration command [m/s^2] applied to reach each path point
    steer: list[float]  # steering-angle command [rad] applied to reach each path point
    reference_path: list[list[float]]  # [[x, y], ...] the Reeds-Shepp path that was tracked, start → goal
    travel_time: float  # duration of the roll-out in seconds (0.0 when not found)
    length: float  # polyline length of path in metres (0.0 when not found)
    iterations: int  # sampling iterations run
    reason: str  # "ok", or why no path was returned


def _pose(value, name: str) -> tuple[float, float, float]:
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be a finite [x, y, yaw]")
    return float(p[0]), float(p[1]), float(p[2])


def _wrap_flag(yaw_check: str) -> bool:
    if yaw_check not in ("wrapped", "upstream"):
        raise ValueError('yaw_check must be "wrapped" or "upstream"')
    return yaw_check == "wrapped"


def _check_curve_args(curvature, step_size, max_iter, goal_sample_rate=0,
                      connect_circle_dist=1.0, goal_xy_tolerance=0.5,
                      goal_yaw_tolerance=0.0) -> None:
    if not curvature > 0:
        raise ValueError("curvature must be > 0")
    if not step_size > 0:
        raise ValueError("step_size must be > 0")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if not 0 <= goal_sample_rate <= 100:
        raise ValueError("goal_sample_rate must be in [0, 100] percent")
    if connect_circle_dist <= 0:
        raise ValueError("connect_circle_dist must be > 0")
    if goal_xy_tolerance < 0 or goal_yaw_tolerance < 0:
        raise ValueError("goal tolerances must be >= 0")


def _curve_fail(reason: str, iterations: int = 0, directions: bool = False):
    out = {"found": False, "path": [], "yaw": [], "length": 0.0, "iterations": iterations,
           "reason": reason}
    if directions:
        out["directions"] = []
    return out


def _plan_curve(steer, start, goal, obstacles, bounds, robot_radius, seed, *, directions=False,
                **kwargs):
    start, goal = _pose(start, "start"), _pose(goal, "goal")
    bounds = _bounds(bounds)
    centres, radii = _collision.inflate(obstacles, robot_radius)
    reason = _blocked(start[:2], goal[:2], centres, radii, bounds)
    if reason:
        return _curve_fail(reason, directions=directions)
    tree, node, iterations = _steer_rrt.grow(
        start, goal, centres, radii, bounds, steer, rng=np.random.default_rng(seed), **kwargs)
    if node is None:
        return _curve_fail(f"no path found within {iterations} iterations", iterations,
                           directions)
    path, yaw, dirs = _steer_rrt.simplify(*tree.course(node), start, goal)
    out = {"found": True, "path": path, "yaw": yaw, "length": _collision.path_length(path),
           "iterations": int(iterations), "reason": "ok"}
    if directions:
        out["directions"] = dirs
    return out


@tool(name="sampling-planning.rrt_dubins",
      summary="Forward-only curvature-bounded path between two poses around circles (RRT with Dubins steering).",
      tags=_TAGS)
def rrt_dubins(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    curvature: float = 1.0,
    goal_sample_rate: int = 10,
    max_iter: int = 200,
    step_size: float = 0.1,
    robot_radius: float = 0.0,
    search_until_max_iter: bool = True,
    goal_xy_tolerance: float = 0.5,
    goal_yaw_tolerance: float = math.radians(1.0),
    yaw_check: str = "wrapped",
    stay_in_bounds: bool = True,
    seed: int | None = None,
) -> CurvePath:
    """RRT whose edges are Dubins curves: a path a forward-only car can drive.

    Every sample is a pose; the nearest node is joined to it by the shortest
    left/straight/right curve. No rewiring — the path found is feasible, not
    short; use ``rrt_star_dubins`` for a shorter one.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the whole
            path stays inside it, so leave room for the turning circles.
        curvature: Maximum curvature [1/m] (1 / minimum turning radius).
        goal_sample_rate: Chance [%] of sampling the goal pose.
        max_iter: Number of samples.
        step_size: Spacing [m] of the points sampled along each curve.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        search_until_max_iter: ``True`` (upstream) spends all ``max_iter``
            samples and returns the cheapest path; ``False`` returns the
            first one.
        goal_xy_tolerance: Distance [m] within which a node counts as at the
            goal.
        goal_yaw_tolerance: Heading error [rad] within which a node counts
            as at the goal.
        yaw_check: ``"wrapped"`` compares headings modulo 2 pi;
            ``"upstream"`` reproduces upstream's unwrapped
            ``abs(yaw - goal_yaw)``, which never accepts a goal heading of
            ``pi`` or outside ``[-pi, pi)``.
        stay_in_bounds: ``True`` rejects every edge that leaves ``bounds``
            (a sample whose collision-free curve from the nearest node
            leaves it is joined from one of the next-nearest nodes when
            that curve stays inside); ``False`` is upstream's behaviour,
            where ``bounds`` only limits the samples and curves may swing
            outside it.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    _check_curve_args(curvature, step_size, max_iter, goal_sample_rate,
                      goal_xy_tolerance=goal_xy_tolerance, goal_yaw_tolerance=goal_yaw_tolerance)
    return _plan_curve(
        _steer_rrt.DubinsSteer(curvature, step_size), start, goal, obstacles, bounds,
        robot_radius, seed, max_iter=max_iter, goal_sample_rate=goal_sample_rate, star=False,
        search_until_max_iter=search_until_max_iter, goal_xy_th=goal_xy_tolerance,
        goal_yaw_th=goal_yaw_tolerance, wrap_yaw=_wrap_flag(yaw_check), confine=stay_in_bounds)


@tool(name="sampling-planning.rrt_star_dubins",
      summary="Shorter forward-only curvature-bounded path between two poses around circles (RRT* with Dubins steering).",
      tags=_TAGS)
def rrt_star_dubins(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    curvature: float = 1.0,
    goal_sample_rate: int = 10,
    max_iter: int = 200,
    connect_circle_dist: float = 50.0,
    step_size: float = 0.1,
    robot_radius: float = 0.0,
    search_until_max_iter: bool = True,
    goal_xy_tolerance: float = 0.5,
    goal_yaw_tolerance: float = math.radians(1.0),
    yaw_check: str = "wrapped",
    stay_in_bounds: bool = True,
    seed: int | None = None,
) -> CurvePath:
    """RRT* whose edges are Dubins curves: each new pose takes the cheapest
    collision-free parent nearby and nearby nodes are rewired through it.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the whole
            path stays inside it, so leave room for the turning circles.
        curvature: Maximum curvature [1/m] (1 / minimum turning radius).
        goal_sample_rate: Chance [%] of sampling the goal pose.
        max_iter: Number of samples.
        connect_circle_dist: Gain of the rewiring radius
            ``connect_circle_dist * sqrt(log(n) / n)`` [m], n = tree size.
        step_size: Spacing [m] of the points sampled along each curve.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        search_until_max_iter: ``True`` (upstream) spends all ``max_iter``
            samples and returns the cheapest path; ``False`` returns the
            first one.
        goal_xy_tolerance: Distance [m] within which a node counts as at the
            goal.
        goal_yaw_tolerance: Heading error [rad] within which a node counts
            as at the goal.
        yaw_check: ``"wrapped"`` compares headings modulo 2 pi;
            ``"upstream"`` reproduces upstream's unwrapped
            ``abs(yaw - goal_yaw)``, which never accepts a goal heading of
            ``pi`` or outside ``[-pi, pi)``.
        stay_in_bounds: ``True`` rejects every edge that leaves ``bounds``
            (a sample whose collision-free curve from the nearest node
            leaves it is joined from one of the next-nearest nodes when
            that curve stays inside); ``False`` is upstream's behaviour,
            where ``bounds`` only limits the samples and curves may swing
            outside it.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    _check_curve_args(curvature, step_size, max_iter, goal_sample_rate, connect_circle_dist,
                      goal_xy_tolerance, goal_yaw_tolerance)
    return _plan_curve(
        _steer_rrt.DubinsSteer(curvature, step_size), start, goal, obstacles, bounds,
        robot_radius, seed, max_iter=max_iter, goal_sample_rate=goal_sample_rate, star=True,
        connect_circle_dist=connect_circle_dist, search_until_max_iter=search_until_max_iter,
        goal_xy_th=goal_xy_tolerance, goal_yaw_th=goal_yaw_tolerance,
        wrap_yaw=_wrap_flag(yaw_check), confine=stay_in_bounds)


@tool(name="sampling-planning.rrt_star_reeds_shepp",
      summary="Curvature-bounded path with reversing between two poses around circles (RRT* with Reeds-Shepp steering).",
      tags=_TAGS)
def rrt_star_reeds_shepp(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    curvature: float = 1.0,
    max_iter: int = 200,
    step_size: float = 0.2,
    connect_circle_dist: float = 50.0,
    robot_radius: float = 0.0,
    search_until_max_iter: bool = True,
    goal_xy_tolerance: float = 0.5,
    goal_yaw_tolerance: float = math.radians(1.0),
    yaw_check: str = "wrapped",
    stay_in_bounds: bool = True,
    seed: int | None = None,
) -> ReedsSheppPath:
    """RRT* whose edges are Reeds-Shepp curves: a path for a car that may
    reverse. Every new node is also steered straight to the goal pose.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the whole
            path stays inside it, so leave room for the turning circles.
        curvature: Maximum curvature [1/m] (1 / minimum turning radius).
        max_iter: Number of samples.
        step_size: Spacing [m] of the points sampled along each curve.
        connect_circle_dist: Gain of the rewiring radius
            ``connect_circle_dist * sqrt(log(n) / n)`` [m], n = tree size.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        search_until_max_iter: ``True`` (upstream) spends all ``max_iter``
            samples and returns the cheapest path; ``False`` returns the
            first one.
        goal_xy_tolerance: Distance [m] within which a node counts as at the
            goal.
        goal_yaw_tolerance: Heading error [rad] within which a node counts
            as at the goal.
        yaw_check: ``"wrapped"`` compares headings modulo 2 pi;
            ``"upstream"`` reproduces upstream's unwrapped
            ``abs(yaw - goal_yaw)``, which never accepts a goal heading of
            ``pi`` or outside ``[-pi, pi)``.
        stay_in_bounds: ``True`` rejects every edge that leaves ``bounds``
            (a sample whose collision-free curve from the nearest node
            leaves it is joined from one of the next-nearest nodes when
            that curve stays inside); ``False`` is upstream's behaviour,
            where ``bounds`` only limits the samples and curves may swing
            outside it.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    _check_curve_args(curvature, step_size, max_iter, 0, connect_circle_dist,
                      goal_xy_tolerance, goal_yaw_tolerance)
    return _plan_curve(
        _steer_rrt.ReedsSheppSteer(curvature, step_size), start, goal, obstacles, bounds,
        robot_radius, seed, directions=True, max_iter=max_iter, goal_sample_rate=None,
        star=True, try_goal=True, connect_circle_dist=connect_circle_dist,
        search_until_max_iter=search_until_max_iter, goal_xy_th=goal_xy_tolerance,
        goal_yaw_th=goal_yaw_tolerance, wrap_yaw=_wrap_flag(yaw_check), confine=stay_in_bounds)


def _check_lqr_args(dt, max_time, goal_dist, riccati) -> None:
    if not dt > 0 or not max_time > 0:
        raise ValueError("dt and max_time must be > 0")
    if not goal_dist > 0:
        raise ValueError("goal_dist must be > 0")
    if riccati not in ("matrix", "upstream"):
        raise ValueError('riccati must be "matrix" or "upstream"')


@tool(name="sampling-planning.lqr_planner",
      summary="Obstacle-free LQR steering roll-out from one 2D point to another.",
      tags=_TAGS)
def lqr_planner(
    start: list[float],
    goal: list[float],
    dt: float = 0.1,
    max_time: float = 100.0,
    goal_dist: float = 0.1,
    riccati: str = "matrix",
) -> LqrPath:
    """LQR local planner: roll the position error to zero under upstream's
    linear model ``e' = [[dt, 1], [0, dt]] e + [0, 1]^T u`` with ``u = -K e``.

    No obstacles. The roll-out is a handful of long strides that swing
    sideways by about the y-error before settling — it is the steering
    function of ``lqr_rrt_star``, not a shortest path.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        dt: Time tick [s]; also the diagonal of the model matrix.
        max_time: Simulated time [s] after which the roll-out gives up.
        goal_dist: Distance [m] from the goal at which the roll-out stops.
        riccati: ``"matrix"`` computes the gain from the true solution of
            the discrete Riccati equation; ``"upstream"`` reproduces
            upstream's iteration, which multiplies element-wise where matrix
            products are meant and so returns a non-optimal gain.
    """
    _check_lqr_args(dt, max_time, goal_dist, riccati)
    start, goal = _point(start, "start"), _point(goal, "goal")
    k = _lqr.gain(dt, riccati)
    gain = [float(k[0, 0]), float(k[0, 1])]
    way = _lqr.rollout(start[0], start[1], goal[0], goal[1], _lqr.closed_loop(dt, k),
                       max_time, dt, goal_dist)
    if way is None:
        return {"found": False, "path": [], "length": 0.0,
                "iterations": int(math.floor(max_time / dt)) + 1, "gain": gain,
                "reason": f"did not come within goal_dist of the goal in {max_time} s"}
    way = [[float(x), float(y)] for x, y in way]
    return {"found": True, "path": way, "length": _collision.path_length(way),
            "iterations": len(way) - 1, "gain": gain, "reason": "ok"}


@tool(name="sampling-planning.lqr_rrt_star",
      summary="2D path around circular obstacles with RRT* using LQR roll-outs as edges.",
      tags=_TAGS)
def lqr_rrt_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    goal_sample_rate: int = 10,
    max_iter: int = 200,
    connect_circle_dist: float = 50.0,
    step_size: float = 0.2,
    robot_radius: float = 0.0,
    search_until_max_iter: bool = True,
    goal_xy_tolerance: float = 0.5,
    dt: float = 0.1,
    max_time: float = 100.0,
    goal_dist: float = 0.1,
    riccati: str = "matrix",
    stay_in_bounds: bool = True,
    variant: str = "checked",
    seed: int | None = None,
) -> SampledPath:
    """LQR-RRT*: RRT* whose edges are ``lqr_planner`` roll-outs.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the whole
            path stays inside it. LQR roll-outs swing wide, so a tight box
            rejects many edges.
        goal_sample_rate: Chance [%] of sampling the goal.
        max_iter: Number of samples.
        connect_circle_dist: Gain of the rewiring radius
            ``connect_circle_dist * sqrt(log(n) / n)`` [m], n = tree size.
        step_size: Fraction (0, 1] of a roll-out stride between the points
            sampled along an edge (upstream's ``step_size``; not metres).
        robot_radius: Robot body radius [m], added to every obstacle radius.
        search_until_max_iter: ``True`` (upstream) spends all ``max_iter``
            samples and returns the cheapest path; ``False`` returns the
            first one.
        goal_xy_tolerance: Distance [m] from the goal within which a node is
            joined to it by a straight collision-checked hop.
        dt: LQR time tick [s].
        max_time: LQR roll-out time limit [s].
        goal_dist: Distance [m] at which an LQR roll-out stops.
        riccati: ``"matrix"`` (true Riccati solution) or ``"upstream"``
            (upstream's element-wise iteration); see ``lqr_planner``.
        stay_in_bounds: ``True`` rejects every edge that leaves ``bounds``
            (a sample whose collision-free curve from the nearest node
            leaves it is joined from one of the next-nearest nodes when
            that curve stays inside); ``False`` is upstream's behaviour,
            where ``bounds`` only limits the samples and curves may swing
            outside it.
        variant: ``"checked"`` tests every edge and the hop onto the goal
            along their whole length and keeps the tree connected when it
            rewires. ``"upstream"`` grows upstream's tree instead (edges
            tested at their sample points only, unchecked goal hop,
            upstream's rewire that moves the rewired node); its path is
            returned only if an exact check finds it collision-free,
            otherwise ``found`` is ``False``. For comparison with upstream.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    _check_lqr_args(dt, max_time, goal_dist, riccati)
    if variant not in ("checked", "upstream"):
        raise ValueError('variant must be "checked" or "upstream"')
    _check_curve_args(1.0, 1.0, max_iter, goal_sample_rate, connect_circle_dist,
                      goal_xy_tolerance)
    if not 0 < step_size <= 1:
        raise ValueError("step_size must be in (0, 1]")
    start, goal = _point(start, "start"), _point(goal, "goal")
    bounds = _bounds(bounds)
    centres, radii = _collision.inflate(obstacles, robot_radius)
    reason = _blocked(start, goal, centres, radii, bounds)
    if reason:
        return _fail(reason)
    steer = _steer_rrt.LqrSteer(step_size, dt, max_time, goal_dist, riccati)
    start_pose = (float(start[0]), float(start[1]), 0.0)
    goal_pose = (float(goal[0]), float(goal[1]), 0.0)
    tree, node, iterations = _steer_rrt.grow(
        start_pose, goal_pose, centres, radii, bounds, steer,
        rng=np.random.default_rng(seed), max_iter=max_iter, goal_sample_rate=goal_sample_rate,
        star=True, connect_circle_dist=connect_circle_dist,
        search_until_max_iter=search_until_max_iter, goal_xy_th=goal_xy_tolerance,
        confine=stay_in_bounds, upstream_near=variant == "upstream",
        upstream_tree=variant == "upstream")
    if node is None:
        return _fail(f"no path found within {iterations} iterations", iterations)
    path, _, _ = _steer_rrt.simplify(*tree.course(node), start_pose, goal_pose)
    if variant == "upstream" and not _collision.path_free(path, centres, radii):
        return _fail("upstream's path crosses an obstacle between its sample points",
                     iterations)
    return _ok(path, iterations)


@tool(name="sampling-planning.batch_informed_rrt_star",
      summary="2D path around circular obstacles with Batch Informed Trees (BIT*).",
      tags=_TAGS)
def batch_informed_rrt_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    max_iter: int = 300,
    batch_size: int = 200,
    connect_radius: float = 2.0,
    robot_radius: float = 0.0,
    variant: str = "bit_star",
    seed: int | None = None,
    smooth: bool = False,
    smooth_iterations: int = 1000,
) -> SampledPath:
    """BIT*: batches of samples searched like A* over an implicit random
    geometric graph, focused on the informed ellipse once a path exists.

    Always spends the full ``max_iter`` budget (one graph edge per
    iteration). With the default ``variant`` the path keeps improving with
    the budget: for a fixed seed its length never increases with
    ``max_iter``.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; the path
            stays inside it, so start and goal must be inside too.
        max_iter: Number of edges added to the tree (or rewired). The
            default (300) solves upstream's demo for every seed tried;
            upstream's own default is 80, about what the first path costs
            on a 9 m query.
        batch_size: Samples per batch (``"upstream"``: batches between the
            first one and the first path have half as many).
        connect_radius: Maximum length [m] of a graph edge. Samples further
            than this from every tree vertex are unreachable in that batch.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        variant: ``"bit_star"`` is BIT* as published (Gammell et al. 2015):
            best-first edge queue, rewiring, pruning, goal reconnected
            whenever a cheaper route appears. ``"upstream"`` reproduces
            upstream's simplified version, which never rewires or reconnects
            the goal: its first path is final.
        seed: Seed of the random generator; ``None`` is non-deterministic.
        smooth: Apply random shortcut smoothing to the path found.
        smooth_iterations: Number of shortcut attempts when ``smooth``.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    if not connect_radius > 0:
        raise ValueError("connect_radius must be > 0")
    if smooth_iterations < 0:
        raise ValueError("smooth_iterations must be >= 0")
    if variant not in ("bit_star", "upstream"):
        raise ValueError('variant must be "bit_star" or "upstream"')
    return _plan_tree(_bit_star.bit_star, start, goal, obstacles, bounds, robot_radius, seed,
                      smooth, smooth_iterations, max_iter=max_iter, batch_size=batch_size,
                      connect_radius=connect_radius, variant=variant)


def _tracked_fail(reason: str, iterations: int = 0) -> TrackedPath:
    return {"found": False, "path": [], "yaw": [], "v": [], "time": [], "accel": [],
            "steer": [], "reference_path": [], "travel_time": 0.0, "length": 0.0,
            "iterations": iterations, "reason": reason}


@tool(name="sampling-planning.closed_loop_rrt_star",
      summary="Drivable car trajectory between two poses around circles (Reeds-Shepp RRT* checked by pure-pursuit simulation).",
      tags=_TAGS)
def closed_loop_rrt_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    bounds: list[float],
    max_iter: int = 200,
    curvature: float = 1.0,
    step_size: float = 0.2,
    connect_circle_dist: float = 50.0,
    robot_radius: float = 0.0,
    target_speed: float = 10.0 / 3.6,
    wheelbase: float = 0.9,
    max_steer: float = math.radians(40.0),
    max_accel: float = 5.0,
    lookahead: float = 0.5,
    dt: float = 0.05,
    yaw_check: str = "wrapped",
    stay_in_bounds: bool = True,
    candidates: str = "all",
    seed: int | None = None,
) -> TrackedPath:
    """Closed-loop RRT*: plan with Reeds-Shepp RRT*, then drive every
    candidate path with a pure-pursuit controller on a kinematic car model
    and return the fastest roll-out that reaches the goal without collision.

    The result is the simulated trajectory (with speeds, times and
    commands), which ends within 0.5 m of the goal position, not on it.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad]; the car starts at rest.
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        obstacles: ``[[x, y, radius], ...]`` circular obstacles [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` sampling area [m]; planned
            path and roll-out stay inside it.
        max_iter: Number of RRT* samples (all are spent).
        curvature: Maximum curvature [1/m] of the planned Reeds-Shepp path.
        step_size: Spacing [m] of the points sampled along each curve.
        connect_circle_dist: Gain of the rewiring radius
            ``connect_circle_dist * sqrt(log(n) / n)`` [m], n = tree size.
        robot_radius: Robot body radius [m], added to every obstacle radius.
        target_speed: Cruise speed [m/s] of the speed profile.
        wheelbase: Car wheelbase [m].
        max_steer: Steering-angle limit [rad].
        max_accel: Acceleration limit [m/s^2].
        lookahead: Pure-pursuit look-ahead distance [m].
        dt: Simulation time step [s].
        yaw_check: ``"wrapped"`` compares headings modulo 2 pi;
            ``"upstream"`` reproduces upstream's unwrapped differences (goal
            test and forward/reverse detection).
        stay_in_bounds: ``True`` rejects every edge that leaves ``bounds``
            (a sample whose collision-free curve from the nearest node
            leaves it is joined from one of the next-nearest nodes when
            that curve stays inside); ``False`` is upstream's behaviour,
            where ``bounds`` only limits the samples and curves may swing
            outside it.
        candidates: Which planned paths are driven. ``"all"``: one per tree
            node with a collision-free Reeds-Shepp curve onto the goal (its
            cheapest route from the start, then that curve). ``"upstream"``:
            upstream's set, in which a quirk of its near-node search keeps
            all but the first goal node on the route they were created
            with — a subset of ``"all"``, reproduced for comparison.
        seed: Seed of the random generator; ``None`` is non-deterministic.
    """
    _check_curve_args(curvature, step_size, max_iter, 0, connect_circle_dist)
    if candidates not in ("all", "upstream"):
        raise ValueError('candidates must be "all" or "upstream"')
    if not target_speed > 0 or not wheelbase > 0 or not max_accel > 0 or not dt > 0:
        raise ValueError("target_speed, wheelbase, max_accel and dt must be > 0")
    if not 0 < max_steer < math.pi / 2:
        raise ValueError("max_steer must be in (0, pi/2)")
    if not lookahead > 0:
        raise ValueError("lookahead must be > 0")
    wrap_yaw = _wrap_flag(yaw_check)
    start, goal = _pose(start, "start"), _pose(goal, "goal")
    bounds = _bounds(bounds)
    centres, radii = _collision.inflate(obstacles, robot_radius)
    reason = _blocked(start[:2], goal[:2], centres, radii, bounds)
    if reason:
        return _tracked_fail(reason)
    tree, _, iterations = _steer_rrt.grow(
        start, goal, centres, radii, bounds, _steer_rrt.ReedsSheppSteer(curvature, step_size),
        rng=np.random.default_rng(seed), max_iter=max_iter, goal_sample_rate=None, star=True,
        try_goal=True, connect_circle_dist=connect_circle_dist, wrap_yaw=wrap_yaw,
        confine=stay_in_bounds, upstream_near=candidates == "upstream")
    courses = [(i, None) for i in tree.goal_indices(_closed_loop.XY_TH, _closed_loop.YAW_TH)]
    if candidates == "all":
        # Every goal node made by try_goal now sits on the cheapest route;
        # drive each connection onto the goal that was found instead.
        courses = tree.goal_links + [c for c in courses if c[0] not in tree.goal_link_nodes]
    if not courses:
        return _tracked_fail(f"no path found within {iterations} iterations", iterations)
    best, best_time, why = None, math.inf, "no candidate path"
    for node, tail in courses:
        xy, yaw, dirs = tree.course(node, tail)
        if len(xy) < 3:
            why = "start is already at the goal"
            continue
        ok, series, why_not = _closed_loop.track(
            (xy, yaw), start, goal, centres, radii, bounds if stay_in_bounds else None,
            target_speed=target_speed,
            wheelbase=wheelbase, max_steer=max_steer, max_accel=max_accel,
            lookahead=lookahead, dt=dt, wrap_yaw=wrap_yaw)
        if not ok:
            why = why_not
        elif best_time >= series["t"][-1]:
            best_time = series["t"][-1]
            best = (series, xy, yaw, dirs)
    if best is None:
        return _tracked_fail(
            f"none of {len(courses)} planned paths could be tracked ({why})", iterations)
    series, xy, yaw, dirs = best
    reference, _, _ = _steer_rrt.simplify(xy, yaw, dirs, start, goal)
    path = [[float(x), float(y)] for x, y in zip(series["x"], series["y"], strict=True)]
    return {"found": True, "path": path, "yaw": [float(v) for v in series["yaw"]],
            "v": [float(v) for v in series["v"]], "time": [float(v) for v in series["t"]],
            "accel": [float(v) for v in series["a"]], "steer": [float(v) for v in series["d"]],
            "reference_path": reference, "travel_time": float(series["t"][-1]),
            "length": _collision.path_length(path), "iterations": int(iterations),
            "reason": "ok"}
