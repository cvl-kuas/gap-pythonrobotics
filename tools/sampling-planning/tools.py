"""sampling-planning tool bundle — sampling-based 2D planners from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_rrt.py`` and
``_prm.py``, collision checking and shortcut smoothing in ``_collision.py``.
Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _collision, _prm, _rrt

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
    """
    _check_tree_args(expand_dis, max_iter, goal_sample_rate, smooth_iterations, path_resolution)
    return _plan_tree(_rrt.rrt, start, goal, obstacles, bounds, robot_radius, seed, smooth,
                      smooth_iterations, expand_dis=expand_dis,
                      path_resolution=path_resolution, goal_sample_rate=goal_sample_rate,
                      max_iter=max_iter)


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
