"""grid-planning tool bundle — 2D grid search planners from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_search.py``,
``_variants.py``, ``_dynamic.py``, ``_field.py`` and ``_bug.py`` and the
shared occupancy grid in ``_grid.py``. Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _bug, _dynamic, _field, _search, _variants
from ._grid import Grid

_TAGS = ("planning", "navigation", "cpu")


class GridPath(TypedDict):
    found: bool  # True iff the path reaches the goal cell
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal; [] when no path (potential_field, bug: the partial path)
    length: float  # path length in metres (0.0 when not found)
    expanded: int  # number of grid cells the search expanded
    reason: str  # "ok", or why no path was returned


class ReplanPath(TypedDict):
    found: bool  # True iff the robot reached the goal cell
    path: list[list[float]]  # [[x, y], ...] cells actually driven, in metres; stops where the robot gave up when not found
    length: float  # driven distance in metres
    replans: int  # number of times the plan was repaired because of a new obstacle
    expanded: int  # number of cells the planner processed, initial plan plus repairs
    reason: str  # "ok", or why the goal was not reached


class FlowField(TypedDict):
    found: bool  # True iff following the field from start reaches the goal cell
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal; [] when not found
    length: float  # path length in metres (0.0 when not found)
    expanded: int  # number of cells that can reach the goal
    reason: str  # "ok", or why no path was returned
    origin: list[float]  # [x, y] in metres of cell [0][0]; cell [ix][iy] is at origin + [ix, iy] * resolution
    resolution: float  # cell size in metres
    integration_field: list[list[float]]  # [ix][iy] cost-to-goal (10 per straight cell, 14 per diagonal, plus terrain); -1.0 where blocked or cut off
    flow: list[list[list[int]]]  # [ix][iy] -> [dx, dy] cell offset to move by, each in {-1, 0, 1}; [0, 0] at the goal and where integration_field is -1.0


def _fail(reason: str, expanded: int = 0) -> GridPath:
    return {"found": False, "path": [], "length": 0.0, "expanded": expanded, "reason": reason}


def _length(points) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False)))


def _endpoint_problem(grid: Grid, s, g) -> str | None:
    if not grid.in_bounds(s) or not grid.in_bounds(g):
        return "start or goal is outside the grid bounds"
    if not grid.is_free(s):
        return "start is inside an inflated obstacle"
    if not grid.is_free(g):
        return "goal is inside an inflated obstacle"
    return None


def _plan(search, start, goal, obstacles, resolution, robot_radius, bounds,
          no_path="no path: goal is unreachable from start", **kwargs) -> GridPath:
    grid = Grid(obstacles, resolution, robot_radius, bounds, extra_points=[start, goal])
    s, g = grid.to_index(start), grid.to_index(goal)
    problem = _endpoint_problem(grid, s, g)
    if problem:
        return _fail(problem)
    cells, expanded = search(grid, s, g, **kwargs)
    if cells is None:
        return _fail(no_path, expanded)
    points = [grid.to_position(c) for c in cells]
    return {"found": True, "path": points, "length": _length(points),
            "expanded": expanded, "reason": "ok"}


@tool(name="grid-planning.a_star",
      summary="Shortest 2D grid path with A* around inflated obstacle points.",
      tags=_TAGS)
def a_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    heuristic_weight: float = 1.0,
    connectivity: int = 8,
) -> GridPath:
    """A* on an occupancy grid.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m]; a cell is blocked
            when its centre is within ``robot_radius`` of any point.
        resolution: Grid cell size [m].
        robot_radius: Obstacle inflation radius [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` [m]; defaults to the bounding
            box of obstacles, start and goal. The planner cannot leave it, so
            pass it (or wall obstacles) when the world is larger than that box.
        heuristic_weight: Weight on the Euclidean heuristic; ``1.0`` is
            optimal, ``>1`` is faster and greedier.
        connectivity: ``8`` (diagonal moves) or ``4``.
    """
    return _plan(_search.best_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, heuristic_weight=heuristic_weight, connectivity=connectivity)


@tool(name="grid-planning.dijkstra",
      summary="Shortest 2D grid path with Dijkstra (no heuristic, optimal).",
      tags=_TAGS)
def dijkstra(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    connectivity: int = 8,
) -> GridPath:
    """Dijkstra on an occupancy grid; arguments as for ``grid-planning.a_star``."""
    return _plan(_search.best_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, heuristic_weight=0.0, connectivity=connectivity)


@tool(name="grid-planning.greedy_best_first",
      summary="Fast, non-optimal 2D grid path with greedy best-first search.",
      tags=_TAGS)
def greedy_best_first(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    connectivity: int = 8,
) -> GridPath:
    """Greedy best-first search (heuristic only); arguments as for ``a_star``."""
    return _plan(_search.best_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, cost_weight=0.0, connectivity=connectivity)


@tool(name="grid-planning.breadth_first",
      summary="2D grid path with breadth-first search (fewest grid moves).",
      tags=_TAGS)
def breadth_first(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    connectivity: int = 8,
) -> GridPath:
    """Breadth-first search; arguments as for ``grid-planning.a_star``."""
    return _plan(_search.breadth_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, connectivity=connectivity)


@tool(name="grid-planning.depth_first",
      summary="2D grid path with depth-first search (any path, usually long).",
      tags=_TAGS)
def depth_first(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    connectivity: int = 8,
) -> GridPath:
    """Depth-first search; arguments as for ``grid-planning.a_star``."""
    return _plan(_search.depth_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, connectivity=connectivity)


@tool(name="grid-planning.bidirectional_a_star",
      summary="2D grid path with A* grown from both start and goal.",
      tags=_TAGS)
def bidirectional_a_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    connectivity: int = 8,
) -> GridPath:
    """Bidirectional A*; near-optimal. Arguments as for ``grid-planning.a_star``."""
    return _plan(_search.bidirectional_a_star, start, goal, obstacles, resolution,
                 robot_radius, bounds, connectivity=connectivity)


@tool(name="grid-planning.theta_star",
      summary="Any-angle 2D grid path with Theta* (few waypoints, straight segments).",
      tags=_TAGS)
def theta_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    line_of_sight: str = "bresenham",
) -> GridPath:
    """Theta*: A* whose path segments may cut across cells in line of sight.

    The returned path holds only the turning points, not every cell.
    Arguments as for ``grid-planning.a_star``, plus:

    Args:
        line_of_sight: ``"bresenham"`` (upstream): a shortcut is checked on
            a Bresenham line, which skips cells the segment crosses, so it can
            clip an occupied (inflated) cell and pass closer than
            ``robot_radius`` to an obstacle. ``"supercover"``: every cell the
            segment crosses must be free; use it when the clearance matters.
    """
    if line_of_sight not in ("bresenham", "supercover"):
        raise ValueError('line_of_sight must be "bresenham" or "supercover"')
    return _plan(_search.best_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, any_angle=True, supercover=line_of_sight == "supercover")


@tool(name="grid-planning.potential_field",
      summary="Reactive 2D path by descending an attractive/repulsive potential field.",
      tags=_TAGS)
def potential_field(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 0.5,
    robot_radius: float = 5.0,
    attractive_gain: float = 5.0,
    repulsive_gain: float = 100.0,
    margin: float = 30.0,
) -> GridPath:
    """Potential-field planner.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m].
        resolution: Potential grid cell size [m].
        robot_radius: Distance [m] within which an obstacle repels.
        attractive_gain: Gain of the goal attraction.
        repulsive_gain: Gain of the obstacle repulsion.
        margin: Width [m] of free border added around the scene.

    Not complete: it can stop in a local minimum. Then ``found`` is False,
    ``reason`` says why, and ``path`` still holds the partial descent.
    """
    points, reached, reason = _search.potential_field(
        start, goal, obstacles, resolution=resolution, robot_radius=robot_radius,
        attractive_gain=attractive_gain, repulsive_gain=repulsive_gain, margin=margin)
    return {"found": reached, "path": points, "length": _length(points),
            "expanded": len(points), "reason": reason}


@tool(name="grid-planning.bidirectional_breadth_first",
      summary="2D grid path with breadth-first search grown from both start and goal.",
      tags=_TAGS)
def bidirectional_breadth_first(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    connectivity: int = 8,
) -> GridPath:
    """Bidirectional breadth-first search; arguments as for ``grid-planning.a_star``.

    The two searches take turns, one cell each, and the path is joined at
    the first cell both have expanded. Expands far fewer cells than
    ``breadth_first``; the number of moves is near-minimal, not guaranteed.
    """
    return _plan(_search.bidirectional_breadth_first, start, goal, obstacles, resolution,
                 robot_radius, bounds, connectivity=connectivity)


@tool(name="grid-planning.a_star_variant",
      summary="2D grid path with an A* variant: beam search, iterative deepening, "
              "dynamic weighting or jump-point (key-point) search.",
      tags=_TAGS)
def a_star_variant(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    variant: str,
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    beam_capacity: int = 30,
    epsilon: float = 4.0,
    upper_bound_depth: int = 500,
    max_corner: float = 5.0,
    numerics: str = "corrected",
) -> GridPath:
    """The A* variants of PythonRobotics' ``a_star_variants.py`` (8-connected).

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m].
        variant: ``"beam"`` keeps only the ``beam_capacity`` best open cells
            (fast, can miss a path that exists); ``"iterative_deepening"``
            only queues successors up to an f cut-off taken from the previous
            expansion; ``"dynamic_weighting"`` weights the heuristic by
            ``1 + epsilon`` at first and relaxes it to 1 over
            ``upper_bound_depth`` expansions; ``"jump_point"`` searches only
            over obstacle corners and the midpoints between mutually visible
            corners, and returns just those turning points.
        resolution: Grid cell size [m].
        robot_radius: Obstacle inflation radius [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` [m]; default is the bounding
            box of obstacles, start and goal.
        beam_capacity: Open-list size kept by ``"beam"`` [cells].
        epsilon: Extra heuristic weight at depth 0 for ``"dynamic_weighting"``.
        upper_bound_depth: Expansions over which that weight decays to 1.
        max_corner: Longest hop between two key points for ``"jump_point"``
            [cells]. Start and goal must each be within it of a key point
            (or of each other), in line of sight.
        numerics: ``"corrected"`` (default) or ``"upstream"``. Upstream lets
            the dynamic weight go negative past ``upper_bound_depth``, and its
            jump-point search uses a sampled line-of-sight test that is half
            a cell off (segments can clip obstacle cells) and mixes cost
            units. ``"upstream"`` reproduces those numbers exactly.

    None of the variants is optimal. ``expanded`` counts expanded cells
    (key points for ``"jump_point"``).
    """
    if variant not in _variants.VARIANTS:
        raise ValueError(f"variant must be one of {_variants.VARIANTS}")
    if numerics not in _variants.NUMERICS:
        raise ValueError(f"numerics must be one of {_variants.NUMERICS}")
    if beam_capacity < 1:
        raise ValueError("beam_capacity must be >= 1")
    if epsilon < 0 or upper_bound_depth <= 0:
        raise ValueError("epsilon must be >= 0 and upper_bound_depth > 0")
    if max_corner <= 0:
        raise ValueError("max_corner must be > 0")
    if variant == "jump_point":
        return _plan(_variants.jump_point, start, goal, obstacles, resolution, robot_radius,
                     bounds, max_corner=max_corner, numerics=numerics,
                     no_path="no path over the key points: goal is unreachable from start "
                             "or max_corner is too small")
    no_path = "no path: goal is unreachable from start"
    if variant == "beam":
        no_path += " or fell off the beam (raise beam_capacity)"
    return _plan(_variants.grid_variant, start, goal, obstacles, resolution, robot_radius,
                 bounds, no_path=no_path, variant=variant, beam_capacity=beam_capacity,
                 epsilon=epsilon, upper_bound_depth=upper_bound_depth, numerics=numerics)


def _replan(planner, start, goal, obstacles, new_obstacles, resolution, robot_radius,
            bounds) -> ReplanPath:
    grid = Grid(obstacles, resolution, robot_radius, bounds, extra_points=[start, goal])
    schedule = _dynamic.reveal_schedule(grid, new_obstacles, robot_radius)
    s, g = grid.to_index(start), grid.to_index(goal)
    problem = _endpoint_problem(grid, s, g)
    if problem:
        return {"found": False, "path": [], "length": 0.0, "replans": 0, "expanded": 0,
                "reason": problem}
    cells, found, reason, replans, expanded = planner(grid, s, g, schedule)
    points = [grid.to_position(c) for c in cells]
    return {"found": found, "path": points, "length": _length(points), "replans": replans,
            "expanded": expanded, "reason": reason}


@tool(name="grid-planning.d_star",
      summary="Drive a 2D grid path with D*, repairing the plan when the next cell "
              "turns out to be blocked by a new obstacle.",
      tags=_TAGS)
def d_star(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    new_obstacles: list[list[float]] | None = None,
) -> ReplanPath:
    """D* run as one simulation: plan, drive, meet new obstacles, repair.

    The robot plans on ``obstacles``, then moves one cell per step along the
    plan. ``new_obstacles`` appear in the world while it drives. As in
    PythonRobotics' ``dstar.py`` the robot only notices one when the next
    cell of its plan is blocked; it then repairs the plan from where it
    stands (one "replan") and carries on.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points known from the start [m].
        resolution: Grid cell size [m].
        robot_radius: Obstacle inflation radius [m], also applied to
            ``new_obstacles``.
        bounds: ``[min_x, min_y, max_x, max_y]`` [m]; default is the bounding
            box of ``obstacles``, start and goal (``new_obstacles`` outside
            it are ignored).
        new_obstacles: ``[[x, y, step], ...]``: an obstacle point [m] that
            appears once the robot has made ``step`` moves (``0`` = right
            after the first plan, before it moves; upstream's demo). A point
            that would cover the robot's current cell or the goal cell is
            skipped for that cell.

    ``path`` is what was driven, not a plan: with new obstacles it can be
    longer than the shortest path. When ``found`` is False it ends where
    the robot stopped.
    """
    return _replan(_dynamic.d_star, start, goal, obstacles, new_obstacles, resolution,
                   robot_radius, bounds)


@tool(name="grid-planning.d_star_lite",
      summary="Drive a 2D grid path with D* Lite, repairing the plan each time "
              "new obstacles are reported.",
      tags=_TAGS)
def d_star_lite(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    new_obstacles: list[list[float]] | None = None,
) -> ReplanPath:
    """D* Lite run as one simulation: plan, drive, learn of obstacles, repair.

    Arguments and result as for ``grid-planning.d_star``. The difference is
    the sensing model, which is that of PythonRobotics' ``d_star_lite.py``:
    every obstacle is reported to the planner at the step it appears,
    wherever it is, and each step with a report is one "replan" (so the robot
    turns round as soon as its route is cut, not on contact). Row ``k`` of
    upstream's ``spoofed_ox`` / ``spoofed_oy`` is ``step = k + 1`` here.
    """
    return _replan(_dynamic.d_star_lite, start, goal, obstacles, new_obstacles, resolution,
                   robot_radius, bounds)


@tool(name="grid-planning.flow_field",
      summary="Flow field to a goal over obstacles and terrain costs: cost-to-goal per "
              "cell, a move direction per cell, and the path from a start.",
      tags=_TAGS)
def flow_field(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    cost_zones: list[list[float]] | None = None,
    free_cost: float = 1.0,
) -> FlowField:
    """Flow-field pathfinding: one field serves every start that shares the goal.

    Args:
        start: ``[x, y]`` start position [m] of the path to extract.
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m].
        resolution: Grid cell size [m].
        robot_radius: Obstacle inflation radius [m].
        bounds: ``[min_x, min_y, max_x, max_y]`` [m]; default is the bounding
            box of obstacles, start and goal.
        cost_zones: ``[[x, y, cost], ...]``: terrain cost of the cell nearest
            to ``[x, y]`` [m]. Upstream uses 7 for "medium" and 20 for "hard"
            ground. Later entries win; obstacles win over zones; points
            outside the grid are ignored.
        free_cost: Terrain cost of every other free cell (upstream: 1).

    Entering a cell costs 10 (straight) or 14 (diagonal) plus its terrain
    cost; ``integration_field`` is the cheapest total to the goal in those
    units and ``flow`` points each cell at its cheapest neighbour. Both are
    indexed ``[ix][iy]`` from ``origin``. They are returned even when the
    start is blocked or cut off (``found`` False); they are empty only when
    the goal itself is blocked or out of bounds.
    """
    grid = Grid(obstacles, resolution, robot_radius, bounds, extra_points=[start, goal])
    cost = _field.cost_field(grid, cost_zones, free_cost)
    s, g = grid.to_index(start), grid.to_index(goal)
    out: FlowField = {
        "found": False, "path": [], "length": 0.0, "expanded": 0, "reason": "ok",
        "origin": [float(grid.min_x), float(grid.min_y)], "resolution": grid.resolution,
        "integration_field": [], "flow": [],
    }
    if not grid.is_free(g):
        out["reason"] = ("goal is inside an inflated obstacle" if grid.in_bounds(g)
                         else "start or goal is outside the grid bounds")
        return out
    integ, out["expanded"] = _field.integration_field(grid, g, cost)
    vec = _field.vector_field(integ, g)
    out["integration_field"] = np.where(np.isfinite(integ), integ, -1.0).tolist()
    out["flow"] = vec.tolist()
    problem = _endpoint_problem(grid, s, g)
    cells = None if problem else _field.follow(vec, integ, s, g)
    if cells is None:
        out["reason"] = problem or "no path: goal is unreachable from start"
        return out
    out["path"] = [grid.to_position(c) for c in cells]
    out["length"] = _length(out["path"])
    out["found"] = True
    return out


@tool(name="grid-planning.bug",
      summary="Reactive 2D path with a Bug planner (bug0, bug1 or bug2): head for the "
              "goal, walk around whatever is in the way.",
      tags=_TAGS)
def bug(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    variant: str,
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    max_steps: int = 10000,
    lap: str = "driven",
) -> GridPath:
    """Bug planners: no map search, only "towards the goal" and "follow the wall".

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m]; fill solid
            obstacles, the robot walks the free cells that touch them.
        variant: ``"bug0"`` leaves the wall as soon as the step towards the
            goal is free; ``"bug1"`` circles the whole obstacle, then leaves
            from the wall cell nearest the goal; ``"bug2"`` leaves where the
            wall crosses the start-goal line again.
        resolution: Grid cell size [m].
        robot_radius: Obstacle inflation radius [m] (``0`` = the obstacle
            cells themselves, as upstream).
        bounds: ``[min_x, min_y, max_x, max_y]`` [m]; default is the bounding
            box of obstacles, start and goal grown by one cell, so that
            obstacles on its edge can still be walked around.
        max_steps: Iteration limit; reaching it is a clean failure.
        lap: ``"driven"`` (default) keeps Bug1's lap around each obstacle in
            ``path``; ``"upstream"`` drops it as PythonRobotics does, which
            leaves a jump in the path. Ignored by bug0 and bug2.

    Not complete on a grid: wall following never revisits a cell, so the
    robot can run into a dead end. Then ``found`` is False, ``reason`` says
    so, and ``path`` holds the cells walked so far. ``expanded`` is the
    number of cells in ``path``.
    """
    if variant not in _bug.VARIANTS:
        raise ValueError(f"variant must be one of {_bug.VARIANTS}")
    if lap not in _bug.LAPS:
        raise ValueError(f"lap must be one of {_bug.LAPS}")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if resolution <= 0:
        raise ValueError("resolution must be > 0")
    if bounds is None:
        pts = np.vstack([np.asarray(obstacles, dtype=float).reshape(-1, 2),
                         np.asarray([start, goal], dtype=float)])
        lo, hi = pts.min(axis=0) - resolution, pts.max(axis=0) + resolution
        bounds = [lo[0], lo[1], hi[0], hi[1]]
    grid = Grid(obstacles, resolution, robot_radius, bounds)
    s, g = grid.to_index(start), grid.to_index(goal)
    problem = _endpoint_problem(grid, s, g)
    if problem:
        return _fail(problem)
    if variant == "bug1":
        cells, found, reason = _bug.bug1(grid, s, g, max_steps, lap)
    else:
        cells, found, reason = getattr(_bug, variant)(grid, s, g, max_steps)
    points = [grid.to_position(c) for c in cells]
    return {"found": found, "path": points, "length": _length(points),
            "expanded": len(points), "reason": reason}
