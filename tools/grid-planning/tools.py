"""grid-planning tool bundle — 2D grid search planners from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_search.py`` and the
shared occupancy grid in ``_grid.py``. Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

from gap_core.tools import tool

from . import _search
from ._grid import Grid

_TAGS = ("planning", "navigation", "cpu")


class GridPath(TypedDict):
    found: bool  # True iff the path reaches the goal cell
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal; [] when no path (potential_field: the partial descent)
    length: float  # path length in metres (0.0 when not found)
    expanded: int  # number of grid cells the search expanded
    reason: str  # "ok", or why no path was returned


def _fail(reason: str, expanded: int = 0) -> GridPath:
    return {"found": False, "path": [], "length": 0.0, "expanded": expanded, "reason": reason}


def _length(points) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False)))


def _plan(search, start, goal, obstacles, resolution, robot_radius, bounds, **kwargs) -> GridPath:
    grid = Grid(obstacles, resolution, robot_radius, bounds, extra_points=[start, goal])
    s, g = grid.to_index(start), grid.to_index(goal)
    if not grid.in_bounds(s) or not grid.in_bounds(g):
        return _fail("start or goal is outside the grid bounds")
    if not grid.is_free(s):
        return _fail("start is inside an inflated obstacle")
    if not grid.is_free(g):
        return _fail("goal is inside an inflated obstacle")
    cells, expanded = search(grid, s, g, **kwargs)
    if cells is None:
        return _fail("no path: goal is unreachable from start", expanded)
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
) -> GridPath:
    """Theta*: A* whose path segments may cut across cells in line of sight.

    The returned path holds only the turning points, not every cell.
    Arguments as for ``grid-planning.a_star``.
    """
    return _plan(_search.best_first, start, goal, obstacles, resolution, robot_radius,
                 bounds, any_angle=True)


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
