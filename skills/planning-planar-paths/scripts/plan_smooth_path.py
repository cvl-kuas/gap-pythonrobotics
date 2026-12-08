"""Plan a collision-free planar path on a grid, then smooth it with a spline.

Composes two tool bundles of this registry: a ``grid-planning`` search for
the route and ``curve-paths.cubic_spline`` for a curvature-continuous
version of it. The spline is only kept when it still clears every obstacle;
otherwise the grid polyline is returned unchanged.
"""

import math
from typing import TypedDict

from gap_core.errors import PlanningFailed

PLANNERS = (
    "a_star", "dijkstra", "theta_star", "bidirectional_a_star",
    "greedy_best_first", "breadth_first", "depth_first",
)


class Output(TypedDict):
    path: list[list[float]]  # [[x, y], ...] start → goal [m]
    yaw: list[float]  # heading at each path point [rad]
    curvature: list[float]  # curvature at each path point [1/m]
    path_length: float  # length of ``path`` [m]
    smoothed: bool  # False when the polyline was kept (spline cut a corner)
    waypoints: list[list[float]]  # the raw grid route the path was built from
    clearance: float  # smallest distance from ``path`` to an obstacle point [m]


def _clearance(path, obstacles) -> float:
    if not obstacles:
        return math.inf
    return min(math.dist(p, o) for p in path for o in obstacles)


def _polyline(points) -> tuple[list[float], float]:
    yaw, length = [], 0.0
    for a, b in zip(points, points[1:], strict=False):
        yaw.append(math.atan2(b[1] - a[1], b[0] - a[0]))
        length += math.dist(a, b)
    yaw.append(yaw[-1] if yaw else 0.0)
    return yaw, length


def run(
    ctx,
    *,
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    resolution: float = 1.0,
    robot_radius: float = 1.0,
    bounds: list[float] | None = None,
    planner: str = "a_star",
    ds: float = 0.1,
) -> Output:
    """Plan start → goal around obstacle points and return a smooth path.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m].
        resolution: Planning grid cell size [m].
        robot_radius: Obstacle inflation radius [m]; the returned path keeps
            more than this distance from every obstacle point.
        bounds: ``[min_x, min_y, max_x, max_y]`` planning area [m].
        planner: Which ``grid-planning`` tool finds the route.
        ds: Spacing of the smoothed path samples [m].

    Raises:
        PlanningFailed: no route exists (the subgraph's ``no_path`` exit).
    """
    if planner not in PLANNERS:
        raise ValueError(f"planner must be one of {PLANNERS}, got {planner!r}")

    route = ctx.tool(
        f"grid-planning.{planner}", start=start, goal=goal, obstacles=obstacles,
        resolution=resolution, robot_radius=robot_radius, bounds=bounds,
    )
    if not route["found"]:
        raise PlanningFailed(f"grid-planning.{planner}: {route['reason']}")
    waypoints = route["path"]

    if len(waypoints) >= 3:
        spline = ctx.tool("curve-paths.cubic_spline", waypoints=waypoints, ds=ds)
        clearance = _clearance(spline["path"], obstacles)
        if clearance > robot_radius:
            return {
                "path": spline["path"], "yaw": spline["yaw"],
                "curvature": spline["curvature"], "path_length": spline["length"],
                "smoothed": True, "waypoints": waypoints, "clearance": clearance,
            }

    yaw, length = _polyline(waypoints)
    return {
        "path": waypoints, "yaw": yaw, "curvature": [0.0] * len(waypoints),
        "path_length": length, "smoothed": False, "waypoints": waypoints,
        "clearance": _clearance(waypoints, obstacles),
    }
