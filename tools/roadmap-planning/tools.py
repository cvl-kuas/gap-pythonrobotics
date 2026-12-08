"""roadmap-planning tool bundle — road-map path planners from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_roadmap.py``. Pure
numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

from gap_core.tools import tool

from . import _roadmap

_TAGS = ("planning", "navigation", "cpu")


class RoadmapPath(TypedDict):
    found: bool  # True iff the road map connects start to goal
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal; [] when no path
    length: float  # path length in metres (0.0 when not found)
    n_nodes: int  # number of road-map nodes (start and goal included)
    reason: str  # "ok", or why no path was returned


def _result(path, n_nodes, reason) -> RoadmapPath:
    if path is None:
        return {"found": False, "path": [], "length": 0.0, "n_nodes": int(n_nodes),
                "reason": reason}
    length = float(sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False)))
    return {"found": True, "path": path, "length": length, "n_nodes": int(n_nodes),
            "reason": "ok"}


@tool(name="roadmap-planning.visibility_road_map",
      summary="Shortest 2D path around polygon obstacles through a visibility graph of their expanded vertices.",
      tags=_TAGS)
def visibility_road_map(
    start: list[float],
    goal: list[float],
    obstacles: list[list[list[float]]],
    expand_distance: float = 5.0,
    min_clearance: float = 0.0,
    node_tolerance: float = 0.0,
) -> RoadmapPath:
    """Visibility road map: Dijkstra over mutually visible expanded vertices.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: Polygons ``[[[x, y], ...], ...]`` [m]; any winding, open
            or closed (first vertex repeated), at least 3 vertices each.
        expand_distance: Distance [m] each polygon vertex is pushed outwards
            (along its corner bisector) to become a road-map node. It is a
            vertex offset, not a guaranteed clearance.
        min_clearance: Reject road-map edges closer than this [m] to any
            polygon. ``0.0`` is upstream's rule: an edge only must not touch
            a polygon.
        node_tolerance: Distance [m] below which two nodes are the same
            node. ``0.0`` is exact; ``0.1`` is upstream's hard-coded value.
    """
    return _result(*_roadmap.visibility_road_map(
        start, goal, obstacles, expand_distance,
        node_tolerance=node_tolerance, min_clearance=min_clearance))


@tool(name="roadmap-planning.voronoi_road_map",
      summary="2D path that stays far from obstacle points by following their Voronoi diagram.",
      tags=_TAGS)
def voronoi_road_map(
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    robot_radius: float = 5.0,
    n_neighbors: int = 10,
    max_edge_len: float = 30.0,
    collision_check: str = "exact",
    node_tolerance: float = 0.0,
) -> RoadmapPath:
    """Voronoi road map: Dijkstra over the Voronoi vertices of the obstacles.

    Args:
        start: ``[x, y]`` start position [m].
        goal: ``[x, y]`` goal position [m].
        obstacles: ``[[x, y], ...]`` obstacle points [m] (sample walls
            densely; the Voronoi vertices between them are the road map).
        robot_radius: Robot radius [m]; every path segment keeps more than
            this distance from every obstacle point.
        n_neighbors: Edges kept per node (its nearest collision-free
            neighbours).
        max_edge_len: Longest allowed road-map edge [m].
        collision_check: ``"exact"`` tests the true segment-to-point
            distance; ``"upstream"`` samples the edge every ``robot_radius``
            as PythonRobotics does (can miss obstacles between samples).
        node_tolerance: Distance [m] below which a node counts as the start
            or goal. ``0.0`` is exact; ``0.1`` is upstream's hard-coded value.
    """
    return _result(*_roadmap.voronoi_road_map(
        start, goal, obstacles, robot_radius, n_neighbors=n_neighbors,
        max_edge_len=max_edge_len, collision_check=collision_check,
        node_tolerance=node_tolerance))
