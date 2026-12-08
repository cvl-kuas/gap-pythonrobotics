"""coverage-planning tool bundle — coverage path planners from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_sweep.py``,
``_wavefront.py`` and ``_stc.py``. Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _stc, _sweep, _wavefront

_TAGS = ("planning", "coverage", "cpu")


class SweepPath(TypedDict):
    found: bool  # True iff a non-empty sweep path was produced
    path: list[list[float]]  # [[x, y], ...] waypoints in metres (cell centres), in driving order
    length: float  # path length in metres
    n_free: int  # cells to cover: centre inside the polygon, one cell away from its outside
    n_covered: int  # of those, cells the path passes over
    coverage_ratio: float  # n_covered / n_free (0.0 when n_free is 0)
    reason: str  # "ok", or why the path is empty / stopped early


class GridCoveragePath(TypedDict):
    found: bool  # True iff a path from start to goal was produced
    path: list[list[float]]  # [[x, y], ...] cell centres in metres, start → goal
    cells: list[list[int]]  # the same path as grid indices [[ix, iy], ...]
    length: float  # path length in metres
    n_free: int  # free cells in the grid
    n_covered: int  # distinct free cells on the path
    coverage_ratio: float  # n_covered / n_free
    reason: str  # "ok", or why no path was returned


class SpanningTreeCoverage(TypedDict):
    found: bool  # True iff a coverage tour was produced
    path: list[list[float]]  # [[x, y], ...] sub-cell centres in metres, one grid step apart
    cells: list[list[int]]  # the same path as grid indices [[ix, iy], ...]
    route: list[list[float]]  # [[x, y], ...] centres of the 2x2 mega cells in visiting order
    edges: list[list[list[float]]]  # spanning tree: [[[x, y], [x, y]], ...] between mega-cell centres
    length: float  # path length in metres
    n_free: int  # free cells in the grid
    n_covered: int  # distinct free cells on the path
    coverage_ratio: float  # n_covered / n_free
    reason: str  # "ok", or why no tour was returned


def _length(points) -> float:
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False)))


def _occupancy(grid, resolution, origin, occupied_threshold):
    occ = np.asarray(grid, dtype=float)
    if occ.ndim != 2 or occ.size == 0:
        raise ValueError("grid must be a non-empty 2D array indexed [ix][iy]")
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    org = np.zeros(2) if origin is None else np.asarray(origin, dtype=float).reshape(-1)
    if org.shape != (2,):
        raise ValueError("origin must be [x, y]")
    return ~(occ < occupied_threshold), org  # NaN counts as occupied


def _to_cell(point, origin, resolution, name):
    p = np.asarray(point, dtype=float).reshape(-1)
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be a finite [x, y]")
    idx = np.round((p - origin) / resolution)
    return int(idx[0]), int(idx[1])


def _positions(cells, origin, resolution, offset=0.0, scale=1.0):
    return [[float(origin[0] + (scale * c[0] + offset) * resolution),
             float(origin[1] + (scale * c[1] + offset) * resolution)] for c in cells]


def _in_grid(cell, shape) -> bool:
    return 0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1]


def _coverage(cells, occupied):
    n_free = int(np.count_nonzero(~occupied))
    n_covered = len({c for c in cells if not occupied[c]})
    return {"n_free": n_free, "n_covered": n_covered,
            "coverage_ratio": n_covered / n_free if n_free else 0.0}


@tool(name="coverage-planning.grid_sweep",
      summary="Back-and-forth (lawnmower) coverage path over the inside of a polygon.",
      tags=_TAGS)
def grid_sweep(
    polygon: list[list[float]],
    resolution: float,
    moving_direction: int = 1,
    sweeping_direction: int = 1,
) -> SweepPath:
    """Grid-based sweep coverage of a polygon.

    The sweep lines run parallel to the polygon's longest edge.

    Args:
        polygon: ``[[x, y], ...]`` boundary of the area [m], either winding;
            closed automatically.
        resolution: Cell size = spacing between sweep lines [m] (the tool or
            sensor footprint width).
        moving_direction: ``1`` starts along the longest edge's direction
            ("right"), ``-1`` against it ("left").
        sweeping_direction: ``1`` sweeps towards the left-hand side of the
            longest edge ("up"), ``-1`` towards its right-hand side ("down").
    """
    path, n_free, n_covered, _, reason = _sweep.grid_sweep(
        polygon, resolution, moving_direction, sweeping_direction)
    points = path.tolist()
    return {"found": bool(points), "path": points, "length": _length(points),
            "n_free": n_free, "n_covered": n_covered,
            "coverage_ratio": n_covered / n_free if n_free else 0.0, "reason": reason}


@tool(name="coverage-planning.wavefront",
      summary="Coverage path over the free cells of an occupancy grid, from a start cell to a goal cell.",
      tags=_TAGS)
def wavefront(
    grid: list[list[float]],
    start: list[float],
    goal: list[float],
    resolution: float = 1.0,
    origin: list[float] | None = None,
    transform_type: str = "path",
    distance_type: str = "chessboard",
    alpha: float = 0.01,
    backtracking: str = "connected",
    transform_solver: str = "dijkstra",
    occupied_threshold: float = 0.5,
) -> GridCoveragePath:
    """Wavefront coverage with a distance or path transform.

    Args:
        grid: Occupancy grid indexed ``grid[ix][iy]``; a cell is an obstacle
            when its value is ``>= occupied_threshold``.
        start: ``[x, y]`` start position [m] (snapped to the nearest cell).
        goal: ``[x, y]`` position [m] where the coverage ends. Equal to
            ``start`` for a tour that returns.
        resolution: Cell size [m].
        origin: ``[x, y]`` of the centre of cell ``(0, 0)`` [m]; default
            ``[0, 0]``, so with ``resolution=1`` positions are cell indices.
        transform_type: ``"distance"`` (cost-to-goal) or ``"path"``
            (cost-to-goal plus ``alpha`` times the distance to the nearest
            obstacle).
        distance_type: ``"chessboard"`` (diagonal steps cost 1) or
            ``"euclidean"`` (they cost sqrt(2)).
        alpha: Weight of the obstacle-distance term of the path transform.
        backtracking: ``"connected"`` joins the path through free cells when
            the walk has to back out of a dead end; ``"upstream"`` jumps
            there as PythonRobotics does (the path is then not continuous).
        transform_solver: ``"dijkstra"`` (exact transform) or ``"upstream"``
            (PythonRobotics' single breadth-first pass).
        occupied_threshold: Occupancy value from which a cell is an obstacle.
    """
    occupied, org = _occupancy(grid, resolution, origin, occupied_threshold)
    stats = _coverage([], occupied)

    def fail(reason: str) -> GridCoveragePath:
        return {"found": False, "path": [], "cells": [], "length": 0.0, **stats,
                "reason": reason}

    s = _to_cell(start, org, resolution, "start")
    g = _to_cell(goal, org, resolution, "goal")
    # validate the option strings before any early exit
    for name, value, allowed in (("backtracking", backtracking, ("connected", "upstream")),
                                 ("transform_solver", transform_solver, ("dijkstra", "upstream")),
                                 ("transform_type", transform_type, ("distance", "path")),
                                 ("distance_type", distance_type, ("chessboard", "euclidean"))):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}")
    if not _in_grid(s, occupied.shape) or not _in_grid(g, occupied.shape):
        return fail("start or goal is outside the grid")
    if occupied[s]:
        return fail("start is on an occupied cell")
    if occupied[g]:
        return fail("goal is on an occupied cell")
    t = _wavefront.transform(occupied, g, distance_type, transform_type, alpha, transform_solver)
    if not np.isfinite(t[s]):
        return fail("no path: goal is unreachable from start")
    cells = _wavefront.wavefront(t, s, g, backtracking)
    points = _positions(cells, org, resolution)
    return {"found": True, "path": points, "cells": [list(c) for c in cells],
            "length": _length(points), **_coverage(cells, occupied), "reason": "ok"}


@tool(name="coverage-planning.spiral_spanning_tree",
      summary="Closed coverage tour of an occupancy grid that circles a spanning tree of 2x2 cell blocks (Spiral-STC).",
      tags=_TAGS)
def spiral_spanning_tree(
    grid: list[list[float]],
    start: list[float],
    resolution: float = 1.0,
    origin: list[float] | None = None,
    tour: str = "circumnavigate",
    occupied_threshold: float = 0.5,
) -> SpanningTreeCoverage:
    """Spiral spanning tree coverage (Spiral-STC).

    Args:
        grid: Occupancy grid indexed ``grid[ix][iy]`` with an even number of
            cells along both axes; a cell is an obstacle when its value is
            ``>= occupied_threshold``. Cells are grouped 2x2 into mega cells
            and only completely free mega cells are covered.
        start: ``[x, y]`` start position [m] (snapped to the nearest cell);
            its mega cell is the root of the spanning tree.
        resolution: Cell size [m].
        origin: ``[x, y]`` of the centre of cell ``(0, 0)`` [m]; default
            ``[0, 0]``.
        tour: ``"circumnavigate"`` returns the closed loop around the tree,
            starting and ending on the start cell; ``"upstream"`` returns
            PythonRobotics' own (open, occasionally repeating) path.
        occupied_threshold: Occupancy value from which a cell is an obstacle.
    """
    occupied, org = _occupancy(grid, resolution, origin, occupied_threshold)
    if occupied.shape[0] % 2 or occupied.shape[1] % 2:
        raise ValueError("grid must have an even number of cells along both axes")
    if tour not in ("circumnavigate", "upstream"):
        raise ValueError('tour must be "circumnavigate" or "upstream"')
    stats = _coverage([], occupied)

    def fail(reason: str) -> SpanningTreeCoverage:
        return {"found": False, "path": [], "cells": [], "route": [], "edges": [],
                "length": 0.0, **stats, "reason": reason}

    s = _to_cell(start, org, resolution, "start")
    if not _in_grid(s, occupied.shape):
        return fail("start is outside the grid")
    usable = _stc.merge(occupied)
    root = (s[0] // 2, s[1] // 2)
    if not usable[root]:
        return fail("start's 2x2 mega cell is not completely free")
    tree, upstream_route = _stc.spanning_tree(usable, root)
    if tour == "upstream":
        cells, reason = _stc.upstream_tour(tree, upstream_route, ~occupied)
        if cells is None:
            return fail(reason)
        route = upstream_route
    else:
        cells = _stc.circumnavigate(tree, s)
        megas = [(c[0] // 2, c[1] // 2) for c in cells]
        route = [m for k, m in enumerate(megas) if k == 0 or m != megas[k - 1]]
    points = _positions(cells, org, resolution)
    centre = dict(offset=0.5, scale=2.0)
    edges = [[a, b] for a, b in zip(_positions([e[0] for e in tree], org, resolution, **centre),
                                    _positions([e[1] for e in tree], org, resolution, **centre),
                                    strict=True)]
    return {"found": True, "path": points, "cells": [list(c) for c in cells],
            "route": _positions(route, org, resolution, **centre), "edges": edges,
            "length": _length(points), **_coverage(cells, occupied), "reason": "ok"}
