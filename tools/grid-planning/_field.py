"""Flow-field planner ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/FlowField/flowfield.py`` (Sarim Mehdi).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same three steps as upstream: a cost field (terrain cost per cell), an
integration field (cheapest cost-to-goal, where entering a cell costs
10 for a straight move or 14 for a diagonal one plus the cell's terrain
cost) and a vector field (each cell points at its cheapest neighbour).

Differences from upstream: the integration field is computed with Dijkstra
instead of a FIFO relaxation (same fixed point, same numbers); cells off the
grid are skipped instead of raising ``KeyError``; a start that cannot reach
the goal is reported instead of looping forever; terrain is given as
``[x, y, cost]`` points rather than as 'medium'/'hard' labels (upstream's
labels are costs 7 and 20, free cells cost 1).
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from ._grid import Grid

#: Neighbour order upstream scans when it picks the cheapest neighbour.
_OFFSETS = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1))


def cost_field(grid: Grid, cost_zones, free_cost=1.0):
    """Terrain cost per cell; later zone points override earlier ones."""
    if not free_cost > 0:
        raise ValueError("free_cost must be > 0")
    cost = np.full(grid.occupied.shape, float(free_cost))
    zones = np.asarray([] if cost_zones is None else cost_zones, dtype=float)
    if zones.size and (zones.ndim != 2 or zones.shape[1] != 3):
        raise ValueError("cost_zones must be [[x, y, cost], ...]")
    for x, y, c in zones.reshape(-1, 3).tolist():
        if not c > 0 or not math.isfinite(c):
            raise ValueError("cost zone costs must be finite and > 0")
        cell = grid.to_index((x, y))
        if grid.in_bounds(cell):
            cost[cell] = c
    return cost


def integration_field(grid: Grid, goal, cost):
    """Cheapest cost-to-goal per cell (``inf`` where blocked or cut off)."""
    integ = np.full(grid.occupied.shape, math.inf)
    integ[goal] = 0.0
    heap = [(0.0, goal)]
    done = 0
    while heap:
        value, cell = heapq.heappop(heap)
        if value > integ[cell]:
            continue
        done += 1
        for i, j in _OFFSETS:
            nxt = (cell[0] + i, cell[1] + j)
            if (i == 0 and j == 0) or not grid.is_free(nxt):
                continue
            new = value + cost[nxt] + (10.0 if i == 0 or j == 0 else 14.0)
            if new < integ[nxt]:
                integ[nxt] = new
                heapq.heappush(heap, (new, nxt))
    return integ, done


def vector_field(integ, goal):
    """Offset ``(dx, dy)`` to the cheapest neighbour of every cell.

    ``(0, 0)`` at the goal and wherever the goal cannot be reached. Ties go
    to the first neighbour in upstream's scan order.
    """
    xw, yw = integ.shape
    padded = np.full((xw + 2, yw + 2), math.inf)
    padded[1:-1, 1:-1] = integ
    stack = np.stack([padded[1 + a:1 + a + xw, 1 + b:1 + b + yw] for a, b in _OFFSETS])
    best = np.argmin(stack, axis=0)
    vec = np.asarray(_OFFSETS, dtype=int)[best]
    vec[~np.isfinite(integ)] = 0
    vec[goal] = 0
    return vec


def follow(vec, integ, start, goal):
    """Cells visited from ``start`` by following the vectors, or ``None``."""
    if not math.isfinite(integ[start]):
        return None
    path = [start]
    while path[-1] != goal:
        x, y = path[-1]
        dx, dy = vec[x, y]
        path.append((x + int(dx), y + int(dy)))
    return path
