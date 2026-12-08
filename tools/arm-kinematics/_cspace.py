"""Joint-space obstacle navigation for a 2-link planar arm, from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``ArmNavigation/arm_obstacle_navigation/arm_obstacle_navigation.py``
- ``ArmNavigation/arm_obstacle_navigation/arm_obstacle_navigation_2.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Joint space ``[-pi, pi)^2`` is cut into ``M x M`` cells, cell ``i`` standing
for the angle ``2*pi*i/M - pi``. A cell is occupied when either link (a line
segment) touches a circular obstacle. The grid is a torus: each axis wraps.

Differences from upstream:

- Upstream's ``astar_torus`` orders its open set by the heuristic alone, so
  it is a greedy best-first search and its routes are often far from shortest.
  ``search="a_star"`` (the default here) is a real A* with unit step cost and
  the exact wrap-around Manhattan heuristic, and returns a shortest route.
  ``search="greedy"`` reproduces upstream cell for cell, including its
  heuristic map and its lowest-index tie-breaking.
- The occupancy grid is vectorised; the open set is a heap.
- An occupied start or goal is a clean failure (upstream overwrites those
  cells and plans anyway). Cell angles are ``2*pi*i/M - pi`` for every ``M``
  (upstream's collision pass is off by half a cell when ``M`` is odd).
"""

from __future__ import annotations

import heapq
import math

import numpy as np


def check_obstacles(obstacles):
    obs = np.asarray(obstacles, dtype=float)
    if obs.size == 0:
        return np.zeros((0, 3))
    if obs.ndim != 2 or obs.shape[1] != 3 or not np.all(np.isfinite(obs)):
        raise ValueError("obstacles must be a list of [x, y, radius] rows")
    if np.any(obs[:, 2] < 0):
        raise ValueError("obstacle radius must be >= 0")
    return obs


def segment_circle_distance(a, b, centres):
    """Distance from circle centres ``(K, 2)`` to segments ``a→b`` (``(..., 2)``).

    Returns an array of shape ``(..., K)``.
    """
    a = np.asarray(a, dtype=float)[..., None, :]
    b = np.asarray(b, dtype=float)[..., None, :]
    line = b - a
    mag = np.linalg.norm(line, axis=-1)
    unit = line / mag[..., None]
    proj = np.clip(np.sum((centres - a) * unit, axis=-1), 0.0, mag)
    closest = a + unit * proj[..., None]
    return np.linalg.norm(closest - centres, axis=-1)


def cell_angles(m):
    return 2.0 * math.pi * np.arange(m) / m - math.pi


def occupancy_grid(lengths, obstacles, m):
    """``(M, M)`` bool array; ``[i, j]`` is True when ``(theta1_i, theta2_j)`` collides."""
    grid = np.zeros((m, m), dtype=bool)
    if len(obstacles) == 0:
        return grid
    theta = cell_angles(m)
    t1, t2 = np.meshgrid(theta, theta, indexing="ij")
    base = np.zeros((m, m, 2))
    elbow = np.stack([lengths[0] * np.cos(t1), lengths[0] * np.sin(t1)], axis=-1)
    wrist = elbow + np.stack([lengths[1] * np.cos(t1 + t2), lengths[1] * np.sin(t1 + t2)], axis=-1)
    centres, radii = obstacles[:, :2], obstacles[:, 2]
    for a, b in ((base, elbow), (elbow, wrist)):
        grid |= np.any(segment_circle_distance(a, b, centres) <= radii, axis=-1)
    return grid


def to_cell(angles, m):
    """Nearest grid cell of a joint configuration (wrapping)."""
    idx = np.rint((np.asarray(angles, dtype=float) + math.pi) * m / (2.0 * math.pi))
    return tuple(int(i) % m for i in idx)


def _neighbors(cell, m):
    i, j = cell
    return (((i - 1) % m, j), ((i + 1) % m, j), (i, (j - 1) % m), (i, (j + 1) % m))


def _upstream_heuristic_map(m, goal):
    """Upstream ``calc_heuristic_map``, including its in-place wrap pass."""
    x, y = np.meshgrid(np.arange(m), np.arange(m))
    h = np.abs(x - goal[1]) + np.abs(y - goal[0])
    for i in range(m):
        for j in range(m):
            h[i, j] = min(h[i, j],
                          m - i - 1 + h[m - 1, j],
                          i + h[0, j],
                          m - j - 1 + h[i, m - 1],
                          j + h[i, 0])
    return h


def _torus_manhattan(cell, goal, m):
    di, dj = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
    return min(di, m - di) + min(dj, m - dj)


def _backtrack(parents, cell):
    route = [cell]
    while parents[cell] is not None:
        cell = parents[cell]
        route.append(cell)
    route.reverse()
    return route


def greedy_torus(grid, start, goal):
    """Upstream ``astar_torus``: greedy best-first, ties to the lowest flat index."""
    m = grid.shape[0]
    h = _upstream_heuristic_map(m, goal)
    parents = {start: None}
    heap = [(int(h[start]), start[0] * m + start[1], start)]
    while heap:
        _, _, current = heapq.heappop(heap)
        if current == goal:
            return _backtrack(parents, goal)
        for nxt in _neighbors(current, m):
            if nxt in parents or grid[nxt]:
                continue
            parents[nxt] = current
            heapq.heappush(heap, (int(h[nxt]), nxt[0] * m + nxt[1], nxt))
    return None


def a_star_torus(grid, start, goal):
    """A* with unit step cost and the exact torus Manhattan heuristic (optimal)."""
    m = grid.shape[0]
    g = {start: 0}
    parents = {start: None}
    closed = set()
    heap = [(_torus_manhattan(start, goal, m), 0, start)]
    while heap:
        _, neg_g, current = heapq.heappop(heap)
        if current in closed:
            continue
        if current == goal:
            return _backtrack(parents, goal)
        closed.add(current)
        cost = g[current] + 1
        for nxt in _neighbors(current, m):
            if nxt in closed or grid[nxt] or cost >= g.get(nxt, math.inf):
                continue
            g[nxt] = cost
            parents[nxt] = current
            heapq.heappush(heap, (cost + _torus_manhattan(nxt, goal, m), -cost, nxt))
    return None


def unwrap_route(route, m):
    """Cells → joint angles, continuous across the ±pi seam (steps of 2*pi/M)."""
    step = 2.0 * math.pi / m
    i, j = route[0]
    path = [[i, j]]
    for (pi_, pj), (ci, cj) in zip(route, route[1:], strict=False):
        di = (ci - pi_ + m // 2) % m - m // 2
        dj = (cj - pj + m // 2) % m - m // 2
        i, j = i + di, j + dj
        path.append([i, j])
    return [[float(a * step - math.pi), float(b * step - math.pi)] for a, b in path]
