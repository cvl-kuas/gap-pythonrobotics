"""Grid search planners ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT,
Copyright (c) 2016 - now Atsushi Sakai and other contributors):

- ``PathPlanning/AStar/a_star.py``
- ``PathPlanning/Dijkstra/dijkstra.py``
- ``PathPlanning/BreadthFirstSearch/breadth_first_search.py``
- ``PathPlanning/DepthFirstSearch/depth_first_search.py``
- ``PathPlanning/GreedyBestFirstSearch/greedy_best_first_search.py``
- ``PathPlanning/BidirectionalAStar/bidirectional_a_star.py``
- ``PathPlanning/BidirectionalBreadthFirstSearch/bidirectional_breadth_first_search.py``
- ``PathPlanning/ThetaStar/theta_star.py``
- ``PathPlanning/PotentialFieldPlanning/potential_field_planning.py``

The algorithms are the same; the open set is a binary heap instead of a
linear scan over a dict, plotting is removed, and every planner returns a
start→goal list of cells (or ``None``) plus the number of expanded cells.
"""

from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

from ._grid import MOTIONS_4, MOTIONS_8, Grid


def _motions(connectivity: int):
    if connectivity == 8:
        return MOTIONS_8
    if connectivity == 4:
        return MOTIONS_4
    raise ValueError("connectivity must be 4 or 8")


def _backtrack(parents: dict, cell) -> list:
    path = [cell]
    while parents[cell] is not None:
        cell = parents[cell]
        path.append(cell)
    path.reverse()
    return path


def best_first(grid: Grid, start, goal, *, connectivity=8, cost_weight=1.0,
               heuristic_weight=1.0, any_angle=False, supercover=False):
    """Generic best-first search: priority = cost_weight*g + heuristic_weight*h.

    ``(1, 1)`` is A*, ``(1, 0)`` Dijkstra, ``(0, 1)`` greedy best-first.
    ``any_angle=True`` adds the Theta* parent-shortcut step; ``supercover``
    selects its line-of-sight test (see ``Grid.line_of_sight``).
    """
    motions = _motions(connectivity)
    g = {start: 0.0}
    parents = {start: None}
    closed = set()
    tie = 0
    heap = [(0.0, tie, start)]
    while heap:
        _, _, current = heapq.heappop(heap)
        if current in closed:
            continue
        if current == goal:
            return _backtrack(parents, goal), len(closed)
        closed.add(current)
        for dx, dy, step in motions:
            nxt = (current[0] + dx, current[1] + dy)
            if nxt in closed or not grid.is_free(nxt):
                continue
            parent, cost = current, g[current] + step
            if any_angle and parents[current] is not None:
                grand = parents[current]
                if grid.line_of_sight(grand, nxt, supercover):
                    parent = grand
                    cost = g[grand] + math.hypot(nxt[0] - grand[0], nxt[1] - grand[1])
            if cost < g.get(nxt, math.inf):
                g[nxt] = cost
                parents[nxt] = parent
                h = math.hypot(nxt[0] - goal[0], nxt[1] - goal[1])
                tie += 1
                heapq.heappush(heap, (cost_weight * cost + heuristic_weight * h, tie, nxt))
    return None, len(closed)


def breadth_first(grid: Grid, start, goal, *, connectivity=8):
    motions = _motions(connectivity)
    parents = {start: None}
    queue = deque([start])
    expanded = 0
    while queue:
        current = queue.popleft()
        expanded += 1
        if current == goal:
            return _backtrack(parents, goal), expanded
        for dx, dy, _ in motions:
            nxt = (current[0] + dx, current[1] + dy)
            if nxt not in parents and grid.is_free(nxt):
                parents[nxt] = current
                queue.append(nxt)
    return None, expanded


def depth_first(grid: Grid, start, goal, *, connectivity=8):
    motions = _motions(connectivity)
    parents = {start: None}
    stack = [start]
    closed = set()
    while stack:
        current = stack.pop()
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            return _backtrack(parents, goal), len(closed)
        for dx, dy, _ in motions:
            nxt = (current[0] + dx, current[1] + dy)
            if nxt not in closed and grid.is_free(nxt):
                parents[nxt] = current
                stack.append(nxt)
    return None, len(closed)


def bidirectional_a_star(grid: Grid, start, goal, *, connectivity=8):
    """A* grown from both ends; stops when the two closed sets meet.

    Like upstream, the join is the first meeting cell, so the path is
    near-optimal rather than guaranteed optimal.
    """
    motions = _motions(connectivity)
    g = ({start: 0.0}, {goal: 0.0})
    parents = ({start: None}, {goal: None})
    closed = (set(), set())
    targets = (goal, start)
    heaps = ([(0.0, 0, start)], [(0.0, 0, goal)])
    tie = 0
    while heaps[0] and heaps[1]:
        for side in (0, 1):
            current = None
            while heaps[side]:
                _, _, cand = heapq.heappop(heaps[side])
                if cand not in closed[side]:
                    current = cand
                    break
            if current is None:
                return None, len(closed[0]) + len(closed[1])
            closed[side].add(current)
            if current in closed[1 - side]:
                fwd = _backtrack(parents[0], current)
                bwd = _backtrack(parents[1], current)
                bwd.reverse()
                return fwd + bwd[1:], len(closed[0]) + len(closed[1])
            target = targets[side]
            for dx, dy, step in motions:
                nxt = (current[0] + dx, current[1] + dy)
                if nxt in closed[side] or not grid.is_free(nxt):
                    continue
                cost = g[side][current] + step
                if cost < g[side].get(nxt, math.inf):
                    g[side][nxt] = cost
                    parents[side][nxt] = current
                    tie += 1
                    h = math.hypot(nxt[0] - target[0], nxt[1] - target[1])
                    heapq.heappush(heaps[side], (cost + h, tie, nxt))
    return None, len(closed[0]) + len(closed[1])


def bidirectional_breadth_first(grid: Grid, start, goal, *, connectivity=8):
    """Breadth-first search grown from both ends, one cell per side per round.

    Same expansion order as upstream, so the same path comes back. The join
    is the first cell one side pops that the other has already popped;
    upstream's path lists that cell twice, here it appears once.
    """
    motions = _motions(connectivity)
    parents = ({start: None}, {goal: None})
    queues = (deque([start]), deque([goal]))
    closed = (set(), set())
    while queues[0] and queues[1]:
        current = (queues[0].popleft(), queues[1].popleft())
        closed[0].add(current[0])
        closed[1].add(current[1])
        meet = None
        if current[0] in closed[1]:
            meet = current[0]
        elif current[1] in closed[0]:
            meet = current[1]
        if meet is not None:
            fwd = _backtrack(parents[0], meet)
            bwd = _backtrack(parents[1], meet)
            bwd.reverse()
            return fwd + bwd[1:], len(closed[0]) + len(closed[1])
        for dx, dy, _ in motions:
            for side in (0, 1):
                nxt = (current[side][0] + dx, current[side][1] + dy)
                if nxt not in parents[side] and grid.is_free(nxt):
                    parents[side][nxt] = current[side]
                    queues[side].append(nxt)
    return None, len(closed[0]) + len(closed[1])


def potential_field(start, goal, obstacles, *, resolution, robot_radius,
                    attractive_gain=5.0, repulsive_gain=100.0, margin=30.0,
                    oscillation_window=3, max_steps=10000):
    """Greedy descent on an attractive + repulsive potential.

    Returns ``(points, reached, reason)`` with ``points`` in metres. A local
    minimum shows up as an oscillation and ends the descent early.
    """
    from scipy.spatial import cKDTree

    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    obs = np.asarray(obstacles, dtype=float).reshape(-1, 2)
    pts = np.vstack([obs, start, goal])
    lo = pts.min(axis=0) - margin / 2.0
    hi = pts.max(axis=0) + margin / 2.0
    xw = int(round((hi[0] - lo[0]) / resolution))
    yw = int(round((hi[1] - lo[1]) / resolution))
    xs = lo[0] + np.arange(xw) * resolution
    ys = lo[1] + np.arange(yw) * resolution
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pmap = 0.5 * attractive_gain * np.hypot(gx - goal[0], gy - goal[1])
    if len(obs) and robot_radius > 0:
        dq, _ = cKDTree(obs).query(np.column_stack([gx.ravel(), gy.ravel()]))
        dq = dq.reshape(xw, yw)
        near = dq <= robot_radius
        dq = np.maximum(dq, 0.1)
        pmap = pmap + np.where(
            near, 0.5 * repulsive_gain * (1.0 / dq - 1.0 / robot_radius) ** 2, 0.0)

    ix = int(round((start[0] - lo[0]) / resolution))
    iy = int(round((start[1] - lo[1]) / resolution))
    points = [[float(start[0]), float(start[1])]]
    recent: deque = deque(maxlen=oscillation_window)
    d = float(np.hypot(*(start - goal)))
    for _ in range(max_steps):
        if d < resolution:
            return points, True, "ok"
        best, best_cell = math.inf, None
        for dx, dy, _ in MOTIONS_8:
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < xw and 0 <= ny < yw and pmap[nx, ny] < best:
                best, best_cell = pmap[nx, ny], (nx, ny)
        if best_cell is None:
            return points, False, "left the potential map"
        ix, iy = best_cell
        x, y = float(xs[ix]), float(ys[iy])
        d = math.hypot(goal[0] - x, goal[1] - y)
        points.append([x, y])
        if (ix, iy) in recent:
            return points, False, "oscillation detected (local minimum)"
        recent.append((ix, iy))
    return points, d < resolution, "ok" if d < resolution else "max_steps reached"
