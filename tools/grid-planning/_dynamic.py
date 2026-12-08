"""Replanning grid planners (D* and D* Lite) ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/DStar/dstar.py`` (Nirnay Roy)
- ``PathPlanning/DStarLite/d_star_lite.py`` (vss2sn)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Both are run here as one stateless simulation: plan on the known map, drive
the plan one cell at a time, let obstacles appear after a given number of
moves, repair the plan, and return the cells actually driven.

Kept from upstream: D*'s ``process_state`` (Stentz' PROCESS-STATE, with
``sys.maxsize`` as the cost of an edge touching an obstacle) and its
"notice an obstacle only when the next cell of the plan is blocked" model;
D* Lite's ``update_vertex`` / ``compute_shortest_path``, its constant
heuristic ``h = 1``, its "every change is reported at once" model and its
successor order.

Differences from upstream:

- the open lists are binary heaps (first-in first-out among equal keys)
  instead of a set (D*, arbitrary tie-break) or a re-sorted list (D* Lite);
- D* upstream adds one obstacle set right after the first search; here
  obstacles appear after any number of moves, for both planners;
- D* upstream repeats a cell in its path each time it replans there and
  leaves the goal out; here every driven cell appears once, goal included;
- obstacles are inflated by the robot radius like everywhere in the bundle,
  and the grid includes its maximum border;
- an unreachable goal, an exhausted open list or a walk longer than
  ``max_moves`` is a clean exit; upstream loops forever or raises
  ``IndexError`` there.
"""

from __future__ import annotations

import heapq
import math
from sys import maxsize

import numpy as np

from ._grid import Grid

_BLOCKED = float(maxsize)
_NEW, _OPEN, _CLOSED = 0, 1, 2
#: Successor order of upstream's d_star_lite.py (it decides ties when moving).
_LITE_MOTIONS = (
    (1, 0, 1.0), (0, 1, 1.0), (-1, 0, 1.0), (0, -1, 1.0),
    (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
    (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
)


def reveal_schedule(grid: Grid, new_obstacles, robot_radius):
    """``{moves: [cell, ...]}`` from ``[[x, y, step], ...]`` obstacle points.

    A point blocks every cell whose centre is within ``robot_radius`` of it,
    the rule the static map uses. Cells keep the order of the points.
    """
    pts = np.asarray([] if new_obstacles is None else new_obstacles, dtype=float)
    if pts.size and (pts.ndim != 2 or pts.shape[1] != 3):
        raise ValueError("new_obstacles must be [[x, y, step], ...]")
    schedule: dict[int, dict] = {}
    reach = int(math.floor(robot_radius / grid.resolution)) + 1
    for x, y, step in pts.reshape(-1, 3).tolist():
        if step < 0 or step != int(step):
            raise ValueError("new_obstacles steps must be integers >= 0")
        cells = schedule.setdefault(int(step), {})
        cx, cy = grid.to_index((x, y))
        for ix in range(cx - reach, cx + reach + 1):
            for iy in range(cy - reach, cy + reach + 1):
                if grid.in_bounds((ix, iy)) and \
                        math.dist(grid.to_position((ix, iy)), (x, y)) <= robot_radius:
                    cells.setdefault((ix, iy))
    return {step: list(cells) for step, cells in schedule.items()}


def _neighbours(grid: Grid, cell):
    x, y = cell
    return [(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)
            if (i or j) and 0 <= x + i < grid.x_width and 0 <= y + j < grid.y_width]


def d_star(grid: Grid, start, goal, schedule, max_moves=None):
    """D*. Returns ``(driven cells, found, reason, replans, expanded)``."""
    blocked = grid.occupied.copy()
    cells = grid.x_width * grid.y_width
    max_moves = 4 * cells if max_moves is None else max_moves
    tag: dict = {}
    h: dict = {}
    k: dict = {}
    parent: dict = {}
    heap: list = []
    counter = [0]
    expanded = [0]

    def cost(a, b):
        if blocked[a] or blocked[b]:
            return _BLOCKED
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def insert(cell, h_new):
        state = tag.get(cell, _NEW)
        if state == _NEW:
            k[cell] = h_new
        elif state == _OPEN:
            k[cell] = min(k[cell], h_new)
        else:
            k[cell] = min(h[cell], h_new)
        h[cell] = h_new
        tag[cell] = _OPEN
        counter[0] += 1
        heapq.heappush(heap, (k[cell], counter[0], cell))

    def k_min():
        while heap and (tag[heap[0][2]] != _OPEN or k[heap[0][2]] != heap[0][0]):
            heapq.heappop(heap)
        return heap[0][0] if heap else -1

    def process_state():
        k_old = k_min()
        if k_old == -1:
            return -1
        x = heapq.heappop(heap)[2]
        tag[x] = _CLOSED
        expanded[0] += 1
        near = _neighbours(grid, x)
        if k_old < h[x]:
            for y in near:
                if y in h and h[y] <= k_old and h[x] > h[y] + cost(x, y):
                    parent[x] = y
                    h[x] = h[y] + cost(x, y)
        if k_old == h[x]:
            for y in near:
                c = h[x] + cost(x, y)
                if y not in tag or (parent[y] == x and h[y] != c) \
                        or (parent[y] != x and h[y] > c):
                    parent[y] = x
                    insert(y, c)
        else:
            for y in near:
                c = h[x] + cost(x, y)
                if y not in tag or (parent[y] == x and h[y] != c):
                    parent[y] = x
                    insert(y, c)
                elif parent[y] != x and h[y] > c:
                    insert(x, h[x])
                elif parent[y] != x and h[x] > h[y] + cost(x, y) \
                        and tag[y] == _CLOSED and h[y] > k_old:
                    insert(y, h[y])
        return k_min()

    def reveal(moves, robot):
        for cell in schedule.get(moves, ()):
            if cell != robot and cell != goal:
                blocked[cell] = True

    parent[goal] = None
    insert(goal, 0.0)
    while tag.get(start) != _CLOSED:
        if process_state() == -1 and tag.get(start) != _CLOSED:
            return [start], False, "no path: goal is unreachable from start", 0, expanded[0]
    if h[start] >= _BLOCKED:
        return [start], False, "no path: goal is unreachable from start", 0, expanded[0]

    robot, path, replans, moves = start, [start], 0, 0
    reveal(0, robot)
    while robot != goal:
        if blocked[parent[robot]]:
            if replans >= 8 * cells:
                return path, False, "replanning did not converge", replans, expanded[0]
            replans += 1
            if tag[robot] == _CLOSED:
                insert(robot, h[parent[robot]] + cost(robot, parent[robot]))
            while True:
                top = process_state()
                if top == -1 or top >= h[robot]:
                    break
            if h[robot] >= _BLOCKED:
                return (path, False, "no path: new obstacles cut the goal off",
                        replans, expanded[0])
            continue
        if moves >= max_moves:
            return path, False, "max_moves reached", replans, expanded[0]
        robot = parent[robot]
        path.append(robot)
        moves += 1
        reveal(moves, robot)
    return path, True, "ok", replans, expanded[0]


def d_star_lite(grid: Grid, start, goal, schedule, max_moves=None):
    """D* Lite. Returns ``(driven cells, found, reason, replans, expanded)``."""
    blocked = grid.occupied.copy()
    shape = blocked.shape
    max_moves = 4 * shape[0] * shape[1] if max_moves is None else max_moves
    inf = math.inf
    g = np.full(shape, inf)
    rhs = np.full(shape, inf)
    heap: list = []
    queued: dict = {}  # cell -> counter of its live heap entry
    counter = [0]
    expanded = [0]
    km = [0.0]

    def succ(u):
        return [((u[0] + dx, u[1] + dy), c) for dx, dy, c in _LITE_MOTIONS
                if 0 <= u[0] + dx < shape[0] and 0 <= u[1] + dy < shape[1]]

    def key(s):
        m = min(g[s], rhs[s])
        return (m + 1 + km[0], m)

    def push(u):
        counter[0] += 1
        queued[u] = counter[0]
        heapq.heappush(heap, (key(u), counter[0], u))

    def top():
        while heap and queued.get(heap[0][2]) != heap[0][1]:
            heapq.heappop(heap)
        return heap[0] if heap else None

    def lookahead(u):
        # Entering an obstacle costs inf; leaving one does not (as upstream).
        return [(inf if blocked[s] else c) + g[s] for s, c in succ(u)]

    def update_vertex(u):
        if u != goal:
            rhs[u] = min(lookahead(u))
        queued.pop(u, None)
        if g[u] != rhs[u]:
            push(u)

    def compute_shortest_path(robot):
        while True:
            entry = top()
            if entry is None:
                return
            if not (entry[0] < key(robot) or rhs[robot] != g[robot]):
                return
            k_old, _, u = heapq.heappop(heap)
            del queued[u]
            expanded[0] += 1
            if k_old < key(u):
                push(u)
            elif g[u] > rhs[u]:
                g[u] = rhs[u]
                for s, _ in succ(u):
                    update_vertex(s)
            else:
                g[u] = inf
                for s, _ in succ(u):
                    update_vertex(s)
                update_vertex(u)

    def detect(moves, robot):
        changed = [c for c in schedule.get(moves, ()) if c != robot and c != goal]
        if not changed:
            return False
        km[0] += 1
        for u in changed:
            blocked[u] = True
        for u in changed:
            rhs[u] = inf
            g[u] = inf
            update_vertex(u)
        compute_shortest_path(robot)
        return True

    rhs[goal] = 0.0
    push(goal)
    compute_shortest_path(start)
    robot, path, replans, moves = start, [start], 0, 0
    replans += detect(0, robot)
    while robot != goal:
        if g[robot] == inf:
            reason = "no path: goal is unreachable from start" if moves == 0 \
                else "no path: new obstacles cut the goal off"
            return path, False, reason, replans, expanded[0]
        if moves >= max_moves:
            return path, False, "max_moves reached", replans, expanded[0]
        options = lookahead(robot)
        robot = succ(robot)[options.index(min(options))][0]
        path.append(robot)
        moves += 1
        replans += detect(moves, robot)
    return path, True, "ok", replans, expanded[0]
