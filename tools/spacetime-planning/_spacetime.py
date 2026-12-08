"""Planning on a 2D grid with time as a third dimension.

Ported from PythonRobotics ``PathPlanning/TimeBasedPathPlanning``
(``GridWithDynamicObstacles.py``, ``Node.py``, ``SpaceTimeAStar.py``,
``SafeInterval.py``, ``PriorityBasedPlanner.py``, ``BaseClasses.py``).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The conflict model is upstream's. The reservation table marks, for every
obstacle, the cell it is in at ``t`` *and* the cell it was in at ``t - 1``
(it is still leaving it), and the robot may be in a cell at ``t >= 1`` only if
that cell is unreserved at ``t`` and ``t + 1`` ("one step to enter, another to
leave"). Together these forbid vertex conflicts, edge/swap conflicts and
following directly behind an obstacle. The start cell at ``t = 0`` is exempt
from the two-step rule, as upstream.

Deliberate deviations from upstream:

* Dynamic obstacles are explicit trajectories, not drawn inside the grid
  constructor from the global RNG. After a trajectory ends the obstacle stays
  on its last cell (``after_end="stay"``); upstream's table simply has no
  entry there, which is ``after_end="vanish"``.
* ``max_time`` is the latest allowed arrival step. Upstream's
  ``time_limit = T`` corresponds to ``max_time = T - 2``; running out of time
  is a clean failure (upstream indexes past its table and raises
  ``IndexError``).
* A start cell occupied at ``t = 0`` is a clean failure (upstream plans on).
* Space-time A* skips a popped node that was already expanded; upstream
  expands such duplicates again, which can take exponential time. Arrival
  times are unaffected, the chosen path among equally fast ones may differ.
* Safe-interval planning (``variant="corrected"``, default) lets the robot
  leave a cell on the last step of its safe interval, which is what the
  two-step rule allows and what makes SIPP agree with space-time A*.
  Upstream demands one spare step (``range(..., min(current.end, new.end))``)
  and can therefore arrive later than A* or fail; it also takes the *first*
  safe interval of the start cell even when that interval does not contain
  ``t = 0``, and re-expands duplicate nodes. ``variant="upstream"``
  reproduces all three and returns upstream's path cell for cell.
* Priority planning: robots plan in the given order by default (upstream
  sorts by start-goal distance, ``priority="longest_first"``) and stay on
  their goal cell after arriving (``at_goal="stay"``); upstream's robots stop
  being reserved one step after arriving (``at_goal="vanish"``), so later
  robots may drive through parked ones. Robot and obstacle reservations are
  kept apart; upstream stores both as indices in one table, so a robot whose
  index equals an obstacle's index erases that obstacle from its start cell.
"""

from __future__ import annotations

import heapq

import numpy as np

# Successor order of upstream's ``generate_successors`` (wait first).
_MOVES = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


class _Node:
    """Search node ordered by ``time + heuristic`` only, like upstream's ``Node``."""

    __slots__ = ("x", "y", "t", "f", "parent", "interval")

    def __init__(self, x, y, t, h, parent, interval=None):
        self.x, self.y, self.t = x, y, t
        self.f = t + h
        self.parent = parent
        self.interval = interval

    def __lt__(self, other):
        return self.f < other.f


# --------------------------------------------------------------------------
# argument handling


def as_grid_size(grid_size) -> tuple[int, int]:
    arr = np.asarray(grid_size)
    if arr.shape != (2,) or not np.all(arr == np.floor(arr)) or np.any(arr < 1):
        raise ValueError("grid_size must be [nx, ny] with positive integers")
    return int(arr[0]), int(arr[1])


def as_cell(cell, name: str) -> tuple[int, int]:
    arr = np.asarray(cell)
    if arr.shape != (2,) or not np.all(np.isfinite(arr.astype(float))) \
            or not np.all(arr == np.floor(arr)):
        raise ValueError(f"{name} must be an integer cell [x, y]")
    return int(arr[0]), int(arr[1])


def as_cells(cells, name: str, size: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    out = [as_cell(c, f"each entry of {name}") for c in cells]
    if size is not None:
        for c in out:
            if not inside(c, size):
                raise ValueError(f"{name} contains cell {list(c)} outside the grid")
    return out


def inside(cell, size) -> bool:
    return 0 <= cell[0] < size[0] and 0 <= cell[1] < size[1]


def check_max_time(max_time) -> int:
    if int(max_time) != max_time or max_time < 0:
        raise ValueError("max_time must be a non-negative integer")
    return int(max_time)


def build_reservations(size, horizon, static_obstacles, dynamic_obstacles,
                       after_end: str = "stay") -> np.ndarray:
    """Boolean table ``[nx, ny, horizon]``; True where a cell is reserved at step t."""
    if after_end not in ("stay", "vanish"):
        raise ValueError('after_end must be "stay" or "vanish"')
    table = np.zeros((size[0], size[1], horizon), dtype=bool)
    for x, y in as_cells(static_obstacles, "static_obstacles", size):
        table[x, y, :] = True
    for i, trajectory in enumerate(dynamic_obstacles):
        cells = as_cells(trajectory, f"dynamic_obstacles[{i}]", size)
        if not cells:
            raise ValueError(f"dynamic_obstacles[{i}] is empty")
        reserve_trajectory(table, cells, stay=after_end == "stay")
    return table


def reserve_trajectory(table, cells, stay: bool, linger: bool = False) -> None:
    """Reserve ``cells[t]`` at ``t`` and at ``t + 1`` (the cell being left).

    ``stay`` keeps the last cell reserved to the end of the table; ``linger``
    reserves it for one extra step only (upstream's ``reserve_path``).
    """
    horizon = table.shape[2]
    for t, (x, y) in enumerate(cells[:horizon]):
        table[x, y, t] = True
        if t > 0:
            px, py = cells[t - 1]
            table[px, py, t] = True
    x, y = cells[-1]
    if len(cells) < horizon:
        if stay:
            table[x, y, len(cells):] = True
        elif linger:
            table[x, y, len(cells)] = True


def last_reserved(table, cell) -> int:
    """Last step at which ``cell`` is reserved, or -1."""
    steps = np.flatnonzero(table[cell[0], cell[1], :])
    return int(steps[-1]) if steps.size else -1


# --------------------------------------------------------------------------
# single-agent planners. Both return (path | None, expanded, reason) where
# path is [(x, y, t), ...] for every step t = 0 .. arrival.


def _walk_back(node) -> list[_Node]:
    nodes = []
    while node is not None:
        nodes.append(node)
        node = node.parent
    nodes.reverse()
    return nodes


def _fill_waits(nodes) -> list[tuple[int, int, int]]:
    path = []
    for node, nxt in zip(nodes, nodes[1:] + [None], strict=True):
        end = node.t + 1 if nxt is None else nxt.t
        path.extend((node.x, node.y, t) for t in range(node.t, end))
    return path


def _endpoint_failure(table, size, start, goal):
    if not inside(start, size) or not inside(goal, size):
        return "start or goal is outside the grid"
    if table[start[0], start[1], 0]:
        return "start is occupied at t=0"
    return None


def space_time_a_star(table, start, goal, max_time: int, hold_goal: bool = False):
    """A* over (x, y, t) with cost = elapsed time steps, Manhattan heuristic."""
    size = table.shape[:2]
    reason = _endpoint_failure(table, size, start, goal)
    if reason:
        return None, 0, reason
    free_after = last_reserved(table, goal) if hold_goal else -1
    reserved = table.tolist()
    gx, gy = goal
    nx, ny = size

    open_set = [_Node(start[0], start[1], 0, abs(gx - start[0]) + abs(gy - start[1]), None)]
    expanded: set[tuple[int, int, int]] = set()
    while open_set:
        node = heapq.heappop(open_set)
        if node.t > max_time:
            continue
        key = (node.x, node.y, node.t)
        if key in expanded:
            continue
        if node.x == gx and node.y == gy and node.t > free_after:
            return _fill_waits(_walk_back(node)), len(expanded), "ok"
        expanded.add(key)
        t1 = node.t + 1
        if t1 > max_time:
            continue
        for dx, dy in _MOVES:
            x, y = node.x + dx, node.y + dy
            if not (0 <= x < nx and 0 <= y < ny) or (x, y, t1) in expanded:
                continue
            column = reserved[x][y]
            # free for two steps: one to enter the cell, another to leave it
            if column[t1] or column[t1 + 1]:
                continue
            heapq.heappush(open_set, _Node(x, y, t1, abs(gx - x) + abs(gy - y), node))
    return None, len(expanded), f"no path: goal is not reachable by t={max_time}"


def safe_intervals(column, drop_single: bool = True) -> list[tuple[int, int]]:
    """Maximal runs ``(first, last)`` of unreserved steps, in time order.

    Single-step runs are dropped: entering and leaving take a step each.
    """
    out, begin = [], None
    for t, taken in enumerate(column):
        if not taken and begin is None:
            begin = t
        elif taken and begin is not None:
            out.append((begin, t - 1))
            begin = None
    if begin is not None:
        out.append((begin, len(column) - 1))
    if drop_single:
        out = [iv for iv in out if iv[0] != iv[1]]
    return out


def safe_interval(table, start, goal, max_time: int, hold_goal: bool = False,
                  variant: str = "corrected"):
    """Safe-interval path planning (SIPP) on the same reservation table."""
    if variant not in ("corrected", "upstream"):
        raise ValueError('variant must be "corrected" or "upstream"')
    size = table.shape[:2]
    reason = _endpoint_failure(table, size, start, goal)
    if reason:
        return None, 0, reason
    upstream = variant == "upstream"
    free_after = last_reserved(table, goal) if hold_goal else -1
    reserved = table.tolist()
    gx, gy = goal
    nx, ny = size
    cache: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def intervals(x, y):
        found = cache.get((x, y))
        if found is None:
            found = cache[(x, y)] = safe_intervals(reserved[x][y])
        return found

    if upstream:
        if not intervals(*start):
            return None, 0, "start cell has no safe interval"
        first = intervals(*start)[0]
    else:
        # The start is exempt from the two-step rule: the robot may always
        # step off at t=1, and may wait only as long as the cell stays free.
        run_end = safe_intervals(reserved[start[0]][start[1]], drop_single=False)[0][1]
        first = (0, max(run_end, 1))

    open_set = [_Node(start[0], start[1], 0, abs(gx - start[0]) + abs(gy - start[1]),
                      None, first)]
    visited: dict[tuple[int, int, tuple[int, int]], int] = {}  # (x, y, interval) → entry step
    count = 0
    while open_set:
        node = heapq.heappop(open_set)
        if node.t > max_time:
            continue
        if node.x == gx and node.y == gy and node.t > free_after:
            return _fill_waits(_walk_back(node)), count, "ok"
        key = (node.x, node.y, node.interval)
        seen = visited.get(key)
        if seen is not None and seen <= node.t:
            if not upstream:
                continue  # interval already expanded from an entry no later
        else:
            visited[key] = node.t
        count += 1
        t1 = node.t + 1
        current = node.interval
        for dx, dy in _MOVES:
            x, y = node.x + dx, node.y + dy
            if not (0 <= x < nx and 0 <= y < ny):
                continue
            for interval in intervals(x, y):
                if interval[0] > current[1]:
                    break
                if interval[1] < current[0]:
                    continue
                seen = visited.get((x, y, interval))
                if seen is not None and seen <= t1:
                    continue
                entry = max(t1, interval[0])
                # The entered cell must stay free one step after entry; the
                # cell being left must be free up to the entry step (upstream:
                # one step longer).
                leave_by = current[1] - 1 if upstream else current[1]
                if entry <= leave_by and entry < interval[1]:
                    heapq.heappush(open_set, _Node(x, y, entry, abs(gx - x) + abs(gy - y),
                                                   node, interval))
    return None, count, f"no path: goal is not reachable by t={max_time}"


PLANNERS = {"space_time_a_star": space_time_a_star, "safe_interval": safe_interval}


# --------------------------------------------------------------------------
# prioritised multi-robot planning


def priority_based(table, robots, max_time: int, planner: str = "space_time_a_star",
                   priority: str = "given", at_goal: str = "stay", start_hold: int = 10,
                   **planner_args):
    """Plan robots one after another, each avoiding the paths already planned.

    Returns ``(paths, order, expanded, reason)``; ``paths[i]`` belongs to
    ``robots[i]`` and is None when that robot was not planned.
    """
    if planner not in PLANNERS:
        raise ValueError(f"planner must be one of {sorted(PLANNERS)}")
    if priority not in ("given", "longest_first"):
        raise ValueError('priority must be "given" or "longest_first"')
    if at_goal not in ("stay", "vanish"):
        raise ValueError('at_goal must be "stay" or "vanish"')
    if int(start_hold) != start_hold or start_hold < 1:
        raise ValueError("start_hold must be an integer >= 1")
    size = table.shape[:2]
    starts = [s for s, _ in robots]
    if len(set(starts)) != len(starts):
        raise ValueError("two robots share a start cell")
    for s, g in robots:
        if not inside(s, size) or not inside(g, size):
            raise ValueError("a robot start or goal is outside the grid")

    order = list(range(len(robots)))
    if priority == "longest_first":  # upstream: descending squared start-goal distance
        order.sort(key=lambda i: -((robots[i][1][0] - robots[i][0][0]) ** 2
                                   + (robots[i][1][1] - robots[i][0][1]) ** 2))

    stay = at_goal == "stay"
    plan = PLANNERS[planner]
    reserved = table.copy()  # obstacles + paths planned so far
    paths: list = [None] * len(robots)
    expanded = 0
    for rank, i in enumerate(order):
        start, goal = robots[i]
        view = reserved.copy()
        for j in order[rank + 1:]:  # robots still waiting at their starts
            view[starts[j][0], starts[j][1], : int(start_hold) + 1] = True
        path, count, reason = plan(view, start, goal, max_time, hold_goal=stay, **planner_args)
        expanded += count
        if path is None:
            return paths, order, expanded, f"robot {i}: {reason}"
        paths[i] = path
        reserve_trajectory(reserved, [(x, y) for x, y, _ in path], stay=stay, linger=True)
    return paths, order, expanded, "ok"


# --------------------------------------------------------------------------
# obstacle generators (upstream ``Grid.generate_dynamic_obstacles`` etc.)


def random_walk_obstacles(size, n: int, t_max: int, rng, avoid) -> list[list[tuple[int, int]]]:
    """Mostly-stationary random walks; obstacles may overlap each other."""
    free = [(x, y) for x in range(size[0]) for y in range(size[1]) if (x, y) not in avoid]
    if n and not free:
        raise ValueError("avoid_points leaves no cell for an obstacle")
    diffs = [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)]
    weights = [0.05, 0.05, 0.05, 0.05, 0.8]
    out = []
    for _ in range(n):
        position = free[int(rng.integers(len(free)))]
        cells = [position]
        for _ in range(t_max):
            for k in rng.choice(len(diffs), size=len(diffs), replace=False, p=weights):
                candidate = (position[0] + diffs[k][0], position[1] + diffs[k][1])
                if inside(candidate, size) and candidate not in avoid:
                    position = candidate
                    break
            cells.append(position)
        out.append(cells)
    return out


def side_to_side_obstacles(size, n: int, t_max: int) -> list[list[tuple[int, int]]]:
    """Upstream ``ARRANGEMENT1``: a column of obstacles sweeping in x."""
    out = []
    for y in range(min(n, size[1])):
        moving_right = y < size[1] // 2
        x = size[0] // 2
        cells = [(x, y)]
        for t in range(1, t_max + 1):
            if t % 2 == 1 and size[0] > 1:  # sit in place every other step
                if (moving_right and x == size[0] - 1) or (not moving_right and x == 0):
                    moving_right = not moving_right
                x += 1 if moving_right else -1
            cells.append((x, y))
        out.append(cells)
    return out


def narrow_corridor_obstacles(size, n: int, t_max: int) -> list[list[tuple[int, int]]]:
    """Upstream ``NARROW_CORRIDOR``: a standing wall at mid-x with a gap at mid-y."""
    out = []
    for y in range(size[1]):
        if y > n:  # upstream's bound: rows 0..n, so up to n + 1 rows minus the gap
            break
        if y == size[1] // 2:
            continue
        out.append([(size[0] // 2, y)] * (t_max + 1))
    return out
