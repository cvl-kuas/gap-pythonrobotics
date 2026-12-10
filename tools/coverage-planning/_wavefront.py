"""Distance / path transform wavefront coverage planner ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/WavefrontCPP/wavefront_coverage_path_planner.py`` (after
Zelinsky et al., "Planning paths of complete coverage of an unstructured
environment by a mobile robot").
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The grid is a boolean array ``occupied[i, j]``; upstream's ``(row, col)`` is
``(i, j)`` here, so nothing depends on which axis is called x. Deviations
from upstream, each selectable:

- **Backtracking.** When the walk is boxed in, upstream jumps straight to
  the next unvisited cell, which is generally not adjacent — the returned
  "path" teleports, through walls if they are in the way. The default
  (``backtracking="connected"``) joins the two cells with a shortest
  8-connected path through free cells; ``"upstream"`` keeps the jump.
- **Transform.** Upstream relaxes every cell once in breadth-first order.
  That is the true cost-to-goal only for unit step costs; with ``sqrt(2)``
  diagonals or the obstacle term of the path transform it over-estimates.
  The default (``transform_solver="dijkstra"``) is the exact minimum;
  ``"upstream"`` keeps the single pass.
- ``distance_type="euclidean"`` (upstream spells it ``"eculidean"``) with
  the path transform crashes upstream (the name is passed to SciPy's
  chamfer transform); here the obstacle term is the Euclidean distance.
- With ``start == goal`` upstream returns the goal alone; in connected mode
  the walk covers the map and comes back.
- In connected mode the walk does not step onto the goal while reachable
  cells are left; upstream's walk can, and then stops with those cells
  uncovered.
- A start that cannot reach the goal, or a blocked start/goal, is reported
  instead of producing ``[start, goal]``.
"""

from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

_INC = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))


def _obstacle_distance(occupied: np.ndarray, distance_type: str) -> np.ndarray:
    from scipy import ndimage

    if not occupied.any():
        return np.zeros(occupied.shape)
    if distance_type == "chessboard":
        return ndimage.distance_transform_cdt(~occupied, "chessboard").astype(float)
    return ndimage.distance_transform_edt(~occupied)


def transform(occupied: np.ndarray, src, distance_type="chessboard",
              transform_type="path", alpha=0.01, solver="dijkstra") -> np.ndarray:
    """Cost-to-``src`` of every free cell (``inf`` where unreachable)."""
    if distance_type == "chessboard":
        cost = (1.0,) * 8
    elif distance_type == "euclidean":
        cost = (1.0, math.sqrt(2.0)) * 4
    else:
        raise ValueError('distance_type must be "chessboard" or "euclidean"')
    if transform_type == "distance":
        e_t = np.zeros(occupied.shape)
    elif transform_type == "path":
        e_t = _obstacle_distance(occupied, distance_type)
    else:
        raise ValueError('transform_type must be "distance" or "path"')
    if solver not in ("dijkstra", "upstream"):
        raise ValueError('transform_solver must be "dijkstra" or "upstream"')

    n_rows, n_cols = occupied.shape
    t = np.full(occupied.shape, np.inf)
    if occupied[src]:
        return t
    t[src] = 0.0
    free = (~occupied).tolist()
    e_t = (alpha * e_t).tolist()

    if solver == "upstream":
        # one breadth-first pass; a cell pulls from its neighbours when popped
        tm = t.tolist()
        queued = np.zeros(occupied.shape, dtype=bool)
        queued[src] = True
        queue = deque([tuple(src)])
        while queue:
            i, j = queue.popleft()
            for k, (di, dj) in enumerate(_INC):
                ni, nj = i + di, j + dj
                if 0 <= ni < n_rows and 0 <= nj < n_cols and free[ni][nj]:
                    cand = tm[ni][nj] + cost[k] + e_t[ni][nj]
                    if cand < tm[i][j]:
                        tm[i][j] = cand
                    if not queued[ni, nj]:
                        queued[ni, nj] = True
                        queue.append((ni, nj))
        return np.asarray(tm)

    # exact: T[c] = min over neighbours n of T[n] + cost + alpha * eT[n]
    done = np.zeros(occupied.shape, dtype=bool)
    heap = [(0.0, src[0], src[1])]
    while heap:
        d, i, j = heapq.heappop(heap)
        if done[i, j]:
            continue
        done[i, j] = True
        e_here = e_t[i][j]
        for k, (di, dj) in enumerate(_INC):
            ni, nj = i + di, j + dj
            if 0 <= ni < n_rows and 0 <= nj < n_cols and free[ni][nj] and not done[ni, nj]:
                cand = d + cost[k] + e_here  # upstream's summation order
                if cand < t[ni, nj]:
                    t[ni, nj] = cand
                    heapq.heappush(heap, (cand, ni, nj))
    return t


def _search_order(start, goal):
    if start[0] >= goal[0] and start[1] >= goal[1]:
        return ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    if start[0] <= goal[0] and start[1] >= goal[1]:
        return ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (-1, -1), (1, 1), (1, -1))
    if start[0] >= goal[0] and start[1] <= goal[1]:
        return ((1, 0), (0, -1), (-1, 0), (0, 1), (1, -1), (-1, -1), (1, 1), (-1, 1))
    return ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))


def _connect(free: np.ndarray, a, b):
    """Cells strictly after ``a`` up to and including ``b`` on a shortest
    8-connected free path (breadth-first, straight moves tried first)."""
    if a == b:
        return []
    n_rows, n_cols = free.shape
    parent = {a: None}
    queue = deque([a])
    moves = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    while queue:
        cur = queue.popleft()
        if cur == b:
            break
        for di, dj in moves:
            nxt = (cur[0] + di, cur[1] + dj)
            if 0 <= nxt[0] < n_rows and 0 <= nxt[1] < n_cols and free[nxt] \
                    and nxt not in parent:
                parent[nxt] = cur
                queue.append(nxt)
    out = []
    cur = b
    while cur != a:
        out.append(cur)
        cur = parent[cur]
    out.reverse()
    return out


def wavefront(t: np.ndarray, start, goal, backtracking="connected"):
    """Coverage walk from ``start`` to ``goal`` over the transform ``t``.

    Always steps to the unvisited neighbour with the largest transform value
    (so the goal, value 0, is left for last). Returns the list of cells.

    With ``backtracking="connected"`` the goal is not entered while another
    reachable cell is unvisited: in upstream's walk a dead end next to the goal
    (or a backtrack to a cell whose only unvisited neighbour is the goal) ends
    the coverage with cells left over.
    """
    if backtracking not in ("connected", "upstream"):
        raise ValueError('backtracking must be "connected" or "upstream"')
    connected = backtracking == "connected"
    start, goal = tuple(start), tuple(goal)
    n_rows, n_cols = t.shape
    reachable = np.isfinite(t)
    tm = t.tolist()
    order = _search_order(start, goal)
    visited = np.zeros(t.shape, dtype=bool)
    left = int(np.count_nonzero(reachable)) - (1 if reachable[goal] else 0)

    visits = []  # upstream's path: first visits only
    path = []  # what is returned: `visits` plus connecting cells
    current = start
    while True:
        if current == goal and not (connected and not visits):
            break
        visits.append(current)
        path.append(current)
        if not visited[current] and current != goal:
            left -= 1
        visited[current] = True

        best, best_t = None, -math.inf
        for back in range(len(visits)):  # dead end: look around earlier cells
            ci, cj = visits[-1 - back]
            for di, dj in order:
                ni, nj = ci + di, cj + dj
                if connected and left > 0 and (ni, nj) == goal:
                    continue  # the goal comes last: entering it ends the walk
                if 0 <= ni < n_rows and 0 <= nj < n_cols and not visited[ni, nj] \
                        and reachable[ni, nj] and tm[ni][nj] > best_t:
                    best, best_t = (ni, nj), tm[ni][nj]
            if best is not None:
                break
        if best is None:
            break
        if connected and back:
            path.extend(_connect(reachable, current, best)[:-1])
        current = best

    if connected:
        path.extend(_connect(reachable, path[-1], goal) if path else [goal])
    else:
        path.append(goal)
    return path
