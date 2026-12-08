"""Spiral spanning tree coverage (Spiral-STC) ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/SpiralSpanningTreeCPP/spiral_spanning_tree_coverage_path_planner.py``
(after Gabriely and Rimon, "Spiral-STC: an on-line coverage algorithm of
grid environments by a mobile robot").
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The grid of sub-cells ``occupied[i, j]`` is merged 2x2 into mega cells; a
mega cell is usable when its four sub-cells are free. A depth-first spanning
tree is grown over the usable mega cells (same neighbour order as upstream,
so the same tree) and the robot circles the tree. Deviations:

- **Tour.** Upstream turns the tree into a mega-cell ``route`` and then
  into sub-cell moves joined by L-shaped fillers. That path is open (it
  stops two sub-cells short of closing the loop, leaving them uncovered),
  can pass a mega cell twice, and the generator aborts with ``sys.exit`` on
  trees it cannot handle. The default (``tour="circumnavigate"``) walks
  around the tree directly: a closed loop through every sub-cell of the
  tree exactly once. ``tour="upstream"`` keeps upstream's generator
  (failures become a ``None`` result with a reason).
- The recursion is replaced by an explicit stack (no recursion limit).
- Upstream's map is 1 = free; here 1 = occupied, like the other tools.
"""

from __future__ import annotations

import numpy as np

_ORDER = ((1, 0), (0, 1), (-1, 0), (0, -1))  # upstream's neighbour order
# heading of the lane each sub-cell (a, b) of a mega cell lies on
_HEADING = {(1, 1): (0, 1), (0, 1): (-1, 0), (0, 0): (0, -1), (1, 0): (1, 0)}
# next sub-cell inside the same mega cell when there is no tree edge ahead
_TURN = {(1, 1): (0, 1), (0, 1): (0, 0), (0, 0): (1, 0), (1, 0): (1, 1)}
_SUB = {"SE": (1, 1), "SW": (1, 0), "NE": (0, 1), "NW": (0, 0)}


class _UpstreamFailure(Exception):
    pass


def merge(occupied: np.ndarray) -> np.ndarray:
    """Usable mega cells: all four sub-cells free."""
    return ~(occupied[0::2, 0::2] | occupied[1::2, 0::2]
             | occupied[0::2, 1::2] | occupied[1::2, 1::2])


def spanning_tree(usable: np.ndarray, start):
    """Depth-first spanning tree from ``start``; also upstream's ``route``."""
    n_i, n_j = usable.shape
    visit_times = np.zeros(usable.shape, dtype=int)
    visit_times[start] = 1
    edges, route = [], [start]

    def unvisited(i, j):
        return 0 <= i < n_i and 0 <= j < n_j and usable[i, j] and visit_times[i, j] == 0

    stack = [[start, 0, False]]  # node, next neighbour index, has children
    while stack:
        frame = stack[-1]
        node = frame[0]
        while frame[1] < 4:
            di, dj = _ORDER[frame[1]]
            frame[1] += 1
            nxt = (node[0] + di, node[1] + dj)
            if unvisited(*nxt):
                edges.append((node, nxt))
                frame[2] = True
                visit_times[nxt] += 1
                route.append(nxt)
                stack.append([nxt, 0, False])
                break
        else:
            if not frame[2]:  # leaf: back up to the first node with work left
                for k in range(len(route) - 1, -1, -1):
                    back = route[k]
                    if visit_times[back] == 2:
                        continue
                    visit_times[back] += 1
                    route.append(back)
                    if any(unvisited(back[0] + di, back[1] + dj) for di, dj in _ORDER):
                        break
            stack.pop()
    return edges, route


def circumnavigate(edges, start_sub):
    """Closed walk around the tree: every sub-cell once, back to the start."""
    linked = set()
    for a, b in edges:
        linked.add((a, b))
        linked.add((b, a))
    cells = [start_sub]
    cur = start_sub
    while True:
        mega = (cur[0] // 2, cur[1] // 2)
        quad = (cur[0] % 2, cur[1] % 2)
        di, dj = _HEADING[quad]
        if (mega, (mega[0] + di, mega[1] + dj)) in linked:
            cur = (cur[0] + di, cur[1] + dj)
        else:
            a, b = _TURN[quad]
            cur = (2 * mega[0] + a, 2 * mega[1] + b)
        cells.append(cur)
        if cur == start_sub:
            return cells


# --- upstream's route → sub-cell path generator ----------------------------

def _direction(p, q):
    if p[0] == q[0] and p[1] < q[1]:
        return "E"
    if p[0] == q[0] and p[1] > q[1]:
        return "W"
    if p[0] < q[0] and p[1] == q[1]:
        return "S"
    if p[0] > q[0] and p[1] == q[1]:
        return "N"
    raise _UpstreamFailure("route step is not an E/W/S/N move")


def _sub(node, corner):
    a, b = _SUB[corner]
    return (2 * node[0] + a, 2 * node[1] + b)


def _move(p, q):
    src, dst = {"E": ("SE", "SW"), "W": ("NW", "NE"),
                "S": ("SW", "NW"), "N": ("NE", "SE")}[_direction(p, q)]
    return _sub(p, src), _sub(q, dst)


def _round_trip(last, pivot):
    src, dst = {"E": ("SE", "NE"), "S": ("SW", "SE"),
                "W": ("NW", "SW"), "N": ("NE", "NW")}[_direction(last, pivot)]
    return _sub(pivot, src), _sub(pivot, dst)


def _intermediate(edges, p, q):
    p_ngb = {n if m == p else m for m, n in edges if p in (m, n)}
    q_ngb = {n if m == q else m for m, n in edges if q in (m, n)}
    common = p_ngb & q_ngb
    if len(common) != 1:
        raise _UpstreamFailure("no unique tree node between two route nodes")
    return next(iter(common))


def upstream_tour(edges, route, free_sub: np.ndarray):
    """Upstream's sub-cell path (its plotted trajectory, one cell per step).

    Returns ``(cells, None)`` or ``(None, reason)``.
    """
    try:
        moves = []
        for idx in range(len(route) - 1):
            a, b = route[idx], route[idx + 1]
            dp = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if dp == 0:
                moves.append(_round_trip(route[idx - 1], a))
            elif dp == 1:
                moves.append(_move(a, b))
            elif dp == 2:
                mid = _intermediate(edges, a, b)
                moves.append(_move(a, mid))
                moves.append(_move(mid, b))
            else:
                raise _UpstreamFailure("adjacent route nodes are more than 2 cells apart")
    except _UpstreamFailure as exc:
        return None, f"upstream tour generation failed: {exc}"

    corners = [moves[0][0]]
    last = moves[0][0]
    for p, q in moves:
        if abs(p[0] - last[0]) + abs(p[1] - last[1]) > 1:  # L-shaped filler
            if (last[0] < p[0]) ^ (last[1] < p[1]):
                corners.append((last[0], p[1]))
            else:
                corners.append((p[0], last[1]))
        corners += [p, q]
        last = q
    cells = [corners[0]]
    for c in corners[1:]:
        while cells[-1] != c:
            cur = cells[-1]
            cells.append((cur[0] + np.sign(c[0] - cur[0]).item(),
                          cur[1] + np.sign(c[1] - cur[1]).item()))
    n_i, n_j = free_sub.shape
    if not all(0 <= i < n_i and 0 <= j < n_j and free_sub[i, j] for i, j in cells):
        return None, "upstream tour generation failed: the path leaves the free cells"
    return cells, None
