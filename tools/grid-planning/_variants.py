"""A* variants ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/AStar/a_star_variants.py`` (Sarim Mehdi).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Ported variants: beam search, iterative deepening, dynamic weighting and the
"jump point" key-point search. (Upstream's fifth variant, Theta*, is already
covered by ``grid-planning.theta_star``.)

The search loop is upstream's, statement for statement: integer step costs
(10 straight, 14 diagonal), the octile heuristic in the same units, a sorted
open list with upstream's tie-break walk, the goal test on generation, and
no re-opening of closed cells. Only the bookkeeping changed (dicts keyed by
cell instead of one dict per node, a closed-form heuristic, a vectorised
sampled line-of-sight test).

Deliberate deviations (``numerics="corrected"``, the default; pass
``numerics="upstream"`` to get upstream's numbers back):

- dynamic weighting: upstream's weight ``1 + eps - eps * depth / N`` keeps
  falling after ``depth > N`` and turns negative; the corrected weight stops
  at 1 (plain A*).
- jump point: upstream tests line of sight by sampling the segment and
  truncating the samples to integers, which shifts every cell by half a cell,
  so a "visible" segment can cross an obstacle cell; the corrected test is
  the bundle's Bresenham test. Upstream also adds a path cost in cells to a
  heuristic in tenths of cells; the corrected search uses the Euclidean
  distance in cells for both.

Guards upstream does not have: iterative deepening closes a cell it would
otherwise re-select forever (upstream hangs on an unreachable goal), beam
search tolerates the current cell falling off the beam, and every variant
stops after ``max_iterations``.
"""

from __future__ import annotations

import math

import numpy as np

from ._grid import Grid

VARIANTS = ("beam", "iterative_deepening", "dynamic_weighting", "jump_point")
NUMERICS = ("corrected", "upstream")


def _octile(a, b) -> int:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return 14 * min(dx, dy) + 10 * abs(dx - dy)


def _select(open_list, f, g, hval):
    """Upstream's pick from the sorted open list (a walk over leading ties)."""
    open_list.sort(key=f.__getitem__)
    first = open_list[0]
    lowest_f, lowest_g, lowest_h = f[first], g[first], hval(first)
    p = 0
    for cell in open_list[1:]:
        if f[cell] == lowest_f and g[cell] < lowest_g:
            lowest_g = g[cell]
            p += 1
        elif f[cell] == lowest_f and g[cell] == lowest_g and hval(cell) < lowest_h:
            lowest_h = hval(cell)
            p += 1
        else:
            break
    return p


def _trace(pred, goal):
    path = [goal]
    while pred[path[-1]] is not None:
        path.append(pred[path[-1]])
    path.reverse()
    return path


def grid_variant(grid: Grid, start, goal, *, variant, beam_capacity=30, epsilon=4.0,
                 upper_bound_depth=500, numerics="corrected", max_iterations=200000):
    """Beam search / iterative deepening / dynamic weighting on the 8-grid.

    Returns ``(cells or None, expanded)``.
    """
    if start == goal:
        return [start], 0
    inf = math.inf
    dead = set()  # cells whose heuristic upstream overwrites with inf

    def hval(cell):
        return inf if cell in dead else _octile(cell, goal)

    g = {start: 0}
    f = {start: _octile(start, goal)}
    pred = {start: None}
    closed = set()
    in_open = {start}
    open_list = [start]
    thresh = inf
    depth = 0
    no_valid_f = False
    weight = None
    for _ in range(max_iterations):
        if not open_list:
            break
        p = _select(open_list, f, g, hval)
        current = open_list[p]
        thresh_in, f_in = thresh, f[current]
        if variant == "beam":
            # Trimmed cells stay flagged as queued, so they never come back.
            del open_list[beam_capacity:]
        if variant == "dynamic_weighting":
            ratio = depth / upper_bound_depth
            if numerics == "corrected":
                ratio = min(ratio, 1.0)
            weight = 1 + epsilon - epsilon * ratio
        f_list = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                cand = (current[0] + i, current[1] + j)
                if (i == 0 and j == 0) or not grid.in_bounds(cand):
                    continue
                if cand == goal:
                    pred[goal] = current
                    return _trace(pred, goal), depth + 1
                if grid.occupied[cand] or cand in closed:
                    continue
                g_cost = (10 if i == 0 or j == 0 else 14) + g[current]
                h_cost = hval(cand)
                if weight is not None:
                    h_cost = h_cost * weight
                f_cost = g_cost + h_cost
                old = f.get(cand, inf)
                if f_cost < old and f_cost <= thresh:
                    f_list.append(f_cost)
                    pred[cand], g[cand], f[cand] = current, g_cost, f_cost
                    if cand not in in_open:
                        in_open.add(cand)
                        open_list.append(cand)
                elif thresh < f_cost < old:
                    no_valid_f = True
        if variant == "iterative_deepening":
            # Upstream's cut-off: the lowest f generated by this expansion.
            thresh = min(f_list) if f_list else inf
            if not f_list and no_valid_f and not (thresh_in == inf and f_in == inf):
                f[current] = inf
                dead.add(current)
                continue
        closed.add(current)
        in_open.discard(current)
        if p < len(open_list):
            del open_list[p]
        f[current] = inf
        dead.add(current)
        depth += 1
    return None, depth


def _sample_ts():
    ts, t = [], 0
    while t <= 0.5:
        ts.append(t)
        t += 0.001
    return np.array(ts, dtype=float)


_TS = _sample_ts()
_TS_COARSE = _TS[::50]


def _sampled_visible(occupied, a, b, ts=_TS):
    """Upstream's sampled line-of-sight test for arrays of cell pairs."""
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    t = ts[None, :]
    ok = np.ones(len(a), dtype=bool)
    for p, q in ((a, b), (b, a)):
        xs = ((1 - t) * p[:, 0:1] + t * q[:, 0:1]).astype(int)
        ys = ((1 - t) * p[:, 1:2] + t * q[:, 1:2]).astype(int)
        ok &= ~occupied[xs, ys].any(axis=1)
    return ok


def key_points(grid: Grid, numerics="corrected"):
    """Upstream's key points: obstacle corners plus the midpoints of every
    pair of mutually visible corners (duplicates removed, order kept)."""
    occ = grid.occupied
    triples = (((1, 0), (1, 1), (0, 1)), ((0, 1), (-1, 1), (-1, 0)),
               ((-1, 0), (-1, -1), (0, -1)), ((1, 0), (1, -1), (0, -1)))
    xw, yw = occ.shape
    near = np.zeros_like(occ)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            src = occ[max(0, i):xw + min(0, i), max(0, j):yw + min(0, j)]
            near[max(0, -i):xw + min(0, -i), max(0, -j):yw + min(0, -j)] |= src
    corners = []
    for x, y in np.argwhere(near & ~occ).tolist():
        for triple in triples:
            cells = [(x + i, y + j) for i, j in triple]
            if not all(grid.in_bounds(c) for c in cells):
                continue
            if sum(bool(occ[c]) for c in cells) in (1, 3):
                corners.append((x, y))
                break
    n = len(corners)
    ii, jj = np.triu_indices(n, k=1)
    if numerics == "upstream":
        pts = np.asarray(corners, dtype=float).reshape(-1, 2)
        vis = np.zeros(len(ii), dtype=bool)
        for lo in range(0, len(ii), 20000):
            sl = slice(lo, lo + 20000)
            coarse = _sampled_visible(occ, pts[ii[sl]], pts[jj[sl]], _TS_COARSE)
            idx = np.flatnonzero(coarse) + lo
            vis[idx] = _sampled_visible(occ, pts[ii[idx]], pts[jj[idx]])
    else:
        vis = np.fromiter((grid.line_of_sight(corners[a], corners[b])
                           for a, b in zip(ii.tolist(), jj.tolist(), strict=True)),
                          dtype=bool, count=len(ii))
    visible = np.zeros((n, n), dtype=bool)
    visible[ii[vis], jj[vis]] = True
    visible |= visible.T
    points = dict.fromkeys(corners)
    for a in range(n):
        x1, y1 = corners[a]
        for b in np.flatnonzero(visible[a]).tolist():
            x2, y2 = corners[b]
            points.setdefault((int((x1 + x2) / 2), int((y1 + y2) / 2)))
    return list(points)


def jump_point(grid: Grid, start, goal, *, max_corner=5.0, numerics="corrected",
               max_iterations=200000):
    """Upstream's "jump point" search: A* over the key points only.

    Two key points are connected when they are within ``max_corner`` cells
    and in line of sight. Returns ``(key-point path or None, expanded)``.
    """
    if start == goal:
        return [start], 0
    upstream = numerics == "upstream"
    inf = math.inf
    nodes = dict.fromkeys(key_points(grid, numerics))
    nodes.setdefault(goal)
    nodes.setdefault(start)
    nodes = list(nodes)
    arr = np.asarray(nodes, dtype=float)
    dead = set()

    def hval(cell):
        if cell in dead:
            return inf
        return _octile(cell, goal) if upstream else math.dist(cell, goal)

    g = {start: 0}
    f = {start: hval(start)}
    pred = {start: None}
    in_open = {start, goal}
    open_list = [start]
    expanded = 0
    for _ in range(max_iterations):
        if not open_list:
            break
        p = _select(open_list, f, g, hval)
        current = open_list[p]
        dist = np.sqrt((arr[:, 0] - current[0]) ** 2 + (arr[:, 1] - current[1]) ** 2)
        near = np.flatnonzero(dist <= max_corner).tolist()
        near = [k for k in near if nodes[k] != current]
        if upstream:
            seen = _sampled_visible(grid.occupied, [current] * len(near),
                                    [nodes[k] for k in near]).tolist()
        else:
            seen = [grid.line_of_sight(current, nodes[k]) for k in near]
        for k, visible in zip(near, seen, strict=True):
            if not visible:
                continue
            cand = nodes[k]
            if cand == goal:
                pred[goal] = current
                return _trace(pred, goal), expanded + 1
            g_cost = float(dist[k]) + g[current]
            f_cost = g_cost + hval(cand)
            if f_cost < f.get(cand, inf):
                pred[cand], g[cand], f[cand] = current, g_cost, f_cost
                if cand not in in_open:
                    in_open.add(cand)
                    open_list.append(cand)
        in_open.discard(current)
        del open_list[p]
        f[current] = inf
        dead.add(current)
        expanded += 1
    return None, expanded
