"""Grid-based sweep (boustrophedon) coverage planner ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/GridBasedSweepCPP/grid_based_sweep_coverage_path_planner.py``
- ``Mapping/grid_map_lib/grid_map_lib.py`` (the parts the planner uses)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The algorithm is upstream's: rotate the polygon so its longest edge is the
x axis, rasterise it (cell free when its centre is inside), erode the free
area by one cell, then sweep line by line. Deviations:

- The grid is a numpy array and cells outside it are occupied; upstream
  indexes a flat list, so an out-of-range x silently wraps into the next
  row. The 5-cell margin makes both behave the same.
- An open polygon is closed automatically. Upstream intends to
  (``np.append`` whose result is discarded) and then ignores the closing
  edge both when choosing the sweep axis and in the inside test.
- A polygon with no free cell at this resolution returns an empty path
  (upstream raises on ``min([])``); a step cap guards the search loop.
- Coverage statistics are reported: cells whose centres the path passes
  over, out of the free cells.
"""

from __future__ import annotations

import math

import numpy as np

_OFFSET_GRID = 10  # margin cells added to the grid (5 on each side)


def _inside_polygon(px, py, x, y):
    """Upstream ``GridMap.check_inside_polygon`` vectorised over points."""
    inside = np.zeros(px.shape, dtype=bool)
    for i in range(len(x) - 1):
        x1, y1, x2, y2 = x[i], y[i], x[i + 1], y[i + 1]
        min_x, max_x = (x2, x1) if x1 >= x2 else (x1, x2)
        band = (min_x <= px) & (px < max_x)
        if not band.any():
            continue
        slope = (y2 - y1) / (x2 - x1)
        inside ^= band & ((y1 + slope * (px - x1) - py) > 0.0)
    return inside


def grid_sweep(polygon, resolution, moving_direction=1, sweeping_direction=1):
    """Returns ``(path (n, 2) array, n_free, n_covered, completed, reason)``."""
    from scipy.spatial.transform import Rotation

    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    if moving_direction not in (1, -1):
        raise ValueError("moving_direction must be 1 (right) or -1 (left)")
    if sweeping_direction not in (1, -1):
        raise ValueError("sweeping_direction must be 1 (up) or -1 (down)")
    moving = int(moving_direction)
    sweep = int(sweeping_direction)
    pts = np.asarray(polygon, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        raise ValueError("polygon must be finite points [[x, y], ...]")
    if not np.array_equal(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    if len(pts) < 4:
        raise ValueError("polygon needs at least 3 vertices")

    # sweep axis = longest edge; rotate it onto +x
    seg = np.diff(pts, axis=0)
    i_long = int(np.argmax(np.hypot(seg[:, 0], seg[:, 1])))  # first maximum, as upstream
    if not np.hypot(*seg[i_long]) > 0:
        raise ValueError("polygon is degenerate")
    origin = pts[i_long]
    th = math.atan2(seg[i_long, 1], seg[i_long, 0])
    rot = Rotation.from_euler("z", th).as_matrix()[0:2, 0:2]
    rot_back = Rotation.from_euler("z", -th).as_matrix()[0:2, 0:2]
    local = (pts - origin) @ rot
    ox, oy = local[:, 0], local[:, 1]

    width = math.ceil((ox.max() - ox.min()) / resolution) + _OFFSET_GRID
    height = math.ceil((oy.max() - oy.min()) / resolution) + _OFFSET_GRID
    left = (ox.max() + ox.min()) / 2.0 - width / 2.0 * resolution
    lower = (oy.max() + oy.min()) / 2.0 - height / 2.0 * resolution
    cx = left + np.arange(width) * resolution + resolution / 2.0
    cy = lower + np.arange(height) * resolution + resolution / 2.0

    # value[ix, iy]: 0 free, 0.5 visited, 1 outside the (eroded) polygon
    gx, gy = np.meshgrid(cx, cy, indexing="ij")
    outside = ~_inside_polygon(gx, gy, ox, oy)
    eroded = outside.copy()  # upstream's (asymmetric) six-neighbour expansion
    eroded[1:, :] |= outside[:-1, :]
    eroded[:, 1:] |= outside[:, :-1]
    eroded[1:, 1:] |= outside[:-1, :-1]
    eroded[:-1, :] |= outside[1:, :]
    eroded[:, :-1] |= outside[:, 1:]
    eroded[:-1, :-1] |= outside[1:, 1:]
    value = np.where(eroded, 1.0, 0.0)
    n_free = int(np.count_nonzero(~eroded))
    if n_free == 0:
        return np.zeros((0, 2)), 0, 0, False, \
            "polygon has no free cell at this resolution (too small or too thin)"

    def occupied(ix, iy, threshold=0.5):
        return not (0 <= ix < width and 0 <= iy < height) or value[ix, iy] >= threshold

    free_rows = np.flatnonzero((~eroded).any(axis=0))
    low_row, high_row = int(free_rows[0]), int(free_rows[-1])
    start_row, goal_row = (low_row, high_row) if sweep == 1 else (high_row, low_row)
    start_cols = np.flatnonzero(~eroded[:, start_row])
    goal_cols = np.flatnonzero(~eroded[:, goal_row])
    ix = int(start_cols.min() if moving == 1 else start_cols.max())
    iy = start_row

    covered = np.zeros_like(eroded)
    value[ix, iy] = 0.5
    covered[ix, iy] = True
    cells = [(ix, iy)]
    completed = False
    for _ in range(8 * width * height):
        # --- SweepSearcher.move_target_grid
        if not occupied(ix + moving, iy):
            nxt = (ix + moving, iy)
        else:
            nxt = None
            for dx, dy in ((moving, 0), (moving, sweep), (0, sweep), (-moving, sweep)):
                if not occupied(ix + dx, iy + dy):
                    nxt = (ix + dx, iy + dy)
                    break
            if nxt is None:  # dead end: back up over visited cells
                nxt = (ix - moving, iy)
                if occupied(nxt[0], nxt[1], 1.0):
                    nxt = None
            else:  # run to the end of the new line, then sweep back
                nx, ny = nxt
                while not occupied(nx + moving, ny):
                    nx += moving
                nxt = (nx, ny)
                moving = -moving
        # --- is_search_done: every cell of the last line has been visited
        if all(value[c, goal_row] >= 0.5 for c in goal_cols):
            completed = True
            break
        if nxt is None:
            break
        if nxt[1] == iy:  # cells passed over on a straight run along the line
            lo, hi = sorted((ix, nxt[0]))
            covered[lo:hi + 1, iy] = True
        ix, iy = nxt
        cells.append(nxt)
        value[ix, iy] = 0.5
        covered[ix, iy] = True

    idx = np.asarray(cells)
    local_path = np.column_stack([cx[idx[:, 0]], cy[idx[:, 1]]])
    path = local_path @ rot_back + origin
    n_covered = int(np.count_nonzero(covered & ~eroded))
    reason = "ok" if completed else "stopped in a dead end before the last sweep line was covered"
    return path, n_free, n_covered, completed, reason
