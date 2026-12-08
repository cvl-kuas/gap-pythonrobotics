"""Grid maps built from 2D point observations, ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``Mapping/gaussian_grid_map/gaussian_grid_map.py``
- ``Mapping/ray_casting_grid_map/ray_casting_grid_map.py``
- ``Mapping/lidar_to_grid_map/lidar_to_grid_map.py``
- ``Mapping/DistanceMap/distance_map.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Every map is a numpy array indexed ``[ix, iy]``; the centre of cell
``(ix, iy)`` is ``origin + (ix, iy) * resolution``. The grid layout (integer
rounding of the padded bounding box, the maximum border excluded) is
upstream's.

Differences from upstream:

- The nearest-obstacle search and the ray "pre-casting" are vectorised.
- The sensor may sit anywhere (``sensor_origin``); upstream fixes it at the
  world origin, which is the default here.
- ``lidar_to_grid_map`` pads the bounding box of the points *and the sensor*,
  so the sensor cell is always inside the grid, and writes that would fall
  outside the grid (upstream raises ``IndexError`` or wraps around) are
  dropped.
- The flood fill uses connected-component labelling instead of a Python
  queue; the filled region is the same.
- ``distance_map`` uses ``scipy.ndimage.distance_transform_edt`` (upstream's
  ``compute_*_scipy`` variants), scales distances by the resolution, and
  keeps upstream's ``1e10`` sentinel when a map has no obstacle (or no free
  cell) at all.
"""

from __future__ import annotations

import math

import numpy as np

#: Distance reported when there is nothing to measure a distance to
#: (``sqrt(INF)`` of upstream's ``compute_udf``).
NO_TARGET_DISTANCE = 1e10


def as_points(points, dims=(2,), name="points") -> np.ndarray:
    """Read a non-empty, finite ``(N, D)`` point list; ``D`` must be in ``dims``."""
    try:
        pts = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular list of numbers") from exc
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty list of points")
    if pts.shape[1] not in dims:
        want = " or ".join(f"{d}D" for d in dims)
        raise ValueError(f"{name} must be {want} points, got {pts.shape[1]} columns")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} must be finite")
    return pts


def _sensor(sensor_origin) -> np.ndarray:
    if sensor_origin is None:
        return np.zeros(2)
    s = np.asarray(sensor_origin, dtype=float)
    if s.shape != (2,) or not np.all(np.isfinite(s)):
        raise ValueError("sensor_origin must be [x, y]")
    return s


def grid_config(pts: np.ndarray, resolution: float, extend_area: float):
    """Upstream ``calc_grid_map_config``: ``(min_x, min_y, x_width, y_width)``."""
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    if extend_area < 0:
        raise ValueError("extend_area must be >= 0")
    min_x = round(float(pts[:, 0].min()) - extend_area / 2.0)
    min_y = round(float(pts[:, 1].min()) - extend_area / 2.0)
    max_x = round(float(pts[:, 0].max()) + extend_area / 2.0)
    max_y = round(float(pts[:, 1].max()) + extend_area / 2.0)
    xw = int(round((max_x - min_x) / resolution))
    yw = int(round((max_y - min_y) / resolution))
    if xw < 1 or yw < 1:
        raise ValueError("the grid has no cells: increase extend_area or lower resolution")
    return min_x, min_y, xw, yw


def _cell_centres(min_x, min_y, xw, yw, resolution):
    xs = np.arange(xw) * resolution + min_x
    ys = np.arange(yw) * resolution + min_y
    return np.meshgrid(xs, ys, indexing="ij")


def _cells_of(pts, min_x, min_y, resolution) -> np.ndarray:
    """Nearest cell index of each point (Python ``round``, as upstream)."""
    return np.array([[int(round((x - min_x) / resolution)), int(round((y - min_y) / resolution))]
                     for x, y in pts], dtype=int).reshape(-1, 2)


def gaussian_grid_map(points, resolution, std, extend_area):
    """Occupancy likelihood ``1 - Phi(d / std)``, ``d`` = distance to the nearest point."""
    pts = as_points(points)
    if not std > 0:
        raise ValueError("std must be > 0")
    min_x, min_y, xw, yw = grid_config(pts, resolution, extend_area)
    from scipy.spatial import cKDTree
    from scipy.special import ndtr

    gx, gy = _cell_centres(min_x, min_y, xw, yw, resolution)
    dist, _ = cKDTree(pts).query(np.column_stack([gx.ravel(), gy.ravel()]))
    grid = (1.0 - ndtr(dist / std)).reshape(xw, yw)
    return grid, [float(min_x), float(min_y)]


def _zero_to_two_pi(angle):
    return np.where(angle < 0.0, angle + 2.0 * math.pi, angle)


def ray_casting_grid_map(points, resolution, angle_resolution, sensor_origin, extend_area):
    """Polar ray casting: 1.0 at hits, 0.5 behind them (unknown), 0.0 elsewhere (free)."""
    pts = as_points(points)
    sensor = _sensor(sensor_origin)
    if not angle_resolution > 0:
        raise ValueError("angle_resolution must be > 0")
    min_x, min_y, xw, yw = grid_config(pts, resolution, extend_area)

    gx, gy = _cell_centres(min_x, min_y, xw, yw, resolution)
    gx, gy = gx - sensor[0], gy - sensor[1]
    cell_range = np.hypot(gx, gy)
    cell_bin = np.floor(_zero_to_two_pi(np.arctan2(gy, gx)) / angle_resolution).astype(int)

    rel = pts - sensor
    hit_range = np.hypot(rel[:, 0], rel[:, 1])
    hit_bin = np.floor(_zero_to_two_pi(np.arctan2(rel[:, 1], rel[:, 0]))
                       / angle_resolution).astype(int)
    cells = _cells_of(pts, min_x, min_y, resolution)

    grid = np.zeros((xw, yw))
    # Sequential on purpose: a later ray may shadow an earlier hit, as upstream.
    for d, b, (ix, iy) in zip(hit_range, hit_bin, cells, strict=True):
        grid[(cell_bin == b) & (cell_range > d)] = 0.5
        if 0 <= ix < xw and 0 <= iy < yw:
            grid[ix, iy] = 1.0
    return grid, [float(min_x), float(min_y)]


def bresenham(start, end) -> np.ndarray:
    """Integer cells on the line ``start`` → ``end`` (both inclusive), as upstream."""
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    is_steep = abs(dy) > abs(dx)
    if is_steep:
        x1, y1 = y1, x1
        x2, y2 = y2, x2
    swapped = False
    if x1 > x2:
        x1, x2 = x2, x1
        y1, y2 = y2, y1
        swapped = True
    dx = x2 - x1
    dy = y2 - y1
    error = int(dx / 2.0)
    y_step = 1 if y1 < y2 else -1
    y = y1
    cells = []
    for x in range(x1, x2 + 1):
        cells.append((y, x) if is_steep else (x, y))
        error -= abs(dy)
        if error < 0:
            y += y_step
            error += dx
    if swapped:
        cells.reverse()
    return np.array(cells, dtype=int).reshape(-1, 2)


def _write(grid, cells, value):
    cells = np.asarray(cells, dtype=int).reshape(-1, 2)
    ok = ((cells[:, 0] >= 0) & (cells[:, 0] < grid.shape[0])
          & (cells[:, 1] >= 0) & (cells[:, 1] < grid.shape[1]))
    grid[cells[ok, 0], cells[ok, 1]] = value


def _mark_hits(grid, cells):
    """A hit occupies its cell and the three neighbours towards +x / +y."""
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        _write(grid, cells + (dx, dy), 1.0)


def _flood_fill(grid, centre):
    """Free every unknown (0.5) cell 4-connected to a neighbour of ``centre``."""
    from scipy import ndimage

    labels, _ = ndimage.label(grid == 0.5)
    cx, cy = centre
    seeds = set()
    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
        if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1] and labels[nx, ny]:
            seeds.add(int(labels[nx, ny]))
    if seeds:
        grid[np.isin(labels, list(seeds))] = 0.0


def lidar_to_grid_map(points, resolution, mode, sensor_origin, extend_area):
    """Occupancy grid from one lidar scan: 1.0 occupied, 0.0 free, 0.5 unknown."""
    pts = as_points(points)
    sensor = _sensor(sensor_origin)
    if mode not in ("bresenham", "flood_fill"):
        raise ValueError('mode must be "bresenham" or "flood_fill"')
    min_x, min_y, xw, yw = grid_config(np.vstack([pts, sensor]), resolution, extend_area)
    centre = (int(round((sensor[0] - min_x) / resolution)),
              int(round((sensor[1] - min_y) / resolution)))
    cells = _cells_of(pts, min_x, min_y, resolution)

    grid = np.full((xw, yw), 0.5)
    if mode == "bresenham":
        # Per beam, in order: free along the beam, then the hit (a later beam
        # may free part of an earlier hit, as upstream).
        for cell in cells:
            _write(grid, bresenham(centre, tuple(cell)), 0.0)
            _mark_hits(grid, cell[None, :])
    else:
        # Outline the scan polygon, flood the inside from the sensor, add hits.
        prev = (centre[0] - 1, centre[1])
        for cell in cells:
            _write(grid, bresenham(prev, tuple(cell)), 0.0)
            prev = tuple(cell)
        _flood_fill(grid, centre)
        _mark_hits(grid, cells)
    return grid, [float(min_x), float(min_y)]


def polar_to_points(angles, distances, sensor_origin) -> np.ndarray:
    """Beams ``(angle, distance)`` → points: ``sensor + d * [cos(angle), sin(angle)]``."""
    a = np.asarray(angles, dtype=float)
    d = np.asarray(distances, dtype=float)
    if a.ndim != 1 or d.ndim != 1 or a.shape != d.shape or a.size == 0:
        raise ValueError("angles and distances must be non-empty lists of equal length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(d))):
        raise ValueError("angles and distances must be finite (drop no-return beams first)")
    return _sensor(sensor_origin) + np.column_stack([d * np.cos(a), d * np.sin(a)])


def distance_map(grid, resolution):
    """Unsigned and signed Euclidean distance fields of a 0/1 obstacle grid."""
    try:
        occ = np.asarray(grid, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid must be a rectangular 2D list") from exc
    if occ.ndim != 2 or occ.size == 0:
        raise ValueError("grid must be a non-empty 2D list")
    if not np.all(np.isin(occ, [0, 1])):
        raise ValueError("grid must only contain 0/1 (or booleans)")
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    from scipy import ndimage

    obstacle = occ == 1

    def to_nearest(target):
        if not target.any():
            return np.full(occ.shape, NO_TARGET_DISTANCE)
        return ndimage.distance_transform_edt(~target) * resolution

    edt = to_nearest(obstacle)
    sdf = edt - to_nearest(~obstacle)
    return edt, sdf
