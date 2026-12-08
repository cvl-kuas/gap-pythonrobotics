"""Grid map utilities, ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``Mapping/grid_map_lib/grid_map_lib.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Upstream's ``GridMap`` object owns a flat, row-major list of ``FloatGrid``
cells. Here a grid is this bundle's usual numpy array indexed ``[ix, iy]``
with ``origin`` = centre of cell ``(0, 0)``; every function returns a new
array. Upstream's lower-left *corner* is ``origin - resolution / 2`` and its
cell centres (``corner + index * resolution + resolution / 2``) are computed
in the same order here, so polygon rasterisation agrees cell for cell.

Differences from upstream:

- The polygon test is vectorised over the grid (same even-odd rule: count
  the edges above the cell centre).
- Upstream bug, ``set_value_from_polygon``: the ring is "closed" with
  ``np.append`` whose result is discarded, so for a polygon whose last point
  differs from its first the closing edge is ignored and the filled region
  is wrong. Default: the ring is closed; ``close_polygon=False`` reproduces
  upstream.
- Upstream bugs, position → index: ``calc_xy_index_from_position`` accepts
  ``index == width`` (one past the end), which the flat storage then wraps
  onto the next row, and ``set_value_from_xy_pos`` refuses row/column 0
  (``if not x_ind``). Default: exactly the cells of the grid are addressable;
  ``index_bounds="upstream"`` reproduces both.
- Upstream bugs, ``expand_grid``: only 6 of the 8 neighbours are written
  (``(+1, -1)`` and ``(-1, +1)`` are missing), writes wrap around the left
  and right edges through the flat index, and when two occupied cells of
  different value share a neighbour the later one wins, even over an
  occupied cell. Default: every free cell with an occupied 8-neighbour (or
  4-neighbour) takes the largest occupied neighbour value and occupied
  cells keep theirs; ``mode="upstream"`` reproduces upstream.
"""

from __future__ import annotations

import math

import numpy as np

from ._grids import as_points

EXPAND_MODES = ("8-connected", "4-connected", "upstream")
INDEX_BOUNDS = ("strict", "upstream")
_OFFSETS_4 = ((1, 0), (0, 1), (-1, 0), (0, -1))
_OFFSETS_8 = _OFFSETS_4 + ((1, 1), (-1, -1), (1, -1), (-1, 1))
#: Upstream ``expand_grid`` write order.
_OFFSETS_UPSTREAM = ((1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1))


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _resolution(resolution) -> float:
    resolution = _number(resolution, "resolution")
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    return resolution


def _xy(value, name: str) -> np.ndarray:
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be [x, y]") from exc
    if out.shape != (2,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be [x, y]")
    return out


def read_grid(grid) -> np.ndarray:
    """A non-empty, finite 2D array (a copy) from a nested ``[ix][iy]`` list."""
    try:
        out = np.array(grid, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid must be a rectangular nested list of numbers") from exc
    if out.ndim != 2 or out.size == 0:
        raise ValueError("grid must be a non-empty 2D nested list indexed [ix][iy]")
    if not np.all(np.isfinite(out)):
        raise ValueError("grid must be finite")
    return out


def create(width, height, resolution, center, init_value):
    """Upstream ``GridMap.__init__``: ``(grid, origin)``."""
    for name, n in (("width", width), ("height", height)):
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n <= 0:
            raise ValueError(f"{name} must be a positive integer number of cells")
    resolution = _resolution(resolution)
    center = _xy([0.0, 0.0] if center is None else center, "center")
    lower = center - np.array([width, height]) / 2.0 * resolution
    grid = np.full((int(width), int(height)), _number(init_value, "init_value"))
    return grid, lower + resolution / 2.0


def _centres(n: int, origin: float, resolution: float) -> np.ndarray:
    return (origin - resolution / 2.0) + np.arange(n) * resolution + resolution / 2.0


def set_polygon(grid, origin, resolution, polygon, value, inside=True, close_polygon=True):
    """Upstream ``set_value_from_polygon``: ``(new grid, inside mask)``."""
    grid = read_grid(grid)
    origin, resolution = _xy(origin, "origin"), _resolution(resolution)
    value = _number(value, "value")
    pts = as_points(polygon, name="polygon")
    if len(pts) < 3:
        raise ValueError("polygon needs at least 3 points")
    if close_polygon and not np.array_equal(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    xs = _centres(grid.shape[0], origin[0], resolution)
    ys = _centres(grid.shape[1], origin[1], resolution)
    flags = np.zeros(grid.shape, dtype=bool)
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:], strict=True):
        cols = (min(x1, x2) <= xs) & (xs < max(x1, x2))
        if not cols.any():
            continue
        edge_y = y1 + (y2 - y1) / (x2 - x1) * (xs[cols] - x1)
        flags[cols] ^= (edge_y[:, None] - ys[None, :]) > 0.0
    mask = flags if inside else ~flags
    grid[mask] = value
    return grid, mask


def _indices(pts: np.ndarray, origin: np.ndarray, resolution: float) -> np.ndarray:
    """Upstream ``calc_xy_index_from_position`` without its range check."""
    return np.floor((pts - (origin - resolution / 2.0)) / resolution).astype(int)


def _flat_cell(ix: int, iy: int, shape) -> tuple[int, int] | None:
    """Cell upstream's flat row-major storage addresses with ``(ix, iy)``."""
    flat = iy * shape[0] + ix
    if 0 <= flat < shape[0] * shape[1]:
        return flat % shape[0], flat // shape[0]
    return None


def _locate(index, shape, index_bounds: str, writing: bool) -> tuple[int, int] | None:
    ix, iy = int(index[0]), int(index[1])
    if index_bounds == "strict":
        return (ix, iy) if 0 <= ix < shape[0] and 0 <= iy < shape[1] else None
    if not (0 <= ix <= shape[0] and 0 <= iy <= shape[1]):
        return None
    if writing and (ix == 0 or iy == 0):  # upstream: ``if (not x_ind) or (not y_ind)``
        return None
    return _flat_cell(ix, iy, shape)


def _check_bounds(index_bounds: str) -> None:
    if index_bounds not in INDEX_BOUNDS:
        raise ValueError(f"index_bounds must be one of {INDEX_BOUNDS}")


def set_points(grid, origin, resolution, points, value, index_bounds="strict"):
    """Upstream ``set_value_from_xy_pos`` for a list of points: ``(new grid, written flags)``."""
    _check_bounds(index_bounds)
    grid = read_grid(grid)
    origin, resolution = _xy(origin, "origin"), _resolution(resolution)
    value = _number(value, "value")
    pts = as_points(points)
    written = []
    for index in _indices(pts, origin, resolution):
        cell = _locate(index, grid.shape, index_bounds, writing=True)
        written.append(cell is not None)
        if cell is not None:
            grid[cell] = value
    return grid, written


def query(grid, origin, resolution, points, occupied_value, index_bounds="strict"):
    """Cell index, value and occupancy at positions (upstream
    ``get_xy_index_from_xy_pos`` + ``get_value_from_xy_index`` +
    ``check_occupied_from_xy_index``)."""
    _check_bounds(index_bounds)
    grid = read_grid(grid)
    origin, resolution = _xy(origin, "origin"), _resolution(resolution)
    occupied_value = _number(occupied_value, "occupied_value")
    pts = as_points(points)
    indices = _indices(pts, origin, resolution)
    values, occupied, inside = [], [], []
    for index in indices:
        cell = _locate(index, grid.shape, index_bounds, writing=False)
        inside.append(cell is not None)
        values.append(None if cell is None else float(grid[cell]))
        # Upstream: outside the map counts as occupied.
        occupied.append(cell is None or bool(grid[cell] >= occupied_value))
    return indices.tolist(), values, occupied, inside


def _expand_upstream(grid: np.ndarray, occupied_value: float) -> np.ndarray:
    out = grid.copy()
    nx, ny = grid.shape
    seeds = [(ix, iy, grid[ix, iy]) for ix in range(nx) for iy in range(ny)
             if grid[ix, iy] >= occupied_value]
    for ix, iy, value in seeds:
        for dx, dy in _OFFSETS_UPSTREAM:
            cell = _flat_cell(ix + dx, iy + dy, grid.shape)
            if cell is not None:
                out[cell] = value
    return out


def expand(grid, occupied_value, mode="8-connected"):
    """Upstream ``expand_grid``: grow occupied cells by one cell."""
    if mode not in EXPAND_MODES:
        raise ValueError(f"mode must be one of {EXPAND_MODES}")
    grid = read_grid(grid)
    occupied_value = _number(occupied_value, "occupied_value")
    if mode == "upstream":
        return _expand_upstream(grid, occupied_value)
    occupied = grid >= occupied_value
    nx, ny = grid.shape
    padded = np.full((nx + 2, ny + 2), -np.inf)
    padded[1:-1, 1:-1] = np.where(occupied, grid, -np.inf)
    best = np.full(grid.shape, -np.inf)
    for dx, dy in (_OFFSETS_8 if mode == "8-connected" else _OFFSETS_4):
        best = np.maximum(best, padded[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny])
    grow = ~occupied & np.isfinite(best)
    out = grid.copy()
    out[grow] = best[grow]
    return out
