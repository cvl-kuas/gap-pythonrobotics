"""Occupancy grid shared by the grid-planning tools.

Ported from the ``calc_obstacle_map`` / index helpers that every grid planner
in PythonRobotics (``PathPlanning/AStar/a_star.py`` and siblings) repeats.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream: obstacle inflation is vectorised with a KD-tree,
the grid origin is not rounded to integers (so sub-metre worlds work), and
the cells on the maximum border are part of the grid.
"""

from __future__ import annotations

import math

import numpy as np

#: 8-connected motion model: (dx, dy, cost in cells).
MOTIONS_8 = (
    (1, 0, 1.0), (0, 1, 1.0), (-1, 0, 1.0), (0, -1, 1.0),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
)
#: 4-connected motion model.
MOTIONS_4 = MOTIONS_8[:4]


class Grid:
    """Boolean occupancy grid built from obstacle points inflated by a radius."""

    def __init__(self, obstacles, resolution, robot_radius, bounds=None, extra_points=()):
        if resolution <= 0:
            raise ValueError("resolution must be > 0")
        if robot_radius < 0:
            raise ValueError("robot_radius must be >= 0")
        obs = np.asarray(obstacles, dtype=float).reshape(-1, 2)
        self.resolution = float(resolution)
        if bounds is not None:
            if len(bounds) != 4:
                raise ValueError("bounds must be [min_x, min_y, max_x, max_y]")
            self.min_x, self.min_y, max_x, max_y = (float(b) for b in bounds)
        else:
            pts = np.vstack([obs, np.asarray(extra_points, dtype=float).reshape(-1, 2)])
            if len(pts) == 0:
                raise ValueError("bounds is required when there are no obstacles")
            self.min_x, self.min_y = pts.min(axis=0)
            max_x, max_y = pts.max(axis=0)
        if max_x < self.min_x or max_y < self.min_y:
            raise ValueError("bounds must satisfy min <= max")
        self.x_width = int(round((max_x - self.min_x) / self.resolution)) + 1
        self.y_width = int(round((max_y - self.min_y) / self.resolution)) + 1

        self.occupied = np.zeros((self.x_width, self.y_width), dtype=bool)
        if len(obs):
            from scipy.spatial import cKDTree

            xs = self.min_x + np.arange(self.x_width) * self.resolution
            ys = self.min_y + np.arange(self.y_width) * self.resolution
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            dist, _ = cKDTree(obs).query(np.column_stack([gx.ravel(), gy.ravel()]))
            self.occupied = (dist <= robot_radius).reshape(self.x_width, self.y_width)

    def to_index(self, xy) -> tuple[int, int]:
        return (
            int(round((xy[0] - self.min_x) / self.resolution)),
            int(round((xy[1] - self.min_y) / self.resolution)),
        )

    def to_position(self, cell) -> list[float]:
        return [
            float(cell[0] * self.resolution + self.min_x),
            float(cell[1] * self.resolution + self.min_y),
        ]

    def in_bounds(self, cell) -> bool:
        return 0 <= cell[0] < self.x_width and 0 <= cell[1] < self.y_width

    def is_free(self, cell) -> bool:
        return self.in_bounds(cell) and not self.occupied[cell[0], cell[1]]

    def line_of_sight(self, a, b, supercover: bool = False) -> bool:
        """Visibility check between two cells (both inclusive).

        Default: upstream's Bresenham line, which skips some cells the segment
        between the two centres crosses, so a shortcut can clip an occupied
        cell. ``supercover=True`` requires every crossed cell to be free.
        """
        if supercover:
            return all(self.is_free(c) for c in supercover2d(a, b))
        x0, y0 = a
        x1, y1 = b
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            if not self.is_free((x0, y0)):
                return False
            if (x0, y0) == (x1, y1):
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy


def supercover2d(a, b):
    """Every cell the segment between the centres of cells ``a`` and ``b`` touches.

    Grid traversal (Amanatides & Woo) in exact integer arithmetic. Where the
    segment passes exactly through a cell corner, both cells beside the
    corner are included as well (conservative).
    """
    x, y = a
    dx, dy = b[0] - a[0], b[1] - a[1]
    sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
    ax, ay = abs(dx), abs(dy)
    nx = ny = 0  # cell boundaries crossed per axis
    yield (x, y)
    while (x, y) != tuple(b):
        # next boundary on x at t = (2 nx + 1) / (2 ax), on y at (2 ny + 1) / (2 ay)
        cx = (2 * nx + 1) * ay if nx < ax else None
        cy = (2 * ny + 1) * ax if ny < ay else None
        if cx is not None and cy is not None and cx == cy:  # through a corner
            yield (x + sx, y)
            yield (x, y + sy)
            x, y, nx, ny = x + sx, y + sy, nx + 1, ny + 1
        elif cy is None or (cx is not None and cx < cy):
            x, nx = x + sx, nx + 1
        else:
            y, ny = y + sy, ny + 1
        yield (x, y)
