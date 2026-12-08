"""Elastic-band path deformation on a signed distance field.

Ported from PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/ElasticBands/elastic_bands.py``
- ``compute_sdf_scipy`` from ``Mapping/DistanceMap/distance_map.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The bubble chain, the contraction and repulsion forces, the adaptive step
and the insert/delete rule are upstream's. Deliberate deviations:

- **Tangential component.** Upstream removes it with the element-wise
  ``f - f * v * v / |v|^2``, which is not a projection (it scales ``f_x`` by
  ``1 - v_x^2/|v|^2`` and ``f_y`` by ``1 - v_y^2/|v|^2``). The default
  (``tangential_projection="vector"``) is ``f - (f . v) v / |v|^2``;
  ``"upstream"`` keeps upstream's expression.
- The map size is an argument: positions are clipped to the grid that was
  passed (upstream hard-codes 0..499), and distance look-ups for the finite
  difference gradient are clipped to the grid instead of wrapping around or
  raising ``IndexError`` near the border.
- Bubble radius limits and the iteration count are arguments; an optional
  ``tolerance`` stops early once the band is at rest.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

PROJECTIONS = ("vector", "upstream")


def occupancy_from_points(points, grid_size, obstacle_size: int) -> np.ndarray:
    """Upstream ``add_obstacle``: a ``obstacle_size`` square around each point."""
    nx, ny = int(grid_size[0]), int(grid_size[1])
    grid = np.zeros((nx, ny))
    half = int(obstacle_size) // 2
    for px, py in np.asarray(points, dtype=float).reshape(-1, 2):
        x, y = int(px), int(py)
        grid[max(0, x - half):min(nx, x + half), max(0, y - half):min(ny, y + half)] = 1
    return grid


def signed_distance(occupancy: np.ndarray) -> np.ndarray:
    """Upstream ``compute_sdf_scipy``: + distance to obstacles, - inside them."""
    return distance_transform_edt(occupancy == 0) - distance_transform_edt(occupancy == 1)


class _Band:
    def __init__(self, path, sdf, rho0, kc, kr, lambda_, step_size, r_min, r_max, projection):
        self.sdf = sdf
        self.upper = np.array(sdf.shape, dtype=float) - 1.0
        self.rho0, self.kc, self.kr = rho0, kc, kr
        self.lambda_, self.h = lambda_, step_size
        self.r_min, self.r_max = r_min, r_max
        self.projection = projection
        self.pos = [np.array(p, dtype=float) for p in path]
        self.radius = [self.bubble_radius(p) for p in self.pos]
        self.maintain_overlap()

    def rho(self, position) -> float:
        ix = min(max(int(position[0]), 0), self.sdf.shape[0] - 1)
        iy = min(max(int(position[1]), 0), self.sdf.shape[1] - 1)
        return float(self.sdf[ix, iy])

    def bubble_radius(self, position) -> float:
        return min(max(self.rho(position), self.r_min), self.r_max)

    def contraction_force(self, i):
        cur = self.pos[i]
        to_prev = self.pos[i - 1] - cur
        to_next = self.pos[i + 1] - cur
        return self.kc * (to_prev / (np.linalg.norm(to_prev) + 1e-6)
                          + to_next / (np.linalg.norm(to_next) + 1e-6))

    def repulsive_force(self, i):
        b, rho, h = self.pos[i], self.radius[i], self.h
        if rho >= self.rho0:
            return np.zeros(2)
        dx, dy = np.array([h, 0.0]), np.array([0.0, h])
        grad = np.array([(self.rho(b - dx) - self.rho(b + dx)) / (2 * h),
                         (self.rho(b - dy) - self.rho(b + dy)) / (2 * h)])
        return self.kr * (self.rho0 - rho) * grad

    def update(self) -> float:
        """One upstream ``update_bubbles``; returns the largest displacement."""
        new_pos, new_radius, moved = [], [], 0.0
        last = len(self.pos) - 1
        for i in range(len(self.pos)):
            if i == 0 or i == last:
                new_pos.append(self.pos[i])
                new_radius.append(self.radius[i])
                continue
            f_total = self.contraction_force(i) + self.repulsive_force(i)
            v = self.pos[i - 1] - self.pos[i + 1]
            norm2 = np.linalg.norm(v) ** 2 + 1e-6
            if self.projection == "upstream":
                f_star = f_total - f_total * v * v / norm2
            else:
                f_star = f_total - np.dot(f_total, v) * v / norm2
            p = np.clip(self.pos[i] + self.radius[i] * f_star, 0.0, self.upper)
            moved = max(moved, float(np.linalg.norm(p - self.pos[i])))
            new_pos.append(p)
            new_radius.append(self.bubble_radius(p))
        self.pos, self.radius = new_pos, new_radius
        self.maintain_overlap()
        return moved

    def maintain_overlap(self):
        pos, radius = self.pos, self.radius
        i = 0
        while i < len(pos) - 1:  # insert where neighbours no longer overlap
            if np.linalg.norm(pos[i] - pos[i + 1]) > self.lambda_ * (radius[i] + radius[i + 1]):
                mid = (pos[i] + pos[i + 1]) / 2
                pos.insert(i + 1, mid)
                radius.insert(i + 1, self.bubble_radius(mid))
                i += 2
            else:
                i += 1
        i = 1
        while i < len(pos) - 1:  # delete bubbles whose neighbours overlap anyway
            if np.linalg.norm(pos[i - 1] - pos[i + 1]) <= self.lambda_ * (radius[i - 1] + radius[i + 1]):
                del pos[i]
                del radius[i]
            else:
                i += 1


def optimise(initial_path, occupancy, rho0, kc, kr, lambda_, step_size, r_min, r_max,
             max_iterations, tolerance, projection):
    """Run the band; returns ``(positions, radii, clearances, iterations)``."""
    if projection not in PROJECTIONS:
        raise ValueError(f"tangential_projection must be one of {PROJECTIONS}")
    occupancy = np.asarray(occupancy)
    if occupancy.ndim != 2 or occupancy.size == 0:
        raise ValueError("the occupancy grid must be a non-empty 2D array")
    path = np.asarray(initial_path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.all(np.isfinite(path)):
        raise ValueError("initial_path must be a list of at least two finite [x, y] points")
    upper = np.array(occupancy.shape) - 1
    if np.any(path < 0) or np.any(path > upper):
        raise ValueError(f"initial_path must lie inside the grid [0, {upper[0]}] x [0, {upper[1]}]")
    if not (step_size > 0.0 and 0.0 < r_min <= r_max and lambda_ > 0.0):
        raise ValueError("need step_size > 0, 0 < min_bubble_radius <= max_bubble_radius "
                         "and overlap_factor > 0")
    if max_iterations < 0 or tolerance < 0.0:
        raise ValueError("max_iterations and tolerance must be non-negative")

    band = _Band(path, signed_distance(occupancy != 0), rho0, kc, kr, lambda_, step_size,
                 r_min, r_max, projection)
    iterations = 0
    for _ in range(int(max_iterations)):
        count = len(band.pos)
        moved = band.update()
        iterations += 1
        if tolerance > 0.0 and moved < tolerance and len(band.pos) == count:
            break
    return (np.array(band.pos), np.array(band.radius),
            np.array([band.rho(p) for p in band.pos]), iterations)
