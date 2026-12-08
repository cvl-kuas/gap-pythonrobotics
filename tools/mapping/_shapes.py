"""Clustering and shape fitting on 2D range points, ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``Mapping/kmeans_clustering/kmeans_clustering.py``
- ``Mapping/circle_fitting/circle_fitting.py``
- ``Mapping/rectangle_fitting/rectangle_fitting.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream:

- k-means draws its random initial labels from
  ``numpy.random.default_rng(seed)`` instead of the global ``random`` module,
  is vectorised, and accepts 3D points. The update rule, the cost (sum of
  point-to-centre distances, not squared) and the stopping test are
  upstream's, including the quirk that a cluster that loses all its points
  keeps its previous centre.
- Circle fitting solves the normal equations with ``numpy.linalg.solve`` and
  reports degenerate (collinear) input as ``found: False`` instead of
  raising ``LinAlgError`` / returning NaN.
- The adaptive range segmentation of the L-shape fit is a union-find over a
  KD-tree radius query instead of a repeated pairwise set merge; the
  partition is identical. Clusters are ordered by their smallest point index.
"""

from __future__ import annotations

import math

import numpy as np

from ._grids import as_points


def kmeans_clustering(points, n_clusters, max_iter, cost_tolerance, seed):
    pts = as_points(points, dims=(2, 3))
    n = len(pts)
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")
    if n_clusters > n:
        raise ValueError("n_clusters must not exceed the number of points")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_clusters, size=n)
    centres = np.zeros((n_clusters, pts.shape[1]))

    def update_centres():
        for label in np.unique(labels):
            centres[label] = pts[labels == label].mean(axis=0)

    update_centres()
    previous = math.inf
    cost = math.inf
    converged = False
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        dist = np.linalg.norm(pts[:, None, :] - centres[None, :, :], axis=2)
        labels = dist.argmin(axis=1)
        cost = float(dist[np.arange(n), labels].sum())
        update_centres()
        if abs(cost - previous) < cost_tolerance:
            converged = True
            break
        previous = cost
    return labels, centres, cost, iterations, converged


def circle_fitting(points):
    """Algebraic least-squares circle; returns ``None`` for degenerate input."""
    pts = as_points(points)
    if len(pts) < 3:
        raise ValueError("circle fitting needs at least 3 points")
    x, y = pts[:, 0], pts[:, 1]
    f = np.array([[np.sum(x * x), np.sum(x * y), np.sum(x)],
                  [np.sum(x * y), np.sum(y * y), np.sum(y)],
                  [np.sum(x), np.sum(y), float(len(x))]])
    g = -np.array([np.sum(x ** 3 + x * y ** 2), np.sum(x ** 2 * y + y ** 3),
                   np.sum(x ** 2 + y ** 2)])
    if np.linalg.matrix_rank(f) < 3:
        return None
    t = np.linalg.solve(f, g)
    cx, cy = t[0] / -2.0, t[1] / -2.0
    r2 = cx ** 2 + cy ** 2 - t[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    radius = math.sqrt(r2)
    error = float(np.sum(np.hypot(cx - x, cy - y) - radius))
    return float(cx), float(cy), radius, error


def range_segmentation(pts: np.ndarray, r0: float, rd: float) -> list[list[int]]:
    """Adaptive range segmentation: link i–j when ``|pi - pj| <= r0 + rd * |pi|``."""
    from scipy.spatial import cKDTree

    n = len(pts)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    radii = r0 + rd * np.linalg.norm(pts, axis=1)
    for i, neighbours in enumerate(cKDTree(pts).query_ball_point(pts, radii)):
        for j in neighbours:
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def _criterion(c1, c2, criteria, min_dist):
    d1 = np.minimum(c1.max() - c1, c1 - c1.min())
    d2 = np.minimum(c2.max() - c2, c2 - c2.min())
    if criteria == "area":
        return -(c1.max() - c1.min()) * (c2.max() - c2.min())
    if criteria == "closeness":
        return float((1.0 / np.maximum(np.minimum(d1, d2), min_dist)).sum())
    e1 = d1[d1 < d2]
    e2 = d2[d1 >= d2]
    v1 = -np.var(e1) if len(e1) > 0 else 0.0
    v2 = -np.var(e2) if len(e2) > 0 else 0.0
    return v1 + v2


def rectangle_search(xy: np.ndarray, criteria: str, min_dist: float, d_theta: float):
    """Best-fitting rectangle of one cluster: ``(yaw, a, b, c, corners)``.

    The four edges are the lines ``a[i] * x + b[i] * y = c[i]``.
    """
    best_cost, best_theta = -math.inf, 0.0
    for theta in np.arange(0.0, np.pi / 2.0 - d_theta, d_theta):
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        c1 = xy[:, 0] * cos_t + xy[:, 1] * sin_t
        c2 = -xy[:, 0] * sin_t + xy[:, 1] * cos_t
        cost = _criterion(c1, c2, criteria, min_dist)
        if best_cost < cost:
            best_cost, best_theta = cost, float(theta)

    cos_s, sin_s = math.cos(best_theta), math.sin(best_theta)
    c1 = xy[:, 0] * cos_s + xy[:, 1] * sin_s
    c2 = -xy[:, 0] * sin_s + xy[:, 1] * cos_s
    a = [cos_s, -sin_s, cos_s, -sin_s]
    b = [sin_s, cos_s, sin_s, cos_s]
    c = [float(c1.min()), float(c2.min()), float(c1.max()), float(c2.max())]

    corners = []
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        det = a[i] * b[j] - a[j] * b[i]
        corners.append([float((b[i] * -c[j] - b[j] * -c[i]) / det),
                        float((a[j] * -c[i] - a[i] * -c[j]) / det)])
    return best_theta, a, b, c, corners


def rectangle_fitting(points, criteria, min_dist_of_closeness, d_theta_deg, r0, rd):
    pts = as_points(points)
    if criteria not in ("area", "closeness", "variance"):
        raise ValueError('criteria must be "area", "closeness" or "variance"')
    if not 0 < d_theta_deg < 45.0:
        raise ValueError("d_theta_deg must be in (0, 45)")
    if not min_dist_of_closeness > 0:
        raise ValueError("min_dist_of_closeness must be > 0")
    if r0 < 0 or rd < 0:
        raise ValueError("r0 and rd must be >= 0")
    out = []
    for ids in range_segmentation(pts, r0, rd):
        yaw, a, b, c, corners = rectangle_search(pts[ids], criteria, min_dist_of_closeness,
                                                 math.radians(d_theta_deg))
        out.append((ids, yaw, a, b, c, corners))
    return out
