"""Point-cloud statistics and sampling, ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``Mapping/ndt_map/ndt_map.py`` (with ``Mapping/grid_map_lib/grid_map_lib.py``)
- ``Mapping/normal_vector_estimation/normal_vector_estimation.py``
- ``Mapping/point_cloud_sampling/point_cloud_sampling.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream:

- NDT map: upstream's ``NDTMap.__init__`` reads ``self.grid_map`` before
  creating it and cannot run as published; this port creates the grid first,
  which is the evident intent. The grid keeps upstream's layout (centred on
  the mean of the points, ``int(range / resolution) + 3`` cells per axis) but
  grows by whole cells when skewed data would fall outside it, so cell
  boundaries never change. ``origin`` is the centre of cell ``(0, 0)`` (the
  bundle convention), i.e. upstream's lower-left corner plus half a cell.
  Cells are returned sorted by index; eigen-decompositions are not returned.
- Normal estimation draws from ``numpy.random.default_rng(seed)``, counts
  inliers vectorised, skips collinear samples, and reports "no plane" as
  ``found: False`` instead of ``None``.
- Sampling: the voxel filter is vectorised (same voxels, same first-seen
  order); farthest-point and Poisson-disk sampling consume the generator
  exactly as upstream, so a given seed selects the same points, and they
  also return the selected indices.
"""

from __future__ import annotations

import math

import numpy as np

from ._grids import as_points


def ndt_map(points, resolution, min_points):
    pts = as_points(points)
    if not resolution > 0:
        raise ValueError("resolution must be > 0")
    if min_points < 2:
        raise ValueError("min_points must be >= 2 (a covariance needs two points)")
    span = pts.max(axis=0) - pts.min(axis=0)
    shape = (span / resolution).astype(int) + 3  # rounding up + margin on both sides
    lower = pts.mean(axis=0) - shape / 2.0 * resolution
    idx = np.floor((pts - lower) / resolution).astype(int)
    # Grow by whole cells if the mean-centred grid does not cover the data.
    shift = np.minimum(idx.min(axis=0), 0)
    idx -= shift
    lower = lower + shift * resolution
    shape = np.maximum(shape - shift, idx.max(axis=0) + 1)

    cells = []
    keys, inverse = np.unique(idx, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    for k, key in enumerate(keys):
        members = pts[inverse == k]
        if len(members) < min_points:
            continue
        cells.append((key, lower + (key + 0.5) * resolution, members.mean(axis=0),
                      np.cov(members[:, 0], members[:, 1]), len(members)))
    origin = lower + resolution / 2.0
    return cells, origin, shape


def triangle_normal(p1, p2, p3):
    """Unit normal of the triangle ``p1, p2, p3``; ``None`` when collinear."""
    normal = np.cross(p2 - p1, p3 - p1)
    norm = np.linalg.norm(normal)
    if not norm > 1e-12:
        return None
    return normal / norm


def ransac_plane(pts, inlier_ratio_threshold, inlier_distance, probability, seed,
                 anchor="centroid"):
    """RANSAC plane: ``(point_on_plane, normal | None, ratio, iterations)``.

    ``anchor="centroid"`` is upstream's: the sampled triangle only gives the
    normal and every candidate passes through the centroid of *all* points,
    so outliers on one side shift every candidate off the true plane.
    ``anchor="sample"`` is standard RANSAC: each candidate is the plane through
    its three sampled points, and the returned point is the inliers' centroid.
    """
    if anchor not in ("centroid", "sample"):
        raise ValueError('anchor must be "centroid" or "sample"')
    if not 0.0 < inlier_ratio_threshold < 1.0:
        raise ValueError("inlier_ratio_threshold must be in (0, 1)")
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be in (0, 1)")
    if inlier_distance < 0:
        raise ValueError("inlier_distance must be >= 0")
    if len(pts) < 3:
        raise ValueError("plane fitting needs at least 3 points")
    rng = np.random.default_rng(seed)
    centre = pts.mean(axis=0)
    max_iter = int(math.floor(math.log(1.0 - probability)
                              / math.log(1.0 - (1.0 - inlier_ratio_threshold) ** 3)))
    best_ratio = 0.0
    for iteration in range(1, max_iter + 1):
        ids = rng.choice(len(pts), size=3, replace=False)
        normal = triangle_normal(*pts[ids])
        if normal is None:
            continue
        through = centre if anchor == "centroid" else pts[ids[0]]
        inliers = np.abs((pts - through) @ normal) <= inlier_distance
        ratio = float(np.mean(inliers))
        best_ratio = max(best_ratio, ratio)
        if ratio > inlier_ratio_threshold:
            if anchor == "sample":
                through = pts[inliers].mean(axis=0)
            return through, normal, ratio, iteration
    return centre, None, best_ratio, max_iter


def voxel_sampling(pts, voxel_size):
    if voxel_size is None or not voxel_size > 0:
        raise ValueError('method "voxel" needs voxel_size > 0')
    keys = np.floor_divide(pts, voxel_size)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(first), pts.shape[1]))
    np.add.at(sums, inverse, pts)
    means = sums / np.bincount(inverse)[:, None]
    return means[np.argsort(first)]  # order of first appearance, as upstream


def _need_n_points(n_points, method):
    if n_points is None or n_points < 1:
        raise ValueError(f'method "{method}" needs n_points >= 1')


def farthest_sampling(pts, n_points, seed):
    _need_n_points(n_points, "farthest")
    if n_points > len(pts):
        raise ValueError("n_points must not exceed the number of points")
    rng = np.random.default_rng(seed)
    selected = [int(rng.choice(len(pts)))]
    chosen = np.zeros(len(pts), dtype=bool)
    chosen[selected[0]] = True
    min_dist = np.full(len(pts), np.inf)
    while len(selected) < n_points:
        min_dist = np.minimum(min_dist, np.linalg.norm(pts - pts[selected[-1]], axis=1))
        rank = np.argsort(-min_dist)  # farthest first
        nxt = int(rank[~chosen[rank]][0])
        selected.append(nxt)
        chosen[nxt] = True
    return selected


def poisson_disk_sampling(pts, n_points, min_distance, max_iter, seed):
    _need_n_points(n_points, "poisson_disk")
    if min_distance is None or min_distance < 0:
        raise ValueError('method "poisson_disk" needs min_distance >= 0')
    if max_iter < 0:
        raise ValueError("max_iter must be >= 0")
    rng = np.random.default_rng(seed)
    selected = [int(rng.choice(len(pts)))]
    loop = 0
    while len(selected) < n_points and loop <= max_iter:
        candidate = int(rng.choice(len(pts)))
        if np.linalg.norm(pts[selected] - pts[candidate], axis=1).min() >= min_distance:
            selected.append(candidate)
        loop += 1
    return selected
