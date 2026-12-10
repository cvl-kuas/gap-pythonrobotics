"""mapping tool bundle — grid maps and structure extraction from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_grids.py`` (grid
maps), ``_grid_map_lib.py`` (grid map editing and queries), ``_shapes.py``
(clustering, circle and rectangle fitting) and ``_clouds.py`` (NDT, normals,
point-cloud sampling). Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _clouds, _grid_map_lib, _grids, _shapes

_TAGS = ("mapping", "cpu")


class GridMap(TypedDict):
    grid: list[list[float]]  # cell values, indexed [ix][iy]
    origin: list[float]  # [x, y] centre of cell (0, 0) [m]
    resolution: float  # cell size [m]; centre of (ix, iy) = origin + [ix, iy] * resolution
    shape: list[int]  # [nx, ny] number of cells along x and y


class DistanceMap(TypedDict):
    edt: list[list[float]]  # unsigned distance to the nearest obstacle cell [m], indexed like the input
    sdf: list[list[float]]  # signed distance [m]: > 0 in free space, < 0 inside obstacles
    resolution: float  # cell size [m] the distances were scaled by
    shape: list[int]  # [n0, n1] of the input grid


class KMeans(TypedDict):
    labels: list[int]  # cluster id (0 .. n_clusters-1) of every input point
    centers: list[list[float]]  # centroid of every cluster, same dimension as the points
    cost: float  # sum of point-to-centre distances [m] at the last assignment
    iterations: int  # assignment/update rounds that were run
    converged: bool  # True iff the cost change fell below cost_tolerance within max_iter


class Circle(TypedDict):
    found: bool  # False when the points do not define a circle (e.g. collinear)
    center: list[float]  # [x, y] of the fitted centre [m]; [] when not found
    radius: float  # fitted radius [m]; 0.0 when not found
    error: float  # sum of signed radial residuals [m] (upstream's metric; ~0 for a good fit)
    reason: str  # "ok", or why no circle was returned


class Rectangle(TypedDict):
    corners: list[list[float]]  # 4 x [x, y] corners in order around the rectangle [m]
    yaw: float  # orientation of the first edge normal, in [0, pi/2) [rad]
    a: list[float]  # 4 edge lines a[i]*x + b[i]*y = c[i]: the a coefficients
    b: list[float]  # the b coefficients
    c: list[float]  # the c coefficients [m]
    indices: list[int]  # indices of the input points in this cluster


class Rectangles(TypedDict):
    rectangles: list[Rectangle]  # one L-shape fit per range cluster, ordered by smallest point index
    n_clusters: int  # number of clusters (== len(rectangles))


class NDTCell(TypedDict):
    index: list[int]  # [ix, iy] of the cell
    center: list[float]  # [x, y] of the cell centre [m] = origin + index * resolution
    mean: list[float]  # [x, y] mean of the points in the cell [m]
    covariance: list[list[float]]  # 2x2 sample covariance of the points in the cell [m^2]
    n_points: int  # number of points in the cell


class NDTMap(TypedDict):
    cells: list[NDTCell]  # cells holding at least min_points points, sorted by index
    origin: list[float]  # [x, y] centre of cell (0, 0) [m]
    resolution: float  # cell size [m]
    shape: list[int]  # [nx, ny] number of cells along x and y


class PlaneNormal(TypedDict):
    found: bool  # True iff a plane with enough inliers was found
    normal: list[float]  # unit normal [nx, ny, nz] (sign is arbitrary); [] when not found
    center: list[float]  # [x, y, z] point on the plane [m]: centroid of the input ("ransac", "triangle") or of the inliers ("ransac_sample")
    inlier_ratio: float  # fraction of points within inlier_distance of the plane (best seen when not found)
    iterations: int  # RANSAC iterations used (0 for method "triangle")
    reason: str  # "ok", or why no normal was returned


class SampledPoints(TypedDict):
    points: list[list[float]]  # the sampled points, same dimension as the input
    indices: list[int]  # input indices of the sampled points; [] for "voxel" (points are voxel means)
    complete: bool  # False when "poisson_disk" found fewer than n_points points
    reason: str  # "ok", or why fewer points were returned


class GridMapEdit(TypedDict):
    grid: list[list[float]]  # the edited copy of the grid, indexed [ix][iy]
    origin: list[float]  # [x, y] centre of cell (0, 0) [m] (as passed in)
    resolution: float  # cell size [m] (as passed in)
    shape: list[int]  # [nx, ny] number of cells along x and y
    changed: int  # number of cells whose value differs from the input grid


class GridMapQuery(TypedDict):
    indices: list[list[int]]  # [ix, iy] cell index of every point (may lie outside the grid)
    inside: list[bool]  # True iff the point falls on a cell of the grid
    values: list[float | None]  # cell value at every point; None outside the grid
    occupied: list[bool]  # value >= occupied_value; True outside the grid (upstream's rule)


def _grid_out(grid: np.ndarray, origin, resolution) -> GridMap:
    return {"grid": grid.tolist(), "origin": [float(v) for v in origin],
            "resolution": float(resolution), "shape": [int(s) for s in grid.shape]}


@tool(name="mapping.gaussian_grid_map",
      summary="Gaussian occupancy-likelihood grid around 2D obstacle points.",
      tags=_TAGS)
def gaussian_grid_map(
    points: list[list[float]],
    resolution: float = 0.5,
    std: float = 5.0,
    extend_area: float = 10.0,
) -> GridMap:
    """Grid whose cells hold ``1 - Phi(d / std)``, ``d`` = distance to the nearest point.

    The value is 0.5 on a point and decays to 0 away from every point.

    Args:
        points: ``[[x, y], ...]`` obstacle points [m].
        resolution: Grid cell size [m].
        std: Standard deviation of the Gaussian [m].
        extend_area: Total padding [m] added to the bounding box of the points
            (half on each side, then rounded to whole metres).
    """
    grid, origin = _grids.gaussian_grid_map(points, resolution, std, extend_area)
    return _grid_out(grid, origin, resolution)


@tool(name="mapping.ray_casting_grid_map",
      summary="Polar ray-casting occupancy grid (occupied / unknown-behind / free) from 2D hits.",
      tags=_TAGS)
def ray_casting_grid_map(
    points: list[list[float]],
    resolution: float = 0.25,
    angle_resolution: float = 0.17453292519943295,
    sensor_origin: list[float] | None = None,
    extend_area: float = 10.0,
) -> GridMap:
    """Occupancy grid by casting one angular sector per hit point.

    Cells are ``1.0`` at a hit, ``0.5`` (unknown) when they lie in a hit's
    angular sector farther than the hit, and ``0.0`` (free) otherwise.

    Args:
        points: ``[[x, y], ...]`` range-sensor hit points [m], world frame.
        resolution: Grid cell size [m].
        angle_resolution: Width of one angular sector [rad] (upstream: 10 deg).
        sensor_origin: ``[x, y]`` of the sensor [m]; defaults to ``[0, 0]``.
        extend_area: Total padding [m] added to the bounding box of the points.
    """
    grid, origin = _grids.ray_casting_grid_map(points, resolution, angle_resolution,
                                               sensor_origin, extend_area)
    return _grid_out(grid, origin, resolution)


@tool(name="mapping.lidar_to_grid_map",
      summary="Occupancy grid from one 2D lidar scan by Bresenham ray tracing or flood fill.",
      tags=_TAGS)
def lidar_to_grid_map(
    points: list[list[float]] | None = None,
    angles: list[float] | None = None,
    distances: list[float] | None = None,
    resolution: float = 0.02,
    mode: str = "bresenham",
    sensor_origin: list[float] | None = None,
    extend_area: float = 1.0,
) -> GridMap:
    """Occupancy grid of one scan: ``1.0`` occupied, ``0.0`` free, ``0.5`` unknown.

    Give the scan either as ``points`` or as ``angles`` + ``distances``.

    Args:
        points: ``[[x, y], ...]`` hit points [m], world frame, in scan order.
        angles: Beam angles [rad], counter-clockwise from the +x axis.
        distances: Beam ranges [m], one per angle.
        resolution: Grid cell size [m].
        mode: ``"bresenham"`` traces every beam from the sensor to its hit;
            ``"flood_fill"`` joins consecutive hits into an outline and frees
            everything connected to the sensor (needs an ordered, closed scan).
        sensor_origin: ``[x, y]`` of the sensor [m]; defaults to ``[0, 0]``.
        extend_area: Total padding [m] added around the points and the sensor.
    """
    polar = angles is not None or distances is not None
    if (points is not None) == polar:
        raise ValueError("give either points, or angles and distances")
    if polar:
        if angles is None or distances is None:
            raise ValueError("angles and distances must be given together")
        points = _grids.polar_to_points(angles, distances, sensor_origin)
    grid, origin = _grids.lidar_to_grid_map(points, resolution, mode, sensor_origin, extend_area)
    return _grid_out(grid, origin, resolution)


@tool(name="mapping.distance_map",
      summary="Unsigned and signed Euclidean distance fields of a 2D occupancy grid.",
      tags=_TAGS)
def distance_map(
    grid: list[list[float]],
    resolution: float = 1.0,
) -> DistanceMap:
    """Distance from every cell to the nearest obstacle cell.

    Args:
        grid: 2D occupancy grid of ``0``/``1`` or booleans; ``1`` is an obstacle.
            Any index order works; the outputs are indexed the same way.
        resolution: Cell size [m]; ``1.0`` gives distances in cells (upstream).
    """
    edt, sdf = _grids.distance_map(grid, resolution)
    return {"edt": edt.tolist(), "sdf": sdf.tolist(), "resolution": float(resolution),
            "shape": [int(s) for s in edt.shape]}


@tool(name="mapping.kmeans_clustering",
      summary="Cluster 2D/3D points into k groups with k-means.",
      tags=_TAGS)
def kmeans_clustering(
    points: list[list[float]],
    n_clusters: int,
    max_iter: int = 10,
    cost_tolerance: float = 0.1,
    seed: int | None = None,
) -> KMeans:
    """k-means from random initial labels.

    Args:
        points: ``[[x, y], ...]`` (or ``[[x, y, z], ...]``) points [m].
        n_clusters: Number of clusters ``k``.
        max_iter: Maximum number of assignment/update rounds.
        cost_tolerance: Stop when the cost changes by less than this [m].
        seed: Seed of the random initial labelling; ``None`` is not reproducible.
    """
    labels, centres, cost, iterations, converged = _shapes.kmeans_clustering(
        points, n_clusters, max_iter, cost_tolerance, seed)
    return {"labels": [int(v) for v in labels], "centers": centres.tolist(), "cost": cost,
            "iterations": iterations, "converged": converged}


@tool(name="mapping.circle_fitting",
      summary="Least-squares circle (centre, radius) through 2D points.",
      tags=_TAGS)
def circle_fitting(points: list[list[float]]) -> Circle:
    """Algebraic least-squares circle fit.

    Args:
        points: ``[[x, y], ...]`` points on (part of) a circle [m]; at least 3.
    """
    fit = _shapes.circle_fitting(points)
    if fit is None:
        return {"found": False, "center": [], "radius": 0.0, "error": 0.0,
                "reason": "degenerate input: the points do not define a circle (collinear?)"}
    cx, cy, radius, error = fit
    return {"found": True, "center": [cx, cy], "radius": radius, "error": error, "reason": "ok"}


@tool(name="mapping.rectangle_fitting",
      summary="Cluster 2D range points and fit an oriented rectangle (L-shape) to each cluster.",
      tags=_TAGS)
def rectangle_fitting(
    points: list[list[float]],
    criteria: str = "variance",
    min_dist_of_closeness: float = 0.01,
    d_theta_deg: float = 1.0,
    r0: float = 3.0,
    rd: float = 0.001,
) -> Rectangles:
    """L-shape fitting (Zhang et al.): adaptive range segmentation + rectangle search.

    Args:
        points: ``[[x, y], ...]`` range points [m] in the sensor frame (the
            sensor at ``[0, 0]``; the range enters the clustering radius).
        criteria: ``"area"`` (smallest box), ``"closeness"`` (points near the
            edges) or ``"variance"`` (default; lowest edge-distance variance).
        min_dist_of_closeness: Distance floor [m] of the closeness criterion.
        d_theta_deg: Orientation search step [deg].
        r0: Clustering radius at zero range [m].
        rd: Growth of the clustering radius per metre of range [-].
    """
    rects: list[Rectangle] = [
        {"corners": corners, "yaw": yaw, "a": [float(v) for v in a],
         "b": [float(v) for v in b], "c": c, "indices": [int(i) for i in ids]}
        for ids, yaw, a, b, c, corners in _shapes.rectangle_fitting(
            points, criteria, min_dist_of_closeness, d_theta_deg, r0, rd)
    ]
    return {"rectangles": rects, "n_clusters": len(rects)}


@tool(name="mapping.ndt_map",
      summary="Normal-distributions-transform map — per-cell mean and covariance of 2D points.",
      tags=_TAGS)
def ndt_map(
    points: list[list[float]],
    resolution: float = 10.0,
    min_points: int = 3,
) -> NDTMap:
    """NDT grid: a Gaussian (mean, covariance) for every sufficiently filled cell.

    Args:
        points: ``[[x, y], ...]`` observed points [m].
        resolution: Cell size [m].
        min_points: Cells with fewer points are left out (at least 2).
    """
    cells, origin, shape = _clouds.ndt_map(points, resolution, min_points)
    return {
        "cells": [{"index": [int(v) for v in index], "center": centre.tolist(),
                   "mean": mean.tolist(), "covariance": cov.tolist(), "n_points": int(n)}
                  for index, centre, mean, cov, n in cells],
        "origin": origin.tolist(), "resolution": float(resolution),
        "shape": [int(s) for s in shape],
    }


@tool(name="mapping.normal_vector_estimation",
      summary="Plane normal of 3D points by RANSAC (or of a single triangle).",
      tags=_TAGS)
def normal_vector_estimation(
    points: list[list[float]],
    method: str = "ransac",
    inlier_ratio_threshold: float = 0.7,
    inlier_distance: float = 0.1,
    probability: float = 0.99,
    seed: int | None = None,
) -> PlaneNormal:
    """Normal vector of the plane through 3D points.

    Args:
        points: ``[[x, y, z], ...]`` points [m]; exactly 3 for ``"triangle"``.
        method: ``"ransac"`` (upstream) fits one dominant plane through the
            centroid of all points, so clutter on one side of the plane can
            make it fail or tilt; ``"ransac_sample"`` is standard RANSAC (each
            candidate passes through its own three points) and reports the
            inliers' centroid as ``center``; ``"triangle"`` returns the normal
            of the triangle ``p1, p2, p3``.
        inlier_ratio_threshold: RANSAC stops at the first plane whose inlier
            fraction exceeds this.
        inlier_distance: Point-to-plane distance [m] that counts as an inlier.
        probability: Desired success probability; sets the iteration budget.
        seed: Seed of the RANSAC sampling; ``None`` is not reproducible.
    """
    pts = _grids.as_points(points, dims=(3,))
    centre = pts.mean(axis=0).tolist()
    if method == "triangle":
        if len(pts) != 3:
            raise ValueError('method "triangle" needs exactly 3 points')
        normal = _clouds.triangle_normal(*pts)
        if normal is None:
            return {"found": False, "normal": [], "center": centre, "inlier_ratio": 0.0,
                    "iterations": 0, "reason": "the three points are collinear"}
        return {"found": True, "normal": normal.tolist(), "center": centre,
                "inlier_ratio": 1.0, "iterations": 0, "reason": "ok"}
    if method not in ("ransac", "ransac_sample"):
        raise ValueError('method must be "ransac", "ransac_sample" or "triangle"')
    through, normal, ratio, iterations = _clouds.ransac_plane(
        pts, inlier_ratio_threshold, inlier_distance, probability, seed,
        anchor="centroid" if method == "ransac" else "sample")
    if normal is None:
        return {"found": False, "normal": [], "center": centre, "inlier_ratio": ratio,
                "iterations": iterations,
                "reason": f"no plane reached the inlier ratio threshold in {iterations} iterations"}
    return {"found": True, "normal": normal.tolist(), "center": through.tolist(),
            "inlier_ratio": ratio, "iterations": iterations, "reason": "ok"}


@tool(name="mapping.point_cloud_sampling",
      summary="Downsample a 2D/3D point cloud by voxel grid, farthest-point or Poisson-disk sampling.",
      tags=_TAGS)
def point_cloud_sampling(
    points: list[list[float]],
    method: str = "voxel",
    voxel_size: float | None = None,
    n_points: int | None = None,
    min_distance: float | None = None,
    max_iter: int = 1000,
    seed: int | None = None,
) -> SampledPoints:
    """Reduce a point cloud.

    Args:
        points: ``[[x, y], ...]`` or ``[[x, y, z], ...]`` points [m].
        method: ``"voxel"`` (mean of the points in every voxel; needs
            ``voxel_size``), ``"farthest"`` (``n_points`` points, each the
            farthest from those already chosen) or ``"poisson_disk"`` (up to
            ``n_points`` random points at least ``min_distance`` apart).
        voxel_size: Voxel edge length [m] (``"voxel"``).
        n_points: Number of points to select (``"farthest"``, ``"poisson_disk"``).
        min_distance: Minimum spacing [m] (``"poisson_disk"``).
        max_iter: Maximum number of random draws (``"poisson_disk"``).
        seed: Seed of the random draws; ``None`` is not reproducible.
    """
    pts = _grids.as_points(points, dims=(2, 3))
    if method == "voxel":
        return {"points": _clouds.voxel_sampling(pts, voxel_size).tolist(), "indices": [],
                "complete": True, "reason": "ok"}
    if method == "farthest":
        ids = _clouds.farthest_sampling(pts, n_points, seed)
    elif method == "poisson_disk":
        ids = _clouds.poisson_disk_sampling(pts, n_points, min_distance, max_iter, seed)
    else:
        raise ValueError('method must be "voxel", "farthest" or "poisson_disk"')
    complete = len(ids) == n_points
    reason = "ok" if complete else (
        f"only {len(ids)} of {n_points} points are at least min_distance apart "
        f"after {max_iter} draws")
    return {"points": pts[ids].tolist(), "indices": ids, "complete": complete, "reason": reason}


@tool(name="mapping.grid_map_create",
      summary="Empty (constant-valued) 2D grid map of a given size, resolution and centre.",
      tags=_TAGS)
def grid_map_create(
    width: int,
    height: int,
    resolution: float,
    center: list[float] | None = None,
    init_value: float = 0.0,
) -> GridMap:
    """A ``width`` x ``height`` grid filled with ``init_value`` (PythonRobotics ``GridMap``).

    The grid covers ``center +- [width, height] * resolution / 2``; the
    returned ``origin`` is the centre of cell ``(0, 0)``, half a cell inside
    that rectangle's lower-left corner.

    Args:
        width: Number of cells along x.
        height: Number of cells along y.
        resolution: Cell size [m].
        center: ``[x, y]`` centre of the map [m]; ``None`` is ``[0, 0]``.
        init_value: Value of every cell.
    """
    grid, origin = _grid_map_lib.create(width, height, resolution, center, init_value)
    return _grid_out(grid, origin, resolution)


def _edit_out(new: np.ndarray, old, origin, resolution) -> GridMapEdit:
    changed = int(np.count_nonzero(new != _grid_map_lib.read_grid(old)))
    return {**_grid_out(new, origin, resolution), "changed": changed}


@tool(name="mapping.grid_map_set_polygon",
      summary="Set every grid cell whose centre is inside (or outside) a polygon to a value.",
      tags=_TAGS)
def grid_map_set_polygon(
    grid: list[list[float]],
    origin: list[float],
    resolution: float,
    polygon: list[list[float]],
    value: float = 1.0,
    inside: bool = True,
    close_polygon: bool = True,
) -> GridMapEdit:
    """Rasterise a polygon into a grid (PythonRobotics ``set_value_from_polygon``).

    A cell is inside when its centre is (even-odd rule), so the polygon may
    be concave and its winding does not matter.

    Args:
        grid: Grid indexed ``[ix][iy]``; it is not modified.
        origin: ``[x, y]`` centre of cell ``(0, 0)`` [m].
        resolution: Cell size [m].
        polygon: ``[[x, y], ...]`` vertices [m], at least 3; repeating the
            first vertex at the end is optional.
        value: Value written to the selected cells.
        inside: ``True`` writes the cells inside the polygon, ``False`` the
            cells outside it.
        close_polygon: ``True`` closes the ring. ``False`` reproduces
            PythonRobotics, which drops the edge from the last vertex back to
            the first unless the first vertex is repeated.
    """
    new, _ = _grid_map_lib.set_polygon(grid, origin, resolution, polygon, value, inside,
                                       close_polygon)
    return _edit_out(new, grid, origin, resolution)


@tool(name="mapping.grid_map_set_points",
      summary="Set the grid cells that contain the given 2D points to a value.",
      tags=_TAGS)
def grid_map_set_points(
    grid: list[list[float]],
    origin: list[float],
    resolution: float,
    points: list[list[float]],
    value: float = 1.0,
    index_bounds: str = "strict",
) -> GridMapEdit:
    """Mark the cells under points (PythonRobotics ``set_value_from_xy_pos``).

    Points outside the grid are ignored.

    Args:
        grid: Grid indexed ``[ix][iy]``; it is not modified.
        origin: ``[x, y]`` centre of cell ``(0, 0)`` [m].
        resolution: Cell size [m].
        points: ``[[x, y], ...]`` positions [m].
        value: Value written to the cells.
        index_bounds: ``"strict"`` writes exactly the cells of the grid.
            ``"upstream"`` reproduces PythonRobotics: points in row or
            column 0 are skipped, and points up to one cell beyond the upper
            edges wrap onto another cell.
    """
    new, _ = _grid_map_lib.set_points(grid, origin, resolution, points, value, index_bounds)
    return _edit_out(new, grid, origin, resolution)


@tool(name="mapping.grid_map_expand",
      summary="Grow the occupied cells of a grid by one cell (obstacle inflation).",
      tags=_TAGS)
def grid_map_expand(
    grid: list[list[float]],
    occupied_value: float = 1.0,
    mode: str = "8-connected",
    origin: list[float] | None = None,
    resolution: float = 1.0,
) -> GridMapEdit:
    """One-cell dilation of the occupied cells (PythonRobotics ``expand_grid``).

    Every free cell next to an occupied one takes the largest value of its
    occupied neighbours; occupied cells keep their value. Call it ``n`` times
    to inflate by ``n`` cells.

    Args:
        grid: Grid indexed ``[ix][iy]``; it is not modified.
        occupied_value: A cell is occupied when its value is ``>=`` this.
        mode: ``"8-connected"`` (default), ``"4-connected"``, or
            ``"upstream"`` for PythonRobotics' pattern: six of the eight
            neighbours, wrapping around the left/right edges, later cells
            overwriting earlier ones.
        origin: ``[x, y]`` centre of cell ``(0, 0)`` [m]; only copied to the
            result (``None`` is ``[0, 0]``).
        resolution: Cell size [m]; only copied to the result.
    """
    new = _grid_map_lib.expand(grid, occupied_value, mode)
    return _edit_out(new, grid, [0.0, 0.0] if origin is None else origin, resolution)


@tool(name="mapping.grid_map_query",
      summary="Cell index, value and occupied flag of a grid at 2D positions.",
      tags=_TAGS)
def grid_map_query(
    grid: list[list[float]],
    origin: list[float],
    resolution: float,
    points: list[list[float]],
    occupied_value: float = 1.0,
    index_bounds: str = "strict",
) -> GridMapQuery:
    """Look a grid up at positions (PythonRobotics ``get_xy_index_from_xy_pos``,
    ``get_value_from_xy_index`` and ``check_occupied_from_xy_index``).

    Args:
        grid: Grid indexed ``[ix][iy]``.
        origin: ``[x, y]`` centre of cell ``(0, 0)`` [m].
        resolution: Cell size [m].
        points: ``[[x, y], ...]`` positions [m].
        occupied_value: A cell is occupied when its value is ``>=`` this.
        index_bounds: ``"strict"``: points outside the grid have no value.
            ``"upstream"`` reproduces PythonRobotics, where a point up to one
            cell beyond the upper x edge reads the first cell of the next row.
    """
    indices, values, occupied, inside = _grid_map_lib.query(
        grid, origin, resolution, points, occupied_value, index_bounds)
    return {"indices": indices, "inside": inside, "values": values, "occupied": occupied}
