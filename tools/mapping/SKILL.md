---
name: mapping
description: Build maps and extract structure from 2D/3D point observations,
  ported from PythonRobotics — Gaussian, ray-casting and lidar occupancy
  grids, Euclidean distance fields, NDT maps, k-means clustering, circle and
  rectangle (L-shape) fitting, RANSAC plane normals and point-cloud
  downsampling. Use when lidar hits, depth points or obstacle samples must
  become a grid map, a distance field, object shapes or a smaller cloud.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: mapping, tags: [mapping, occupancy-grid, lidar, point-cloud, clustering, cpu]}
gap:
  requires: {}
  tools:
    - mapping.gaussian_grid_map: Gaussian occupancy-likelihood grid around 2D obstacle points.
    - mapping.ray_casting_grid_map: Polar ray-casting occupancy grid (occupied / unknown-behind / free) from 2D hits.
    - mapping.lidar_to_grid_map: Occupancy grid from one 2D lidar scan by Bresenham ray tracing or flood fill.
    - mapping.distance_map: Unsigned and signed Euclidean distance fields of a 2D occupancy grid.
    - mapping.kmeans_clustering: Cluster 2D/3D points into k groups with k-means.
    - mapping.circle_fitting: Least-squares circle (centre, radius) through 2D points.
    - mapping.rectangle_fitting: Cluster 2D range points and fit an oriented rectangle (L-shape) to each cluster.
    - mapping.ndt_map: Normal-distributions-transform map — per-cell mean and covariance of 2D points.
    - mapping.normal_vector_estimation: Plane normal of 3D points by RANSAC (or of a single triangle).
    - mapping.point_cloud_sampling: Downsample a 2D/3D point cloud by voxel grid, farthest-point or Poisson-disk sampling.
---

# mapping

Mapping algorithms from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`Mapping/gaussian_grid_map`, `ray_casting_grid_map`, `lidar_to_grid_map`,
`DistanceMap`, `kmeans_clustering`, `circle_fitting`, `rectangle_fitting`,
`ndt_map`, `normal_vector_estimation`, `point_cloud_sampling`), repackaged
as stateless typed tools. Pure numpy/scipy — no GPU, no weights, no
environment variables.

```bash
uv sync --extra mapping
```

Every tool takes a point list and returns plain lists. The grid tools share
one result shape:

```python
out = ctx.tool(
    "mapping.lidar_to_grid_map",
    points=[[x, y], ...],           # hit points, metres, scan order
    resolution=0.05,                # cell size, metres
    mode="bresenham",               # or "flood_fill"
    sensor_origin=[0.0, 0.0],
)
# {"grid": [[0.5, 0.0, 1.0, ...], ...],   # grid[ix][iy]
#  "origin": [-3.0, -2.0], "resolution": 0.05, "shape": [120, 80]}

dist = ctx.tool(
    "mapping.distance_map",
    grid=[[v == 1.0 for v in col] for col in out["grid"]],
    resolution=out["resolution"],
)
# {"edt": [[...]], "sdf": [[...]], "resolution": 0.05, "shape": [120, 80]}
```

## When to use

- Turning range hits into an occupancy grid: `lidar_to_grid_map` for one
  real scan (free / occupied / unknown), `ray_casting_grid_map` for a coarse
  "what is hidden behind each hit" map, `gaussian_grid_map` for a smooth
  obstacle-likelihood (cost) map.
- `distance_map` for clearance queries and costmaps: `edt` is the distance
  to the nearest obstacle, `sdf` is also negative inside obstacles.
- `ndt_map` to summarise a scan as per-cell Gaussians (for NDT matching or
  compact storage).
- Finding objects in a scan: `kmeans_clustering` when the number of objects
  is known, `rectangle_fitting` for vehicles/boxes (it clusters by itself),
  `circle_fitting` for poles, legs and round obstacles.
- `normal_vector_estimation` for the dominant plane (table, floor, wall) of
  a 3D cloud; `point_cloud_sampling` to thin a cloud before any of the above.

## When NOT to use

- Planning on the result — feed the grid or points to a planner bundle such
  as `grid-planning`.
- Fusing many scans over time into one map with pose uncertainty: these
  tools build a map from a single batch of points. Use a `slam` bundle, or
  transform the scans to one frame and concatenate them first.
- Dense 3D reconstruction, meshes or learned perception; the grids here are
  2D and the 3D tools handle thousands of points, not millions.
- Per-point surface normals: `normal_vector_estimation` returns one plane.

## Gotchas

- **One grid convention.** `grid` is a nested list indexed `grid[ix][iy]`
  (x first, *not* image row/column order), with `shape == [nx, ny]`. The
  centre of cell `(ix, iy)` is `origin + [ix, iy] * resolution`, so the cell
  of a point is `round((p - origin) / resolution)`. `ndt_map` cells follow
  the same rule (`center == origin + index * resolution`).
- **Cell values.** `gaussian_grid_map`: likelihood in `(0, 0.5]`, 0.5 on a
  point. `ray_casting_grid_map`: `1.0` hit, `0.5` unknown (behind a hit),
  `0.0` free. `lidar_to_grid_map`: `1.0` occupied, `0.0` free, `0.5`
  unknown — its *default* is unknown, the opposite of the ray-casting map.
- **Grid extent is upstream's.** The bounding box of the points is padded by
  `extend_area / 2` on each side and rounded to whole metres; the cells on
  the maximum border are not part of the grid. Small scenes with a small
  `extend_area` can therefore lose up to half a metre; a grid with no cells
  raises `ValueError`.
- Grids are returned in full: `lidar_to_grid_map` at the default
  `resolution=0.02` gives 2500 cells per square metre. Use a coarser resolution
  for large scenes.
- `lidar_to_grid_map` takes `points` **or** `angles` + `distances`. Angles
  are counter-clockwise from +x (`x = d·cos`, `y = d·sin`); upstream's demo
  swaps sin/cos for its CSV file. Remove no-return beams (inf/NaN) first.
  Each hit also occupies the three neighbouring cells towards +x/+y.
  `"flood_fill"` needs hits in scan order forming a closed outline around
  the sensor, otherwise the fill leaks to the whole grid.
- `distance_map` treats `1`/`True` as obstacle and returns arrays indexed
  like its input. With no obstacle at all `edt` is the sentinel `1e10`
  everywhere (and `sdf` is `-1e10` when everything is an obstacle); other
  values than 0/1 raise `ValueError` — threshold probabilities first.
- `kmeans_clustering` depends on its random initial labels: pass `seed`,
  and try several seeds when clusters are close. `cost` is a sum of
  distances, not squared distances; a cluster may end up empty (its centre
  is then stale). `converged: False` after `max_iter` is a clean exit.
- `circle_fitting` returns `found: False` for collinear points; fewer than
  3 points raise `ValueError`. `error` is the *signed* residual sum, so it
  is near zero even for noisy fits — it is not an RMS.
- `rectangle_fitting` expects points in the sensor frame and returns the
  tightest box around what was *seen*, which is smaller than the object when
  only one side is visible. `yaw` is in `[0, pi/2)`: a rectangle has no
  unique heading. Tune `r0` if objects merge or split.
- `normal_vector_estimation` returns a normal of arbitrary sign; flip it
  towards the sensor if needed. Without a dominant plane the result is
  `found: False`.
- `point_cloud_sampling`: `"voxel"` returns voxel means (new points, no
  `indices`); `"poisson_disk"` may return fewer than `n_points`
  (`complete: False`); `"farthest"` raises `ValueError` if `n_points`
  exceeds the cloud size.
- Empty point lists, wrong dimensionality, NaNs and non-positive
  resolutions raise `ValueError`.
