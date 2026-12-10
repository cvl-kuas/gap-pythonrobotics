"""Unit tests for the mapping tool bundle (CPU-only).

Every ``UPSTREAM_*`` constant was measured by running the original
PythonRobotics code (``Mapping/*``) on the scene defined next to it.
"""

import math

import numpy as np
import pytest

GRID_TOOLS = [
    "mapping.gaussian_grid_map",
    "mapping.ray_casting_grid_map",
    "mapping.lidar_to_grid_map",
]
ALL_TOOLS = GRID_TOOLS + [
    "mapping.distance_map",
    "mapping.kmeans_clustering",
    "mapping.circle_fitting",
    "mapping.rectangle_fitting",
    "mapping.ndt_map",
    "mapping.normal_vector_estimation",
    "mapping.point_cloud_sampling",
]


# ---------------------------------------------------------------- scenes ----

GRID_POINTS = [[-2.0, 3.0], [1.0, -4.0], [4.5, 2.0], [0.0, 0.5]]


def _room_scan(n=72, half_x=2.2, half_y=1.4):
    """Hits of n beams (ccw from +x) on the walls of a room centred on the sensor."""
    pts = []
    for k in range(n):
        a = 2.0 * math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        d = min(half_x / abs(c) if abs(c) > 1e-12 else math.inf,
                half_y / abs(s) if abs(s) > 1e-12 else math.inf)
        pts.append([d * c, d * s])
    return pts


#: The obstacle map of PythonRobotics' distance_map.py demo.
DEMO_OBSTACLES = [
    [1, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
]


def _blobs():
    """Three 10-point blobs around (0, 0), (8, 8) and (0, 8)."""
    return [[cx + 1.2 * math.cos(2.4 * k), cy + 1.2 * math.sin(1.7 * k + 0.3)]
            for cx, cy in ((0.0, 0.0), (8.0, 8.0), (0.0, 8.0)) for k in range(10)]


def _arc_points():
    """A 120 deg arc of the circle centre (2, -3), radius 1.5, with a 2 cm radial ripple."""
    pts = []
    for k in range(25):
        a = math.radians(200.0 + 5.0 * k)
        r = 1.5 + 0.02 * math.sin(7.0 * k)
        pts.append([2.0 + r * math.cos(a), -3.0 + r * math.sin(a)])
    return pts


def _l_shapes():
    """Two visible L-shapes: a 4x2 box at (10, 5) yawed 30 deg, a 3x1.5 box at (-8, 12) yawed -20 deg."""
    pts = []
    for cx, cy, yaw, length, width in ((10.0, 5.0, math.radians(30.0), 4.0, 2.0),
                                       (-8.0, 12.0, math.radians(-20.0), 3.0, 1.5)):
        c, s = math.cos(yaw), math.sin(yaw)
        local = [(-length / 2 + length * k / 12, -width / 2) for k in range(13)]
        local += [(-length / 2, -width / 2 + width * k / 6) for k in range(1, 7)]
        for k, (lx, ly) in enumerate(local):
            lx += 0.03 * math.sin(5.0 * k)
            ly += 0.03 * math.cos(3.0 * k)
            pts.append([cx + c * lx - s * ly, cy + s * lx + c * ly])
    return pts


def _corridor():
    """The corridor of PythonRobotics' ndt_map.py demo, with a ripple instead of noise."""
    pts = [[-20.0, float(y)] for y in range(-50, 50)]
    pts += [[20.0, float(y)] for y in range(-50, 0)]
    pts += [[float(x), 0.0] for x in range(20, 50)]
    pts += [[float(x), x / 2.0 + 10.0] for x in range(20, 50)]
    pts += [[20.0, float(y)] for y in range(20, 50)]
    return [[x + 0.5 + 0.5 * math.sin(1.3 * k), y + 0.5 + 0.5 * math.cos(0.7 * k)]
            for k, (x, y) in enumerate(pts)]


def _plane_cloud(n=100):
    """Points within 5 cm of the plane y + z = 0 (normal [0, 1, 1] / sqrt 2)."""
    pts = []
    for k in range(n):
        u = 3.0 * math.sin(1.1 * k)
        v = 3.0 * math.cos(0.7 * k + 0.4)
        w = 0.05 * math.sin(2.9 * k)
        pts.append([u, (v + w) / math.sqrt(2.0), (-v + w) / math.sqrt(2.0)])
    return pts


def _cloud(n=300):
    return [[10.0 * math.sin(1.3 * k), 2.0 * math.cos(2.1 * k), 10.0 * math.sin(0.37 * k + 1.0)]
            for k in range(n)]


def _cell_centre(out, ix, iy):
    return [out["origin"][0] + ix * out["resolution"], out["origin"][1] + iy * out["resolution"]]


def _cell_of(out, p):
    return (round((p[0] - out["origin"][0]) / out["resolution"]),
            round((p[1] - out["origin"][1]) / out["resolution"]))


def _counts(out):
    grid = np.array(out["grid"])
    return [int((grid == v).sum()) for v in (0.0, 0.5, 1.0)]


# ----------------------------------------------------------- registration ----

@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert set(desc.tags) == {"mapping", "cpu"}
    first = "grid" if name == "mapping.distance_map" else "points"
    assert first in desc.schema.inputs
    assert desc.schema.outputs


@pytest.mark.parametrize("name", GRID_TOOLS)
def test_grid_tools_share_one_result_shape(tool_registry, name):
    assert {"grid", "origin", "resolution", "shape"} <= set(tool_registry.get(name).schema.outputs)
    out = tool_registry.invoke(name, None, points=GRID_POINTS, resolution=0.5)
    grid = np.array(out["grid"])
    assert list(grid.shape) == out["shape"] and out["resolution"] == 0.5
    # The grid covers every point, and [ix][iy] is x-first.
    for p in GRID_POINTS:
        ix, iy = _cell_of(out, p)
        assert 0 <= ix < out["shape"][0] and 0 <= iy < out["shape"][1]
        assert math.dist(_cell_centre(out, ix, iy), p) <= 0.5 * math.sqrt(0.5) + 1e-9


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_empty_and_malformed_points_raise(tool_registry, name):
    key = "grid" if name == "mapping.distance_map" else "points"
    extra = {"n_clusters": 2} if name == "mapping.kmeans_clustering" else {}
    with pytest.raises(ValueError):
        tool_registry.invoke(name, None, **{key: []}, **extra)
    with pytest.raises(ValueError):  # a flat list is not a point list / grid
        tool_registry.invoke(name, None, **{key: [1.0, 2.0, 3.0]}, **extra)
    if key == "points":
        with pytest.raises(ValueError):  # no tool accepts 4D points
            tool_registry.invoke(name, None, points=[[0.0, 1.0, 2.0, 3.0]] * 5, **extra)
        with pytest.raises(ValueError):
            tool_registry.invoke(name, None, points=[[0.0, math.nan]] * 5, **extra)


# ------------------------------------------------------ gaussian grid map ----

#: generate_gaussian_grid_map(GRID_POINTS, xyreso=0.5, std=5.0): shape, origin, cells, sum.
UPSTREAM_GAUSS_SHAPE = [34, 34]
UPSTREAM_GAUSS_ORIGIN = [-7.0, -9.0]
UPSTREAM_GAUSS_CELLS = {
    (0, 0): 0.029593869442680054, (10, 16): 0.3085375387259869, (14, 11): 0.4115316368790607,
    (30, 5): 0.06855933551997695, (32, 27): 0.1516075924765885,
}
UPSTREAM_GAUSS_SUM = 259.7051533054347


def test_gaussian_grid_map_matches_upstream(tool_registry):
    out = tool_registry.invoke("mapping.gaussian_grid_map", None, points=GRID_POINTS,
                               resolution=0.5, std=5.0)
    assert out["shape"] == UPSTREAM_GAUSS_SHAPE and out["origin"] == UPSTREAM_GAUSS_ORIGIN
    for (ix, iy), value in UPSTREAM_GAUSS_CELLS.items():
        assert out["grid"][ix][iy] == pytest.approx(value, abs=1e-12)
    assert np.sum(out["grid"]) == pytest.approx(UPSTREAM_GAUSS_SUM, abs=1e-9)


def test_gaussian_grid_map_peaks_at_points(tool_registry):
    out = tool_registry.invoke("mapping.gaussian_grid_map", None, points=GRID_POINTS,
                               resolution=0.5, std=2.0)
    grid = np.array(out["grid"])
    assert grid.max() == pytest.approx(0.5) and grid.min() > 0.0
    for p in GRID_POINTS:  # every point sits on a cell centre here
        assert grid[_cell_of(out, p)] == pytest.approx(0.5)
    # The value only depends on the distance to the nearest point, and decays.
    ix, iy = _cell_of(out, [-2.0, 3.0])
    assert grid[ix - 2, iy] == pytest.approx(grid[ix, iy + 2])
    assert grid[ix, iy] > grid[ix - 2, iy] > grid[ix - 4, iy]
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.gaussian_grid_map", None, points=GRID_POINTS, std=0.0)
    with pytest.raises(ValueError):  # a single point with no padding has no cells
        tool_registry.invoke("mapping.gaussian_grid_map", None, points=[[1.0, 1.0]],
                             extend_area=0.0)


# --------------------------------------------------- ray casting grid map ----

#: generate_ray_casting_grid_map(GRID_POINTS, xyreso=0.25, yawreso=10 deg).
UPSTREAM_RAY_SHAPE = [68, 68]
UPSTREAM_RAY_COUNTS = [4175, 445, 4]  # cells equal to 0.0 / 0.5 / 1.0
UPSTREAM_RAY_HITS = [[20, 48], [28, 38], [32, 20], [46, 44]]
UPSTREAM_RAY_CELLS = {(0, 67): 0.0, (4, 60): 0.0, (60, 44): 0.0, (36, 0): 0.5,
                      (28, 36): 0.0, (30, 20): 0.0, (66, 50): 0.5}


def test_ray_casting_grid_map_matches_upstream(tool_registry):
    out = tool_registry.invoke("mapping.ray_casting_grid_map", None, points=GRID_POINTS,
                               resolution=0.25, angle_resolution=math.radians(10.0))
    assert out["shape"] == UPSTREAM_RAY_SHAPE and out["origin"] == [-7.0, -9.0]
    assert _counts(out) == UPSTREAM_RAY_COUNTS
    assert np.argwhere(np.array(out["grid"]) == 1.0).tolist() == UPSTREAM_RAY_HITS
    for (ix, iy), value in UPSTREAM_RAY_CELLS.items():
        assert out["grid"][ix][iy] == value


def test_ray_casting_shadow_is_behind_the_hit(tool_registry):
    sensor = [3.0, -2.0]
    hit = [5.0, -2.0]  # 2 m along +x from the sensor
    out = tool_registry.invoke("mapping.ray_casting_grid_map", None, points=[hit],
                               resolution=0.25, sensor_origin=sensor)
    grid = np.array(out["grid"])
    assert grid[_cell_of(out, hit)] == 1.0
    assert grid[_cell_of(out, [4.0, -1.9])] == 0.0  # between sensor and hit: free
    assert grid[_cell_of(out, [7.0, -1.9])] == 0.5  # behind the hit: unknown
    assert grid[_cell_of(out, [1.0, -2.0])] == 0.0  # opposite side: free
    for ix, iy in np.argwhere(grid == 0.5):  # all unknown cells are farther than the hit
        assert math.dist(_cell_centre(out, ix, iy), sensor) > 2.0
    # Moving the whole scene with the sensor gives the same map (integer shift).
    ref = tool_registry.invoke("mapping.ray_casting_grid_map", None, points=[[2.0, 0.0]],
                               resolution=0.25)
    assert ref["grid"] == out["grid"]
    assert out["origin"] == [ref["origin"][0] + 3.0, ref["origin"][1] - 2.0]
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.ray_casting_grid_map", None, points=[hit],
                             angle_resolution=0.0)


# ------------------------------------------------------ lidar to grid map ----

#: generate_ray_casting_grid_map(_room_scan(), 0.1, breshen=True) and, with the first
#: hit repeated at the end to close the outline, breshen=False (flood fill).
UPSTREAM_LIDAR_SHAPE = [60, 40]
UPSTREAM_LIDAR_BRESENHAM_COUNTS = [844, 1305, 251]  # cells equal to 0.0 / 0.5 / 1.0
UPSTREAM_LIDAR_FLOOD_COUNTS = [1110, 1034, 256]
UPSTREAM_LIDAR_BRESENHAM_CELLS = {(30, 20): 0.0, (0, 0): 0.5, (52, 20): 1.0, (30, 34): 1.0,
                                  (10, 10): 0.5, (53, 21): 1.0, (57, 20): 0.5}
UPSTREAM_LIDAR_FLOOD_CELLS = {(30, 20): 0.0, (0, 0): 0.5, (52, 20): 1.0, (30, 34): 1.0,
                              (10, 10): 0.0, (53, 21): 1.0, (57, 20): 0.5}


def test_lidar_to_grid_map_matches_upstream(tool_registry):
    scan = _room_scan()
    out = tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan, resolution=0.1)
    assert out["shape"] == UPSTREAM_LIDAR_SHAPE and out["origin"] == [-3.0, -2.0]
    assert _counts(out) == UPSTREAM_LIDAR_BRESENHAM_COUNTS
    for (ix, iy), value in UPSTREAM_LIDAR_BRESENHAM_CELLS.items():
        assert out["grid"][ix][iy] == value

    out = tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan + scan[:1],
                               resolution=0.1, mode="flood_fill")
    assert _counts(out) == UPSTREAM_LIDAR_FLOOD_COUNTS
    for (ix, iy), value in UPSTREAM_LIDAR_FLOOD_CELLS.items():
        assert out["grid"][ix][iy] == value


@pytest.mark.parametrize("mode", ["bresenham", "flood_fill"])
def test_lidar_room_is_free_inside_unknown_outside(tool_registry, mode):
    scan = _room_scan()
    out = tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan + scan[:1],
                               resolution=0.1, mode=mode)
    grid = np.array(out["grid"])
    assert set(np.unique(grid)) == {0.0, 0.5, 1.0}
    assert grid[_cell_of(out, [0.3, 0.2])] == 0.0  # next to the sensor
    assert grid[_cell_of(out, [2.2, 0.0])] == 1.0  # the wall straight ahead
    for ix, iy in np.argwhere(grid == 0.0):  # nothing outside the room is ever freed
        x, y = _cell_centre(out, ix, iy)
        assert abs(x) <= 2.2 + 0.05 + 1e-9 and abs(y) <= 1.4 + 0.05 + 1e-9
    assert grid[_cell_of(out, [-2.8, -1.8])] == 0.5  # outside the walls: unknown
    if mode == "flood_fill":  # the fill frees the whole interior
        assert grid[_cell_of(out, [-1.5, 1.0])] == 0.0 and grid[_cell_of(out, [1.9, -1.2])] == 0.0


def test_lidar_polar_input_and_sensor_origin(tool_registry):
    n = 72
    angles = [2.0 * math.pi * k / n for k in range(n)]
    scan = _room_scan(n)
    distances = [math.hypot(x, y) for x, y in scan]
    from_points = tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan,
                                       resolution=0.1)
    from_polar = tool_registry.invoke("mapping.lidar_to_grid_map", None, angles=angles,
                                      distances=distances, resolution=0.1)
    assert from_polar == from_points
    moved = tool_registry.invoke("mapping.lidar_to_grid_map", None, angles=angles,
                                 distances=distances, resolution=0.1, sensor_origin=[4.0, -1.0])
    assert moved["grid"] == from_points["grid"] and moved["origin"] == [1.0, -3.0]


def test_lidar_hits_on_the_grid_border_do_not_crash(tool_registry):
    # Walls at exactly x = +-2 put hits on the excluded maximum border, where
    # upstream raises IndexError; the port drops the out-of-grid writes.
    out = tool_registry.invoke("mapping.lidar_to_grid_map", None,
                               points=_room_scan(half_x=2.0, half_y=1.5), resolution=0.1)
    grid = np.array(out["grid"])
    assert out["shape"] == [40, 40] and grid[_cell_of(out, [0.3, 0.2])] == 0.0
    assert (grid == 1.0).any()
    # A sensor outside the bounding box of the hits is still inside the grid.
    out = tool_registry.invoke("mapping.lidar_to_grid_map", None,
                               points=[[5.0, 5.0], [5.0, 6.0]], resolution=0.25)
    ix, iy = _cell_of(out, [0.0, 0.0])
    assert 0 <= ix < out["shape"][0] and 0 <= iy < out["shape"][1]
    assert out["grid"][ix][iy] == 0.0


def test_lidar_invalid_arguments_raise(tool_registry):
    scan = _room_scan()
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None)
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan, angles=[0.0],
                             distances=[1.0])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None, angles=[0.0, 1.0])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None, angles=[0.0, 1.0],
                             distances=[1.0])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None, angles=[0.0, 1.0],
                             distances=[1.0, math.inf])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan, mode="raycast")
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.lidar_to_grid_map", None, points=scan, resolution=0.0)


# ------------------------------------------------------------ distance map ----

#: compute_udf_scipy(DEMO_OBSTACLES) ** 2 (squared distances are integers), and
#: compute_sdf_scipy(DEMO_OBSTACLES) at a few cells plus its sum.
UPSTREAM_UDF_SQUARED = [
    [0, 1, 1, 1, 2], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [2, 1, 0, 0, 1], [4, 1, 0, 1, 2],
    [5, 2, 1, 2, 5], [8, 5, 4, 5, 8], [5, 2, 1, 2, 5], [4, 1, 0, 1, 4], [5, 2, 1, 2, 5],
    [8, 5, 4, 5, 8],
]
UPSTREAM_SDF_CELLS = {(0, 0): -1.0, (2, 2): -1.4142135623730951, (1, 2): -1.0,
                      (6, 0): 2.8284271247461903, (10, 4): 2.8284271247461903, (3, 3): -1.0}
UPSTREAM_SDF_SUM = 60.98809677296742


def test_distance_map_matches_upstream(tool_registry):
    out = tool_registry.invoke("mapping.distance_map", None, grid=DEMO_OBSTACLES)
    assert out["shape"] == [11, 5] and out["resolution"] == 1.0
    assert np.array(out["edt"]) ** 2 == pytest.approx(np.array(UPSTREAM_UDF_SQUARED), abs=1e-12)
    for (i, j), value in UPSTREAM_SDF_CELLS.items():
        assert out["sdf"][i][j] == pytest.approx(value, abs=1e-12)
    assert np.sum(out["sdf"]) == pytest.approx(UPSTREAM_SDF_SUM, abs=1e-9)


def test_distance_map_is_the_exact_euclidean_transform(tool_registry):
    rng = np.random.default_rng(5)
    occ = rng.random((14, 9)) < 0.15
    out = tool_registry.invoke("mapping.distance_map", None, grid=occ.tolist(), resolution=0.25)
    edt, sdf = np.array(out["edt"]), np.array(out["sdf"])
    obstacles, free = np.argwhere(occ), np.argwhere(~occ)
    for i in range(occ.shape[0]):
        for j in range(occ.shape[1]):
            to_obstacle = 0.25 * np.sqrt(((obstacles - [i, j]) ** 2).sum(axis=1).min())
            to_free = 0.25 * np.sqrt(((free - [i, j]) ** 2).sum(axis=1).min())
            assert edt[i, j] == pytest.approx(to_obstacle)
            assert sdf[i, j] == pytest.approx(to_obstacle - to_free)
    assert (edt[occ] == 0).all() and (sdf[occ] < 0).all() and (sdf[~occ] > 0).all()
    # Booleans and 0/1 are the same map.
    assert out == tool_registry.invoke("mapping.distance_map", None,
                                       grid=occ.astype(int).tolist(), resolution=0.25)


def test_distance_map_degenerate_maps_and_bad_input(tool_registry):
    empty = tool_registry.invoke("mapping.distance_map", None, grid=[[0, 0, 0], [0, 0, 0]])
    assert np.all(np.array(empty["edt"]) == 1e10) and np.all(np.array(empty["sdf"]) == 1e10)
    full = tool_registry.invoke("mapping.distance_map", None, grid=[[1, 1, 1], [1, 1, 1]])
    assert np.all(np.array(full["edt"]) == 0.0) and np.all(np.array(full["sdf"]) == -1e10)
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.distance_map", None, grid=[[0, 2, 0], [0, -1, 0]])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.distance_map", None, grid=[[0, 0.5], [1, 0]])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.distance_map", None, grid=DEMO_OBSTACLES, resolution=0.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.distance_map", None, grid=[[0, 1], [1]])


# ------------------------------------------------------------------ k-means ----

#: kmeans_clustering(_blobs(), nc=3) started from the initial labels
#: default_rng(seed).integers(0, 3, 30): final labels of the three blobs and centres.
UPSTREAM_KMEANS_BLOB_LABELS = {0: [0, 1, 2], 1: [2, 1, 0]}
UPSTREAM_KMEANS_CENTERS = {
    0: [[0.013425037623174641, 0.12695272194313212], [8.013425037623175, 8.126952721943132],
        [0.013425037623174641, 8.126952721943132]],
    1: [[0.013425037623174641, 8.126952721943132], [8.013425037623175, 8.126952721943132],
        [0.013425037623174641, 0.12695272194313212]],
}


@pytest.mark.parametrize("seed", [0, 1])
def test_kmeans_matches_upstream(tool_registry, seed):
    out = tool_registry.invoke("mapping.kmeans_clustering", None, points=_blobs(),
                               n_clusters=3, seed=seed)
    expected = [label for label in UPSTREAM_KMEANS_BLOB_LABELS[seed] for _ in range(10)]
    assert out["labels"] == expected
    assert np.array(out["centers"]) == pytest.approx(np.array(UPSTREAM_KMEANS_CENTERS[seed]))
    assert out["converged"] and 1 <= out["iterations"] <= 10


def test_kmeans_properties(tool_registry):
    pts = _blobs()
    out = tool_registry.invoke("mapping.kmeans_clustering", None, points=pts, n_clusters=3,
                               seed=0)
    centers = np.array(out["centers"])
    # Every point is labelled with its nearest centre, and the cost is the sum of distances.
    dist = np.linalg.norm(np.array(pts)[:, None, :] - centers[None, :, :], axis=2)
    assert out["labels"] == dist.argmin(axis=1).tolist()
    assert out["cost"] == pytest.approx(dist.min(axis=1).sum())
    assert out == tool_registry.invoke("mapping.kmeans_clustering", None, points=pts,
                                       n_clusters=3, seed=0)
    # 3D points work too.
    pts3 = [[x, y, 5.0 * (k // 10)] for k, (x, y) in enumerate(pts)]
    out3 = tool_registry.invoke("mapping.kmeans_clustering", None, points=pts3, n_clusters=3,
                                seed=0)
    assert len(out3["centers"][0]) == 3 and len(set(out3["labels"])) == 3


def test_kmeans_iteration_limit_is_clean_exit_and_bad_k_raises(tool_registry):
    out = tool_registry.invoke("mapping.kmeans_clustering", None, points=_blobs(),
                               n_clusters=3, max_iter=1, seed=0)
    assert out["converged"] is False and out["iterations"] == 1 and len(out["labels"]) == 30
    for bad in (0, 31):
        with pytest.raises(ValueError):
            tool_registry.invoke("mapping.kmeans_clustering", None, points=_blobs(),
                                 n_clusters=bad)


# ------------------------------------------------------------ circle fitting ----

#: circle_fitting(_arc_points()) -> (cx, cy, r, error).
UPSTREAM_CIRCLE = (1.9959307012684557, -2.9995278467491953, 1.5006209540631832,
                   -0.0016114852543525071)


def test_circle_fitting_matches_upstream(tool_registry):
    out = tool_registry.invoke("mapping.circle_fitting", None, points=_arc_points())
    assert out["found"] and out["reason"] == "ok"
    assert out["center"] == pytest.approx(list(UPSTREAM_CIRCLE[:2]), abs=1e-9)
    assert out["radius"] == pytest.approx(UPSTREAM_CIRCLE[2], abs=1e-9)
    assert out["error"] == pytest.approx(UPSTREAM_CIRCLE[3], abs=1e-9)
    # ... which is the circle the arc was sampled from, up to the ripple.
    assert math.dist(out["center"], [2.0, -3.0]) < 0.02 and abs(out["radius"] - 1.5) < 0.02


def test_circle_fitting_exact_and_degenerate(tool_registry):
    exact = [[-1.0 + 2.5 * math.cos(a), 4.0 + 2.5 * math.sin(a)] for a in (0.1, 1.3, 2.9, 4.4)]
    out = tool_registry.invoke("mapping.circle_fitting", None, points=exact)
    assert out["center"] == pytest.approx([-1.0, 4.0]) and out["radius"] == pytest.approx(2.5)
    assert out["error"] == pytest.approx(0.0, abs=1e-9)
    line = tool_registry.invoke("mapping.circle_fitting", None,
                                points=[[float(k), 2.0 * k + 1.0] for k in range(6)])
    assert line == {"found": False, "center": [], "radius": 0.0, "error": 0.0,
                    "reason": line["reason"]}
    assert "collinear" in line["reason"]
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.circle_fitting", None, points=[[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.circle_fitting", None, points=[[0.0, 0.0, 0.0]] * 4)


# --------------------------------------------------------- rectangle fitting ----

#: LShapeFitting().fitting(_l_shapes()) per criteria: corners of the two rectangles
#: (cluster of points 0-18, then 19-37) and the search angle in degrees.
UPSTREAM_RECTANGLES = {
    "area": (
        ([[7.926388342, 3.102156593], [12.345966738, 3.411203621],
          [12.22319395, 5.16693628], [7.803615555, 4.857889252]], 4.0),
        ([[-7.778133747, 9.892078003], [-6.835350492, 10.80251321],
          [-9.136330582, 13.185247845], [-10.079113837, 12.274812638]], 44.0),
    ),
    "closeness": (
        ([[8.756977095, 3.093345507], [12.238981483, 5.103681677],
          [11.236571243, 6.839907143], [7.754566855, 4.829570972]], 30.0),
        ([[-6.85688201, 10.781720465], [-6.358611696, 12.22880253],
          [-9.198030486, 13.206492825], [-9.6963008, 11.75941076]], 71.0),
    ),
    "variance": (
        ([[8.756977095, 3.093345507], [12.238981483, 5.103681677],
          [11.236571243, 6.839907143], [7.754566855, 4.829570972]], 30.0),
        ([[-6.85688201, 10.781720465], [-6.358611696, 12.22880253],
          [-9.198030486, 13.206492825], [-9.6963008, 11.75941076]], 71.0),
    ),
}


@pytest.mark.parametrize("criteria", ["area", "closeness", "variance"])
def test_rectangle_fitting_matches_upstream(tool_registry, criteria):
    out = tool_registry.invoke("mapping.rectangle_fitting", None, points=_l_shapes(),
                               criteria=criteria)
    assert out["n_clusters"] == 2 and len(out["rectangles"]) == 2
    assert out["rectangles"][0]["indices"] == list(range(19))
    assert out["rectangles"][1]["indices"] == list(range(19, 38))
    for rect, (corners, theta_deg) in zip(out["rectangles"], UPSTREAM_RECTANGLES[criteria],
                                          strict=True):
        assert np.array(rect["corners"]) == pytest.approx(np.array(corners), abs=1e-8)
        assert math.degrees(rect["yaw"]) == pytest.approx(theta_deg, abs=1e-6)


@pytest.mark.parametrize("criteria", ["area", "closeness", "variance"])
def test_rectangles_are_rectangles_around_their_points(tool_registry, criteria):
    pts = np.array(_l_shapes())
    out = tool_registry.invoke("mapping.rectangle_fitting", None, points=pts.tolist(),
                               criteria=criteria)
    for rect in out["rectangles"]:
        corners = np.array(rect["corners"])
        edges = np.roll(corners, -1, axis=0) - corners
        for k in range(4):  # right angles
            assert edges[k] @ edges[(k + 1) % 4] == pytest.approx(0.0, abs=1e-9)
        a, b, c = np.array(rect["a"]), np.array(rect["b"]), np.array(rect["c"])
        for k in range(4):  # corner k lies on edge lines k and k+1
            for line in (k, (k + 1) % 4):
                assert a[line] * corners[k, 0] + b[line] * corners[k, 1] == pytest.approx(c[line])
        # Every cluster point is inside (lines 0/1 are the minima, 2/3 the maxima).
        members = pts[rect["indices"]]
        proj = members @ np.array([a, b])
        assert (proj[:, :2] >= c[:2] - 1e-9).all() and (proj[:, 2:] <= c[2:] + 1e-9).all()
        assert 0.0 <= rect["yaw"] < math.pi / 2.0
    if criteria != "area":  # the L-shape criteria recover the true box orientations
        assert math.degrees(out["rectangles"][0]["yaw"]) == pytest.approx(30.0, abs=1.0)
        assert math.degrees(out["rectangles"][1]["yaw"]) == pytest.approx(70.0, abs=1.5)
        sides = sorted(np.linalg.norm(np.diff(np.array(out["rectangles"][0]["corners"]),
                                              axis=0), axis=1)[:2])
        assert sides == pytest.approx([2.0, 4.0], abs=0.1)


def test_rectangle_clustering_radius_and_bad_arguments(tool_registry):
    pts = _l_shapes()
    merged = tool_registry.invoke("mapping.rectangle_fitting", None, points=pts, r0=50.0)
    assert merged["n_clusters"] == 1 and merged["rectangles"][0]["indices"] == list(range(38))
    split = tool_registry.invoke("mapping.rectangle_fitting", None, points=pts, r0=0.0, rd=0.0)
    assert split["n_clusters"] == 38
    assert sorted(i for r in split["rectangles"] for i in r["indices"]) == list(range(38))
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.rectangle_fitting", None, points=pts, criteria="perimeter")
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.rectangle_fitting", None, points=pts, d_theta_deg=0.0)


# ------------------------------------------------------------------ NDT map ----

#: NDTMap(_corridor(), resolution=10.0) (see _clouds.py: upstream's constructor needs
#: its two set-up lines swapped to run): grid size, lower-left corner, populated cells
#: and (n_points, centre, mean, covariance) of three of them.
UPSTREAM_NDT_SHAPE = [9, 12]
UPSTREAM_NDT_LOWER_LEFT = [-37.53866936454648, -57.303808991935846]
UPSTREAM_NDT_INDICES = [
    [1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6], [1, 7], [1, 8], [1, 9], [1, 10],
    [5, 0], [5, 1], [5, 2], [5, 3], [5, 4], [5, 5], [5, 7], [5, 8], [5, 9], [5, 10],
    [6, 5], [6, 7], [6, 8], [7, 5], [7, 8], [8, 5], [8, 9],
]
UPSTREAM_NDT_TOTAL_POINTS = 238
UPSTREAM_NDT_CELLS = {
    (1, 0): (3, [-22.53866936454648, -52.303808991935846],
             [-19.253490073793557, -48.177531778302544],
             [[0.05812253955182664, 0.11271144733352328],
              [0.11271144733352328, 0.6307389905825186]]),
    (5, 8): (10, [17.46133063545352, 27.696191008064154],
             [20.500118388457576, 27.994016735566255],
             [[0.1328330528012843, -0.4507563088255271],
              [-0.4507563088255271, 7.93955471753976]]),
    (8, 9): (5, [47.46133063545352, 37.696191008064154],
             [47.51574200887984, 34.26576810688489],
             [[3.1324930114507175, 1.0341606956961817],
              [1.0341606956961817, 0.4341989909837384]]),
}


def test_ndt_map_matches_upstream(tool_registry):
    out = tool_registry.invoke("mapping.ndt_map", None, points=_corridor(), resolution=10.0)
    assert out["shape"] == UPSTREAM_NDT_SHAPE and out["resolution"] == 10.0
    # origin is the centre of cell (0, 0): upstream's lower-left corner + half a cell.
    assert out["origin"] == pytest.approx([v + 5.0 for v in UPSTREAM_NDT_LOWER_LEFT])
    assert [c["index"] for c in out["cells"]] == UPSTREAM_NDT_INDICES
    assert sum(c["n_points"] for c in out["cells"]) == UPSTREAM_NDT_TOTAL_POINTS
    by_index = {tuple(c["index"]): c for c in out["cells"]}
    for index, (n, centre, mean, cov) in UPSTREAM_NDT_CELLS.items():
        cell = by_index[index]
        assert cell["n_points"] == n
        assert cell["center"] == pytest.approx(centre)
        assert cell["mean"] == pytest.approx(mean)
        assert np.array(cell["covariance"]) == pytest.approx(np.array(cov))


def test_ndt_cells_describe_their_points(tool_registry):
    pts = np.array(_corridor())
    out = tool_registry.invoke("mapping.ndt_map", None, points=pts.tolist(), resolution=10.0,
                               min_points=2)
    assert sum(c["n_points"] for c in out["cells"]) <= len(pts)
    for cell in out["cells"]:
        centre = np.array(out["origin"]) + np.array(cell["index"]) * out["resolution"]
        assert cell["center"] == pytest.approx(centre.tolist())
        inside = np.all(np.abs(pts - centre) <= 5.0 + 1e-9, axis=1)
        assert inside.sum() == cell["n_points"] >= 2
        assert cell["mean"] == pytest.approx(pts[inside].mean(axis=0).tolist())
        cov = np.array(cell["covariance"])
        assert cov == pytest.approx(np.cov(pts[inside].T))
        assert np.all(np.linalg.eigvalsh(cov) >= -1e-9)  # symmetric positive semi-definite
        assert 0 <= cell["index"][0] < out["shape"][0] and 0 <= cell["index"][1] < out["shape"][1]


def test_ndt_skewed_data_sparse_cells_and_bad_arguments(tool_registry):
    # The mean is far from the middle of the bounding box: upstream's mean-centred
    # grid would not contain the far point; the port grows the grid instead.
    pts = [[0.1 * k, 0.05 * (k % 7)] for k in range(60)] + [[200.0, 0.0]]
    out = tool_registry.invoke("mapping.ndt_map", None, points=pts, resolution=5.0)
    assert out["cells"] and all(c["n_points"] >= 3 for c in out["cells"])
    far = [round((200.0 - out["origin"][0]) / 5.0), round((0.0 - out["origin"][1]) / 5.0)]
    assert 0 <= far[0] < out["shape"][0] and 0 <= far[1] < out["shape"][1]
    assert far not in [c["index"] for c in out["cells"]]  # a single point is no Gaussian
    # Too few points per cell is a clean, empty result.
    sparse = tool_registry.invoke("mapping.ndt_map", None,
                                  points=[[0.0, 0.0], [50.0, 50.0]], resolution=1.0)
    assert sparse["cells"] == []
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.ndt_map", None, points=pts, resolution=0.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.ndt_map", None, points=pts, min_points=1)


# -------------------------------------------------- normal vector estimation ----

#: calc_normal_vector([0, 0, 1], [1, 1, 0], [0, 1, 0]) (upstream main1).
UPSTREAM_TRIANGLE_NORMAL = [0.0, 0.7071067811865475, 0.7071067811865475]
#: ransac_normal_vector_estimation(_plane_cloud(), inlier_dist=0.1) with its
#: np.random.choice replaced by default_rng(seed).choice: centre and normal per seed.
UPSTREAM_RANSAC_CENTER = [0.04957092647358275, 0.0232046114940684, -0.023478166378098034]
UPSTREAM_RANSAC_NORMALS = {
    0: [0.01022827093505624, -0.7126204471503373, -0.7014752175073132],
    1: [-0.008597405281687941, -0.6932698598945565, -0.7206268007673627],
    2: [-0.0010751410157683681, 0.6809527960458953, 0.7323265211837363],
}


def test_triangle_normal_matches_upstream(tool_registry):
    out = tool_registry.invoke("mapping.normal_vector_estimation", None, method="triangle",
                               points=[[0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    assert out["found"] and out["normal"] == pytest.approx(UPSTREAM_TRIANGLE_NORMAL)
    assert out["center"] == pytest.approx([1 / 3, 2 / 3, 1 / 3]) and out["iterations"] == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ransac_normal_matches_upstream(tool_registry, seed):
    pts = _plane_cloud()
    out = tool_registry.invoke("mapping.normal_vector_estimation", None, points=pts, seed=seed)
    assert out["found"] and out["reason"] == "ok"
    assert out["center"] == pytest.approx(UPSTREAM_RANSAC_CENTER)
    assert out["normal"] == pytest.approx(UPSTREAM_RANSAC_NORMALS[seed], abs=1e-9)
    # A unit vector close to the true normal, with the reported inlier share.
    normal = np.array(out["normal"])
    assert np.linalg.norm(normal) == pytest.approx(1.0)
    assert abs(normal @ np.array([0.0, 1.0, 1.0])) / math.sqrt(2.0) > math.cos(math.radians(5.0))
    dist = np.abs((np.array(pts) - out["center"]) @ normal)
    assert out["inlier_ratio"] == pytest.approx(np.mean(dist <= 0.1))
    assert out["inlier_ratio"] > 0.7 and 1 <= out["iterations"] <= 168


def test_ransac_sample_finds_the_floor_under_clutter(tool_registry):
    # Found in gap-mobile's 3D port: upstream's candidates all pass through the
    # centroid of *all* points, so clutter on one side lifts every candidate
    # off the floor and none reaches the threshold (77 % of the points are floor).
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(0, 4, 400), rng.uniform(0, 4, 400),
                             rng.normal(0, 0.01, 400)])
    box = np.column_stack([rng.uniform(3, 4, 120), rng.uniform(3, 4, 120),
                           rng.uniform(0.3, 1.0, 120)])
    pts = np.vstack([floor, box]).tolist()
    for seed in range(3):
        up = tool_registry.invoke("mapping.normal_vector_estimation", None, points=pts, seed=seed)
        assert not up["found"] and up["inlier_ratio"] < 0.5
        out = tool_registry.invoke("mapping.normal_vector_estimation", None, points=pts,
                                   seed=seed, method="ransac_sample")
        assert out["found"] and out["inlier_ratio"] > 0.7
        assert abs(out["normal"][2]) > math.cos(math.radians(5.0))  # first good triangle, no refit
        assert abs(out["center"][2]) < 0.02  # a point on the floor, not the lifted centroid
        dist = np.abs((np.array(pts) - out["center"]) @ np.array(out["normal"]))
        assert out["inlier_ratio"] == pytest.approx(np.mean(dist <= 0.1), abs=0.01)


def test_normal_estimation_clean_failures_and_bad_arguments(tool_registry):
    # A ball of points has no dominant plane.
    ball = np.random.default_rng(0).normal(size=(200, 3)).tolist()
    out = tool_registry.invoke("mapping.normal_vector_estimation", None, points=ball,
                               inlier_distance=0.05, seed=0)
    assert out["found"] is False and out["normal"] == [] and "no plane" in out["reason"]
    assert out["iterations"] == 168 and 0.0 < out["inlier_ratio"] <= 0.7
    line = tool_registry.invoke("mapping.normal_vector_estimation", None, method="triangle",
                                points=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    assert line["found"] is False and "collinear" in line["reason"]
    with pytest.raises(ValueError):  # 2D points
        tool_registry.invoke("mapping.normal_vector_estimation", None,
                             points=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.normal_vector_estimation", None, points=_plane_cloud(),
                             method="triangle")
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.normal_vector_estimation", None, points=_plane_cloud(),
                             method="pca")
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.normal_vector_estimation", None, points=_plane_cloud(),
                             inlier_ratio_threshold=1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("mapping.normal_vector_estimation", None, points=_plane_cloud()[:2])


# ------------------------------------------------------ point cloud sampling ----

#: voxel_point_sampling(_cloud(), 5.0): number of voxels, first three means, sum of all;
#: and of the cloud's x-y columns with voxel size 4.0.
UPSTREAM_VOXEL_3D = (31, [[1.8281633972264004, 1.2254104918354443, 7.884481650475277],
                          [7.800615334888611, -1.3055775545526198, 8.295078665330468],
                          [-7.999732161841992, 1.2275647970883332, 8.262558711218515]],
                     -8.260896721531102)
UPSTREAM_VOXEL_2D = (12, [[1.4485118816965254, 1.1893598040074402],
                          [9.281964648732707, -1.3443569199607974]], -2.321308546045735)
#: Indices selected by farthest_point_sampling(_cloud(), 8, seed=1234) and
#: poisson_disk_sampling(_cloud(), 8, min_distance=6.0, seed=1234).
UPSTREAM_FARTHEST_IDS = [293, 214, 238, 163, 65, 145, 273, 251]
UPSTREAM_POISSON_IDS = [293, 296, 114, 276, 31, 35, 235, 220]
#: poisson_disk_sampling(_cloud(), 500, 6.0, seed=1234) gives up after 13 points.
UPSTREAM_POISSON_SHORT = (13, [293, 296, 114, 276, 31])


def test_voxel_sampling_matches_upstream(tool_registry):
    cloud = _cloud()
    for pts, size, (n, head, total) in (
            (cloud, 5.0, UPSTREAM_VOXEL_3D),
            ([p[:2] for p in cloud], 4.0, UPSTREAM_VOXEL_2D)):
        out = tool_registry.invoke("mapping.point_cloud_sampling", None, points=pts,
                                   method="voxel", voxel_size=size)
        assert len(out["points"]) == n and out["indices"] == [] and out["complete"]
        assert np.array(out["points"][:len(head)]) == pytest.approx(np.array(head))
        assert np.sum(out["points"]) == pytest.approx(total, abs=1e-9)
        # One point per occupied voxel, each inside its voxel.
        voxels = {tuple(np.floor(np.array(p) / size)) for p in pts}
        assert {tuple(np.floor(np.array(p) / size)) for p in out["points"]} == voxels
        assert len(out["points"]) == len(voxels)


def test_farthest_and_poisson_sampling_match_upstream(tool_registry):
    cloud = _cloud()
    far = tool_registry.invoke("mapping.point_cloud_sampling", None, points=cloud,
                               method="farthest", n_points=8, seed=1234)
    assert far["indices"] == UPSTREAM_FARTHEST_IDS and far["complete"]
    assert far["points"] == [cloud[i] for i in far["indices"]]
    poisson = tool_registry.invoke("mapping.point_cloud_sampling", None, points=cloud,
                                   method="poisson_disk", n_points=8, min_distance=6.0,
                                   seed=1234)
    assert poisson["indices"] == UPSTREAM_POISSON_IDS and poisson["reason"] == "ok"
    assert poisson["points"] == [cloud[i] for i in poisson["indices"]]


def test_sampling_geometry(tool_registry):
    cloud = np.array(_cloud())
    far = tool_registry.invoke("mapping.point_cloud_sampling", None, points=cloud.tolist(),
                               method="farthest", n_points=12, seed=3)
    ids = far["indices"]
    assert len(set(ids)) == 12
    for k in range(1, 12):  # each pick maximises the distance to the picks before it
        gap = np.linalg.norm(cloud[:, None, :] - cloud[ids[:k]][None, :, :], axis=2).min(axis=1)
        assert gap[ids[k]] == pytest.approx(gap.max())
    poisson = tool_registry.invoke("mapping.point_cloud_sampling", None, points=cloud.tolist(),
                                   method="poisson_disk", n_points=10, min_distance=5.0, seed=3)
    chosen = cloud[poisson["indices"]]
    gaps = np.linalg.norm(chosen[:, None, :] - chosen[None, :, :], axis=2)
    assert (gaps[~np.eye(len(chosen), dtype=bool)] >= 5.0).all()
    # 2D clouds work for every method.
    flat = cloud[:, :2].tolist()
    out = tool_registry.invoke("mapping.point_cloud_sampling", None, points=flat,
                               method="farthest", n_points=5, seed=0)
    assert len(out["points"]) == 5 and len(out["points"][0]) == 2


def test_poisson_shortfall_is_clean_exit(tool_registry):
    out = tool_registry.invoke("mapping.point_cloud_sampling", None, points=_cloud(),
                               method="poisson_disk", n_points=500, min_distance=6.0, seed=1234)
    assert out["complete"] is False and "only 13 of 500" in out["reason"]
    assert len(out["points"]) == UPSTREAM_POISSON_SHORT[0]
    assert out["indices"][:5] == UPSTREAM_POISSON_SHORT[1]


def test_sampling_invalid_arguments_raise(tool_registry):
    cloud = _cloud()
    for kwargs in (
            {"method": "voxel"},  # voxel_size missing
            {"method": "voxel", "voxel_size": 0.0},
            {"method": "farthest"},  # n_points missing
            {"method": "farthest", "n_points": 301},
            {"method": "poisson_disk", "n_points": 5},  # min_distance missing
            {"method": "poisson_disk", "n_points": 0, "min_distance": 1.0},
            {"method": "random", "n_points": 5},
    ):
        with pytest.raises(ValueError):
            tool_registry.invoke("mapping.point_cloud_sampling", None, points=cloud, **kwargs)


# ------------------------------------------------------------ grid_map_lib ----
# Measured with upstream Mapping/grid_map_lib/grid_map_lib.py ``GridMap``.

GRID_MAP_TOOLS = [
    "mapping.grid_map_create",
    "mapping.grid_map_set_polygon",
    "mapping.grid_map_set_points",
    "mapping.grid_map_expand",
    "mapping.grid_map_query",
]

#: The polygon of upstream's ``polygon_set_demo`` (first vertex not repeated)
#: on ``GridMap(600, 290, 0.7, 60.0, 30.5)``.
DEMO_POLYGON = [[0.0, 0.0], [4.35, -4.15], [20.0, -20.0], [50.0, 0.0], [100.0, 30.0],
                [130.0, 60.0], [40.0, 80.0]]
#: Cells set to 1.0 by ``set_value_from_polygon``: {(ring closed, inside): count}.
#: "Closed" is upstream given the ring with the first vertex repeated; "open"
#: is the demo as written, where upstream ignores the closing edge.
UPSTREAM_DEMO_POLYGON_COUNTS = {
    (False, False): 160493, (False, True): 13507, (True, False): 161143, (True, True): 12857}

#: Triangle on ``GridMap(12, 10, 1.0, 0.0, 0.0)``, inside=True: cells set.
TRIANGLE = [[-4.0, -3.0], [4.5, -2.0], [0.5, 4.0]]
UPSTREAM_TRIANGLE_OPEN = [
    [2, 0], [2, 1], [3, 0], [3, 1], [4, 0], [4, 1], [5, 0], [5, 1], [6, 3], [6, 4], [6, 5],
    [6, 6], [6, 7], [6, 8], [7, 3], [7, 4], [7, 5], [7, 6], [8, 3], [8, 4], [8, 5], [9, 3]]
UPSTREAM_TRIANGLE_CLOSED = [
    [2, 2], [3, 2], [3, 3], [4, 2], [4, 3], [4, 4], [4, 5], [5, 2], [5, 3], [5, 4], [5, 5],
    [5, 6], [6, 3], [6, 4], [6, 5], [6, 6], [6, 7], [6, 8], [7, 3], [7, 4], [7, 5], [7, 6],
    [8, 3], [8, 4], [8, 5], [9, 3]]

#: ``position_set_demo``: ``GridMap(100, 120, 0.5, 10.0, -0.5)`` and the cells it sets.
DEMO_POSITIONS = [[10.1, -1.1], [10.1, -0.1], [10.1, 1.1], [11.1, 0.1], [10.1, 0.1], [9.1, 0.1]]
UPSTREAM_DEMO_POSITION_CELLS = [[48, 61], [50, 58], [50, 60], [50, 61], [50, 63], [52, 61]]

#: ``GridMap(4, 3, 1.0, 2.0, 1.5)`` (covers [0, 4] x [0, 3]): of these points
#: upstream's ``set_value_from_xy_pos`` only writes the cells below, because it
#: refuses row/column 0.
EDGE_POINTS = [[0.5, 1.5], [1.5, 0.5], [2.5, 1.5], [4.5, 0.5], [4.5, 2.5], [1.5, 3.5],
               [-0.5, 1.5], [5.5, 1.5], [3.5, 2.5]]
UPSTREAM_EDGE_CELLS = [[2, 1], [3, 2]]
#: Same map with cell (ix, iy) holding ``iy * 4 + ix``: (value, occupied at
#: threshold 6.0) upstream returns at these points. The third point is one
#: cell beyond the right edge and reads cell (0, 1).
QUERY_POINTS = [[0.5, 0.5], [3.5, 2.5], [4.5, 0.5], [4.5, 2.5], [1.5, 3.5], [-0.5, 1.5],
                [5.5, 1.5], [2.0, 1.0]]
UPSTREAM_QUERY = [(0.0, False), (11.0, True), (4.0, False), (None, True), (None, True),
                  (None, True), (None, True), (6.0, True)]

#: ``expand_grid()`` (occupied value 1.0): grids [ix][iy] before and after.
EXPAND_CENTRE = [[0.0] * 6, [0.0] * 6, [0.0] * 6, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0] * 6,
                 [0.0] * 6, [0.0] * 6]
UPSTREAM_EXPAND_CENTRE = [
    [0.0] * 6, [0.0] * 6, [0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [0.0] * 6, [0.0] * 6]
EXPAND_EDGES = [[0.0, 1.0, 0.0, 0.0], [0.0] * 4, [0.0] * 4, [0.0] * 4, [0.0, 0.0, 2.0, 0.0]]
UPSTREAM_EXPAND_EDGES = [[1.0, 1.0, 1.0, 2.0], [0.0, 1.0, 1.0, 0.0], [0.0] * 4,
                         [0.0, 2.0, 2.0, 0.0], [1.0, 2.0, 2.0, 2.0]]
EXPAND_MIXED = [[0.5, 0.0, 0.0, 0.0, 0.0], [0.0] * 5, [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0, 0.0], [0.0] * 5, [0.0] * 5]
UPSTREAM_EXPAND_MIXED = [
    [0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 3.0, 3.0, 1.0, 0.0],
    [0.0, 3.0, 1.0, 3.0, 0.0], [0.0, 0.0, 3.0, 3.0, 0.0], [0.0] * 5]


def _gm(reg, name, **kwargs):
    return reg.invoke("mapping.grid_map_" + name, None, **kwargs)


def _set_cells(out, value=1.0):
    return [[int(i), int(j)] for i, j in zip(*np.nonzero(np.array(out["grid"]) == value),
                                             strict=True)]


@pytest.mark.parametrize("name", GRID_MAP_TOOLS)
def test_grid_map_tools_registered(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary and set(desc.tags) == {"mapping", "cpu"}
    assert ("width" if name.endswith("create") else "grid") in desc.schema.inputs
    assert desc.schema.outputs


def test_grid_map_create_follows_the_bundle_convention(tool_registry):
    out = _gm(tool_registry, "create", width=4, height=3, resolution=0.5, center=[1.0, -2.0],
              init_value=0.25)
    assert out["shape"] == [4, 3] and out["resolution"] == 0.5
    assert np.array(out["grid"]).shape == (4, 3) and set(np.ravel(out["grid"])) == {0.25}
    # The map covers centre +- size/2; origin is the centre of cell (0, 0).
    assert out["origin"] == pytest.approx([1.0 - 1.0 + 0.25, -2.0 - 0.75 + 0.25])
    assert _gm(tool_registry, "create", width=2, height=2, resolution=1.0)["origin"] == [-0.5, -0.5]


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("inside", [False, True])
def test_grid_map_set_polygon_matches_upstream_demo(tool_registry, closed, inside):
    base = _gm(tool_registry, "create", width=600, height=290, resolution=0.7,
               center=[60.0, 30.5])
    out = _gm(tool_registry, "set_polygon", grid=base["grid"], origin=base["origin"],
              resolution=0.7, polygon=DEMO_POLYGON, inside=inside, close_polygon=closed)
    want = UPSTREAM_DEMO_POLYGON_COUNTS[(closed, inside)]
    assert int(np.sum(out["grid"])) == want and out["changed"] == want
    assert out["shape"] == [600, 290] and out["origin"] == base["origin"]
    if closed:  # repeating the first vertex is the same polygon
        ring = _gm(tool_registry, "set_polygon", grid=base["grid"], origin=base["origin"],
                   resolution=0.7, polygon=DEMO_POLYGON + DEMO_POLYGON[:1], inside=inside,
                   close_polygon=False)
        assert ring["grid"] == out["grid"]


def test_grid_map_set_polygon_cells_match_upstream_and_geometry(tool_registry):
    base = _gm(tool_registry, "create", width=12, height=10, resolution=1.0)
    kwargs = dict(grid=base["grid"], origin=base["origin"], resolution=1.0, polygon=TRIANGLE)
    open_ring = _gm(tool_registry, "set_polygon", close_polygon=False, **kwargs)
    assert _set_cells(open_ring) == UPSTREAM_TRIANGLE_OPEN
    closed = _gm(tool_registry, "set_polygon", **kwargs)
    assert _set_cells(closed) == UPSTREAM_TRIANGLE_CLOSED

    # Ground truth for the default: exactly the cell centres inside the triangle.
    def side(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    a, b, c = TRIANGLE
    inside = []
    for ix in range(12):
        for iy in range(10):
            p = _cell_centre(closed, ix, iy)
            if min(side(p, a, b), side(p, b, c), side(p, c, a)) > 0:
                inside.append([ix, iy])
    assert _set_cells(closed) == inside and _set_cells(open_ring) != inside
    # inside=False is the complement; other values are kept.
    outside = _gm(tool_registry, "set_polygon", inside=False, value=7.0, **kwargs)
    assert outside["changed"] == 120 - len(inside)
    assert sorted(_set_cells(outside, 0.0)) == inside


def test_grid_map_set_points_matches_upstream(tool_registry):
    base = _gm(tool_registry, "create", width=100, height=120, resolution=0.5,
               center=[10.0, -0.5])
    for bounds in ("strict", "upstream"):
        out = _gm(tool_registry, "set_points", grid=base["grid"], origin=base["origin"],
                  resolution=0.5, points=DEMO_POSITIONS, index_bounds=bounds)
        assert _set_cells(out) == UPSTREAM_DEMO_POSITION_CELLS and out["changed"] == 6
        for p, cell in zip(sorted(DEMO_POSITIONS), _set_cells(out), strict=True):
            assert max(abs(np.subtract(_cell_centre(out, *cell), p))) <= 0.25 + 1e-9
    small = _gm(tool_registry, "create", width=4, height=3, resolution=1.0, center=[2.0, 1.5])
    kwargs = dict(grid=small["grid"], origin=small["origin"], resolution=1.0, points=EDGE_POINTS)
    assert _set_cells(_gm(tool_registry, "set_points", index_bounds="upstream",
                          **kwargs)) == UPSTREAM_EDGE_CELLS
    # Default: every point that lies on the map is written, row/column 0 included.
    assert _set_cells(_gm(tool_registry, "set_points", **kwargs)) == [
        [0, 1], [1, 0], [2, 1], [3, 2]]


def test_grid_map_query_matches_upstream(tool_registry):
    grid = [[float(iy * 4 + ix) for iy in range(3)] for ix in range(4)]
    kwargs = dict(grid=grid, origin=[0.5, 0.5], resolution=1.0, points=QUERY_POINTS,
                  occupied_value=6.0)
    out = _gm(tool_registry, "query", index_bounds="upstream", **kwargs)
    assert list(zip(out["values"], out["occupied"], strict=True)) == UPSTREAM_QUERY
    out = _gm(tool_registry, "query", **kwargs)
    assert out["indices"] == [[0, 0], [3, 2], [4, 0], [4, 2], [1, 3], [-1, 1], [5, 1], [2, 1]]
    assert out["inside"] == [True, True, False, False, False, False, False, True]
    # Default: a point beyond the edge has no value (upstream reads cell (0, 1) there).
    assert out["values"] == [0.0, 11.0, None, None, None, None, None, 6.0]
    assert out["occupied"] == [False, True, True, True, True, True, True, True]


@pytest.mark.parametrize("before, after", [
    (EXPAND_CENTRE, UPSTREAM_EXPAND_CENTRE), (EXPAND_EDGES, UPSTREAM_EXPAND_EDGES),
    (EXPAND_MIXED, UPSTREAM_EXPAND_MIXED)])
def test_grid_map_expand_upstream_mode_matches_upstream(tool_registry, before, after):
    out = _gm(tool_registry, "expand", grid=before, mode="upstream")
    assert out["grid"] == after
    assert out["changed"] == int(np.count_nonzero(np.array(after) != np.array(before)))


@pytest.mark.parametrize("mode, reach", [("8-connected", 1.5), ("4-connected", 1.0)])
@pytest.mark.parametrize("before", [EXPAND_CENTRE, EXPAND_EDGES, EXPAND_MIXED])
def test_grid_map_expand_is_a_one_cell_dilation(tool_registry, before, mode, reach):
    out = _gm(tool_registry, "expand", grid=before, mode=mode, origin=[1.0, 2.0], resolution=0.5)
    assert out["origin"] == [1.0, 2.0] and out["resolution"] == 0.5
    grid, src = np.array(out["grid"]), np.array(before)
    seeds = [(i, j) for i, j in zip(*np.nonzero(src >= 1.0), strict=True)]
    for ix in range(src.shape[0]):
        for iy in range(src.shape[1]):
            near = [src[i, j] for i, j in seeds if math.dist((i, j), (ix, iy)) <= reach]
            if src[ix, iy] >= 1.0 or not near:
                assert grid[ix, iy] == src[ix, iy]  # occupied and far cells are untouched
            else:
                assert grid[ix, iy] == max(near)  # no wrap-around, largest neighbour wins


def test_grid_map_tools_reject_bad_input_and_do_not_mutate(tool_registry):
    base = _gm(tool_registry, "create", width=6, height=5, resolution=1.0)
    grid, origin = base["grid"], base["origin"]
    square = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
    frozen = (np.array(grid).tolist(), list(origin), [list(p) for p in square])
    filled = _gm(tool_registry, "set_polygon", grid=grid, origin=origin, resolution=1.0,
                 polygon=square)
    _gm(tool_registry, "set_points", grid=grid, origin=origin, resolution=1.0, points=square)
    _gm(tool_registry, "expand", grid=filled["grid"], origin=origin)
    _gm(tool_registry, "query", grid=grid, origin=origin, resolution=1.0, points=square)
    assert (grid, origin, square) == frozen and filled["changed"] == 16
    # A polygon that misses the map is a clean no-op.
    far = [[50.0, 50.0], [60.0, 50.0], [55.0, 60.0]]
    assert _gm(tool_registry, "set_polygon", grid=grid, origin=origin, resolution=1.0,
               polygon=far)["changed"] == 0
    bad_calls = [
        ("create", dict(width=0, height=3, resolution=1.0)),
        ("create", dict(width=3, height=3, resolution=0.0)),
        ("create", dict(width=3, height=3, resolution=1.0, center=[0.0])),
        ("set_polygon", dict(grid=grid, origin=origin, resolution=1.0, polygon=square[:2])),
        ("set_polygon", dict(grid=grid, origin=origin, resolution=-1.0, polygon=square)),
        ("set_polygon", dict(grid=[], origin=origin, resolution=1.0, polygon=square)),
        ("set_polygon", dict(grid=[[0.0, 1.0], [0.0]], origin=origin, resolution=1.0,
                             polygon=square)),
        ("set_points", dict(grid=grid, origin=origin, resolution=1.0, points=[])),
        ("set_points", dict(grid=grid, origin=origin, resolution=1.0, points=square,
                            index_bounds="loose")),
        ("expand", dict(grid=grid, mode="6-connected")),
        ("expand", dict(grid=[[float("nan")]])),
        ("query", dict(grid=grid, origin=[0.0, 0.0, 0.0], resolution=1.0, points=square)),
        ("query", dict(grid=grid, origin=origin, resolution=1.0, points=[[0.0, 0.0, 0.0]])),
    ]
    for name, kwargs in bad_calls:
        with pytest.raises(ValueError):
            _gm(tool_registry, name, **kwargs)
