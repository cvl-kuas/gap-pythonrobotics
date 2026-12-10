"""Unit tests for the coverage-planning tool bundle (CPU-only)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SWEEP = "coverage-planning.grid_sweep"
WAVEFRONT = "coverage-planning.wavefront"
STC = "coverage-planning.spiral_spanning_tree"

BUNDLE = Path(__file__).resolve().parents[1] / "tools" / "coverage-planning"

# --- measured by running PythonRobotics on its own demo scenes -------------
#: grid_based_sweep_coverage_path_planner.planning() on the three polygons of
#: its main(): {(scene, moving, sweeping): (waypoints, path length [m])}.
UPSTREAM_SWEEP = {
    ("a", 1, 1): (198, 1007.7817459305202), ("a", 1, -1): (197, 1006.8910180061538),
    ("a", -1, 1): (197, 1000.7106781186546), ("a", -1, -1): (197, 1000.7106781186548),
    ("b", 1, 1): (814, 1056.8999999999842), ("b", -1, -1): (814, 1056.8999999999842),
    ("c", 1, 1): (317, 1608.994949366117), ("c", 1, -1): (335, 1720.0959496300914),
    ("c", -1, 1): (314, 1721.1621354905594), ("c", -1, -1): (310, 1603.2816302332608),
}
#: first and last waypoint of scene "a", moving right, sweeping up.
UPSTREAM_SWEEP_A_ENDS = ([117.04322948658799, 56.75478240055599],
                         [25.390111058205747, -9.951333378680772])
#: wavefront() on WavefrontCPP/map/test.png (43,0)->(0,0) and test_2.png
#: (10,0)->(10,40): {(map, transform, distance): (cells, non-adjacent jumps,
#: length of the cell polyline)}.
UPSTREAM_WAVEFRONT = {
    ("test", "distance", "chessboard"): (1024, 0, 1035.4264068711932),
    ("test", "distance", "euclidean"): (1024, 1, 1096.4873734152936),
    ("test", "path", "chessboard"): (1024, 0, 1041.2253967444167),
    ("test_2", "distance", "chessboard"): (1008, 1, 1013.6208442883501),
    ("test_2", "distance", "euclidean"): (1008, 0, 1043.0365799264603),
    ("test_2", "path", "chessboard"): (1008, 1, 1023.5619697853047),
}
#: the jump upstream makes on test_2 (it crosses an obstacle).
UPSTREAM_WAVEFRONT_JUMP = ([14, 19], [16, 20])
#: sum / max of upstream's transform() on test.png, goal (0,0), 'eculidean'
#: distance transform.
UPSTREAM_TRANSFORM_SUM = 27586.502945838376
UPSTREAM_TRANSFORM_MAX = 45.899494936611646
#: SpiralSpanningTreeCoveragePlanner.plan() on SpiralSpanningTreeCPP/map/
#: test.png (start (0,0)) and test_2.png (start (10,0)): {map: (tree edges,
#: route nodes, sub-cells on its path, distinct sub-cells on its path)}.
UPSTREAM_STC = {"test": (255, 512, 1022, 1022), "test_2": (251, 504, 1010, 1006)}

#: The upstream maps (identical PNGs in WavefrontCPP/map and
#: SpiralSpanningTreeCPP/map), 1 = obstacle, as (width, [(hex row, repeat)]).
MAPS = {
    "test": (44, [("0", 8), ("f00f", 4), ("f00000000f", 4), ("f00fffffff", 4),
                  ("fffffff", 16), ("ffffffff", 4), ("fffffffff", 4)]),
    "test_2": (48, [("ffffffff00ff", 8), ("ff00000", 4), ("fff0000", 4), ("0", 8),
                    ("ffff0000ffff", 16)]),
}
WAVE_ENDS = {"test": ([43, 0], [0, 0]), "test_2": ([10, 0], [10, 40])}
STC_START = {"test": [0, 0], "test_2": [20, 0]}  # a sub-cell of upstream's start mega cell

POLYGONS = {
    "a": ([[0.0, 0.0], [20.0, -20.0], [50.0, 0.0], [100.0, 30.0], [130.0, 60.0],
           [40.0, 80.0], [0.0, 0.0]], 5.0),
    "b": ([[0.0, 0.0], [50.0, 0.0], [50.0, 30.0], [0.0, 30.0], [0.0, 0.0]], 1.3),
    "c": ([[0.0, 0.0], [20.0, -80.0], [50.0, 0.0], [200.0, 30.0], [130.0, 60.0],
           [40.0, 80.0], [0.0, 0.0]], 5.0),
}


def _grid(name):
    """Occupancy grid [ix][iy] of an upstream map (upstream's [row][col])."""
    width, rows = MAPS[name]
    return [[int(c) for c in format(int(h, 16), f"0{width}b")] for h, n in rows for _ in range(n)]


def _length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False))


def _chebyshev_steps(cells):
    return [max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(cells, cells[1:], strict=False)]


def _inside(points, polygon):
    """Even-odd point-in-polygon test for an (n, 2) array."""
    pts = np.asarray(points, dtype=float)
    poly = np.asarray(polygon, dtype=float)
    inside = np.zeros(len(pts), dtype=bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        if a[1] == b[1]:
            continue
        straddle = (a[1] > pts[:, 1]) != (b[1] > pts[:, 1])
        x_cross = a[0] + (pts[:, 1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        inside ^= straddle & (pts[:, 0] < x_cross)
    return inside


def _load(module):
    spec = importlib.util.spec_from_file_location(module, BUNDLE / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_maps_are_the_upstream_maps():
    # free-cell counts of the PNGs, as asserted by upstream's own tests
    assert sum(row.count(0) for row in _grid("test")) == 1024
    assert sum(row.count(0) for row in _grid("test_2")) == 1008
    assert np.shape(_grid("test")) == (44, 44) and np.shape(_grid("test_2")) == (40, 48)


@pytest.mark.parametrize("name,inputs", [
    (SWEEP, {"polygon", "resolution", "moving_direction", "sweeping_direction"}),
    (WAVEFRONT, {"grid", "start", "goal", "resolution", "origin"}),
    (STC, {"grid", "start", "resolution", "origin"}),
])
def test_registered_with_schema(tool_registry, name, inputs):
    desc = tool_registry.get(name)
    assert desc.summary
    assert inputs <= set(desc.schema.inputs)
    assert {"found", "path", "length", "coverage_ratio", "reason"} <= set(desc.schema.outputs)


# --- grid sweep ------------------------------------------------------------

@pytest.mark.parametrize("key", sorted(UPSTREAM_SWEEP))
def test_sweep_matches_upstream(tool_registry, key):
    scene, moving, sweeping = key
    polygon, resolution = POLYGONS[scene]
    out = tool_registry.invoke(SWEEP, None, polygon=polygon, resolution=resolution,
                               moving_direction=moving, sweeping_direction=sweeping)
    n, length = UPSTREAM_SWEEP[key]
    assert out["found"] and out["reason"] == "ok"
    assert len(out["path"]) == n
    assert out["length"] == pytest.approx(length)
    assert out["coverage_ratio"] == 1.0 and out["n_covered"] == out["n_free"] > 0


def test_sweep_endpoints_match_upstream(tool_registry):
    polygon, resolution = POLYGONS["a"]
    out = tool_registry.invoke(SWEEP, None, polygon=polygon, resolution=resolution)
    np.testing.assert_allclose(out["path"][0], UPSTREAM_SWEEP_A_ENDS[0], atol=1e-9)
    np.testing.assert_allclose(out["path"][-1], UPSTREAM_SWEEP_A_ENDS[1], atol=1e-9)


@pytest.mark.parametrize("scene", sorted(POLYGONS))
def test_sweep_path_stays_inside_the_polygon(tool_registry, scene):
    polygon, resolution = POLYGONS[scene]
    out = tool_registry.invoke(SWEEP, None, polygon=polygon[:-1], resolution=resolution)
    path = np.asarray(out["path"])
    dense = np.vstack([np.linspace(a, b, 25) for a, b in zip(path, path[1:], strict=False)])
    assert _inside(dense, polygon[:-1]).all()
    assert out["length"] == pytest.approx(_length(out["path"]))


def test_sweep_rectangle_geometry(tool_registry):
    # 10 x 6 m axis-aligned field, 1 m lines: the cells one in from the edge.
    out = tool_registry.invoke(SWEEP, None, polygon=[[0, 0], [10, 0], [10, 6], [0, 6]],
                               resolution=1.0)
    path = np.asarray(out["path"])
    assert out["n_free"] == out["n_covered"] == 8 * 4 and len(path) == 32
    assert path[:, 0].min() == pytest.approx(1.5) and path[:, 0].max() == pytest.approx(8.5)
    assert sorted(set(np.round(path[:, 1], 9))) == [1.5, 2.5, 3.5, 4.5]
    steps = np.abs(np.diff(path, axis=0))
    assert np.allclose(steps.sum(axis=1), 1.0)  # unit, axis-aligned moves
    assert out["length"] == pytest.approx(31.0)
    # an open polygon and its reverse winding give the same sweep length
    again = tool_registry.invoke(SWEEP, None, polygon=[[0, 6], [10, 6], [10, 0], [0, 0]],
                                 resolution=1.0)
    assert again["length"] == pytest.approx(31.0)


def test_sweep_polygon_too_small_is_clean_exit(tool_registry):
    out = tool_registry.invoke(SWEEP, None, polygon=[[0, 0], [1, 0], [1, 1], [0, 1]],
                               resolution=5.0)
    assert out == {"found": False, "path": [], "length": 0.0, "n_free": 0, "n_covered": 0,
                   "coverage_ratio": 0.0, "reason": out["reason"]}
    assert "no free cell" in out["reason"]


def test_sweep_invalid_arguments_raise(tool_registry):
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    with pytest.raises(ValueError):
        tool_registry.invoke(SWEEP, None, polygon=square, resolution=0.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(SWEEP, None, polygon=square, resolution=1.0, moving_direction=2)
    with pytest.raises(ValueError):
        tool_registry.invoke(SWEEP, None, polygon=square, resolution=1.0, sweeping_direction=0)
    with pytest.raises(ValueError):
        tool_registry.invoke(SWEEP, None, polygon=[[0, 0], [10, 0]], resolution=1.0)


# --- wavefront -------------------------------------------------------------

@pytest.mark.parametrize("key", sorted(UPSTREAM_WAVEFRONT))
def test_wavefront_upstream_mode_matches_upstream(tool_registry, key):
    name, transform_type, distance_type = key
    start, goal = WAVE_ENDS[name]
    out = tool_registry.invoke(WAVEFRONT, None, grid=_grid(name), start=start, goal=goal,
                               transform_type=transform_type, distance_type=distance_type,
                               backtracking="upstream", transform_solver="upstream")
    n, jumps, length = UPSTREAM_WAVEFRONT[key]
    assert out["found"] and len(out["cells"]) == n
    assert sum(1 for s in _chebyshev_steps(out["cells"]) if s > 1) == jumps
    assert out["length"] == pytest.approx(length)
    assert out["n_covered"] == out["n_free"] == n and out["coverage_ratio"] == 1.0


def test_wavefront_upstream_jump_crosses_an_obstacle(tool_registry):
    grid = _grid("test_2")
    start, goal = WAVE_ENDS["test_2"]
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=start, goal=goal,
                               transform_type="distance", backtracking="upstream",
                               transform_solver="upstream")
    cells = out["cells"]
    k = _chebyshev_steps(cells).index(2)
    assert (cells[k], cells[k + 1]) == UPSTREAM_WAVEFRONT_JUMP
    # a non-adjacent hop whose straight line clips the obstacle cell (15, 20)
    a, b = np.asarray(cells[k], dtype=float), np.asarray(cells[k + 1], dtype=float)
    on_line = np.rint(a + np.linspace(0.0, 1.0, 81)[:, None] * (b - a)).astype(int)
    assert [15, 20] in on_line.tolist() and grid[15][20] == 1


@pytest.mark.parametrize("name", sorted(MAPS))
@pytest.mark.parametrize("transform_type,distance_type", [
    ("path", "chessboard"), ("distance", "chessboard"), ("distance", "euclidean"),
    ("path", "euclidean"),  # crashes upstream
])
def test_wavefront_default_is_continuous_and_complete(tool_registry, name, transform_type,
                                                      distance_type):
    grid = _grid(name)
    start, goal = WAVE_ENDS[name]
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=start, goal=goal,
                               transform_type=transform_type, distance_type=distance_type)
    cells = out["cells"]
    assert out["found"] and out["reason"] == "ok"
    assert cells[0] == start and cells[-1] == goal
    assert set(_chebyshev_steps(cells)) == {1}  # every move is to a neighbour
    assert all(grid[i][j] == 0 for i, j in cells)  # never on an obstacle
    assert out["coverage_ratio"] == 1.0
    assert out["n_covered"] == len({tuple(c) for c in cells}) == out["n_free"]
    assert len(cells) <= out["n_free"] + 5  # hardly any cell is visited twice
    assert out["path"] == [[float(i), float(j)] for i, j in cells]
    assert out["length"] == pytest.approx(_length(out["path"]))


def test_wavefront_default_equals_upstream_where_upstream_is_continuous(tool_registry):
    start, goal = WAVE_ENDS["test"]
    kw = dict(grid=_grid("test"), start=start, goal=goal, transform_type="distance")
    ours = tool_registry.invoke(WAVEFRONT, None, **kw)
    assert len(ours["cells"]) == UPSTREAM_WAVEFRONT[("test", "distance", "chessboard")][0]
    assert ours["length"] == pytest.approx(UPSTREAM_WAVEFRONT[("test", "distance", "chessboard")][2])
    theirs = tool_registry.invoke(WAVEFRONT, None, backtracking="upstream",
                                  transform_solver="upstream", **kw)
    assert ours["cells"] == theirs["cells"]


def test_wavefront_transform_solvers():
    wf = _load("_wavefront")
    occupied = np.asarray(_grid("test"), dtype=bool)
    single_pass = wf.transform(occupied, (0, 0), "euclidean", "distance", solver="upstream")
    finite = np.isfinite(single_pass)
    assert single_pass[finite].sum() == pytest.approx(UPSTREAM_TRANSFORM_SUM)
    assert single_pass[finite].max() == pytest.approx(UPSTREAM_TRANSFORM_MAX)

    # ground truth: shortest 8-connected path costs from SciPy's Dijkstra
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n_i, n_j = occupied.shape
    rows, cols, costs = [], [], []
    for i, j in zip(*np.nonzero(~occupied), strict=True):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ni, nj = i + di, j + dj
                if (di or dj) and 0 <= ni < n_i and 0 <= nj < n_j and not occupied[ni, nj]:
                    rows.append(i * n_j + j)
                    cols.append(ni * n_j + nj)
                    costs.append(math.hypot(di, dj))
    graph = coo_matrix((costs, (rows, cols)), shape=(n_i * n_j, n_i * n_j)).tocsr()
    truth = dijkstra(graph, indices=0).reshape(n_i, n_j)
    exact = wf.transform(occupied, (0, 0), "euclidean", "distance", solver="dijkstra")
    assert np.array_equal(np.isfinite(exact), ~occupied)
    np.testing.assert_allclose(exact[~occupied], truth[~occupied], atol=1e-9)
    # upstream's single pass over-estimates (never under-estimates) it
    assert (single_pass[finite] >= exact[finite] - 1e-9).all()
    assert (single_pass[finite] - exact[finite]).max() > 1.0


def test_wavefront_world_coordinates_and_return_tour(tool_registry):
    grid = np.zeros((6, 4))
    grid[2:4, 1] = 1.0
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=[10.0, 20.0], goal=[10.0, 20.0],
                               resolution=0.5, origin=[10.0, 20.0])
    assert out["found"] and out["cells"][0] == out["cells"][-1] == [0, 0]
    assert out["n_free"] == 22 and out["coverage_ratio"] == 1.0
    assert set(_chebyshev_steps(out["cells"])) == {1}
    np.testing.assert_allclose(out["path"], 0.5 * np.asarray(out["cells"]) + [10.0, 20.0])
    xs, ys = np.asarray(out["path"]).T
    assert xs.min() == 10.0 and xs.max() == 12.5 and ys.min() == 20.0 and ys.max() == 21.5


@pytest.mark.parametrize("distance_type", ["chessboard", "euclidean"])
@pytest.mark.parametrize("seed", [0, 1, 2, 5])
def test_wavefront_covers_every_reachable_cell(tool_registry, seed, distance_type):
    # Regression (found in gap-mobile's 3D port): the walk could step onto the
    # goal from a dead end next to it, or backtrack to a cell whose only
    # unvisited neighbour was the goal, and stop with reachable cells left.
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    occupied = rng.random((20, 20)) < 0.25
    occupied[0, 0] = occupied[19, 0] = False
    labels, _ = ndimage.label(~occupied, structure=np.ones((3, 3)))
    assert labels[0, 0] == labels[19, 0]
    occupied |= labels != labels[0, 0]  # keep one 8-connected free region
    out = tool_registry.invoke(WAVEFRONT, None, grid=occupied.astype(float), start=[0, 0],
                               goal=[19, 0], distance_type=distance_type)
    assert out["found"]
    assert out["n_covered"] == out["n_free"], (out["n_covered"], out["n_free"])
    assert out["cells"][-1] == [19, 0]
    assert max(_chebyshev_steps(out["cells"])) == 1


def test_wavefront_reports_partial_coverage(tool_registry):
    grid = np.zeros((7, 3))
    grid[3, :] = 1.0  # a wall splits the map; the far side cannot be covered
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=[0, 0], goal=[2, 2])
    assert out["found"] and out["n_free"] == 18 and out["n_covered"] == 9
    assert out["coverage_ratio"] == pytest.approx(0.5)
    assert all(c[0] < 3 for c in out["cells"])


def test_wavefront_clean_failures(tool_registry):
    grid = np.zeros((7, 3))
    grid[3, :] = 1.0
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=[0, 0], goal=[6, 2])
    assert out == {"found": False, "path": [], "cells": [], "length": 0.0, "n_free": 18,
                   "n_covered": 0, "coverage_ratio": 0.0,
                   "reason": "no path: goal is unreachable from start"}
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=[3, 1], goal=[0, 0])
    assert not out["found"] and "start" in out["reason"]
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=[0, 0], goal=[3, 1])
    assert not out["found"] and "goal" in out["reason"]
    out = tool_registry.invoke(WAVEFRONT, None, grid=grid, start=[0, 0], goal=[9, 9])
    assert not out["found"] and "outside" in out["reason"]


def test_wavefront_invalid_arguments_raise(tool_registry):
    kw = dict(grid=np.zeros((4, 4)), start=[0, 0], goal=[3, 3])
    for bad in (dict(distance_type="eculidean"), dict(transform_type="wave"),
                dict(backtracking="jump"), dict(transform_solver="bfs"), dict(resolution=0.0),
                dict(origin=[0.0])):
        with pytest.raises(ValueError):
            tool_registry.invoke(WAVEFRONT, None, **kw, **bad)
    with pytest.raises(ValueError):
        tool_registry.invoke(WAVEFRONT, None, grid=[0, 1, 0], start=[0, 0], goal=[1, 1])


# --- spiral spanning tree --------------------------------------------------

@pytest.mark.parametrize("name", sorted(UPSTREAM_STC))
def test_stc_upstream_tour_matches_upstream(tool_registry, name):
    out = tool_registry.invoke(STC, None, grid=_grid(name), start=STC_START[name], tour="upstream")
    n_edges, n_route, n_cells, n_distinct = UPSTREAM_STC[name]
    assert out["found"]
    assert len(out["edges"]) == n_edges and len(out["route"]) == n_route
    assert len(out["cells"]) == n_cells and out["n_covered"] == n_distinct
    assert out["n_covered"] == out["n_free"] - 2  # upstream leaves the loop open


@pytest.mark.parametrize("name", sorted(UPSTREAM_STC))
def test_stc_default_is_a_closed_tour_of_every_cell(tool_registry, name):
    grid = _grid(name)
    out = tool_registry.invoke(STC, None, grid=grid, start=STC_START[name])
    cells = out["cells"]
    assert out["found"] and out["reason"] == "ok"
    assert cells[0] == cells[-1] == STC_START[name]
    assert len(cells) == out["n_free"] + 1  # each free cell exactly once, then home
    assert out["n_covered"] == out["n_free"] and out["coverage_ratio"] == 1.0
    assert all(grid[i][j] == 0 for i, j in cells)
    steps = np.abs(np.diff(np.asarray(cells), axis=0)).sum(axis=1)
    assert (steps == 1).all()  # 4-connected, no jumps
    assert out["length"] == pytest.approx(float(out["n_free"]))
    # the spanning tree: upstream's edge count, between adjacent mega cells
    assert len(out["edges"]) == UPSTREAM_STC[name][0] == out["n_free"] // 4 - 1
    assert all(math.dist(a, b) == 2.0 for a, b in out["edges"])
    assert all(math.dist(a, b) == 2.0 for a, b in zip(out["route"], out["route"][1:], strict=False))


def test_stc_default_agrees_with_upstream_tour(tool_registry):
    # Where upstream's generator behaves (test.png), its open path is the
    # closed tour minus the last two cells; the tour starts on the same cell.
    kw = dict(grid=_grid("test"))
    upstream = tool_registry.invoke(STC, None, start=[0, 0], tour="upstream", **kw)
    first = upstream["cells"][0]
    ours = tool_registry.invoke(STC, None, start=first, **kw)
    assert ours["cells"][:len(upstream["cells"])] == upstream["cells"]
    assert len(ours["cells"]) == len(upstream["cells"]) + 3
    assert ours["edges"] == upstream["edges"]


def test_stc_world_coordinates_and_partial_coverage(tool_registry):
    grid = np.zeros((6, 4))
    grid[2, 1] = 1.0  # spoils one whole 2x2 mega cell
    out = tool_registry.invoke(STC, None, grid=grid, start=[1.0, 2.0], resolution=0.5,
                               origin=[1.0, 2.0])
    assert out["found"] and out["n_free"] == 23 and out["n_covered"] == 20
    assert out["coverage_ratio"] == pytest.approx(20 / 23)
    np.testing.assert_allclose(out["path"], 0.5 * np.asarray(out["cells"]) + [1.0, 2.0])
    assert out["length"] == pytest.approx(20 * 0.5)
    assert len(out["edges"]) == 4
    # mega-cell centres sit between the four sub-cell centres
    assert out["route"][0] == [1.25, 2.25]
    assert not any(c[0] in (2, 3) and c[1] in (0, 1) for c in out["cells"])


def test_stc_single_mega_cell(tool_registry):
    out = tool_registry.invoke(STC, None, grid=np.zeros((2, 2)), start=[1, 1])
    assert out["found"] and len(out["cells"]) == 5 and out["edges"] == []
    assert out["coverage_ratio"] == 1.0
    # upstream's generator cannot handle a tree without edges
    out = tool_registry.invoke(STC, None, grid=np.zeros((2, 2)), start=[1, 1], tour="upstream")
    assert not out["found"] and "upstream tour generation failed" in out["reason"]


def test_stc_clean_failures(tool_registry):
    grid = np.zeros((4, 4))
    grid[0, 1] = 1.0
    out = tool_registry.invoke(STC, None, grid=grid, start=[0, 0])
    assert out == {"found": False, "path": [], "cells": [], "route": [], "edges": [],
                   "length": 0.0, "n_free": 15, "n_covered": 0, "coverage_ratio": 0.0,
                   "reason": "start's 2x2 mega cell is not completely free"}
    out = tool_registry.invoke(STC, None, grid=grid, start=[7, 7])
    assert not out["found"] and "outside" in out["reason"]


def test_stc_invalid_arguments_raise(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke(STC, None, grid=np.zeros((5, 4)), start=[0, 0])
    with pytest.raises(ValueError):
        tool_registry.invoke(STC, None, grid=np.zeros((4, 4)), start=[0, 0], tour="spiral")
    with pytest.raises(ValueError):
        tool_registry.invoke(STC, None, grid=np.zeros((4, 4)), start=[0, 0], resolution=-1.0)
