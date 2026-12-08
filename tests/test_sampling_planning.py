"""Unit tests for the sampling-planning tool bundle (CPU-only)."""

import math
import statistics

import pytest

TREE_TOOLS = [
    "sampling-planning.rrt",
    "sampling-planning.rrt_star",
    "sampling-planning.informed_rrt_star",
]
PLANNERS = TREE_TOOLS + ["sampling-planning.prm"]

# Reference numbers measured by running PythonRobotics' own code on its demo
# scenes (matplotlib off). Upstream draws from Python's global ``random``, so
# paths cannot match sample for sample; the statistics below can.

#: rrt.py demo: mean path length [m] over random.seed(0..299) (all solved;
#: min 20.09, median 32.81, max 42.70).
UPSTREAM_RRT_MEAN_LENGTH = 31.204
#: rrt_with_pathsmoothing.path_smoothing (1000 iterations) on those paths:
#: median length [m] over random.seed(0..39) (min 20.46, max 33.00).
UPSTREAM_RRT_SMOOTHED_MEDIAN = 25.045
#: rrt_star.py demo (expand_dis=1, 300 iterations): [min, max] length [m] of
#: the 10 of 40 seeds that found a path (median 28.74).
UPSTREAM_RRT_STAR_BAND = (25.420, 31.354)
#: Same demo with max_iter=1000, search_until_max_iter=True: path lengths [m]
#: for random.seed(0..5) (all solved).
UPSTREAM_RRT_STAR_REFINED = (27.456, 29.580, 26.312, 27.599, 24.938, 27.270)
#: informed_rrt_star.py demo with max_iter=1000: median length [m] over
#: random.seed(0..9) (min 11.385, max 11.467).
UPSTREAM_INFORMED_MEDIAN = 11.407
#: probabilistic_road_map.py demo, prm_planning(rng=default_rng(seed)):
#: path length [m] per seed.
UPSTREAM_PRM_LENGTH = {0: 127.197, 1: 123.613, 2: 119.158, 3: 121.995}

BOUNDS = [-2.0, -2.0, 15.0, 15.0]  # upstream rand_area=[-2, 15]


def _rrt_scene():
    """Demo scene of PythonRobotics' rrt.py."""
    return dict(start=[0.0, 0.0], goal=[6.0, 10.0], bounds=BOUNDS, robot_radius=0.8,
                obstacles=[[5, 5, 1], [3, 6, 2], [3, 8, 2], [3, 10, 2], [7, 5, 2],
                           [9, 5, 2], [8, 10, 1]])


def _rrt_star_scene():
    """Demo scene of rrt_star.py (one more obstacle, expand_dis=1)."""
    scene = _rrt_scene()
    scene["obstacles"] = scene["obstacles"] + [[6, 12, 1]]
    return dict(scene, expand_dis=1.0)


def _informed_scene():
    """Demo scene of informed_rrt_star.py, with a budget that converges."""
    return dict(start=[0.0, 0.0], goal=[5.0, 10.0], bounds=BOUNDS, max_iter=1000,
                obstacles=[[5, 5, 0.5], [9, 6, 1], [7, 5, 1], [1, 5, 1], [3, 6, 1], [7, 9, 1]])


def _prm_scene():
    """Demo scene of probabilistic_road_map.py: walled box with two slits."""
    pts = [[float(i), 0.0] for i in range(60)]
    pts += [[60.0, float(i)] for i in range(60)]
    pts += [[float(i), 60.0] for i in range(61)]
    pts += [[0.0, float(i)] for i in range(61)]
    pts += [[20.0, float(i)] for i in range(40)]
    pts += [[40.0, 60.0 - i] for i in range(40)]
    return dict(start=[10.0, 10.0], goal=[50.0, 50.0], obstacles=pts, robot_radius=5.0)


#: Solvable demo query per planner (seeds chosen among those that solve it).
SCENES = {
    "sampling-planning.rrt": lambda: dict(_rrt_scene(), seed=0),
    "sampling-planning.rrt_star": lambda: dict(_rrt_star_scene(), seed=0),
    "sampling-planning.informed_rrt_star": lambda: dict(_informed_scene(), max_iter=400, seed=0),
    "sampling-planning.prm": lambda: dict(_prm_scene(), seed=0),
}


def _segment_distance(a, b, c):
    """Exact distance from point c to segment ab (independent of the bundle)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / l2))
    return math.hypot(c[0] - a[0] - t * dx, c[1] - a[1] - t * dy)


def _clearance(path, obstacles, robot_radius):
    """Smallest gap between any path *segment* and any inflated obstacle."""
    return min(_segment_distance(a, b, o) - (o[2] if len(o) > 2 else 0.0) - robot_radius
               for a, b in zip(path, path[1:], strict=False) for o in obstacles)


def _length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False))


@pytest.mark.parametrize("name", PLANNERS)
def test_planners_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert {"start", "goal", "obstacles", "seed"} <= set(desc.schema.inputs)
    assert {"found", "path", "length", "iterations", "reason"} <= set(desc.schema.outputs)


def test_smooth_path_registered_with_schema(tool_registry):
    desc = tool_registry.get("sampling-planning.smooth_path")
    assert desc.summary
    assert {"path", "obstacles", "robot_radius", "seed"} <= set(desc.schema.inputs)
    assert {"path", "length", "original_length", "collision_free"} <= set(desc.schema.outputs)


@pytest.mark.parametrize("name", PLANNERS)
def test_finds_collision_free_path(tool_registry, name):
    scene = SCENES[name]()
    out = tool_registry.invoke(name, None, **scene)
    assert out["found"] and out["reason"] == "ok" and out["iterations"] > 0
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    # Whole segments, not just waypoints, clear the inflated obstacles.
    assert _clearance(out["path"], scene["obstacles"], scene.get("robot_radius", 0.0)) > 0
    assert out["length"] == pytest.approx(_length(out["path"]))
    assert out["length"] >= math.dist(scene["start"], scene["goal"])
    if "bounds" in scene:
        b = scene["bounds"]
        assert all(b[0] <= x <= b[2] and b[1] <= y <= b[3] for x, y in out["path"])


@pytest.mark.parametrize("name", PLANNERS)
def test_seed_makes_it_deterministic(tool_registry, name):
    scene = SCENES[name]()
    first = tool_registry.invoke(name, None, **scene)
    assert tool_registry.invoke(name, None, **scene) == first
    other = tool_registry.invoke(name, None, **dict(scene, seed=5))
    assert other["path"] != first["path"]


@pytest.mark.parametrize("name", TREE_TOOLS)
def test_smooth_flag_shortens_and_stays_collision_free(tool_registry, name):
    scene = SCENES[name]()
    raw = tool_registry.invoke(name, None, **scene)
    smooth = tool_registry.invoke(name, None, smooth=True, **scene)
    assert smooth["found"] and smooth["iterations"] == raw["iterations"]
    assert smooth["path"][0] == scene["start"] and smooth["path"][-1] == scene["goal"]
    assert math.dist(scene["start"], scene["goal"]) <= smooth["length"] <= raw["length"]
    assert _clearance(smooth["path"], scene["obstacles"], scene.get("robot_radius", 0.0)) > 0
    off = tool_registry.invoke(name, None, smooth=True, smooth_iterations=0, **scene)
    assert off["path"] == raw["path"]


def test_rrt_length_statistics_match_upstream(tool_registry):
    scene = _rrt_scene()
    runs = [tool_registry.invoke("sampling-planning.rrt", None, seed=s, **scene)
            for s in range(60)]
    assert all(r["found"] for r in runs)  # upstream solved every seed too
    mean = statistics.fmean(r["length"] for r in runs)
    assert mean == pytest.approx(UPSTREAM_RRT_MEAN_LENGTH, rel=0.05)


def test_rrt_smoothed_length_matches_upstream(tool_registry):
    scene = _rrt_scene()
    lengths = [tool_registry.invoke("sampling-planning.rrt", None, seed=s, smooth=True,
                                    **scene)["length"] for s in range(15)]
    assert statistics.median(lengths) == pytest.approx(UPSTREAM_RRT_SMOOTHED_MEDIAN, rel=0.03)


def test_rrt_star_length_in_upstream_band(tool_registry):
    scene = _rrt_star_scene()
    runs = [tool_registry.invoke("sampling-planning.rrt_star", None, seed=s, **scene)
            for s in range(10)]
    solved = [r["length"] for r in runs if r["found"]]
    # Like upstream, 300 iterations of 1 m steps solve only some seeds.
    assert 1 <= len(solved) < len(runs)
    lo, hi = UPSTREAM_RRT_STAR_BAND
    assert all(0.95 * lo <= length <= 1.05 * hi for length in solved)
    assert all(length >= math.dist(scene["start"], scene["goal"]) for length in solved)


def test_rrt_star_refined_length_matches_upstream(tool_registry):
    scene = dict(_rrt_star_scene(), max_iter=1000, search_until_max_iter=True)
    runs = [tool_registry.invoke("sampling-planning.rrt_star", None, seed=s, **scene)
            for s in range(7)]
    assert all(r["found"] and r["iterations"] == 1000 for r in runs)
    lengths = [r["length"] for r in runs]
    assert statistics.median(lengths) == pytest.approx(
        statistics.median(UPSTREAM_RRT_STAR_REFINED), rel=0.08)
    assert 0.9 * min(UPSTREAM_RRT_STAR_REFINED) <= min(lengths)
    assert max(lengths) <= 1.1 * max(UPSTREAM_RRT_STAR_REFINED)


def test_rrt_star_refines_until_max_iter(tool_registry):
    scene = dict(_rrt_scene(), expand_dis=1.0, max_iter=600, seed=1)
    first = tool_registry.invoke("sampling-planning.rrt_star", None, **scene)
    best = tool_registry.invoke("sampling-planning.rrt_star", None,
                                search_until_max_iter=True, **scene)
    assert first["found"] and best["found"]
    assert first["iterations"] < best["iterations"] == 600
    assert best["length"] <= first["length"]


def test_informed_rrt_star_converges_to_upstream_length(tool_registry):
    scene = _informed_scene()
    lengths = [tool_registry.invoke("sampling-planning.informed_rrt_star", None, seed=s,
                                    **scene)["length"] for s in range(3)]
    assert statistics.median(lengths) == pytest.approx(UPSTREAM_INFORMED_MEDIAN, rel=0.01)
    assert all(length >= math.dist(scene["start"], scene["goal"]) for length in lengths)


@pytest.mark.parametrize("seed", sorted(UPSTREAM_PRM_LENGTH))
def test_prm_length_matches_upstream(tool_registry, seed):
    # n_samples=501: upstream's loop draws N_SAMPLE + 1 points, and with the
    # same generator seed the port draws the same ones.
    out = tool_registry.invoke("sampling-planning.prm", None, seed=seed, n_samples=501,
                               **_prm_scene())
    assert out["found"]
    assert out["length"] == pytest.approx(UPSTREAM_PRM_LENGTH[seed], rel=0.05)


def test_empty_scene_is_nearly_straight(tool_registry):
    kw = dict(start=[0.0, 0.0], goal=[8.0, 6.0], obstacles=[], bounds=[0, 0, 10, 10], seed=0)
    out = tool_registry.invoke("sampling-planning.rrt", None, smooth=True, **kw)
    assert out["found"] and out["length"] == pytest.approx(10.0, rel=0.01)
    out = tool_registry.invoke("sampling-planning.prm", None, robot_radius=0.5, n_samples=50,
                               max_edge_len=20.0, **kw)
    assert out["found"] and 10.0 <= out["length"] < 10.5


@pytest.mark.parametrize("name", TREE_TOOLS)
def test_enclosed_goal_is_clean_exit(tool_registry, name):
    ring = [[5 + 2 * math.cos(a), 5 + 2 * math.sin(a), 0.8]
            for a in [i * math.pi / 4 for i in range(8)]]
    out = tool_registry.invoke(name, None, start=[1.0, 1.0], goal=[5.0, 5.0], obstacles=ring,
                               bounds=[0, 0, 10, 10], expand_dis=1.0, max_iter=150, seed=0)
    assert out == {"found": False, "path": [], "length": 0.0, "iterations": 150,
                   "reason": "no path found within 150 iterations"}


@pytest.mark.parametrize("name", TREE_TOOLS)
def test_blocked_or_outside_endpoints(tool_registry, name):
    kw = dict(obstacles=[[5.0, 5.0, 1.0]], bounds=[0, 0, 10, 10], robot_radius=0.5, seed=0)
    out = tool_registry.invoke(name, None, start=[5.0, 6.2], goal=[9.0, 9.0], **kw)
    assert not out["found"] and "start" in out["reason"] and out["iterations"] == 0
    out = tool_registry.invoke(name, None, start=[1.0, 1.0], goal=[5.0, 5.0], **kw)
    assert not out["found"] and "goal" in out["reason"]
    out = tool_registry.invoke(name, None, start=[1.0, 1.0], goal=[20.0, 5.0], **kw)
    assert not out["found"] and "outside" in out["reason"]


def test_prm_clean_exits(tool_registry):
    wall = [[5.0, y / 2.0] for y in range(0, 21)]
    kw = dict(obstacles=wall, robot_radius=0.8, bounds=[0, 0, 10, 10], n_samples=100, seed=0)
    out = tool_registry.invoke("sampling-planning.prm", None, start=[1.0, 5.0],
                               goal=[9.0, 5.0], **kw)
    assert not out["found"] and out["path"] == [] and "does not connect" in out["reason"]
    assert out["iterations"] > 0
    out = tool_registry.invoke("sampling-planning.prm", None, start=[5.0, 5.5],
                               goal=[9.0, 5.0], **kw)
    assert not out["found"] and "start" in out["reason"]
    # No free space at all inside the sampling box.
    out = tool_registry.invoke("sampling-planning.prm", None, start=[1.0, 5.0],
                               goal=[9.0, 5.0], **dict(kw, bounds=[4.9, 4.0, 5.1, 6.0]))
    assert not out["found"] and "sample" in out["reason"]


def test_invalid_arguments_raise(tool_registry):
    kw = dict(start=[0.0, 0.0], goal=[1.0, 1.0], obstacles=[[5.0, 5.0, 1.0]])
    bad = [
        dict(bounds=[0, 0, 10]),
        dict(bounds=[10, 0, 0, 10]),
        dict(bounds=[0, 0, 10, 10], expand_dis=0.0),
        dict(bounds=[0, 0, 10, 10], max_iter=0),
        dict(bounds=[0, 0, 10, 10], robot_radius=-1.0),
        dict(bounds=[0, 0, 10, 10], obstacles=[[5.0, 5.0]]),
        dict(bounds=[0, 0, 10, 10], obstacles=[[5.0, 5.0, -1.0]]),
        dict(bounds=[0, 0, 10, 10], start=[0.0, 0.0, 0.0]),
    ]
    for name in TREE_TOOLS:
        for extra in bad:
            with pytest.raises(ValueError):
                tool_registry.invoke(name, None, **dict(kw, **extra))
    with pytest.raises(ValueError):
        tool_registry.invoke("sampling-planning.rrt", None, bounds=[0, 0, 10, 10],
                             expand_dis=1.0, path_resolution=2.0, **kw)
    with pytest.raises(ValueError):  # no obstacles → no default sampling box
        tool_registry.invoke("sampling-planning.prm", None, start=[0.0, 0.0], goal=[1.0, 1.0],
                             obstacles=[], robot_radius=1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("sampling-planning.prm", None, start=[0.0, 0.0], goal=[1.0, 1.0],
                             obstacles=[[5.0, 5.0], [6.0, 6.0]], robot_radius=1.0, n_samples=0)
    with pytest.raises(ValueError):
        tool_registry.invoke("sampling-planning.smooth_path", None, path=[[0.0, 0.0]],
                             obstacles=[])


def test_smooth_path_straightens_zigzag_in_free_space(tool_registry):
    zigzag = [[float(i), float(i % 2)] for i in range(11)]
    out = tool_registry.invoke("sampling-planning.smooth_path", None, path=zigzag,
                               obstacles=[], seed=0)
    assert out["path"][0] == [0.0, 0.0] and out["path"][-1] == [10.0, 0.0]
    assert out["original_length"] == pytest.approx(10 * math.sqrt(2))
    assert 10.0 <= out["length"] < 10.05
    assert out["collision_free"]


def test_smooth_path_respects_obstacles(tool_registry):
    detour = [[0.0, 0.0], [0.0, 5.0], [10.0, 5.0], [10.0, 0.0]]
    obstacles = [[5.0, 0.0, 2.0]]
    out = tool_registry.invoke("sampling-planning.smooth_path", None, path=detour,
                               obstacles=obstacles, robot_radius=0.5, seed=0)
    assert out["path"][0] == detour[0] and out["path"][-1] == detour[-1]
    assert out["collision_free"] and _clearance(out["path"], obstacles, 0.5) > 0
    # Shorter than the detour, but it still has to go around the disc: the
    # taut path is two tangents (sqrt(5^2 - 2.5^2) each) plus an arc.
    taut = 2 * math.sqrt(25 - 6.25) + 2.5 * (math.pi - 2 * math.acos(2.5 / 5.0))
    assert taut <= out["length"] < 0.7 * out["original_length"]
    assert out["length"] == pytest.approx(_length(out["path"]))
    same = tool_registry.invoke("sampling-planning.smooth_path", None, path=detour,
                                obstacles=obstacles, robot_radius=0.5, seed=0)
    assert same == out
    untouched = tool_registry.invoke("sampling-planning.smooth_path", None, path=detour,
                                     obstacles=obstacles, max_iter=0)
    assert untouched["path"] == detour and untouched["length"] == pytest.approx(20.0)


def test_smooth_path_reports_colliding_input(tool_registry):
    out = tool_registry.invoke("sampling-planning.smooth_path", None,
                               path=[[0.0, 0.0], [10.0, 0.0]], obstacles=[[5.0, 0.0, 1.0]],
                               seed=0)
    assert out["path"] == [[0.0, 0.0], [10.0, 0.0]] and not out["collision_free"]
