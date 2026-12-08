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


# --------------------------------------------------------------------------
# Sobol sampler, Dubins / Reeds-Shepp / LQR steering, BIT*, closed-loop RRT*.
# --------------------------------------------------------------------------
#
# For these planners upstream was also run with its ``random`` module replaced
# by ``numpy.random.default_rng(seed)`` (randint → integers, uniform, random),
# i.e. with exactly the draws the port makes for the same ``seed``. Where the
# port keeps upstream's maths it then reproduces upstream's path, so those
# references are per-seed lengths, not bands. ``None`` = upstream found none.

CURVE_TOOLS = [
    "sampling-planning.rrt_dubins",
    "sampling-planning.rrt_star_dubins",
    "sampling-planning.rrt_star_reeds_shepp",
]
POSE_TOOLS = CURVE_TOOLS + ["sampling-planning.closed_loop_rrt_star"]
NEW_POINT_TOOLS = ["sampling-planning.lqr_rrt_star", "sampling-planning.batch_informed_rrt_star"]

#: rrt_with_sobol_sampler.py demo, random.seed(0..299): all solved, path
#: length [m] mean / min / max (the samples are deterministic; only the goal
#: bias is random).
UPSTREAM_SOBOL_MEAN, UPSTREAM_SOBOL_MIN, UPSTREAM_SOBOL_MAX = 36.137, 35.622, 36.850
#: rrt_dubins.py demo, max_iter=100, numpy-driven: path length [m] per seed.
UPSTREAM_RRT_DUBINS = {0: 29.9561, 1: 31.0750, 2: None, 3: 40.8522, 4: 28.6786, 5: 33.2745}
#: rrt_star_dubins.py demo, max_iter=60, numpy-driven.
UPSTREAM_RRT_STAR_DUBINS = {0: 23.0490, 1: 23.4899, 2: None, 3: 22.5017, 4: 23.7321}
#: rrt_star_reeds_shepp.py demo, max_iter=40, numpy-driven.
UPSTREAM_RRT_STAR_RS = {0: 24.1964, 1: None, 2: 22.9978, 3: 27.1823}
#: rrt_dubins.py demo with goal yaw = pi, max_iter=100, random.seed(0..9):
#: number of seeds for which upstream found a path (unwrapped yaw test).
UPSTREAM_RRT_DUBINS_YAW_PI_SOLVED = 0
#: lqr_planner.py LQRPlanner().dlqr gain and lqr_planning(sx, sy, gx, gy):
#: (number of points, path length [m], second point, last point).
UPSTREAM_LQR_GAIN = [0.0, 0.05]
UPSTREAM_LQR = {
    (6.0, 6.0, 20.0, -35.0): (5, 105.8393932215666, (59.6, -32.95), (20.075475, -34.99974375)),
    (0.0, 0.0, 6.0, 7.0): (5, 14.434704037049142, (-1.6, 6.65), (5.986275, 6.99995625)),
    (6.0, 6.0, -80.0, 55.0): (5, 175.0968722702557, (-120.4, 52.55), (-80.083275, 54.99969375)),
    (0.0, 0.0, 0.05, 0.05): (2, 0.047762432936357, (-0.005, 0.0475), (-0.005, 0.0475)),
}
#: lqr_rrt_star.py demo, max_iter=100, random.seed(0..29): [min, max] length
#: [m] of the 22 seeds that found a path (median 21.59).
UPSTREAM_LQR_RRT_STAR_BAND = (18.661, 27.854)
#: batch_informed_rrt_star.py demo, numpy-driven: path length [m] per seed.
UPSTREAM_BIT_40 = {0: None, 1: 10.5382, 2: None, 3: 10.6180, 4: None, 5: None, 6: 10.2398,
                   7: 11.1058}
UPSTREAM_BIT_80 = {0: 12.2313, 4: 31.2738, 9: 16.0716}
#: closed_loop_rrt_star_car.py demo, max_iter=40, numpy-driven: time stamp
#: [s] of the last simulated state upstream records (one dt before the state
#: that passes its goal test, which the port records too).
UPSTREAM_CLOSED_LOOP_TIME = {0: 14.10, 1: 12.70}


def _dubins_scene():
    """Demo scene of rrt_dubins.py / rrt_star_dubins.py."""
    return dict(start=[0.0, 0.0, 0.0], goal=[10.0, 10.0, 0.0], bounds=BOUNDS,
                obstacles=[[5, 5, 1], [3, 6, 2], [3, 8, 2], [3, 10, 2], [7, 5, 2], [9, 5, 2]])


def _rs_scene():
    """Demo scene of rrt_star_reeds_shepp.py and closed_loop_rrt_star_car.py."""
    return dict(start=[0.0, 0.0, 0.0], goal=[6.0, 7.0, math.radians(90.0)], bounds=BOUNDS,
                obstacles=[[5, 5, 1], [4, 6, 1], [4, 8, 1], [4, 10, 1], [6, 5, 1], [7, 5, 1],
                           [8, 6, 1], [8, 8, 1], [8, 10, 1]])


def _lqr_scene():
    """Demo scene of lqr_rrt_star.py."""
    return dict(start=[0.0, 0.0], goal=[6.0, 7.0], bounds=BOUNDS,
                obstacles=[[5, 5, 1], [4, 6, 1], [4, 7.5, 1], [4, 9, 1], [6, 5, 1], [7, 5, 1]])


def _bit_scene():
    """Demo scene of batch_informed_rrt_star.py."""
    return dict(start=[-1.0, 0.0], goal=[3.0, 8.0], bounds=BOUNDS,
                obstacles=[[5, 5, 0.5], [9, 6, 1], [7, 5, 1], [1, 5, 1], [3, 6, 1], [7, 9, 1]])


def _closed_loop_scene():
    return dict(_rs_scene(), bounds=[-2.0, -2.0, 20.0, 20.0], max_iter=40)


#: Solvable demo query per new tool, confined to the bounds (the default).
NEW_SCENES = {
    "sampling-planning.rrt_dubins": lambda: dict(_dubins_scene(), max_iter=100, seed=0),
    "sampling-planning.rrt_star_dubins": lambda: dict(_dubins_scene(), max_iter=60, seed=0),
    "sampling-planning.rrt_star_reeds_shepp": lambda: dict(_rs_scene(), max_iter=40, seed=0),
    "sampling-planning.closed_loop_rrt_star": lambda: dict(_closed_loop_scene(), seed=0),
    "sampling-planning.lqr_rrt_star": lambda: dict(_lqr_scene(), max_iter=80, seed=2),
    "sampling-planning.batch_informed_rrt_star": lambda: dict(_bit_scene(), seed=1),
}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _in_bounds(path, b):
    return all(b[0] <= x <= b[2] and b[1] <= y <= b[3] for x, y in path)


def _check_lengths(tool_registry, name, scene, reference, **kwargs):
    for seed, expected in reference.items():
        out = tool_registry.invoke(name, None, seed=seed, **scene, **kwargs)
        if expected is None:
            assert not out["found"] and out["path"] == [], seed
        else:
            assert out["found"], seed
            assert out["length"] == pytest.approx(expected, abs=2e-4), seed


@pytest.mark.parametrize("name", POSE_TOOLS + NEW_POINT_TOOLS)
def test_new_planners_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert {"start", "goal", "obstacles", "bounds", "seed"} <= set(desc.schema.inputs)
    assert {"found", "path", "length", "iterations", "reason"} <= set(desc.schema.outputs)
    if name in POSE_TOOLS:
        assert {"curvature", "yaw_check", "stay_in_bounds"} <= set(desc.schema.inputs)
        assert "yaw" in desc.schema.outputs
    if name.endswith("reeds_shepp"):
        assert "directions" in desc.schema.outputs
    if name.endswith("closed_loop_rrt_star"):
        assert {"v", "time", "accel", "steer", "travel_time",
                "reference_path"} <= set(desc.schema.outputs)


def test_lqr_planner_registered_with_schema(tool_registry):
    desc = tool_registry.get("sampling-planning.lqr_planner")
    assert {"start", "goal", "dt", "riccati"} <= set(desc.schema.inputs)
    assert {"found", "path", "length", "iterations", "gain", "reason"} <= set(desc.schema.outputs)
    assert "sampler" in tool_registry.get("sampling-planning.rrt").schema.inputs


def test_rrt_sobol_sampler_matches_upstream(tool_registry):
    scene = _rrt_scene()
    runs = [tool_registry.invoke("sampling-planning.rrt", None, seed=s, sampler="sobol", **scene)
            for s in range(40)]
    assert all(r["found"] for r in runs)  # upstream solved every seed too
    lengths = [r["length"] for r in runs]
    # Sobol samples are deterministic, so even the extremes agree.
    assert min(lengths) == pytest.approx(UPSTREAM_SOBOL_MIN, abs=2e-3)
    assert max(lengths) == pytest.approx(UPSTREAM_SOBOL_MAX, abs=2e-3)
    assert statistics.fmean(lengths) == pytest.approx(UPSTREAM_SOBOL_MEAN, rel=0.01)
    assert all(_clearance(r["path"], scene["obstacles"], 0.8) > 0 for r in runs)
    # The option is opt-in: the default sampler is still the uniform one.
    plain = tool_registry.invoke("sampling-planning.rrt", None, seed=0, **scene)
    assert plain == tool_registry.invoke("sampling-planning.rrt", None, seed=0,
                                         sampler="uniform", **scene)
    assert plain["path"] != runs[0]["path"]
    with pytest.raises(ValueError):
        tool_registry.invoke("sampling-planning.rrt", None, sampler="halton", **scene)


def test_rrt_dubins_reproduces_upstream(tool_registry):
    _check_lengths(tool_registry, "sampling-planning.rrt_dubins", _dubins_scene(),
                   UPSTREAM_RRT_DUBINS, max_iter=100, stay_in_bounds=False)


def test_rrt_star_dubins_reproduces_upstream(tool_registry):
    _check_lengths(tool_registry, "sampling-planning.rrt_star_dubins", _dubins_scene(),
                   UPSTREAM_RRT_STAR_DUBINS, max_iter=60, stay_in_bounds=False)
    # Rewiring pays: shorter than plain Dubins RRT on the same draws.
    assert (statistics.fmean(v for v in UPSTREAM_RRT_STAR_DUBINS.values() if v)
            < statistics.fmean(v for v in UPSTREAM_RRT_DUBINS.values() if v))


def test_rrt_star_reeds_shepp_reproduces_upstream(tool_registry):
    _check_lengths(tool_registry, "sampling-planning.rrt_star_reeds_shepp", _rs_scene(),
                   UPSTREAM_RRT_STAR_RS, max_iter=40, stay_in_bounds=False)


@pytest.mark.parametrize("name", CURVE_TOOLS)
def test_curve_path_is_drivable_and_collision_free(tool_registry, name):
    scene = NEW_SCENES[name]()
    out = tool_registry.invoke(name, None, **scene)
    assert out["found"] and out["reason"] == "ok" and out["iterations"] == scene["max_iter"]
    path, yaw = out["path"], out["yaw"]
    assert len(path) == len(yaw) > 2
    # End poses are hit exactly (headings up to rounding).
    assert path[0] == scene["start"][:2] and path[-1] == scene["goal"][:2]
    assert yaw[0] == pytest.approx(scene["start"][2], abs=1e-9)
    assert abs(_wrap(yaw[-1] - scene["goal"][2])) < 1e-6
    assert _clearance(path, scene["obstacles"], 0.0) > 0
    assert _in_bounds(path, scene["bounds"])  # stay_in_bounds defaults to True
    assert out["length"] == pytest.approx(_length(path))
    assert out["length"] >= math.dist(path[0], path[-1])
    directions = out.get("directions", [1] * len(path))
    assert len(directions) == len(path) and set(directions) <= {1, -1}
    # Sample spacing: step_size, except that a Dubins segment's last gap may
    # be up to twice that (upstream's sampling loop).
    step = 0.2
    for i in range(len(path) - 1):
        ds = math.dist(path[i], path[i + 1])
        assert 0 < ds <= step + 1e-9
        # Curvature bound: the heading turns by at most curvature * arc.
        assert abs(_wrap(yaw[i + 1] - yaw[i])) <= 1.0 * ds * 1.01 + 1e-9
        # The car moves along its heading (backwards where direction is -1).
        heading = math.atan2(path[i + 1][1] - path[i][1], path[i + 1][0] - path[i][0])
        if directions[i + 1] == -1:
            heading += math.pi
        assert abs(_wrap(heading - yaw[i])) <= 0.5 * ds * 1.01 + 1e-6
    if name.endswith("dubins"):
        assert set(directions) == {1}


def test_curve_planners_respect_curvature_and_radius(tool_registry):
    scene = dict(_dubins_scene(), bounds=[-6.0, -6.0, 18.0, 18.0], max_iter=80,
                 curvature=0.5, robot_radius=0.3)
    out = next(o for o in (tool_registry.invoke("sampling-planning.rrt_star_dubins", None,
                                                seed=s, **scene) for s in range(6))
               if o["found"])
    assert _clearance(out["path"], scene["obstacles"], 0.3) > 0
    turns = [abs(_wrap(b - a)) / math.dist(p, q)
             for a, b, p, q in zip(out["yaw"], out["yaw"][1:], out["path"], out["path"][1:],
                                   strict=False)]
    assert max(turns) == pytest.approx(0.5, rel=0.01)  # turns at the limit, never beyond
    # A wider turning circle cannot give a shorter path than the straight line.
    assert out["length"] > math.dist(scene["start"][:2], scene["goal"][:2])


def test_reeds_shepp_reverses_where_dubins_cannot(tool_registry):
    # Goal 2 m behind the car: Reeds-Shepp backs up, Dubins must loop round.
    kw = dict(start=[5.0, 5.0, 0.0], goal=[3.0, 5.0, 0.0], obstacles=[],
              bounds=[0.0, 0.0, 10.0, 10.0], max_iter=30, seed=0)
    rs = tool_registry.invoke("sampling-planning.rrt_star_reeds_shepp", None, **kw)
    dubins = tool_registry.invoke("sampling-planning.rrt_star_dubins", None,
                                  goal_sample_rate=50, **kw)
    assert rs["found"] and dubins["found"]
    assert -1 in rs["directions"]
    assert dubins["length"] > 2 * math.pi  # more than a full turning circle
    assert 2.0 <= rs["length"] < 0.75 * dubins["length"]


def test_goal_yaw_pi_needs_wrapped_check(tool_registry):
    scene = dict(_dubins_scene(), goal=[10.0, 10.0, math.pi], max_iter=100)
    name = "sampling-planning.rrt_dubins"
    upstream = [tool_registry.invoke(name, None, seed=s, yaw_check="upstream",
                                     stay_in_bounds=False, **scene) for s in range(10)]
    assert sum(r["found"] for r in upstream) == UPSTREAM_RRT_DUBINS_YAW_PI_SOLVED
    wrapped = [tool_registry.invoke(name, None, seed=s, **scene) for s in range(10)]
    solved = [r for r in wrapped if r["found"]]
    assert len(solved) >= 5
    assert all(abs(_wrap(r["yaw"][-1] - math.pi)) < 1e-6 for r in solved)
    assert all(r["path"][-1] == [10.0, 10.0] for r in solved)


@pytest.mark.parametrize("query", sorted(UPSTREAM_LQR))
def test_lqr_planner_upstream_mode_is_exact(tool_registry, query):
    sx, sy, gx, gy = query
    n, length, second, last = UPSTREAM_LQR[query]
    out = tool_registry.invoke("sampling-planning.lqr_planner", None, start=[sx, sy],
                               goal=[gx, gy], riccati="upstream")
    assert out["found"] and out["reason"] == "ok"
    assert out["gain"] == pytest.approx(UPSTREAM_LQR_GAIN, abs=1e-12)
    assert len(out["path"]) == n and out["iterations"] == n - 1
    assert out["length"] == pytest.approx(length, rel=1e-12)
    assert out["path"][0] == [sx, sy]
    assert out["path"][1] == pytest.approx(second, abs=1e-12)
    assert out["path"][-1] == pytest.approx(last, abs=1e-12)


def _lqr_cost(gain, dt=0.1, steps=60):
    """Infinite-horizon cost sum(x'x + u'u) of u = -gain . x on upstream's
    model, summed over the two unit initial states."""
    total = 0.0
    for x, y in ((1.0, 0.0), (0.0, 1.0)):
        for _ in range(steps):
            u = -(gain[0] * x + gain[1] * y)
            total += x * x + y * y + u * u
            x, y = dt * x + y, dt * y + u
    return total


def test_lqr_planner_default_gain_is_optimal(tool_registry):
    out = tool_registry.invoke("sampling-planning.lqr_planner", None, start=[0.0, 0.0],
                               goal=[6.0, 7.0])
    assert out["found"] and out["path"][0] == [0.0, 0.0]
    assert math.dist(out["path"][-1], [6.0, 7.0]) <= 0.1
    assert all(math.dist(p, [6.0, 7.0]) > 0.1 for p in out["path"][:-1])
    assert out["length"] == pytest.approx(_length(out["path"]))
    gain = out["gain"]
    best = _lqr_cost(gain)
    # Ground truth: the LQR gain minimises the quadratic cost, so every
    # perturbation costs more — including upstream's element-wise "solution".
    for dk in ((1e-3, 0.0), (-1e-3, 0.0), (0.0, 1e-3), (0.0, -1e-3)):
        assert _lqr_cost([gain[0] + dk[0], gain[1] + dk[1]]) > best
    assert _lqr_cost(UPSTREAM_LQR_GAIN) > best
    assert gain != pytest.approx(UPSTREAM_LQR_GAIN, abs=1e-3)


def test_lqr_planner_clean_exit_and_errors(tool_registry):
    out = tool_registry.invoke("sampling-planning.lqr_planner", None, start=[0.0, 0.0],
                               goal=[60.0, 70.0], max_time=0.15)
    assert not out["found"] and out["path"] == [] and "goal_dist" in out["reason"]
    for bad in (dict(dt=0.0), dict(goal_dist=0.0), dict(riccati="exact"), dict(max_time=-1.0),
                dict(goal=[1.0, 2.0, 3.0])):
        with pytest.raises(ValueError):
            tool_registry.invoke("sampling-planning.lqr_planner", None,
                                 **dict(dict(start=[0.0, 0.0], goal=[1.0, 1.0]), **bad))


def test_lqr_rrt_star_length_in_upstream_band(tool_registry):
    scene = _lqr_scene()
    runs = [tool_registry.invoke("sampling-planning.lqr_rrt_star", None, seed=s, max_iter=100,
                                 riccati="upstream", stay_in_bounds=False, **scene)
            for s in range(6)]
    solved = [r for r in runs if r["found"]]
    assert len(solved) >= 3  # upstream: 22 of 30
    lo, hi = UPSTREAM_LQR_RRT_STAR_BAND
    assert all(0.95 * lo <= r["length"] <= 1.05 * hi for r in solved)
    for r in solved:
        assert r["path"][0] == scene["start"] and r["path"][-1] == scene["goal"]
        assert _clearance(r["path"], scene["obstacles"], 0.0) > 0


@pytest.mark.parametrize("name", NEW_POINT_TOOLS)
def test_new_point_planners_find_collision_free_path(tool_registry, name):
    scene = NEW_SCENES[name]()
    out = tool_registry.invoke(name, None, **scene)
    assert out["found"] and out["reason"] == "ok" and out["iterations"] > 0
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert _clearance(out["path"], scene["obstacles"], 0.0) > 0
    assert _in_bounds(out["path"], scene["bounds"])
    assert out["length"] == pytest.approx(_length(out["path"]))
    assert out["length"] >= math.dist(scene["start"], scene["goal"])


def test_bit_star_reproduces_upstream(tool_registry):
    name = "sampling-planning.batch_informed_rrt_star"
    _check_lengths(tool_registry, name, _bit_scene(), UPSTREAM_BIT_40, max_iter=40)
    _check_lengths(tool_registry, name, _bit_scene(), UPSTREAM_BIT_80)  # default max_iter=80


def test_bit_star_radius_and_smoothing(tool_registry):
    name = "sampling-planning.batch_informed_rrt_star"
    scene = dict(_bit_scene(), robot_radius=0.3, max_iter=150)
    out = next(o for o in (tool_registry.invoke(name, None, seed=s, **scene) for s in range(6))
               if o["found"])
    assert out["iterations"] == 150
    assert _clearance(out["path"], scene["obstacles"], 0.3) > 0
    # Seed 4 of the demo is upstream's 31 m detour; shortcutting repairs it.
    raw = tool_registry.invoke(name, None, seed=4, **_bit_scene())
    smooth = tool_registry.invoke(name, None, seed=4, smooth=True, **_bit_scene())
    direct = math.dist(scene["start"], scene["goal"])
    assert direct <= smooth["length"] < 0.5 * raw["length"]
    assert _clearance(smooth["path"], scene["obstacles"], 0.0) > 0


@pytest.mark.parametrize("seed", sorted(UPSTREAM_CLOSED_LOOP_TIME))
def test_closed_loop_rrt_star_matches_upstream_and_is_drivable(tool_registry, seed):
    scene = _closed_loop_scene()
    out = tool_registry.invoke("sampling-planning.closed_loop_rrt_star", None, seed=seed,
                               stay_in_bounds=False, **scene)
    assert out["found"] and out["reason"] == "ok" and out["iterations"] == 40
    dt, wheelbase = 0.05, 0.9
    # The port also records the state that passed the goal test: one dt more.
    assert out["travel_time"] == pytest.approx(UPSTREAM_CLOSED_LOOP_TIME[seed] + dt, abs=1e-6)
    path, yaw, v, t = out["path"], out["yaw"], out["v"], out["time"]
    n = len(path)
    assert n == len(yaw) == len(v) == len(t) == len(out["accel"]) == len(out["steer"])
    assert t[-1] == out["travel_time"] and t == pytest.approx([i * dt for i in range(n)])
    # Starts at rest on the start pose, ends within 0.5 m and 30 deg of the goal.
    assert path[0] == scene["start"][:2] and yaw[0] == scene["start"][2] and v[0] == 0.0
    assert math.dist(path[-1], scene["goal"][:2]) <= 0.5
    assert all(math.dist(p, scene["goal"][:2]) > 0.5 for p in path[:-1])
    assert abs(_wrap(yaw[-1] - scene["goal"][2])) < math.radians(30.0)
    assert _clearance(path, scene["obstacles"], 0.0) > 0
    assert out["length"] == pytest.approx(_length(path))
    # Limits of the car model and its kinematics, step by step.
    assert max(abs(s) for s in out["steer"]) <= math.radians(40.0) + 1e-12
    assert max(abs(a) for a in out["accel"]) <= 5.0 + 1e-12
    assert max(abs(s) for s in v) <= 10.0 / 3.6 + 1e-9
    for i in range(n - 1):
        assert path[i + 1][0] == pytest.approx(path[i][0] + v[i] * math.cos(yaw[i]) * dt)
        assert path[i + 1][1] == pytest.approx(path[i][1] + v[i] * math.sin(yaw[i]) * dt)
        assert v[i + 1] == pytest.approx(v[i] + out["accel"][i + 1] * dt)
        turn = v[i] / wheelbase * math.tan(out["steer"][i + 1]) * dt
        assert abs(_wrap(yaw[i + 1] - yaw[i] - turn)) < 1e-9
    # The tracked Reeds-Shepp reference joins the two poses and is free too.
    ref = out["reference_path"]
    assert ref[0] == scene["start"][:2] and ref[-1] == scene["goal"][:2]
    assert _clearance(ref, scene["obstacles"], 0.0) > 0


def test_closed_loop_rrt_star_from_another_start_pose(tool_registry):
    # Upstream always simulates from the origin; the port starts at ``start``.
    scene = dict(start=[2.0, 12.0, -math.pi / 2], goal=[10.0, 2.0, 0.0], max_iter=30,
                 obstacles=[[6.0, 7.0, 1.5]], bounds=[-2.0, -2.0, 15.0, 15.0])
    out = next(o for o in (tool_registry.invoke("sampling-planning.closed_loop_rrt_star", None,
                                                seed=s, **scene) for s in range(6))
               if o["found"])
    assert out["path"][0] == [2.0, 12.0] and out["yaw"][0] == pytest.approx(-math.pi / 2)
    assert math.dist(out["path"][-1], [10.0, 2.0]) <= 0.5
    assert _clearance(out["path"], scene["obstacles"], 0.0) > 0
    assert _in_bounds(out["path"], scene["bounds"])


@pytest.mark.parametrize("name", POSE_TOOLS + NEW_POINT_TOOLS)
def test_new_planners_seed_makes_it_deterministic(tool_registry, name):
    scene = NEW_SCENES[name]()
    first = tool_registry.invoke(name, None, **scene)
    assert first["found"]
    assert tool_registry.invoke(name, None, **scene) == first


@pytest.mark.parametrize("name", POSE_TOOLS + NEW_POINT_TOOLS)
def test_new_planners_clean_exits(tool_registry, name):
    pose = name in POSE_TOOLS

    def at(x, y):
        return [x, y, 0.0] if pose else [x, y]

    kw = dict(obstacles=[[5.0, 5.0, 1.0]], bounds=[0, 0, 10, 10], robot_radius=0.5, seed=0)
    out = tool_registry.invoke(name, None, start=at(5.0, 6.2), goal=at(9.0, 9.0), **kw)
    assert not out["found"] and "start" in out["reason"] and out["iterations"] == 0
    assert out["path"] == [] and out["length"] == 0.0
    out = tool_registry.invoke(name, None, start=at(1.0, 1.0), goal=at(5.0, 5.0), **kw)
    assert not out["found"] and "goal" in out["reason"]
    out = tool_registry.invoke(name, None, start=at(1.0, 1.0), goal=at(20.0, 5.0), **kw)
    assert not out["found"] and "outside" in out["reason"]
    # Goal walled in by a ring of discs: the budget runs out, nothing raises.
    ring = [[5 + 2 * math.cos(a), 5 + 2 * math.sin(a), 0.8]
            for a in [i * math.pi / 4 for i in range(8)]]
    out = tool_registry.invoke(name, None, start=at(1.0, 1.0), goal=at(5.0, 5.0),
                               obstacles=ring, bounds=[0, 0, 10, 10], max_iter=25, seed=0)
    assert not out["found"] and out["path"] == [] and out["iterations"] == 25
    assert out["reason"] == "no path found within 25 iterations"
    if pose:
        assert out["yaw"] == []


def test_new_planners_invalid_arguments_raise(tool_registry):
    for name in POSE_TOOLS:
        kw = dict(start=[0.0, 0.0, 0.0], goal=[5.0, 5.0, 0.0], obstacles=[[2.0, 2.0, 0.5]],
                  bounds=[-2, -2, 8, 8])
        for bad in (dict(start=[0.0, 0.0]), dict(curvature=0.0), dict(step_size=0.0),
                    dict(max_iter=0), dict(bounds=[0, 0, 10]), dict(robot_radius=-1.0),
                    dict(obstacles=[[2.0, 2.0]]), dict(yaw_check="mod"),
                    dict(connect_circle_dist=0.0) if "star" in name
                    else dict(goal_sample_rate=101)):
            with pytest.raises(ValueError):
                tool_registry.invoke(name, None, **dict(kw, **bad))
    kw = dict(start=[0.0, 0.0], goal=[5.0, 5.0], obstacles=[[2.0, 2.0, 0.5]],
              bounds=[-2, -2, 8, 8])
    for name, cases in {
        "sampling-planning.lqr_rrt_star": (dict(step_size=1.5), dict(riccati="x"),
                                           dict(max_iter=0), dict(goal_sample_rate=-1),
                                           dict(start=[0.0, 0.0, 0.0])),
        "sampling-planning.batch_informed_rrt_star": (dict(max_iter=0), dict(batch_size=1),
                                                      dict(connect_radius=0.0),
                                                      dict(bounds=[8, -2, -2, 8]),
                                                      dict(obstacles=[[2.0, 2.0, -0.5]])),
    }.items():
        for bad in cases:
            with pytest.raises(ValueError):
                tool_registry.invoke(name, None, **dict(kw, **bad))
    with pytest.raises(ValueError):
        tool_registry.invoke("sampling-planning.closed_loop_rrt_star", None,
                             start=[0.0, 0.0, 0.0], goal=[5.0, 5.0, 0.0], obstacles=[],
                             bounds=[-2, -2, 8, 8], max_steer=2.0)
