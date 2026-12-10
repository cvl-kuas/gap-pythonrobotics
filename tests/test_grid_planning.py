"""Unit tests for the grid-planning tool bundle (CPU-only)."""

import math

import numpy as np
import pytest

SEARCH_TOOLS = [
    "grid-planning.a_star",
    "grid-planning.dijkstra",
    "grid-planning.greedy_best_first",
    "grid-planning.breadth_first",
    "grid-planning.depth_first",
    "grid-planning.bidirectional_a_star",
    "grid-planning.theta_star",
    "grid-planning.bidirectional_breadth_first",
]
ALL_TOOLS = SEARCH_TOOLS + [
    "grid-planning.potential_field",
    "grid-planning.a_star_variant",
    "grid-planning.d_star",
    "grid-planning.d_star_lite",
    "grid-planning.flow_field",
    "grid-planning.bug",
]

#: Path length [m] PythonRobotics' own A* and Dijkstra return for this scene.
UPSTREAM_OPTIMAL_LENGTH = 104.56854249492378


def _upstream_scene():
    """The demo scene of PythonRobotics' a_star.py: a walled box, two slits."""
    pts = [[i, -10.0] for i in range(-10, 60)]
    pts += [[60.0, i] for i in range(-10, 60)]
    pts += [[i, 60.0] for i in range(-10, 61)]
    pts += [[-10.0, i] for i in range(-10, 61)]
    pts += [[20.0, i] for i in range(-10, 40)]
    pts += [[40.0, 60.0 - i] for i in range(0, 40)]
    return dict(start=[10.0, 10.0], goal=[50.0, 50.0], obstacles=pts,
                resolution=2.0, robot_radius=1.0)


def _clear_of_obstacles(path, obstacles, radius):
    return all(math.dist(p, o) > radius for p in path for o in obstacles)


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert {"start", "goal", "obstacles"} <= set(desc.schema.inputs)
    assert {"found", "path", "length", "reason"} <= set(desc.schema.outputs)


@pytest.mark.parametrize("name", SEARCH_TOOLS)
def test_finds_collision_free_path(tool_registry, name):
    scene = _upstream_scene()
    out = tool_registry.invoke(name, None, **scene)
    assert out["found"] and out["reason"] == "ok"
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert _clear_of_obstacles(out["path"], scene["obstacles"], scene["robot_radius"])
    assert out["length"] >= math.dist(scene["start"], scene["goal"])


@pytest.mark.parametrize("name", ["grid-planning.a_star", "grid-planning.dijkstra"])
def test_optimal_planners_match_upstream(tool_registry, name):
    out = tool_registry.invoke(name, None, **_upstream_scene())
    assert out["length"] == pytest.approx(UPSTREAM_OPTIMAL_LENGTH)


def test_relative_quality_and_effort(tool_registry):
    scene = _upstream_scene()
    res = {n: tool_registry.invoke(n, None, **scene) for n in SEARCH_TOOLS}
    optimal = res["grid-planning.dijkstra"]["length"]
    # Any-angle paths are never longer than the grid optimum, and are sparse.
    assert res["grid-planning.theta_star"]["length"] <= optimal + 1e-9
    assert len(res["grid-planning.theta_star"]["path"]) < len(res["grid-planning.a_star"]["path"])
    for name in SEARCH_TOOLS:
        assert res[name]["length"] >= res["grid-planning.theta_star"]["length"] - 1e-9
    # The heuristic pays for itself.
    assert res["grid-planning.a_star"]["expanded"] < res["grid-planning.dijkstra"]["expanded"]


def test_four_connectivity_has_no_diagonals(tool_registry):
    out = tool_registry.invoke("grid-planning.a_star", None, connectivity=4, **_upstream_scene())
    assert out["found"]
    for a, b in zip(out["path"], out["path"][1:], strict=False):
        assert (a[0] == b[0]) != (a[1] == b[1])


@pytest.mark.parametrize("name", SEARCH_TOOLS)
def test_unreachable_goal_is_clean_exit(tool_registry, name):
    wall = [[5.0, float(y)] for y in range(0, 11)]
    out = tool_registry.invoke(name, None, start=[1.0, 5.0], goal=[9.0, 5.0], obstacles=wall,
                               resolution=1.0, robot_radius=0.8, bounds=[0, 0, 10, 10])
    assert out == {"found": False, "path": [], "length": 0.0,
                   "expanded": out["expanded"], "reason": out["reason"]}
    assert "unreachable" in out["reason"] and out["expanded"] > 0


def test_blocked_or_outside_endpoints(tool_registry):
    kw = dict(obstacles=[[5.0, 5.0]], resolution=1.0, robot_radius=1.0, bounds=[0, 0, 10, 10])
    out = tool_registry.invoke("grid-planning.a_star", None, start=[5.0, 5.0], goal=[9.0, 9.0], **kw)
    assert not out["found"] and "start" in out["reason"]
    out = tool_registry.invoke("grid-planning.a_star", None, start=[1.0, 1.0], goal=[5.0, 5.0], **kw)
    assert not out["found"] and "goal" in out["reason"]
    out = tool_registry.invoke("grid-planning.a_star", None, start=[1.0, 1.0], goal=[20.0, 5.0], **kw)
    assert not out["found"] and "outside" in out["reason"]


def _theta_scenes():
    """Random 20 m boxes with 25 scattered obstacle points (seeded)."""
    walls = ([[x, 0.0] for x in range(21)] + [[x, 20.0] for x in range(21)]
             + [[0.0, y] for y in range(21)] + [[20.0, y] for y in range(21)])
    for seed in range(12):
        rng = np.random.default_rng(seed)
        yield (rng.random((25, 2)) * 18 + 1).round(1).tolist() + walls


def _cells_crossed(path):
    pts = np.concatenate([np.linspace(a, b, 2000) for a, b in
                          zip(path[:-1], path[1:], strict=True)])
    return {tuple(c) for c in np.floor(pts + 0.5).astype(int).tolist()}


def test_theta_star_supercover_never_crosses_an_occupied_cell(tool_registry):
    # Found in gap-mobile's 3D port: the Bresenham line of sight skips cells the
    # segment crosses, so a shortcut can cut through an occupied (inflated) cell.
    # Upstream's check stays the default; "supercover" closes the gap.
    cut_default = checked = 0
    for obs in _theta_scenes():
        kw = dict(start=[2.0, 2.0], goal=[18.0, 18.0], obstacles=obs, resolution=1.0,
                  robot_radius=0.8)
        occupied = {(x, y) for x in range(21) for y in range(21)
                    if min(math.hypot(x - ox, y - oy) for ox, oy in obs) <= 0.8}
        out = tool_registry.invoke("grid-planning.theta_star", None, **kw)
        if not out["found"]:
            continue
        checked += 1
        cut_default += bool(_cells_crossed(out["path"]) & occupied)
        sc = tool_registry.invoke("grid-planning.theta_star", None, line_of_sight="supercover",
                                  **kw)
        assert sc["found"]
        assert not _cells_crossed(sc["path"]) & occupied
        astar = tool_registry.invoke("grid-planning.a_star", None, **kw)
        assert sc["length"] <= astar["length"] + 1e-9
    assert checked >= 8
    assert cut_default > 0  # upstream's line of sight does clip occupied cells
    with pytest.raises(ValueError):
        tool_registry.invoke("grid-planning.theta_star", None, start=[0, 0], goal=[1, 1],
                             obstacles=[[5, 5]], line_of_sight="dda")


def test_empty_map_needs_bounds_and_plans_straight(tool_registry):
    out = tool_registry.invoke("grid-planning.theta_star", None, start=[0.0, 0.0], goal=[4.0, 3.0],
                               obstacles=[], resolution=1.0, bounds=[0, 0, 5, 5])
    assert out["found"] and out["path"] == [[0.0, 0.0], [4.0, 3.0]]
    assert out["length"] == pytest.approx(5.0)


def test_invalid_arguments_raise(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke("grid-planning.a_star", None, start=[0, 0], goal=[1, 1],
                             obstacles=[[5, 5]], resolution=0.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("grid-planning.a_star", None, start=[0, 0], goal=[1, 1],
                             obstacles=[[5, 5]], connectivity=6)


def test_potential_field_reaches_goal(tool_registry):
    # The demo scene of PythonRobotics' potential_field_planning.py.
    out = tool_registry.invoke(
        "grid-planning.potential_field", None, start=[0.0, 10.0], goal=[30.0, 30.0],
        obstacles=[[15.0, 25.0], [5.0, 15.0], [20.0, 26.0], [25.0, 25.0]],
        resolution=0.5, robot_radius=5.0)
    assert out["found"] and out["reason"] == "ok"
    assert out["path"][0] == [0.0, 10.0]
    assert math.dist(out["path"][-1], [30.0, 30.0]) < 0.5


def test_potential_field_local_minimum_is_clean_exit(tool_registry):
    wall = [[5.0, y / 2.0] for y in range(-10, 11)]
    out = tool_registry.invoke("grid-planning.potential_field", None, start=[0.0, 0.0],
                               goal=[10.0, 0.0], obstacles=wall, resolution=0.5, robot_radius=3.0)
    assert not out["found"] and "oscillation" in out["reason"]
    assert out["path"]  # the partial descent is still reported


# --------------------------------------------------------------------------
# Planners added from DStar, DStarLite, a_star_variants, FlowField,
# BidirectionalBreadthFirstSearch and BugPlanning. Every UPSTREAM_* constant
# below was measured by running the PythonRobotics module on its own demo.
# --------------------------------------------------------------------------

SQRT2 = math.sqrt(2.0)


def _steps(path):
    return [math.dist(a, b) for a, b in zip(path, path[1:], strict=False)]


def _maze_walls():
    """Wall cells of the 51x51 maze of a_star_variants.py and flowfield.py."""
    cells = set()

    def vertical(x, y, n):
        cells.update((i, j) for i in (x, x + 1) for j in range(y, y + n))

    def horizontal(x, y, n):
        cells.update((i, j) for i in range(x, x + n) for j in (y, y + 1))

    vertical(0, 0, 50)
    vertical(48, 0, 50)
    horizontal(0, 0, 50)
    horizontal(0, 48, 50)
    for x, y, n in zip([10, 10, 10, 15, 20, 20, 30, 30, 35, 30, 40, 45],
                       [10, 30, 45, 20, 5, 40, 10, 40, 5, 40, 10, 25],
                       [10, 10, 5, 10, 10, 5, 20, 10, 25, 10, 35, 15], strict=True):
        vertical(x, y, n)
    for x, y, n in zip([35, 40, 15, 10, 45, 20, 10, 15, 25, 45, 10, 30, 10, 40],
                       [5, 10, 15, 20, 20, 25, 30, 35, 35, 35, 40, 40, 45, 45],
                       [10, 5, 10, 10, 5, 5, 10, 5, 10, 5, 10, 5, 5, 5], strict=True):
        horizontal(x, y, n)
    return cells


def _maze_scene(**extra):
    walls = [[float(x), float(y)] for x, y in sorted(_maze_walls())]
    # robot_radius=0 blocks exactly the wall cells, as upstream does.
    return dict(start=[5.0, 5.0], goal=[35.0, 45.0], obstacles=walls, resolution=1.0,
                robot_radius=0.0, bounds=[0, 0, 50, 50], **extra)


def _clear_of_cells(path, cells):
    """No segment passes through an obstacle cell: at every whole step along
    its longer axis, the cell nearest to the segment is free."""
    for a, b in zip(path, path[1:], strict=False):
        major = 0 if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else 1
        n = int(round(abs(b[major] - a[major])))
        for k in range(n + 1):
            x = a[0] + (b[0] - a[0]) * k / max(n, 1)
            y = a[1] + (b[1] - a[1]) * k / max(n, 1)
            if abs((x + y) % 1 - 0.5) < 1e-9:
                continue  # exactly between two cells
            if (round(x), round(y)) in cells:
                return False
    return True


# ---- bidirectional breadth-first -----------------------------------------

#: bidirectional_breadth_first_search.py on its demo: path length [m] and
#: number of distinct cells (upstream lists the meeting cell twice: 46).
UPSTREAM_BIBFS_LENGTH = 104.56854249492379
UPSTREAM_BIBFS_CELLS = 45


def test_bidirectional_breadth_first_matches_upstream(tool_registry):
    scene = _upstream_scene()
    out = tool_registry.invoke("grid-planning.bidirectional_breadth_first", None, **scene)
    assert out["length"] == pytest.approx(UPSTREAM_BIBFS_LENGTH)
    assert len(out["path"]) == UPSTREAM_BIBFS_CELLS
    bfs = tool_registry.invoke("grid-planning.breadth_first", None, **scene)
    assert out["expanded"] < bfs["expanded"]


# ---- A* variants ----------------------------------------------------------

#: a_star_variants.py on its maze: (path length [cells], waypoints, expanded).
UPSTREAM_VARIANTS = {
    "beam": (54.769552621700456, 45, 247),
    "iterative_deepening": (55.59797974644665, 45, 214),
    "dynamic_weighting": (79.45584412271569, 73, 115),
    "jump_point": (76.13020482793047, 21, 27),
}
#: Plain A* of the same upstream file on the same maze.
UPSTREAM_VARIANTS_PLAIN_ASTAR = 54.769552621700456
#: Upstream dynamic weighting with upper_bound_depth = 100, where its weight
#: goes negative: (path length, waypoints, expanded).
UPSTREAM_DW_NEGATIVE_WEIGHT = (364.0071426749371, 324, 1642)


@pytest.mark.parametrize("variant", sorted(UPSTREAM_VARIANTS))
def test_a_star_variants_match_upstream(tool_registry, variant):
    length, waypoints, expanded = UPSTREAM_VARIANTS[variant]
    scene = _maze_scene()
    out = tool_registry.invoke("grid-planning.a_star_variant", None, variant=variant,
                               numerics="upstream", **scene)
    assert out["found"] and out["reason"] == "ok"
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(length)
    assert (len(out["path"]), out["expanded"]) == (waypoints, expanded)


@pytest.mark.parametrize("variant", ["beam", "iterative_deepening", "dynamic_weighting"])
def test_grid_variants_are_collision_free_and_bounded(tool_registry, variant):
    scene = _maze_scene()
    out = tool_registry.invoke("grid-planning.a_star_variant", None, variant=variant, **scene)
    walls = _maze_walls()
    assert out["found"]
    assert not any((int(x), int(y)) in walls for x, y in out["path"])
    assert all(step <= SQRT2 + 1e-9 for step in _steps(out["path"]))
    assert out["length"] >= UPSTREAM_VARIANTS_PLAIN_ASTAR - 1e-9


def test_dynamic_weighting_weight_is_clamped_by_default(tool_registry):
    scene = _maze_scene(variant="dynamic_weighting")
    length, waypoints, expanded = UPSTREAM_DW_NEGATIVE_WEIGHT
    up = tool_registry.invoke("grid-planning.a_star_variant", None, upper_bound_depth=100,
                              numerics="upstream", **scene)
    assert up["length"] == pytest.approx(length)
    assert (len(up["path"]), up["expanded"]) == (waypoints, expanded)
    fixed = tool_registry.invoke("grid-planning.a_star_variant", None, upper_bound_depth=100,
                                 **scene)
    assert fixed["found"] and fixed["length"] < 0.3 * up["length"]
    # A weight that has decayed to 1 is plain A*: the optimum comes back.
    plain = tool_registry.invoke("grid-planning.a_star_variant", None, upper_bound_depth=1,
                                 **scene)
    assert plain["length"] == pytest.approx(UPSTREAM_VARIANTS_PLAIN_ASTAR)


def test_jump_point_corrected_stays_clear_where_upstream_clips(tool_registry):
    scene = _maze_scene(variant="jump_point")
    walls = _maze_walls()
    fixed = tool_registry.invoke("grid-planning.a_star_variant", None, **scene)
    assert fixed["found"] and _clear_of_cells(fixed["path"], walls)
    assert max(_steps(fixed["path"])) <= 5.0 + 1e-9  # max_corner
    # Any-angle over key points: no worse than a few percent off the grid optimum.
    assert math.dist(scene["start"], scene["goal"]) <= fixed["length"]
    assert fixed["length"] < 1.05 * UPSTREAM_VARIANTS_PLAIN_ASTAR
    up = tool_registry.invoke("grid-planning.a_star_variant", None, numerics="upstream", **scene)
    assert not _clear_of_cells(up["path"], walls)  # the upstream line-of-sight bug
    assert fixed["length"] < up["length"]


def test_a_star_variant_failures(tool_registry):
    wall = [[5.0, float(y)] for y in range(0, 11)]
    kw = dict(start=[1.0, 5.0], goal=[9.0, 5.0], obstacles=wall, resolution=1.0,
              robot_radius=0.8, bounds=[0, 0, 10, 10])
    for variant in UPSTREAM_VARIANTS:
        for numerics in ("corrected", "upstream"):
            out = tool_registry.invoke("grid-planning.a_star_variant", None, variant=variant,
                                       numerics=numerics, **kw)
            assert not out["found"] and out["path"] == [] and "unreachable" in out["reason"]
    # A beam of one cell loses the way round an obstacle that A* gets round.
    scene = _maze_scene(variant="beam")
    out = tool_registry.invoke("grid-planning.a_star_variant", None, beam_capacity=1, **scene)
    assert not out["found"] and "beam" in out["reason"]
    for bad in (dict(variant="theta"), dict(variant="beam", numerics="exact"),
                dict(variant="beam", beam_capacity=0),
                dict(variant="jump_point", max_corner=0.0)):
        with pytest.raises(ValueError):
            tool_registry.invoke("grid-planning.a_star_variant", None, **{**kw, **bad})


# ---- D* and D* Lite -------------------------------------------------------

#: dstar.py on its demo (new wall (5..20, 40) added after the first search):
#: driven length [m], distinct driven cells incl. the goal, modify() calls.
UPSTREAM_DSTAR = (127.98275605729681, 112, 31)
#: d_star_lite.py on its demo ("large rerouting" spoofed obstacles, row 3).
UPSTREAM_DSTAR_LITE = (136.26702730475876, 112, 1)
#: d_star_lite.py with its commented "Reroute" obstacles (row 7).
UPSTREAM_DSTAR_LITE_REROUTE = (118.56854249492372, 103, 1)
#: Both upstream planners on their scene with no new obstacle.
UPSTREAM_DSTAR_STATIC = (96.56854249492372, 81, 0)


def _dstar_scene():
    """dstar.py's map: the demo walls, of which its 100x100 map keeps x, y >= 0."""
    walls = [p for p in _upstream_scene()["obstacles"] if p[0] >= 0 and p[1] >= 0]
    return dict(start=[10.0, 10.0], goal=[50.0, 50.0], obstacles=walls, resolution=1.0,
                robot_radius=0.0, bounds=[0, 0, 99, 99])


def _dstar_lite_scene():
    return dict(_upstream_scene(), resolution=1.0, robot_radius=0.0)


DSTAR_NEW_WALL = [[float(i), 40.0, 0] for i in range(5, 21)]
DSTAR_LITE_NEW_WALLS = ([[float(i), 20.0, 4] for i in range(0, 21)]
                        + [[0.0, float(i), 4] for i in range(0, 20)])


def _driven_ok(out, scene, new):
    blocked = {(p[0], p[1]) for p in scene["obstacles"]} | {(p[0], p[1]) for p in new}
    assert out["path"][0] == scene["start"]
    assert not any((x, y) in blocked for x, y in out["path"][1:])
    assert all(0 < step <= SQRT2 + 1e-9 for step in _steps(out["path"]))


def test_d_star_matches_upstream(tool_registry):
    scene = _dstar_scene()
    out = tool_registry.invoke("grid-planning.d_star", None, new_obstacles=DSTAR_NEW_WALL, **scene)
    assert out["found"] and out["reason"] == "ok" and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(UPSTREAM_DSTAR[0])
    assert (len(out["path"]), out["replans"]) == UPSTREAM_DSTAR[1:]
    _driven_ok(out, scene, DSTAR_NEW_WALL)


def test_d_star_lite_matches_upstream(tool_registry):
    scene = _dstar_lite_scene()
    out = tool_registry.invoke("grid-planning.d_star_lite", None,
                               new_obstacles=DSTAR_LITE_NEW_WALLS, **scene)
    assert out["found"] and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(UPSTREAM_DSTAR_LITE[0])
    assert (len(out["path"]), out["replans"]) == UPSTREAM_DSTAR_LITE[1:]
    _driven_ok(out, scene, DSTAR_LITE_NEW_WALLS)
    # Reported after 4 moves: the robot drives 4 cells, then turns back.
    assert out["path"][4] == [10.0, 14.0] and out["path"][5] == [10.0, 13.0]

    reroute = [[40.0, float(i), 8] for i in range(10, 21)]
    out = tool_registry.invoke("grid-planning.d_star_lite", None, new_obstacles=reroute, **scene)
    assert out["length"] == pytest.approx(UPSTREAM_DSTAR_LITE_REROUTE[0])
    assert (len(out["path"]), out["replans"]) == UPSTREAM_DSTAR_LITE_REROUTE[1:]


@pytest.mark.parametrize("name,scene", [("grid-planning.d_star", _dstar_scene()),
                                        ("grid-planning.d_star_lite", _dstar_lite_scene())])
def test_replanners_without_new_obstacles_are_optimal(tool_registry, name, scene):
    out = tool_registry.invoke(name, None, **scene)
    assert out["found"] and out["replans"] == 0
    assert out["length"] == pytest.approx(UPSTREAM_DSTAR_STATIC[0])
    assert len(out["path"]) == UPSTREAM_DSTAR_STATIC[1]
    best = tool_registry.invoke("grid-planning.dijkstra", None, **scene)
    assert out["length"] == pytest.approx(best["length"])


@pytest.mark.parametrize("name", ["grid-planning.d_star", "grid-planning.d_star_lite"])
def test_replanners_clean_exits_and_bad_arguments(tool_registry, name):
    kw = dict(start=[1.0, 5.0], goal=[9.0, 5.0], obstacles=[[5.0, 0.0]], resolution=1.0,
              robot_radius=0.4, bounds=[0, 0, 10, 10])
    # A wall that closes the corridor after two moves: the robot stops short.
    wall = [[5.0, float(y), 2] for y in range(0, 11)]
    out = tool_registry.invoke(name, None, new_obstacles=wall, **kw)
    assert not out["found"] and "cut the goal off" in out["reason"]
    assert out["replans"] >= 1 and out["path"][0] == kw["start"] and len(out["path"]) >= 3
    assert all(p[0] < 5.0 for p in out["path"])
    # The same wall known from the start: nothing is driven.
    static = dict(kw, obstacles=[[5.0, float(y)] for y in range(0, 11)])
    out = tool_registry.invoke(name, None, **static)
    assert not out["found"] and "unreachable" in out["reason"] and out["replans"] == 0
    out = tool_registry.invoke(name, None, **dict(kw, start=[5.0, 0.0]))
    assert not out["found"] and out["path"] == [] and "start" in out["reason"]
    # An obstacle dropped on the robot or the goal is ignored, not fatal.
    out = tool_registry.invoke(name, None, new_obstacles=[[2.0, 5.0, 1], [9.0, 5.0, 1]], **kw)
    assert out["found"] and out["length"] == pytest.approx(8.0)
    for bad in ([[5.0, 5.0]], [[5.0, 5.0, -1]], [[5.0, 5.0, 1.5]]):
        with pytest.raises(ValueError):
            tool_registry.invoke(name, None, new_obstacles=bad, **kw)


# ---- flow field -----------------------------------------------------------

#: flowfield.py on its demo: path length [cells], cells on the path,
#: integration value at the start, number of cells that reach the goal and
#: the sum of their integration values.
UPSTREAM_FLOW = (58.76955262170045, 49, 644, 1658, 677367)


def _flow_scene():
    """flowfield.py's demo: the maze plus 'medium' (7) and 'hard' (20) ground."""
    zones = {}

    def vertical(x, y, n, cost):
        zones.update({(i, j): cost for i in (x, x + 1) for j in range(y, y + n)})

    def horizontal(x, y, n, cost):
        zones.update({(i, j): cost for i in range(x, x + n) for j in (y, y + 1)})

    vertical(10, 22, 8, 7)
    vertical(45, 20, 5, 7)
    for x, y, n in ((20, 35, 5), (30, 30, 7), (42, 38, 3), (47, 37, 1), (47, 38, 1)):
        horizontal(x, y, n, 7)
    for x, y, n in ((15, 45, 3), (20, 20, 5), (35, 35, 7)):
        vertical(x, y, n, 20)
    for x, y, n in ((30, 10, 5), (47, 37, 1), (47, 38, 1)):
        horizontal(x, y, n, 20)
    # Upstream paints ground over walls, which opens them; keep that scene.
    walls = [[float(x), float(y)] for x, y in sorted(_maze_walls() - set(zones))]
    return dict(start=[5.0, 5.0], goal=[35.0, 45.0], obstacles=walls, resolution=1.0,
                robot_radius=0.0, bounds=[0, 0, 49, 49],
                cost_zones=[[float(x), float(y), c] for (x, y), c in zones.items()])


def test_flow_field_matches_upstream(tool_registry):
    scene = _flow_scene()
    out = tool_registry.invoke("grid-planning.flow_field", None, **scene)
    length, cells, at_start, reachable, total = UPSTREAM_FLOW
    assert out["found"] and out["reason"] == "ok"
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(length) and len(out["path"]) == cells
    field, flow = out["integration_field"], out["flow"]
    assert field[5][5] == at_start and field[35][45] == 0.0 and flow[35][45] == [0, 0]
    values = [v for column in field for v in column if v >= 0]
    assert (len(values), sum(values), out["expanded"]) == (reachable, total, reachable)
    assert out["origin"] == [0.0, 0.0] and out["resolution"] == 1.0
    # Ground truth: walls carry no value, and every arrow leads strictly downhill.
    blocked = {(p[0], p[1]) for p in scene["obstacles"]}
    for ix, column in enumerate(field):
        for iy, value in enumerate(column):
            dx, dy = flow[ix][iy]
            if (ix, iy) in blocked:
                assert value == -1.0 and (dx, dy) == (0, 0)
            elif value > 0:
                assert 0 <= field[ix + dx][iy + dy] < value
    assert not any((x, y) in blocked for x, y in out["path"])


def test_flow_field_prefers_cheap_ground(tool_registry):
    kw = dict(start=[0.0, 2.0], goal=[8.0, 2.0], obstacles=[], resolution=1.0,
              bounds=[0, 0, 8, 4])
    plain = tool_registry.invoke("grid-planning.flow_field", None, **kw)
    assert plain["length"] == pytest.approx(8.0) and plain["integration_field"][0][2] == 8 * (10 + 1)
    mud = [[4.0, float(y), 100.0] for y in range(1, 5)]
    out = tool_registry.invoke("grid-planning.flow_field", None, cost_zones=mud, **kw)
    assert out["found"] and [4.0, 0.0] in out["path"] and out["length"] > 8.0


def test_flow_field_failures(tool_registry):
    wall = [[5.0, float(y)] for y in range(0, 11)]
    kw = dict(obstacles=wall, resolution=1.0, robot_radius=0.4, bounds=[0, 0, 10, 10])
    out = tool_registry.invoke("grid-planning.flow_field", None, start=[1.0, 5.0],
                               goal=[9.0, 5.0], **kw)
    assert not out["found"] and "unreachable" in out["reason"] and out["path"] == []
    assert out["integration_field"][1][5] == -1.0 and out["flow"][1][5] == [0, 0]
    assert out["integration_field"][8][5] == 11.0 and out["flow"][8][5] == [1, 0]
    out = tool_registry.invoke("grid-planning.flow_field", None, start=[1.0, 5.0],
                               goal=[5.0, 5.0], **kw)
    assert not out["found"] and "goal" in out["reason"] and out["integration_field"] == []
    for bad in (dict(cost_zones=[[1.0, 1.0]]), dict(cost_zones=[[1.0, 1.0, 0.0]]),
                dict(free_cost=0.0)):
        with pytest.raises(ValueError):
            tool_registry.invoke("grid-planning.flow_field", None, start=[1.0, 5.0],
                                 goal=[3.0, 5.0], **kw, **bad)


# ---- bug planners ---------------------------------------------------------

#: bug.py on its demo: (path length [cells], points in the path).
UPSTREAM_BUG = {
    "bug0": (203.02438661763955, 180),
    "bug1": (282.6624748486926, 270),
    "bug2": (280.01219330881975, 269),
}
#: Longest step in upstream's bug1 path: it drops the lap and jumps.
UPSTREAM_BUG1_JUMP = 2.23606797749979


def _bug_scene():
    blocks = [(20, 40, 20, 40), (60, 100, 40, 80), (120, 140, 80, 100), (80, 140, 0, 20),
              (0, 20, 60, 100), (20, 40, 80, 100), (120, 160, 40, 60)]
    cells = [[float(i), float(j)] for x0, x1, y0, y1 in blocks
             for i in range(x0, x1) for j in range(y0, y1)]
    return dict(start=[0.0, 0.0], goal=[167.0, 50.0], obstacles=cells, resolution=1.0,
                robot_radius=0.0)


@pytest.mark.parametrize("variant", sorted(UPSTREAM_BUG))
def test_bug_matches_upstream(tool_registry, variant):
    scene = _bug_scene()
    out = tool_registry.invoke("grid-planning.bug", None, variant=variant, lap="upstream", **scene)
    assert out["found"] and out["reason"] == "ok"
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(UPSTREAM_BUG[variant][0])
    assert len(out["path"]) == UPSTREAM_BUG[variant][1] == out["expanded"]
    blocked = {(p[0], p[1]) for p in scene["obstacles"]}
    assert not any((x, y) in blocked for x, y in out["path"])
    longest = max(_steps(out["path"]))
    if variant == "bug1":
        assert longest == pytest.approx(UPSTREAM_BUG1_JUMP)
    else:
        assert longest <= SQRT2 + 1e-9


def test_bug1_default_path_is_what_was_driven(tool_registry):
    scene = _bug_scene()
    out = tool_registry.invoke("grid-planning.bug", None, variant="bug1", **scene)
    assert out["found"] and out["path"][-1] == scene["goal"]
    assert all(0 < step <= SQRT2 + 1e-9 for step in _steps(out["path"]))
    # The laps are in: each of the two obstacles met is circled once more.
    assert out["length"] > 2 * UPSTREAM_BUG["bug1"][0]


def test_bug_failures(tool_registry):
    # The goal sits in a closed box: every variant ends in a dead end.
    box = [[float(x), float(y)] for x in range(6, 13) for y in range(-3, 4)
           if max(abs(x - 9), abs(y)) == 3]
    kw = dict(start=[0.0, 0.0], goal=[9.0, 0.0], obstacles=box, resolution=1.0,
              robot_radius=0.0)
    for variant in UPSTREAM_BUG:
        out = tool_registry.invoke("grid-planning.bug", None, variant=variant, **kw)
        assert not out["found"] and out["reason"].startswith("stuck")
        assert out["path"][0] == kw["start"] and len(out["path"]) > 5
        out = tool_registry.invoke("grid-planning.bug", None, variant=variant, max_steps=3, **kw)
        assert not out["found"] and out["reason"] == "max_steps reached"
    out = tool_registry.invoke("grid-planning.bug", None, variant="bug0",
                               **dict(kw, goal=[9.0, 3.0]))
    assert not out["found"] and out["path"] == [] and "goal" in out["reason"]
    for bad in (dict(variant="bug3"), dict(variant="bug1", lap="skip"),
                dict(variant="bug0", max_steps=0), dict(variant="bug0", resolution=0.0)):
        with pytest.raises(ValueError):
            tool_registry.invoke("grid-planning.bug", None, **{**kw, **bad})
