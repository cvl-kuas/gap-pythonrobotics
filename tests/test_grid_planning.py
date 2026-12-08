"""Unit tests for the grid-planning tool bundle (CPU-only)."""

import math

import pytest

SEARCH_TOOLS = [
    "grid-planning.a_star",
    "grid-planning.dijkstra",
    "grid-planning.greedy_best_first",
    "grid-planning.breadth_first",
    "grid-planning.depth_first",
    "grid-planning.bidirectional_a_star",
    "grid-planning.theta_star",
]
ALL_TOOLS = SEARCH_TOOLS + ["grid-planning.potential_field"]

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
