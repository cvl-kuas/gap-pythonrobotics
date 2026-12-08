"""Unit tests for the roadmap-planning tool bundle (CPU-only)."""

import math

import numpy as np
import pytest

VISIBILITY = "roadmap-planning.visibility_road_map"
VORONOI = "roadmap-planning.voronoi_road_map"

# --- measured by running PythonRobotics on its own demo scenes -------------
#: visibility_road_map.py main(): path length [m], waypoints, road-map nodes.
UPSTREAM_VIS_LENGTH = 73.44098550856074
UPSTREAM_VIS_PATH = [[10.0, 10.0], [11.6909871838213, 33.74839087907933],
                     [34.2532540417602, 42.37134443940433],
                     [38.851235397263196, 54.86624494733865], [50.0, 50.0]]
UPSTREAM_VIS_NODES = 13
#: same scene with expand_distance 1.0 and 2.5.
UPSTREAM_VIS_LENGTH_BY_EXPAND = {1.0: 63.967072089653136, 2.5: 66.55845476329154}
#: voronoi_road_map.py main(): path length [m], waypoints, road-map nodes.
UPSTREAM_VOR_LENGTH = 144.24503729172085
UPSTREAM_VOR_WAYPOINTS = 34
UPSTREAM_VOR_NODES = 240
#: VoronoiRoadMapPlanner on LATTICE_SCENE (robot radius 1.0): its path is
#: 21.39 m long, 4 waypoints, and passes 0.874 m from an obstacle point.
UPSTREAM_LATTICE_LENGTH = 21.389094423314805
UPSTREAM_LATTICE_CLEARANCE = 0.8744746321952059

LATTICE_SCENE = dict(
    start=[-1.0, -1.0], goal=[13.0, 13.0], robot_radius=1.0,
    obstacles=[[0.0, 1.0], [0.0, 5.0], [1.0, 2.0], [2.0, 4.0], [3.0, 12.0], [5.0, 2.0],
               [5.0, 4.0], [7.0, 5.0], [7.0, 6.0], [8.0, 10.0], [8.0, 11.0], [9.0, 4.0],
               [11.0, 3.0], [12.0, 3.0]])


def _vis_scene():
    """The demo scene of PythonRobotics' visibility_road_map.py."""
    return dict(start=[10.0, 10.0], goal=[50.0, 50.0], expand_distance=5.0, obstacles=[
        [[20.0, 20.0], [30.0, 20.0], [15.0, 30.0]],
        [[40.0, 50.0], [45.0, 40.0], [50.0, 20.0], [40.0, 40.0]],
        [[20.0, 40.0], [30.0, 45.0], [30.0, 60.0], [20.0, 50.0]]])


def _vor_scene():
    """The demo scene of PythonRobotics' voronoi_road_map.py."""
    pts = [[float(i), 0.0] for i in range(60)]
    pts += [[60.0, float(i)] for i in range(60)]
    pts += [[float(i), 60.0] for i in range(61)]
    pts += [[0.0, float(i)] for i in range(61)]
    pts += [[20.0, float(i)] for i in range(40)]
    pts += [[40.0, 60.0 - i] for i in range(40)]
    return dict(start=[10.0, 10.0], goal=[50.0, 50.0], obstacles=pts, robot_radius=5.0)


def _point_segment(p, a, b):
    p, a, b = (np.asarray(v, dtype=float) for v in (p, a, b))
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-300), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _clearance_to_points(path, points):
    return min(_point_segment(o, a, b) for a, b in zip(path, path[1:], strict=False)
               for o in points)


def _proper_crossing(a, b, c, d):
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def _clearance_to_polygons(path, polygons):
    best = math.inf
    for a, b in zip(path, path[1:], strict=False):
        for poly in polygons:
            for c, d in zip(poly, poly[1:] + poly[:1], strict=False):
                if _proper_crossing(a, b, c, d):
                    return 0.0
                best = min(best, _point_segment(a, c, d), _point_segment(b, c, d),
                           _point_segment(c, a, b), _point_segment(d, a, b))
    return best


def _length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False))


@pytest.mark.parametrize("name", [VISIBILITY, VORONOI])
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert {"start", "goal", "obstacles"} <= set(desc.schema.inputs)
    assert {"found", "path", "length", "n_nodes", "reason"} <= set(desc.schema.outputs)


# --- visibility road map ---------------------------------------------------

@pytest.mark.parametrize("node_tolerance", [0.0, 0.1])
def test_visibility_matches_upstream(tool_registry, node_tolerance):
    out = tool_registry.invoke(VISIBILITY, None, node_tolerance=node_tolerance, **_vis_scene())
    assert out["found"] and out["reason"] == "ok"
    assert out["length"] == pytest.approx(UPSTREAM_VIS_LENGTH)
    assert out["n_nodes"] == UPSTREAM_VIS_NODES
    np.testing.assert_allclose(out["path"], UPSTREAM_VIS_PATH, atol=1e-9)


@pytest.mark.parametrize("expand", [1.0, 2.5])
def test_visibility_expand_distance_matches_upstream(tool_registry, expand):
    scene = dict(_vis_scene(), expand_distance=expand)
    out = tool_registry.invoke(VISIBILITY, None, **scene)
    assert out["length"] == pytest.approx(UPSTREAM_VIS_LENGTH_BY_EXPAND[expand])


def test_visibility_path_is_collision_free_and_consistent(tool_registry):
    scene = _vis_scene()
    out = tool_registry.invoke(VISIBILITY, None, **scene)
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(_length(out["path"]))
    assert out["length"] >= math.dist(scene["start"], scene["goal"])
    assert _clearance_to_polygons(out["path"], scene["obstacles"]) > 0.0
    # Winding and explicit closure of the polygons do not matter.
    flipped = [list(reversed(p)) + [p[-1]] for p in scene["obstacles"]]
    again = tool_registry.invoke(VISIBILITY, None, **dict(scene, obstacles=flipped))
    assert again["length"] == pytest.approx(out["length"])


def test_visibility_min_clearance_is_respected(tool_registry):
    box = [[4.0, -3.0], [6.0, -3.0], [6.0, 3.0], [4.0, 3.0]]
    scene = dict(start=[0.0, 0.0], goal=[10.0, 0.0], obstacles=[box], expand_distance=2.0)
    base = tool_registry.invoke(VISIBILITY, None, **scene)
    # The offset is not a clearance: 2 m at the corner is 1.41 m from the sides.
    assert _clearance_to_polygons(base["path"], [box]) == pytest.approx(math.sqrt(2.0))
    out = tool_registry.invoke(VISIBILITY, None, min_clearance=1.0, **scene)
    assert out["found"] and out["length"] == pytest.approx(base["length"])
    out = tool_registry.invoke(VISIBILITY, None, min_clearance=1.9, **scene)
    assert not out["found"] and "not connected" in out["reason"]


def test_visibility_free_space_is_a_straight_line(tool_registry):
    out = tool_registry.invoke(VISIBILITY, None, start=[0.0, 0.0], goal=[3.0, 4.0],
                               obstacles=[], expand_distance=1.0)
    assert out["found"] and out["path"] == [[0.0, 0.0], [3.0, 4.0]]
    assert out["length"] == pytest.approx(5.0) and out["n_nodes"] == 2


def test_visibility_centimetre_scene_needs_exact_node_matching(tool_registry):
    # An 8 cm scene. PythonRobotics treats nodes within 0.1 m as one node; run
    # on this scene it returns the goal alone (measured: ([0.08], [0.0])).
    box = [[0.03, -0.02], [0.05, -0.02], [0.05, 0.02], [0.03, 0.02]]
    scene = dict(start=[0.0, 0.0], goal=[0.08, 0.0], obstacles=[box], expand_distance=0.005)
    out = tool_registry.invoke(VISIBILITY, None, **scene)
    assert out["found"] and len(out["path"]) == 4
    assert _clearance_to_polygons(out["path"], [box]) > 0.0
    assert 0.08 < out["length"] < 0.11
    # Upstream's tolerance: start already "is" the goal, straight through the box.
    upstream = tool_registry.invoke(VISIBILITY, None, node_tolerance=0.1, **scene)
    assert upstream["path"] == [[0.0, 0.0], [0.08, 0.0]]


def test_visibility_clean_failures(tool_registry):
    box = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    out = tool_registry.invoke(VISIBILITY, None, start=[5.0, 5.0], goal=[20.0, 5.0],
                               obstacles=[box], expand_distance=1.0)
    assert out == {"found": False, "path": [], "length": 0.0, "n_nodes": 6,
                   "reason": "start is inside an obstacle polygon"}
    out = tool_registry.invoke(VISIBILITY, None, start=[-5.0, 5.0], goal=[4.0, 5.0],
                               obstacles=[box], expand_distance=1.0)
    assert not out["found"] and "goal" in out["reason"]
    # The goal sits in a closed courtyard made of four overlapping walls.
    walls = [[[-10, -10], [10, -10], [10, -8], [-10, -8]], [[-10, 8], [10, 8], [10, 10], [-10, 10]],
             [[-10, -10], [-8, -10], [-8, 10], [-10, 10]], [[8, -10], [10, -10], [10, 10], [8, 10]]]
    out = tool_registry.invoke(VISIBILITY, None, start=[-20.0, 0.0], goal=[0.0, 0.0],
                               obstacles=walls, expand_distance=1.0)
    assert not out["found"] and "not connected" in out["reason"] and out["path"] == []


def test_visibility_invalid_arguments_raise(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke(VISIBILITY, None, start=[0, 0], goal=[1, 1],
                             obstacles=[[[0, 0], [1, 1]]], expand_distance=1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(VISIBILITY, None, start=[0, 0], goal=[1, 1],
                             obstacles=[], expand_distance=-1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(VISIBILITY, None, start=[0, 0, 0], goal=[1, 1],
                             obstacles=[], expand_distance=1.0)


# --- Voronoi road map ------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {},  # corrected defaults
    {"collision_check": "upstream", "node_tolerance": 0.1},  # PythonRobotics' rules
])
def test_voronoi_matches_upstream_demo(tool_registry, kwargs):
    scene = _vor_scene()
    out = tool_registry.invoke(VORONOI, None, **scene, **kwargs)
    assert out["found"] and out["reason"] == "ok"
    assert out["length"] == pytest.approx(UPSTREAM_VOR_LENGTH)
    assert len(out["path"]) == UPSTREAM_VOR_WAYPOINTS
    assert out["n_nodes"] == UPSTREAM_VOR_NODES
    assert out["path"][0] == scene["start"] and out["path"][-1] == scene["goal"]
    assert out["length"] == pytest.approx(_length(out["path"]))
    assert _clearance_to_points(out["path"], scene["obstacles"]) > scene["robot_radius"]


def test_voronoi_upstream_collision_check_reproduces_upstream_and_its_bug(tool_registry):
    out = tool_registry.invoke(VORONOI, None, collision_check="upstream", node_tolerance=0.1,
                               **LATTICE_SCENE)
    assert out["found"] and len(out["path"]) == 4
    assert out["length"] == pytest.approx(UPSTREAM_LATTICE_LENGTH)
    clearance = _clearance_to_points(out["path"], LATTICE_SCENE["obstacles"])
    assert clearance == pytest.approx(UPSTREAM_LATTICE_CLEARANCE)
    assert clearance < LATTICE_SCENE["robot_radius"]  # the robot would hit an obstacle


def test_voronoi_default_keeps_the_robot_radius(tool_registry):
    out = tool_registry.invoke(VORONOI, None, **LATTICE_SCENE)
    assert out["found"]
    clearance = _clearance_to_points(out["path"], LATTICE_SCENE["obstacles"])
    assert clearance > LATTICE_SCENE["robot_radius"]
    assert out["length"] > UPSTREAM_LATTICE_LENGTH  # the honest path is longer


def test_voronoi_few_obstacles_and_parameters(tool_registry):
    out = tool_registry.invoke(VORONOI, None, start=[0.0, 0.0], goal=[3.0, 4.0],
                               obstacles=[], robot_radius=1.0)
    assert out["found"] and out["path"] == [[0.0, 0.0], [3.0, 4.0]] and out["n_nodes"] == 2
    # A single point on the direct line blocks the only edge.
    out = tool_registry.invoke(VORONOI, None, start=[0.0, 0.0], goal=[10.0, 0.0],
                               obstacles=[[5.0, 0.2]], robot_radius=1.0)
    assert not out["found"] and "not connected" in out["reason"]
    # max_edge_len shorter than every useful edge disconnects the demo scene.
    out = tool_registry.invoke(VORONOI, None, max_edge_len=0.5, **_vor_scene())
    assert out == {"found": False, "path": [], "length": 0.0, "n_nodes": UPSTREAM_VOR_NODES,
                   "reason": out["reason"]}


def test_voronoi_clean_failures(tool_registry):
    scene = _vor_scene()
    out = tool_registry.invoke(VORONOI, None, **dict(scene, start=[2.0, 2.0]))
    assert not out["found"] and "start" in out["reason"] and out["path"] == []
    out = tool_registry.invoke(VORONOI, None, **dict(scene, goal=[40.0, 50.0]))
    assert not out["found"] and "goal" in out["reason"]
    # A ring of points around the goal that the robot cannot squeeze through.
    ring = [[50.0 + 6.0 * math.cos(a), 50.0 + 6.0 * math.sin(a)]
            for a in np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)]
    out = tool_registry.invoke(VORONOI, None, **dict(scene, robot_radius=1.0,
                                                    obstacles=scene["obstacles"] + ring))
    assert not out["found"] and "not connected" in out["reason"]


def test_voronoi_invalid_arguments_raise(tool_registry):
    kw = dict(start=[0.0, 0.0], goal=[1.0, 1.0], obstacles=[[5.0, 5.0]])
    with pytest.raises(ValueError):
        tool_registry.invoke(VORONOI, None, robot_radius=-1.0, **kw)
    with pytest.raises(ValueError):
        tool_registry.invoke(VORONOI, None, robot_radius=1.0, collision_check="fast", **kw)
    with pytest.raises(ValueError):
        tool_registry.invoke(VORONOI, None, robot_radius=1.0, n_neighbors=0, **kw)
    with pytest.raises(ValueError):
        tool_registry.invoke(VORONOI, None, robot_radius=0.0, collision_check="upstream", **kw)
    with pytest.raises(ValueError):
        tool_registry.invoke(VORONOI, None, start=[0.0, 0.0], goal=[1.0, 1.0],
                             obstacles=[[1.0, 2.0, 3.0]], robot_radius=1.0)
