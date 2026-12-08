"""Unit tests for the planning-planar-paths skill bundle."""

import math

import pytest
from gap.testing import FakeContext
from gap_core.errors import PlanningFailed

WALL = [[5.0, float(y)] for y in range(0, 8)]  # wall with a gap at the top
SCENE = dict(start=[1.0, 1.0], goal=[9.0, 1.0], obstacles=WALL,
             resolution=0.5, robot_radius=0.8, bounds=[0, 0, 10, 10])


@pytest.fixture
def script(skills_registry):
    return skills_registry.get("planning-planar-paths").canonical_scripts["plan_smooth_path"].module


class RealToolContext:
    """Dispatches ``ctx.tool`` to the registry's real tools (integration)."""

    def __init__(self, tool_registry):
        self._reg = tool_registry
        self.calls = []

    def tool(self, name, **kwargs):
        self.calls.append(name)
        return self._reg.invoke(name, None, **kwargs)


def test_plans_and_smooths_with_real_tools(script, tool_registry):
    ctx = RealToolContext(tool_registry)
    out = script.run(ctx, **SCENE)
    assert ctx.calls == ["grid-planning.a_star", "curve-paths.cubic_spline"]
    assert out["smoothed"]
    assert math.dist(out["path"][0], SCENE["start"]) < 1e-6
    assert math.dist(out["path"][-1], SCENE["goal"]) < 0.11  # within one ds
    assert len(out["path"]) == len(out["yaw"]) == len(out["curvature"])
    assert out["clearance"] > SCENE["robot_radius"]
    assert out["path_length"] > math.dist(SCENE["start"], SCENE["goal"])
    assert max(p[1] for p in out["path"]) > 7.0  # it went over the wall


def test_falls_back_to_polyline_when_spline_cuts_a_corner(script):
    route = {"found": True, "reason": "ok", "length": 4.0, "expanded": 3,
             "path": [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]}
    spline = {"path": [[0.0, 0.0], [1.6, 0.4], [2.0, 2.0]], "yaw": [0.0, 0.8, 1.57],
              "curvature": [0.0, 1.0, 0.0], "s": [0.0, 1.7, 3.4], "length": 3.4}
    ctx = FakeContext({"grid-planning.a_star": route, "curve-paths.cubic_spline": spline})
    out = script.run(ctx, start=[0.0, 0.0], goal=[2.0, 2.0], obstacles=[[1.5, 0.5]],
                     robot_radius=0.4)
    assert not out["smoothed"]
    assert out["path"] == route["path"]
    assert out["yaw"] == pytest.approx([0.0, math.pi / 2, math.pi / 2])
    assert out["path_length"] == pytest.approx(4.0)
    assert out["clearance"] > 0.4


def test_no_route_raises_planning_failed(script):
    ctx = FakeContext({"grid-planning.theta_star": {
        "found": False, "path": [], "length": 0.0, "expanded": 7,
        "reason": "no path: goal is unreachable from start"}})
    with pytest.raises(PlanningFailed, match="unreachable"):
        script.run(ctx, start=[0.0, 0.0], goal=[1.0, 1.0], obstacles=[], planner="theta_star")
    assert ctx.call_count("curve-paths.cubic_spline") == 0


def test_unknown_planner_is_rejected(script):
    with pytest.raises(ValueError):
        script.run(FakeContext({}), start=[0, 0], goal=[1, 1], obstacles=[], planner="rrt")
