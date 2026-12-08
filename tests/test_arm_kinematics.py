"""Unit tests for the arm-kinematics tool bundle (CPU-only)."""

import hashlib
import json
import math

import numpy as np
import pytest

P = "arm-kinematics."
ALL_TOOLS = ["two_link_ik", "planar_fk", "planar_ik", "dh_fk", "dh_jacobian", "dh_ik",
             "joint_space_plan", "rrt_star_joint_plan"]

# --- Reference values measured by running PythonRobotics itself -------------

#: two_joint_arm(GOAL_TH=1e-12) from rest with l1 = l2 = 1: target → (theta1, theta2).
UPSTREAM_TWO_LINK = {
    (1.2, 0.8): (1.353395429767041, -1.5307856524397983),
    (0.5, -1.0): (-0.1295521671487649, -1.9551931012896657),
    (-0.3, 0.4): (0.8961813639350749, 2.636232143304788),
}
#: NLinkArm([1.0, 0.5, 0.75], [0.3, -0.7, 1.1]).points
UPSTREAM_PLANAR_POINTS = [[0.0, 0.0], [0.955336489125606, 0.29552020666133955],
                          [1.4158669861270485, 0.10081103550701431],
                          [1.9894986265904149, 0.5839743009352827]]
#: forward_kinematics([1] * 10, [0.1, 0.2, ..., 1.0])
UPSTREAM_PLANAR_FK_10 = [1.5407628901069705, 1.8715686983895914]
#: inverse_kinematics([1] * 10, zeros, goal=[5, 5]): "Solution found in 7 iterations."
UPSTREAM_PLANAR_IK = [-0.4314837729229776, -0.022804648961228045, 0.26978380981012323,
                      0.5020558261186019, 0.5755508049423446, 0.4466305152326736,
                      0.19031074068505868, -0.017181103106824056, -0.07288284202119416,
                      -0.03429937847268197]
UPSTREAM_PLANAR_IK_EE = [4.989416388703598, 4.999530166049141]

#: DH table of the 7-DOF arm in rrt_star_seven_joint_arm_control.py (Franka Panda).
PANDA = [[0.0, math.pi / 2, 0.0, 0.333], [0.0, -math.pi / 2, 0.0, 0.0],
         [0.0, math.pi / 2, 0.0825, 0.3160], [0.0, -math.pi / 2, -0.0825, 0.0],
         [0.0, math.pi / 2, 0.0, 0.3840], [0.0, math.pi / 2, 0.088, 0.0],
         [0.0, 0.0, 0.0, 0.107]]
Q = [0.1, -0.4, 0.3, -1.2, 0.5, 0.9, -0.2]
#: NLinkArm(PANDA) after set_joint_angles(Q): forward_kinematics()
UPSTREAM_DH_POSE = [0.5247454918753395, 0.25208682455542125, 0.5571885963064765,
                    -0.2435583621456101, -2.254303415647613, 2.1019324013877054]
#: ... transformation_matrix()
UPSTREAM_DH_TRANSFORM = [
    [0.5183643576945066, 0.4062933356994133, -0.7524786495563881, 0.5247454918753395],
    [0.7596449081891996, -0.6228775176847392, 0.18698452188649148, 0.25208682455542125],
    [-0.3927314682250252, -0.668542686243101, -0.6315161680722631, 0.5571885963064765],
    [0.0, 0.0, 0.0, 1.0]]
#: ... basic_jacobian()
UPSTREAM_DH_JACOBIAN = [
    [-0.25208682455542125, -0.223068587132778, -0.22347156929795575, 0.05737412120662555,
     -0.04089199395246818, 0.12921432913461744, -1.0408340855860843e-17],
    [0.5247454918753395, -0.022381513542532, 0.39645560492285387, -0.02501786602705805,
     0.10546451553468818, 0.04996624614933297, -1.3877787807814457e-17],
    [0.0, 0.5472906391138465, 0.07727629466721658, 0.38331300166274296,
     0.07995137251100093, 0.00017717797548356257, 6.938893903907228e-18],
    [0.0, 0.09983341664682815, 0.38747287263277136, 0.36620681413166883,
     0.9289316398513016, 0.2952114190674473, -0.7524786495563881],
    [0.0, -0.9950041652780258, 0.038876963617616646, -0.9233899150711248,
     0.37002337838083416, -0.7613795827233538, 0.18698452188649148],
    [1.0, 6.123233995736766e-17, 0.9210609940028851, -0.11508098899676861,
     -0.012988761865778117, -0.5771926446726393, -0.6315161680722631]]
#: NLinkArm(PANDA).forward_kinematics() with all joints at zero
UPSTREAM_DH_POSE_ZERO = [0.088, -1.310372075087668e-17, 0.9259999999999999,
                         -1.5707963267948966, 3.141592653589793, 1.5707963267948968]
#: inverse_kinematics(IK_TARGET) (500 fixed iterations) from IK_START: joints, then pose
IK_START = [0.0, -0.2, 0.0, -1.0, 0.0, 1.0, 0.0]
IK_TARGET = [0.4, 0.1, 0.5, 0.2, 1.0, -0.3]
UPSTREAM_DH_IK_Q = [0.4938438486428904, -2.378865921721364, 0.24645863866706563,
                    1.5884928744955418, 0.006951200055511277, -3.300352618628953,
                    2.6114828006454034]
UPSTREAM_DH_IK_POSE = [0.40082070608314085, 0.09934192024243158, 0.5013838445664902,
                       0.19886686669883774, 0.9741078329311988, -0.31880144252445364]

#: astar_torus on the demo scenes, M = 100, start cell (10, 50): route cell count and
#: sha1(repr([(i, j), ...])). Scene 1 is arm_obstacle_navigation.py with the goal moved
#: from (58, 56) — which collides — to its free neighbour (59, 56); scene 2 is
#: arm_obstacle_navigation_2.py unchanged.
SCENE_1 = dict(link_lengths=[1.0, 1.0],
               obstacles=[[1.75, 0.75, 0.6], [0.55, 1.5, 0.5], [0.0, -1.0, 0.25]])
SCENE_2 = dict(link_lengths=[0.5, 1.5],
               obstacles=[[1.75, 0.75, 0.6], [0.55, 1.5, 0.5], [0.0, -1.0, 0.7]])
UPSTREAM_ROUTES = [
    (SCENE_1, (59, 56), 126, "ad320ed8a28b86fa6dd46796db9fec5ab34257bc"),
    (SCENE_2, (58, 56), 227, "5f985fb7d7ac14e973fd6a884739137e6867549a"),
]
M = 100


def _cell_angles(cell):
    return [2 * math.pi * c / M - math.pi for c in cell]


def _cells(path):
    return [tuple(int(round((t + math.pi) * M / (2 * math.pi))) % M for t in q) for q in path]


def _link_clearance(lengths, q, obstacles):
    """Smallest (distance to link − radius) over both links and all circles."""
    pts = [np.zeros(2)]
    for i, length in enumerate(lengths):
        a = sum(q[:i + 1])
        pts.append(pts[-1] + length * np.array([math.cos(a), math.sin(a)]))
    worst = math.inf
    for a, b in zip(pts, pts[1:], strict=False):
        for x, y, r in obstacles:
            c = np.array([x, y])
            t = min(1.0, max(0.0, float((c - a) @ (b - a)) / float((b - a) @ (b - a))))
            worst = min(worst, float(np.linalg.norm(a + t * (b - a) - c)) - r)
    return worst


@pytest.fixture
def call(tool_registry):
    return lambda name, **kwargs: tool_registry.invoke(P + name, None, **kwargs)


# --- registration ------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(P + name)
    assert desc.summary
    assert desc.schema.inputs and desc.schema.outputs
    assert "kinematics" in desc.tags and "cpu" in desc.tags
    assert ("planning" in desc.tags) == (name in ("joint_space_plan", "rrt_star_joint_plan"))


# --- planar ------------------------------------------------------------------

@pytest.mark.parametrize("target", list(UPSTREAM_TWO_LINK))
def test_two_link_ik_matches_upstream(call, target):
    out = call("two_link_ik", target=list(target), link_lengths=[1.0, 1.0])
    assert out["reachable"] and out["reason"] == "ok"
    assert out["joint_angles"] == pytest.approx(UPSTREAM_TWO_LINK[target], abs=1e-9)


@pytest.mark.parametrize("elbow", ["auto", "positive", "negative"])
@pytest.mark.parametrize("target", [[1.2, 0.8], [-0.4, -1.3], [0.2, 0.9], [2.1, 0.0]])
def test_two_link_ik_round_trip(call, elbow, target):
    lengths = [1.4, 0.7]
    out = call("two_link_ik", target=target, link_lengths=lengths, elbow=elbow)
    assert out["reachable"]
    if elbow != "auto":
        assert (out["joint_angles"][1] >= 0) == (elbow == "positive") or out["joint_angles"][1] == 0
    fk = call("planar_fk", joint_angles=out["joint_angles"], link_lengths=lengths)
    assert fk["end_effector"] == pytest.approx(target, abs=1e-7)


def test_two_link_ik_unreachable_is_clean_exit(call):
    far = call("two_link_ik", target=[3.0, 4.0], link_lengths=[1.0, 1.0])
    assert not far["reachable"] and "beyond" in far["reason"]
    # closest pose: straight arm aimed at the target
    assert far["joint_angles"] == pytest.approx([math.atan2(4.0, 3.0), 0.0])
    near = call("two_link_ik", target=[0.1, 0.0], link_lengths=[1.0, 0.5])
    assert not near["reachable"] and "inner" in near["reason"]
    assert all(math.isfinite(a) for a in near["joint_angles"])
    tip = call("planar_fk", joint_angles=near["joint_angles"], link_lengths=[1.0, 0.5])
    assert tip["end_effector"] == pytest.approx([0.5, 0.0], abs=1e-12)


def test_planar_fk_matches_upstream(call):
    out = call("planar_fk", joint_angles=[0.3, -0.7, 1.1], link_lengths=[1.0, 0.5, 0.75])
    assert np.allclose(out["points"], UPSTREAM_PLANAR_POINTS, atol=1e-12)
    assert out["end_effector"] == out["points"][-1]
    out = call("planar_fk", joint_angles=[0.1 * (i + 1) for i in range(10)],
               link_lengths=[1.0] * 10)
    assert len(out["points"]) == 11 and out["points"][0] == [0.0, 0.0]
    assert out["end_effector"] == pytest.approx(UPSTREAM_PLANAR_FK_10, abs=1e-12)


def test_planar_ik_matches_upstream(call):
    out = call("planar_ik", target=[5.0, 5.0], link_lengths=[1.0] * 10, jacobian="upstream")
    assert out["converged"] and out["reason"] == "ok" and out["iterations"] == 7
    assert out["joint_angles"] == pytest.approx(UPSTREAM_PLANAR_IK, abs=1e-9)
    assert out["end_effector"] == pytest.approx(UPSTREAM_PLANAR_IK_EE, abs=1e-9)
    assert out["error"] == pytest.approx(math.dist(UPSTREAM_PLANAR_IK_EE, [5.0, 5.0]), abs=1e-9)


@pytest.mark.parametrize("target", [[5.0, 5.0], [-3.0, 6.0], [2.0, -1.0]])
def test_planar_ik_round_trip(call, target):
    lengths = [1.0] * 10
    out = call("planar_ik", target=target, link_lengths=lengths, tolerance=1e-6)
    assert out["converged"] and out["error"] < 1e-6 and out["iterations"] < 50
    assert all(-math.pi <= a < math.pi for a in out["joint_angles"])
    fk = call("planar_fk", joint_angles=out["joint_angles"], link_lengths=lengths)
    assert fk["end_effector"] == pytest.approx(target, abs=1e-6)
    assert fk["end_effector"] == pytest.approx(out["end_effector"], abs=1e-12)


def test_planar_ik_clean_exits(call):
    out = call("planar_ik", target=[11.0, 0.0], link_lengths=[1.0] * 10)
    assert not out["converged"] and "beyond" in out["reason"] and out["iterations"] == 0
    assert out["joint_angles"] == [0.0] * 10 and out["error"] == pytest.approx(1.0)
    out = call("planar_ik", target=[0.5, 0.0], link_lengths=[3.0, 1.0], tolerance=1e-3)
    assert not out["converged"] and "inner" in out["reason"]
    out = call("planar_ik", target=[1.0, 1.5], link_lengths=[1.0, 1.0, 1.0],
               joint_angles=[0.3, 0.3, 0.3], max_iter=1, tolerance=1e-9)
    assert not out["converged"] and "did not converge" in out["reason"]
    assert out["iterations"] == 1 and math.isfinite(out["error"])


# --- Denavit-Hartenberg ---------------------------------------------------------

def test_dh_fk_matches_upstream(call):
    out = call("dh_fk", dh_params=PANDA, joint_angles=Q)
    assert out["position"] + out["euler"] == pytest.approx(UPSTREAM_DH_POSE, abs=1e-12)
    assert np.allclose(out["transform"], UPSTREAM_DH_TRANSFORM, atol=1e-12)
    assert len(out["joint_positions"]) == 8
    assert out["joint_positions"][0] == [0.0, 0.0, 0.0]
    assert out["joint_positions"][1] == pytest.approx([0.0, 0.0, 0.333])
    assert out["joint_positions"][-1] == out["position"]
    zero = call("dh_fk", dh_params=PANDA)  # theta column of the table (all zero)
    assert zero["position"] + zero["euler"] == pytest.approx(UPSTREAM_DH_POSE_ZERO, abs=1e-12)


def test_dh_fk_is_a_rigid_transform_with_zyz_euler(call):
    out = call("dh_fk", dh_params=PANDA, joint_angles=Q)
    rot = np.array(out["transform"])[:3, :3]
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)
    a, b, g = out["euler"]

    def rz(t):
        return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])

    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    assert np.allclose(rz(a) @ ry @ rz(g), rot, atol=1e-12)
    # theta values in the table are used when joint_angles is omitted
    table = [[q, *row[1:]] for q, row in zip(Q, PANDA, strict=True)]
    assert call("dh_fk", dh_params=table) == out


def test_dh_planar_chain_agrees_with_planar_fk(call):
    q, lengths = [0.3, -0.7, 1.1], [1.0, 0.5, 0.75]
    dh = call("dh_fk", dh_params=[[0.0, 0.0, a, 0.0] for a in lengths], joint_angles=q)
    planar = call("planar_fk", joint_angles=q, link_lengths=lengths)
    assert np.allclose(np.array(dh["joint_positions"])[:, :2], planar["points"], atol=1e-12)
    assert np.allclose(np.array(dh["joint_positions"])[:, 2], 0.0)


def test_dh_jacobian_matches_upstream_and_finite_differences(call):
    jac = np.array(call("dh_jacobian", dh_params=PANDA, joint_angles=Q)["jacobian"])
    assert jac.shape == (6, 7)
    assert np.allclose(jac, UPSTREAM_DH_JACOBIAN, atol=1e-12)
    eps = 1e-6
    for i in range(7):
        hi, lo = list(Q), list(Q)
        hi[i] += eps
        lo[i] -= eps
        p_hi = np.array(call("dh_fk", dh_params=PANDA, joint_angles=hi)["position"])
        p_lo = np.array(call("dh_fk", dh_params=PANDA, joint_angles=lo)["position"])
        assert np.allclose((p_hi - p_lo) / (2 * eps), jac[:3, i], atol=1e-8)


def test_dh_ik_matches_upstream(call):
    # tolerance=0 → upstream's fixed 500 updates of gain 0.01
    out = call("dh_ik", dh_params=PANDA, target=IK_TARGET, joint_angles=IK_START, tolerance=0.0)
    assert out["iterations"] == 500 and not out["converged"]
    assert out["joint_angles"] == pytest.approx(UPSTREAM_DH_IK_Q, abs=1e-9)
    assert out["position"] + out["euler"] == pytest.approx(UPSTREAM_DH_IK_POSE, abs=1e-9)
    assert out["error"] == pytest.approx(
        float(np.linalg.norm(np.subtract(IK_TARGET, UPSTREAM_DH_IK_POSE))), abs=1e-9)


@pytest.mark.parametrize("step", [0.1, 0.5, 1.0])
def test_dh_ik_round_trip(call, step):
    out = call("dh_ik", dh_params=PANDA, target=IK_TARGET, joint_angles=Q, step=step,
               tolerance=1e-8)
    assert out["converged"] and out["reason"] == "ok" and out["error"] < 1e-8
    fk = call("dh_fk", dh_params=PANDA, joint_angles=out["joint_angles"])
    assert fk["position"] + fk["euler"] == pytest.approx(IK_TARGET, abs=1e-7)
    assert fk["position"] == pytest.approx(out["position"], abs=1e-12)


def test_dh_ik_clean_exits(call):
    # 3 m away from a base the arm cannot leave by more than ~1.2 m
    out = call("dh_ik", dh_params=PANDA, target=[3.0, 0.1, 0.5, 0.2, 1.0, -0.3],
               joint_angles=Q, step=0.5, max_iter=100)
    assert not out["converged"] and out["reason"] != "ok"
    assert out["error"] > 1.0 and len(out["joint_angles"]) == 7
    # PythonRobotics' default gain is too slow to reach the default tolerance here
    out = call("dh_ik", dh_params=PANDA, target=IK_TARGET, joint_angles=IK_START)
    assert not out["converged"] and "did not converge" in out["reason"]
    assert out["iterations"] == 500 and out["error"] == pytest.approx(0.0320656, abs=1e-6)
    # already there: no update needed
    here = call("dh_fk", dh_params=PANDA, joint_angles=Q)
    out = call("dh_ik", dh_params=PANDA, target=here["position"] + here["euler"], joint_angles=Q)
    assert out["converged"] and out["iterations"] == 0 and out["joint_angles"] == Q


# --- joint-space planning -------------------------------------------------------

@pytest.mark.parametrize(("scene", "goal_cell", "cells", "digest"), UPSTREAM_ROUTES)
def test_joint_space_plan_greedy_matches_upstream(call, scene, goal_cell, cells, digest):
    out = call("joint_space_plan", start=_cell_angles((10, 50)), goal=_cell_angles(goal_cell),
               grid_size=M, search="greedy", **scene)
    assert out["found"] and out["reason"] == "ok"
    assert len(out["path"]) == cells
    route = _cells(out["path"])
    assert route[0] == (10, 50) and route[-1] == goal_cell
    assert hashlib.sha1(repr(route).encode()).hexdigest() == digest


@pytest.mark.parametrize(("scene", "goal_cell", "cells", "_digest"), UPSTREAM_ROUTES)
@pytest.mark.parametrize("search", ["a_star", "greedy"])
def test_joint_space_plan_path_is_collision_free(call, scene, goal_cell, cells, _digest, search):
    start, goal = _cell_angles((10, 50)), _cell_angles(goal_cell)
    out = call("joint_space_plan", start=start, goal=goal, grid_size=M, search=search, **scene)
    assert out["found"]
    path = out["path"]
    assert path[0] == pytest.approx(start)
    # the goal is reached modulo 2*pi (the path is unwrapped across the seam)
    assert np.allclose(np.exp(1j * np.array(path[-1])), np.exp(1j * np.array(goal)))
    for q in path:
        assert _link_clearance(scene["link_lengths"], q, scene["obstacles"]) > 0
    # one grid step in exactly one joint between consecutive configurations
    steps = np.abs(np.diff(np.array(path), axis=0))
    assert np.allclose(steps.sum(axis=1), 2 * math.pi / M)
    assert np.allclose(steps.max(axis=1), 2 * math.pi / M)
    # A* is never longer than upstream's greedy route, and no shorter than the torus distance
    d = [min(abs(a - b), M - abs(a - b)) for a, b in zip((10, 50), goal_cell, strict=True)]
    if search == "a_star":
        assert sum(d) + 1 <= len(path) <= cells
        if scene is SCENE_2:  # upstream's greedy search takes a long detour here
            assert len(path) < cells


def test_joint_space_plan_without_obstacles_is_the_torus_shortcut(call):
    # 0.9*pi → -0.9*pi is 0.2*pi across the seam, not 1.8*pi the long way round
    out = call("joint_space_plan", link_lengths=[1.0, 1.0], start=[0.9 * math.pi, 0.0],
               goal=[-0.9 * math.pi, 0.0], obstacles=[], grid_size=100)
    assert out["found"] and len(out["path"]) == 11
    assert out["path"][-1] == pytest.approx([1.1 * math.pi, 0.0], abs=1e-9)


def test_joint_space_plan_clean_exits(call):
    # The goal of PythonRobotics' own first demo, cell (58, 56), touches an obstacle.
    goal = _cell_angles((58, 56))
    assert _link_clearance(SCENE_1["link_lengths"], goal, SCENE_1["obstacles"]) < 0
    out = call("joint_space_plan", start=_cell_angles((10, 50)), goal=goal, grid_size=M, **SCENE_1)
    assert out == {"found": False, "path": [], "reason": out["reason"]}
    assert "goal" in out["reason"]
    out = call("joint_space_plan", start=goal, goal=_cell_angles((10, 50)), grid_size=M, **SCENE_1)
    assert not out["found"] and "start" in out["reason"]
    # Two circles on link 1's sweep wall theta1 = 0 off from theta1 = pi for every theta2.
    bars = [[0.5 * math.cos(1.0), 0.5 * math.sin(1.0), 0.2],
            [0.5 * math.cos(-1.0), 0.5 * math.sin(-1.0), 0.2]]
    for search in ("a_star", "greedy"):
        out = call("joint_space_plan", link_lengths=[1.0, 0.3], start=[0.0, 0.0],
                   goal=[math.pi, 0.0], obstacles=bars, grid_size=60, search=search)
        assert out == {"found": False, "path": [], "reason": out["reason"]}
        assert "unreachable" in out["reason"]


# --- RRT* for a DH arm among spheres -----------------------------------------

#: Scene of rrt_star_seven_joint_arm_control.main(): the Panda among three spheres.
RRT_SCENE = dict(dh_params=PANDA, start=[0.0] * 7, goal=[1.5] * 7, joint_limits=[0.0, 2.0],
                 obstacles=[[-0.3, -0.3, 0.7, 0.1], [0.0, -0.3, 0.7, 0.1],
                            [0.2, -0.1, 0.3, 0.15]])
#: RobotArm(PANDA).get_points(Q)
UPSTREAM_ARM_POINTS = [
    [0.0, 0.0, 0.0], [0.0, 0.0, 0.333], [0.0, 0.0, 0.333],
    [0.19223844352439656, 0.043791010327373155, 0.5933631660696753],
    [0.1967409922386958, 0.03536398193280021, 0.6753080392925465],
    [0.5534507419415956, 0.17745295923104054, 0.6703203547360876],
    [0.605260707377873, 0.23207948071356668, 0.6247608262902087],
    [0.5247454918753395, 0.25208682455542125, 0.5571885963064765]]
#: Upstream RRTStar(...).planning() on RRT_SCENE (rand_area=[0, 2], max_iter=200) with its
#: random.randint / np.random.uniform calls served from numpy.random.default_rng(seed), the
#: stream the port draws from. Path reversed to start → goal. Per seed (plus keyword
#: changes): waypoints, joint-space length, sha256 of the path rounded to 9 decimals,
#: second and second-to-last waypoint.
UPSTREAM_RRT = [
    (0, {}, 25, 4.795956866908364, "83b3849f5121bebe",
     [0.0343361256306116, 0.005214756671202909, 0.0021034948755157467, 0.10350602042344809,
      0.11616765605025273, 0.07720736843622465, 0.09284402932817853],
     [1.3667469783157478, 1.4050059017762824, 1.4380703576519445, 1.344893568938201,
      1.386586695745694, 1.3742585485115422, 1.4348582712656277]),
    (1, {}, 25, 4.742894133673611, "f2ee96ba39d92062",
     [0.11061856528383485, 0.01677784179717966, 0.11040741609097648, 0.03629212558576884,
      0.049268335669275846, 0.09633116316178399, 0.04762414551498926],
     [1.4006121917141248, 1.3756372570149151, 1.4473245341657472, 1.4256314200882232,
      1.4087030626843933, 1.4184405484429734, 1.3982106753437928]),
    (7, {}, 26, 4.905082386113095, "2a64d07719663582",
     [0.10386063593628808, 0.08979265475908152, 0.026069775057595758, 0.03474697023588257,
      0.10112173515960868, 0.0006095067641490458, 0.09506463865136026],
     [1.4657417579050611, 1.4065670954465432, 1.431065406357003, 1.41874394632338,
      1.418213411711555, 1.4265840385409492, 1.4066084778555021]),
    # search_until_max_iter=True exercises upstream's rewiring over 150 iterations.
    (3, dict(search_until_max_iter=True, max_iter=150), 24, 4.530832687271297,
     "129998bf0bd941ab",
     [0.0388201108575698, 0.1313521262792003, 0.09543324365938213, 0.015430414719213335,
      0.07100206860355937, 0.07853040292679392, 0.026185841429137848],
     [1.4464437893687865, 1.4123181794051642, 1.4089666143055528, 1.4128650464474641,
      1.3916371851541296, 1.3996000361494918, 1.4291118463437837]),
]


def _arm_clearance(call, path, obstacles, links, step):
    """Smallest (distance − radius) of the arm to any sphere along a joint path.

    The path is sampled every ``step`` rad (and at every waypoint); ``links``
    measures to the link segments, otherwise to the joint origins only.
    """
    worst = math.inf
    for a, b in zip(path, path[1:], strict=False):
        a, b = np.array(a), np.array(b)
        dist = float(np.linalg.norm(b - a))
        ts = [min(i * step / dist, 1.0) for i in range(int(math.ceil(dist / step)) + 1)]
        for t in ts:
            pts = np.array(call("dh_fk", dh_params=PANDA,
                                joint_angles=(a + t * (b - a)).tolist())["joint_positions"])
            for x, y, z, r in obstacles:
                c = np.array([x, y, z])
                if not links:
                    worst = min(worst, float(np.linalg.norm(pts - c, axis=1).min()) - r)
                    continue
                for p0, p1 in zip(pts, pts[1:], strict=False):
                    d = p1 - p0
                    dd = float(d @ d)
                    s = 0.0 if dd == 0 else min(1.0, max(0.0, float((c - p0) @ d) / dd))
                    worst = min(worst, float(np.linalg.norm(p0 + s * d - c)) - r)
    return worst


def _digest(path):
    text = json.dumps([[round(v, 9) for v in q] for q in path])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_rrt_star_arm_points_match_upstream(call):
    out = call("dh_fk", dh_params=PANDA, joint_angles=Q)
    assert np.array(out["joint_positions"]) == pytest.approx(np.array(UPSTREAM_ARM_POINTS),
                                                             abs=1e-12)


@pytest.mark.parametrize(("seed", "kwargs", "points", "cost", "digest", "second", "before_last"),
                         UPSTREAM_RRT)
def test_rrt_star_upstream_variant_matches_upstream(call, seed, kwargs, points, cost, digest,
                                                    second, before_last):
    out = call("rrt_star_joint_plan", variant="upstream", seed=seed, **RRT_SCENE, **kwargs)
    assert out["found"] and out["reason"] == "ok"
    path = out["path"]
    assert len(path) == points
    assert path[0] == RRT_SCENE["start"] and path[-1] == RRT_SCENE["goal"]
    assert path[1] == pytest.approx(second, abs=1e-12)
    assert path[-2] == pytest.approx(before_last, abs=1e-12)
    assert out["cost"] == pytest.approx(cost, rel=1e-12)
    assert _digest(path) == digest


def test_rrt_star_upstream_variant_lets_links_cut_through_spheres(call):
    """The defect the default fixes: upstream only tests the joint origins."""
    out = call("rrt_star_joint_plan", variant="upstream", seed=2, **RRT_SCENE)
    assert out["found"]
    obstacles = RRT_SCENE["obstacles"]
    assert _arm_clearance(call, out["path"], obstacles, links=False, step=0.1) > 0
    assert _arm_clearance(call, out["path"], obstacles, links=True, step=0.1) < -0.03


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rrt_star_path_is_collision_free(call, seed):
    out = call("rrt_star_joint_plan", seed=seed, **RRT_SCENE)
    assert out["found"] and out["reason"] == "ok" and 0 < out["iterations"] <= 200
    path = np.array(out["path"])
    assert path[0].tolist() == RRT_SCENE["start"] and path[-1].tolist() == RRT_SCENE["goal"]
    assert np.all(path >= 0.0) and np.all(path <= 2.0)  # inside the joint limits
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert np.all(steps > 0) and steps.max() <= 0.3 + 1e-9  # expand_dis
    assert out["cost"] == pytest.approx(steps.sum())
    assert out["cost"] >= math.dist(RRT_SCENE["start"], RRT_SCENE["goal"]) - 1e-9
    # No link touches a sphere at the planner's own resolution, and between those checks
    # nothing worse than a sub-millimetre graze.
    obstacles = RRT_SCENE["obstacles"]
    assert _arm_clearance(call, out["path"], obstacles, links=True, step=0.1) > 0
    assert _arm_clearance(call, out["path"], obstacles, links=True, step=0.02) > -1e-3


def test_rrt_star_is_seeded_and_improves_with_more_iterations(call):
    first = call("rrt_star_joint_plan", seed=3, **RRT_SCENE)
    assert call("rrt_star_joint_plan", seed=3, **RRT_SCENE) == first
    assert call("rrt_star_joint_plan", seed=4, **RRT_SCENE)["path"] != first["path"]
    more = call("rrt_star_joint_plan", seed=3, max_iter=300, search_until_max_iter=True,
                **RRT_SCENE)
    assert more["found"] and more["iterations"] == 300
    assert more["cost"] <= first["cost"] + 1e-9
    # Without obstacles and with pure goal sampling the tree walks the straight line.
    free = call("rrt_star_joint_plan", seed=0, goal_sample_rate=100,
                **{**RRT_SCENE, "obstacles": []})
    assert free["found"]
    assert free["cost"] == pytest.approx(math.dist(RRT_SCENE["start"], RRT_SCENE["goal"]))


def test_rrt_star_clean_exits(call):
    def failed(**changes):
        out = call("rrt_star_joint_plan", seed=0, **{**RRT_SCENE, **changes})
        assert out == {"found": False, "path": [], "cost": 0.0,
                       "iterations": out["iterations"], "reason": out["reason"]}
        return out

    out = failed(max_iter=5)
    assert out["iterations"] == 5 and "within 5 iterations" in out["reason"]
    assert failed(max_iter=0)["iterations"] == 0
    # A sphere on the elbow (frame 3 at the zero pose is at z = 0.649).
    elbow = [[0.0825, 0.0, 0.649, 0.05]]
    out = failed(obstacles=elbow)
    assert out["iterations"] == 0 and "start" in out["reason"] and "collides" in out["reason"]
    out = failed(obstacles=elbow, start=RRT_SCENE["goal"], goal=RRT_SCENE["start"])
    assert "goal" in out["reason"] and "collides" in out["reason"]
    # A sphere on the middle of the first link misses every joint origin: only the
    # default (link) check sees it.
    mid_link = [[0.0, 0.0, 0.15, 0.05]]
    assert "start" in failed(obstacles=mid_link)["reason"]
    assert call("rrt_star_joint_plan", seed=0, variant="upstream",
                **{**RRT_SCENE, "obstacles": mid_link})["found"]
    out = failed(goal=[2.5] * 7)
    assert "goal" in out["reason"] and "limits" in out["reason"]
    assert "start" in failed(joint_limits=[[0.5, 2.0]] * 7)["reason"]


# --- malformed arguments --------------------------------------------------------

@pytest.mark.parametrize(("name", "kwargs"), [
    ("two_link_ik", dict(target=[1.0, 0.0, 0.0])),
    ("two_link_ik", dict(target=[1.0, 0.0], link_lengths=[1.0, 1.0, 1.0])),
    ("two_link_ik", dict(target=[1.0, 0.0], link_lengths=[1.0, 0.0])),
    ("two_link_ik", dict(target=[1.0, 0.0], elbow="sideways")),
    ("planar_fk", dict(joint_angles=[0.1, 0.2], link_lengths=[1.0, 1.0, 1.0])),
    ("planar_fk", dict(joint_angles=[], link_lengths=[])),
    ("planar_fk", dict(joint_angles=[0.1], link_lengths=[-1.0])),
    ("planar_ik", dict(target=[1.0], link_lengths=[1.0, 1.0])),
    ("planar_ik", dict(target=[1.0, 0.0], link_lengths=[1.0, 1.0], joint_angles=[0.0])),
    ("planar_ik", dict(target=[1.0, 0.0], link_lengths=[1.0, 1.0], jacobian="other")),
    ("planar_ik", dict(target=[1.0, 0.0], link_lengths=[1.0, 1.0], tolerance=-1.0)),
    ("dh_fk", dict(dh_params=[[0.0, 0.0, 1.0]])),
    ("dh_fk", dict(dh_params=[])),
    ("dh_fk", dict(dh_params=PANDA, joint_angles=[0.0] * 6)),
    ("dh_jacobian", dict(dh_params=[0.0, 0.0, 1.0, 0.0])),
    ("dh_jacobian", dict(dh_params=PANDA, joint_angles=[0.0] * 8)),
    ("dh_ik", dict(dh_params=PANDA, target=[0.4, 0.1, 0.5])),
    ("dh_ik", dict(dh_params=PANDA, target=IK_TARGET, joint_angles=[0.0] * 3)),
    ("dh_ik", dict(dh_params=PANDA, target=IK_TARGET, step=0.0)),
    ("joint_space_plan", dict(link_lengths=[1.0, 1.0, 1.0], start=[0.0, 0.0, 0.0],
                              goal=[1.0, 0.0, 0.0], obstacles=[])),
    ("joint_space_plan", dict(link_lengths=[1.0, 1.0], start=[0.0], goal=[1.0, 0.0],
                              obstacles=[])),
    ("joint_space_plan", dict(link_lengths=[1.0, 1.0], start=[0.0, 0.0], goal=[1.0, 0.0],
                              obstacles=[[1.0, 1.0]])),
    ("joint_space_plan", dict(link_lengths=[1.0, 1.0], start=[0.0, 0.0], goal=[1.0, 0.0],
                              obstacles=[[1.0, 1.0, -0.5]])),
    ("joint_space_plan", dict(link_lengths=[1.0, 1.0], start=[0.0, 0.0], goal=[1.0, 0.0],
                              obstacles=[], grid_size=1)),
    ("joint_space_plan", dict(link_lengths=[1.0, 1.0], start=[0.0, 0.0], goal=[1.0, 0.0],
                              obstacles=[], search="rrt")),
    ("rrt_star_joint_plan", {**RRT_SCENE, "start": [0.0] * 6}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "dh_params": [[0.0, 0.0, 1.0]]}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "obstacles": [[0.0, 0.0, 0.5]]}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "obstacles": [[0.0, 0.0, 0.5, 0.0]]}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "joint_limits": [2.0, 0.0]}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "joint_limits": [[0.0, 2.0]] * 6}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "expand_dis": 0.0}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "path_resolution": -0.1}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "goal_sample_rate": 150}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "max_iter": -1}),
    ("rrt_star_joint_plan", {**RRT_SCENE, "variant": "informed"}),
])
def test_malformed_arguments_raise(call, name, kwargs):
    with pytest.raises(ValueError):
        call(name, **kwargs)
