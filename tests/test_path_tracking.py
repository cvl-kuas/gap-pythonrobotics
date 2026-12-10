"""Unit tests for the path-tracking tool bundle (CPU-only).

Every ``UPSTREAM_*`` constant was measured by running the original
PythonRobotics module on its own demo scenario (animation off).
"""

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

STEP_TOOLS = [
    "path-tracking.pure_pursuit",
    "path-tracking.stanley",
    "path-tracking.rear_wheel_feedback",
    "path-tracking.lqr_steer",
    "path-tracking.lqr_speed_steer",
]
ALL_TOOLS = STEP_TOOLS + [
    "path-tracking.move_to_pose",
    "path-tracking.dynamic_window",
    "path-tracking.mpc_speed_steer",
    "path-tracking.simulate",
]
KMH = 1.0 / 3.6

# pure_pursuit.py main(): number of control steps, final time and state.
UPSTREAM_PP_STEPS = 404
UPSTREAM_PP_TIME = 40.400000000000304
UPSTREAM_PP_FINAL = [48.91631941561539, -8.57615544959257, -1.3671722901477867, 2.777777777777776]
UPSTREAM_PP_FIRST = (0.7853981633974483, 0)  # first (steer, target index)
# stanley_control.py main().
UPSTREAM_STANLEY_STEPS = 273
UPSTREAM_STANLEY_FINAL = [58.72964580708312, -1.267152931093944, 0.8979159438756152,
                          8.333333333330648]
# lqr_steer_control.py main(): closed_loop_prediction() returns the samples
# *before* the goal is detected; count and the last [x, y, v].
UPSTREAM_LQR_STEER_SAMPLES = 177
UPSTREAM_LQR_STEER_LAST = [-0.9133954821281878, -1.6248473257493967, 2.7777777532092482]
# lqr_speed_steer_control.py main(): do_simulation(), same convention.
UPSTREAM_LQR_SPEED_SAMPLES = 204
UPSTREAM_LQR_SPEED_LAST = [24.69647100620026, -0.0784855885954834, 0.3236586965933633]
# rear_wheel_feedback_control.py main(): simulate(), same convention.
UPSTREAM_REAR_SAMPLES = 308
UPSTREAM_REAR_LAST = [-1.2770833494591847, -1.67395515836299]
# move_to_pose.py: move_to_pose(2, 3, 0.5, 15, 12, -1) → first command,
# number of control steps, last recorded position.
UPSTREAM_MTP_FIRST = (15.0, 6.399803944889463)
UPSTREAM_MTP_STEPS = 180
UPSTREAM_MTP_LAST = [14.999510688673276, 12.00086175205866]
# PathFinderController(9, 15, 3).calc_control_command(-3, 1, 0.2, 2.0) → (rho, v, w).
UPSTREAM_MTP_BEHIND = (3.1622776601683795, -28.460498941515414, -14.791509979139562)
# dynamic_window_approach.py main(): first command, end of its predicted
# trajectory, and the robot state after 30 control steps.
UPSTREAM_DWA_FIRST = [0.019999999999999997, 0.06806784082777904]
UPSTREAM_DWA_PREDICTED_ROWS = 31
UPSTREAM_DWA_PREDICTED_END = [0.05261509865361607, 0.028621196634198105, 0.5969026041820613]
UPSTREAM_DWA_STATE_30 = [0.7599672608402781, 0.492809662875072, 0.6398377037811239,
                         0.5900000000000003, 0.05934119456780819]
# model_predictive_speed_and_steer_control.py, forward course (dl = 1), first
# MPC step from State(x=2, y=1, yaw=0.3, v=2): (steer, accel).
UPSTREAM_MPC_FIRST = (-0.7853981633672608, 0.42824935440549877)

DWA_OBSTACLES = [[-1, -1], [0, 2], [4.0, 2.0], [5.0, 4.0], [5.0, 5.0], [5.0, 6.0], [5.0, 9.0],
                 [8.0, 9.0], [7.0, 9.0], [8.0, 10.0], [9.0, 11.0], [12.0, 13.0], [12.0, 12.0],
                 [15.0, 15.0], [13.0, 13.0]]


def _spline_course(ax, ay, ds=0.1, upstream_rear_wheel=False):
    """PythonRobotics' ``calc_spline_course``: a natural cubic spline through
    the waypoints, sampled every ``ds``. ``upstream_rear_wheel`` reproduces
    the ``CubicSplinePath`` of rear_wheel_feedback_control.py instead."""
    ax, ay = np.asarray(ax, float), np.asarray(ay, float)
    if upstream_rear_wheel:
        s = np.append([0], (np.cumsum(np.diff(ax) ** 2) + np.cumsum(np.diff(ay) ** 2)) ** 0.5)
        bc = "not-a-knot"
    else:
        s = np.append([0], np.cumsum(np.hypot(np.diff(ax), np.diff(ay))))
        bc = "natural"
    fx, fy = CubicSpline(s, ax, bc_type=bc), CubicSpline(s, ay, bc_type=bc)
    q = np.arange(0, s[-1], ds)
    dx, dy, ddx, ddy = fx(q, 1), fy(q, 1), fx(q, 2), fy(q, 2)
    return dict(path=np.column_stack([fx(q), fy(q)]).tolist(),
                yaw=np.arctan2(dy, dx).tolist(),
                curvature=((ddy * dx - ddx * dy) / (dx ** 2 + dy ** 2) ** 1.5).tolist())


def _circle(radius=20.0, arc=math.pi, ds=0.2):
    """Left-turning arc from the origin, heading +x."""
    th = np.arange(0.0, arc, ds / radius)
    return dict(path=np.column_stack([radius * np.sin(th), radius * (1 - np.cos(th))]).tolist(),
                yaw=th.tolist(), curvature=[1.0 / radius] * len(th))


def _line(length=50.0, ds=0.5):
    xs = np.arange(0.0, length, ds)
    return dict(path=[[float(x), 0.0] for x in xs], yaw=[0.0] * len(xs),
                curvature=[0.0] * len(xs))


def _args(name, course):
    """The path arguments a step tool takes."""
    keys = {"path-tracking.pure_pursuit": ("path",), "path-tracking.stanley": ("path", "yaw")}
    return {k: course[k] for k in keys.get(name, ("path", "yaw", "curvature"))}


def _bicycle(state, steer, accel, dt, wheelbase):
    x, y, yaw, v = state
    return [x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt,
            yaw + v / wheelbase * math.tan(steer) * dt, v + accel * dt]


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert desc.schema.inputs and desc.schema.outputs
    if name in STEP_TOOLS:
        assert {"state", "path"} <= set(desc.schema.inputs)
        assert {"steer", "accel", "target_index"} <= set(desc.schema.outputs)


def test_importing_the_bundle_does_not_import_cvxpy():
    bundle = Path(__file__).resolve().parents[1] / "tools" / "path-tracking"
    for source in bundle.glob("*.py"):
        for node in ast.parse(source.read_text()).body:  # module-level statements only
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n.split(".")[0] in ("cvxpy", "matplotlib") for n in names), source.name


# --------------------------------------------------------------------------
# closed-loop comparisons with the upstream demos
# --------------------------------------------------------------------------

def _pure_pursuit_demo():
    cx = np.arange(0, 50, 0.5)
    cy = [math.sin(ix / 5.0) * ix / 2.0 for ix in cx]
    return dict(path=np.column_stack([cx, cy]).tolist(), initial_state=[0.0, -3.0, 0.0, 0.0],
                target_speed=10 * KMH, wheelbase=2.9, max_steer=math.pi / 4)


def test_pure_pursuit_matches_upstream(tool_registry):
    out = tool_registry.invoke("path-tracking.simulate", None, controller="pure_pursuit",
                               **_pure_pursuit_demo())
    assert out["reached_goal"] and out["reason"] == "ok"
    assert len(out["trajectory"]) == UPSTREAM_PP_STEPS + 1 == len(out["time"])
    assert out["time"][-1] == pytest.approx(UPSTREAM_PP_TIME)
    assert out["trajectory"][-1] == pytest.approx(UPSTREAM_PP_FINAL, abs=1e-6)
    # Starts 3 m off the path and converges onto it.
    assert out["max_cross_track_error"] == pytest.approx(3.0, abs=0.05)
    assert out["rms_cross_track_error"] < 1.0


def test_stanley_matches_upstream(tool_registry):
    course = _spline_course([0.0, 100.0, 100.0, 50.0, 60.0], [0.0, 0.0, -30.0, -20.0, 0.0])
    out = tool_registry.invoke(
        "path-tracking.simulate", None, controller="stanley", path=course["path"],
        yaw=course["yaw"], initial_state=[0.0, 5.0, math.radians(20.0), 0.0],
        target_speed=30 * KMH, wheelbase=2.9, max_steer=math.radians(30.0))
    assert out["reached_goal"]
    assert len(out["trajectory"]) == UPSTREAM_STANLEY_STEPS + 1
    assert out["trajectory"][-1] == pytest.approx(UPSTREAM_STANLEY_FINAL, abs=1e-6)


@pytest.mark.parametrize("controller, waypoints, samples, last", [
    ("lqr_steer", ([0.0, 6.0, 12.5, 10.0, 7.5, 3.0, -1.0], [0.0, -3.0, -5.0, 6.5, 3.0, 5.0, -2.0]),
     UPSTREAM_LQR_STEER_SAMPLES, UPSTREAM_LQR_STEER_LAST),
    ("lqr_speed_steer",
     ([0.0, 6.0, 12.5, 10.0, 17.5, 20.0, 25.0], [0.0, -3.0, -5.0, 6.5, 3.0, 0.0, 0.0]),
     UPSTREAM_LQR_SPEED_SAMPLES, UPSTREAM_LQR_SPEED_LAST),
])
def test_lqr_matches_upstream(tool_registry, controller, waypoints, samples, last):
    ax, ay = waypoints
    out = tool_registry.invoke(
        "path-tracking.simulate", None, controller=controller, **_spline_course(ax, ay),
        initial_state=[0.0, 0.0, 0.0, 0.0], target_speed=10 * KMH, wheelbase=0.5,
        max_steer=math.radians(45.0), max_time=500.0, goal=[ax[-1], ay[-1]], goal_tolerance=0.3)
    assert out["reached_goal"]
    # Upstream drops the state at which the goal is detected; the port keeps it.
    assert len(out["trajectory"]) == samples + 1
    x, y, _, v = out["trajectory"][-2]
    assert [x, y, v] == pytest.approx(last, abs=1e-6)
    assert math.dist(out["trajectory"][-1][:2], [ax[-1], ay[-1]]) <= 0.3
    assert out["max_cross_track_error"] < 0.3


def test_rear_wheel_feedback_close_to_upstream(tool_registry):
    # Not exact: the port tracks the sampled polyline with the true lateral
    # error, upstream a continuous spline with the squared distance.
    ax, ay = [0.0, 6.0, 12.5, 5.0, 7.5, 3.0, -1.0], [0.0, 0.0, 5.0, 6.5, 3.0, 5.0, -2.0]
    out = tool_registry.invoke(
        "path-tracking.simulate", None, controller="rear_wheel_feedback",
        **_spline_course(ax, ay, upstream_rear_wheel=True), initial_state=[0.0, 0.0, 0.0, 0.0],
        target_speed=10 * KMH, wheelbase=2.9, max_steer=1.5, max_time=500.0,
        goal=[ax[-1], ay[-1]], goal_tolerance=0.3)
    assert out["reached_goal"]
    assert abs(len(out["trajectory"]) - (UPSTREAM_REAR_SAMPLES + 1)) <= 3
    assert math.dist(out["trajectory"][-2][:2], UPSTREAM_REAR_LAST) < 0.5


# --------------------------------------------------------------------------
# single-step laws
# --------------------------------------------------------------------------

def test_pure_pursuit_first_step_matches_upstream(tool_registry):
    demo = _pure_pursuit_demo()
    out = tool_registry.invoke("path-tracking.pure_pursuit", None, state=demo["initial_state"],
                               path=demo["path"], target_speed=demo["target_speed"])
    assert (out["steer"], out["target_index"]) == pytest.approx(UPSTREAM_PP_FIRST)
    assert out["accel"] == pytest.approx(10 * KMH)  # Kp * (target - 0)
    assert out["lookahead"] == pytest.approx(2.0)
    assert out["target_point"] == demo["path"][out["target_index"]]


def test_step_tool_with_threaded_memory_reproduces_simulate(tool_registry):
    demo = _pure_pursuit_demo()
    ref = tool_registry.invoke("path-tracking.simulate", None, controller="pure_pursuit", **demo)
    state, memory = demo["initial_state"], {}
    for expected in ref["trajectory"][1:60]:
        out = tool_registry.invoke("path-tracking.pure_pursuit", None, state=state,
                                   path=demo["path"], target_speed=demo["target_speed"], **memory)
        memory = {"last_target_index": out["target_index"], "nearest_index": out["nearest_index"]}
        state = _bicycle(state, out["steer"], out["accel"], 0.1, 2.9)
        assert state == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("name", STEP_TOOLS)
def test_steers_back_toward_the_path(tool_registry, name):
    course = _args(name, _line())
    kw = dict(target_speed=3.0, wheelbase=2.0)
    left = tool_registry.invoke(name, None, state=[10.0, 1.0, 0.0, 2.0], **course, **kw)
    right = tool_registry.invoke(name, None, state=[10.0, -1.0, 0.0, 2.0], **course, **kw)
    on = tool_registry.invoke(name, None, state=[10.0, 0.0, 0.0, 3.0], **course, **kw)
    assert left["steer"] < -0.05 and right["steer"] > 0.05
    assert left["steer"] == pytest.approx(-right["steer"])
    assert on["steer"] == pytest.approx(0.0, abs=1e-9)
    assert on["accel"] == pytest.approx(0.0, abs=1e-9)  # already at target speed
    assert left["accel"] > 0  # slower than target


@pytest.mark.parametrize("controller, wheelbase, limit", [
    ("stanley", 2.9, 0.2), ("rear_wheel_feedback", 2.9, 0.05),
    ("lqr_steer", 0.5, 0.05), ("lqr_speed_steer", 0.5, 0.05),
])
def test_tracks_a_circle(tool_registry, controller, wheelbase, limit):
    course = _circle()
    out = tool_registry.invoke("path-tracking.simulate", None, controller=controller, **course,
                               target_speed=3.0, wheelbase=wheelbase)
    assert out["reached_goal"], out["reason"]
    assert out["trajectory"][0] == [0.0, 0.0, 0.0, 0.0]
    assert out["rms_cross_track_error"] < limit
    assert out["max_cross_track_error"] < 4 * limit


def test_simulate_timeout_is_clean_exit(tool_registry):
    out = tool_registry.invoke("path-tracking.simulate", None, controller="pure_pursuit",
                               max_time=2.0, **_pure_pursuit_demo())
    assert not out["reached_goal"] and "max_time" in out["reason"]
    assert out["time"][-1] == pytest.approx(2.0)
    assert len(out["trajectory"]) == len(out["time"]) == 21


# --------------------------------------------------------------------------
# move to pose
# --------------------------------------------------------------------------

def test_move_to_pose_matches_upstream(tool_registry):
    goal = [15.0, 12.0, -1.0]
    x, y, theta, dt = 2.0, 3.0, 0.5, 0.01
    steps = 0
    out = tool_registry.invoke("path-tracking.move_to_pose", None, pose=[x, y, theta], goal=goal)
    assert (out["v"], out["omega"]) == pytest.approx(UPSTREAM_MTP_FIRST)
    while not out["at_goal"] and steps < 1000:
        theta += out["omega"] * dt
        x += out["v"] * math.cos(theta) * dt
        y += out["v"] * math.sin(theta) * dt
        steps += 1
        out = tool_registry.invoke("path-tracking.move_to_pose", None, pose=[x, y, theta],
                                   goal=goal)
    # Upstream runs one more loop pass, in which it notices rho <= 0.001.
    assert steps == UPSTREAM_MTP_STEPS - 1
    assert [x, y] == pytest.approx(UPSTREAM_MTP_LAST, abs=1e-9)
    assert out == {"v": 0.0, "omega": 0.0, "distance": out["distance"], "at_goal": True}
    assert out["distance"] <= 0.001
    assert abs((theta - goal[2] + math.pi) % (2 * math.pi) - math.pi) < 0.1


def test_move_to_pose_reverses_to_a_goal_behind(tool_registry):
    out = tool_registry.invoke("path-tracking.move_to_pose", None, pose=[3.0, -1.0, 0.2],
                               goal=[0.0, 0.0, 2.0], max_linear_speed=100.0,
                               max_angular_speed=100.0)
    assert (out["distance"], out["v"], out["omega"]) == pytest.approx(UPSTREAM_MTP_BEHIND)
    clipped = tool_registry.invoke("path-tracking.move_to_pose", None, pose=[3.0, -1.0, 0.2],
                                   goal=[0.0, 0.0, 2.0])
    assert (clipped["v"], clipped["omega"]) == (-15.0, -7.0)


# --------------------------------------------------------------------------
# dynamic window approach
# --------------------------------------------------------------------------

@pytest.mark.parametrize("robot_type", ["circle", "rectangle"])
def test_dynamic_window_matches_upstream(tool_registry, robot_type):
    state, goal, dt = [0.0, 0.0, math.pi / 8.0, 0.0, 0.0], [10.0, 10.0], 0.1
    for step in range(30):
        out = tool_registry.invoke("path-tracking.dynamic_window", None, state=state, goal=goal,
                                   obstacles=DWA_OBSTACLES, robot_type=robot_type)
        assert out["found"] and out["reason"] == "ok" and not out["at_goal"]
        if step == 0:
            assert [out["v"], out["omega"]] == pytest.approx(UPSTREAM_DWA_FIRST)
            assert len(out["trajectory"]) == UPSTREAM_DWA_PREDICTED_ROWS
            assert out["trajectory"][0] == state
            assert out["trajectory"][-1][:3] == pytest.approx(UPSTREAM_DWA_PREDICTED_END)
        yaw = state[2] + out["omega"] * dt
        state = [state[0] + out["v"] * math.cos(yaw) * dt,
                 state[1] + out["v"] * math.sin(yaw) * dt, yaw, out["v"], out["omega"]]
    assert state == pytest.approx(UPSTREAM_DWA_STATE_30, abs=1e-9)


def test_dynamic_window_without_obstacles_heads_for_the_goal(tool_registry):
    out = tool_registry.invoke("path-tracking.dynamic_window", None,
                               state=[0.0, 0.0, 0.0, 0.5, 0.0], goal=[0.0, 5.0], obstacles=[])
    assert out["found"] and out["v"] > 0.5 and out["omega"] > 0  # speeds up, turns left
    near = tool_registry.invoke("path-tracking.dynamic_window", None,
                                state=[0.0, 4.5, 0.0, 0.0, 0.0], goal=[0.0, 5.0], obstacles=[])
    assert near["at_goal"]


def test_dynamic_window_boxed_in_is_clean_exit(tool_registry):
    out = tool_registry.invoke("path-tracking.dynamic_window", None,
                               state=[0.0, 0.0, 0.0, 0.0, 0.0], goal=[5.0, 0.0],
                               obstacles=[[0.5, 0.0], [-0.5, 0.0]])
    assert out == {"found": False, "v": 0.0, "omega": 0.0, "trajectory": [], "cost": math.inf,
                   "at_goal": False, "reason": out["reason"]}
    assert "collides" in out["reason"]


# --------------------------------------------------------------------------
# MPC
# --------------------------------------------------------------------------

def _mpc_course():
    return _spline_course([0.0, 60.0, 125.0, 50.0, 75.0, 30.0, -10.0],
                          [0.0, 0.0, 50.0, 65.0, 30.0, 50.0, -20.0], ds=1.0)


def test_mpc_first_step_matches_upstream(tool_registry):
    course = _mpc_course()
    out = tool_registry.invoke("path-tracking.mpc_speed_steer", None, state=[2.0, 1.0, 0.3, 2.0],
                               path=course["path"], yaw=course["yaw"], path_step=1.0)
    assert out["ok"] and out["reason"] == "ok"
    assert (out["steer"], out["accel"]) == pytest.approx(UPSTREAM_MPC_FIRST, abs=1e-5)
    assert out["target_index"] == 2
    assert len(out["accel_sequence"]) == len(out["steer_sequence"]) == 5
    assert len(out["predicted"]) == 6
    assert out["predicted"][0] == pytest.approx([2.0, 1.0, 0.3, 2.0], abs=1e-6)
    # Limits hold over the horizon; the warm start is accepted on the next call.
    assert max(map(abs, out["steer_sequence"])) <= math.pi / 4 + 1e-6
    assert max(map(abs, out["accel_sequence"])) <= 1.0 + 1e-6
    again = tool_registry.invoke(
        "path-tracking.mpc_speed_steer", None, state=[2.0, 1.0, 0.3, 2.0], path=course["path"],
        yaw=course["yaw"], path_step=1.0, last_target_index=out["target_index"],
        prev_accel=out["accel_sequence"], prev_steer=out["steer_sequence"])
    assert again["ok"] and again["steer"] == pytest.approx(out["steer"], abs=1e-3)


def test_mpc_infeasible_is_clean_exit(tool_registry):
    course = _mpc_course()
    # Faster than max_speed: the speed constraint cannot hold at the first step.
    out = tool_registry.invoke("path-tracking.mpc_speed_steer", None,
                               state=[0.0, 0.0, 0.0, 30.0], path=course["path"],
                               yaw=course["yaw"], max_iterations=1)
    assert not out["ok"] and "solver" in out["reason"]
    assert (out["steer"], out["accel"]) == (0.0, 0.0)
    assert out["steer_sequence"] == [] and out["predicted"] == []


# --------------------------------------------------------------------------
# argument checking
# --------------------------------------------------------------------------

def test_invalid_arguments_raise(tool_registry):
    line = _line()
    state = [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError):  # state needs 4 numbers
        tool_registry.invoke("path-tracking.pure_pursuit", None, state=[0.0, 0.0],
                             path=line["path"])
    with pytest.raises(ValueError):  # a path needs at least 2 points
        tool_registry.invoke("path-tracking.pure_pursuit", None, state=state, path=[[0.0, 0.0]])
    with pytest.raises(ValueError):  # yaw must match the path
        tool_registry.invoke("path-tracking.stanley", None, state=state, path=line["path"],
                             yaw=[0.0])
    with pytest.raises(ValueError):
        tool_registry.invoke("path-tracking.lqr_steer", None, state=state, **line, dt=0.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("path-tracking.rear_wheel_feedback", None, state=state, **line,
                             wheelbase=-1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke("path-tracking.simulate", None, controller="bang_bang", **line)
    with pytest.raises(ValueError):  # LQR needs curvature
        tool_registry.invoke("path-tracking.simulate", None, controller="lqr_steer",
                             path=line["path"], yaw=line["yaw"])
    with pytest.raises(ValueError):
        tool_registry.invoke("path-tracking.dynamic_window", None, state=[0.0] * 5,
                             goal=[1.0, 1.0], obstacles=[], robot_type="triangle")
    with pytest.raises(ValueError):  # warm start must span the horizon
        tool_registry.invoke("path-tracking.mpc_speed_steer", None, state=state,
                             path=line["path"], yaw=line["yaw"], prev_accel=[0.0])


# --------------------------------------------------------------------------
# C/GMRES nonlinear MPC
# --------------------------------------------------------------------------

CGMRES_TOOLS = ["path-tracking.cgmres_nmpc", "path-tracking.cgmres_simulate"]
CGMRES_START = [-4.5, -2.5, math.radians(45.0), -1.0]
#: Selects PythonRobotics' formulas; its demo clock runs 10x the simulated time.
CGMRES_UPSTREAM = dict(steer_gradient="upstream", gmres_update="upstream")
# cgmres_nmpc.py main() (1499 control steps of 0.01 s from CGMRES_START to the
# origin). First row of the controller's horizon [u_1, u_2, dummy_u_1,
# dummy_u_2, raw_1, raw_2] and last u_1 / u_2 after the first calc_input():
UPSTREAM_CGMRES_STEP1_ROW0 = [1.3551780043373898, 0.6940682847658024, 0.12528952392244985,
                              0.5937226709004833, 0.005925106706952968, 0.005161197033189839]
UPSTREAM_CGMRES_STEP1_LAST_U = [0.8095532317301357, 0.6652682978418777]
UPSTREAM_CGMRES_STEP1_F = 1.7468521435595032
# ... and after the second:
UPSTREAM_CGMRES_STEP2_ROW0 = [1.3116699446750537, 0.6449896454316799, -2.9620403410571647,
                              0.4536490619071978, 0.19519967930257603, 0.007649163442704479]
UPSTREAM_CGMRES_STEP2_F = 13.486917967231498  # also the largest norm(F) of the run
# Plant state after 300, 1000 and all 1499 steps, and the inputs applied last.
UPSTREAM_CGMRES_STATE_300 = [-3.3505512978408674, -1.8421918550409886, 0.5414881786853192,
                             1.402275246026481]
UPSTREAM_CGMRES_U_300 = [0.033592494824631086, 0.009796178881752274]
UPSTREAM_CGMRES_STATE_1000 = [0.10245591218790108, -0.04095646757454488, 0.08192228653842303,
                              -0.005096752365748694]
UPSTREAM_CGMRES_FINAL = [0.010464493492673688, -0.048390062222715, 0.07951470994818546,
                         -0.00785917777526731]
UPSTREAM_CGMRES_FINAL_U = [0.0049733837382743415, 0.0024300766660715557]


@pytest.mark.parametrize("name", CGMRES_TOOLS)
def test_cgmres_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert {"reference", "dt", "horizon", "residual_limit", "terminal_weight",
            "steer_gradient", "gmres_update", "cost"} <= set(desc.schema.inputs)
    assert {"ok", "reason"} <= set(desc.schema.outputs)


def test_cgmres_first_steps_match_upstream(tool_registry):
    step = "path-tracking.cgmres_nmpc"
    one = tool_registry.invoke(step, None, state=CGMRES_START, time=0.1, **CGMRES_UPSTREAM)
    assert one["ok"] and one["reason"] == "ok"
    assert one["solution"][0] == pytest.approx(UPSTREAM_CGMRES_STEP1_ROW0, rel=1e-9)
    assert one["solution"][-1][:2] == pytest.approx(UPSTREAM_CGMRES_STEP1_LAST_U, rel=1e-9)
    assert [one["accel"], one["steer"]] == one["solution"][0][:2]
    assert one["f_norm"] == pytest.approx(UPSTREAM_CGMRES_STEP1_F, rel=1e-9)
    assert one["horizon_dt"] == pytest.approx(3.0 * (1 - math.exp(-0.05)) / 10)
    assert len(one["predicted"]) == 11 and one["predicted"][0] == CGMRES_START
    # The plant step of upstream's TwoWheeledSystem, then the second update.
    x, y, yaw, v = CGMRES_START
    state = [x + 0.01 * math.cos(yaw) * v, y + 0.01 * math.sin(yaw) * v,
             yaw + 0.01 * v / 0.25 * math.sin(one["steer"]), v + 0.01 * one["accel"]]
    two = tool_registry.invoke(step, None, state=state, time=0.2, solution=one["solution"],
                               **CGMRES_UPSTREAM)
    assert two["solution"][0] == pytest.approx(UPSTREAM_CGMRES_STEP2_ROW0, rel=1e-8)
    assert two["f_norm"] == pytest.approx(UPSTREAM_CGMRES_STEP2_F, rel=1e-8)


def test_cgmres_demo_matches_upstream(tool_registry):
    out = tool_registry.invoke("path-tracking.cgmres_simulate", None, steps=1499, time_scale=10.0,
                               record_every=100, **CGMRES_UPSTREAM)
    assert out["ok"] and out["steps"] == 1499
    assert len(out["trajectory"]) == 16 == len(out["time"]) == len(out["commands"]) + 1
    assert out["time"][3] == pytest.approx(3.0) and out["time"][-1] == pytest.approx(14.99)
    assert out["trajectory"][0] == pytest.approx(CGMRES_START)
    assert out["trajectory"][3] == pytest.approx(UPSTREAM_CGMRES_STATE_300, abs=1e-9)
    assert out["trajectory"][10] == pytest.approx(UPSTREAM_CGMRES_STATE_1000, abs=1e-4)
    assert out["final_state"] == out["trajectory"][-1]
    assert out["final_state"] == pytest.approx(UPSTREAM_CGMRES_FINAL, abs=1e-4)
    assert out["final_solution"][0][:2] == pytest.approx(UPSTREAM_CGMRES_FINAL_U, abs=5e-4)
    assert out["max_f_norm"] == pytest.approx(UPSTREAM_CGMRES_STEP2_F, rel=1e-8)
    assert out["reached"] and out["position_error"] < 0.06


# Upstream itself (NMPCControllerCGMRES and TwoWheeledSystem with main()'s loop
# and clock, the start replaced) from three other starts, to the origin:
# - CGMRES_LOST: an element of its solution first exceeds 1e3 in calc_input()
#   number 15; over 400 steps |u_1| peaks at 1.1e6 m/s^2 and the plant ends
#   164 km away;
CGMRES_LOST = [5.0, -5.0, 3.0, 0.5]
UPSTREAM_CGMRES_LOST_FIRST_HUGE_STEP = 15
UPSTREAM_CGMRES_LOST_MAX_ACCEL = 1111802.3573003896
UPSTREAM_CGMRES_LOST_ERROR_400 = 164030.6306784691
# - CGMRES_SIDEWAYS (at rest 3 m from the origin, heading at right angles to
#   the line of sight): 926 km away after 1499 steps, |u_1| up to 6.4e5;
CGMRES_SIDEWAYS = [-3.0, 0.0, math.pi / 2, 0.0]
UPSTREAM_CGMRES_SIDEWAYS_ERROR = 925650.326074562
UPSTREAM_CGMRES_SIDEWAYS_MAX_ACCEL = 636781.5698254664
# - CGMRES_ABEAM (at rest, the origin 3 m abeam): it never leaves; state after
#   1499 steps and the largest |u_1| applied.
CGMRES_ABEAM = [0.0, 3.0, 0.0, 0.0]
UPSTREAM_CGMRES_ABEAM_FINAL = [3.133007430951814e-06, 3.0000000000000333,
                               -9.773049410721948e-10, -4.162803334006302e-07]
UPSTREAM_CGMRES_ABEAM_MAX_ACCEL = 0.006209460869989636
#: Default optimality error above which cgmres_nmpc corrects its solution.
CGMRES_LIMIT = 0.1


def _cgmres_within_limits(out, max_accel=1.0, max_steer=math.pi / 4):
    """Every applied command respects the limits and the optimality error its bound."""
    commands = np.abs(np.asarray(out["commands"]))
    assert commands[:, 0].max() <= max_accel and commands[:, 1].max() <= max_steer
    assert np.all(np.isfinite(out["trajectory"])) and np.all(np.isfinite(out["f_norm"]))
    assert max(out["f_norm"]) <= out["max_f_norm"] <= CGMRES_LIMIT


def test_cgmres_default_reaches_the_reference(tool_registry):
    out = tool_registry.invoke("path-tracking.cgmres_simulate", None, steps=1200,
                               record_every=1)
    assert out["ok"] and out["reached"] and out["reason"] == "ok"
    traj = np.asarray(out["trajectory"])
    # On the reference, not beside it (upstream's own run ends 0.05 m off, 0.08 rad askew).
    assert out["position_error"] < 0.03 < math.hypot(*UPSTREAM_CGMRES_FINAL[:2])
    assert abs(out["final_state"][3]) < 0.03
    assert abs(out["final_state"][2]) < 0.01 < abs(UPSTREAM_CGMRES_FINAL[2])
    # It starts rolling backwards, turns round and closes in monotonically at the end.
    dist = np.hypot(traj[:, 0], traj[:, 1])
    assert dist[0] == pytest.approx(math.hypot(4.5, 2.5)) and dist.max() < dist[0] + 0.6
    assert np.all(np.diff(dist[900:]) < 1e-6)
    # The trajectory is the model integrated with the returned commands.
    k = 400
    x, y, yaw, v = traj[k]
    accel, steer = out["commands"][k]
    assert traj[k + 1] == pytest.approx([x + 0.01 * v * math.cos(yaw), y + 0.01 * v * math.sin(yaw),
                                         yaw + 0.01 * v / 0.25 * math.sin(steer),
                                         v + 0.01 * accel])
    # The optimality error of the solution each command comes from stays below
    # residual_limit from the very first step (upstream's own run peaks at 13.5
    # and stalls at 0.07) and ends at ~0; the inputs never leave their limits
    # (upstream's reach |u_1| = 1.96).
    _cgmres_within_limits(out)
    assert out["f_norm"][0] < 1e-3 and out["f_norm"][-1] < 1e-4
    assert out["max_f_norm"] < UPSTREAM_CGMRES_STEP2_F / 100
    # One cold start; the vehicle is never set in motion again.
    assert out["restarts"] == 1 and out["escapes"] == 0
    # The solution itself (not only the clipped command) honours the limits.
    final = np.asarray(out["final_solution"])
    assert np.all(final[:, 2:] > 0.0)
    assert final[:, 0] ** 2 + final[:, 2] ** 2 == pytest.approx(np.ones(10), abs=1e-4)
    assert final[:, 1] ** 2 + final[:, 3] ** 2 == pytest.approx(np.full(10, (math.pi / 4) ** 2),
                                                                 abs=1e-4)


# Starts that park beside the reference with upstream's cost (measured on this
# port before cost="arrival" existed, 3000 steps, final distance in metres):
# 1 m away at rest heading 45 deg off 0.264; at rest with the reference 1 m and
# 3 m exactly abeam 1.000 and 3.000 (never moved); 1 m behind the reference,
# facing backwards, at 1 m/s 0.249; CGMRES_SIDEWAYS 0.040.
CGMRES_NEAR = [1.0, 0.0, math.pi / 4, 0.0]
CGMRES_ARRIVALS = [(CGMRES_NEAR, 900), ([0.0, 1.0, 0.0, 0.0], 1200), (CGMRES_ABEAM, 1200),
                   ([-1.0, 0.0, math.pi, 1.0], 800), (CGMRES_SIDEWAYS, 800)]


@pytest.mark.parametrize("start,steps", CGMRES_ARRIVALS)
def test_cgmres_default_arrives_from_near_abeam_and_reversed_starts(tool_registry, start, steps):
    out = tool_registry.invoke("path-tracking.cgmres_simulate", None, steps=steps,
                               initial_state=start, position_tolerance=0.05, record_every=5)
    assert out["ok"] and out["reached"] and out["reason"] == "ok"
    assert out["position_error"] <= 0.05 and abs(out["final_state"][3]) <= 0.05
    assert abs(out["final_state"][2]) <= 0.02
    _cgmres_within_limits(out)
    traj = np.asarray(out["trajectory"])
    # Never further away than 1.5 m more than it began, and it stays once there.
    dist = np.hypot(traj[:, 0], traj[:, 1])
    assert dist.max() <= dist[0] + 1.5 and dist[-5:].max() <= 0.05
    # At rest with the reference exactly abeam (or the heading square to the line
    # of sight) F = 0 with zero inputs: the plan search sets the vehicle in motion.
    abeam = start[3] == 0.0 and start != CGMRES_NEAR
    assert out["restarts"] == 1 and out["escapes"] == (1 if abeam else 0)


# cost="upstream" from CGMRES_NEAR: final state of this port before
# cost="arrival" existed (default solver, 1500 steps), and of PythonRobotics
# itself (NMPCControllerCGMRES + TwoWheeledSystem, main()'s loop and clock, 1499
# steps): both park a quarter of a metre and more beside the reference.
PORT_CGMRES_NEAR_FINAL = [0.0027288053727943496, -0.26432145742755236,
                          0.007705697162573126, -7.958581496366423e-05]
UPSTREAM_CGMRES_NEAR_FINAL = [0.017050480147753466, -0.32314472043207426,
                              0.051630735915287045, 0.00026119141674857253]


def test_cgmres_upstream_cost_parks_beside_the_reference(tool_registry):
    sim = "path-tracking.cgmres_simulate"
    old = tool_registry.invoke(sim, None, initial_state=CGMRES_NEAR, steps=1500, cost="upstream")
    assert old["ok"] and not old["reached"] and "not reached" in old["reason"]
    assert old["final_state"] == pytest.approx(PORT_CGMRES_NEAR_FINAL, abs=1e-6)
    assert old["position_error"] == pytest.approx(0.2643, abs=1e-4)
    assert (old["restarts"], old["recoveries"], old["escapes"]) == (1, 0, 0)
    _cgmres_within_limits(old)
    # Upstream's solver always has upstream's cost, whatever `cost` says.
    for cost in ("arrival", "upstream"):
        up = tool_registry.invoke(sim, None, initial_state=CGMRES_NEAR, steps=1499,
                                  time_scale=10.0, cost=cost, **CGMRES_UPSTREAM)
        assert up["final_state"] == pytest.approx(UPSTREAM_CGMRES_NEAR_FINAL, abs=1e-4)
        assert up["position_error"] == pytest.approx(0.3236, abs=1e-3) and not up["reached"]
    # The step tool at rest 0.3 m beside the reference: upstream's cost plans
    # to stay, the default to drive off and come back onto the line.
    step = "path-tracking.cgmres_nmpc"
    stay = tool_registry.invoke(step, None, state=[0.0, 0.3, 0.0, 0.0], time=5.0,
                                cost="upstream")
    assert stay["ok"] and stay["recovery"] == "cold_start"
    assert abs(stay["accel"]) < 1e-9 and stay["predicted"][-1][1] == pytest.approx(0.3)
    go = tool_registry.invoke(step, None, state=[0.0, 0.3, 0.0, 0.0], time=5.0)
    assert go["ok"] and go["recovery"] == "escape" and go["f_norm"] <= CGMRES_LIMIT
    assert abs(go["accel"]) > 0.5 and abs(go["predicted"][-1][1]) < 0.05


def test_cgmres_default_survives_what_made_it_diverge(tool_registry):
    sim = "path-tracking.cgmres_simulate"
    # Upstream's solver blows up from this start (measured on upstream, see the
    # constants); the port reports that at the same update ...
    lost = tool_registry.invoke(sim, None, initial_state=CGMRES_LOST, steps=400,
                                time_scale=10.0, **CGMRES_UPSTREAM)
    assert not lost["ok"] and not lost["reached"] and "diverged" in lost["reason"]
    assert lost["steps"] == UPSTREAM_CGMRES_LOST_FIRST_HUGE_STEP - 1
    assert lost["reason"].startswith(f"step {UPSTREAM_CGMRES_LOST_FIRST_HUGE_STEP}:")
    assert np.all(np.isfinite(lost["final_state"]))
    assert np.abs(lost["final_solution"]).max() <= 1e3 < UPSTREAM_CGMRES_LOST_MAX_ACCEL
    # ... and the default, which before its safeguards diverged here at step 123
    # (inputs up to 17 m/s^2) and with upstream's cost parked 0.17 m beside the
    # reference, runs on within its limits (it arrives: 4 mm off after 1100
    # steps, measured by hand).
    out = tool_registry.invoke(sim, None, initial_state=CGMRES_LOST, steps=200)
    assert out["ok"] and out["steps"] == 200
    assert out["position_error"] < 7.5 < UPSTREAM_CGMRES_LOST_ERROR_400
    _cgmres_within_limits(out)
    # Upstream's demo clock (ten times the plant's) made the default diverge at
    # step 20 of the demo; with upstream's cost it ends where upstream's own run does.
    fast = tool_registry.invoke(sim, None, steps=1499, time_scale=10.0, cost="upstream")
    assert fast["ok"] and fast["reached"]
    assert fast["final_state"][:2] == pytest.approx(UPSTREAM_CGMRES_FINAL[:2], abs=5e-3)
    _cgmres_within_limits(fast)
    # That clock, and the control periods, horizons and gains at which it used to
    # diverge (after 4, 171, 14 and 58 steps), and a GMRES cycle shorter than the
    # system, with the default cost. Kept short here; measured by hand to 1499,
    # 400, 250, 400, 400 and 1200 steps without a failure.
    for change in (dict(time_scale=10.0, steps=100), dict(dt=0.05, steps=30),
                   dict(horizon=40, steps=20), dict(horizon_time=8.0, steps=100),
                   dict(zeta=200.0, steps=100), dict(max_iterations=10, steps=100)):
        varied = tool_registry.invoke(sim, None, **change)
        assert varied["ok"] and varied["steps"] == change["steps"], change
        _cgmres_within_limits(varied)
    # From CGMRES_SIDEWAYS upstream ends 926 km away with inputs up to 6.4e5; the
    # default arrives (test_cgmres_default_arrives_...) with inputs within limits.
    assert UPSTREAM_CGMRES_SIDEWAYS_ERROR > 1e5 and UPSTREAM_CGMRES_SIDEWAYS_MAX_ACCEL > 1e5


def test_cgmres_step_tool_reproduces_simulate_and_tracks_a_reference(tool_registry):
    reference = [1.0, 0.5, 0.3, 0.0]
    sim = tool_registry.invoke("path-tracking.cgmres_simulate", None,
                               initial_state=[-3.0, -1.0, 0.0, 0.0], reference=reference,
                               steps=1000, record_every=200)
    assert sim["reached"] and sim["position_error"] < 0.05
    assert sim["final_state"][2] == pytest.approx(reference[2], abs=0.02)
    # Threading the solution through the step tool is the same closed loop.
    state, solution = [-3.0, -1.0, 0.0, 0.0], None
    for k in range(1, 201):
        out = tool_registry.invoke("path-tracking.cgmres_nmpc", None, state=state,
                                   time=k * 0.01, solution=solution, reference=reference)
        assert out["ok"] and out["f_norm"] <= CGMRES_LIMIT
        assert out["recovery"] in (("cold_start",) if k == 1 else ("none", "newton", "descent"))
        assert abs(out["accel"]) <= 1.0 and abs(out["steer"]) <= math.pi / 4
        solution = out["solution"]
        x, y, yaw, v = state
        state = [x + 0.01 * math.cos(yaw) * v, y + 0.01 * math.sin(yaw) * v,
                 yaw + 0.01 * v / 0.25 * math.sin(out["steer"]), v + 0.01 * out["accel"]]
    assert state == pytest.approx(sim["trajectory"][1], abs=1e-9)
    assert out["converged"] and 1 <= out["iterations"] <= 60
    # The horizon is still growing (2 s in) and already predicts progress to the reference.
    assert out["horizon_dt"] == pytest.approx(0.3 * (1 - math.exp(-1.0)))
    assert math.dist(out["predicted"][-1][:2], reference[:2]) < \
        0.6 * math.dist(state[:2], reference[:2])


def test_cgmres_step_tool_restores_a_bad_solution(tool_registry):
    step = "path-tracking.cgmres_nmpc"
    # A cold start in the middle of a run (full horizon) solves the optimality condition.
    cold = tool_registry.invoke(step, None, state=CGMRES_START, time=5.0)
    assert cold["ok"] and cold["recovery"] == "cold_start" and cold["f_norm"] < 1e-3
    assert cold["accel"] == pytest.approx(1.0, abs=1e-3)  # rolling backwards: brake hard
    assert cold["steer"] == pytest.approx(math.pi / 4, abs=1e-3)
    # Its solution is the one for the state a control period later.
    x, y, yaw, v = CGMRES_START
    moved = [x + 0.01 * math.cos(yaw) * v, y + 0.01 * math.sin(yaw) * v,
             yaw + 0.01 * v / 0.25 * math.sin(cold["steer"]), v + 0.01 * cold["accel"]]
    again = tool_registry.invoke(step, None, state=moved, time=5.01, solution=cold["solution"])
    assert again["ok"] and again["recovery"] == "none" and again["f_norm"] < CGMRES_LIMIT
    # Far from optimal, on the wrong branch (a negative dummy input) or huge: each
    # is brought back to the same command instead of being integrated on.
    rows = np.asarray(cold["solution"])
    off = rows * [0.2, 0.5, 1.0, 1.0, 1.0, 1.0]
    flipped = rows * [1.0, 1.0, -1.0, 1.0, 1.0, 1.0]
    wild = [[900.0, 900.0, 1.0, 1.0, 50.0, 50.0]] * 10
    for bad in (off.tolist(), flipped.tolist(), wild):
        out = tool_registry.invoke(step, None, state=CGMRES_START, time=5.0, solution=bad)
        assert out["ok"] and out["recovery"] in ("newton", "descent", "cold_start")
        assert out["f_norm"] <= CGMRES_LIMIT
        assert [out["accel"], out["steer"]] == pytest.approx([cold["accel"], cold["steer"]],
                                                             abs=1e-2)
        assert np.all(np.asarray(out["solution"])[:, 2:] > 0.0)
    assert tool_registry.invoke(step, None, state=CGMRES_START, time=5.0,
                                solution=flipped.tolist())["recovery"] == "cold_start"
    # Upstream's solver takes the same solution at face value and reports the wreck.
    out = tool_registry.invoke(step, None, state=CGMRES_START, time=5.0, solution=wild,
                               **CGMRES_UPSTREAM)
    assert not out["ok"] and out["accel"] == out["steer"] == 0.0
    assert out["solution"] == wild and "diverged" in out["reason"] and out["predicted"] == []


def test_cgmres_clean_exits(tool_registry):
    step, sim = "path-tracking.cgmres_nmpc", "path-tracking.cgmres_simulate"
    # Too short a run: a result, not an exception.
    short = tool_registry.invoke(sim, None, steps=50)
    assert short["ok"] and not short["reached"] and "not reached" in short["reason"]
    assert short["steps"] == 50 and len(short["trajectory"]) == 6
    # At rest with the reference 3 m abeam, standing still satisfies the optimality
    # condition; with upstream's cost and a horizon still short no manoeuvre is
    # cheaper: the vehicle does not move (upstream's never does) and that is
    # "not reached", with zero commands.
    stuck = tool_registry.invoke(sim, None, initial_state=CGMRES_ABEAM, steps=300,
                                 cost="upstream")
    assert stuck["ok"] and not stuck["reached"] and "not reached" in stuck["reason"]
    assert stuck["position_error"] == pytest.approx(3.0, abs=1e-9)
    assert np.abs(stuck["commands"]).max() < 1e-9 < UPSTREAM_CGMRES_ABEAM_MAX_ACCEL
    same = tool_registry.invoke(sim, None, initial_state=CGMRES_ABEAM, steps=1499,
                                time_scale=10.0, record_every=1499, **CGMRES_UPSTREAM)
    assert same["final_state"] == pytest.approx(UPSTREAM_CGMRES_ABEAM_FINAL, abs=1e-6)
    # No solution of the optimality condition: 10 km away the saturation is so
    # deep that neither Newton nor the descent gets below residual_limit, and a
    # state of 1e150 leaves the floats. A failure with a reason, zero command.
    for state in ([1e4, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1e150]):
        out = tool_registry.invoke(step, None, state=state, time=5.0)
        assert not out["ok"] and out["accel"] == out["steer"] == 0.0
        assert out["solution"] == [] and out["predicted"] == [] and not out["converged"]
        assert out["f_norm"] == math.inf and "no solution" in out["reason"]
    far = tool_registry.invoke(sim, None, initial_state=[1e4, 0.0, 0.0, 0.0], steps=50)
    assert not far["ok"] and not far["reached"] and 0 < far["steps"] < 50
    assert far["reason"] == f"step {far['steps'] + 1}: no solution of the optimality " \
                            "condition was found at this state"
    assert np.all(np.isfinite(far["final_state"])) and np.all(np.isfinite(far["commands"]))
    assert np.abs(far["commands"]).max() <= 1.0 and far["max_f_norm"] <= CGMRES_LIMIT
    assert len(far["trajectory"]) == len(far["commands"]) + 1
    gone = tool_registry.invoke(sim, None, initial_state=[0.0, 0.0, 0.0, 1e150], steps=50)
    assert not gone["ok"] and gone["steps"] == 0 and gone["reason"].startswith("step 1:")
    assert gone["commands"] == [] and gone["final_solution"] == []
    assert gone["trajectory"] == [[0.0, 0.0, 0.0, 1e150]]


def test_cgmres_invalid_arguments_raise(tool_registry):
    step, sim = "path-tracking.cgmres_nmpc", "path-tracking.cgmres_simulate"
    ok = dict(state=CGMRES_START, time=0.1)
    for bad in (dict(state=[0.0, 0.0, 0.0]), dict(time=-1.0), dict(reference=[0.0, 0.0]),
                dict(solution=[[1.0] * 6] * 9), dict(solution=[[1.0] * 5] * 10),
                dict(horizon=0), dict(dt=0.0), dict(wheelbase=0.0), dict(max_accel=-1.0),
                dict(steer_gradient="tan"), dict(gmres_update="pinv"), dict(max_iterations=0),
                dict(dummy_weights=[0.01]), dict(dummy_weights=[0.01, 0.0]),
                dict(residual_limit=0.0), dict(residual_limit=1e-4), dict(time_rate=0.0),
                dict(terminal_weight=0.0), dict(zeta=math.inf), dict(cost="quadratic"),
                dict(solution=[[1.0, 1.0, 1.0, 1.0, 0.0, math.nan]] * 10)):
        with pytest.raises(ValueError):
            tool_registry.invoke(step, None, **{**ok, **bad})
    for bad in (dict(steps=0), dict(record_every=0), dict(time_scale=0.0),
                dict(initial_state=[0.0] * 5), dict(gmres_update="pinv"),
                dict(initial_state=[0.0, 0.0, 0.0, math.inf]), dict(residual_limit=-1.0),
                dict(terminal_weight=-1.0), dict(cost="exact")):
        with pytest.raises(ValueError):
            tool_registry.invoke(sim, None, **bad)


def test_lqr_feedback_is_not_wrapped_by_default(tool_registry):
    """PythonRobotics wraps the LQR feedback steering angle to [-pi, pi), so
    a vehicle several metres off the path steers away from it. The default
    saturates at the steering limit instead; "upstream" keeps the wrap."""
    path = [[0.5 * i, 0.0] for i in range(120)]
    common = dict(path=path, yaw=[0.0] * len(path), curvature=[0.0] * len(path), wheelbase=2.5)
    for name in ("path-tracking.lqr_steer", "path-tracking.lqr_speed_steer"):
        step = dict(common, state=[0.0, 6.0, 0.0, 10.0 / 3.6], prev_cross_track_error=6.0)
        default = tool_registry.invoke(name, None, **step)
        upstream = tool_registry.invoke(name, None, feedback="upstream", **step)
        assert default["steer"] == pytest.approx(-math.pi / 4)  # hard towards the path
        assert upstream["steer"] > 0.0  # away from it
        near = dict(common, state=[0.0, 0.5, 0.0, 10.0 / 3.6], prev_cross_track_error=0.5)
        assert tool_registry.invoke(name, None, **near)["steer"] == pytest.approx(
            tool_registry.invoke(name, None, feedback="upstream", **near)["steer"])
        with pytest.raises(ValueError):
            tool_registry.invoke(name, None, feedback="wrap", **step)

    rollout = dict(common, controller="lqr_steer", initial_state=[0.0, 6.0, 0.0, 0.0],
                   max_time=60.0)
    default = tool_registry.invoke("path-tracking.simulate", None, **rollout)
    upstream = tool_registry.invoke("path-tracking.simulate", None, lqr_feedback="upstream",
                                    **rollout)
    assert default["reached_goal"] and abs(default["trajectory"][-1][1]) < 0.1
    assert not upstream["reached_goal"] and upstream["trajectory"][-1][1] > 6.0
