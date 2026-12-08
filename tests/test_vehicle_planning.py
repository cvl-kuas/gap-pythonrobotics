"""Unit tests for the vehicle-planning tool bundle (CPU-only)."""

import math

import numpy as np
import pytest

HYBRID = "vehicle-planning.hybrid_a_star"
TRAJECTORY = "vehicle-planning.trajectory_generator"
TABLE = "vehicle-planning.lookup_table"
LATTICE = "vehicle-planning.state_lattice"

# upstream car.py defaults
WB, W, LF, LB, MAX_STEER = 3.0, 2.0, 3.3, 1.0, 0.6

# ---------------------------------------------------------------------------
# Reference values measured by running PythonRobotics itself
# (PathPlanning/HybridAStar/hybrid_a_star.py, hybrid_a_star_planning()).
# ---------------------------------------------------------------------------
#: main() demo scene: samples, length [m], cost, expanded nodes, reverse samples.
UP_DEMO = dict(n=1235, length=122.99931882918196, cost=283.1136779196238, expanded=32,
               n_reverse=64, last=[50.0, 50.0, -1.5707963267948966])
#: 30 x 20 m box with a half wall at x = 15, U-turn around it.
UP_HALF_WALL = dict(n=270, length=26.480997855070743, cost=33.681295343148534, expanded=2,
                    n_reverse=0)
#: empty 30 x 20 m box, goal facing backwards: one Reeds-Shepp curve with a reversal.
UP_TURN_AROUND = dict(n=235, length=23.005686411613418, cost=164.35830355963424, expanded=1,
                      n_reverse=70)

# ModelPredictiveTrajectoryGenerator/trajectory_generator.py, optimize_trajectory().
#: optimize_trajectory_demo(): target (5, 2, 90 deg), k0 = 0, init_p = [6, 0, 0].
UP_TRAJ_DEMO = dict(params=[5.8466347776519605, 0.2030953847277296, 0.6833698451744052], n=60,
                    last=[4.99392345573043, 1.9957144691644462, 1.5715450052614743],
                    error=0.007473331536125276)
#: target (10, 3, 0.3), k0 = 0.2, init_p = [10, 0, 0].
UP_TRAJ_K0 = dict(params=[10.45486237372141, -0.02073381150736694, 0.04789316704570001], n=106)
#: target (7, 3, 2.8), k0 = 0, init_p = [8, 0.2, 0]: the yaw error crosses the +-pi seam
#: while the Jacobian is differenced, so upstream's unwrapped Jacobian matters here.
UP_TRAJ_SEAM = dict(params=[13.355836548355514, 0.2765823746713312, 1.391980293472963], n=135)

# lookup_table_generator.py, generate_lookup_table(): 80 states, all converge.
UP_TABLE_ROWS = 81
UP_TABLE_ROW_40 = [24.98471155839339, 17.98274483023508, 0.5266809346220684,
                   32.85582870008312, 0.056753082297990656, -0.1309029933406947]
UP_TABLE_ROW_80 = [24.9600191731907, 17.989094171092077, 0.011594018486176694,
                   33.09956806415245, 0.05634561447882401, -0.2240229728074943]

# StateLatticePlanner/state_lattice_planner.py: (requested, converged) and sample result
# rows [x_end, y_end, yaw_end, s, km, kf] of generate_path() for the five demos in main().
UP_LATTICE = {
    "uniform1": dict(
        kwargs=dict(mode="uniform_polar", k0=0.0, nxy=5, nh=3, d=20.0,
                    a_min=-math.radians(45.0), a_max=math.radians(45.0),
                    p_min=-math.radians(45.0), p_max=math.radians(45.0)),
        n=(15, 15),
        rows={0: [14.10595468497642, -14.163729988311804, -1.5682681023234006,
                  23.380658812582, -0.10155667851128711, 0.004757708055363477],
              14: [14.140880124858459, 14.135475235981561, 1.5708154123327338,
                   23.37197794933639, 0.10129535705909924, -0.0028855641324526684]}),
    "uniform2": dict(
        kwargs=dict(mode="uniform_polar", k0=0.1, nxy=6, nh=3, d=20.0,
                    a_min=math.radians(10.0), a_max=math.radians(45.0),
                    p_min=-math.radians(20.0), p_max=math.radians(20.0)),
        n=(18, 18),
        rows={9: [17.12590129427081, 10.29541265622421, 0.19414459599599354,
                  20.421202670847993, 0.028733328960710444, -0.15783346842776247]}),
    "biased1": dict(
        kwargs=dict(mode="biased_polar", k0=0.0, nxy=30, nh=2, d=20.0, ns=100, goal_angle=0.0,
                    a_min=math.radians(-45.0), a_max=math.radians(45.0),
                    p_min=-math.radians(20.0), p_max=math.radians(20.0)),
        n=(58, 58),
        rows={29: [19.88012518815249, -0.8943798743797655, 0.3071959684486094,
                   19.979736701974765, -0.006547264051110436, 0.11921895652263612]}),
    "biased2": dict(  # nh == 1: upstream's heading offset is (p_max - p_min) / 2
        kwargs=dict(mode="biased_polar", k0=0.0, nxy=30, nh=1, d=20.0, ns=100,
                    goal_angle=math.radians(30.0), a_min=0.0, a_max=math.radians(45.0),
                    p_min=-math.radians(20.0), p_max=math.radians(20.0),
                    single_heading="upstream"),
        n=(29, 29),
        rows={14: [17.354972243642706, 9.940162527935783, 0.8686007733270964,
                   21.125744384337864, 0.0739864075260834, -0.049246868802640315]}),
    "lane1": dict(
        kwargs=dict(mode="lane", k0=0.0, l_center=10.0, l_heading=0.0, l_width=3.0,
                    v_width=1.0, d=10.0, nxy=5),
        n=(5, 5),
        rows={0: [9.949296446167514, 9.012794919490316, -0.03380544257617979,
                  14.80629646029711, 0.1484788397783845, -0.5728811375702658],
              4: [10.044011975375756, 10.994515621439252, -0.02426918957112134,
                  16.936859516012184, 0.14588080231733724, -0.5666197335033576]}),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _demo_scene():
    """The scene of PythonRobotics' hybrid_a_star.py main()."""
    pts = [[float(i), 0.0] for i in range(60)] + [[60.0, float(i)] for i in range(60)]
    pts += [[float(i), 60.0] for i in range(61)] + [[0.0, float(i)] for i in range(61)]
    pts += [[20.0, float(i)] for i in range(40)] + [[40.0, 60.0 - i] for i in range(40)]
    return dict(start=[10.0, 10.0, math.radians(90.0)], goal=[50.0, 50.0, math.radians(-90.0)],
                obstacles=pts)


def _box(width, height, extra=()):
    pts = []
    for i in range(width + 1):
        pts += [[float(i), 0.0], [float(i), float(height)]]
    for i in range(height + 1):
        pts += [[0.0, float(i)], [float(width), float(i)]]
    return pts + [[float(x), float(y)] for x, y in extra]


def _footprint_clear(out, obstacles, lf=LF, lb=LB, width=W):
    """No obstacle point inside the car rectangle at any path sample (brute force)."""
    obs = np.asarray(obstacles, dtype=float)
    xy, yaw = np.asarray(out["path"]), np.asarray(out["yaw"])
    dx = obs[None, :, 0] - xy[:, None, 0]
    dy = obs[None, :, 1] - xy[:, None, 1]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    rx, ry = dx * c + dy * s, -dx * s + dy * c
    inside = (rx <= lf) & (rx >= -lb) & (np.abs(ry) <= width / 2.0)
    return not inside.any()


def _max_curvature(out):
    """Largest |d yaw| / d s between consecutive, distinct path samples."""
    xy, yaw = np.asarray(out["path"]), np.asarray(out["yaw"])
    ds = np.hypot(*np.diff(xy, axis=0).T)
    dyaw = np.abs((np.diff(yaw) + math.pi) % (2.0 * math.pi) - math.pi)
    moving = ds > 1e-9
    assert np.all(dyaw[~moving] < 1e-9)  # repeated points keep their heading
    return float((dyaw[moving] / ds[moving]).max())


def _check_hybrid(out, scene, ref):
    assert out["found"] and out["reason"] == "ok"
    assert len(out["path"]) == len(out["yaw"]) == len(out["directions"]) == ref["n"]
    assert out["length"] == pytest.approx(ref["length"], rel=1e-9)
    assert out["cost"] == pytest.approx(ref["cost"], rel=1e-9)
    assert out["expanded"] == ref["expanded"]
    assert out["directions"].count(-1) == ref["n_reverse"]
    assert set(out["directions"]) <= {1, -1}
    # physics: starts and ends on the requested poses, never touches an obstacle,
    # never turns tighter than the steering limit allows
    assert out["path"][0] == pytest.approx(scene["start"][:2])
    assert out["yaw"][0] == pytest.approx(scene["start"][2])
    assert out["path"][-1] == pytest.approx(scene["goal"][:2], abs=1e-9)
    assert math.cos(out["yaw"][-1] - scene["goal"][2]) == pytest.approx(1.0, abs=1e-12)
    assert _footprint_clear(out, scene["obstacles"])
    assert _max_curvature(out) <= math.tan(MAX_STEER) / WB * (1.0 + 1e-3)
    # samples are at most one motion step apart
    assert np.hypot(*np.diff(np.asarray(out["path"]), axis=0).T).max() <= 0.1 + 1e-9


def _end_row(entry):
    return [*entry["path"][-1], entry["yaw"][-1], *entry["params"]]


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,inputs,outputs", [
    (HYBRID, {"start", "goal", "obstacles", "xy_resolution", "yaw_resolution", "wheelbase",
              "width", "max_steer"},
     {"found", "path", "yaw", "directions", "length", "expanded", "reason"}),
    (TRAJECTORY, {"target", "k0", "initial_params", "v", "wheelbase", "max_iter",
                  "cost_threshold"},
     {"converged", "params", "path", "yaw", "final_error", "iterations", "reason"}),
    (TABLE, {"x_values", "y_values", "yaw_values", "k0"}, {"table", "n_requested", "n_converged"}),
    (LATTICE, {"mode", "k0", "nxy", "nh", "d", "lookup_table"},
     {"paths", "n_requested", "n_converged"}),
])
def test_registered_with_schema(tool_registry, name, inputs, outputs):
    desc = tool_registry.get(name)
    assert desc.summary
    assert inputs <= set(desc.schema.inputs)
    assert outputs <= set(desc.schema.outputs)


# ---------------------------------------------------------------------------
# hybrid A*
# ---------------------------------------------------------------------------
def test_hybrid_a_star_matches_upstream_demo(tool_registry):
    scene = _demo_scene()
    out = tool_registry.invoke(HYBRID, None, **scene)
    _check_hybrid(out, scene, UP_DEMO)
    assert [*out["path"][-1], out["yaw"][-1]] == pytest.approx(UP_DEMO["last"], abs=1e-9)
    # the route really goes around both walls: over the first, under the second
    xy = np.asarray(out["path"])
    assert xy[np.abs(xy[:, 0] - 20.0) < 0.5, 1].min() > 40.0
    assert xy[np.abs(xy[:, 0] - 40.0) < 0.5, 1].max() < 20.0


def test_hybrid_a_star_matches_upstream_half_wall(tool_registry):
    scene = dict(start=[6.0, 6.0, math.radians(90.0)], goal=[24.0, 6.0, math.radians(-90.0)],
                 obstacles=_box(30, 20, [(15, i) for i in range(12)]))
    _check_hybrid(tool_registry.invoke(HYBRID, None, **scene), scene, UP_HALF_WALL)


def test_hybrid_a_star_reverses_to_turn_around(tool_registry):
    scene = dict(start=[6.0, 10.0, 0.0], goal=[24.0, 10.0, math.radians(180.0)],
                 obstacles=_box(30, 20))
    out = tool_registry.invoke(HYBRID, None, **scene)
    _check_hybrid(out, scene, UP_TURN_AROUND)
    assert 1 in out["directions"] and -1 in out["directions"]


def test_hybrid_a_star_custom_vehicle(tool_registry):
    """A small robot on a fine grid threads a gap the default car cannot use."""
    gap_wall = [(10.0, y / 2.0) for y in range(0, 25) if not 5.0 < y / 2.0 < 7.0]
    scene = dict(start=[4.0, 3.0, 0.0], goal=[16.0, 9.0, 0.0], obstacles=_box(20, 12, gap_wall))
    car = dict(wheelbase=0.8, width=0.8, front_length=1.0, rear_length=0.2, max_steer=0.5)
    out = tool_registry.invoke(HYBRID, None, xy_resolution=1.0, max_expansions=400, **scene,
                               **car)
    assert out["found"], out["reason"]
    assert out["path"][0] == pytest.approx(scene["start"][:2])
    assert out["path"][-1] == pytest.approx(scene["goal"][:2], abs=1e-9)
    assert math.cos(out["yaw"][-1] - scene["goal"][2]) == pytest.approx(1.0, abs=1e-12)
    assert _footprint_clear(out, scene["obstacles"], lf=1.0, lb=0.2, width=0.8)
    assert _max_curvature(out) <= math.tan(0.5) / 0.8 * (1.0 + 1e-3)
    xy = np.asarray(out["path"])
    crossing = xy[np.abs(xy[:, 0] - 10.0) < 0.2, 1]
    assert crossing.min() > 5.0 and crossing.max() < 7.0  # through the gap
    # the default 2 m wide car does not fit through the 2 m gap
    big = tool_registry.invoke(HYBRID, None, max_expansions=30, **scene)
    assert not big["found"]


def test_hybrid_a_star_clean_failures(tool_registry):
    walled = _box(16, 10, [(8, i) for i in range(11)])
    kw = dict(start=[4.0, 5.0, 0.0], goal=[12.0, 5.0, 0.0], obstacles=walled)
    out = tool_registry.invoke(HYBRID, None, **kw)
    assert out == {"found": False, "path": [], "yaw": [], "directions": [], "length": 0.0,
                   "cost": 0.0, "expanded": out["expanded"], "reason": out["reason"]}
    assert "open set exhausted" in out["reason"] and out["expanded"] > 1

    out = tool_registry.invoke(HYBRID, None, max_expansions=5, **kw)
    assert not out["found"] and "max_expansions" in out["reason"] and out["expanded"] == 5

    out = tool_registry.invoke(HYBRID, None, start=[7.5, 5.0, 0.0], goal=[12.0, 5.0, 0.0],
                               obstacles=walled)
    assert not out["found"] and "start" in out["reason"]
    out = tool_registry.invoke(HYBRID, None, start=[4.0, 5.0, 0.0], goal=[12.0, 9.5, 0.0],
                               obstacles=walled)
    assert not out["found"] and "goal" in out["reason"]


def test_hybrid_a_star_start_equals_goal(tool_registry):
    out = tool_registry.invoke(HYBRID, None, start=[5.0, 5.0, 0.3], goal=[5.0, 5.0, 0.3],
                               obstacles=_box(16, 10))
    assert out["found"] and out["path"] == [[5.0, 5.0]] and out["length"] == 0.0


def test_hybrid_a_star_invalid_arguments(tool_registry):
    good = dict(start=[5.0, 5.0, 0.0], goal=[10.0, 5.0, 0.0], obstacles=_box(16, 10))
    for bad in (dict(obstacles=[]), dict(start=[5.0, 5.0]), dict(xy_resolution=0.0),
                dict(yaw_resolution=-0.1), dict(motion_resolution=0.0), dict(n_steer=1),
                dict(max_steer=2.0), dict(wheelbase=0.0), dict(width=-1.0),
                dict(goal=[10.0, float("nan"), 0.0])):
        with pytest.raises(ValueError):
            tool_registry.invoke(HYBRID, None, **{**good, **bad})


# ---------------------------------------------------------------------------
# model predictive trajectory generator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("yaw_jacobian", ["wrapped", "upstream"])
def test_trajectory_generator_matches_upstream_demo(tool_registry, yaw_jacobian):
    target = [5.0, 2.0, math.radians(90.0)]
    out = tool_registry.invoke(TRAJECTORY, None, target=target, k0=0.0,
                               initial_params=[6.0, 0.0, 0.0], yaw_jacobian=yaw_jacobian)
    assert out["converged"] and out["reason"] == "ok"
    assert out["params"] == pytest.approx(UP_TRAJ_DEMO["params"], rel=1e-9)
    assert len(out["path"]) == len(out["yaw"]) == UP_TRAJ_DEMO["n"]
    assert [*out["path"][-1], out["yaw"][-1]] == pytest.approx(UP_TRAJ_DEMO["last"], rel=1e-9)
    assert out["final_error"] == pytest.approx(UP_TRAJ_DEMO["error"], rel=1e-6)
    # geometry: starts at the vehicle origin, ends on the target, steps are ds long
    assert out["path"][0] == [0.0, 0.0] and out["yaw"][0] == 0.0
    end_error = math.hypot(out["path"][-1][0] - target[0], out["path"][-1][1] - target[1],
                           out["yaw"][-1] - target[2])
    assert end_error == pytest.approx(out["final_error"]) and end_error <= 0.1
    steps = np.hypot(*np.diff(np.asarray(out["path"]), axis=0).T)
    assert steps == pytest.approx(np.full(len(steps), steps[0]))
    assert steps[0] == pytest.approx(0.1)
    # s is rounded up to whole steps: the driven length is ceil(s / ds) * ds
    assert len(steps) == math.ceil(out["params"][0] / 0.1)


def test_trajectory_generator_initial_steering_matches_upstream(tool_registry):
    out = tool_registry.invoke(TRAJECTORY, None, target=[10.0, 3.0, 0.3], k0=0.2,
                               initial_params=[10.0, 0.0, 0.0])
    assert out["converged"]
    assert out["params"] == pytest.approx(UP_TRAJ_K0["params"], rel=1e-9)
    assert len(out["path"]) == UP_TRAJ_K0["n"]
    # the path leaves the origin turning left at tan(k0) / wheelbase
    first_turn = (out["yaw"][1] - out["yaw"][0]) / math.dist(out["path"][0], out["path"][1])
    assert first_turn == pytest.approx(math.tan(0.2) / 1.0, rel=1e-6)


def test_trajectory_generator_yaw_jacobian_modes(tool_registry):
    """Where the yaw error crosses +-pi the two Jacobians give different iterations."""
    kw = dict(target=[7.0, 3.0, 2.8], k0=0.0, initial_params=[8.0, 0.2, 0.0])
    up = tool_registry.invoke(TRAJECTORY, None, yaw_jacobian="upstream", **kw)
    assert up["converged"]
    assert up["params"] == pytest.approx(UP_TRAJ_SEAM["params"], rel=1e-9)
    assert len(up["path"]) == UP_TRAJ_SEAM["n"]

    fixed = tool_registry.invoke(TRAJECTORY, None, **kw)
    assert fixed["converged"]
    assert fixed["params"] != pytest.approx(up["params"], rel=1e-3)
    # ground truth for the default: the path it returns does end on the target pose
    x, y = fixed["path"][-1]
    dyaw = (fixed["yaw"][-1] - 2.8 + math.pi) % (2.0 * math.pi) - math.pi
    assert math.hypot(x - 7.0, y - 3.0, dyaw) <= 0.1
    assert fixed["params"][0] < up["params"][0]  # and gets there on a shorter arc


def test_trajectory_generator_scales_with_wheelbase(tool_registry):
    out = tool_registry.invoke(TRAJECTORY, None, target=[10.0, 2.0, 0.2], wheelbase=2.5)
    assert out["converged"]
    assert math.hypot(out["path"][-1][0] - 10.0, out["path"][-1][1] - 2.0) <= 0.1
    xy, yaw = np.asarray(out["path"]), np.asarray(out["yaw"])
    curvature = np.abs(np.diff(yaw)) / np.hypot(*np.diff(xy, axis=0).T)
    steer_bound = max(abs(out["params"][1]), abs(out["params"][2])) * 1.3  # parabola overshoot
    assert curvature.max() <= math.tan(steer_bound) / 2.5


def test_trajectory_generator_clean_failures(tool_registry):
    out = tool_registry.invoke(TRAJECTORY, None, target=[-5.0, 0.0, 0.0])
    assert not out["converged"] and "did not converge" in out["reason"]
    assert out["path"] == [] and out["yaw"] == [] and len(out["params"]) == 3
    assert math.isfinite(out["final_error"]) and out["final_error"] > 0.1

    out = tool_registry.invoke(TRAJECTORY, None, target=[5.0, 2.0, math.radians(90.0)],
                               initial_params=[6.0, 0.0, 0.0], max_iter=2)
    assert not out["converged"] and "max_iter=2" in out["reason"] and out["iterations"] == 2


def test_trajectory_generator_invalid_arguments(tool_registry):
    for bad in (dict(target=[1.0, 2.0]), dict(target=[5.0, 2.0, 0.0], wheelbase=0.0),
                dict(target=[5.0, 2.0, 0.0], ds=0.0), dict(target=[5.0, 2.0, 0.0], v=-1.0),
                dict(target=[5.0, 2.0, 0.0], max_iter=0),
                dict(target=[5.0, 2.0, 0.0], initial_params=[6.0, 0.0]),
                dict(target=[5.0, 2.0, 0.0], sampling_distance=[0.5, 0.0, 0.02]),
                dict(target=[5.0, 2.0, 0.0], yaw_jacobian="exact")):
        with pytest.raises(ValueError):
            tool_registry.invoke(TRAJECTORY, None, **bad)


# ---------------------------------------------------------------------------
# lookup table
# ---------------------------------------------------------------------------
def test_lookup_table_matches_upstream(tool_registry):
    out = tool_registry.invoke(TABLE, None)
    assert out["n_requested"] == out["n_converged"] == UP_TABLE_ROWS - 1
    assert len(out["table"]) == UP_TABLE_ROWS
    assert out["table"][0] == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert out["table"][40] == pytest.approx(UP_TABLE_ROW_40, rel=1e-9)
    assert out["table"][80] == pytest.approx(UP_TABLE_ROW_80, rel=1e-9)


def test_lookup_table_small_and_usable(tool_registry):
    out = tool_registry.invoke(TABLE, None, x_values=[8.0, 12.0], y_values=[0.0, 3.0],
                               yaw_values=[0.0], wheelbase=2.0)
    assert out["n_requested"] == 4 and out["n_converged"] == 4 and len(out["table"]) == 5
    targets = [[8.0, 0.0], [12.0, 0.0], [8.0, 3.0], [12.0, 3.0]]
    for row, target in zip(out["table"][1:], targets, strict=True):
        assert math.dist(row[:2], target) <= 0.1  # the row's end pose is the one reached
        assert row[3] >= math.hypot(*target) - 0.1  # arc length is at least the chord
    fan = tool_registry.invoke(LATTICE, None, mode="lane", l_center=2.0, d=10.0, nxy=3,
                               wheelbase=2.0, lookup_table=out["table"])
    assert fan["n_converged"] == fan["n_requested"] == 3


def test_lookup_table_invalid_arguments(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke(TABLE, None, x_values=[])
    with pytest.raises(ValueError):
        tool_registry.invoke(TABLE, None, y_values=[float("inf")])


# ---------------------------------------------------------------------------
# state lattice
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", sorted(UP_LATTICE))
def test_state_lattice_matches_upstream(tool_registry, case):
    ref = UP_LATTICE[case]
    out = tool_registry.invoke(LATTICE, None, **ref["kwargs"])
    assert (out["n_requested"], out["n_converged"]) == ref["n"]
    assert len(out["paths"]) == out["n_converged"]
    for index, row in ref["rows"].items():
        assert _end_row(out["paths"][index]) == pytest.approx(row, rel=1e-9, abs=1e-12)
    for entry in out["paths"]:  # every returned path starts at the origin, ends on its target
        assert entry["path"][0] == [0.0, 0.0]
        dyaw = (entry["yaw"][-1] - entry["target"][2] + math.pi) % (2.0 * math.pi) - math.pi
        assert math.hypot(entry["path"][-1][0] - entry["target"][0],
                          entry["path"][-1][1] - entry["target"][1], dyaw) <= 0.1


def test_state_lattice_sampling_geometry(tool_registry):
    a, p = math.radians(45.0), math.radians(45.0)
    out = tool_registry.invoke(LATTICE, None, mode="uniform_polar", nxy=5, nh=3, d=20.0,
                               a_min=-a, a_max=a, p_min=-p, p_max=p)
    targets = np.asarray([e["target"] for e in out["paths"]])
    assert np.hypot(targets[:, 0], targets[:, 1]) == pytest.approx(np.full(15, 20.0))
    bearings = np.arctan2(targets[:, 1], targets[:, 0])
    assert bearings[::3] == pytest.approx(np.linspace(-a, a, 5))
    assert targets[:, 2] - bearings == pytest.approx(np.tile([-p, 0.0, p], 5), abs=1e-12)

    lane = tool_registry.invoke(LATTICE, None, mode="lane", l_center=10.0, l_width=3.0,
                                v_width=1.0, d=10.0, nxy=5)
    assert [e["target"] for e in lane["paths"]] == [[10.0, y, 0.0]
                                                    for y in (9.0, 9.5, 10.0, 10.5, 11.0)]

    biased = tool_registry.invoke(LATTICE, None, **UP_LATTICE["biased1"]["kwargs"])
    bearing = np.asarray([math.atan2(e["target"][1], e["target"][0]) for e in biased["paths"]])
    # more than half of the samples fall in the third of the arc around the goal bearing
    assert np.mean(np.abs(bearing) < math.radians(15.0)) > 0.5


def test_state_lattice_single_heading_is_centred_by_default(tool_registry):
    kw = dict(mode="uniform_polar", nxy=3, nh=1, d=15.0, a_min=-0.3, a_max=0.3,
              p_min=-0.1, p_max=0.3)
    out = tool_registry.invoke(LATTICE, None, **kw)
    assert out["n_converged"] == 3
    for entry, bearing in zip(out["paths"], (-0.3, 0.0, 0.3), strict=True):
        assert entry["target"][2] == pytest.approx(bearing + 0.1)  # centre of [p_min, p_max]
    up = tool_registry.invoke(LATTICE, None, single_heading="upstream", **kw)
    for entry, bearing in zip(up["paths"], (-0.3, 0.0, 0.3), strict=True):
        assert entry["target"][2] == pytest.approx(bearing + 0.2)  # half width, as upstream


def test_state_lattice_reports_unconverged_targets(tool_registry):
    out = tool_registry.invoke(LATTICE, None, mode="uniform_polar", nxy=3, nh=1, d=20.0,
                               a_min=-0.4, a_max=0.4, p_min=0.0, p_max=0.0, max_iter=1)
    assert out["n_requested"] == 3
    assert out["n_converged"] == len(out["paths"]) < 3


def test_state_lattice_invalid_arguments(tool_registry):
    for bad in (dict(mode="grid"), dict(nxy=1), dict(nh=0), dict(d=0.0),
                dict(mode="biased_polar", ns=2), dict(single_heading="middle"),
                dict(lookup_table=[[1.0, 0.0, 0.0]]), dict(d=float("nan"))):
        with pytest.raises(ValueError):
            tool_registry.invoke(LATTICE, None, **bad)
