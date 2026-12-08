"""Unit tests for the curve-paths tool bundle (CPU-only).

Every ``UPSTREAM_*`` constant was measured by running the original
PythonRobotics module on the scenario of its own ``main()`` (numpy 2.4,
scipy 1.17); none is derived from this port.
"""

import math

import numpy as np
import pytest

ALL_TOOLS = [
    "curve-paths.cubic_spline",
    "curve-paths.bspline",
    "curve-paths.bezier",
    "curve-paths.catmull_rom",
    "curve-paths.quintic_polynomial",
    "curve-paths.dubins",
    "curve-paths.reeds_shepp",
    "curve-paths.clothoid",
    "curve-paths.eta3_spline",
]

# -- cubic_spline_planner.py main_2d(): calc_spline_course(x, y, ds=0.1) ------
CUBIC_WAYPOINTS = [[-2.5, 0.7], [0.0, -6.0], [2.5, 5.0], [5.0, 6.5], [7.5, 0.0],
                   [3.0, 5.0], [-1.0, -2.0]]
UPSTREAM_CUBIC_SAMPLES = 432
UPSTREAM_CUBIC_S_END = 43.10047770204104
#: sample index → (x, y, yaw, curvature)
UPSTREAM_CUBIC = {
    0: (-2.5, 0.7, -1.2619119773905885, 6.8550495298089596e-18),
    100: (0.27708203512089474, -4.891782706378052, 1.5051351279186669, 0.04326083780651404),
    250: (7.285402404057355, 3.010683713774716, -1.2966541181744091, -0.08047230444237692),
    431: (-0.999817756777344, -1.999280944483088, -1.8190175778583515, 4.894060652105897e-06),
}

# -- bspline_path.py main(): 50 samples of 5 waypoints --------------------------
BSPLINE_WAYPOINTS = [[-1.0, 0.0], [3.0, -3.0], [4.0, 1.0], [2.0, 1.0], [1.0, 3.0]]
#: approximate_b_spline_path(..., s=0.5): sample index → (x, y, heading)
UPSTREAM_BSPLINE_APPROX = {
    0: (-1.0220229895765633, -0.022019719514204367, -1.1188627247745115),
    10: (1.6496993936871927, -3.3671187846603066, -0.35371043600672464),
    25: (3.724263221479052, -1.3883354152528589, 1.4037884689398032),
    49: (0.8588750586921595, 2.8588960134929104, 2.2423719779950275),
}
#: interpolate_b_spline_path(...): sample index → (x, y, heading)
UPSTREAM_BSPLINE_INTERP = {
    0: (-1.0, 0.0, -1.4779734946740613),
    10: (0.8530613953602291, -4.163638494962697, -0.19749591832787664),
    25: (4.205450141329958, -0.9072199439774903, 1.2343056045847156),
    49: (1.0, 3.0, 1.3465697471726568),
}

# -- bezier_path.py main(): calc_4points_bezier_path, offset 3 -----------------
BEZIER = dict(start=[10.0, 1.0, math.radians(180.0)], goal=[0.0, -3.0, math.radians(-45.0)],
              offset=3.0)
UPSTREAM_BEZIER_CONTROL = [[10.0, 1.0], [6.409890128576997, 1.0000000000000004],
                           [-2.5385910352879697, -0.46140896471203074], [0.0, -3.0]]
UPSTREAM_BEZIER = {0: (10.0, 1.0), 33: (5.247671678933189, 0.5270943041380673),
                   50: (2.630199272944397, -0.0688125974897133), 99: (0.0, -3.0)}
#: point and curvature at t = 0.86, as drawn by upstream's demo
UPSTREAM_BEZIER_T086 = (-0.43699228645169097, -1.9981843895264273)
UPSTREAM_BEZIER_CURVATURE_T086 = 1.2038833111679859

# -- catmull_rom_spline_path.py main(): 100 points per segment ------------------
CATMULL_WAYPOINTS = [[-1.0, -2.0], [1.0, -1.0], [3.0, -2.0], [4.0, -1.0], [3.0, 1.0],
                     [1.0, 2.0], [0.0, 2.0]]
UPSTREAM_CATMULL_SAMPLES = 600  # includes the 5 duplicated segment joins
#: (segment, sample within segment) → (x, y)
UPSTREAM_CATMULL = {(0, 0): (-1.0, -2.0), (0, 50): (-0.11362373866199998, -1.4305621256952752),
                    (0, 99): (1.0, -1.0), (2, 50): (3.693162623067735, -1.6817991155303673),
                    (5, 99): (0.0, 2.0)}

# -- quintic_polynomials_planner.py main() -------------------------------------
QUINTIC = dict(start=[10.0, 10.0, math.radians(10.0)], goal=[30.0, -10.0, math.radians(20.0)],
               start_speed=1.0, start_accel=0.1, goal_speed=1.0, goal_accel=0.1,
               max_accel=1.0, max_jerk=0.5, dt=0.1)
UPSTREAM_QUINTIC_DURATION = 15.0
UPSTREAM_QUINTIC_SAMPLES = 151
#: sample index → (x, y, yaw, v, a, jerk)
UPSTREAM_QUINTIC = {
    50: (16.61013761425127, 6.064611076798098, -0.9129471846369066, 2.664216406735697,
         0.46738291609719923, -0.14617917468169156),
    100: (24.64283165063261, -6.464088536337822, -0.9815465226429224, 2.5072805017389173,
          -0.4960982227252061, -0.14396403793911458),
}
UPSTREAM_QUINTIC_MAX_ACCEL = 0.6371156206692947
UPSTREAM_QUINTIC_MAX_JERK = 0.43389723675695424

# -- dubins_path_planner.py main(): curvature 1, step 0.1 -----------------------
DUBINS = dict(start=[1.0, 1.0, math.radians(45.0)], goal=[-3.0, -3.0, math.radians(-45.0)],
              curvature=1.0)
UPSTREAM_DUBINS_MODES = ["L", "S", "L"]
UPSTREAM_DUBINS_LENGTHS = [3.3531176436132273, 4.76301285963152, 1.3592713367714622]
UPSTREAM_DUBINS_SAMPLES = 94
#: sample index → (x, y, yaw)
UPSTREAM_DUBINS = {31: (-0.3842000528938163, 2.443003989639431, -2.3977871437821365),
                   47: (-1.3069557081674374, 1.0742691947253005, -2.144669500168911)}
#: plan_dubins_path(0, 0, 0, 10, 4, 90 deg, curvature=0.5)
UPSTREAM_DUBINS_HALF_LENGTHS = [0.48995732625372845, 8.24621125123532, 2.6516353273360647]
#: plan_dubins_path(0, 0, 0, 0.5, 0, 180 deg, curvature=1.0)
UPSTREAM_DUBINS_CCC_MODES = ["R", "L", "R"]
UPSTREAM_DUBINS_CCC_LENGTHS = [1.2743144002944589, 5.200264127924982, 0.78435707404073]

# -- reeds_shepp_path_planning.py main(): curvature 0.1, step 0.05 --------------
REEDS_SHEPP = dict(start=[-1.0, -4.0, math.radians(-20.0)], goal=[5.0, 5.0, math.radians(25.0)],
                   curvature=0.1, step_size=0.05)
UPSTREAM_RS_MODES = ["R", "L", "R"]
UPSTREAM_RS_LENGTHS = [-5.228525224523852, 8.522124695006896, 5.896668285556266]
UPSTREAM_RS_LENGTH = 19.647318205087014
UPSTREAM_RS_SAMPLES = 397
UPSTREAM_RS_FORWARD, UPSTREAM_RS_REVERSE = 291, 106
#: sample index → (x, y, yaw)
UPSTREAM_RS = {132: (-4.88710945036231, -3.2402909669120477, 0.30378667205351917),
               198: (-1.9564630834497354, -1.7560931477434796, 0.6337866720535192)}
#: reeds_shepp_path_planning(0, 0, 0, 0, 2, 0, maxc=1.0, step_size=0.1): a sideways shift
UPSTREAM_RS_SHIFT_MODES = ["R", "L", "R", "L"]
UPSTREAM_RS_SHIFT_LENGTHS = [0.5053605102841572, -1.318116071652818, -1.318116071652818,
                             0.5053605102841572]

# -- clothoid_path_planner.py: generate_clothoid_path((0,0), 0, (10,0), yaw, 100)
#    (main() sweeps the goal yaw over [-pi, pi]; pi/4 and -2.0 are two of that family)
#: goal yaw → (path length, start curvature, curvature rate, {sample: (x, y)})
UPSTREAM_CLOTHOID = {
    math.pi / 4: (10.41532410561396, -0.14815039274948838, 0.042928733313785106,
                  {25: (2.5959342049770564, -0.3800195210251623),
                   50: (5.151422467622419, -1.0000476333114068)}),
    -2.0: (12.802838380747271, 0.27641238061080003, -0.06758309793871671,
           {25: (3.0211058535734363, 1.0327140628588911),
            50: (5.828436962216093, 2.6265291395290835)}),
}

# -- eta3_spline_path.py test3(): the five-segment path of the paper's table 1 --
ETA3_POSES = [[0.0, 0.0, 0.0], [4.0, 1.5, 0.0], [5.5, 1.5, 0.0], [7.4377, 1.8235, 0.6667],
              [7.8, 4.3, 1.8], [5.4581, 5.8064, 3.3416]]
ETA3_ETA = [[4.27, 4.27, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1.88, 1.88, 0, 0, 0, 0],
            [7, 10, 10, -10, 4, 4], [2.98, 2.98, 0, 0, 0, 0]]
ETA3_KAPPA = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0.5, 0], [0.5, 0, 0.5, 0]]
#: sample index out of linspace(0, 5, 1001) → (x, y)
UPSTREAM_ETA3 = {100: (2.0, 0.75), 300: (4.75, 1.5),
                 500: (6.492165771446156, 1.5202307685384926),
                 700: (6.710665007130141, 3.2045525657392204),
                 900: (6.933987153687469, 5.52811531562145),
                 1000: (5.4581, 5.8064)}
UPSTREAM_ETA3_SEGMENT_LENGTHS = [4.433166765755424, 1.5, 1.9998241580504375,
                                 7.612177614931295, 3.0804297930867897]


def _wrap(angle):
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi


def _polyline(path):
    return float(sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False)))


def _turn_rates(out):
    """Curvature [1/m] of the circular arc joining each pair of consecutive samples."""
    chord = np.hypot(*np.diff(np.asarray(out["path"]), axis=0).T)
    dyaw = np.abs(_wrap(np.diff(out["yaw"])))
    moving = chord > 1e-9
    # arc = chord * (dyaw / 2) / sin(dyaw / 2); np.sinc(x) is sin(pi x) / (pi x)
    return dyaw[moving] / chord[moving] * np.sinc(dyaw[moving] / (2 * math.pi))


def _is_plain(value):
    if isinstance(value, list):
        return all(_is_plain(v) for v in value)
    return type(value) in (float, int, bool, str)


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert desc.schema.inputs
    assert {"path", "yaw"} <= set(desc.schema.outputs)


def test_outputs_are_plain_python(tool_registry):
    calls = {
        "curve-paths.cubic_spline": dict(waypoints=CUBIC_WAYPOINTS),
        "curve-paths.bspline": dict(waypoints=BSPLINE_WAYPOINTS),
        "curve-paths.bezier": BEZIER,
        "curve-paths.catmull_rom": dict(waypoints=CATMULL_WAYPOINTS),
        "curve-paths.quintic_polynomial": QUINTIC,
        "curve-paths.dubins": DUBINS,
        "curve-paths.reeds_shepp": REEDS_SHEPP,
        "curve-paths.clothoid": dict(start=[0.0, 0.0, 0.0], goal=[10.0, 0.0, 1.0]),
        "curve-paths.eta3_spline": dict(poses=ETA3_POSES),
    }
    assert set(calls) == set(ALL_TOOLS)
    for name, kwargs in calls.items():
        out = tool_registry.invoke(name, None, **kwargs)
        assert set(out) == set(tool_registry.get(name).schema.outputs), name
        assert all(_is_plain(v) for v in out.values()), name
        assert len(out["path"]) == len(out["yaw"]) > 1, name
        assert np.all(np.isfinite(out["path"])) and np.all(np.isfinite(out["yaw"])), name


# -- cubic spline ---------------------------------------------------------------

def test_cubic_spline_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.cubic_spline", None, waypoints=CUBIC_WAYPOINTS, ds=0.1)
    assert set(out) == {"path", "yaw", "curvature", "s", "length"}
    assert len(out["path"]) == len(out["yaw"]) == len(out["curvature"]) == len(out["s"])
    assert len(out["s"]) == UPSTREAM_CUBIC_SAMPLES
    assert out["length"] == pytest.approx(UPSTREAM_CUBIC_S_END)
    for i, (x, y, yaw, k) in UPSTREAM_CUBIC.items():
        assert out["path"][i] == pytest.approx([x, y], abs=1e-9)
        assert out["yaw"][i] == pytest.approx(yaw, abs=1e-9)
        assert out["curvature"][i] == pytest.approx(k, abs=1e-9)


def test_cubic_spline_geometry(tool_registry):
    waypoints = [[0.0, 0.0], [2.0, 1.0], [4.0, 0.0], [6.0, 2.0]]
    out = tool_registry.invoke("curve-paths.cubic_spline", None, waypoints=waypoints, ds=0.05)
    xy, s = np.asarray(out["path"]), np.asarray(out["s"])
    assert out["path"][0] == [0.0, 0.0]
    assert np.allclose(np.diff(s), 0.05) and s[0] == 0.0 and s[-1] < out["length"]
    assert math.dist(out["path"][-1], waypoints[-1]) <= 0.05 + 1e-9  # stops < ds short
    for w in waypoints:  # passes through every waypoint
        assert np.min(np.hypot(*(xy - w).T)) < 0.05
    # yaw is the direction of travel, and is continuous
    heading = np.arctan2(*np.diff(xy, axis=0).T[::-1])
    assert np.max(np.abs(_wrap(heading - np.asarray(out["yaw"])[:-1]))) < 0.05
    assert np.max(np.abs(_wrap(np.diff(out["yaw"])))) < 0.1
    # curvature is the rate of change of yaw along the path
    step = np.hypot(*np.diff(xy, axis=0).T)
    mid = (np.asarray(out["curvature"])[:-1] + np.asarray(out["curvature"])[1:]) / 2
    assert np.allclose(_wrap(np.diff(out["yaw"])) / step, mid, atol=0.02)


def test_cubic_spline_two_points_is_a_line(tool_registry):
    out = tool_registry.invoke("curve-paths.cubic_spline", None,
                               waypoints=[[0.0, 0.0], [3.0, 4.0]], ds=1.0)
    assert out["length"] == pytest.approx(5.0)
    assert out["s"] == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
    assert out["path"][2] == pytest.approx([1.2, 1.6])
    assert out["yaw"] == pytest.approx([math.atan2(4.0, 3.0)] * 5)
    assert out["curvature"] == pytest.approx([0.0] * 5, abs=1e-12)


@pytest.mark.parametrize("kwargs", [
    dict(waypoints=[[0.0, 0.0]]),
    dict(waypoints=[]),
    dict(waypoints=[[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 0.0]]),
    dict(waypoints=[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
    dict(waypoints=[[0.0, 0.0], [1.0, 1.0]], ds=0.0),
])
def test_cubic_spline_invalid_arguments_raise(tool_registry, kwargs):
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.cubic_spline", None, **kwargs)


# -- B-spline, Bezier, Catmull-Rom ----------------------------------------------

@pytest.mark.parametrize("kwargs, reference", [
    (dict(mode="approximation", smoothing=0.5), UPSTREAM_BSPLINE_APPROX),
    (dict(mode="interpolation"), UPSTREAM_BSPLINE_INTERP),
])
def test_bspline_matches_upstream(tool_registry, kwargs, reference):
    out = tool_registry.invoke("curve-paths.bspline", None, waypoints=BSPLINE_WAYPOINTS,
                               n_points=50, **kwargs)
    assert len(out["path"]) == 50
    for i, (x, y, yaw) in reference.items():
        assert out["path"][i] == pytest.approx([x, y], abs=1e-9)
        assert out["yaw"][i] == pytest.approx(yaw, abs=1e-9)


def test_bspline_modes_and_curvature(tool_registry):
    interp = tool_registry.invoke("curve-paths.bspline", None, waypoints=BSPLINE_WAYPOINTS,
                                  n_points=400, mode="interpolation")
    xy = np.asarray(interp["path"])
    for w in BSPLINE_WAYPOINTS:
        assert np.min(np.hypot(*(xy - w).T)) < 0.05
    assert interp["length"] == pytest.approx(_polyline(interp["path"]))
    # true curvature (upstream's exponent typo is not reproduced): d(yaw)/d(arc)
    step = np.hypot(*np.diff(xy, axis=0).T)
    mid = (np.asarray(interp["curvature"])[:-1] + np.asarray(interp["curvature"])[1:]) / 2
    assert np.allclose(_wrap(np.diff(interp["yaw"])) / step, mid, atol=0.02)
    # approximation trades waypoint accuracy for a shorter, smoother path
    approx = tool_registry.invoke("curve-paths.bspline", None, waypoints=BSPLINE_WAYPOINTS,
                                  n_points=400, smoothing=0.5)
    assert approx["length"] < interp["length"]
    assert max(map(abs, approx["curvature"])) < max(map(abs, interp["curvature"]))


def test_bspline_invalid_arguments_raise(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.bspline", None, waypoints=BSPLINE_WAYPOINTS, mode="fit")
    with pytest.raises(ValueError):  # a cubic needs four points
        tool_registry.invoke("curve-paths.bspline", None, waypoints=BSPLINE_WAYPOINTS[:3])
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.bspline", None, waypoints=BSPLINE_WAYPOINTS, degree=6)


def test_bezier_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.bezier", None, **BEZIER)
    assert np.allclose(out["control_points"], UPSTREAM_BEZIER_CONTROL, atol=1e-12)
    for i, point in UPSTREAM_BEZIER.items():
        assert out["path"][i] == pytest.approx(point, abs=1e-9)
    fine = tool_registry.invoke("curve-paths.bezier", None, n_points=101, **BEZIER)
    assert fine["path"][86] == pytest.approx(UPSTREAM_BEZIER_T086, abs=1e-9)
    assert fine["curvature"][86] == pytest.approx(UPSTREAM_BEZIER_CURVATURE_T086)


def test_bezier_honours_end_poses(tool_registry):
    out = tool_registry.invoke("curve-paths.bezier", None, **BEZIER)
    assert out["path"][0] == pytest.approx(BEZIER["start"][:2])
    assert out["path"][-1] == pytest.approx(BEZIER["goal"][:2])
    assert abs(_wrap(out["yaw"][0] - BEZIER["start"][2])) < 1e-9
    assert abs(_wrap(out["yaw"][-1] - BEZIER["goal"][2])) < 1e-9
    assert np.max(np.abs(_wrap(np.diff(out["yaw"])))) < 0.2
    assert out["length"] >= math.dist(BEZIER["start"][:2], BEZIER["goal"][:2])
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.bezier", None, start=[0, 0, 0], goal=[0, 0, 1])
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.bezier", None, start=[0, 0], goal=[1, 1, 1])


def test_catmull_rom_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.catmull_rom", None, waypoints=CATMULL_WAYPOINTS,
                               n_points=100)
    joins = len(CATMULL_WAYPOINTS) - 2
    assert len(out["path"]) == UPSTREAM_CATMULL_SAMPLES - joins  # duplicates dropped
    for (segment, i), point in UPSTREAM_CATMULL.items():
        assert out["path"][segment * 99 + i] == pytest.approx(point, abs=1e-12)


def test_catmull_rom_passes_through_waypoints(tool_registry):
    out = tool_registry.invoke("curve-paths.catmull_rom", None, waypoints=CATMULL_WAYPOINTS,
                               n_points=20)
    assert [out["path"][i * 19] for i in range(len(CATMULL_WAYPOINTS))] == CATMULL_WAYPOINTS
    steps = np.hypot(*np.diff(np.asarray(out["path"]), axis=0).T)
    assert np.all(steps > 0.0)  # no repeated samples
    assert out["length"] == pytest.approx(float(steps.sum()))
    assert np.max(np.abs(_wrap(np.diff(out["yaw"])))) < 0.5  # tangent-continuous
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.catmull_rom", None, waypoints=CATMULL_WAYPOINTS[:2])


# -- quintic polynomial ---------------------------------------------------------

def test_quintic_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.quintic_polynomial", None, **QUINTIC)
    assert out["found"] and out["reason"] == "ok"
    assert out["duration"] == pytest.approx(UPSTREAM_QUINTIC_DURATION)
    assert len(out["time"]) == UPSTREAM_QUINTIC_SAMPLES
    for i, (x, y, yaw, v, a, jerk) in UPSTREAM_QUINTIC.items():
        assert out["path"][i] == pytest.approx([x, y])
        assert [out["yaw"][i], out["v"][i], out["a"][i], out["jerk"][i]] == \
            pytest.approx([yaw, v, a, jerk])
    assert max(map(abs, out["a"])) == pytest.approx(UPSTREAM_QUINTIC_MAX_ACCEL)
    assert max(map(abs, out["jerk"])) == pytest.approx(UPSTREAM_QUINTIC_MAX_JERK)


def test_quintic_boundary_conditions_and_limits(tool_registry):
    out = tool_registry.invoke("curve-paths.quintic_polynomial", None, **QUINTIC)
    assert out["path"][0] == pytest.approx(QUINTIC["start"][:2])
    assert out["path"][-1] == pytest.approx(QUINTIC["goal"][:2])
    assert [out["yaw"][0], out["yaw"][-1]] == pytest.approx([QUINTIC["start"][2], QUINTIC["goal"][2]])
    assert [out["v"][0], out["v"][-1]] == pytest.approx([1.0, 1.0])
    assert [abs(out["a"][0]), abs(out["a"][-1])] == pytest.approx([0.1, 0.1])
    assert max(map(abs, out["a"])) <= QUINTIC["max_accel"]
    assert max(map(abs, out["jerk"])) <= QUINTIC["max_jerk"]
    # speed is the rate of change of position
    speed = np.hypot(*np.diff(np.asarray(out["path"]), axis=0).T) / QUINTIC["dt"]
    assert np.allclose(speed, (np.asarray(out["v"])[:-1] + np.asarray(out["v"])[1:]) / 2, atol=5e-3)
    # looser limits never need longer; a finer search finds a shorter duration
    finer = tool_registry.invoke("curve-paths.quintic_polynomial", None, time_step=1.0, **QUINTIC)
    assert finer["found"] and 5.0 <= finer["duration"] <= out["duration"]


def test_quintic_infeasible_is_clean_exit(tool_registry):
    kwargs = dict(QUINTIC, max_accel=0.01, max_jerk=0.001)
    out = tool_registry.invoke("curve-paths.quintic_polynomial", None, **kwargs)
    assert out == {"found": False, "duration": 0.0, "time": [], "path": [], "yaw": [], "v": [],
                   "a": [], "jerk": [], "reason": out["reason"]}
    assert "max_accel" in out["reason"]
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.quintic_polynomial", None, **dict(QUINTIC, dt=0.0))


# -- Dubins ---------------------------------------------------------------------

def test_dubins_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.dubins", None, step_size=0.1, **DUBINS)
    assert out["found"] and out["reason"] == "ok"
    assert out["modes"] == UPSTREAM_DUBINS_MODES
    assert out["lengths"] == pytest.approx(UPSTREAM_DUBINS_LENGTHS)
    assert out["length"] == pytest.approx(sum(UPSTREAM_DUBINS_LENGTHS))
    assert len(out["path"]) == UPSTREAM_DUBINS_SAMPLES
    for i, (x, y, yaw) in UPSTREAM_DUBINS.items():
        assert out["path"][i] == pytest.approx([x, y], abs=1e-9)
        assert out["yaw"][i] == pytest.approx(yaw, abs=1e-9)


def test_dubins_other_words_match_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.dubins", None, start=[0.0, 0.0, 0.0],
                               goal=[10.0, 4.0, math.radians(90.0)], curvature=0.5)
    assert out["modes"] == ["L", "S", "L"]
    assert out["lengths"] == pytest.approx(UPSTREAM_DUBINS_HALF_LENGTHS)
    out = tool_registry.invoke("curve-paths.dubins", None, start=[0.0, 0.0, 0.0],
                               goal=[0.5, 0.0, math.radians(180.0)], curvature=1.0)
    assert out["modes"] == UPSTREAM_DUBINS_CCC_MODES
    assert out["lengths"] == pytest.approx(UPSTREAM_DUBINS_CCC_LENGTHS)


@pytest.mark.parametrize("curvature", [0.25, 0.5, 1.0, 2.0])
def test_dubins_geometry(tool_registry, curvature):
    start, goal = [0.0, 0.0, 0.3], [6.0, -3.0, -2.0]
    out = tool_registry.invoke("curve-paths.dubins", None, start=start, goal=goal,
                               curvature=curvature, step_size=0.05)
    assert out["path"][0] == pytest.approx(start[:2]) and out["yaw"][0] == pytest.approx(start[2])
    assert out["path"][-1] == pytest.approx(goal[:2], abs=1e-9)
    assert abs(_wrap(out["yaw"][-1] - goal[2])) < 1e-9
    # the sampled polyline is as long as reported, and never turns tighter than allowed
    assert _polyline(out["path"]) == pytest.approx(out["length"], rel=1e-3)
    assert out["length"] >= math.dist(start[:2], goal[:2])
    assert np.max(_turn_rates(out)) <= curvature * (1 + 1e-6)
    # forward only: every step moves along the current heading
    xy = np.asarray(out["path"])
    step = np.diff(xy, axis=0)
    yaw = np.asarray(out["yaw"])[:-1]
    assert np.all(step[:, 0] * np.cos(yaw) + step[:, 1] * np.sin(yaw) > 0.0)
    # samples are step_size apart, except the closing step of each segment
    assert np.max(np.hypot(*step.T)) <= 2 * 0.05 + 1e-9


def test_dubins_selected_types(tool_registry):
    forced = tool_registry.invoke("curve-paths.dubins", None, selected_types=["RSR"], **DUBINS)
    best = tool_registry.invoke("curve-paths.dubins", None, **DUBINS)
    assert forced["found"] and forced["modes"] == ["R", "S", "R"]
    assert forced["length"] > best["length"]
    assert forced["path"][-1] == pytest.approx(DUBINS["goal"][:2], abs=1e-9)
    # LSR does not exist for two poses half a metre apart at unit turning radius
    out = tool_registry.invoke("curve-paths.dubins", None, start=[0.0, 0.0, 0.0],
                               goal=[0.5, 0.0, math.pi], selected_types=["LSR"])
    assert out == {"found": False, "path": [], "yaw": [], "modes": [], "lengths": [],
                   "length": 0.0, "reason": out["reason"]}
    assert "selected_types" in out["reason"]


def test_dubins_invalid_arguments_raise(tool_registry):
    for bad in (dict(curvature=0.0), dict(step_size=-0.1), dict(selected_types=["SLS"]),
                dict(start=[0.0, 0.0])):
        with pytest.raises(ValueError):
            tool_registry.invoke("curve-paths.dubins", None, **{**DUBINS, **bad})


# -- Reeds-Shepp ----------------------------------------------------------------

def test_reeds_shepp_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.reeds_shepp", None, **REEDS_SHEPP)
    assert out["found"] and out["reason"] == "ok"
    assert out["modes"] == UPSTREAM_RS_MODES
    assert out["lengths"] == pytest.approx(UPSTREAM_RS_LENGTHS)
    assert out["length"] == pytest.approx(UPSTREAM_RS_LENGTH)
    assert len(out["path"]) == len(out["directions"]) == UPSTREAM_RS_SAMPLES
    assert out["directions"].count(1) == UPSTREAM_RS_FORWARD
    assert out["directions"].count(-1) == UPSTREAM_RS_REVERSE
    for i, (x, y, yaw) in UPSTREAM_RS.items():
        assert out["path"][i] == pytest.approx([x, y], abs=1e-9)
        assert out["yaw"][i] == pytest.approx(yaw, abs=1e-9)


def test_reeds_shepp_sideways_shift_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.reeds_shepp", None, start=[0.0, 0.0, 0.0],
                               goal=[0.0, 2.0, 0.0], curvature=1.0, step_size=0.1)
    assert out["modes"] == UPSTREAM_RS_SHIFT_MODES
    assert out["lengths"] == pytest.approx(UPSTREAM_RS_SHIFT_LENGTHS)
    assert set(out["directions"]) == {1, -1}


@pytest.mark.parametrize("goal", [[5.0, 5.0, 0.4], [-3.0, 1.0, 2.5], [0.0, 2.0, 0.0],
                                  [-4.0, 0.0, 0.0]])
def test_reeds_shepp_geometry(tool_registry, goal):
    start, curvature = [-1.0, -4.0, -0.35], 0.5
    out = tool_registry.invoke("curve-paths.reeds_shepp", None, start=start, goal=goal,
                               curvature=curvature, step_size=0.05)
    assert out["found"]
    assert out["path"][0] == pytest.approx(start[:2]) and out["yaw"][0] == pytest.approx(start[2])
    assert out["path"][-1] == pytest.approx(goal[:2], abs=1e-9)
    assert abs(_wrap(out["yaw"][-1] - goal[2])) < 1e-9
    assert out["length"] == pytest.approx(sum(abs(v) for v in out["lengths"]))
    assert _polyline(out["path"]) == pytest.approx(out["length"], rel=1e-3)
    assert np.max(_turn_rates(out)) <= curvature * (1 + 1e-6)
    # heading is continuous even across cusps, and each step follows `directions`
    assert np.max(np.abs(_wrap(np.diff(out["yaw"])))) <= 0.05 * curvature + 1e-9
    step = np.diff(np.asarray(out["path"]), axis=0)
    yaw = np.asarray(out["yaw"])[1:]
    along = step[:, 0] * np.cos(yaw) + step[:, 1] * np.sin(yaw)
    moving = np.hypot(*step.T) > 1e-9
    assert np.all(np.sign(along[moving]) == np.asarray(out["directions"])[1:][moving])
    # reversing can only help: never longer than the forward-only optimum
    forward = tool_registry.invoke("curve-paths.dubins", None, start=start, goal=goal,
                                   curvature=curvature)
    assert out["length"] <= forward["length"] + 0.05


def test_reeds_shepp_straight_reverse(tool_registry):
    out = tool_registry.invoke("curve-paths.reeds_shepp", None, start=[0.0, 0.0, 0.0],
                               goal=[-4.0, 0.0, 0.0], curvature=1.0, step_size=0.1)
    assert out["length"] == pytest.approx(4.0)  # also what upstream returns
    assert set(out["directions"]) == {-1}
    assert np.allclose(np.asarray(out["path"])[:, 1], 0.0) and np.allclose(out["yaw"], 0.0)


def test_reeds_shepp_clean_exits(tool_registry):
    empty = {"found": False, "path": [], "yaw": [], "directions": [], "modes": [],
             "lengths": [], "length": 0.0}
    # upstream gives up (returns no path) when a segment is shorter than the step
    out = tool_registry.invoke("curve-paths.reeds_shepp", None, start=[0.0, 0.0, 0.0],
                               goal=[1.0, 1.0, 1.0], curvature=1.0, step_size=5.0)
    assert out == {**empty, "reason": out["reason"]} and "step_size" in out["reason"]
    out = tool_registry.invoke("curve-paths.reeds_shepp", None, start=[1.0, 2.0, 0.5],
                               goal=[1.0, 2.0, 0.5 + 2 * math.pi])
    assert out == {**empty, "reason": out["reason"]} and "coincide" in out["reason"]
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.reeds_shepp", None, start=[0.0, 0.0, 0.0],
                             goal=[1.0, 1.0, 1.0], curvature=-1.0)


# -- clothoid -------------------------------------------------------------------

@pytest.mark.parametrize("goal_yaw", list(UPSTREAM_CLOTHOID))
def test_clothoid_matches_upstream(tool_registry, goal_yaw):
    length, kappa, rate, samples = UPSTREAM_CLOTHOID[goal_yaw]
    out = tool_registry.invoke("curve-paths.clothoid", None, start=[0.0, 0.0, 0.0],
                               goal=[10.0, 0.0, goal_yaw], n_points=100)
    assert out["found"] and out["reason"] == "ok"
    assert out["length"] == pytest.approx(length)
    assert out["curvature"][0] == pytest.approx(kappa)
    assert out["curvature_rate"] == pytest.approx(rate)
    for i, point in samples.items():
        assert out["path"][i] == pytest.approx(point, abs=1e-9)


def test_clothoid_geometry(tool_registry):
    start, goal = [1.0, 2.0, 0.3], [6.0, 7.0, 1.2]
    out = tool_registry.invoke("curve-paths.clothoid", None, start=start, goal=goal, n_points=200)
    assert out["path"][0] == pytest.approx(start[:2])
    assert out["path"][-1] == pytest.approx(goal[:2], abs=1e-6)
    assert out["yaw"][0] == pytest.approx(start[2])
    assert abs(_wrap(out["yaw"][-1] - goal[2])) < 1e-6
    assert _polyline(out["path"]) == pytest.approx(out["length"], rel=1e-4)
    # equal arc spacing, linearly varying curvature
    steps = np.hypot(*np.diff(np.asarray(out["path"]), axis=0).T)
    assert np.ptp(steps) < 1e-4
    ds = out["length"] / 199
    assert np.allclose(np.diff(out["curvature"]), out["curvature_rate"] * ds)
    # a straight-ahead goal is a straight line
    line = tool_registry.invoke("curve-paths.clothoid", None, start=[0.0, 0.0, 0.0],
                                goal=[5.0, 0.0, 0.0], n_points=11)
    assert line["length"] == pytest.approx(5.0)
    assert np.allclose(line["curvature"], 0.0, atol=1e-9)
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.clothoid", None, start=[0.0, 0.0, 0.0],
                             goal=[0.0, 0.0, 1.0])


# -- eta^3 spline ---------------------------------------------------------------

def test_eta3_spline_matches_upstream(tool_registry):
    out = tool_registry.invoke("curve-paths.eta3_spline", None, poses=ETA3_POSES, eta=ETA3_ETA,
                               kappa=ETA3_KAPPA, n_points=1001)
    for i, point in UPSTREAM_ETA3.items():
        assert out["path"][i] == pytest.approx(point, abs=1e-9)
    assert out["segment_lengths"] == pytest.approx(UPSTREAM_ETA3_SEGMENT_LENGTHS)
    assert out["length"] == pytest.approx(sum(UPSTREAM_ETA3_SEGMENT_LENGTHS))
    # interpolates each pose with the requested heading and curvature
    for seg, pose in enumerate(ETA3_POSES[:-1]):
        i = seg * 200
        assert out["path"][i] == pytest.approx(pose[:2], abs=1e-9)
        if ETA3_ETA[seg][0]:  # heading is undefined where the tangent vanishes
            assert abs(_wrap(out["yaw"][i] - pose[2])) < 1e-9
            assert out["curvature"][i] == pytest.approx(ETA3_KAPPA[seg][0], abs=1e-9)
    assert out["curvature"][-1] == pytest.approx(ETA3_KAPPA[-1][2], abs=1e-9)
    assert abs(_wrap(out["yaw"][-1] - ETA3_POSES[-1][2])) < 1e-9


def test_eta3_spline_defaults_and_errors(tool_registry):
    poses = [[0.0, 0.0, 0.0], [4.0, 3.0, 0.0], [8.0, 3.0, 0.5]]
    out = tool_registry.invoke("curve-paths.eta3_spline", None, poses=poses, n_points=201)
    assert [out["path"][0], out["path"][100], out["path"][-1]] == \
        [pytest.approx(p[:2], abs=1e-9) for p in poses]
    assert [out["yaw"][0], out["yaw"][100], out["yaw"][-1]] == pytest.approx([0.0, 0.0, 0.5])
    assert [out["curvature"][0], out["curvature"][100], out["curvature"][-1]] == \
        pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert np.max(np.abs(_wrap(np.diff(out["yaw"])))) < 0.1  # heading is continuous
    assert _polyline(out["path"]) == pytest.approx(out["length"], rel=1e-3)
    assert len(out["segment_lengths"]) == 2
    with pytest.raises(ValueError):
        tool_registry.invoke("curve-paths.eta3_spline", None, poses=poses[:1])
    with pytest.raises(ValueError):  # one eta row per segment
        tool_registry.invoke("curve-paths.eta3_spline", None, poses=poses, eta=[[1.0] * 6])
