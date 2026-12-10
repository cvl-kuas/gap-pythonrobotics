"""Unit tests for the trajectory-generation tool bundle (CPU-only).

Every ``UPSTREAM_*`` constant was measured by running the original
PythonRobotics code on its own demo inputs (matplotlib off).
"""

import math

import numpy as np
import pytest

T = "trajectory-generation."
ALL_TOOLS = [T + n for n in (
    "frenet_optimal", "cartesian_to_frenet", "frenet_to_cartesian", "eta3_trajectory",
    "dmp_fit", "dmp_rollout", "elastic_bands", "particle_swarm")]


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert desc.schema.inputs and desc.schema.outputs


def test_schemas_expose_the_documented_keys(tool_registry):
    out = tool_registry.get(T + "frenet_optimal").schema.outputs
    assert {"found", "path", "yaw", "curvature", "speed", "time", "s", "d", "cost",
            "n_candidates", "reason"} <= set(out)
    assert {"found", "path", "best_cost", "iterations", "cost_history", "reason"} <= set(
        tool_registry.get(T + "particle_swarm").schema.outputs)
    assert {"path", "iterations", "reason"} <= set(
        tool_registry.get(T + "elastic_bands").schema.outputs)
    assert "seed" in tool_registry.get(T + "particle_swarm").schema.inputs


# -- Frenet optimal trajectory ----------------------------------------------

#: frenet_optimal_trajectory.py demo (high speed, velocity keeping).
HIGH = dict(reference=[[0.0, 0.0], [10.0, -6.0], [20.5, 5.0], [35.0, 6.5], [70.5, 0.0]],
            obstacles=[[20.0, 10.0], [30.0, 6.0], [30.0, 8.0], [35.0, 8.0], [50.0, 3.0]])
HIGH_STATE = dict(s=0.0, speed=10.0 / 3.6, accel=0.0, d=2.0, d_d=0.0, d_dd=0.0)
#: The same file's low-speed configuration.
LOW = dict(reference=[[0.0, 0.0], [2.0, 0.0], [4.0, 1.0], [6.0, 0.0], [8.0, -1.0], [10.0, -2.0]],
           obstacles=[[3.0, 1.0], [5.0, 0.0], [6.0, 0.5], [8.0, -1.5]], robot_radius=0.5,
           max_road_width=1.0, d_road_w=0.2, target_speed=3.0 / 3.6, d_t_s=0.5 / 3.6,
           stop_s=4.0, d_s=0.3, n_stop_s_sample=3)
LOW_STATE = dict(s=0.0, speed=1.0 / 3.6, accel=0.0, d=0.5, d_d=0.0, d_dd=0.0)

STATE_KEYS = ("s", "s_d", "s_dd", "d", "d_d", "d_dd")
#: cycle -> (cost, [s, s_d, s_dd, d, d_d, d_dd] at index 1, n ok, n speed, n accel, n collision)
UPSTREAM_HIGH_CYCLES = {
    0: (3.542294469271419,
        [0.557444380144033, 2.80590920781893, 0.27729552469135804, 1.9986421561535495,
         -0.007103103907306435, -0.02396404262355845], 30, 30, 150, 0),
    5: (1.5558943774010738,
        [3.6841352724251935, 3.5872134283047847, 1.1252577429056951, 1.8047054722537632,
         -0.1097160919517164, -0.019289422731775866], 59, 10, 138, 3),
    20: (17.530318431417896,
         [19.67714300233158, 6.762010642962067, 0.7188928361205661, 0.8555379056563628,
          0.09271103533421671, 0.016517891487136907], 57, 0, 3, 150),
    40: (1.483534111461726,
         [50.51890149234652, 8.223663933482117, 0.11262850420617947, 3.253607537342746,
          -0.08578833360570766, -0.011625808865514167], 210, 0, 0, 0),
}
UPSTREAM_HIGH_FIRST_XY = [[1.3527664541170905, 1.4730997660088991],
                          [1.8605645611714476, 1.00528470107884],
                          [2.3695265289095406, 0.5284173023840557]]
UPSTREAM_HIGH_FIRST_LAST_XY = [20.335737113603006, 4.87317525607841]
UPSTREAM_HIGH_FIRST_POINT1 = dict(speed=2.7879608151556083, accel=0.2033476908615229,
                                  yaw=-0.7488798286101797, curvature=-0.021106708455623603)
UPSTREAM_COURSE_LENGTH = 77.53635471778658
UPSTREAM_COURSE_END = [70.4656361276616, 0.00691032130236624]  # last 0.1 m sample of the course
UPSTREAM_GOAL_CYCLE = 56  # cycle at which upstream's main loop reports "Goal"
#: (lateral, longitudinal) -> cycle -> (cost, state at index 1, n ok)
UPSTREAM_MODES = {
    ("low_speed", "velocity_keeping"): {
        0: (1.2030755468845455,
            [0.0557444380144033, 0.280590920781893, 0.0277295524691358, 0.499991149250527,
             -0.00047126864722574457, -0.01654718758300355], 43),
        10: (1.5495892077371196,
             [0.8123519120139755, 0.5037646387918939, 0.12428623137720253, 0.47926480753857237,
              -0.06826002731440611, -0.20972236566824154], 42)},
    ("low_speed", "merging_and_stopping"): {
        0: (3.278202056506396,
            [0.0578075037676243, 0.3107765456944176, 0.3145212532437551, 0.4999738741535292,
             -0.0013451210098823268, -0.04579880661415066], 81),
        3: (1.8398407106315318,
            [0.33459480608017167, 0.6454939260498593, 0.6618747754577471, 0.49602338589647105,
             -0.03300901075458867, -0.17189352108198658], 80)},
    ("high_speed", "merging_and_stopping"): {
        0: (53.70185373918944,
            [0.564342357494213, 2.9065481429237385, 1.2276103957690239, 1.9986421561535495,
             -0.006857160428554482, -0.021569982106911266], 39),
        10: (5.500983589086222,
             [10.76757301914492, 6.6879469854803, 0.0992690656179787, 1.2076474319829829,
              -0.09285996277467674, 0.00025425732118669153], 14)},
}
#: Cycle at which upstream finds no feasible candidate (path is None) per mode.
UPSTREAM_MODE_STOP = {("low_speed", "velocity_keeping"): 17,
                      ("low_speed", "merging_and_stopping"): 10,
                      ("high_speed", "merging_and_stopping"): 25}


#: Arguments that make frenet_optimal reproduce upstream number for number.
UP = dict(sampling="upstream", collision_check="upstream", standstill="upstream")
FRENET_VARIANTS = [{}, UP]  # the defaults, and upstream's sampling, collision test and 1e-6


def _next_state(out):
    return {"s": out["s"][1], "speed": out["s_d"][1], "accel": out["s_dd"][1],
            "d": out["d"][1], "d_d": out["d_d"][1], "d_dd": out["d_dd"][1]}


def _rollout(tool_registry, scene, state, cycles, **kwargs):
    outs = []
    for _ in range(cycles):
        out = tool_registry.invoke(T + "frenet_optimal", None, **scene, **state, **kwargs)
        outs.append(out)
        if not out["found"]:
            break
        state = _next_state(out)
    return outs


def test_frenet_first_cycle_matches_upstream(tool_registry):
    out = tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, **UP)
    assert out["found"] and out["reason"] == "ok"
    assert out["cost"] == pytest.approx(UPSTREAM_HIGH_CYCLES[0][0], rel=1e-10)
    assert np.allclose(out["path"][:3], UPSTREAM_HIGH_FIRST_XY, rtol=0.0, atol=1e-9)
    assert out["path"][-1] == pytest.approx(UPSTREAM_HIGH_FIRST_LAST_XY, abs=1e-9)
    assert len(out["path"]) == 25 and out["time"][-1] == pytest.approx(4.8)
    for key, value in UPSTREAM_HIGH_FIRST_POINT1.items():
        assert out[key][1] == pytest.approx(value, abs=1e-10)
    assert out["course_length"] == pytest.approx(UPSTREAM_COURSE_LENGTH)
    assert out["n_candidates"] == 210
    assert out["n_candidates"] == (out["n_feasible"] + out["n_rejected_speed"]
                                   + out["n_rejected_accel"] + out["n_rejected_curvature"]
                                   + out["n_rejected_collision"])


def test_frenet_rollout_matches_upstream(tool_registry):
    outs = _rollout(tool_registry, HIGH, HIGH_STATE, 57, **UP)
    assert len(outs) == 57 and all(o["found"] for o in outs)
    for cycle, (cost, state, n_ok, n_speed, n_accel, n_hit) in UPSTREAM_HIGH_CYCLES.items():
        o = outs[cycle]
        assert o["cost"] == pytest.approx(cost, rel=1e-9)
        assert [o[k][1] for k in STATE_KEYS] == pytest.approx(state, abs=1e-9)
        assert (o["n_feasible"], o["n_rejected_speed"], o["n_rejected_accel"],
                o["n_rejected_collision"]) == (n_ok, n_speed, n_accel, n_hit)
    # upstream's demo loop stops when index 1 is within 1 m of the course end
    reached = [i for i, o in enumerate(outs) if math.dist(o["path"][1], UPSTREAM_COURSE_END) <= 1.0]
    assert reached[0] == UPSTREAM_GOAL_CYCLE


def _polyline_clearance(path, obstacles):
    """Smallest distance from the obstacle points to the polyline through ``path``."""
    pts = np.asarray(path, dtype=float)
    a, e = pts[:-1], np.diff(pts, axis=0)
    best = math.inf
    for ob in np.asarray(obstacles, dtype=float):
        u = np.clip(np.sum((ob - a) * e, axis=1) / np.sum(e * e, axis=1), 0.0, 1.0)
        best = min(best, float(np.min(np.linalg.norm(a + u[:, None] * e - ob, axis=1))))
    return best


def _assert_within_limits(out, obstacles, robot_radius=2.0, max_speed=50.0 / 3.6, max_accel=5.0,
                          max_curvature=1.0, segments=True):
    assert max(out["speed"]) <= max_speed + 1e-9
    assert max(abs(a) for a in out["accel"]) <= max_accel + 1e-9
    assert max(abs(c) for c in out["curvature"]) <= max_curvature + 1e-9
    assert all(math.dist(p, ob) > robot_radius for p in out["path"] for ob in obstacles)
    if segments:
        assert _polyline_clearance(out["path"], obstacles) > robot_radius


@pytest.mark.parametrize("variant", FRENET_VARIANTS, ids=["default", "upstream"])
def test_frenet_trajectories_respect_limits_and_obstacles(tool_registry, variant):
    outs = _rollout(tool_registry, HIGH, HIGH_STATE, 56, **variant)
    assert len(outs) == 56 and all(o["found"] for o in outs)
    driven = [o["path"][1] for o in outs]
    assert min(math.dist(p, ob) for p in driven for ob in HIGH["obstacles"]) > 2.0
    for o in outs:
        _assert_within_limits(o, HIGH["obstacles"], segments=not variant)
        assert np.allclose(np.diff(o["time"]), 0.2)
        assert len({len(o[k]) for k in ("path", "yaw", "curvature", "speed", "time", "s", "d")}) == 1
    # the first point of a cycle is where the previous cycle said the robot would be
    for prev, cur in zip(outs, outs[1:], strict=False):
        assert cur["path"][0] == pytest.approx(prev["path"][1], abs=1e-6)
    # it settles to the target speed on the reference line
    assert outs[40]["s_d"][-1] == pytest.approx(30.0 / 3.6, abs=0.2)
    assert abs(outs[5]["d"][-1]) < 0.01


@pytest.mark.parametrize("modes", list(UPSTREAM_MODES))
def test_frenet_modes_match_upstream(tool_registry, modes):
    lateral, longitudinal = modes
    scene, state = (LOW, LOW_STATE) if lateral == "low_speed" else (HIGH, HIGH_STATE)
    outs = _rollout(tool_registry, scene, state, 30, lateral_mode=lateral,
                    longitudinal_mode=longitudinal, **UP)
    for cycle, (cost, expected, n_ok) in UPSTREAM_MODES[modes].items():
        o = outs[cycle]
        assert o["cost"] == pytest.approx(cost, rel=1e-9)
        assert [o[k][1] for k in STATE_KEYS] == pytest.approx(expected, abs=1e-9)
        assert o["n_feasible"] == n_ok
    # upstream's planner returns None at the same cycle: a clean exit here
    assert len(outs) == UPSTREAM_MODE_STOP[modes] + 1
    assert not outs[-1]["found"] and outs[-1]["path"] == [] and outs[-1]["reason"] != "ok"


@pytest.mark.parametrize("variant", FRENET_VARIANTS, ids=["default", "upstream"])
def test_frenet_stopping_mode_stops_at_stop_s(tool_registry, variant):
    outs = _rollout(tool_registry, HIGH, HIGH_STATE, 30, longitudinal_mode="merging_and_stopping",
                    **variant)
    assert "stop_s" in outs[-1]["reason"] and outs[-1]["n_candidates"] == 0
    assert outs[-2]["s"][1] == pytest.approx(25.0, abs=0.5)
    assert outs[10]["s"][-1] == pytest.approx(25.0, abs=0.01)


def test_frenet_blocked_road_is_a_clean_exit(tool_registry):
    wall = [[12.0, y] for y in np.arange(-20.0, 12.0, 1.0)]
    out = tool_registry.invoke(T + "frenet_optimal", None, reference=HIGH["reference"],
                               obstacles=wall, **HIGH_STATE)
    assert not out["found"] and out["path"] == []
    assert out["n_feasible"] == 0 and out["n_rejected_collision"] > 0
    assert "rejected" in out["reason"]


def test_frenet_end_of_course_is_a_clean_exit(tool_registry):
    state = dict(HIGH_STATE, s=UPSTREAM_COURSE_LENGTH + 1.0, d=0.0)
    out = tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **state)
    assert not out["found"] and "end of the reference" in out["reason"]


#: A straight road along x, driven at the target speed on the centre line.
STRAIGHT = dict(reference=[[0.0, 0.0], [20.0, 0.0], [40.0, 0.0], [60.0, 0.0]])
CRUISE = dict(s=0.0, speed=30.0 / 3.6, accel=0.0, d=0.0)


def _wall(sign):
    """Obstacle points across the road at x = 30 m that leave only d = sign * 7 m free (radius 1.5)."""
    return [[30.0, sign * float(y)] for y in range(-9, 6)]


#: Upstream frenet_optimal_planning on STRAIGHT/CRUISE with ROBOT_RADIUS = 1.5 and _wall(+1):
#: the only free offset is +MAX_ROAD_WIDTH, which arange(-7, 7, 1) leaves out -> path is None.
UPSTREAM_WALL_LEFT_FREE = dict(n_ok=0, n_collision=210)
#: The mirrored wall, _wall(-1): the free offset -MAX_ROAD_WIDTH is sampled.
UPSTREAM_WALL_RIGHT_FREE = dict(
    n_ok=10, n_collision=200, cost=60.492432884054956, d_end=-7.0, t_end=4.800000000000001,
    state1=[1.6661944605195478, 8.326300475823047, -0.06932388117283955, -0.004752453462577129,
            -0.00837799789640454, -0.009633063866995169])
#: Upstream on STRAIGHT without obstacles, TARGET_SPEED = 8.0, D_T_S = 1.0, start speed 8.0:
#: arange gives 5 horizons [4.0 .. 4.8] x 2 speeds [7, 8] x 14 offsets [-7 .. 6].
UPSTREAM_GRID = dict(n_ok=140, cost=0.8)
#: Upstream on STRAIGHT/CRUISE with ROBOT_RADIUS = 0.3 and one obstacle at (10.8, 0), between
#: the samples x = 10.0 and x = 11.67 of the straight-ahead candidate: all 210 candidates
#: pass and the best one stays on y = 0, i.e. drives through the obstacle.
UPSTREAM_TUNNEL = dict(n_ok=210, cost=0.8, max_abs_y=0.0, nearest_sample=0.7999999999999989)
TUNNEL_OBSTACLES = [[10.8, 0.0]]
#: Upstream on STRAIGHT without obstacles, TARGET_SPEED = 8.0, D_T_S = 1.0, K_S_DOT = 0.0,
#: start speed 9.5: the best candidate targets 8.0 (the nearest sampled speed, [7, 8]).
UPSTREAM_FAST_START = dict(cost=1.0119921875000002, s_d_end=8.010875)


def test_frenet_sampling_default_is_closed_and_counts_both_ends(tool_registry):
    args = dict(STRAIGHT, s=0.0, speed=8.0, d=0.0, target_speed=8.0, d_t_s=1.0)
    up = tool_registry.invoke(T + "frenet_optimal", None, **args, **UP)
    assert (up["n_candidates"], up["n_feasible"]) == (UPSTREAM_GRID["n_ok"],) * 2
    assert up["cost"] == pytest.approx(UPSTREAM_GRID["cost"], rel=1e-12)
    closed = tool_registry.invoke(T + "frenet_optimal", None, **args)
    assert closed == tool_registry.invoke(T + "frenet_optimal", None, **args, sampling="closed")
    # 6 horizons [4.0 .. 5.0] x 3 speeds [7, 8, 9] x 15 offsets [-7 .. 7]
    assert closed["n_candidates"] == 6 * 3 * 15 == closed["n_feasible"]
    assert closed["cost"] == pytest.approx(0.8, rel=1e-12)  # k_t * 4 s, lateral plus longitudinal
    # a width that is not a multiple of the step: -2.5, -2, -1, 0, 1, 2, 2.5
    odd = tool_registry.invoke(T + "frenet_optimal", None, **args, max_road_width=2.5)
    assert odd["n_candidates"] == 6 * 3 * 7
    # more samples on each side of the target; a zero-width road keeps the centre line
    wide = tool_registry.invoke(T + "frenet_optimal", None, **args, n_s_sample=2,
                                max_road_width=0.0)
    assert wide["n_candidates"] == 6 * 5 * 1 and wide["found"]
    # no drift: 0.1-wide steps over [-0.7, 0.7], horizons in 0.1 s steps over [4, 5]
    fine = tool_registry.invoke(T + "frenet_optimal", None, **args, max_road_width=0.7,
                                d_road_w=0.1, dt=0.1)
    assert fine["n_candidates"] == 11 * 3 * 15
    assert np.allclose(np.diff(fine["time"]), 0.1)


def test_frenet_closed_sampling_reaches_the_upper_ends(tool_registry):
    # the far-left offset +max_road_width: only that one clears the wall
    left = dict(STRAIGHT, obstacles=_wall(+1.0), robot_radius=1.5, **CRUISE)
    up = tool_registry.invoke(T + "frenet_optimal", None, **left, **UP)
    assert not up["found"] and "rejected" in up["reason"]
    assert (up["n_feasible"], up["n_rejected_collision"]) == (
        UPSTREAM_WALL_LEFT_FREE["n_ok"], UPSTREAM_WALL_LEFT_FREE["n_collision"])
    for variant in ({}, {"collision_check": "upstream"}):
        out = tool_registry.invoke(T + "frenet_optimal", None, **left, **variant)
        assert out["found"] and out["reason"] == "ok"
        assert out["d"][-1] == pytest.approx(7.0, abs=1e-9)
        assert out["path"][-1][1] == pytest.approx(7.0, abs=1e-9)
        _assert_within_limits(out, left["obstacles"], robot_radius=1.5)
    # the horizon max_t, and the end condition of the trajectory itself
    out = tool_registry.invoke(T + "frenet_optimal", None, **STRAIGHT, s=0.0, speed=5.0, d=2.0,
                               min_t=5.0, max_t=5.0)
    assert out["found"] and len(out["time"]) == 26
    assert out["time"][-1] == pytest.approx(5.0, abs=1e-12)
    assert out["d"][-1] == pytest.approx(0.0, abs=1e-9)
    assert out["s_d"][-1] == pytest.approx(30.0 / 3.6, abs=1e-9)
    with pytest.raises(ValueError):  # upstream's arange(5, 5, dt) is empty
        tool_registry.invoke(T + "frenet_optimal", None, **STRAIGHT, **CRUISE, min_t=5.0,
                             max_t=5.0, sampling="upstream")
    # a target speed above target_speed: with no speed-error cost the least-jerk candidate
    # wins, which is the sampled speed nearest to the current one
    fast = dict(STRAIGHT, s=0.0, speed=9.5, d=0.0, target_speed=8.0, d_t_s=1.0, k_s_dot=0.0)
    closed = tool_registry.invoke(T + "frenet_optimal", None, **fast)
    up = tool_registry.invoke(T + "frenet_optimal", None, **fast, **UP)
    assert closed["s_d"][-1] == pytest.approx(9.0, abs=1e-9)  # least jerk: the nearest speed
    # upstream's grid stops at 8.0, and its trajectory one dt before the end condition
    assert up["s_d"][-1] == pytest.approx(UPSTREAM_FAST_START["s_d_end"], abs=1e-9)
    assert up["cost"] == pytest.approx(UPSTREAM_FAST_START["cost"], rel=1e-10)


def test_frenet_closed_sampling_is_mirror_symmetric(tool_registry):
    def scene(sign):
        return dict(STRAIGHT, obstacles=[[18.0, sign * 0.4], [30.0, sign * -3.3], [42.0, sign * 2.6]],
                    s=0.0, speed=20.0 / 3.6, accel=0.0, d=sign * 1.0, d_d=sign * 0.02,
                    d_dd=sign * -0.01)

    a = tool_registry.invoke(T + "frenet_optimal", None, **scene(+1.0))
    b = tool_registry.invoke(T + "frenet_optimal", None, **scene(-1.0))
    assert a["found"] and b["found"] and abs(a["d"][-1]) > 0.5
    assert np.allclose(np.asarray(a["path"]) * [1.0, -1.0], b["path"], rtol=0.0, atol=1e-9)
    for key in ("yaw", "curvature", "d", "d_d", "d_dd"):
        assert np.allclose(a[key], -np.asarray(b[key]), rtol=0.0, atol=1e-9)
    for key in ("speed", "accel", "time", "s", "s_d", "s_dd"):
        assert np.allclose(a[key], b[key], rtol=0.0, atol=1e-9)
    assert a["cost"] == pytest.approx(b["cost"], rel=1e-12)
    counts = [k for k in a if k.startswith("n_")]
    assert [a[k] for k in counts] == [b[k] for k in counts]
    for out, sign in ((a, +1.0), (b, -1.0)):
        _assert_within_limits(out, scene(sign)["obstacles"])

    # the wall scene and its mirror image: closed sampling solves both, with mirrored paths ...
    left = dict(STRAIGHT, obstacles=_wall(+1.0), robot_radius=1.5, **CRUISE)
    right = dict(STRAIGHT, obstacles=_wall(-1.0), robot_radius=1.5, **CRUISE)
    lo = tool_registry.invoke(T + "frenet_optimal", None, **left)
    ro = tool_registry.invoke(T + "frenet_optimal", None, **right)
    assert lo["found"] and ro["found"] and lo["n_feasible"] == ro["n_feasible"]
    assert np.allclose(np.asarray(lo["path"]) * [1.0, -1.0], ro["path"], rtol=0.0, atol=1e-9)
    # ... upstream's half-open grid only the one whose gap is at -max_road_width
    up = tool_registry.invoke(T + "frenet_optimal", None, **right, **UP)
    ref = UPSTREAM_WALL_RIGHT_FREE
    assert up["found"] and up["cost"] == pytest.approx(ref["cost"], rel=1e-10)
    assert (up["n_feasible"], up["n_rejected_collision"]) == (ref["n_ok"], ref["n_collision"])
    assert [up[k][1] for k in STATE_KEYS] == pytest.approx(ref["state1"], abs=1e-9)
    assert up["d"][-1] == pytest.approx(ref["d_end"], abs=1e-9)
    assert up["time"][-1] == pytest.approx(ref["t_end"], abs=1e-12)
    assert not tool_registry.invoke(T + "frenet_optimal", None, **left, **UP)["found"]


@pytest.mark.parametrize("modes", list(UPSTREAM_MODES))
def test_frenet_default_modes_respect_limits(tool_registry, modes):
    lateral, longitudinal = modes
    scene, state = (LOW, LOW_STATE) if lateral == "low_speed" else (HIGH, HIGH_STATE)
    outs = _rollout(tool_registry, scene, state, 40, lateral_mode=lateral,
                    longitudinal_mode=longitudinal)
    good = [o for o in outs if o["found"]]
    assert len(good) >= 10 and not outs[-1]["found"] and outs[-1]["reason"] != "ok"
    for o in good:
        _assert_within_limits(o, scene["obstacles"], robot_radius=scene.get("robot_radius", 2.0))
        assert np.allclose(np.diff(o["time"]), 0.2)
        assert o["time"][-1] <= 5.0 + 1e-9
    if longitudinal == "merging_and_stopping" and lateral == "high_speed":
        assert good[-1]["s"][1] == pytest.approx(25.0, abs=0.5)
        assert good[0]["s_d"][-1] == pytest.approx(0.0, abs=1e-9)  # the end condition: at rest


def test_frenet_collision_check_covers_the_path_between_samples(tool_registry):
    args = dict(STRAIGHT, obstacles=TUNNEL_OBSTACLES, robot_radius=0.3, **CRUISE)
    up = tool_registry.invoke(T + "frenet_optimal", None, **args, **UP)
    ref = UPSTREAM_TUNNEL
    assert up["found"] and up["n_feasible"] == ref["n_ok"]
    assert up["cost"] == pytest.approx(ref["cost"], rel=1e-12)
    assert max(abs(p[1]) for p in up["path"]) == pytest.approx(ref["max_abs_y"], abs=1e-12)
    assert min(math.dist(p, TUNNEL_OBSTACLES[0]) for p in up["path"]) == pytest.approx(
        ref["nearest_sample"], abs=1e-9)
    assert _polyline_clearance(up["path"], TUNNEL_OBSTACLES) < 1e-9  # straight through it
    for sampling in ("closed", "upstream"):
        out = tool_registry.invoke(T + "frenet_optimal", None, **args, sampling=sampling)
        assert out["found"] and out["n_rejected_collision"] > 0
        assert _polyline_clearance(out["path"], TUNNEL_OBSTACLES) > 0.3
        assert abs(out["d"][-1]) >= 1.0  # it swerves
        _assert_within_limits(out, TUNNEL_OBSTACLES, robot_radius=0.3)


# -- standstill samples (high-speed lateral mode) ----------------------------

#: A gentle left-hand arc (radius 30 m) with waypoints 2 m apart, so that the
#: spline parameter is arc length to 0.05 % and finite differences of x/y are a
#: fair check (on the demo course |dr/ds| ranges from 0.75 to 1.24).
ARC = dict(reference=[[30.0 * math.sin(a), 30.0 * (1.0 - math.cos(a))]
                      for a in np.linspace(0.0, 1.2, 19)])
STOP = dict(s=0.0, speed=5.0, accel=0.0, d=1.5, stop_s=20.0,
            longitudinal_mode="merging_and_stopping")
STANDSTILL_UP = dict(standstill="upstream")

#: Upstream, demo course, MERGING_AND_STOPPING, first cycle (cost and counts are
#: UPSTREAM_MODES[("high_speed", "merging_and_stopping")][0]): the best path has
#: Ti = 4.800000000000001, for which arange(0, Ti, DT) does return Ti, so its
#: last sample is the stopped one. Last three samples, and the reference
#: heading and curvature at the last one.
UPSTREAM_DEMO_STOP = dict(
    n=25, t_end=4.800000000000001, s_d_end=1.4210854715202004e-14,
    yaw=[0.8242372226332462, 0.8229501048313521, 0.9492013442981619],
    d_d=[-0.12632663334384783, -0.12702526389410929, -5.329070442475435e-09],
    d_dd=[-0.0063668493672052575, -0.021138529649685024, -7.573064367285277e-11],
    curvature=[-0.013362732866229061, -0.028553409567680918, -0.007972802519079402],
    ref_yaw_end=0.9492013496272327, ref_curvature_end=-0.007972802443348758,
    # over the 112 of the 560 candidates of that cycle that end on a stopped sample
    max_abs_d_d_end=2.131628207282432e-08, max_abs_d_dd_end=0.014210854513282033)
#: Upstream on the straight road, STOP_S = 20, state (s 0, 5 m/s, d 1.5): counts,
#: cost and the last two samples of the best path (Ti = 4.800000000000001 again).
UPSTREAM_STRAIGHT_STOP = dict(
    n_ok=368, n_accel=139, n_curvature=53, cost=13.114332775760522, n=25,
    yaw=[-0.1738556791092103, -1.7763568394002505e-09],
    d_d=[-0.17562876149413395, -1.7763568267802526e-09],
    d_dd=[-0.1789661599588624, 0.0], curvature=[-0.1709938830129397, 0.0])
#: Upstream, straight road, velocity keeping, setting off from rest (speed 0)
#: with acceleration 1 m/s^2 at d = 0.5: with d_d = 0.1 every candidate has
#: d_dd[0] = c[0] = 100000000000.20001 and is rejected; with d_d = 0 it plans.
UPSTREAM_REST_SKEWED = dict(n_ok=0, n_curvature=210, curvature0=100000000000.20001, yaw0=0.0)
UPSTREAM_REST_ALIGNED = dict(n_ok=30, n_curvature=180, cost=3.252574141509816,
                             d_d1=-0.024641409243506347, curvature1=-0.4234078848481116)
#: Upstream, straight road, speed 0, TARGET_SPEED 0, D_T_S 1, MAX_ROAD_WIDTH 2:
#: 15 of the 25 "ok" candidates never move along s and slide to |d| >= 1 with
#: |d_d| up to 937500.000000938, yaw -1.5707944304986003 and v = 0.
UPSTREAM_SIDEWAYS = dict(n_ok=25, n_curvature=15, n_sliding_ok=15, cost=0.8)


def _chord_headings(path):
    step = np.diff(np.asarray(path, dtype=float), axis=0)
    return np.unwrap(np.arctan2(step[:, 1], step[:, 0]))


def _three_point_curvature(path):
    """Curvature of the circle through each three consecutive points (interior points)."""
    p = np.asarray(path, dtype=float)
    a, b, c = p[:-2], p[1:-1], p[2:]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    sides = (np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1)
             * np.linalg.norm(c - a, axis=1))
    return 2.0 * cross / sides


@pytest.mark.parametrize("course", [STRAIGHT, ARC], ids=["straight", "arc"])
def test_frenet_stop_heading_and_curvature_are_continuous(tool_registry, course):
    outs = _rollout(tool_registry, course, {k: STOP[k] for k in ("s", "speed", "accel", "d")}, 40,
                    stop_s=20.0, longitudinal_mode="merging_and_stopping")
    good = [o for o in outs if o["found"]]
    assert len(good) >= 20 and "stop_s" in outs[-1]["reason"]
    for o in good:
        yaw, kappa, speed = np.unwrap(o["yaw"]), np.asarray(o["curvature"]), np.asarray(o["speed"])
        assert speed[-1] == pytest.approx(0.0, abs=1e-9)  # the last sample is the stopped one
        assert np.all(np.isfinite(yaw)) and np.all(np.isfinite(kappa))
        chord = _chord_headings(o["path"])
        # heading: no jump into the stop, and it is the direction the path arrives in
        assert abs(yaw[-1] - yaw[-2]) <= 0.01
        assert abs(yaw[-1] - chord[-1]) <= 0.01
        # curvature: within the limit at every sample, the stopped one included, and the
        # stopped sample adds nothing of its own to the last moving one
        assert np.max(np.abs(kappa)) <= 1.0
        assert abs(kappa[-1] - kappa[-2]) <= 5e-3
        # x/y finite differences where the vehicle moves (O(dt^2) estimates)
        moving = speed[1:-1] > 0.5
        central = 0.5 * (chord[:-1] + chord[1:])
        assert np.max(np.abs(central - yaw[1:-1])[moving]) <= 5e-3
        assert np.max(np.abs(_three_point_curvature(o["path"]) - kappa[1:-1])[moving]) <= 0.01
        # the returned Frenet state and the returned Cartesian one agree at the stop
        assert o["d_dd"][-1] == o["d_dd"][-2]
    # upstream's formula on the same states: the heading snaps to the reference's
    first = tool_registry.invoke(T + "frenet_optimal", None, **course, **STOP, **STANDSTILL_UP)
    assert first["path"] == good[0]["path"] and first["cost"] == good[0]["cost"]
    assert abs(first["yaw"][-1] - first["yaw"][-2]) > 0.1
    assert abs(first["yaw"][-1] - _chord_headings(first["path"])[-1]) > 0.1
    assert first["d_d"][-1] == pytest.approx(0.0, abs=1e-6) and abs(good[0]["d_d"][-1]) > 0.1


def test_frenet_stop_limit_is_the_ratio_of_the_jerks(tool_registry):
    # One candidate wins whatever dt is: k_j = 0 leaves d_end = 0 at stop_s over the only
    # horizon. s and d are quintics that end at rest, so with T = 4, s: 0 -> 10 from
    # 5 m/s and d: 1 -> 0 from rest the third derivatives at T are
    # 60 * 10 / T^3 - 24 * 5 / T^2 and -60 / T^3, and d'(s) -> their ratio, -0.5.
    scene = dict(STRAIGHT, s=0.0, speed=5.0, accel=0.0, d=1.0, stop_s=10.0, min_t=4.0, max_t=4.0,
                 k_j=0.0, max_curvature=1.0e3, longitudinal_mode="merging_and_stopping")
    limit = (-60.0 / 4.0 ** 3) / (60.0 * 10.0 / 4.0 ** 3 - 24.0 * 5.0 / 4.0 ** 2)
    assert limit == pytest.approx(-0.5)
    tail = {}
    for dt in (0.2, 0.1, 0.05, 0.025):
        o = tool_registry.invoke(T + "frenet_optimal", None, **scene, dt=dt)
        assert o["found"] and o["time"][-1] == pytest.approx(4.0)
        assert (o["s"][-1], o["d"][-1]) == pytest.approx((10.0, 0.0), abs=1e-9)
        assert o["d_d"][-1] == pytest.approx(limit, abs=1e-9)
        assert o["yaw"][-1] == pytest.approx(math.atan(limit), abs=1e-9)
        assert o["yaw"][-1] == pytest.approx(_chord_headings(o["path"])[-1], abs=1.2 * dt * 0.14)
        tail[dt] = o
        up = tool_registry.invoke(T + "frenet_optimal", None, **scene, dt=dt, **STANDSTILL_UP)
        assert up["path"] == o["path"]
        assert up["yaw"][-1] == pytest.approx(0.0, abs=1e-6) and up["d_d"][-1] == pytest.approx(
            0.0, abs=1e-6)
    # The path itself has no finite curvature at the stop: at the last sample that moves,
    # u = T - t before it, curvature * u^2 tends to a constant (-0.13 here) while the yaw
    # rate stays finite (-0.13 rad/s). The moving samples report that truthfully ...
    for dt in (0.2, 0.1, 0.05):
        o = tail[dt]
        assert o["curvature"][-2] * dt ** 2 == pytest.approx(-0.13, abs=0.006)
        assert (o["yaw"][-1] - o["yaw"][-2]) / dt == pytest.approx(-0.134, abs=0.002)
        # ... and the stopped sample carries the last moving sample's d''
        assert o["d_dd"][-1] == o["d_dd"][-2]
        assert o["curvature"][-1] == pytest.approx(o["curvature"][-2], rel=0.05)
    assert tail[0.1]["curvature"][-2] / tail[0.2]["curvature"][-2] == pytest.approx(4.0, rel=0.05)
    # below 1 mm/s (here 25 ms before the stop) a sample counts as standing still
    slow = tail[0.025]
    assert 0.0 < slow["s_d"][-2] < 1.0e-3 and slow["d_dd"][-2] == slow["d_dd"][-3]
    assert slow["d_d"][-2] == pytest.approx(-0.4958355, abs=1e-6)  # still d_dot / s_dot
    assert np.all(np.diff(slow["yaw"][-6:]) < 0.0)


def test_frenet_stop_upstream_artefact_matches_upstream(tool_registry):
    ref = UPSTREAM_DEMO_STOP
    up = tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE,
                              longitudinal_mode="merging_and_stopping", **UP)
    assert len(up["time"]) == ref["n"] and up["time"][-1] == pytest.approx(ref["t_end"], abs=1e-12)
    assert up["s_d"][-1] == pytest.approx(0.0, abs=1e-12) and abs(ref["s_d_end"]) < 1e-12
    assert up["yaw"][-3:] == pytest.approx(ref["yaw"], abs=1e-7)
    assert up["d_d"][-3:] == pytest.approx(ref["d_d"], abs=1e-7)
    assert up["d_dd"][-3:-1] == pytest.approx(ref["d_dd"][:2], abs=1e-9)
    assert up["curvature"][-3:-1] == pytest.approx(ref["curvature"][:2], abs=1e-9)
    # the artefact: d' = 0 and the reference's heading at the stopped sample, 0.126 rad
    # away from the heading one sample earlier
    assert up["yaw"][-1] == pytest.approx(ref["ref_yaw_end"], abs=1e-7)
    assert up["yaw"][-1] - up["yaw"][-2] == pytest.approx(ref["yaw"][2] - ref["yaw"][1], abs=1e-7)
    assert ref["yaw"][2] - ref["yaw"][1] > 0.126
    # d'' there is rounding noise times 1e12 (upstream reaches 0.014 on this cycle), so it
    # and the curvature are only comparable to that size
    assert abs(up["d_dd"][-1]) <= 2.0 * ref["max_abs_d_dd_end"]
    assert up["curvature"][-1] == pytest.approx(ref["ref_curvature_end"],
                                                abs=2.0 * ref["max_abs_d_dd_end"])
    # the default on the same grid: same candidates and choice, continuous into the stop
    out = tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE,
                               longitudinal_mode="merging_and_stopping", sampling="upstream",
                               collision_check="upstream")
    assert out["path"] == up["path"] and out["n_feasible"] == up["n_feasible"]
    assert abs(out["yaw"][-1] - out["yaw"][-2]) < 2e-3
    assert out["d_d"][-1] == pytest.approx(ref["d_d"][1], abs=2e-3)

    ref = UPSTREAM_STRAIGHT_STOP
    up = tool_registry.invoke(T + "frenet_optimal", None, **STRAIGHT, **STOP, **UP)
    assert (up["n_feasible"], up["n_rejected_accel"], up["n_rejected_curvature"]) == (
        ref["n_ok"], ref["n_accel"], ref["n_curvature"])
    assert up["cost"] == pytest.approx(ref["cost"], rel=1e-10) and len(up["time"]) == ref["n"]
    assert up["yaw"][-2:] == pytest.approx(ref["yaw"], abs=1e-7)
    assert up["d_d"][-2:] == pytest.approx(ref["d_d"], abs=1e-7)
    assert up["d_dd"][-2] == pytest.approx(ref["d_dd"][0], abs=1e-9)
    assert up["curvature"][-2] == pytest.approx(ref["curvature"][0], abs=1e-9)
    assert up["curvature"][-1] == pytest.approx(ref["curvature"][1], abs=0.03)  # noise * 1e12


def test_frenet_setting_off_from_rest(tool_registry):
    rest = dict(STRAIGHT, s=0.0, speed=0.0, accel=1.0, d=0.5)
    # heading 0.1 off the reference: upstream's d''[0] is d' * accel * 1e12
    up = tool_registry.invoke(T + "frenet_optimal", None, **rest, d_d=0.1, **UP)
    ref = UPSTREAM_REST_SKEWED
    assert not up["found"] and "rejected" in up["reason"]
    assert (up["n_feasible"], up["n_rejected_curvature"]) == (ref["n_ok"], ref["n_curvature"])
    for kwargs in ({}, dict(sampling="upstream", collision_check="upstream")):
        out = tool_registry.invoke(T + "frenet_optimal", None, **rest, d_d=0.1, **kwargs)
        assert out["found"] and out["n_feasible"] >= 36
        assert out["n_candidates"] == (270 if not kwargs else 210)
        assert out["speed"][0] == 0.0 and out["path"][0] == pytest.approx([0.0, 0.5])
        # the first sample is the state that was passed in, not the reference's heading
        assert out["d_d"][0] == pytest.approx(0.1, abs=1e-12)
        assert out["yaw"][0] == pytest.approx(math.atan(0.1), abs=1e-12)
        assert out["d_dd"][0] == out["d_dd"][1]
        assert max(abs(c) for c in out["curvature"]) <= 1.0
        chord = _chord_headings(out["path"])
        assert abs(out["yaw"][0] - chord[0]) <= 0.05 and abs(out["yaw"][-1] - chord[-1]) <= 1e-3
        yaw = np.asarray(out["yaw"])
        assert np.max(np.abs(0.5 * (chord[:-1] + chord[1:]) - yaw[1:-1])[2:]) <= 5e-3
        _assert_within_limits(out, [])
    # aligned with the reference upstream's formula happens to work, and both modes agree
    ref = UPSTREAM_REST_ALIGNED
    up = tool_registry.invoke(T + "frenet_optimal", None, **rest, **UP)
    out = tool_registry.invoke(T + "frenet_optimal", None, **rest, sampling="upstream",
                               collision_check="upstream")
    for o in (up, out):
        assert (o["n_feasible"], o["n_rejected_curvature"]) == (ref["n_ok"], ref["n_curvature"])
        assert o["cost"] == pytest.approx(ref["cost"], rel=1e-10)
        assert o["d_d"][1] == pytest.approx(ref["d_d1"], abs=1e-9 if o is up else 1e-6)
        assert o["curvature"][1] == pytest.approx(ref["curvature1"], abs=1e-9 if o is up else 1e-5)
    assert up["curvature"][0] == 0.0 and out["d_dd"][0] == out["d_dd"][1]

    # at rest without acceleration the time polynomial cannot carry the state's d_d (it
    # enters multiplied by the speed): the first sample reports the direction the path
    # actually leaves in
    out = tool_registry.invoke(T + "frenet_optimal", None, **dict(rest, accel=0.0), d_d=0.1)
    assert out["found"] and out["d_d"][0] != pytest.approx(0.1, abs=0.05)
    assert out["yaw"][0] == pytest.approx(_chord_headings(out["path"])[0], abs=0.01)
    assert abs(out["yaw"][1] - out["yaw"][0]) < 0.01


def test_frenet_standstill_without_longitudinal_motion(tool_registry):
    # speed 0 and target speeds -1, 0, 1 m/s: a third of the candidates never move along s
    scene = dict(STRAIGHT, s=5.0, speed=0.0, accel=0.0, target_speed=0.0, d_t_s=1.0)
    ref = UPSTREAM_SIDEWAYS
    up = tool_registry.invoke(T + "frenet_optimal", None, **scene, max_road_width=2.0, **UP)
    assert (up["n_feasible"], up["n_rejected_curvature"]) == (ref["n_ok"], ref["n_curvature"])
    assert up["cost"] == pytest.approx(ref["cost"], rel=1e-12)
    # sliding sideways on the spot is motion square to the reference: a singular Frenet
    # state. Upstream's formula lets those candidates through (24 on the closed grid) ...
    old = tool_registry.invoke(T + "frenet_optimal", None, **scene, max_road_width=2.0,
                               **STANDSTILL_UP)
    out = tool_registry.invoke(T + "frenet_optimal", None, **scene, max_road_width=2.0)
    assert (old["n_candidates"], out["n_candidates"]) == (90, 90)
    # ... the default keeps the 3 speeds x 6 horizons that stay on d = 0
    assert old["n_feasible"] == 42 and out["n_feasible"] == 18
    assert out["n_rejected_curvature"] == 72

    # a candidate that never moves keeps the heading and curvature of the state it was given
    state = dict(d=1.0, d_d=0.2, d_dd=0.05, max_road_width=1.0, k_d=0.0)
    still = tool_registry.invoke(T + "frenet_optimal", None, **scene, **state)
    assert still["found"] and max(still["speed"]) == 0.0
    assert still["path"] == [still["path"][0]] * len(still["path"])
    cart = tool_registry.invoke(T + "frenet_to_cartesian", None, s_condition=[5.0, 0.0, 0.0],
                                d_condition=[1.0, 0.2, 0.05], ref_s=5.0, ref_x=5.0, ref_y=0.0,
                                ref_yaw=0.0)
    assert still["path"][0] == pytest.approx([cart["x"], cart["y"]], abs=1e-12)
    assert still["yaw"] == pytest.approx([math.atan(0.2)] * len(still["yaw"]), abs=1e-12)
    assert still["curvature"] == pytest.approx([cart["curvature"]] * len(still["yaw"]), abs=1e-12)
    assert still["d_d"] == [0.2] * len(still["yaw"]) and still["d_dd"] == [0.05] * len(still["yaw"])
    old = tool_registry.invoke(T + "frenet_optimal", None, **scene, **state, **STANDSTILL_UP)
    assert old["yaw"] == [0.0] * len(old["yaw"])  # upstream's formula forgets the heading


def test_frenet_standstill_does_not_change_which_candidates_pass(tool_registry):
    # Same states, both formulas, along a whole stop on the demo course. The stopped
    # sample carries no curvature of its own, so the counts agree except where upstream's
    # d'' = noise there hides a candidate that is at |curvature| 0.94 one sample earlier.
    state, differing = dict(HIGH_STATE), []
    for cycle in range(40):
        args = dict(HIGH, longitudinal_mode="merging_and_stopping", **state)
        out = tool_registry.invoke(T + "frenet_optimal", None, **args)
        old = tool_registry.invoke(T + "frenet_optimal", None, **args, **STANDSTILL_UP)
        if not out["found"]:
            break
        assert old["found"] and old["path"] == out["path"] and old["cost"] == out["cost"]
        assert out["n_candidates"] == old["n_candidates"]
        if out["n_feasible"] != old["n_feasible"]:
            differing.append((cycle, out["n_feasible"], old["n_feasible"]))
        assert abs(out["yaw"][-1] - out["yaw"][-2]) < 0.006
        assert abs(old["yaw"][-1] - old["yaw"][-2]) > 0.009
        state = _next_state(out)
    assert cycle == 27 and "stop_s" in out["reason"]
    assert differing == [(9, 100, 101)]


def test_frenet_bad_arguments(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, lateral_mode="fast")
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, sampling="open")
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE,
                             collision_check="samples")
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, standstill="clamp")
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, max_t=3.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE,
                             max_road_width=math.inf)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, max_t=math.nan)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, **HIGH, **HIGH_STATE, dt=0.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_optimal", None, reference=[[0.0, 0.0]], **HIGH_STATE)


# -- Cartesian / Frenet converter -------------------------------------------

REF = dict(ref_s=3.0, ref_x=1.0, ref_y=2.0, ref_yaw=0.3, ref_curvature=0.05,
           ref_curvature_rate=0.01)
#: CartesianFrenetConverter.frenet_to_cartesian(3, 1, 2, 0.3, 0.05, 0.01, [3, 4, .5], [.7, .2, -.05])
UPSTREAM_F2C = dict(x=0.7931358553370623, y=2.668735542387924, yaw=0.5043606213471712,
                    curvature=0.0038773984399625952, speed=3.94202993392998,
                    accel=0.06406090370507206)
#: cartesian_to_frenet(10, 5, -1, -0.4, -0.1, 0.02, x=5.5, y=-2, v=6, a=-1, theta=-0.1, kappa=0.08)
UPSTREAM_C2F = ([10.0, 6.453547477544192, -5.658998064752117],
                [-1.118033988749895, 0.2747514055080253, 0.1851181634659486])


def test_converter_matches_upstream_and_round_trips(tool_registry):
    cart = tool_registry.invoke(T + "frenet_to_cartesian", None, s_condition=[3.0, 4.0, 0.5],
                                d_condition=[0.7, 0.2, -0.05], **REF)
    for key, value in UPSTREAM_F2C.items():
        assert cart[key] == pytest.approx(value, abs=1e-12)
    back = tool_registry.invoke(T + "cartesian_to_frenet", None, **cart, **REF)
    assert back["s_condition"] == pytest.approx([3.0, 4.0, 0.5], abs=1e-12)
    assert back["d_condition"] == pytest.approx([0.7, 0.2, -0.05], abs=1e-12)

    out = tool_registry.invoke(
        T + "cartesian_to_frenet", None, x=5.5, y=-2.0, yaw=-0.1, speed=6.0, accel=-1.0,
        curvature=0.08, ref_s=10.0, ref_x=5.0, ref_y=-1.0, ref_yaw=-0.4, ref_curvature=-0.1,
        ref_curvature_rate=0.02)
    assert out["s_condition"] == pytest.approx(UPSTREAM_C2F[0], abs=1e-12)
    assert out["d_condition"] == pytest.approx(UPSTREAM_C2F[1], abs=1e-12)


#: CartesianFrenetConverter.frenet_to_cartesian(3, 1, 2, 0.3, 0.05, 0.01, [3, 0, .5], [.7, .2, -.05]):
#: zero speed. x, y, yaw and curvature are those of UPSTREAM_F2C; speed 0.0 and this accel.
UPSTREAM_F2C_REST_ACCEL = 0.4927537417412475


def test_converter_at_zero_speed(tool_registry):
    # neither direction divides by the speed: heading and curvature are carried by d', d''
    cart = tool_registry.invoke(T + "frenet_to_cartesian", None, s_condition=[3.0, 0.0, 0.5],
                                d_condition=[0.7, 0.2, -0.05], **REF)
    assert all(math.isfinite(v) for v in cart.values())
    for key in ("x", "y", "yaw", "curvature"):
        assert cart[key] == pytest.approx(UPSTREAM_F2C[key], abs=1e-12)
    assert cart["speed"] == 0.0
    assert cart["accel"] == pytest.approx(UPSTREAM_F2C_REST_ACCEL, abs=1e-12)
    back = tool_registry.invoke(T + "cartesian_to_frenet", None, **cart, **REF)
    assert back["s_condition"] == pytest.approx([3.0, 0.0, 0.5], abs=1e-12)
    assert back["d_condition"] == pytest.approx([0.7, 0.2, -0.05], abs=1e-12)
    # at rest and not accelerating: only the geometry is left, and it survives the round trip
    cart = tool_registry.invoke(T + "frenet_to_cartesian", None, s_condition=[3.0, 0.0, 0.0],
                                d_condition=[-0.4, -0.3, 0.1], **REF)
    assert (cart["speed"], cart["accel"]) == (0.0, 0.0)
    assert cart["yaw"] == pytest.approx(0.3 + math.atan2(-0.3, 1.0 + 0.05 * 0.4), abs=1e-12)
    back = tool_registry.invoke(T + "cartesian_to_frenet", None, **cart, **REF)
    assert back["s_condition"] == pytest.approx([3.0, 0.0, 0.0], abs=1e-12)
    assert back["d_condition"] == pytest.approx([-0.4, -0.3, 0.1], abs=1e-12)
    # the stopped end of a planned trajectory converts back to the Frenet state it reports
    # (a d = 0 plan starting at s_end gives the reference point there)
    out = tool_registry.invoke(T + "frenet_optimal", None, **ARC, **STOP)
    end, s_end = dict(x=out["path"][-1][0], y=out["path"][-1][1]), out["s"][-1]
    ahead = tool_registry.invoke(T + "frenet_optimal", None, **ARC, s=s_end, speed=1.0,
                                 max_road_width=0.0, min_t=4.0, max_t=4.0)
    ref = dict(ref_s=s_end, ref_x=ahead["path"][0][0], ref_y=ahead["path"][0][1],
               ref_yaw=ahead["yaw"][0], ref_curvature=ahead["curvature"][0])
    back = tool_registry.invoke(T + "cartesian_to_frenet", None, **end, yaw=out["yaw"][-1],
                                speed=out["speed"][-1], accel=out["accel"][-1],
                                curvature=out["curvature"][-1], **ref)
    assert back["s_condition"] == pytest.approx([s_end, 0.0, 0.0], abs=1e-9)
    assert back["d_condition"] == pytest.approx([out[k][-1] for k in ("d", "d_d", "d_dd")],
                                                abs=1e-3)
    assert abs(back["d_condition"][1]) > 0.05


def test_converter_geometry_on_a_straight_reference(tool_registry):
    # reference along +x through the origin; vehicle 2 m to the left, heading 30 deg off
    out = tool_registry.invoke(T + "cartesian_to_frenet", None, x=5.0, y=2.0,
                               yaw=math.radians(30), speed=4.0, ref_s=5.0, ref_x=5.0, ref_y=0.0,
                               ref_yaw=0.0)
    assert out["s_condition"] == pytest.approx([5.0, 4.0 * math.cos(math.radians(30)), 0.0])
    assert out["d_condition"] == pytest.approx([2.0, math.tan(math.radians(30)), 0.0])
    right = tool_registry.invoke(T + "cartesian_to_frenet", None, x=5.0, y=-2.0, yaw=0.0,
                                 speed=4.0, ref_s=5.0, ref_x=5.0, ref_y=0.0, ref_yaw=0.0)
    assert right["d_condition"][0] == pytest.approx(-2.0)


def test_converter_bad_arguments(tool_registry):
    with pytest.raises(ValueError, match="don't match"):
        tool_registry.invoke(T + "frenet_to_cartesian", None, s_condition=[4.0, 1.0, 0.0],
                             d_condition=[0.0, 0.0, 0.0], **REF)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "frenet_to_cartesian", None, s_condition=[3.0, 1.0],
                             d_condition=[0.0, 0.0, 0.0], **REF)
    with pytest.raises(ValueError):  # heading perpendicular to the reference
        tool_registry.invoke(T + "cartesian_to_frenet", None, x=0.0, y=1.0, yaw=math.pi / 2,
                             speed=1.0, ref_s=0.0, ref_x=0.0, ref_y=0.0, ref_yaw=0.0)


# -- eta^3 trajectory ---------------------------------------------------------

#: eta3_spline_trajectory.py test3().
ETA3 = dict(
    poses=[[0, 0, 0], [4, 1.5, 0], [5.5, 1.5, 0], [7.4377, 1.8235, 0.6667], [7.8, 4.3, 1.8],
           [5.4581, 5.8064, 3.3416]],
    eta=[[4.27, 4.27, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0], [1.88, 1.88, 0, 0, 0, 0],
         [7, 10, 10, -10, 4, 4], [2.98, 2.98, 0, 0, 0, 0]],
    kappa=[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0.5, 0], [0.5, 0, 0.5, 0]])
UPSTREAM_ETA3_TOTAL_TIME = 13.812799165911972  # max_vel 2.0, max_accel 0.5, max_jerk 1
UPSTREAM_ETA3_TOTAL_LENGTH = 18.625598331823944
UPSTREAM_ETA3_SECTION_TIMES = [0.5, 3.5, 0.5, 4.812799165911971, 0.5, 3.5, 0.5]
#: sample index of 1001 -> [x, y, yaw, v, omega]
UPSTREAM_ETA3_STATES = {
    100: [0.32514889082738024, 0.001467098302011262, 0.017212107561378653, 0.5656399582955987,
          0.082833401478441],
    250: [2.2667778418367317, 0.9822342281484673, 0.6921162377935263, 1.6015998957389965,
          -0.3319243147730732],
    500: [7.880935622412408, 3.0765783625058796, 1.6268546213859876, 2.0, 0.936380823387885],
    750: [7.622323483572129, 4.776695263056469, 2.055183024499695, 1.601599895738996,
          0.8013210275379459],
    900: [5.780615690884021, 5.844850129420659, -3.1043816904275148, 0.5656399582955984,
          0.2838079608631959],
    1000: [5.458100000000015, 5.806399999999989, -2.9415853071795652, 0.0, 0.0],
}
UPSTREAM_ETA3_CRUISE_TOTAL_TIME = 38.75119666364789  # same path, max_vel 0.5
#: test1()-style lane change (eta [3, 3, 0, 0, 0, 0]), max_vel 5, max_accel 0.5, max_jerk 1:
#: too short to cruise. Upstream's total time, peak speed and the sum of its section lengths.
SHORT = dict(poses=[[0, 0, 0], [4, 3.0, 0]], eta=[[3, 3, 0, 0, 0, 0]], max_vel=5.0,
             max_accel=0.5, max_jerk=1.0)
UPSTREAM_SHORT_TOTAL_TIME = 7.2846208023337145
UPSTREAM_SHORT_PEAK = 1.5711552005834286
UPSTREAM_SHORT_LENGTH = 5.236096128786564
UPSTREAM_SHORT_V0_TOTAL_TIME = 6.411439669495929  # initial speed 0.3
UPSTREAM_TEST1_TOTAL_TIME = 11.572192257573128  # test1(), i = 3: max_vel 0.5, max_accel 0.5


@pytest.mark.parametrize("profile", ["corrected", "upstream"])
def test_eta3_matches_upstream_demo(tool_registry, profile):
    out = tool_registry.invoke(T + "eta3_trajectory", None, **ETA3, max_vel=2.0, max_accel=0.5,
                               max_jerk=1.0, n_points=1001, velocity_profile=profile)
    assert out["found"] and out["reason"] == "ok"
    assert out["total_time"] == pytest.approx(UPSTREAM_ETA3_TOTAL_TIME, rel=1e-12)
    assert out["total_length"] == pytest.approx(UPSTREAM_ETA3_TOTAL_LENGTH, rel=1e-12)
    assert out["section_times"] == pytest.approx(UPSTREAM_ETA3_SECTION_TIMES, abs=1e-10)
    for i, (x, y, yaw, v, omega) in UPSTREAM_ETA3_STATES.items():
        # upstream inverts arc length to 1 mm only
        assert out["path"][i] == pytest.approx([x, y], abs=1e-3)
        assert out["yaw"][i] == pytest.approx(yaw, abs=1e-3)
        assert out["v"][i] == pytest.approx(v, abs=1e-12)
        assert out["omega"][i] == pytest.approx(omega, abs=1e-3)


def test_eta3_other_upstream_totals(tool_registry):
    out = tool_registry.invoke(T + "eta3_trajectory", None, **ETA3, max_vel=0.5, max_accel=0.5,
                               max_jerk=1.0)
    assert out["total_time"] == pytest.approx(UPSTREAM_ETA3_CRUISE_TOTAL_TIME, rel=1e-12)
    out = tool_registry.invoke(T + "eta3_trajectory", None, poses=SHORT["poses"],
                               eta=SHORT["eta"], max_vel=0.5, max_accel=0.5)
    assert out["total_time"] == pytest.approx(UPSTREAM_TEST1_TOTAL_TIME, rel=1e-12)


def test_eta3_respects_limits_and_endpoints(tool_registry):
    out = tool_registry.invoke(T + "eta3_trajectory", None, **ETA3, max_vel=2.0, max_accel=0.5,
                               max_jerk=1.0, dt=0.01)
    t, v, a, s = (np.array(out[k]) for k in ("time", "v", "a", "s"))
    assert out["path"][0] == pytest.approx(ETA3["poses"][0][:2], abs=1e-9)
    assert out["path"][-1] == pytest.approx(ETA3["poses"][-1][:2], abs=1e-9)
    assert out["yaw"][0] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(t) <= 0.01 + 1e-12) and t[-1] == pytest.approx(out["total_time"])
    assert v[0] == 0.0 and v[-1] == 0.0 and v.min() >= 0.0
    assert v.max() <= 2.0 + 1e-12 and out["peak_speed"] == pytest.approx(2.0)
    assert np.abs(a).max() <= 0.5 + 1e-12
    assert np.abs(np.diff(a) / np.diff(t)).max() <= 1.0 + 1e-6
    assert np.all(np.diff(s) >= 0.0) and s[-1] == pytest.approx(out["total_length"])
    # the profile is consistent with the geometry: integral of v = distance = polyline length
    assert np.sum((v[1:] + v[:-1]) / 2 * np.diff(t)) == pytest.approx(s[-1], abs=1e-4)
    xy = np.array(out["path"])
    assert np.sum(np.hypot(*np.diff(xy, axis=0).T)) == pytest.approx(s[-1], abs=1e-3)
    assert np.allclose(np.hypot(*np.diff(xy, axis=0).T), np.diff(s), atol=1e-5)
    # heading and curvature come from the path geometry, not from a division by the speed:
    # at the two standstill ends they are the path's own and continue the moving samples
    yaw, kappa = np.unwrap(out["yaw"]), np.array(out["curvature"])
    chord = np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1]))
    assert np.all(np.isfinite(yaw)) and np.all(np.isfinite(kappa))
    assert math.remainder(yaw[-1] - ETA3["poses"][-1][2], 2.0 * math.pi) == pytest.approx(
        0.0, abs=1e-9)
    assert abs(yaw[0] - chord[0]) < 1e-3 and abs(yaw[-1] - chord[-1]) < 1e-3
    assert abs(kappa[1] - kappa[0]) < 1e-3 and abs(kappa[-1] - kappa[-2]) < 1e-3
    assert out["omega"][0] == 0.0 and out["omega"][-1] == 0.0


def test_eta3_short_path_upstream_overshoots_and_default_does_not(tool_registry):
    up = tool_registry.invoke(T + "eta3_trajectory", None, **SHORT, n_points=4001,
                              velocity_profile="upstream")
    assert up["total_time"] == pytest.approx(UPSTREAM_SHORT_TOTAL_TIME, rel=1e-12)
    assert up["peak_speed"] == pytest.approx(UPSTREAM_SHORT_PEAK, rel=1e-12)
    assert up["total_length"] == pytest.approx(UPSTREAM_SHORT_LENGTH, rel=1e-12)
    # upstream's profile is discontinuous here (speed drops from the peak to below zero)
    assert np.abs(np.diff(up["v"])).max() > 1.0 and min(up["v"]) < 0.0

    out = tool_registry.invoke(T + "eta3_trajectory", None, **SHORT, n_points=4001)
    t, v, a = (np.array(out[k]) for k in ("time", "v", "a"))
    assert out["found"] and out["peak_speed"] < UPSTREAM_SHORT_PEAK
    assert out["section_times"][3] == pytest.approx(0.0, abs=1e-9)  # no cruise
    assert v.min() >= 0.0 and v[-1] == 0.0 and v.max() == pytest.approx(out["peak_speed"])
    assert np.abs(np.diff(v)).max() < 1e-3  # continuous
    assert np.abs(a).max() <= 0.5 + 1e-12
    assert np.abs(np.diff(a) / np.diff(t)).max() <= 1.0 + 1e-6
    # ground truth: the distance covered is exactly the path length, ending at the last pose
    assert np.sum((v[1:] + v[:-1]) / 2 * np.diff(t)) == pytest.approx(out["total_length"], abs=1e-6)
    assert out["path"][-1] == pytest.approx([4.0, 3.0], abs=1e-9)


def test_eta3_initial_state(tool_registry):
    up = tool_registry.invoke(T + "eta3_trajectory", None, **SHORT, initial_speed=0.3,
                              velocity_profile="upstream")
    assert up["total_time"] == pytest.approx(UPSTREAM_SHORT_V0_TOTAL_TIME, rel=1e-12)
    out = tool_registry.invoke(T + "eta3_trajectory", None, **SHORT, initial_speed=0.2,
                               initial_accel=0.2, n_points=4001)
    t, v, a = (np.array(out[k]) for k in ("time", "v", "a"))
    assert v[0] == pytest.approx(0.2) and a[0] == pytest.approx(0.2) and v[-1] == 0.0
    assert np.abs(np.diff(v)).max() < 1e-3
    assert np.sum((v[1:] + v[:-1]) / 2 * np.diff(t)) == pytest.approx(out["total_length"], abs=1e-6)
    # upstream sizes the first section with a0 but samples it without: the speed jumps
    up = tool_registry.invoke(T + "eta3_trajectory", None, **ETA3, max_vel=2.0, max_accel=0.5,
                              max_jerk=1.0, initial_accel=0.3, n_points=2001,
                              velocity_profile="upstream")
    ok = tool_registry.invoke(T + "eta3_trajectory", None, **ETA3, max_vel=2.0, max_accel=0.5,
                              max_jerk=1.0, initial_accel=0.3, n_points=2001)
    assert np.abs(np.diff(up["v"])).max() > 0.05 > 10 * np.abs(np.diff(ok["v"])).max()


def test_eta3_infeasible_limits_and_bad_arguments(tool_registry):
    out = tool_registry.invoke(T + "eta3_trajectory", None, poses=[[0, 0, 0], [0.2, 0.0, 0]],
                               max_vel=0.5, max_accel=0.5, max_jerk=1.0)
    assert not out["found"] and out["path"] == [] and out["reason"] != "ok"
    assert out["total_length"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "eta3_trajectory", None, poses=[[0, 0, 0]], max_vel=1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "eta3_trajectory", None, poses=SHORT["poses"], max_vel=1.0,
                             initial_speed=2.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "eta3_trajectory", None, poses=SHORT["poses"], max_vel=1.0,
                             velocity_profile="fast")


# -- dynamic movement primitives ----------------------------------------------

DMP_PERIOD = 3 * np.pi / 2


def _dmp_demo():
    """example_DMP()'s noisy curve; RandomState(1) is upstream's np.random.seed(1) stream."""
    r = np.random.RandomState(1)
    t = np.arange(0, 3 * np.pi / 2, 0.01)
    t1 = np.arange(3 * np.pi / 2, 2 * np.pi, 0.01)[:-1]
    t2 = np.arange(0, np.pi / 2, 0.01)[:-1]
    t3 = np.arange(np.pi, 3 * np.pi / 2, 0.01)
    x = t + 0.02 * r.rand(t.shape[0])
    y = np.concatenate([np.cos(t1) + 0.1 * r.rand(t1.shape[0]),
                        np.cos(t2) + 0.1 * r.rand(t2.shape[0]),
                        np.sin(t3) + 0.1 * r.rand(t3.shape[0])])
    return np.vstack([x, y]).T


UPSTREAM_DMP_DT = 0.009983874958442138
UPSTREAM_DMP_WEIGHTS = [
    [-59.04234096816213, -184.08247623087908, -41.070522198574366, -123.55249466784045,
     -21.38736245699922, -85.18298209131017, 20.89507008610587, -69.55882929659887,
     85.36646254869189, -55.20449767987042],
    [-649.5202222959804, -12.289751982209282, -599.7958092733445, -137.38727657040036,
     -339.8103108147512, -38.91801268047749, -67.85722261888155, 56.58080951339684,
     46.871287296629035, -63.292327732362295]]
#: recreate_trajectory(data[0], data[-1], period): row index -> position
UPSTREAM_DMP_REPLAY = {0: [0.009580505385433341, 0.04462319753279507],
                       100: [1.0035755981186296, 0.869717326156195],
                       235: [2.3882717957999366, 0.742195375833787],
                       400: [4.008475885677863, -0.722427721954754],
                       471: [4.666788194251358, -0.9280768631229334]}
UPSTREAM_DMP_REPLAY_MAX_ERROR = 0.097984954747518  # max |replay - demonstration|
UPSTREAM_DMP_REPLAY_RMS = 0.04527147200513997  # upstream's rows vs samples (one step late)
#: dmp_fit's fit_rmse: the replay at t = k dt against sample k
DMP_FIT_RMSE = 0.040334245812322714
#: start moved by (+0.5, +0.2), goal by (-1.0, -0.3)
UPSTREAM_DMP_SHIFTED = {100: [1.186553791444681, 1.4984763211907675],
                        471: [3.682888121578607, -1.2321101236538394]}
#: T = 2 * period: upstream still integrates 472 steps and stops half-way
UPSTREAM_DMP_SLOW = {100: [0.552818980277558, 0.5742280034603758],
                     471: [2.383018544167321, 0.747094695704726]}


@pytest.fixture(scope="module")
def dmp(tool_registry):
    demo = _dmp_demo()
    model = tool_registry.invoke(T + "dmp_fit", None, demonstration=demo.tolist(),
                                 duration=DMP_PERIOD)
    return demo, model


def test_dmp_fit_matches_upstream(dmp):
    demo, model = dmp
    assert model["dt"] == pytest.approx(UPSTREAM_DMP_DT, rel=1e-12)
    assert model["n_samples"] == 472 and model["n_basis"] == 10
    assert np.allclose(model["weights"], UPSTREAM_DMP_WEIGHTS, rtol=1e-8, atol=1e-8)
    assert model["start"] == demo[0].tolist() and model["goal"] == demo[-1].tolist()
    assert model["fit_rmse"] == pytest.approx(DMP_FIT_RMSE, rel=1e-8)


def test_dmp_rollout_reproduces_demonstration_and_upstream(tool_registry, dmp):
    demo, model = dmp
    out = tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"],
                               start=model["start"], goal=model["goal"], duration=DMP_PERIOD,
                               dt=model["dt"])
    path = np.array(out["path"])
    assert len(path) == 473 and out["path"][0] == model["start"]
    assert out["time"][0] == 0.0 and out["time"][-1] == pytest.approx(DMP_PERIOD)
    for row, expected in UPSTREAM_DMP_REPLAY.items():  # upstream's row k is our k + 1
        assert out["path"][row + 1] == pytest.approx(expected, abs=1e-9)
    error = np.abs(path[1:] - demo)
    assert error.max() == pytest.approx(UPSTREAM_DMP_REPLAY_MAX_ERROR, rel=1e-6)
    assert error.max() < 0.1  # the noise amplitude of the demonstration
    rms = np.sqrt(np.mean(np.sum((path[1:] - demo) ** 2, axis=1)))
    assert rms == pytest.approx(UPSTREAM_DMP_REPLAY_RMS, rel=1e-8)
    assert out["goal_error"] == pytest.approx(float(np.linalg.norm(path[-1] - demo[-1])))
    assert out["goal_error"] < 0.06


def test_dmp_fit_rmse_compares_samples_at_the_same_time(tool_registry):
    # Regression (found in gap-mobile's 3D port): fit_rmse compared replay[1:]
    # (t = (k+1) dt) with the demonstration's sample k (t = k dt), adding a
    # one-step lag to the error (0.0120 instead of 0.0061 here).
    u = np.linspace(0.0, 1.0, 100)
    demo = np.column_stack([0.6 * u, 0.15 * np.sin(np.pi * u) + 0.05 * u])
    model = tool_registry.invoke(T + "dmp_fit", None, demonstration=demo.tolist(),
                                 duration=2.0, n_basis=20)
    out = tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"],
                               start=model["start"], goal=model["goal"], duration=2.0,
                               dt=model["dt"], n_steps=len(demo))
    replay = np.array(out["path"])
    assert out["time"][:len(demo)] == pytest.approx(np.arange(len(demo)) * model["dt"])
    same_time = np.sqrt(np.mean(np.sum((replay[:-1] - demo) ** 2, axis=1)))
    assert model["fit_rmse"] == pytest.approx(same_time, rel=1e-12)
    assert model["fit_rmse"] < 0.008


def test_dmp_scaling_none_learns_a_motion_that_returns_to_its_start(tool_registry):
    # Ported from gap-mobile's 3D port: with upstream's goal - start scaling a
    # demonstration that ends where it started in one dimension cannot be fit.
    u = np.linspace(0.0, 1.0, 100)
    demo = np.column_stack([0.6 * u, 0.35 * np.sin(np.pi * u) ** 2])  # y: out and back
    demo[-1, 1] = 0.0  # exactly back at the start (sin(pi)**2 is 1.5e-32)
    with pytest.raises(ValueError, match='scaling="none"'):
        tool_registry.invoke(T + "dmp_fit", None, demonstration=demo.tolist(), duration=2.0)
    model = tool_registry.invoke(T + "dmp_fit", None, demonstration=demo.tolist(),
                                 duration=2.0, n_basis=20, scaling="none")
    assert model["scaling"] == "none" and model["fit_rmse"] < 0.03
    out = tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"],
                               start=model["start"], goal=[0.5, 0.0], duration=2.0,
                               dt=model["dt"], scaling="none")
    path = np.array(out["path"])
    assert out["goal_error"] < 0.02
    assert path[:, 1].max() == pytest.approx(0.35, abs=0.02)  # the excursion keeps its size
    with pytest.raises(ValueError, match="scaling"):
        tool_registry.invoke(T + "dmp_fit", None, demonstration=demo.tolist(), duration=2.0,
                             scaling="unit")


def test_dmp_generalises_to_new_endpoints(tool_registry, dmp):
    demo, model = dmp
    start = (demo[0] + [0.5, 0.2]).tolist()
    goal = (demo[-1] - [1.0, 0.3]).tolist()
    out = tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"], start=start,
                               goal=goal, duration=DMP_PERIOD, dt=model["dt"])
    for row, expected in UPSTREAM_DMP_SHIFTED.items():
        assert out["path"][row + 1] == pytest.approx(expected, abs=1e-9)
    assert out["path"][0] == start and out["goal_error"] < 0.06


def test_dmp_time_scaling_default_finishes_upstream_stops_half_way(tool_registry, dmp):
    demo, model = dmp
    kwargs = dict(weights=model["weights"], start=model["start"], goal=model["goal"],
                  duration=2 * DMP_PERIOD, dt=model["dt"])
    up = tool_registry.invoke(T + "dmp_rollout", None, n_steps=model["n_samples"], **kwargs)
    for row, expected in UPSTREAM_DMP_SLOW.items():
        assert up["path"][row + 1] == pytest.approx(expected, abs=1e-9)
    assert up["goal_error"] > 2.0  # upstream's rollout ends in the middle of the motion

    out = tool_registry.invoke(T + "dmp_rollout", None, **kwargs)
    assert len(out["path"]) == 2 * 472 + 1
    assert out["time"][-1] == pytest.approx(2 * DMP_PERIOD)
    assert out["goal_error"] < 0.06
    # same shape at half the pace: sample 2k of the slow rollout ~ sample k of the demonstration
    slow = np.array(out["path"])[2::2]
    assert np.abs(slow - demo).max() < 0.12


def test_dmp_works_in_other_dimensions(tool_registry):
    t = np.linspace(0.0, 1.0, 200)
    demo = np.column_stack([t, np.sin(2 * t), t ** 2 + 0.5 * t, 1.0 - np.cos(3 * t) + t])
    model = tool_registry.invoke(T + "dmp_fit", None, demonstration=demo.tolist(), duration=2.0,
                                 n_basis=20)
    assert np.array(model["weights"]).shape == (4, 20) and model["fit_rmse"] < 0.05
    out = tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"],
                               start=model["start"], goal=model["goal"], duration=2.0,
                               dt=model["dt"])
    assert np.abs(np.array(out["path"])[1:] - demo).max() < 0.05


def test_dmp_bad_arguments(tool_registry, dmp):
    _, model = dmp
    closed = [[math.cos(a), math.sin(a)] for a in np.linspace(0.0, 2 * math.pi, 50)]
    closed[-1] = closed[0]
    with pytest.raises(ValueError, match="start and end"):
        tool_registry.invoke(T + "dmp_fit", None, demonstration=closed, duration=1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "dmp_fit", None, demonstration=[[0.0, 0.0], [1.0, 1.0]],
                             duration=1.0)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"],
                             start=[0.0, 0.0, 0.0], goal=[1.0, 1.0, 1.0], duration=1.0, dt=0.01)
    with pytest.raises(ValueError, match="diverged"):
        tool_registry.invoke(T + "dmp_rollout", None, weights=model["weights"],
                             start=model["start"], goal=model["goal"], duration=0.05, dt=0.05,
                             n_steps=4000)


# -- elastic bands ---------------------------------------------------------------

#: ElasticBands/path.npy and obstacles.npy (the demo's inputs), 500 x 500 map.
EB_PATH = [[30, 57], [38, 439], [211, 425], [219, 41], [374, 39], [392, 389]]
EB_OBSTACLES = [[111, 354], [126, 341], [107, 323], [139, 314], [155, 331], [155, 368],
                [131, 356], [153, 350], [263, 99], [294, 97], [279, 121], [301, 116],
                [308, 94], [330, 99], [318, 137], [321, 119]]
#: iterations -> (bubbles, path length, [second, middle, second-to-last] centres, their radii)
UPSTREAM_EB = {
    1: (20, 1432.9358465694488,
        [[32.0, 152.5], [218.07739391192735, 137.1936502938897], [387.5, 301.5]],
        [100.0, 38.41874542459709, 100.0]),
    5: (27, 1391.1241326726558,
        [[32.02208183961465, 152.49999976983244], [218.19184472067104, 137.1936585758611],
         [387.48595329545543, 301.5000019752189]],
        [100.0, 38.41874542459709, 100.0]),
    50: (34, 1231.1329554401686,
         [[34.27228343818543, 152.49985751325465], [221.08206013633222, 137.1948073903801],
          [386.90031328645415, 301.50010671778966]],
         [100.0, 36.124783736376884, 100.0]),
}
UPSTREAM_EB_MIN_CLEARANCE = 19.0  # smallest distance-field value on the band after 50 updates


@pytest.mark.parametrize("iterations", list(UPSTREAM_EB))
def test_elastic_bands_matches_upstream(tool_registry, iterations):
    out = tool_registry.invoke(T + "elastic_bands", None, initial_path=EB_PATH,
                               obstacles=EB_OBSTACLES, max_iterations=iterations,
                               tangential_projection="upstream")
    count, length, centres, radii = UPSTREAM_EB[iterations]
    n = len(out["path"])
    assert n == count and out["iterations"] == iterations
    assert out["length"] == pytest.approx(length, rel=1e-10)
    assert np.allclose([out["path"][i] for i in (1, n // 2, n - 2)], centres, rtol=0.0, atol=1e-8)
    assert [out["radii"][i] for i in (1, n // 2, n - 2)] == pytest.approx(radii, abs=1e-8)
    if iterations == 50:
        assert out["min_clearance"] == pytest.approx(UPSTREAM_EB_MIN_CLEARANCE)


def _eb_grid():
    grid = np.zeros((500, 500), dtype=int)
    for x, y in EB_OBSTACLES:
        grid[x - 15:x + 15, y - 15:y + 15] = 1
    return grid


def test_elastic_bands_default_shortens_and_clears(tool_registry):
    out = tool_registry.invoke(T + "elastic_bands", None, initial_path=EB_PATH,
                               obstacles=EB_OBSTACLES)
    grid = _eb_grid()
    path = np.array(out["path"])
    initial_length = float(np.sum(np.hypot(*np.diff(np.array(EB_PATH, dtype=float), axis=0).T)))
    assert out["collision_free"] and out["reason"] == "ok" and out["iterations"] == 50
    assert out["path"][0] == EB_PATH[0] and out["path"][-1] == EB_PATH[-1]
    assert out["length"] < 0.85 * initial_length
    assert not any(grid[int(x), int(y)] for x, y in path)
    assert out["min_clearance"] >= 15.0
    # the chain stays connected: neighbouring bubbles overlap
    gaps = np.hypot(*np.diff(path, axis=0).T)
    radii = np.array(out["radii"])
    assert np.all(gaps <= 0.7 * (radii[:-1] + radii[1:]) + 1e-9)
    assert np.all((radii >= 10.0) & (radii <= 100.0))
    # the same map passed as an occupancy grid gives the same band
    same = tool_registry.invoke(T + "elastic_bands", None, initial_path=EB_PATH,
                                occupancy_grid=grid.tolist())
    assert same["path"] == out["path"]


def test_elastic_bands_projection_removes_the_tangential_force(tool_registry):
    # free space (the only obstacle is far away), three bubbles, chord along the diagonal
    scene = dict(initial_path=[[100, 100], [100, 135.36], [128.28, 163.64]], obstacles=[[5, 5]],
                 grid_size=[300, 300], obstacle_size=4, max_bubble_radius=35.0,
                 max_iterations=1)
    chord = np.array(scene["initial_path"][2]) - np.array(scene["initial_path"][0])
    chord /= np.linalg.norm(chord)
    moves = {}
    for mode in ("vector", "upstream"):
        out = tool_registry.invoke(T + "elastic_bands", None, tangential_projection=mode, **scene)
        assert len(out["path"]) == 3
        moves[mode] = np.array(out["path"][1]) - np.array(scene["initial_path"][1])
    assert np.linalg.norm(moves["vector"]) > 0.5
    assert abs(moves["vector"] @ chord) < 1e-6  # ground truth: purely normal displacement
    assert abs(moves["upstream"] @ chord) > 0.1  # upstream's expression leaves a tangential part
    # contraction pulls the kink towards the chord
    normal = np.array([-chord[1], chord[0]])
    offset = (np.array(scene["initial_path"][1]) - np.array(scene["initial_path"][0])) @ normal
    assert (moves["vector"] @ normal) * offset < 0.0


def test_elastic_bands_blocked_path_is_a_clean_exit(tool_registry):
    grid = np.zeros((60, 60), dtype=int)
    grid[:, 20:40] = 1  # a wall across the whole map
    out = tool_registry.invoke(T + "elastic_bands", None, initial_path=[[30, 5], [30, 55]],
                               occupancy_grid=grid.tolist(), min_bubble_radius=3.0,
                               max_bubble_radius=10.0)
    assert not out["collision_free"] and "inside an obstacle" in out["reason"]
    assert out["min_clearance"] < 0.0
    assert out["path"][0] == [30.0, 5.0] and out["path"][-1] == [30.0, 55.0]


def test_elastic_bands_bad_arguments(tool_registry):
    with pytest.raises(ValueError, match="exactly one"):
        tool_registry.invoke(T + "elastic_bands", None, initial_path=EB_PATH)
    with pytest.raises(ValueError, match="inside the grid"):
        tool_registry.invoke(T + "elastic_bands", None, initial_path=[[10, 10], [600, 10]],
                             obstacles=EB_OBSTACLES)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "elastic_bands", None, initial_path=[[10, 10]],
                             obstacles=EB_OBSTACLES)
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "elastic_bands", None, initial_path=EB_PATH,
                             obstacles=EB_OBSTACLES, tangential_projection="none")


# -- particle swarm ------------------------------------------------------------

#: particle_swarm_optimization.py main(): spawn square (-45..-35)^2, i.e. start (-40, -40) +- 5.
PSO = dict(start=[-40.0, -40.0], goal=[40.0, 35.0],
           obstacles=[[10, 15, 8], [-20, 0, 12], [20, -25, 10], [-5, -30, 7]],
           bounds=[-50, -50, 50, 50])
#: Upstream run with its np.random calls served, in order, by numpy.random.default_rng(seed):
#: seed -> (final best fitness, best fitness after iterations 1, 11, 51, first global best)
UPSTREAM_PSO = {
    0: (2.4317783690759223e-10, [104.55374116834474, 70.42844982955964, 0.06429877916335082],
        [-36.86729760799727, -35.872444227222786]),
    1: (1.8971967395180314e-11, [104.59628479855934, 67.66512919535752, 0.04058451249643868],
        [-36.447730257129294, -36.387165038223316]),
    7: (7.706434911619366e-11, [104.04962191506745, 74.71505150928131, 0.03313101530883276],
        [-35.04499716565607, -37.07338080786247]),
}


def _segment_clear(a, b, circle):
    a, b, c = np.array(a), np.array(b), np.array(circle[:2])
    ab = b - a
    u = 0.0 if not ab @ ab else float(np.clip((c - a) @ ab / (ab @ ab), 0.0, 1.0))
    return np.linalg.norm(a + u * ab - c) > circle[2]


@pytest.mark.parametrize("seed", list(UPSTREAM_PSO))
def test_particle_swarm_matches_upstream(tool_registry, seed):
    out = tool_registry.invoke(T + "particle_swarm", None, **PSO, seed=seed)
    best, history, first = UPSTREAM_PSO[seed]
    assert out["found"] and out["reason"] == "ok" and out["iterations"] == 150
    assert out["best_cost"] == pytest.approx(best, rel=1e-6, abs=1e-15)
    assert [out["cost_history"][i] for i in (0, 10, 50)] == pytest.approx(history, rel=1e-9)
    assert out["path"][1] == pytest.approx(first, abs=1e-12)
    # physical properties
    assert out["path"][0] == PSO["start"]
    assert math.dist(out["path"][-1], PSO["goal"]) < 1e-6
    assert out["best_position"] == out["path"][-1]
    assert all(_segment_clear(a, b, c) for a, b in zip(out["path"], out["path"][1:], strict=False)
               for c in PSO["obstacles"])
    assert all(-50 <= v <= 50 for p in out["path"] for v in p)
    assert np.all(np.diff(out["cost_history"]) <= 0.0) and len(out["cost_history"]) == 150
    assert out["length"] >= math.dist(PSO["start"], PSO["goal"])


def test_particle_swarm_is_seeded(tool_registry):
    a = tool_registry.invoke(T + "particle_swarm", None, **PSO, seed=3)
    b = tool_registry.invoke(T + "particle_swarm", None, **PSO, seed=3)
    c = tool_registry.invoke(T + "particle_swarm", None, **PSO, seed=4)
    assert a == b and a["path"] != c["path"]


def test_particle_swarm_clean_failures(tool_registry):
    short = tool_registry.invoke(T + "particle_swarm", None, **PSO, seed=0, max_iterations=5)
    assert not short["found"] and "from the goal" in short["reason"]
    assert short["iterations"] == 5 and len(short["cost_history"]) == 5
    # a goal buried in an obstacle is never reached
    buried = tool_registry.invoke(T + "particle_swarm", None, start=[-40.0, -40.0],
                                  goal=[40.0, 35.0], obstacles=[[40, 35, 9]],
                                  bounds=[-50, -50, 50, 50], seed=0)
    assert not buried["found"] and buried["reason"] != "ok"
    assert math.dist(buried["best_position"], [40.0, 35.0]) > 9.0


def test_particle_swarm_bad_arguments(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "particle_swarm", None, start=[0.0, 0.0, 0.0], goal=[1.0, 1.0])
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "particle_swarm", None, start=[0.0, 0.0], goal=[1.0, 1.0],
                             obstacles=[[1.0, 2.0]])
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "particle_swarm", None, start=[0.0, 0.0], goal=[1.0, 1.0],
                             bounds=[5, 5, 0, 0])
    with pytest.raises(ValueError):
        tool_registry.invoke(T + "particle_swarm", None, start=[0.0, 0.0], goal=[1.0, 1.0],
                             n_particles=0)
