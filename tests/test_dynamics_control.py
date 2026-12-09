"""Unit tests for the dynamics-control tool bundle (CPU-only)."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

P = "dynamics-control."
ALL_TOOLS = ["inverted_pendulum_lqr", "inverted_pendulum_mpc", "inverted_pendulum_simulate",
             "quintic_trajectory_3d", "quadrotor_control_step", "quadrotor_simulate",
             "rocket_landing", "bipedal_planner"]

# --- Reference values measured by running PythonRobotics itself -------------

X0 = [0.0, 0.0, 0.3, 0.0]
#: inverted_pendulum_lqr_control.dlqr(A, B, Q, R)[0]
UPSTREAM_LQR_GAIN = [0.0, -5.04730429325991, 70.93563439616734, 30.64836287271555]
#: lqr_control([0, 0, 0.3, 0])
UPSTREAM_LQR_U0 = -21.2806903188502
#: state after the main() loop of inverted_pendulum_lqr_control.py (51 steps)
UPSTREAM_LQR_FINAL = [-1.82152022899924, -0.00025308199383978, -0.00010738825258649519,
                      0.00018234787327163433]
#: inverted_pendulum_mpc_control.mpc_control([0, 0, 0.3, 0]): first three inputs
UPSTREAM_MPC_INPUTS = [-21.20278020505221, -4.808076555215688, 0.9060455842253722]
#: ... predicted theta at steps 1-3 and predicted cart position at the horizon
UPSTREAM_MPC_THETA = [0.2999999999999968, 0.21309609897473436, 0.12126181517339339]
UPSTREAM_MPC_X_END = -1.816191860878685
#: state after the main() loop of inverted_pendulum_mpc_control.py (51 steps)
UPSTREAM_MPC_FINAL = [-1.8305052132960788, -0.0002764614498055334, -0.00011372463645188337,
                      0.00019155767783315543]

#: TrajectoryGenerator([-5, -5, 5], [5, -5, 5], 5).solve(): x_c
UPSTREAM_QUINTIC_REST = [0.0192, -0.24, 0.8, 0.0, 0.0, -5.0]
QUINTIC_GENERAL = dict(start_pos=[1.0, -2.0, 0.5], goal_pos=[4.0, 3.0, 2.0], duration=3.0,
                       start_vel=[0.5, 0.1, -0.2], goal_vel=[0.0, 1.0, 0.3],
                       start_acc=[0.2, 0.0, 0.1], goal_acc=[-0.4, 0.3, 0.0])
#: TrajectoryGenerator(**QUINTIC_GENERAL).solve(): x_c, y_c, z_c
UPSTREAM_QUINTIC_GENERAL = [
    [0.04444444444444443, -0.32962962962962955, 0.6111111111111109, 0.1, 0.5, 1.0],
    [0.08827160493827162, -0.6703703703703704, 1.3907407407407408, 0.0, 0.1, -2.0],
    [0.03148148148148148, -0.24259259259259255, 0.5055555555555555, 0.05, -0.2, 0.5]]
#: calculate_position(x_c, 1.3), calculate_velocity(y_c, 1.3), calculate_acceleration(z_c, 1.3)
UPSTREAM_QUINTIC_AT_1_3 = [2.38517504, 2.5204034, 0.50685185]

WAYPOINTS = [[-5.0, -5.0, 5.0], [5.0, -5.0, 5.0], [5.0, 5.0, 5.0], [-5.0, 5.0, 5.0]]
#: drone_3d_trajectory_following.main(): poses [x, y, z, roll, pitch, yaw] passed to
#: Quadrotor.update_pose at steps 50, 203 and 407 (the last of 408)
UPSTREAM_QUAD_POSES = {
    50: [5.082825394438471, -5.0, 4.7929099600215, 2.4206703447225788e-17,
         -0.05064873428260051, 0.0],
    203: [-4.914339525202976, -4.994287154692808, 4.993999270963344, -0.06750882747062928,
          0.06917951568129621, 0.0],
    407: [-4.858627341759194, -4.915203301712025, 5.002165678689301, -0.02478822335604388,
          0.0002472887818387101, 0.0],
}
#: ... lowest z of the 408 poses of that run (reference altitude 5 m) and its step
UPSTREAM_QUAD_MIN_Z = 4.738631108948339
UPSTREAM_QUAD_MIN_Z_STEP = 148

FOOTSTEPS = [[0.0, 0.2, 0.0], [0.3, 0.2, 0.0], [0.3, 0.2, 0.2], [0.3, 0.2, 0.2], [0.0, 0.2, 0.2]]
#: BipedalPlanner().walk() on FOOTSTEPS: com_trajectory[0], [25], [-1] (50 samples)
UPSTREAM_BIPED_COM = {0: [0.0, 0.01], 25: [0.2858111071163951, 0.049107873895886986],
                      49: [0.8572352745281623, 0.22162409933209326]}
#: ... ref_p
UPSTREAM_BIPED_REF = [[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.3, 0.0, 0.0],
                      [0.5542861071933602, 0.2556141148067667, 0.2],
                      [0.888039946704745, 0.11920159847703674, 0.2],
                      [0.8483060805457328, 0.31521491404528507, 0.2]]
#: ... act_p
UPSTREAM_BIPED_ACT = [[0.0, 0.0, 0.0], [-0.02068187189406957, 0.16806092102834097, 0.0],
                      [0.2914994382902407, -0.004038373768573439, 0.0],
                      [0.5054452070274589, 0.2653647289918646, 0.2],
                      [0.9019274635077843, 0.16741541638077787, 0.2],
                      [0.8258088100265661, 0.29759216443331915, 0.2]]

#: Rocket_Model_6DoF(np.random.default_rng(1)).x_init
ROCKET_X0 = [3.0, 3.5118216247002567, 1.8018547853037412, -1.423361549121465,
             -0.5256752764313781, -0.7323648944478784, 0.5309167975026243,
             0.9842020571646299, 0.008114660461966598, 0.17055103449491799,
             -0.04682742349532914, 0.0, 0.034622925524024545, -0.3298259597980053]
ROCKET_K = 15
#: rocket_powered_landing.main(rng=default_rng(1)) with K = 15 (module default 50):
#: "Converged after 13 iterations", final sigma, X[:, 7], U[:, 7], final mass X[0, -1]
UPSTREAM_ROCKET_ITERATIONS = 13
UPSTREAM_ROCKET_SIGMA = 3.8369054230914013
UPSTREAM_ROCKET_X_MID = [
    2.9590107068997287, 1.311263961443316, 0.3382838363061285, -0.2567836912162651,
    -1.1231657479910588, -0.7686225400117164, 0.6047076740179282, 0.9876146175807305,
    -0.00044387871121030526, 0.0959105314765957, 0.12417078827502467, 8.150165438988877e-18,
    0.3375742580020115, 0.3781793048471711]
UPSTREAM_ROCKET_U_MID = [4.951474877771624, 0.15694022674373265, -0.6769519424540074]
UPSTREAM_ROCKET_FINAL_MASS = 2.8634008972016423
#: the same run stopped after 3 iterations (iterations = 3): sigma
UPSTREAM_ROCKET_SIGMA_3_ITERATIONS = 3.764058639991261


@pytest.fixture
def call(tool_registry):
    return lambda name, **kwargs: tool_registry.invoke(P + name, None, **kwargs)


@pytest.fixture(scope="module")
def rocket(tool_registry):
    """One reduced (15-node) landing shared by the rocket tests."""
    return tool_registry.invoke(P + "rocket_landing", None, initial_state=ROCKET_X0,
                                nodes=ROCKET_K)


# --- registration and imports --------------------------------------------------

def test_importing_the_bundle_does_not_import_cvxpy():
    bundle = Path(__file__).resolve().parents[1] / "tools" / "dynamics-control"
    sources = sorted(bundle.glob("*.py"))
    assert len(sources) == 5
    for source in sources:
        for node in ast.parse(source.read_text()).body:  # module-level statements only
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n.split(".")[0] in ("cvxpy", "matplotlib") for n in names), source.name


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(P + name)
    assert desc.summary
    assert desc.schema.inputs and desc.schema.outputs
    assert set(desc.tags) == {"control", "dynamics", "cpu"}


# --- inverted pendulum ------------------------------------------------------------

def test_pendulum_lqr_upstream_mode_matches_upstream(call):
    out = call("inverted_pendulum_lqr", state=X0, riccati="upstream")
    assert out["gain"] == pytest.approx(UPSTREAM_LQR_GAIN, rel=1e-12, abs=1e-12)
    assert out["u"] == pytest.approx(UPSTREAM_LQR_U0, rel=1e-12)


def test_pendulum_lqr_default_is_the_converged_riccati_gain(call):
    from scipy.linalg import solve_discrete_are

    out = call("inverted_pendulum_lqr", state=X0)
    # The cart position is neither weighted nor fed back, so the gain is that of the
    # [x_dot, theta, theta_dot] subsystem, whose Riccati equation scipy solves directly.
    dt, cart, ball, bar, g = 0.1, 1.0, 0.3, 2.0, 9.8
    a = np.eye(3) + dt * np.array([[0, ball * g / cart, 0], [0, 0, 1],
                                   [0, g * (cart + ball) / (bar * cart), 0]])
    b = dt * np.array([[1 / cart], [0], [1 / (bar * cart)]])
    q, r = np.diag([1.0, 1.0, 0.0]), np.array([[0.01]])
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)[0]
    assert out["gain"][0] == 0.0
    assert out["gain"][1:] == pytest.approx(gain.tolist(), rel=1e-8)
    assert out["u"] == pytest.approx(-float(np.dot(out["gain"], X0)))
    # Upstream's early stop is close to it, but not equal.
    assert out["gain"] == pytest.approx(UPSTREAM_LQR_GAIN, rel=1e-4)
    assert out["gain"] != pytest.approx(UPSTREAM_LQR_GAIN, rel=1e-6)


@pytest.mark.parametrize(("kwargs", "final"), [
    (dict(controller="lqr", riccati="upstream", time_loop="upstream"), UPSTREAM_LQR_FINAL),
    (dict(controller="mpc", time_loop="upstream"), UPSTREAM_MPC_FINAL),
])
def test_pendulum_simulation_matches_upstream(call, kwargs, final):
    out = call("inverted_pendulum_simulate", **kwargs)
    assert out["ok"] and out["reason"] == "ok"
    assert len(out["inputs"]) == 51 and len(out["states"]) == len(out["time"]) == 52
    assert out["states"][0] == X0 and out["time"][0] == 0.0
    assert out["final_state"] == out["states"][-1]
    assert out["final_state"] == pytest.approx(final, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize(("sim_time", "dt", "steps"), [(5.0, 0.1, 50), (0.3, 0.1, 3),
                                                      (1.0, 0.3, 4), (2.0, 0.01, 200)])
def test_pendulum_simulation_takes_the_steps_asked_for(call, sim_time, dt, steps):
    out = call("inverted_pendulum_simulate", sim_time=sim_time, dt=dt)
    assert len(out["inputs"]) == steps and len(out["states"]) == len(out["time"]) == steps + 1
    assert out["time"] == pytest.approx([k * dt for k in range(steps + 1)], abs=1e-12)
    # PythonRobotics' accumulated `time += dt` loop runs the same steps, plus one whenever
    # the float sum falls short of sim_time (5 s at 0.1 s: 51, measured upstream).
    up = call("inverted_pendulum_simulate", sim_time=sim_time, dt=dt, time_loop="upstream")
    assert len(up["inputs"]) == (51 if (sim_time, dt) == (5.0, 0.1) else steps)
    assert up["states"][:steps + 1] == out["states"]


@pytest.mark.parametrize("controller", ["lqr", "mpc"])
def test_pendulum_is_stabilised(call, controller):
    out = call("inverted_pendulum_simulate", controller=controller, initial_state=[0, 0, 0.3, 0])
    theta = np.array(out["states"])[:, 2]
    assert out["stabilised"]
    assert abs(theta[-1]) < 1e-3 and abs(out["final_state"][3]) < 1e-3
    assert np.abs(theta).max() <= 0.3 + 1e-9  # never swings further out than it started
    assert np.abs(theta[26:]).max() < 0.01  # settled within half the run
    # Too short a run is reported as not stabilised.
    assert not call("inverted_pendulum_simulate", controller=controller, sim_time=0.3)["stabilised"]


def test_pendulum_cart_position_weight_brings_the_cart_back(call):
    free = call("inverted_pendulum_simulate", sim_time=20.0)
    held = call("inverted_pendulum_simulate", sim_time=20.0, q_diag=[1.0, 1.0, 1.0, 0.0])
    assert free["stabilised"] and held["stabilised"]
    assert abs(free["final_state"][0]) > 1.0  # default weights let the cart drift
    assert abs(held["final_state"][0]) < 0.05


def test_pendulum_mpc_matches_upstream(call):
    out = call("inverted_pendulum_mpc", state=X0)
    assert out["ok"] and out["reason"] == "ok"
    assert len(out["inputs"]) == 30 and len(out["predicted"]) == 31
    assert out["u"] == out["inputs"][0]
    assert out["inputs"][:3] == pytest.approx(UPSTREAM_MPC_INPUTS, rel=1e-6)
    assert [s[2] for s in out["predicted"][1:4]] == pytest.approx(UPSTREAM_MPC_THETA, rel=1e-6)
    assert out["predicted"][-1][0] == pytest.approx(UPSTREAM_MPC_X_END, rel=1e-6)
    assert out["predicted"][0] == pytest.approx(X0, abs=1e-9)


def test_pendulum_mpc_respects_bounds_and_fails_cleanly(call):
    out = call("inverted_pendulum_mpc", state=X0, max_force=10.0, max_angle=0.6)
    assert out["ok"]
    assert max(abs(u) for u in out["inputs"]) <= 10.0 + 1e-6
    assert abs(out["u"]) == pytest.approx(10.0, abs=1e-5)  # the unconstrained optimum is -21 N
    assert max(abs(s[2]) for s in out["predicted"]) <= 0.6 + 1e-6
    # The pole is already outside the allowed angle: infeasible, not an exception.
    out = call("inverted_pendulum_mpc", state=X0, max_angle=0.1)
    assert out == {"ok": False, "u": 0.0, "inputs": [], "predicted": [], "reason": out["reason"]}
    assert "infeasible" in out["reason"]
    sim = call("inverted_pendulum_simulate", controller="mpc", max_angle=0.1)
    assert not sim["ok"] and not sim["stabilised"] and "MPC failed at t = 0.000" in sim["reason"]
    assert sim["states"] == [X0] and sim["inputs"] == [] and sim["final_state"] == X0


# --- quintic trajectory and quadrotor ------------------------------------------------

def test_quintic_matches_upstream(call):
    out = call("quintic_trajectory_3d", start_pos=WAYPOINTS[0], goal_pos=WAYPOINTS[1],
               duration=5.0)
    assert out["coefficients"][0] == pytest.approx(UPSTREAM_QUINTIC_REST, abs=1e-12)
    assert out["coefficients"][1] == pytest.approx([0, 0, 0, 0, 0, -5.0], abs=1e-12)
    out = call("quintic_trajectory_3d", samples=31, **QUINTIC_GENERAL)
    assert np.array(out["coefficients"]) == pytest.approx(np.array(UPSTREAM_QUINTIC_GENERAL),
                                                          abs=1e-12)
    assert out["time"][13] == pytest.approx(1.3)
    sample = [out["positions"][13][0], out["velocities"][13][1], out["accelerations"][13][2]]
    assert sample == pytest.approx(UPSTREAM_QUINTIC_AT_1_3, abs=1e-8)


def test_quintic_meets_boundary_conditions_and_is_consistent(call):
    out = call("quintic_trajectory_3d", samples=3001, **QUINTIC_GENERAL)
    q = QUINTIC_GENERAL
    assert out["time"][0] == 0.0 and out["time"][-1] == q["duration"]
    for key, start, goal in (("positions", "start_pos", "goal_pos"),
                             ("velocities", "start_vel", "goal_vel"),
                             ("accelerations", "start_acc", "goal_acc")):
        assert out[key][0] == pytest.approx(q[start], abs=1e-9)
        assert out[key][-1] == pytest.approx(q[goal], abs=1e-9)
    t = np.array(out["time"])
    pos, vel, acc = (np.array(out[k]) for k in ("positions", "velocities", "accelerations"))
    assert np.gradient(pos, t, axis=0)[1:-1] == pytest.approx(vel[1:-1], abs=1e-5)
    assert np.gradient(vel, t, axis=0)[1:-1] == pytest.approx(acc[1:-1], abs=1e-5)


def test_quadrotor_simulation_upstream_mode_matches_upstream(call):
    out = call("quadrotor_simulate", waypoints=WAYPOINTS, formulas="upstream")
    assert len(out["time"]) == len(out["positions"]) == len(out["attitudes"]) == 408
    for step, pose in UPSTREAM_QUAD_POSES.items():
        assert out["positions"][step] + out["attitudes"][step] == pytest.approx(pose, abs=1e-9)
    assert out["final_position"] == pytest.approx(UPSTREAM_QUAD_POSES[407][:3], abs=1e-9)


def _tracking(out, first_waypoint):
    """Max and RMS of |z| and of the horizontal distance to the time-aligned reference."""
    target = np.vstack([np.array(out["reference"])[1:], [first_waypoint]])
    error = np.array(out["positions"]) - target
    horizontal = np.linalg.norm(error[:, :2], axis=1)
    return (float(np.abs(error[:, 2]).max()), float(np.sqrt((error[:, 2] ** 2).mean())),
            float(horizontal.max()), float(np.sqrt((horizontal ** 2).mean())))


def test_quadrotor_upstream_mode_sags_as_upstream_does(call):
    out = call("quadrotor_simulate", waypoints=WAYPOINTS, formulas="upstream")
    z = np.array(out["positions"])[:, 2]
    assert z.min() == pytest.approx(UPSTREAM_QUAD_MIN_Z, abs=1e-9)
    assert int(z.argmin()) == UPSTREAM_QUAD_MIN_Z_STEP
    assert out["max_altitude_error"] == pytest.approx(5.0 - UPSTREAM_QUAD_MIN_Z, abs=1e-9)
    # Explicit upstream gains change nothing: they are what the mode already uses.
    explicit = call("quadrotor_simulate", waypoints=WAYPOINTS, formulas="upstream",
                    position_gains=[0.0, 0.0, 1.0], velocity_gains=[0.0, 0.0, 1.0],
                    attitude_gains=[25.0] * 3, attitude_rate_gains=[0.0] * 3)
    assert explicit == out


def test_quadrotor_holds_altitude_on_the_demo_loop(call):
    out = call("quadrotor_simulate", waypoints=WAYPOINTS)
    # 50 steps per 5 s segment (upstream's `t <= T` loop takes 51: 408 poses, see above).
    assert len(out["time"]) == 400 and out["time"][-1] == pytest.approx(40.0)
    assert out["reference"][50] == pytest.approx(WAYPOINTS[1], abs=1e-12)
    assert out["reference"][0] == pytest.approx(WAYPOINTS[0])
    z_max, z_rms, xy_max, xy_rms = _tracking(out, WAYPOINTS[0])
    # Tilt-compensated thrust: the level loop is flown level (upstream sags 0.26 m) ...
    assert z_max < 1e-9 and z_rms < 1e-9
    assert out["max_altitude_error"] == pytest.approx(z_max, abs=1e-12)
    # ... while really tilting, and the closed x/y loop stays within 0.15 m at 3.75 m/s.
    assert 0.2 < np.abs(np.array(out["attitudes"])[:, :2]).max() < 0.4
    assert xy_max < 0.15 and xy_rms < 0.1
    assert out["max_tracking_error"] == pytest.approx(xy_max, abs=1e-9)
    assert math.dist(out["final_position"], WAYPOINTS[0]) < 0.15
    # Neither axis is worse than PythonRobotics' own loop.
    up = _tracking(call("quadrotor_simulate", waypoints=WAYPOINTS, formulas="upstream"),
                   WAYPOINTS[0])
    assert up[0] > 0.26 and up[1] > 0.1 and up[2] > 0.5 and up[3] > 0.25
    # The altitude fix does not depend on the new x/y gains: with upstream's gains the
    # corrected formulas still hold z; x/y stay open loop, as loose as upstream's.
    loose = _tracking(call("quadrotor_simulate", waypoints=WAYPOINTS,
                           position_gains=[0.0, 0.0, 1.0], velocity_gains=[0.0, 0.0, 1.0],
                           attitude_rate_gains=[0.0, 0.0, 0.0]), WAYPOINTS[0])
    assert loose[0] < 1e-9 and loose[2] < 0.6 and loose[3] < 0.3


def test_quadrotor_tracks_a_climbing_loop_with_a_heading(call):
    waypoints = [[-5.0, -5.0, 5.0], [5.0, -5.0, 8.0], [5.0, 5.0, 3.0], [-5.0, 5.0, 6.0]]
    out = call("quadrotor_simulate", waypoints=waypoints, desired_yaw=0.7)
    z_max, _, xy_max, _ = _tracking(out, waypoints[0])
    assert z_max < 0.06 and xy_max < 0.16      # z: v_z * dt / 2 of semi-implicit Euler
    assert out["attitudes"][-1][2] == pytest.approx(0.7, abs=1e-3)
    fine = call("quadrotor_simulate", waypoints=waypoints, desired_yaw=0.7, dt=0.01, laps=1)
    assert _tracking(fine, waypoints[0])[0] < 0.006
    # PythonRobotics' law (wrong pitch sign, open loop, undamped yaw) flies away.
    up = call("quadrotor_simulate", waypoints=waypoints, desired_yaw=0.7, formulas="upstream")
    assert up["max_tracking_error"] > 10.0


def test_quadrotor_hover_holds_altitude_after_a_tilt_disturbance(call):
    hover = [[1.0, -2.0, 5.0], [1.0, -2.0, 5.0]]
    tilt = [0.4, -0.3, 0.5]
    out = call("quadrotor_simulate", waypoints=hover, laps=1, initial_attitude=tilt)
    assert out["attitudes"][0] != pytest.approx([0.0, 0.0, 0.0], abs=0.1)
    assert np.array(out["positions"])[:, 2] == pytest.approx(5.0, abs=1e-9)
    assert out["max_altitude_error"] < 1e-9
    # The tilt throws it sideways; the x/y loop brings it back and levels it.
    assert 0.1 < out["max_tracking_error"] < 0.4
    assert out["final_position"] == pytest.approx(hover[0], abs=1e-4)
    assert out["attitudes"][-1] == pytest.approx([0.0, 0.0, 0.0], abs=1e-4)
    # PythonRobotics' law drops more than a metre and never comes back.
    up = call("quadrotor_simulate", waypoints=hover, laps=1, initial_attitude=tilt,
              formulas="upstream")
    assert up["max_altitude_error"] > 1.0 and up["max_tracking_error"] > 10.0


@pytest.mark.parametrize("attitude", [[0.3, 0.0, 0.0], [0.0, -0.4, 0.0], [0.5, 0.6, -1.2]])
def test_quadrotor_thrust_is_compensated_for_tilt(call, attitude):
    args = dict(position=[0.0, 0.0, 2.0], velocity=[0.0, 0.0, 0.0], attitude=attitude,
                desired_position=[0.0, 0.0, 2.0])
    out = call("quadrotor_control_step", **args)
    # Ground truth: the vertical part of the thrust along the tilted body axis is the weight.
    assert (_zyx(*attitude) @ [0.0, 0.0, out["thrust"]])[2] == pytest.approx(0.2 * 9.81, abs=1e-12)
    up = call("quadrotor_control_step", formulas="upstream", **args)
    assert up["thrust"] == pytest.approx(0.2 * 9.81, abs=1e-12)     # short of it by cos*cos
    assert (_zyx(*attitude) @ [0.0, 0.0, up["thrust"]])[2] < 0.2 * 9.81 * 0.96
    # Past 60 degrees of tilt the compensation stops growing (thrust at most doubled).
    steep = call("quadrotor_control_step", **{**args, "attitude": [1.4, 0.0, 0.0]})
    assert steep["thrust"] == pytest.approx(2 * 0.2 * 9.81)


def _zyx(roll, pitch, yaw):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def test_quadrotor_control_step(call):
    hover = call("quadrotor_control_step", position=[1.0, 2.0, 3.0], velocity=[0.0, 0.0, 0.0],
                 attitude=[0.0, 0.0, 0.0], desired_position=[1.0, 2.0, 3.0])
    assert hover["thrust"] == pytest.approx(0.2 * 9.81)
    assert hover["torques"] == [0.0, 0.0, 0.0] and hover["desired_attitude"] == [0.0, 0.0, 0.0]
    # Altitude PD: thrust = m * (g + az + kp * ez + kd * ez_dot) / (cos(roll) * cos(pitch)).
    args = dict(position=[0.0, 0.0, 4.0], velocity=[0.0, 0.0, 0.5], attitude=[0.1, -0.2, 0.3],
                desired_position=[0.0, 0.0, 5.0], desired_acceleration=[0.0, 0.0, 0.4],
                inertia=[1.0, 2.0, 5.0])
    out = call("quadrotor_control_step", **args)
    vertical = 0.2 * (9.81 + 0.4 + 1.0 - 0.5)
    assert out["thrust"] == pytest.approx(vertical / (math.cos(0.1) * math.cos(0.2)))
    assert out["torques"] == pytest.approx([-2.5, 5.0, -7.5])
    assert out["angular_acceleration"] == pytest.approx([-2.5, 2.5, -1.5])
    up = call("quadrotor_control_step", formulas="upstream", **args)
    assert up["thrust"] == pytest.approx(vertical)
    assert up["torques"] == pytest.approx([-2.5, 5.0, -7.5])
    # Default gains: x/y position (4) and velocity (4) feedback, attitude-rate damping (7).
    out = call("quadrotor_control_step", position=[0.0, 0.0, 0.0], velocity=[0.1, 0.0, 0.0],
               attitude=[0.0, 0.0, 0.0], desired_position=[0.5, 0.0, 0.0],
               angular_velocity=[0.2, 0.0, -0.1])
    assert out["desired_attitude"] == pytest.approx([0.0, math.atan2(4 * 0.5 - 4 * 0.1, 9.81), 0.0])
    assert out["torques"] == pytest.approx([-1.4, 25 * out["desired_attitude"][1], 0.7])
    # PythonRobotics defines such gains but never applies them: upstream mode has none.
    up = call("quadrotor_control_step", position=[0.0, 0.0, 0.0], velocity=[0.1, 0.0, 0.0],
              attitude=[0.0, 0.0, 0.0], desired_position=[0.5, 0.0, 0.0],
              angular_velocity=[0.2, 0.0, -0.1], formulas="upstream")
    assert up["desired_attitude"] == [0.0, 0.0, 0.0] and up["torques"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.0])
@pytest.mark.parametrize("acc", [[0.3, -0.2, 0.0], [4.0, -6.0, 2.0]])
def test_quadrotor_desired_tilt_produces_the_desired_acceleration(call, yaw, acc):
    args = dict(position=[0.0] * 3, velocity=[0.0] * 3, attitude=[0.0, 0.0, yaw],
                desired_position=[0.0] * 3, desired_acceleration=acc, desired_yaw=yaw)
    out = call("quadrotor_control_step", **args)
    assert out["desired_attitude"][2] == yaw
    # Ground truth: once at the desired attitude, the thrust commanded there (vertical
    # part g + az) accelerates the vehicle exactly along `acc`, at any tilt and heading.
    there = call("quadrotor_control_step", **{**args, "attitude": out["desired_attitude"]})
    got = _zyx(*out["desired_attitude"]) @ [0.0, 0.0, there["thrust"] / 0.2] - [0.0, 0.0, 9.81]
    assert got == pytest.approx(acc, abs=1e-12)
    assert there["torques"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    up = call("quadrotor_control_step", formulas="upstream", **args)
    roll, pitch, _ = up["desired_attitude"]
    wrong = _zyx(roll, pitch, yaw) @ [0.0, 0.0, up["thrust"] / 0.2] - [0.0, 0.0, 9.81]
    if yaw == 0.0:  # small-angle only: close for a gentle manoeuvre, far off for a hard one
        assert np.abs(wrong - acc).max() < (0.01 if acc[0] < 1.0 else 5.0)
        assert np.abs(wrong - acc).max() > (1e-4 if acc[0] < 1.0 else 1.0)
    else:  # upstream's pitch sign error
        assert np.abs(wrong[:2] - acc[:2]).max() > 0.05


# --- rocket landing ---------------------------------------------------------------------

def test_rocket_landing_matches_upstream(rocket):
    assert rocket["ok"] and rocket["converged"] and rocket["reason"] == "ok"
    assert rocket["iterations"] == UPSTREAM_ROCKET_ITERATIONS
    assert rocket["sigma"] == pytest.approx(UPSTREAM_ROCKET_SIGMA, rel=1e-6)
    assert rocket["X"][7] == pytest.approx(UPSTREAM_ROCKET_X_MID, rel=1e-5, abs=1e-6)
    assert rocket["U"][7] == pytest.approx(UPSTREAM_ROCKET_U_MID, rel=1e-5, abs=1e-6)
    assert rocket["X"][-1][0] == pytest.approx(UPSTREAM_ROCKET_FINAL_MASS, rel=1e-6)


def test_rocket_lands_at_the_target_within_constraints(rocket):
    x, u = np.array(rocket["X"]), np.array(rocket["U"])
    assert x.shape == (ROCKET_K, 14) and u.shape == (ROCKET_K, 3)
    assert rocket["time"][0] == 0.0 and rocket["time"][-1] == pytest.approx(rocket["sigma"])
    eps = 1e-6
    # Boundary conditions: given start (attitude free), upright touchdown at the origin.
    assert x[0, :7] == pytest.approx(ROCKET_X0[:7], abs=eps)
    assert x[0, 11:] == pytest.approx(ROCKET_X0[11:], abs=eps)
    assert x[-1, 1:] == pytest.approx([0, 0, 0, -0.1, 0, 0, 1, 0, 0, 0, 0, 0, 0], abs=eps)
    assert u[-1, 1:] == pytest.approx([0.0, 0.0], abs=eps)
    # Mass only decreases and stays above dry; the rocket stays above ground in the cone.
    assert np.all(np.diff(x[:, 0]) < 0) and x[-1, 0] >= 2.2
    assert np.all(x[:, 1] >= -eps)
    assert np.all(np.hypot(x[:, 2], x[:, 3]) <= x[:, 1] / math.tan(math.radians(20)) + eps)
    assert np.all(np.linalg.norm(x[:, 11:], axis=1) <= math.radians(60) + eps)
    assert np.linalg.norm(x[:, 7:11], axis=1) == pytest.approx(np.ones(ROCKET_K), abs=2e-2)
    # Thrust magnitude and gimbal limits.
    thrust = np.linalg.norm(u, axis=1)
    assert np.all(thrust <= 5.0 + eps) and np.all(thrust >= 0.3 - 1e-3)
    assert np.all(np.hypot(u[:, 1], u[:, 2]) <= math.tan(math.radians(20)) * u[:, 0] + eps)
    assert rocket["nu_norm"] < 1e-7 and rocket["delta_norm"] < 1e-3


def test_rocket_trajectory_obeys_the_nonlinear_dynamics(rocket):
    """Re-integrate the 6-DoF model independently (rotation-matrix form) from node 0."""
    from scipy.integrate import solve_ivp

    x, u, t = np.array(rocket["X"]), np.array(rocket["U"]), np.array(rocket["time"])

    def rhs(time, s):
        thrust = np.array([np.interp(time, t, u[:, i]) for i in range(3)])  # first-order hold
        m, v, (q0, q1, q2, q3), w = s[0], s[4:7], s[7:11], s[11:14]
        body_to_inertial = np.array([
            [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)]])
        omega = np.array([[0, -w[0], -w[1], -w[2]], [w[0], 0, w[2], -w[1]],
                          [w[1], -w[2], 0, w[0]], [w[2], w[1], -w[0], 0]])
        torque = np.cross([-0.01, 0.0, 0.0], thrust)
        return np.concatenate(([-0.01 * np.linalg.norm(thrust)], v,
                               [-1.0, 0.0, 0.0] + body_to_inertial @ thrust / m,
                               0.5 * omega @ s[7:11], torque / 0.01))

    sol = solve_ivp(rhs, (0.0, t[-1]), x[0], t_eval=t, rtol=1e-9, atol=1e-11, max_step=t[1] / 4)
    assert sol.success
    assert sol.y.T == pytest.approx(x, abs=5e-3)
    assert sol.y[1:4, -1] == pytest.approx([0.0, 0.0, 0.0], abs=5e-3)  # it really lands


def test_rocket_landing_stops_cleanly(call):
    # Out of iterations: the last iterate is returned, flagged as not converged.
    out = call("rocket_landing", initial_state=ROCKET_X0, nodes=ROCKET_K, max_iterations=3)
    assert out["ok"] and not out["converged"] and out["iterations"] == 3
    assert "did not converge within 3 iterations" in out["reason"]
    assert out["sigma"] == pytest.approx(UPSTREAM_ROCKET_SIGMA_3_ITERATIONS, rel=1e-6)
    assert out["nu_norm"] > 1e-7
    # Start below the glide-slope cone: the first sub-problem is infeasible.
    low = [3.0, 0.2, 3.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    out = call("rocket_landing", initial_state=low, nodes=6, max_iterations=5)
    assert not out["ok"] and not out["converged"] and out["iterations"] == 0
    assert "iteration 1" in out["reason"] and "infeasible" in out["reason"]
    assert len(out["X"]) == len(out["U"]) == 6  # the initial guess
    out = call("rocket_landing", initial_state=ROCKET_X0, nodes=6, max_iterations=0)
    assert not out["ok"] and out["reason"] == "no iterations were run"


# --- bipedal planner ------------------------------------------------------------------------

def test_bipedal_upstream_mode_matches_upstream(call):
    out = call("bipedal_planner", footsteps=FOOTSTEPS, walk_primitive="upstream",
               com_integration="upstream")
    assert len(out["com_trajectory"]) == len(out["time"]) == 50
    for index, com in UPSTREAM_BIPED_COM.items():
        assert out["com_trajectory"][index] == pytest.approx(com, abs=1e-12)
    assert np.array(out["reference_footsteps"]) == pytest.approx(np.array(UPSTREAM_BIPED_REF),
                                                                 abs=1e-12)
    assert np.array(out["modified_footsteps"]) == pytest.approx(np.array(UPSTREAM_BIPED_ACT),
                                                                abs=1e-12)


def test_bipedal_straight_walk_is_the_same_in_both_modes(call):
    steps = [[0.0, 0.2, 0.0], [0.3, 0.2, 0.0], [0.3, 0.2, 0.0], [0.0, 0.2, 0.0]]
    assert call("bipedal_planner", footsteps=steps) == \
        call("bipedal_planner", footsteps=steps, walk_primitive="upstream")


def test_bipedal_default_com_is_the_exact_pendulum_solution(call):
    com0, z_c, t_sup, foot = [0.02, 0.1, 0.01, -0.05], 0.8, 0.8, [0.01, -0.02]
    tc = math.sqrt(z_c / 9.8)

    def exact(t):  # x'' = (g / z_c) * (x - p), in closed form
        ch, sh = math.cosh(t / tc), math.sinh(t / tc)
        return [foot[0] + (com0[0] - foot[0]) * ch + tc * com0[1] * sh,
                (com0[0] - foot[0]) / tc * sh + com0[1] * ch,
                foot[1] + (com0[2] - foot[1]) * ch + tc * com0[3] * sh,
                (com0[2] - foot[1]) / tc * sh + com0[3] * ch]

    args = dict(footsteps=FOOTSTEPS[:1], com_state=com0, initial_foot=foot)
    out = call("bipedal_planner", **args)
    assert out["final_com_state"] == pytest.approx(exact(t_sup), abs=1e-12)
    for t, com in zip(out["time"], out["com_trajectory"], strict=True):
        assert com == pytest.approx(exact(t)[::2], abs=1e-12)
    # PythonRobotics' explicit Euler lags it, and converges to it as the step shrinks.
    gaps = []
    for time_split in (100, 1000, 10000):
        euler = call("bipedal_planner", com_integration="upstream", time_split=time_split,
                     **args)
        gaps.append(np.abs(np.array(euler["final_com_state"]) - exact(t_sup)).max())
    assert gaps[0] > 0.01 and gaps[1] < gaps[0] / 5 and gaps[2] < gaps[1] / 5
    # Same sample times in both modes; over a whole walk the feet land ~1.5 cm apart.
    walk = call("bipedal_planner", footsteps=FOOTSTEPS)
    euler = call("bipedal_planner", footsteps=FOOTSTEPS, com_integration="upstream")
    assert walk["time"] == euler["time"]
    gap = np.abs(np.array(walk["modified_footsteps"]) - np.array(euler["modified_footsteps"]))
    assert 0.005 < gap.max() < 0.03


def _rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [[c * p[0] - s * p[1], s * p[0] + c * p[1]] for p in points]


def test_bipedal_default_is_invariant_under_rotation_of_the_walk(call):
    """Ground truth for the corrected walk primitive: turning the whole walk by an angle
    (headings, initial CoM state) must turn the plan by the same angle."""
    angle = 0.6
    steps = [[0.0, 0.2, 0.0], [0.3, 0.2, 0.0], [0.25, 0.2, 0.0], [0.3, 0.2, 0.0], [0.0, 0.2, 0.0]]
    turned = [[fx, fy, angle] for fx, fy, _ in steps]
    com0 = [0.0, 0.1, 0.01, -0.05]
    (x, y), (vx, vy) = _rotate([[com0[0], com0[2]]], angle)[0], _rotate([[com0[1], com0[3]]], angle)[0]

    def run(mode):
        base = call("bipedal_planner", footsteps=steps, com_state=com0, walk_primitive=mode)
        rot = call("bipedal_planner", footsteps=turned, com_state=[x, vx, y, vy],
                   walk_primitive=mode)
        com_gap = np.abs(np.array(_rotate(base["com_trajectory"], angle))
                         - np.array(rot["com_trajectory"])).max()
        feet = [f[:2] for f in base["modified_footsteps"]]
        foot_gap = np.abs(np.array(_rotate(feet, angle))
                          - np.array(rot["modified_footsteps"])[:, :2]).max()
        return com_gap, foot_gap

    com_gap, foot_gap = run("corrected")
    assert com_gap < 1e-12 and foot_gap < 1e-12
    com_gap, foot_gap = run("upstream")  # upstream rotates the terminal velocity twice
    assert com_gap > 1e-3 and foot_gap > 1e-3


def test_bipedal_walk_is_physically_sensible(call):
    out = call("bipedal_planner", footsteps=FOOTSTEPS)
    com = np.array(out["com_trajectory"])
    ref, mod = np.array(out["reference_footsteps"]), np.array(out["modified_footsteps"])
    assert len(ref) == len(mod) == len(FOOTSTEPS) + 1
    assert out["time"] == sorted(out["time"]) and out["time"][-1] < 5 * 0.8
    # The CoM keeps moving forward, until it brakes to a stop on the last (zero) stride.
    assert np.all(np.diff(com[:40, 0]) > -1e-9) and np.diff(com[40:, 0]).min() > -2e-3
    assert np.abs(mod[:, :2] - ref[:, :2]).max() < 0.06  # footsteps are only nudged
    # The CoM stays between the feet: within a step width of the support foot's side.
    assert com[:, 1].min() > mod[:, 1].min() - 0.05 and com[:, 1].max() < mod[:, 1].max() + 0.05
    assert math.dist(com[-1], ref[-1, :2]) < 0.2  # and ends near the last footstep
    # Stateless chaining: planning the first two steps gives the same prefix.
    head = call("bipedal_planner", footsteps=FOOTSTEPS[:2])
    assert head["com_trajectory"] == out["com_trajectory"][:20]
    assert head["final_com_state"][0] == pytest.approx(com[19, 0], abs=0.05)


# --- malformed arguments ----------------------------------------------------------------------

@pytest.mark.parametrize(("name", "kwargs"), [
    ("inverted_pendulum_lqr", dict(state=[0.0, 0.0, 0.3])),
    ("inverted_pendulum_lqr", dict(state=[0.0, 0.0, math.nan, 0.0])),
    ("inverted_pendulum_lqr", dict(state=X0, r=0.0)),
    ("inverted_pendulum_lqr", dict(state=X0, q_diag=[1.0, 1.0])),
    ("inverted_pendulum_lqr", dict(state=X0, q_diag=[1.0, -1.0, 1.0, 0.0])),
    ("inverted_pendulum_lqr", dict(state=X0, bar_length=0.0)),
    ("inverted_pendulum_lqr", dict(state=X0, riccati="scipy")),
    ("inverted_pendulum_mpc", dict(state=X0, horizon=0)),
    ("inverted_pendulum_mpc", dict(state=X0, max_force=-1.0)),
    ("inverted_pendulum_mpc", dict(state=X0, dt=0.0)),
    ("inverted_pendulum_simulate", dict(controller="pid")),
    ("inverted_pendulum_simulate", dict(sim_time=0.0)),
    ("inverted_pendulum_simulate", dict(time_loop="float")),
    ("inverted_pendulum_simulate", dict(initial_state=[0.0])),
    ("quintic_trajectory_3d", dict(start_pos=[0.0, 0.0], goal_pos=[1.0, 1.0, 1.0], duration=1.0)),
    ("quintic_trajectory_3d", dict(start_pos=[0.0] * 3, goal_pos=[1.0] * 3, duration=0.0)),
    ("quintic_trajectory_3d", dict(start_pos=[0.0] * 3, goal_pos=[1.0] * 3, duration=1.0,
                                   samples=1)),
    ("quadrotor_control_step", dict(position=[0.0] * 2, velocity=[0.0] * 3, attitude=[0.0] * 3,
                                    desired_position=[0.0] * 3)),
    ("quadrotor_control_step", dict(position=[0.0] * 3, velocity=[0.0] * 3, attitude=[0.0] * 3,
                                    desired_position=[0.0] * 3, mass=0.0)),
    ("quadrotor_control_step", dict(position=[0.0] * 3, velocity=[0.0] * 3, attitude=[0.0] * 3,
                                    desired_position=[0.0] * 3, formulas="mine")),
    ("quadrotor_simulate", dict(waypoints=[[0.0, 0.0, 1.0]])),
    ("quadrotor_simulate", dict(waypoints=[[0.0, 0.0], [1.0, 1.0]])),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, dt=0.0)),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, laps=0)),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, inertia=[1.0, 0.0, 1.0])),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, initial_attitude=[0.0, 0.0])),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, initial_attitude=[0.0, math.nan, 0.0])),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, position_gains=[1.0, 1.0])),
    ("quadrotor_simulate", dict(waypoints=WAYPOINTS, formulas="fixed")),
    ("quadrotor_control_step", dict(position=[0.0] * 3, velocity=[0.0] * 3, attitude=[0.0] * 3,
                                    desired_position=[0.0] * 3,
                                    attitude_rate_gains=[1.0, math.inf, 1.0])),
    ("rocket_landing", dict(initial_state=ROCKET_X0[:13])),
    ("rocket_landing", dict(initial_state=ROCKET_X0, final_state=[0.0] * 3)),
    ("rocket_landing", dict(initial_state=ROCKET_X0, nodes=2)),
    ("rocket_landing", dict(initial_state=ROCKET_X0, dry_mass=3.5)),
    ("rocket_landing", dict(initial_state=ROCKET_X0, min_thrust=6.0)),
    ("rocket_landing", dict(initial_state=ROCKET_X0, max_iterations=-1)),
    ("rocket_landing", dict(initial_state=ROCKET_X0, glideslope=2.0)),
    ("bipedal_planner", dict(footsteps=[])),
    ("bipedal_planner", dict(footsteps=[[0.3, 0.2]])),
    ("bipedal_planner", dict(footsteps=FOOTSTEPS, com_state=[0.0, 0.0])),
    ("bipedal_planner", dict(footsteps=FOOTSTEPS, z_c=0.0)),
    ("bipedal_planner", dict(footsteps=FOOTSTEPS, time_split=0)),
    ("bipedal_planner", dict(footsteps=FOOTSTEPS, a=0.0, b=0.0)),
    ("bipedal_planner", dict(footsteps=FOOTSTEPS, walk_primitive="kajita")),
    ("bipedal_planner", dict(footsteps=FOOTSTEPS, com_integration="euler")),
])
def test_malformed_arguments_raise(call, name, kwargs):
    with pytest.raises(ValueError):
        call(name, **kwargs)
