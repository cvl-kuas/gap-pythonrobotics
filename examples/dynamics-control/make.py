"""Figures, animations and the GaP graph of the dynamics-control examples.

    python examples/dynamics-control/make.py

Every curve is produced by calling the registered tools (``ex.call``) or by
running the graph with ``gap run``; nothing is drawn from made-up data.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import ex  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from gap.builder import Subgraph, Workflow  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

IMG = ex.out_dir(__file__)
D = "dynamics-control."
X0 = [0.0, 0.0, 0.3, 0.0]                     # [x, x_dot, theta, theta_dot]: 0.3 rad tilt
BAR = 2.0                                     # default bar_length [m]


# --------------------------------------------------------------------------
# Inverted pendulum: LQR, MPC, closed-loop simulation
# --------------------------------------------------------------------------

def pendulum():
    runs = {
        "LQR": dict(controller="lqr"),
        "MPC": dict(controller="mpc"),
        "MPC, max_force=10": dict(controller="mpc", max_force=10.0),
        "LQR, q_diag=[1, 1, 1, 0]": dict(controller="lqr", q_diag=[1.0, 1.0, 1.0, 0.0]),
    }
    out = {k: ex.call(D + "inverted_pendulum_simulate", initial_state=X0, sim_time=5.0, **kw)
           for k, kw in runs.items()}
    styles = {"LQR": (ex.BLUE, "-"), "MPC": (ex.ORANGE, "--"),
              "MPC, max_force=10": (ex.GREEN, "-"), "LQR, q_diag=[1, 1, 1, 0]": (ex.PURPLE, "-")}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
    for name, o in out.items():
        s = np.array(o["states"])
        color, ls = styles[name]
        axes[0].plot(o["time"], s[:, 2], ls, color=color, label=name)
        axes[1].plot(o["time"], s[:, 0], ls, color=color)
        axes[2].step(o["time"][:-1], o["inputs"], ls, color=color, where="post")
        print(f"pendulum {name}: stabilised={o['stabilised']} final x={o['final_state'][0]:.3f}"
              f" max|u|={np.abs(o['inputs']).max():.2f}")
    for ax, label in zip(axes, ["pole angle theta [rad]", "cart position x [m]", "force u [N]"],
                         strict=True):
        ax.set_xlabel("time [s]")
        ax.set_title(label)
    axes[0].legend(fontsize=7, frameon=True)
    fig.suptitle("inverted_pendulum_simulate from a 0.3 rad tilt", y=1.02)
    ex.savefig(fig, IMG / "pendulum.png")

    # One-step tools: the MPC's predicted horizon, and the LQR force for the same state.
    lqr = ex.call(D + "inverted_pendulum_lqr", state=X0)
    plans = {"unbounded": ex.call(D + "inverted_pendulum_mpc", state=X0),
             "max_force=10": ex.call(D + "inverted_pendulum_mpc", state=X0, max_force=10.0)}
    bad = ex.call(D + "inverted_pendulum_mpc", state=X0, max_force=3.0, max_angle=0.6)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    t = np.arange(31) * 0.1
    for (name, p), color in zip(plans.items(), (ex.ORANGE, ex.GREEN), strict=True):
        axes[0].plot(t, np.array(p["predicted"])[:, 2], "-", color=color, label=f"MPC {name}")
        axes[1].step(t[:-1], p["inputs"], "-", color=color, where="post",
                     label=f"MPC {name}: u = {p['u']:.2f} N")
    axes[1].plot(0, lqr["u"], "o", color=ex.BLUE, ms=7, label=f"LQR: u = {lqr['u']:.2f} N")
    axes[0].set_title("inverted_pendulum_mpc: predicted pole angle [rad]")
    axes[1].set_title("planned force over the horizon [N]")
    for ax in axes:
        ax.set_xlabel("time into the horizon [s]")
        ax.legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "pendulum_mpc.png")
    print("lqr", lqr, "| mpc u", {k: round(v["u"], 3) for k, v in plans.items()},
          "| max_force=3, max_angle=0.6:", bad["ok"], bad["reason"])

    # Animation: LQR above, force-limited MPC below.
    pair = [("LQR", ex.BLUE), ("MPC, max_force=10", ex.GREEN)]
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 4.6), sharex=True)
    fig.subplots_adjust(hspace=0.35)
    art = []
    for ax, (name, color) in zip(axes, pair, strict=True):
        ax.axhline(0.0, color="black", lw=1)
        cart = Rectangle((0, 0), 0.5, 0.25, color=ex.GREY)
        ax.add_patch(cart)
        pole, = ax.plot([], [], "-", color=color, lw=3)
        ball, = ax.plot([], [], "o", color=color, ms=9)
        force = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color=ex.RED, lw=1.8))
        label = ax.set_title("", fontsize=9)
        ax.set_xlim(-3.2, 1.6)
        ax.set_ylim(-0.25, 2.6)
        ax.set_aspect("equal")
        ax.set_ylabel("height [m]")
        art.append((name, cart, pole, ball, force, label))
    axes[1].set_xlabel("x [m]")

    def update(i):
        for name, cart, pole, ball, force, label in art:
            o = out[name]
            x, _, th, _ = o["states"][i]
            u = o["inputs"][min(i, len(o["inputs"]) - 1)]
            cart.set_xy((x - 0.25, 0.0))
            tip = (x + BAR * math.sin(th), 0.25 + BAR * math.cos(th))
            pole.set_data([x, tip[0]], [0.25, tip[1]])
            ball.set_data([tip[0]], [tip[1]])
            force.xy = (x + u / 10.0, 0.125)          # arrow: 1 m per 10 N
            force.set_position((x, 0.125))
            label.set_text(f"{name}:  t = {o['time'][i]:.1f} s,  u = {u:+.1f} N")

    ex.save_gif(fig, update, len(out["LQR"]["time"]), IMG / "pendulum.gif", fps=10)


# --------------------------------------------------------------------------
# Quintic segments and the quadrotor
# --------------------------------------------------------------------------

WAYPOINTS = [[-5.0, -5.0, 5.0], [5.0, -5.0, 5.0], [5.0, 5.0, 5.0], [-5.0, 5.0, 5.0]]


def quintic():
    q = dict(start_pos=[1.0, -2.0, 0.5], goal_pos=[4.0, 3.0, 2.0], duration=3.0,
             start_vel=[0.5, 0.1, -0.2], goal_vel=[0.0, 1.0, 0.3],
             start_acc=[0.2, 0.0, 0.1], goal_acc=[-0.4, 0.3, 0.0])
    out = ex.call(D + "quintic_trajectory_3d", samples=101, **q)
    rest = ex.call(D + "quintic_trajectory_3d", start_pos=WAYPOINTS[0], goal_pos=WAYPOINTS[1],
                   duration=5.0, samples=101)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.2), sharex="row")
    rows = [(rest, None, "rest to rest\n[-5, -5, 5] to [5, -5, 5], 5 s"),
            (out, q, "boundary velocity and\nacceleration given (dots), 3 s")]
    for r, (o, bounds, note) in enumerate(rows):
        for c, (key, unit, lo, hi) in enumerate([("positions", "m", "start_pos", "goal_pos"),
                                                 ("velocities", "m/s", "start_vel", "goal_vel"),
                                                 ("accelerations", "m/s^2", "start_acc", "goal_acc")]):
            data = np.array(o[key])
            for k, (axis, color) in enumerate(zip("xyz", (ex.BLUE, ex.ORANGE, ex.GREEN), strict=True)):
                axes[r, c].plot(o["time"], data[:, k], color=color, label=axis)
                if bounds:
                    axes[r, c].plot([0, o["time"][-1]], [bounds[lo][k], bounds[hi][k]], "o",
                                    color=color, ms=5)
            axes[r, c].set_title(f"{key} [{unit}]", fontsize=9)
        axes[r, 0].set_ylabel(note, fontsize=8)
        axes[r, 0].legend(fontsize=7, ncol=3)
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    fig.subplots_adjust(hspace=0.3)
    ex.savefig(fig, IMG / "quintic.png")
    print("quintic rest-to-rest x coefficients", np.round(rest["coefficients"][0], 4))


def quadrotor():
    sims = {f: ex.call(D + "quadrotor_simulate", waypoints=WAYPOINTS, laps=1, formulas=f)
            for f in ("corrected", "upstream")}
    colors = {"corrected": ex.BLUE, "upstream": ex.ORANGE}
    names = {"corrected": "default", "upstream": 'formulas="upstream"'}
    loop = np.array(WAYPOINTS + WAYPOINTS[:1])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    axes[0].plot(loop[:, 0], loop[:, 1], "--", color=ex.GREY, lw=1, label="waypoint loop")
    axes[0].plot(*ex.xy(sims["corrected"]["reference"]), ":", color="black", lw=1,
                 label="quintic reference")
    for f, o in sims.items():
        p, ref = np.array(o["positions"]), np.array(o["reference"])
        axes[0].plot(p[:, 0], p[:, 1], "-", color=colors[f], lw=1.6, label=names[f])
        axes[1].plot(o["time"], p[:, 2], "-", color=colors[f], label=names[f])
        # positions[k] is compared with reference[k + 1], its target at that instant
        err = np.linalg.norm(p[:-1] - ref[1:], axis=1)
        axes[2].plot(o["time"][:-1], err, "-", color=colors[f],
                     label=f"{names[f]}: max {o['max_tracking_error']:.2f} m")
        print(f"quadrotor {f}: steps={len(p)} max_tracking_error={o['max_tracking_error']:.3f}"
              f" max_altitude_error={o['max_altitude_error']:.3f} z in"
              f" [{p[:, 2].min():.3f}, {p[:, 2].max():.3f}]")
    axes[0].legend(fontsize=7, frameon=True, loc="center")
    ex.equal(axes[0], "top view")
    axes[1].axhline(5.0, color="black", ls=":", lw=1)
    axes[1].set_title("altitude z [m] (reference: 5 m)")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(fontsize=7, frameon=True)
    axes[2].set_ylim(0, 0.68)
    axes[2].set_title("distance to the reference [m]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(fontsize=7, frameon=True, loc="upper left")
    ex.savefig(fig, IMG / "quadrotor.png")

    # quadrotor_control_step: hover command at increasing roll, both formula sets.
    rolls = np.radians(np.arange(0, 71, 2.5))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for f in ("corrected", "upstream"):
        cmd = [ex.call(D + "quadrotor_control_step", position=[0, 0, 5], velocity=[0, 0, 0],
                       attitude=[float(r), 0.0, 0.0], desired_position=[0, 0, 5], formulas=f)
               for r in rolls]
        thrust = np.array([c["thrust"] for c in cmd])
        axes[0].plot(np.degrees(rolls), thrust, color=colors[f], label=names[f])
        axes[1].plot(np.degrees(rolls), thrust * np.cos(rolls), color=colors[f], label=names[f])
        print(f"control_step {f}: thrust at 0/30/60/70 deg =",
              np.round(thrust[[0, 12, 24, 28]], 3), "roll torque at 30 deg", cmd[12]["torques"][0])
    axes[1].axhline(0.2 * 9.81, color="black", ls=":", lw=1)
    axes[1].text(1, 0.2 * 9.81 * 0.985, "weight m*g", fontsize=7, va="top")
    axes[0].set_title("quadrotor_control_step: thrust command [N]")
    axes[1].set_title("its vertical part, thrust * cos(roll) [N]")
    for ax in axes:
        ax.set_xlabel("roll of the attitude passed in [deg]")
        ax.legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "quadrotor_thrust.png")

    # Animation: both flights in 3D beside their altitude.
    n = min(len(o["time"]) for o in sims.values())
    idx = ex.frame_indices(n, 40)
    fig = plt.figure(figsize=(7.0, 3.3))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    alt = fig.add_subplot(1, 2, 2)
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], "--", color=ex.GREY, lw=1)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_zlim(4.6, 5.2)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_zticks([4.6, 4.8, 5.0, 5.2])
    ax.tick_params(labelsize=7, pad=0)
    ax.view_init(elev=22, azim=-60)
    alt.axhline(5.0, color="black", ls=":", lw=1)
    alt.set_xlim(0, 20.5)
    alt.set_ylim(4.6, 5.2)
    alt.set_xlabel("time [s]")
    alt.set_title("altitude z [m]", fontsize=9)
    fig.subplots_adjust(left=0.0, right=0.97, bottom=0.17, top=0.86, wspace=0.22)
    art = {}
    for f, o in sims.items():
        trail, = ax.plot([], [], [], "-", color=colors[f], lw=1.3)
        body, = ax.plot([], [], [], "o", color=colors[f], ms=7)
        curve, = alt.plot([], [], "-", color=colors[f], label=names[f])
        art[f] = (np.array(o["positions"]), trail, body, curve)
    alt.legend(fontsize=7, frameon=True, loc="lower right")
    sup = fig.suptitle("")

    def update(i):
        k = idx[i]
        for f, (p, trail, body, curve) in art.items():
            trail.set_data_3d(p[:k + 1, 0], p[:k + 1, 1], p[:k + 1, 2])
            body.set_data_3d([p[k, 0]], [p[k, 1]], [p[k, 2]])
            curve.set_data(sims[f]["time"][:k + 1], p[:k + 1, 2])
        sup.set_text(f"quadrotor_simulate: t = {sims['corrected']['time'][k]:.1f} s")

    ex.save_gif(fig, update, len(idx), IMG / "quadrotor.gif", fps=10)


# --------------------------------------------------------------------------
# Rocket powered landing
# --------------------------------------------------------------------------

#: PythonRobotics' Rocket_Model_6DoF(default_rng(1)).x_init: [m, r(3), v(3), q(4), w(3)], x up.
ROCKET_X0 = [3.0, 3.5118216247002567, 1.8018547853037412, -1.423361549121465,
             -0.5256752764313781, -0.7323648944478784, 0.5309167975026243,
             0.9842020571646299, 0.008114660461966598, 0.17055103449491799,
             -0.04682742349532914, 0.0, 0.034622925524024545, -0.3298259597980053]


def body_to_inertial(q):
    """Rotation matrix of a scalar-first unit quaternion (body -> inertial)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rocket():
    out = ex.call(D + "rocket_landing", initial_state=ROCKET_X0, nodes=30)
    X, U, t = np.array(out["X"]), np.array(out["U"]), np.array(out["time"])
    r = X[:, 1:4]
    R = [body_to_inertial(q) for q in X[:, 7:11]]
    axis = np.array([m[:, 0] for m in R])                 # body x axis (thrust axis), inertial
    thrust = np.array([m @ u for m, u in zip(R, U, strict=True)])
    mag = np.linalg.norm(U, axis=1)
    tilt = np.degrees(np.arccos(np.clip(axis[:, 0], -1, 1)))
    gimbal = np.degrees(np.arccos(np.clip(U[:, 0] / mag, -1, 1)))
    print(f"rocket: ok={out['ok']} converged={out['converged']} sigma={out['sigma']:.3f}"
          f" iterations={out['iterations']} nu_norm={out['nu_norm']:.1e}"
          f" final mass={X[-1, 0]:.3f} max tilt={tilt.max():.1f} max gimbal={gimbal.max():.1f}"
          f" thrust in [{mag.min():.2f}, {mag.max():.2f}] final r={np.round(r[-1], 4)}"
          f" final speed={np.linalg.norm(X[-1, 4:7]):.4f}")

    def scene(ax):
        # inertial x is up: plot (y, z) on the ground plane and x vertically
        ax.plot(r[:, 1], r[:, 2], 0 * r[:, 0], "-", color=ex.GREY, lw=1, alpha=0.6)
        ax.plot([0], [0], [0], "*", color=ex.RED, ms=12)
        ax.set_xlim(-0.5, 2.0)
        ax.set_ylim(-1.75, 0.75)
        ax.set_zlim(0, 3.8)
        ax.set_box_aspect([2.5, 2.5, 3.8])
        ax.set_xlabel("y [-]")
        ax.set_ylabel("z [-]")
        ax.set_zlabel("x (up) [-]")
        ax.tick_params(labelsize=7, pad=0)
        ax.view_init(elev=14, azim=-62)

    def parts(k, body=0.45, scale=0.12):
        """End points of the body line and of the exhaust line at node k."""
        a, b = r[k] - 0.5 * body * axis[k], r[k] + 0.5 * body * axis[k]
        flame = a - scale * thrust[k]                     # exhaust leaves opposite the thrust
        return a, b, flame

    fig = plt.figure(figsize=(10.5, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    scene(ax)
    ax.plot(r[:, 1], r[:, 2], r[:, 0], "-", color=ex.GREY, lw=1)
    for k in range(0, len(r), 3):
        a, b, flame = parts(k)
        ax.plot([a[1], b[1]], [a[2], b[2]], [a[0], b[0]], "-", color=ex.BLUE, lw=2.5)
        ax.plot([a[1], flame[1]], [a[2], flame[2]], [a[0], flame[0]], "-", color=ex.ORANGE, lw=1.5)
    ax.set_title(f"rocket_landing: converged={out['converged']}, {out['iterations']} iterations,\n"
                 f"time of flight {out['sigma']:.2f} (body blue, exhaust orange)", fontsize=8)
    right = fig.add_subplot(2, 2, 2)
    right.plot(t, mag, "-o", color=ex.ORANGE, ms=3)
    for lim in (0.3, 5.0):
        right.axhline(lim, color=ex.GREY, ls="--", lw=1)
    right.set_title("thrust magnitude |U| (limits 0.3 and 5)", fontsize=8)
    low = fig.add_subplot(2, 2, 4)
    low.plot(t, tilt, "-", color=ex.BLUE, label="tilt from vertical")
    low.plot(t, gimbal, "-", color=ex.GREEN, label="gimbal angle (limit 20)")
    low.axhline(20.0, color=ex.GREY, ls="--", lw=1)
    low.set_title("angles [deg]", fontsize=8)
    low.set_xlabel("time [-]")
    low.legend(fontsize=7, frameon=True)
    fig.subplots_adjust(hspace=0.45, wspace=0.12)
    ex.savefig(fig, IMG / "rocket.png")

    fig = plt.figure(figsize=(4.4, 4.8))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    scene(ax)
    trail, = ax.plot([], [], [], "-", color=ex.GREY, lw=1)
    body, = ax.plot([], [], [], "-", color=ex.BLUE, lw=3.5)
    flame, = ax.plot([], [], [], "-", color=ex.ORANGE, lw=2)
    title = ax.set_title("")
    frames = list(range(len(r))) + [len(r) - 1] * 5

    def update(i):
        k = frames[i]
        a, b, f = parts(k)
        trail.set_data_3d(r[:k + 1, 1], r[:k + 1, 2], r[:k + 1, 0])
        body.set_data_3d([a[1], b[1]], [a[2], b[2]], [a[0], b[0]])
        flame.set_data_3d([a[1], f[1]], [a[2], f[2]], [a[0], f[0]])
        title.set_text(f"rocket_landing: t = {t[k]:.2f}, thrust {mag[k]:.2f}, mass {X[k, 0]:.2f}")

    ex.save_gif(fig, update, len(frames), IMG / "rocket.gif", fps=8)


# --------------------------------------------------------------------------
# Biped walking pattern
# --------------------------------------------------------------------------

#: PythonRobotics' demo steps: [stride forward, lateral spacing, heading] per step.
FOOTSTEPS = [[0.0, 0.2, 0.0], [0.3, 0.2, 0.0], [0.3, 0.2, 0.2], [0.3, 0.2, 0.2], [0.0, 0.2, 0.2]]


def foot(ax, x, y, heading, color, alpha=1.0, fill=True):
    c, s = math.cos(heading), math.sin(heading)
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy)
               for dx, dy in ((-0.06, -0.03), (0.06, -0.03), (0.06, 0.03), (-0.06, 0.03))]
    patch = Polygon(corners, closed=True, facecolor=color if fill else "none", edgecolor=color,
                    alpha=alpha, lw=1.5)
    ax.add_patch(patch)
    return patch


def biped():
    out = ex.call(D + "bipedal_planner", footsteps=FOOTSTEPS)
    up = ex.call(D + "bipedal_planner", footsteps=FOOTSTEPS, com_integration="upstream",
                 walk_primitive="upstream")
    ref, mod = out["reference_footsteps"], out["modified_footsteps"]

    def frame(ax):
        ax.set_xlim(-0.15, 1.05)
        ax.set_ylim(-0.12, 0.42)
        ex.equal(ax)

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    for i, (x, y, h) in enumerate(ref):
        foot(ax, x, y, h, ex.GREY, fill=False)
        ax.text(x, y + (0.055 if i % 2 else -0.055), str(i), ha="center", va="center", fontsize=7,
                color=ex.GREY)
    for x, y, h in mod:
        foot(ax, x, y, h, ex.BLUE, alpha=0.55)
    ax.plot([], [], "s", mfc="none", color=ex.GREY, label="reference_footsteps (numbered)")
    ax.plot([], [], "s", color=ex.BLUE, alpha=0.55, label="modified_footsteps")
    ax.plot(*ex.xy(out["com_trajectory"]), "-", color=ex.RED, lw=1.8, label="com_trajectory (default)")
    ax.plot(*ex.xy(up["com_trajectory"]), "--", color=ex.ORANGE, lw=1.3,
            label='com_integration="upstream", walk_primitive="upstream"')
    ax.legend(fontsize=7, frameon=True, loc="upper left")
    frame(ax)
    ax.set_title("bipedal_planner: five steps, the last three turning by 0.2 rad")
    ex.savefig(fig, IMG / "biped.png")
    gap_com = max(math.dist(a, b) for a, b in zip(out["com_trajectory"], up["com_trajectory"],
                                                  strict=True))
    gap_foot = max(math.dist(a[:2], b[:2]) for a, b in zip(mod, up["modified_footsteps"],
                                                           strict=True))
    shift = max(math.dist(a[:2], b[:2]) for a, b in zip(ref, mod, strict=True))
    print(f"biped: samples={len(out['time'])} end t={out['time'][-1]:.2f}"
          f" max reference-to-modified shift={shift:.3f} m,"
          f" default vs upstream: CoM {gap_com:.4f} m, foot {gap_foot:.4f} m")

    # Animation: the support foot of each 0.8 s phase and the CoM swinging over it.
    com, t = out["com_trajectory"], out["time"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for x, y, h in ref:
        foot(ax, x, y, h, ex.GREY, fill=False, alpha=0.6)
    feet = [foot(ax, x, y, h, ex.BLUE, alpha=0.0) for x, y, h in mod]
    trail, = ax.plot([], [], "-", color=ex.RED, lw=1.8)
    dot, = ax.plot([], [], "o", color=ex.RED, ms=8)
    leg, = ax.plot([], [], "-", color="black", lw=1)
    frame(ax)
    title = ax.set_title("")

    def update(i):
        step = min(int(t[i] / 0.8), len(mod) - 1)          # support phase (t_sup = 0.8 s)
        for j, patch in enumerate(feet):
            patch.set_alpha(0.75 if j == step else (0.25 if j < step else 0.0))
        trail.set_data(*ex.xy(com[:i + 1]))
        dot.set_data([com[i][0]], [com[i][1]])
        leg.set_data([mod[step][0], com[i][0]], [mod[step][1], com[i][1]])
        title.set_text(f"bipedal_planner: t = {t[i]:.2f} s, support foot {step}")

    ex.save_gif(fig, update, len(com), IMG / "biped.gif", fps=10)


# --------------------------------------------------------------------------
# GaP graph: size the actuator — balance with a small force limit, and fall
# back to a larger one when the pendulum is not stabilised
# --------------------------------------------------------------------------

SMALL, LARGE = 4.0, 10.0


def build_graph(out: Path) -> Path:
    """``small`` simulates the MPC with a 4 N force limit. Its ``stabilised``
    field routes: ``True`` leaves through ``balanced_small``; ``False`` (not
    settled in the simulated time, or the QP became infeasible) goes on to
    ``large`` with 10 N, which exits ``balanced_large`` or ``too_weak``."""
    common = dict(controller="mpc", initial_state=X0, sim_time=5.0, max_angle=0.6)
    sg = Subgraph(name="balance_sg")
    sg.add_node("small", type="tool", tool="dynamics-control.inverted_pendulum_simulate",
                inputs={**common, "max_force": SMALL})
    sg.add_exit("balanced_small")
    sg.add_node("large", type="tool", tool="dynamics-control.inverted_pendulum_simulate",
                inputs={**common, "max_force": LARGE})
    sg.add_exit("balanced_large")
    sg.add_exit("too_weak")
    sg.set_on_error("error")                       # a raise anywhere -> "error" exit
    sg.add_edge("START", "small")
    # A run that does not settle is a normal result (stabilised=False), not an error.
    sg.add_conditional_edges("small", {"True": "balanced_small", "False": "large"},
                             router_field="stabilised")
    sg.add_conditional_edges("large", {"True": "balanced_large", "False": "too_weak"},
                             router_field="stabilised")
    for name in ("balanced_small", "balanced_large", "too_weak"):
        sg.add_edge(name, "END")

    wf = Workflow(name="size_the_actuator",
                  description="Closed-loop MPC simulation of the cart-pole with a small force "
                              "limit, retried with a larger one when it is not stabilised.")
    wf.add_subgraph(sg)
    wf.add_node("balance", type="subgraph", ref="balance_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "balance")
    wf.add_conditional_edges(
        "balance", {"balanced_small": "done", "balanced_large": "done", "too_weak": "abort",
                    "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "size_the_actuator", wf_json)

    runs = [("small", SMALL, ex.ORANGE), ("large", LARGE, ex.BLUE)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for node, limit, color in runs:
        o = ex.node_output(trace, f"balance_sg.{node}")
        s = np.array(o["states"])
        label = f"{node} (max_force={limit:g}): stabilised={o['stabilised']}"
        axes[0].plot(o["time"], s[:, 2], color=color, label=label)
        axes[1].plot(o["time"], s[:, 0], color=color)
        axes[2].step(o["time"][:-1], o["inputs"], color=color, where="post")
        print(f"graph {node}: ok={o['ok']} stabilised={o['stabilised']} reason={o['reason']}"
              f" final={np.round(o['final_state'], 4)}")
    for ax, label in zip(axes, ["pole angle theta [rad]", "cart position x [m]", "force u [N]"],
                         strict=True):
        ax.set_xlabel("time [s]")
        ax.set_title(label)
    axes[0].legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")
    print("nodes that ran:", ran)


if __name__ == "__main__":
    pendulum()
    quintic()
    quadrotor()
    rocket()
    biped()
    graph_example()
