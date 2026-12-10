"""Figures, animations and the GaP graph of the path-tracking examples.

    python examples/path-tracking/make.py

Every result is produced by calling the registered tools (``ex.call``) or by
running the graph with ``gap run``; nothing is drawn from made-up data. The
only thing this script adds is the plant: the step tools return a command,
and the kinematic bicycle / unicycle below applies it for one period.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

# The problems here are tiny; BLAS threads only cost time (set before numpy loads).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import ex  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402

IMG = ex.out_dir(__file__)
README = HERE / "README.md"
README_EN = HERE / "README.en.md"

# One car for every path controller (each tool has its own upstream default
# wheelbase, so the vehicle is always passed explicitly).
KMH = 1.0 / 3.6
SPEED = 10.0 * KMH
VEHICLE = dict(wheelbase=2.5, max_steer=math.pi / 4)
WAYPOINTS = [[0.0, 0.0], [20.0, -6.0], [38.0, 6.0], [55.0, 2.0], [62.0, -14.0],
             [45.0, -24.0], [25.0, -20.0]]
START = [0.0, 2.0, 0.0, 0.0]            # 2 m to the left of the path, at rest
SIMULATED = ["pure_pursuit", "stanley", "rear_wheel_feedback", "lqr_steer", "lqr_speed_steer"]
COLORS = dict(zip([*SIMULATED, "mpc_speed_steer"],
                  [ex.BLUE, ex.ORANGE, ex.GREEN, ex.RED, ex.PURPLE, ex.GREY], strict=True))


def bicycle(state, steer, accel, dt, wheelbase):
    """Rear-axle kinematic bicycle, one Euler step (the model of the tools)."""
    x, y, yaw, v = state
    return [x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt,
            yaw + v / wheelbase * math.tan(steer) * dt, v + accel * dt]


def cross_track(points, path):
    """Distance [m] of each point from the path polyline."""
    p, c = np.asarray(points)[:, :2], np.asarray(path)
    a, d = c[:-1], np.diff(c, axis=0)
    out = np.empty(len(p))
    for i, q in enumerate(p):
        t = np.clip(((q - a) * d).sum(1) / (d * d).sum(1), 0.0, 1.0)
        out[i] = np.sqrt((((a + t[:, None] * d) - q) ** 2).sum(1).min())
    return out


def car(x, y, yaw, length=4.0, width=1.8, rear=0.75):
    """Outline of a car whose rear axle is at ``(x, y)``."""
    body = np.array([[-rear, -width / 2], [length - rear, -width / 2],
                     [length - rear, width / 2], [-rear, width / 2], [-rear, -width / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    return (body @ np.array([[c, s], [-s, c]]) + [x, y]).T


# --------------------------------------------------------------------------
# Path controllers on one reference path
# --------------------------------------------------------------------------

def reference(ds=0.1):
    return ex.call("curve-paths.cubic_spline", waypoints=WAYPOINTS, ds=ds)


def run_mpc(course, start, max_time=80.0, dt=0.2):
    """Close the loop around ``mpc_speed_steer``: ``simulate`` does not cover
    it. The speed profile brakes over the last 10 m so the car stops at the
    goal (with a constant target speed nothing would)."""
    path, n = course["path"], len(course["path"])
    step = course["s"][1] - course["s"][0]
    profile = [min(SPEED, 0.4 * (n - 1 - i) * step) for i in range(n)]
    state, memory, t = list(start), {}, 0.0
    rows, times, predicted = [state], [0.0], []
    while t < max_time:
        out = ex.call("path-tracking.mpc_speed_steer", state=state, path=path, yaw=course["yaw"],
                      speed_profile=profile, path_step=step, dt=dt, **VEHICLE, **memory)
        if not out["ok"]:
            raise RuntimeError(out["reason"])
        memory = dict(last_target_index=out["target_index"], prev_accel=out["accel_sequence"],
                      prev_steer=out["steer_sequence"])
        predicted.append(out["predicted"])
        state = bicycle(state, out["steer"], out["accel"], dt, VEHICLE["wheelbase"])
        t += dt
        rows.append(state)
        times.append(t)
        if math.dist(state[:2], path[-1]) <= 0.5 and abs(state[3]) <= 0.5 * KMH:
            break
    return dict(trajectory=rows, time=times, predicted=predicted,
                reached_goal=math.dist(state[:2], path[-1]) <= 0.5)


def controllers():
    """Six controllers, one path, the same start 2 m beside it."""
    course = reference()
    runs = {}
    for name in SIMULATED:
        runs[name] = ex.call("path-tracking.simulate", controller=name, path=course["path"],
                             yaw=course["yaw"], curvature=course["curvature"],
                             initial_state=START, target_speed=SPEED, **VEHICLE)
    runs["mpc_speed_steer"] = run_mpc(course, START)
    for name, run in runs.items():
        run["error"] = cross_track(run["trajectory"], course["path"])
        late = run["error"][np.asarray(run["time"]) >= 15.0]
        run["late"] = float(late.max())
        print(f"{name:20s} reached={run['reached_goal']}  t_end={run['time'][-1]:5.1f} s  "
              f"max error after 15 s={run['late']:.2f} m  "
              f"rms={math.sqrt(float(np.mean(run['error'] ** 2))):.2f} m  "
              f"final v={run['trajectory'][-1][3]:.2f} m/s  "
              f"stop {math.dist(run['trajectory'][-1][:2], course['path'][-1]):.2f} m from the end")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(*ex.xy(course["path"]), "--", color="black", lw=1)
    ax.plot(*ex.xy(WAYPOINTS), "x", color="black", ms=5)
    for name, run in runs.items():
        ax.plot(*ex.xy(run["trajectory"]), color=COLORS[name], lw=1.3)
    ax.plot(*START[:2], "o", color="black", ms=5)
    ex.equal(ax, "trajectories (start 2 m beside the path, at rest)")

    ax = axes[0, 1]
    ax.plot(*ex.xy(course["path"]), "--", color="black", lw=1, label="reference (cubic_spline)")
    for name, run in runs.items():
        ax.plot(*ex.xy(run["trajectory"]), color=COLORS[name], lw=1.5, label=name)
    ax.plot(*START[:2], "o", color="black", ms=5)
    ex.equal(ax, "the first 30 m")
    ax.set_xlim(-1, 30)
    ax.set_ylim(-8.5, 10.5)
    ax.legend(fontsize=7, loc="upper right", ncol=2)

    ax = axes[1, 0]
    for name, run in runs.items():
        ax.plot(run["time"], run["error"], color=COLORS[name], lw=1.3,
                label=f"{name}: {run['late']:.2f} m max after 15 s")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("distance from the path [m]")
    ax.set_title("cross-track error")
    ax.set_xlim(0, 60)
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    for name, run in runs.items():
        ax.plot(run["time"], [s[3] for s in run["trajectory"]], color=COLORS[name], lw=1.3)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("speed [m/s]")
    ax.set_title("speed (lqr_speed_steer and MPC slow down at the end)")
    ax.set_xlim(0, 60)
    ex.savefig(fig, IMG / "controllers.png")

    # Animation: one panel per controller, same clock.
    names = list(runs)
    t_end = max(run["time"][-1] for run in runs.values())
    clock = np.linspace(0.0, t_end, 30)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.13, wspace=0.08, hspace=0.42)
    artists = []
    for ax, name in zip(axes.flat, names, strict=True):
        ax.plot(*ex.xy(course["path"]), "--", color="black", lw=0.8)
        trail, = ax.plot([], [], color=COLORS[name], lw=1.6)
        body, = ax.plot([], [], color="black", lw=1.2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-5, 68)
        ax.set_ylim(-31, 12)
        ax.grid(False)
        artists.append((trail, body, ax))
    for ax in axes[1]:
        ax.set_xlabel("x [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("y [m]")

    def update(i):
        for (trail, body, ax), name in zip(artists, names, strict=True):
            run = runs[name]
            k = min(int(np.searchsorted(run["time"], clock[i])), len(run["time"]) - 1)
            x, y, yaw, v = run["trajectory"][k]
            trail.set_data(*ex.xy(run["trajectory"][:k + 1]))
            body.set_data(*car(x, y, yaw))
            ax.set_title(f"{name}\nt={run['time'][k]:2.0f} s  v={v:.1f} m/s  "
                         f"error {run['error'][k]:.2f} m", fontsize=8)

    ex.save_gif(fig, update, len(clock), IMG / "controllers.gif", fps=6)
    return course, runs


def one_step(course):
    """What a single call returns, and how the steering command depends on
    the lateral offset (the laws saturate; the LQR feedback wraps)."""
    state = [12.0, -4.2, -0.1, SPEED]
    veh = dict(target_speed=SPEED, **VEHICLE)
    pp = ex.call("path-tracking.pure_pursuit", state=state, path=course["path"], **veh)
    st = ex.call("path-tracking.stanley", state=state, path=course["path"], yaw=course["yaw"],
                 **veh)
    mpc = ex.call("path-tracking.mpc_speed_steer", state=state, path=course["path"],
                  yaw=course["yaw"], path_step=course["s"][1] - course["s"][0], **veh)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(*ex.xy(course["path"]), "--", color="black", lw=1, label="reference")
    ax.plot(*car(*state[:3]), color="black", lw=1.2)
    ax.plot(*state[:2], "o", color="black", ms=4)
    ax.plot([state[0], pp["target_point"][0]], [state[1], pp["target_point"][1]], ":",
            color=COLORS["pure_pursuit"], lw=1)
    ax.plot(*pp["target_point"], "o", color=COLORS["pure_pursuit"], ms=7,
            label=f"pure_pursuit target_point (lookahead {pp['lookahead']:.2f} m), "
                  f"steer {math.degrees(pp['steer']):+.0f} deg")
    ax.plot(*course["path"][st["target_index"]], "s", color=COLORS["stanley"], ms=6,
            label=f"stanley target_index (error {st['cross_track_error']:+.2f} m), "
                  f"steer {math.degrees(st['steer']):+.0f} deg")
    ax.plot(*ex.xy(mpc["predicted"]), "-o", color=COLORS["mpc_speed_steer"], ms=3, lw=1.2,
            label=f"mpc_speed_steer predicted ({len(mpc['predicted']) - 1} steps of 0.2 s), "
                  f"steer {math.degrees(mpc['steer']):+.0f} deg")
    ex.equal(ax, "one call from the same state")
    ax.set_xlim(8, 24)
    ax.set_ylim(-8, 1.5)
    ax.legend(fontsize=7, loc="upper right", frameon=True)

    # Steering command against lateral offset on a straight path (heading aligned).
    xs = np.arange(-10.0, 60.01, 0.5)
    line = dict(path=[[float(x), 0.0] for x in xs], yaw=[0.0] * len(xs),
                curvature=[0.0] * len(xs))
    offsets = np.arange(-8.0, 8.01, 0.25)
    curves = {name: [] for name in COLORS}
    wrapped = []                         # lqr_steer with PythonRobotics' wrapped feedback
    for off in offsets:
        s = [20.0, float(off), 0.0, SPEED]
        curves["pure_pursuit"].append(
            ex.call("path-tracking.pure_pursuit", state=s, path=line["path"], **veh)["steer"])
        curves["stanley"].append(
            ex.call("path-tracking.stanley", state=s, path=line["path"], yaw=line["yaw"],
                    **veh)["steer"])
        curves["rear_wheel_feedback"].append(
            ex.call("path-tracking.rear_wheel_feedback", state=s, **line, **veh)["steer"])
        for name in ("lqr_steer", "lqr_speed_steer"):
            # Steady offset: the previous errors equal the current ones.
            first = ex.call(f"path-tracking.{name}", state=s, **line, **veh)
            curves[name].append(ex.call(
                f"path-tracking.{name}", state=s, **line, **veh,
                prev_cross_track_error=first["cross_track_error"],
                prev_heading_error=first["heading_error"])["steer"])
        wrapped.append(ex.call(
            "path-tracking.lqr_steer", state=s, **line, **veh, feedback="upstream",
            prev_cross_track_error=first["cross_track_error"],
            prev_heading_error=first["heading_error"])["steer"])
    mpc_offsets = offsets[::2]
    for off in mpc_offsets:
        out = ex.call("path-tracking.mpc_speed_steer", state=[20.0, float(off), 0.0, SPEED],
                      path=line["path"], yaw=line["yaw"], path_step=0.5, **veh)
        curves["mpc_speed_steer"].append(out["steer"] if out["ok"] else float("nan"))
    ax = axes[1]
    styles = {"pure_pursuit": dict(lw=4, alpha=0.45), "lqr_speed_steer": dict(ls="--", lw=2.2),
              "mpc_speed_steer": dict(ls=":", lw=2.2)}
    for name, values in curves.items():
        x = mpc_offsets if name == "mpc_speed_steer" else offsets
        ax.plot(x, np.degrees(values), color=COLORS[name], label=name,
                **styles.get(name, dict(lw=1.5)))
    ax.plot(offsets, np.degrees(wrapped), color="black", ls="-.", lw=1.2,
            label="lqr_steer, feedback='upstream'")
    ax.set_xlabel("lateral offset from a straight path [m] (positive = left of it)")
    ax.set_ylabel("steer command [deg] (positive = left)")
    ax.set_title("steer against offset at 10 km/h, heading along the path")
    ax.legend(fontsize=7, loc="upper right", frameon=True)
    ex.savefig(fig, IMG / "one_step.png")
    flips = [float(o) for o, a, b in zip(offsets[1:], wrapped, wrapped[1:], strict=False)
             if a * b < 0 and abs(o) > 1]
    same = max(abs(a - b) for o, a, b in zip(offsets, curves["lqr_steer"], wrapped, strict=True)
               if abs(o) <= 5.0)
    print(f"lqr_steer feedback='upstream' changes sign between offsets {flips}; "
          f"largest difference from the default within 5 m: {same:.1e} rad")

    # The consequence in closed loop: the same start with both feedback modes.
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.plot(*ex.xy(course["path"]), "--", color="black", lw=1, label="reference")
    for mode, color in (("saturate", ex.BLUE), ("upstream", ex.RED)):
        out = ex.call("path-tracking.simulate", controller="lqr_steer", path=course["path"],
                      yaw=course["yaw"], curvature=course["curvature"], lqr_feedback=mode,
                      initial_state=[0.0, 3.0, 0.0, 0.0], target_speed=SPEED, **VEHICLE)
        ax.plot(*ex.xy(out["trajectory"]), color=color, lw=1.6,
                label=f"lqr_feedback='{mode}': reached_goal={out['reached_goal']}, "
                      f"max error {out['max_cross_track_error']:.1f} m")
        print(f"lqr_steer from 3 m, lqr_feedback={mode}: reached={out['reached_goal']} "
              f"({out['reason']}), max error {out['max_cross_track_error']:.2f} m, "
              f"rms {out['rms_cross_track_error']:.2f} m")
    ax.plot(0.0, 3.0, "o", color="black", ms=5)
    ex.equal(ax, "simulate(controller='lqr_steer') from 3 m beside the path, at rest")
    ax.set_ylim(-52, 22)
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    ex.savefig(fig, IMG / "lqr_wrap.png")


# --------------------------------------------------------------------------
# move_to_pose
# --------------------------------------------------------------------------

def move_to_pose():
    goal = [10.0, 10.0, math.pi / 2]
    starts = [[0.0, 0.0, 0.0], [18.0, 2.0, math.pi], [2.0, 18.0, -1.0],
              [19.0, 16.0, math.pi / 2], [10.0, 3.0, 0.0]]
    colors = [ex.BLUE, ex.ORANGE, ex.GREEN, ex.RED, ex.PURPLE]
    dt = 0.01
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    for start, color in zip(starts, colors, strict=True):
        pose, rows, speeds = list(start), [list(start)], []
        for _ in range(3000):
            out = ex.call("path-tracking.move_to_pose", pose=pose, goal=goal)
            if out["at_goal"]:
                break
            speeds.append(out["v"])
            pose = [pose[0] + out["v"] * math.cos(pose[2]) * dt,
                    pose[1] + out["v"] * math.sin(pose[2]) * dt, pose[2] + out["omega"] * dt]
            rows.append(pose)
        reverse = speeds[0] < 0
        label = (f"from ({start[0]:.0f}, {start[1]:.0f}): {len(speeds) * dt:.2f} s, final heading "
                 f"{math.degrees(pose[2]):.0f} deg" + (", in reverse" if reverse else ""))
        print("move_to_pose", label, "at_goal:", out["at_goal"])
        ax.plot(*ex.xy(rows), color=color, lw=1.6, label=label)
        ax.annotate("", xy=(start[0] + 1.6 * math.cos(start[2]), start[1] + 1.6 * math.sin(start[2])),
                    xytext=start[:2], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
        ax.plot(*start[:2], "o", color=color, ms=5)
        axes[1].plot(np.arange(len(speeds)) * dt, speeds, color=color, lw=1.4)
    ax.annotate("", xy=(goal[0], goal[1] + 2.0), xytext=goal[:2],
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax.plot(*goal[:2], "*", color="black", ms=12, label="goal pose (heading 90 deg)")
    ex.equal(ax, "move_to_pose from five start poses (arrows: heading)")
    ax.set_ylim(-9.5, 20)
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("v command [m/s]")
    axes[1].set_title("linear velocity command (default gains, limit 15 m/s)")
    ex.savefig(fig, IMG / "move_to_pose.png")


# --------------------------------------------------------------------------
# Dynamic Window Approach
# --------------------------------------------------------------------------

# The scene of PythonRobotics' dynamic_window_approach.py.
DWA_OBSTACLES = [[-1.0, -1.0], [0.0, 2.0], [4.0, 2.0], [5.0, 4.0], [5.0, 5.0], [5.0, 6.0],
                 [5.0, 9.0], [8.0, 9.0], [7.0, 9.0], [8.0, 10.0], [9.0, 11.0], [12.0, 13.0],
                 [12.0, 12.0], [15.0, 15.0], [13.0, 13.0]]
DWA_GOAL = [10.0, 10.0]


def dwa_drive(max_steps=1000, **options):
    state, dt = [0.0, 0.0, math.pi / 8, 0.0, 0.0], 0.1
    rows, plans = [state], []
    out = {}
    for _ in range(max_steps):
        out = ex.call("path-tracking.dynamic_window", state=state, goal=DWA_GOAL,
                      obstacles=DWA_OBSTACLES, dt=dt, **options)
        if not out["found"] or out["at_goal"]:
            break
        plans.append(out["trajectory"])
        yaw = state[2] + out["omega"] * dt
        state = [state[0] + out["v"] * math.cos(yaw) * dt, state[1] + out["v"] * math.sin(yaw) * dt,
                 yaw, out["v"], out["omega"]]
        rows.append(state)
    return rows, plans, out


def dynamic_window():
    rows, plans, last = dwa_drive()
    print(f"dynamic_window: {len(plans)} steps, at_goal={last['at_goal']}, "
          f"final distance {math.dist(rows[-1][:2], DWA_GOAL):.2f} m")
    radius = 1.0

    def scene(ax):
        for ox, oy in DWA_OBSTACLES:
            ax.plot(ox, oy, "s", color="black", ms=5)
        ax.plot(*DWA_GOAL, "*", color=ex.RED, ms=12)
        ax.set_xlim(-2.5, 16)
        ax.set_ylim(-2.5, 16)
        ex.equal(ax)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    scene(ax)
    ax.plot(*ex.xy(rows), color=ex.BLUE, lw=2, label="driven")
    for k in range(0, len(plans), 25):
        ax.plot(*ex.xy(plans[k]), color=ex.ORANGE, lw=1.4,
                label="trajectory of the chosen command (3 s)" if k == 0 else None)
        ax.add_patch(plt.Circle(rows[k][:2], radius, fill=False, color=ex.GREY, lw=0.8))
    blocked = ex.call("path-tracking.dynamic_window", state=[0.0] * 5, goal=[5.0, 0.0],
                      obstacles=[[0.5, 0.0], [0.0, 0.5], [-0.5, 0.0], [0.0, -0.5]])
    print("dynamic_window boxed in:", {k: blocked[k] for k in ("found", "v", "omega", "reason")})
    ax.set_title(f"dynamic_window: {len(plans)} steps of 0.1 s to at_goal")
    ax.legend(fontsize=7, loc="lower right", frameon=True)
    t = np.arange(len(rows)) * 0.1
    ax = axes[1]
    ax.plot(t, [r[3] for r in rows], color=ex.BLUE, label="v [m/s]")
    ax.plot(t, [r[4] for r in rows], color=ex.ORANGE, label="omega [rad/s]")
    ax.set_xlabel("time [s]")
    ax.set_title("commands (max_accel 0.2 m/s², max_speed 1 m/s)")
    ax.legend(fontsize=8)
    ex.savefig(fig, IMG / "dynamic_window.png")

    idx = ex.frame_indices(len(plans), 50)
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    scene(ax)
    ax.grid(False)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2)
    plan, = ax.plot([], [], color=ex.ORANGE, lw=2)
    body = plt.Circle((0, 0), radius, fill=False, color="black", lw=1.2)
    ax.add_patch(body)
    nose, = ax.plot([], [], color="black", lw=1.2)
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        x, y, yaw, v, omega = rows[k]
        trail.set_data(*ex.xy(rows[:k + 1]))
        plan.set_data(*ex.xy(plans[k]))
        body.center = (x, y)
        nose.set_data([x, x + radius * math.cos(yaw)], [y, y + radius * math.sin(yaw)])
        title.set_text(f"dynamic_window step {k}: v={plans[k][-1][3]:.2f} m/s, "
                       f"omega={plans[k][-1][4]:+.2f} rad/s")

    ex.save_gif(fig, update, len(idx), IMG / "dynamic_window.gif", fps=10)


# --------------------------------------------------------------------------
# C/GMRES nonlinear MPC (no path: a reference state)
# --------------------------------------------------------------------------

# [x, y, yaw, v]; the first is the start of PythonRobotics' cgmres_nmpc.py.
CGMRES_STARTS = [[-4.5, -2.5, math.pi / 4, -1.0], [5.0, -5.0, 3.0, 0.5], [0.0, 5.0, 0.0, 0.0]]
CGMRES_WHEELBASE = 0.25                 # the tools' default (a small robot)
# PythonRobotics' solver and demo clock (see SKILL.md, "upstream modes").
CGMRES_UPSTREAM = dict(gmres_update="upstream", steer_gradient="upstream", time_scale=10.0)


def embed_block(name: str, text: str, readme: Path = README) -> None:
    """Replace the block between ``<!-- NAME -->`` and ``<!-- /NAME -->`` in
    ``readme`` so numbers that depend on the tools are regenerated with the
    figures."""
    start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
    body = readme.read_text(encoding="utf-8")
    if start not in body or end not in body:
        raise ValueError(f"{readme} has no {start} ... {end} block")
    head, rest = body.split(start, 1)
    readme.write_text(f"{head}{start}\n{text}\n{end}{rest.split(end, 1)[1]}", encoding="utf-8")
    print(f"embedded block '{name}' in {readme.relative_to(ex.REPO)}")


def arrow(ax, pose, color, length=0.9, lw=1.5):
    ax.annotate("", xy=(pose[0] + length * math.cos(pose[2]), pose[1] + length * math.sin(pose[2])),
                xytext=pose[:2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))


def cgmres():
    """Every number of this section goes into the figure and into the README
    block ``cgmres:results``; nothing about the outcome is written by hand."""
    colors = [ex.BLUE, ex.ORANGE, ex.GREEN]
    modes = {"default": {}, "upstream": CGMRES_UPSTREAM}
    runs = {mode: [ex.call("path-tracking.cgmres_simulate", initial_state=s, **options)
                   for s in CGMRES_STARTS] for mode, options in modes.items()}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    rows = ["| start `[x, y, yaw, v]` | mode | `ok` | `reached` | `position_error` [m] "
            "| final speed [m/s] | `recoveries` / `escapes` / `restarts` | `max_f_norm` |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mode, ax in zip(modes, axes, strict=False):
        for start, run, color in zip(CGMRES_STARTS, runs[mode], colors, strict=True):
            name = f"[{start[0]:.1f}, {start[1]:.1f}, {start[2]:.2f}, {start[3]:.1f}]"
            end = (f"{run['position_error']:.2f} m off" if run["ok"]
                   else f"ok=False after {run['steps']} steps")
            print(f"cgmres_simulate {mode:8s} {name}: ok={run['ok']} reached={run['reached']} "
                  f"position_error={run['position_error']:.3f} max_f_norm={run['max_f_norm']:.3f} "
                  f"reason={run['reason']}")
            ax.plot(*ex.xy(run["trajectory"]), color=color, lw=1.6)
            ax.plot(*start[:2], "o", color=color, ms=5)
            arrow(ax, start, color)
            ax.plot(*run["final_state"][:2], "s" if run["ok"] else "X", color=color, ms=6)
            axes[2].semilogy(
                run["time"], [max(math.hypot(x, y), 1e-4) for x, y, *_ in run["trajectory"]],
                color=color, lw=1.5, ls="-" if mode == "default" else "--",
                label=f"{mode} from ({start[0]:.1f}, {start[1]:.1f}): {end}")
            rows.append(
                f"| `{name}` | {mode} | `{run['ok']}` | `{run['reached']}` "
                f"| {run['position_error']:.3f} | {run['final_state'][3]:+.3f} "
                f"| {run['recoveries']} / {run['escapes']} / {run['restarts']} "
                f"| {run['max_f_norm']:.3f} |")
        arrow(ax, [0.0, 0.0, 0.0], "black", lw=2)
        ax.plot(0, 0, "*", color="black", ms=12)
        ex.equal(ax, f"cgmres_simulate, {mode} arguments" if mode == "default" else
                 "gmres_update / steer_gradient = 'upstream',\ntime_scale=10")
        ax.set_xlim(-6.5, 7.5)
        ax.set_ylim(-6.5, 6)
    axes[2].axhline(0.1, color="black", lw=0.8, ls=":")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("distance to the reference [m]")
    axes[2].set_ylim(5e-4, 2e3)
    axes[2].set_title("solid: default, dashed: upstream (dotted: 0.1 m)")
    axes[2].legend(fontsize=6.5, loc="upper right", frameon=True)
    ex.savefig(fig, IMG / "cgmres.png")
    # The table is the same in both READMEs; the sentences under it are not.
    rows_en = list(rows)
    for mode, label, label_en in (("default", "既定の引数", "Default arguments"),
                                  ("upstream", "上流モード", "Upstream mode")):
        done = [run for run in runs[mode] if run["ok"]]
        errors = [run["position_error"] for run in done]
        reached = sum(run["reached"] for run in runs[mode])
        rows += ["", f"{label}：{len(runs[mode])} 本のうち `ok: True` が {len(done)} 本、"
                     f"`reached: True` が {reached} 本。"
                     + (f"`ok: True` の走行の `position_error` は "
                        f"{min(errors):.3f}〜{max(errors):.3f} m。" if errors else "")]
        rows_en += ["", f"{label_en}: of {len(runs[mode])} runs, {len(done)} returned `ok: True` "
                        f"and {reached} returned `reached: True`."
                        + (f" The `position_error` of the `ok: True` runs is "
                           f"{min(errors):.3f} to {max(errors):.3f} m." if errors else "")]

    # The same closed loop through the step tool, keeping each prediction.
    state, solution, n = list(CGMRES_STARTS[0]), None, 700
    states, predicted, notes = [state], [], []
    for k in range(1, n + 1):
        out = ex.call("path-tracking.cgmres_nmpc", state=state, time=k * 0.01, solution=solution)
        if not out["ok"]:
            raise RuntimeError(out["reason"])
        solution = out["solution"]
        predicted.append(out["predicted"])
        notes.append((out["horizon_dt"] * (len(out["predicted"]) - 1), out["f_norm"],
                      out["recovery"]))
        x, y, yaw, v = state
        state = [x + 0.01 * v * math.cos(yaw), y + 0.01 * v * math.sin(yaw),
                 yaw + 0.01 * v / CGMRES_WHEELBASE * math.sin(out["steer"]), v + 0.01 * out["accel"]]
        states.append(state)
    same = runs["default"][0]["trajectory"][n // 10]
    gap = max(abs(a - b) for a, b in zip(state, same, strict=True))
    seen = sorted({r for _, _, r in notes})
    print(f"cgmres_nmpc loop of {n} steps: state {[round(c, 3) for c in state]}, "
          f"{gap:.1e} from cgmres_simulate's row at the same time; recovery values: {seen}")
    rows += ["", f"`cgmres_nmpc` を {n} 回（{n * 0.01:.0f} 秒ぶん）呼んだ閉ループの状態と、"
                 f"`cgmres_simulate` の同じ時刻の行との差は最大 {gap:.1e}。"
                 f"この間に返った `recovery` の値：{', '.join(f'`{r}`' for r in seen)}。"]
    rows_en += ["", f"The state of a closed loop that calls `cgmres_nmpc` {n} times "
                    f"({n * 0.01:.0f} seconds) differs from `cgmres_simulate`'s row at the same "
                    f"time by at most {gap:.1e}. The `recovery` values returned along the way: "
                    f"{', '.join(f'`{r}`' for r in seen)}."]
    embed_block("cgmres:results", "\n".join(rows))
    if README_EN.exists():
        embed_block("cgmres:results", "\n".join(rows_en), README_EN)

    idx = ex.frame_indices(n, 50)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(0, 0, "*", color="black", ms=12)
    trail, = ax.plot([], [], color=ex.BLUE, lw=1.8)
    plan, = ax.plot([], [], "-o", color=ex.ORANGE, lw=1.4, ms=2.5)
    body, = ax.plot([], [], color="black", lw=1.2)
    xs, ys = ex.xy(states)
    ax.set_xlim(min(xs) - 0.8, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 0.9)
    ex.equal(ax)
    ax.grid(False)
    title = ax.set_title("", fontsize=9)

    def update(i):
        k = idx[i]
        x, y, yaw, v = states[k]
        trail.set_data(xs[:k + 1], ys[:k + 1])
        plan.set_data(*ex.xy(predicted[k]))
        body.set_data(*car(x, y, yaw, length=0.4, width=0.24, rear=0.08))
        title.set_text(f"cgmres_nmpc t={k * 0.01:4.2f} s: v={v:+.2f} m/s, "
                       f"horizon {notes[k][0]:.2f} s")

    ex.save_gif(fig, update, len(idx), IMG / "cgmres_nmpc.gif", fps=10)


# --------------------------------------------------------------------------
# GaP graph: check a controller with a rollout, fall back, then drive
# --------------------------------------------------------------------------

GRAPH_START = [0.0, 3.0, 0.0, 0.0]      # 3 m beside the path, at rest
TIME_BUDGET = 60.0                      # the drive has to be over within this [s]


def build_graph(out: Path) -> Path:
    """``spline`` turns waypoints into path/yaw/curvature. ``check_lqr`` rolls
    ``lqr_speed_steer`` out with ``simulate`` under a time budget (``max_time``).
    On this coarsely sampled path it does not make it: its upstream speed plan
    crawls at 1 km/h over the last 40 path points, 20 m here. ``simulate``
    then reports ``reached_goal: False`` and the conditional edge tries pure
    pursuit instead.
    The controller that passed is then run by the ``drive`` script, which
    loops over the step tool and brakes at the goal."""
    vehicle = {"target_speed": SPEED, **VEHICLE}
    course = {"path": Ref("spline.path"), "yaw": Ref("spline.yaw"),
              "curvature": Ref("spline.curvature")}
    sg = Subgraph(name="track_sg")
    sg.add_node("spline", type="tool", tool="curve-paths.cubic_spline",
                inputs={"waypoints": WAYPOINTS, "ds": 0.5})
    # Node order only matters for the picture: the fallback branch on the top row.
    controllers_ = (("lqr", "lqr_speed_steer"), ("pp", "pure_pursuit"))
    for name, controller in controllers_:
        sg.add_node(f"check_{name}", type="tool", tool="path-tracking.simulate",
                    inputs={"controller": controller, **course, "initial_state": GRAPH_START,
                            "max_time": TIME_BUDGET, **vehicle})
    for name, controller in controllers_:
        sg.add_node(f"drive_{name}", type="script", script="scripts/drive.py",
                    inputs={"controller": controller, **course, "initial_state": GRAPH_START,
                            **vehicle})
    for name in ("drove_lqr", "no_controller", "drove_pp"):
        sg.add_exit(name)
        sg.add_edge(name, "END")
    sg.add_edge("drive_lqr", "drove_lqr")
    sg.add_edge("drive_pp", "drove_pp")
    sg.set_on_error("error")                       # a raise anywhere -> "error" exit
    sg.add_edge("START", "spline")
    sg.add_edge("spline", "check_lqr")
    # simulate reports a failed rollout as reached_goal=False, it does not raise.
    sg.add_conditional_edges("check_lqr", {"True": "drive_lqr", "False": "check_pp"},
                             router_field="reached_goal")
    sg.add_conditional_edges("check_pp", {"True": "drive_pp", "False": "no_controller"},
                             router_field="reached_goal")

    wf = Workflow(name="check_then_drive",
                  description="Spline through waypoints, validate a steering controller with "
                              "a closed-loop rollout (LQR, falling back to pure pursuit), "
                              "then run the control loop with the step tool.")
    wf.add_subgraph(sg)
    wf.add_node("track", type="subgraph", ref="track_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "track")
    wf.add_conditional_edges(
        "track", {"drove_lqr": "done", "drove_pp": "done", "no_controller": "abort",
                  "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran, failed=ex.errored(trace))
    ex.embed_mermaid(README, "check_then_drive", wf_json)
    print("nodes that ran:", ran)

    course = ex.node_output(trace, "track_sg.spline")
    lqr = ex.node_output(trace, "track_sg.check_lqr")
    pp = ex.node_output(trace, "track_sg.check_pp")
    drive = ex.node_output(trace, "track_sg.drive_pp")
    short = math.dist(lqr["trajectory"][-1][:2], course["path"][-1])
    print(f"check_lqr reached_goal={lqr['reached_goal']} ({lqr['reason']}), {short:.1f} m short "
          f"at {lqr['trajectory'][-1][3]:.2f} m/s after {lqr['time'][-1]:.1f} s; "
          f"check_pp reached_goal={pp['reached_goal']} after {pp['time'][-1]:.1f} s, "
          f"final v={pp['trajectory'][-1][3]:.2f}; "
          f"drive_pp stopped={drive['stopped']}, {drive['final_distance']:.2f} m from the end "
          f"at {drive['final_speed']:.2f} m/s after {drive['time'][-1]:.1f} s")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.plot(*ex.xy(course["path"]), "--", color="black", lw=1, label="spline: reference")
    ax.plot(*ex.xy(drive["trajectory"]), color=ex.BLUE, lw=2,
            label=f"drive_pp: stopped={drive['stopped']}, "
                  f"{drive['final_distance']:.2f} m from the end")
    ax.plot(*lqr["trajectory"][-1][:2], "X", color=ex.RED, ms=9,
            label=f"check_lqr after {lqr['time'][-1]:.0f} s: reached_goal={lqr['reached_goal']}, "
                  f"{short:.1f} m short")
    ax.plot(*GRAPH_START[:2], "o", color="black", ms=5)
    ex.equal(ax, "run of the graph (start 3 m beside the path)")
    ax.set_ylim(-40, 10)
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    ax = axes[1]
    ax.plot(lqr["time"], [s[3] for s in lqr["trajectory"]], color=ex.RED, lw=1.4,
            label="check_lqr (simulate, lqr_speed_steer): out of time")
    ax.plot(pp["time"], [s[3] for s in pp["trajectory"]], color=ex.GREY, lw=1.4,
            label="check_pp (simulate): constant target speed")
    ax.plot(drive["time"], [s[3] for s in drive["trajectory"]], color=ex.BLUE, lw=2,
            label="drive_pp (script): target speed ramped down")
    ax.axvline(TIME_BUDGET, color="black", lw=0.8, ls=":")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("speed [m/s]")
    ax.set_title(f"speed (dotted: max_time = {TIME_BUDGET:.0f} s)")
    ax.legend(fontsize=7, loc="center", frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")


if __name__ == "__main__":
    COURSE, _ = controllers()
    one_step(COURSE)
    move_to_pose()
    dynamic_window()
    graph_example()
    cgmres()
