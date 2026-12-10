"""Figures, animations and the GaP graph of the trajectory-generation examples.

    python examples/trajectory-generation/make.py

Every result is produced by calling the registered tools (``ex.call``) or by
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
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

IMG = ex.out_dir(__file__)
T = "trajectory-generation."

# --------------------------------------------------------------------------
# Frenet optimal trajectory
# --------------------------------------------------------------------------

#: The course and obstacles of PythonRobotics' frenet_optimal_trajectory.py.
COURSE = [[0.0, 0.0], [10.0, -6.0], [20.5, 5.0], [35.0, 6.5], [70.5, 0.0]]
OBSTACLES = [[20.0, 10.0], [30.0, 6.0], [30.0, 8.0], [35.0, 8.0], [50.0, 3.0]]
START = dict(s=0.0, speed=10.0 / 3.6, accel=0.0, d=2.0, d_d=0.0, d_dd=0.0)
RADIUS = 2.0


def next_state(out: dict) -> dict:
    """Index 1 of a plan is the state one ``dt`` later: the next cycle's input."""
    return {"s": out["s"][1], "speed": out["s_d"][1], "accel": out["s_dd"][1],
            "d": out["d"][1], "d_d": out["d_d"][1], "d_dd": out["d_dd"][1]}


def gif_frenet_drive():
    """Replan every cycle (0.2 s) and move to the second sample of the plan."""
    centre = ex.call("curve-paths.cubic_spline", waypoints=COURSE, ds=0.5)["path"]
    state, plans = dict(START), []
    while len(plans) < 200:
        out = ex.call(T + "frenet_optimal", reference=COURSE, obstacles=OBSTACLES,
                      robot_radius=RADIUS, **state)
        if not out["found"]:
            print(f"frenet drive ended after {len(plans)} cycles: {out['reason']}")
            break
        plans.append(out)
        state = next_state(out)
    trail = [p["path"][0] for p in plans]
    print(f"frenet drive: {len(plans)} cycles, s = {plans[-1]['s'][0]:.1f} of "
          f"{plans[-1]['course_length']:.1f} m, speed {plans[0]['speed'][0]:.2f} -> "
          f"{max(p['speed'][0] for p in plans):.2f} m/s (max), candidates "
          f"{plans[0]['n_candidates']}, feasible {min(p['n_feasible'] for p in plans)}"
          f"..{max(p['n_feasible'] for p in plans)}")

    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    ax.plot(*ex.xy(centre), "--", color=ex.GREY, lw=1, label="reference")
    ax.plot(*ex.xy(OBSTACLES), "x", color="black", ms=6, mew=1.6, label="obstacle points")
    plan_line, = ax.plot([], [], "-", color=ex.ORANGE, lw=2.5, label="plan of this cycle")
    trail_line, = ax.plot([], [], "-", color=ex.BLUE, lw=1.5, label="driven")
    body = Circle((0, 0), RADIUS, fc="none", ec=ex.BLUE, lw=1.5)
    ax.add_patch(body)
    ex.equal(ax)
    ax.set_xlim(-4, 74)
    ax.set_ylim(-12, 14)
    ax.legend(loc="lower right", fontsize=7, frameon=True, ncols=2)
    title = ax.set_title("frenet_optimal")
    fig.tight_layout()

    idx = ex.frame_indices(len(plans), 48)

    def update(k):
        i = idx[k]
        plan = plans[i]
        plan_line.set_data(*ex.xy(plan["path"]))
        trail_line.set_data(*ex.xy(trail[:i + 1]))
        body.center = plan["path"][0]
        title.set_text(f"frenet_optimal, cycle {i}: {plan['speed'][0] * 3.6:.0f} km/h, "
                       f"{plan['n_feasible']} of {plan['n_candidates']} candidates feasible")

    ex.save_gif(fig, update, len(idx), IMG / "frenet_drive.gif", fps=9)


def fig_frenet_options():
    """Where the defaults differ from upstream: sampling, collision check, standstill."""
    straight = [[0.0, 0.0], [20.0, 0.0], [40.0, 0.0], [60.0, 0.0]]
    cruise = dict(s=0.0, speed=30.0 / 3.6, accel=0.0, d=0.0)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))

    # sampling: a wall that leaves only the left road edge (d = +7 m) free
    ax = axes[0]
    wall = [[30.0, float(y)] for y in range(-9, 6)]
    scene = dict(reference=straight, obstacles=wall, robot_radius=1.5, **cruise)
    closed = ex.call(T + "frenet_optimal", **scene)
    upstream = ex.call(T + "frenet_optimal", sampling="upstream", **scene)
    for x, y in wall:
        ax.add_patch(Circle((x, y), 1.5, fc="#DDDDDD", ec="none"))
    ax.plot(*ex.xy(wall), "x", color="black", ms=5)
    ax.axhline(0, color=ex.GREY, ls="--", lw=1)
    ax.plot(*ex.xy(closed["path"]), "o-", color=ex.BLUE, ms=3, lw=1.8,
            label=f'sampling="closed": found, ends at d = {closed["d"][-1]:.0f} m '
                  f'({closed["n_feasible"]} of {closed["n_candidates"]} feasible)')
    ax.plot([], [], " ", label=f'sampling="upstream": found={upstream["found"]} '
                               f'({upstream["n_feasible"]} of {upstream["n_candidates"]} feasible)')
    ax.set_ylim(-11, 13.5)
    ex.equal(ax, "sampling: only the left road edge is free")
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    print("sampling:", closed["found"], closed["n_feasible"], closed["n_candidates"], "|",
          upstream["found"], upstream["reason"])

    # collision_check: an obstacle between two samples of the straight path
    ax = axes[1]
    pin = [[10.8, 0.0]]
    scene = dict(reference=straight, obstacles=pin, robot_radius=0.3, **cruise)
    segment = ex.call(T + "frenet_optimal", **scene)
    samples = ex.call(T + "frenet_optimal", collision_check="upstream", **scene)
    ax.add_patch(Circle(pin[0], 0.3, fc="#BBBBBB", ec="black", lw=0.8))
    ax.plot(*ex.xy(samples["path"]), "o-", color=ex.ORANGE, ms=4, lw=1.8,
            label='collision_check="upstream": samples only')
    ax.plot(*ex.xy(segment["path"]), "o-", color=ex.BLUE, ms=4, lw=1.8,
            label='collision_check="segment" (default)')
    ax.set_xlim(4, 18)
    ax.set_ylim(-1.2, 1.6)
    ax.set_aspect("auto")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("collision_check: obstacle between two samples")
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    gap = min(math.dist(p, pin[0]) for p in samples["path"])
    print(f"collision_check: upstream stays on y = {max(abs(p[1]) for p in samples['path']):.2f},"
          f" nearest sample {gap:.2f} m; default ends at d = {segment['d'][-1]:.2f}")

    # standstill: heading at the last (stopped) sample of a stopping trajectory
    ax = axes[2]
    arc = [[30.0 * math.sin(a), 30.0 * (1.0 - math.cos(a))] for a in np.linspace(0.0, 1.2, 19)]
    stop = dict(reference=arc, s=0.0, speed=5.0, accel=0.0, d=1.5, stop_s=20.0,
                longitudinal_mode="merging_and_stopping")
    limit = ex.call(T + "frenet_optimal", **stop)
    snap = ex.call(T + "frenet_optimal", standstill="upstream", **stop)
    ax.plot(snap["time"], np.degrees(snap["yaw"]), "o-", color=ex.ORANGE, ms=4, lw=1.5,
            label='standstill="upstream"')
    ax.plot(limit["time"], np.degrees(limit["yaw"]), "o-", color=ex.BLUE, ms=3, lw=1.5,
            label='standstill="limit" (default)')
    ax.set_xlabel("time [s]")
    ax.set_ylabel("yaw [deg]")
    ax.set_title("standstill: heading of a stopping trajectory")
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    print("standstill: last yaw [deg] limit", np.degrees(limit["yaw"][-2:]).round(1),
          "upstream", np.degrees(snap["yaw"][-2:]).round(1), "final speed", limit["speed"][-1])
    ex.savefig(fig, IMG / "frenet_options.png")


def fig_frenet_frame():
    """The two converters: Frenet states drawn in the plane, and back."""
    ref = ex.call("curve-paths.cubic_spline", waypoints=COURSE[:4], ds=0.5)
    n = len(ref["s"])
    rate = np.gradient(ref["curvature"], ref["s"])
    s_dot = 5.0
    fig, (ax, av) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax.plot(*ex.xy(ref["path"]), "--", color=ex.GREY, lw=1.2, label="reference (d = 0)")
    worst = 0.0
    for d, color in ((3.0, ex.BLUE), (-3.0, ex.ORANGE)):
        states = []
        for k in range(n):
            point = dict(ref_s=ref["s"][k], ref_x=ref["path"][k][0], ref_y=ref["path"][k][1],
                         ref_yaw=ref["yaw"][k], ref_curvature=ref["curvature"][k],
                         ref_curvature_rate=float(rate[k]))
            cart = ex.call(T + "frenet_to_cartesian", s_condition=[ref["s"][k], s_dot, 0.0],
                           d_condition=[d, 0.0, 0.0], **point)
            back = ex.call(T + "cartesian_to_frenet", **cart, **point)
            worst = max(worst, abs(back["d_condition"][0] - d),
                        abs(back["s_condition"][1] - s_dot))
            states.append(cart)
        ax.plot([c["x"] for c in states], [c["y"] for c in states], color=color, lw=1.8,
                label=f"d = {d:+.0f} m")
        for c in states[::8]:
            ax.annotate("", xy=(c["x"] + 2 * math.cos(c["yaw"]), c["y"] + 2 * math.sin(c["yaw"])),
                        xytext=(c["x"], c["y"]),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2})
        av.plot(ref["s"], [c["speed"] for c in states], color=color, lw=1.8,
                label=f"d = {d:+.0f} m")
    av.axhline(s_dot, color=ex.GREY, ls="--", lw=1.2, label="ds/dt = 5 m/s")
    ex.equal(ax, "frenet_to_cartesian: states [s, d] drawn in the plane")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    av.set_xlabel("s along the reference [m]")
    av.set_ylabel("Cartesian speed [m/s]")
    av.set_title("same ds/dt, different speed over the ground")
    av.legend(loc="upper left", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "frenet_frame.png")
    print(f"converter round trip: worst error {worst:.2e}")


# --------------------------------------------------------------------------
# eta^3 trajectory
# --------------------------------------------------------------------------

def fig_eta3():
    """Speed profile along an eta^3 path, and the short-path correction."""
    # eta3_spline_trajectory.py test3()
    demo = dict(
        poses=[[0, 0, 0], [4, 1.5, 0], [5.5, 1.5, 0], [7.4377, 1.8235, 0.6667], [7.8, 4.3, 1.8],
               [5.4581, 5.8064, 3.3416]],
        eta=[[4.27, 4.27, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0], [1.88, 1.88, 0, 0, 0, 0],
             [7, 10, 10, -10, 4, 4], [2.98, 2.98, 0, 0, 0, 0]],
        kappa=[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0.5, 0], [0.5, 0, 0.5, 0]])
    out = ex.call(T + "eta3_trajectory", max_vel=2.0, max_accel=0.5, max_jerk=1.0, dt=0.05, **demo)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
    ax = axes[0]
    pts = np.array(out["path"])
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=out["v"], cmap="viridis", s=8)
    for x, y, yaw in demo["poses"]:
        ax.annotate("", xy=(x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw)), xytext=(x, y),
                    arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.3})
    fig.colorbar(sc, ax=ax, label="speed [m/s]", shrink=0.85)
    ex.equal(ax, f"eta3_trajectory: {out['total_length']:.1f} m in {out['total_time']:.1f} s")

    ax = axes[1]
    ax.plot(out["time"], out["v"], color=ex.BLUE, lw=1.8, label="v [m/s]")
    ax.plot(out["time"], out["omega"], color=ex.ORANGE, lw=1.5, label="omega [rad/s]")
    ax.plot(out["time"], out["a"], color=ex.GREEN, lw=1.2, label="a [m/s$^2$]")
    ax.axhline(2.0, color=ex.BLUE, ls=":", lw=1)
    for sign in (1, -1):
        ax.axhline(sign * 0.5, color=ex.GREEN, ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_title("commands over time (dotted: max_vel, max_accel)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    # a lane change too short to reach max_vel
    ax = axes[2]
    short = dict(poses=[[0, 0, 0], [4, 3.0, 0]], eta=[[3, 3, 0, 0, 0, 0]], max_vel=5.0,
                 max_accel=0.5, max_jerk=1.0, dt=0.02)
    fixed = ex.call(T + "eta3_trajectory", **short)
    up = ex.call(T + "eta3_trajectory", velocity_profile="upstream", **short)
    ax.plot(up["time"], up["v"], color=ex.ORANGE, lw=1.6,
            label=f'velocity_profile="upstream": peak {up["peak_speed"]:.2f} m/s')
    ax.plot(fixed["time"], fixed["v"], color=ex.BLUE, lw=1.8,
            label=f'"corrected" (default): peak {fixed["peak_speed"]:.2f} m/s')
    ax.set_xlabel("time [s]")
    ax.set_ylabel("v [m/s]")
    ax.set_ylim(top=2.3)
    ax.set_title(f"short path ({fixed['total_length']:.2f} m, never reaches max_vel)")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "eta3_trajectory.png")
    dv = np.abs(np.diff(up["v"])).max()
    print(f"eta3 demo: peak {out['peak_speed']}, sections {np.round(out['section_times'], 2)}; "
          f"short: upstream min v {min(up['v']):.2f}, largest jump {dv:.2f}, "
          f"corrected min v {min(fixed['v']):.2f}, T {fixed['total_time']:.2f} vs "
          f"{up['total_time']:.2f}")


# --------------------------------------------------------------------------
# Dynamic movement primitives
# --------------------------------------------------------------------------

DMP_DURATION = 3 * math.pi / 2


def dmp_demonstration() -> list[list[float]]:
    """The noisy curve of upstream's example_DMP() (its np.random.seed(1) stream)."""
    r = np.random.RandomState(1)
    t = np.arange(0, 3 * np.pi / 2, 0.01)
    t1 = np.arange(3 * np.pi / 2, 2 * np.pi, 0.01)[:-1]
    t2 = np.arange(0, np.pi / 2, 0.01)[:-1]
    t3 = np.arange(np.pi, 3 * np.pi / 2, 0.01)
    x = t + 0.02 * r.rand(t.shape[0])
    y = np.concatenate([np.cos(t1) + 0.1 * r.rand(t1.shape[0]),
                        np.cos(t2) + 0.1 * r.rand(t2.shape[0]),
                        np.sin(t3) + 0.1 * r.rand(t3.shape[0])])
    return np.vstack([x, y]).T.tolist()


def dmp():
    """Fit once, replay between the same and new endpoints, and at half pace."""
    demo = dmp_demonstration()
    model = ex.call(T + "dmp_fit", demonstration=demo, duration=DMP_DURATION)
    common = dict(weights=model["weights"], dt=model["dt"])
    same = ex.call(T + "dmp_rollout", start=model["start"], goal=model["goal"],
                   duration=DMP_DURATION, **common)
    new_start = [model["start"][0] + 0.5, model["start"][1] + 0.2]
    new_goal = [model["goal"][0] - 1.0, model["goal"][1] - 0.3]
    moved = ex.call(T + "dmp_rollout", start=new_start, goal=new_goal, duration=DMP_DURATION,
                    **common)
    slow_args = dict(start=model["start"], goal=model["goal"], duration=2 * DMP_DURATION, **common)
    slow = ex.call(T + "dmp_rollout", **slow_args)
    cut = ex.call(T + "dmp_rollout", n_steps=model["n_samples"], **slow_args)
    print(f"dmp: {model['n_samples']} samples, dt {model['dt']:.4f}, fit rmse "
          f"{model['fit_rmse']:.3f}; goal error same {same['goal_error']:.3f}, moved "
          f"{moved['goal_error']:.3f}, slow {slow['goal_error']:.3f} ({len(slow['path'])} pts), "
          f"n_steps cut {cut['goal_error']:.2f} ({len(cut['path'])} pts)")

    fig, (ax, at) = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax.plot(*ex.xy(demo), color=ex.GREY, lw=1, label="demonstration (noisy)")
    ax.plot(*ex.xy(same["path"]), color=ex.BLUE, lw=2, label="dmp_rollout, same endpoints")
    ax.plot(*ex.xy(moved["path"]), color=ex.ORANGE, lw=2, label="dmp_rollout, new start and goal")
    ax.plot(*new_start, "o", color=ex.ORANGE, ms=6)
    ax.plot(*new_goal, "*", color=ex.ORANGE, ms=11)
    ex.equal(ax, f"dmp_fit ({model['n_basis']} basis functions) and dmp_rollout")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)
    at.plot(same["time"], [p[1] for p in same["path"]], color=ex.BLUE, lw=1.6,
            label="duration = demonstration's")
    at.plot(slow["time"], [p[1] for p in slow["path"]], color=ex.GREEN, lw=1.8,
            label="duration x 2 (default: runs to the end)")
    at.plot(cut["time"], [p[1] for p in cut["path"]], "--", color=ex.RED, lw=1.8,
            label="duration x 2, n_steps=n_samples (upstream)")
    at.plot(cut["time"][-1], cut["path"][-1][1], "x", color=ex.RED, ms=9, mew=2.2)
    at.axhline(model["goal"][1], color=ex.GREY, ls=":", lw=1)
    at.set_xlabel("time [s]")
    at.set_ylabel("y [m]")
    at.set_title("time scaling: y over time")
    at.set_xlim(-0.3, 14.5)
    at.legend(loc="upper right", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "dmp.png")

    # Animation: the three rollouts side by side on one clock.
    runs = [(same, ex.BLUE, "same endpoints"), (moved, ex.ORANGE, "new endpoints"),
            (slow, ex.GREEN, "half pace")]
    clock = np.linspace(0.0, slow["time"][-1], 64)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(*ex.xy(demo), color=ex.GREY, lw=1, label="demonstration")
    ax.plot(*new_goal, "*", color=ex.ORANGE, ms=10)
    ax.plot(*model["goal"], "*", color=ex.BLUE, ms=10)
    lines = [ax.plot([], [], color=c, lw=2, label=name)[0] for _, c, name in runs]
    dots = [ax.plot([], [], "o", color=c, ms=7)[0] for _, c, _ in runs]
    ex.equal(ax)
    ax.set_ylim(-2.2, 2.0)
    ax.legend(loc="lower left", fontsize=7, frameon=True, ncols=2)
    title = ax.set_title("dmp_rollout")
    fig.tight_layout()

    def update(i):
        for (run, _, _), line, dot in zip(runs, lines, dots, strict=True):
            k = min(int(np.searchsorted(run["time"], clock[i])), len(run["path"]) - 1)
            line.set_data(*ex.xy(run["path"][:k + 1]))
            dot.set_data([run["path"][k][0]], [run["path"][k][1]])
        title.set_text(f"dmp_rollout: t = {clock[i]:.1f} s")

    ex.save_gif(fig, update, len(clock), IMG / "dmp_rollout.gif", fps=10)


# --------------------------------------------------------------------------
# Elastic bands
# --------------------------------------------------------------------------

#: PythonRobotics' ElasticBands demo inputs (path.npy, obstacles.npy), a 500 x 500 cell map.
EB_PATH = [[30, 57], [38, 439], [211, 425], [219, 41], [374, 39], [392, 389]]
EB_OBSTACLES = [[111, 354], [126, 341], [107, 323], [139, 314], [155, 331], [155, 368],
                [131, 356], [153, 350], [263, 99], [294, 97], [279, 121], [301, 116],
                [308, 94], [330, 99], [318, 137], [321, 119]]


def draw_eb_map(ax):
    for x, y in EB_OBSTACLES:                       # obstacle_size=30: 30 x 30 cell squares
        ax.add_patch(Rectangle((x - 15, y - 15), 30, 30, fc="#555555", ec="none"))
    ax.plot(*ex.xy(EB_PATH), "--", color=ex.GREY, lw=1.2, label="initial path")
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 500)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cells]")
    ax.set_ylabel("y [cells]")
    ax.grid(False)


def elastic_bands():
    steps = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50]
    bands = [ex.call(T + "elastic_bands", initial_path=EB_PATH, obstacles=EB_OBSTACLES,
                     max_iterations=n) for n in steps]
    final = bands[-1]
    print(f"elastic_bands: length {bands[0]['length']:.0f} -> {final['length']:.0f} cells, "
          f"{len(bands[0]['path'])} -> {len(final['path'])} bubbles, min clearance "
          f"{bands[0]['min_clearance']:.0f} -> {final['min_clearance']:.0f}, collision_free "
          f"{final['collision_free']}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, k in zip(axes, (0, steps.index(5), len(steps) - 1), strict=True):
        band = bands[k]
        draw_eb_map(ax)
        for (x, y), r in zip(band["path"], band["radii"], strict=True):
            ax.add_patch(Circle((x, y), r, fc="none", ec=ex.BLUE, lw=0.6, alpha=0.6))
        ax.plot(*ex.xy(band["path"]), "-", color=ex.BLUE, lw=2, label="band (circles: bubbles)")
        ax.set_title(f"max_iterations={steps[k]}: {len(band['path'])} bubbles, "
                     f"{band['length']:.0f} cells long")
    for ax in axes[1:]:
        ax.set_ylabel("")
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "elastic_bands.png")

    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    draw_eb_map(ax)
    line, = ax.plot([], [], "-o", color=ex.BLUE, lw=2, ms=3)
    title = ax.set_title("")

    def update(i):
        band = bands[min(i, len(bands) - 1)]
        line.set_data(*ex.xy(band["path"]))
        title.set_text(f"elastic_bands: {steps[min(i, len(bands) - 1)]} updates, "
                       f"{band['length']:.0f} cells")

    ex.save_gif(fig, update, len(bands) + 6, IMG / "elastic_bands.gif", fps=8)


# --------------------------------------------------------------------------
# Particle swarm
# --------------------------------------------------------------------------

def fig_particle_swarm():
    # particle_swarm_optimization.py main()
    scene = dict(start=[-40.0, -40.0], goal=[40.0, 35.0],
                 obstacles=[[10, 15, 8], [-20, 0, 12], [20, -25, 10], [-5, -30, 7]],
                 bounds=[-50, -50, 50, 50])
    fig, (ax, ac) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1, 1.1]})
    for x, y, r in scene["obstacles"]:
        ax.add_patch(Circle((x, y), r, fc="#BBBBBB", ec="black", lw=0.8))
    for seed, color in ((0, ex.BLUE), (1, ex.ORANGE), (2, ex.PURPLE)):
        out = ex.call(T + "particle_swarm", seed=seed, **scene)
        label = (f"seed={seed}: found={out['found']}, {out['length']:.0f} m, "
                 f"{len(out['path'])} points")
        ax.plot(*ex.xy(out["path"]), "o-", color=color, ms=3, lw=1.3, label=label)
        ac.semilogy(range(1, len(out["cost_history"]) + 1), out["cost_history"], color=color,
                    lw=1.5, label=f"seed={seed}")
        print("pso", label, f"best_cost {out['best_cost']:.2e}", out["reason"])
    ax.plot(*scene["start"], "o", color=ex.GREEN, ms=8)
    ax.plot(*scene["goal"], "*", color=ex.RED, ms=13)
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ex.equal(ax, "particle_swarm: trail of the swarm's best position")
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    ac.set_xlabel("iteration")
    ac.set_ylabel("best cost (distance to goal + penalties)")
    ac.set_title("cost_history")
    ac.legend(fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "particle_swarm.png")


# --------------------------------------------------------------------------
# GaP graph: follow the lane cycle by cycle; plan a stop when the road is blocked
# --------------------------------------------------------------------------

G_OBSTACLES = OBSTACLES[:4]
G_BLOCK_S = 66.0          # arc length at which a barrier closes the whole road [m]
G_STOP_DISTANCE = 18.0    # how far ahead of the last good state the stop should end [m]


def barrier() -> list[list[float]]:
    """Points across the road at arc length G_BLOCK_S, 1.5 m apart."""
    ref = ex.call("curve-paths.cubic_spline", waypoints=COURSE, ds=1.0)
    k = int(G_BLOCK_S)
    (x, y), yaw = ref["path"][k], ref["yaw"][k]
    return [[round(x - d * math.sin(yaw), 2), round(y + d * math.cos(yaw), 2)]
            for d in np.arange(-9.0, 9.1, 1.5)]


def build_graph(out: Path, obstacles: list[list[float]]) -> Path:
    """``densify`` resamples the sparse course every 1.5 m, ``drive`` (a script)
    calls ``frenet_optimal`` once per cycle until the end of the course or a
    cycle without a feasible candidate; in that case ``brake`` plans one
    stopping trajectory from the last good state."""
    sg = Subgraph(name="lane_sg")
    sg.add_node("densify", type="tool", tool="curve-paths.cubic_spline",
                inputs={"waypoints": COURSE, "ds": 1.5})
    sg.add_node("drive", type="script", script="scripts/drive.py",
                inputs={"reference": Ref("densify.path"), "obstacles": obstacles,
                        "target_speed": 30.0 / 3.6, "start_speed": START["speed"],
                        "start_d": START["d"], "stop_distance": G_STOP_DISTANCE})
    sg.add_node("brake", type="tool", tool="trajectory-generation.frenet_optimal",
                inputs={"reference": Ref("densify.path"), "obstacles": obstacles,
                        "longitudinal_mode": "merging_and_stopping",
                        "stop_s": Ref("drive.stop_s"),
                        "s": Ref("drive.s"), "speed": Ref("drive.speed"),
                        "accel": Ref("drive.accel"), "d": Ref("drive.d"),
                        "d_d": Ref("drive.d_d"), "d_dd": Ref("drive.d_dd")})
    for name in ("arrived", "stopped", "no_stop"):
        sg.add_exit(name)
        sg.add_edge(name, "END")
    sg.set_on_error("error")
    sg.add_edge("START", "densify")
    sg.add_edge("densify", "drive")
    sg.add_conditional_edges("drive", {"True": "arrived", "False": "brake"},
                             router_field="arrived")
    sg.add_conditional_edges("brake", {"True": "stopped", "False": "no_stop"},
                             router_field="found")

    wf = Workflow(name="follow_lane_or_stop",
                  description="Frenet planning cycle by cycle along a lane; when no candidate "
                              "is feasible, one stopping trajectory from the last good state.")
    wf.add_subgraph(sg)
    wf.add_node("lane", type="subgraph", ref="lane_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "lane")
    wf.add_conditional_edges(
        "lane", {"arrived": "done", "stopped": "done", "no_stop": "abort", "error": "abort"},
        router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    obstacles = G_OBSTACLES + barrier()
    wf_json = build_graph(HERE / "graph", obstacles)
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "follow_lane_or_stop", wf_json)

    ref = ex.node_output(trace, "lane_sg.densify")
    drive = ex.node_output(trace, "lane_sg.drive")
    brake = ex.node_output(trace, "lane_sg.brake")
    fig, (ax, av) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.7, 1]})
    ax.plot(*ex.xy(ref["path"]), "--", color=ex.GREY, lw=1, label="densify: reference")
    ax.plot(*ex.xy(obstacles), "x", color="black", ms=6, mew=1.6, label="obstacle points")
    ax.plot(*ex.xy(drive["trail"]), color=ex.BLUE, lw=2,
            label=f"drive: {drive['cycles']} cycles")
    ax.plot(*ex.xy(brake["path"]), color=ex.RED, lw=2.4, label="brake: stopping trajectory")
    ax.add_patch(Circle(brake["path"][-1], RADIUS, fc="none", ec=ex.RED, lw=1.5))
    ex.equal(ax, f"drive: arrived={drive['arrived']} at s = {drive['s']:.1f} m; "
                 f"brake: found={brake['found']}, stops at s = {brake['s'][-1]:.1f} m")
    ax.set_xlim(-4, 74)
    ax.set_ylim(-13, 15)
    ax.legend(loc="lower right", fontsize=7, frameon=True, ncols=2)
    t_drive = 0.2 * np.arange(len(drive["speeds"]))
    av.plot(t_drive, drive["speeds"], color=ex.BLUE, lw=2, label="drive")
    av.plot(t_drive[-1] + np.array(brake["time"]), brake["speed"], color=ex.RED, lw=2.4,
            label="brake")
    av.set_xlabel("time [s]")
    av.set_ylabel("speed [m/s]")
    av.set_title("speed over time")
    av.legend(fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")
    gap = min(math.dist(p, o) for p in brake["path"] for o in obstacles)
    print("nodes that ran:", ran)
    print(f"drive: {drive['cycles']} cycles, reason: {drive['reason']}")
    print(f"brake: {brake['time'][-1]:.1f} s, final speed {brake['speed'][-1]:.3f}, "
          f"nearest obstacle {gap:.2f} m, peak decel {min(brake['accel']):.2f}")


if __name__ == "__main__":
    gif_frenet_drive()
    fig_frenet_options()
    fig_frenet_frame()
    fig_eta3()
    dmp()
    elastic_bands()
    fig_particle_swarm()
    graph_example()
