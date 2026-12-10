"""Figures, animations and the GaP graph of the sampling-planning examples.

    python examples/sampling-planning/make.py

Every result is produced by calling the registered tools (``ex.call``) or by
running the graph with ``gap run``; nothing is drawn from made-up data.
Every call passes ``seed`` so the pictures are the same on each run.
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
from matplotlib.patches import Circle, Polygon  # noqa: E402

IMG = ex.out_dir(__file__)
T = "sampling-planning."

BOUNDS = [-2.0, -2.0, 15.0, 15.0]
# Demo scene of PythonRobotics' rrt.py: a disc robot of radius 0.8 m.
RRT_SCENE = dict(start=[0.0, 0.0], goal=[6.0, 10.0], bounds=BOUNDS, robot_radius=0.8,
                 obstacles=[[5, 5, 1], [3, 6, 2], [3, 8, 2], [3, 10, 2], [7, 5, 2],
                            [9, 5, 2], [8, 10, 1]])
# Demo scene of batch_informed_rrt_star.py.
BIT_SCENE = dict(start=[-1.0, 0.0], goal=[3.0, 8.0], bounds=BOUNDS,
                 obstacles=[[5, 5, 0.5], [9, 6, 1], [7, 5, 1], [1, 5, 1], [3, 6, 1], [7, 9, 1]])
# Demo scene of rrt_dubins.py / rrt_star_dubins.py.
DUBINS_SCENE = dict(start=[0.0, 0.0, 0.0], goal=[10.0, 10.0, 0.0], bounds=BOUNDS,
                    obstacles=[[5, 5, 1], [3, 6, 2], [3, 8, 2], [3, 10, 2], [7, 5, 2], [9, 5, 2]])
# Demo scene of rrt_star_reeds_shepp.py and closed_loop_rrt_star_car.py.
RS_SCENE = dict(start=[0.0, 0.0, 0.0], goal=[6.0, 7.0, math.radians(90.0)], bounds=BOUNDS,
                obstacles=[[5, 5, 1], [4, 6, 1], [4, 8, 1], [4, 10, 1], [6, 5, 1], [7, 5, 1],
                           [8, 6, 1], [8, 8, 1], [8, 10, 1]])
# Demo scene of lqr_rrt_star.py.
LQR_SCENE = dict(start=[0.0, 0.0], goal=[6.0, 7.0], bounds=BOUNDS,
                 obstacles=[[5, 5, 1], [4, 6, 1], [4, 7.5, 1], [4, 9, 1], [6, 5, 1], [7, 5, 1]])


def draw_scene(ax, scene, legend=False):
    """Circles (dark grey), their inflation by ``robot_radius`` (light grey), start and goal."""
    radius = scene.get("robot_radius", 0.0)
    for x, y, r in scene["obstacles"]:
        if radius:
            ax.add_patch(Circle((x, y), r + radius, fc="#E4E4E4", ec="none", zorder=1))
    for x, y, r in scene["obstacles"]:
        ax.add_patch(Circle((x, y), r, fc="#9A9A9A", ec="none", zorder=2))
    start, goal = scene["start"], scene["goal"]
    ax.plot(start[0], start[1], "o", color=ex.GREEN, ms=7, label="start", zorder=5)
    ax.plot(goal[0], goal[1], "*", color=ex.RED, ms=11, label="goal", zorder=5)
    for pose in (start, goal):
        if len(pose) == 3:              # pose planners: show the heading
            ax.annotate("", (pose[0] + 1.3 * math.cos(pose[2]), pose[1] + 1.3 * math.sin(pose[2])),
                        pose[:2], arrowprops=dict(arrowstyle="->", color="black", lw=1.2), zorder=6)
    b = scene["bounds"]
    ax.set_xlim(b[0] - 0.3, b[2] + 0.3)
    ax.set_ylim(b[1] - 0.3, b[3] + 0.3)
    ex.equal(ax)
    if legend:
        ax.legend(loc="lower right", fontsize=7, frameon=True)


def car_outline(x, y, yaw, length=1.3, width=0.7, rear=0.2):
    """Corners of a car whose rear axle is at ``(x, y)``."""
    body = np.array([[-rear, -width / 2], [length - rear, -width / 2],
                     [length - rear, width / 2], [-rear, width / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    return body @ np.array([[c, s], [-s, c]]) + [x, y]


def inner_labels(axes):
    """Drop the axis labels that a shared grid of panels repeats."""
    axes = np.atleast_2d(axes)
    for ax in axes[:-1].flat:
        ax.set_xlabel("")
    for ax in axes[:, 1:].flat:
        ax.set_ylabel("")


# --------------------------------------------------------------------------
# Point robots
# --------------------------------------------------------------------------

def fig_point_planners():
    """Six planner settings on the rrt.py scene, five seeds each."""
    cases = [
        ("rrt", "rrt", {}),
        ('rrt, sampler="sobol"', "rrt", dict(sampler="sobol")),
        ("rrt_star (300 iterations)", "rrt_star", dict(expand_dis=1.0)),
        ("rrt_star (1000, search_until_max_iter)", "rrt_star",
         dict(expand_dis=1.0, max_iter=1000, search_until_max_iter=True)),
        ("informed_rrt_star (1000)", "informed_rrt_star", dict(max_iter=1000)),
        ("batch_informed_rrt_star (300)", "batch_informed_rrt_star", {}),
    ]
    seeds = range(5)
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 6.3), sharex=True, sharey=True)
    for ax, (title, name, extra) in zip(axes.flat, cases, strict=True):
        draw_scene(ax, RRT_SCENE)
        outs = [ex.call(T + name, seed=s, **extra, **RRT_SCENE) for s in seeds]
        for s, out in reversed(list(zip(seeds, outs, strict=True))):
            if out["found"]:
                ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, zorder=3,
                        lw=2.2 if s == 0 else 0.9, alpha=1.0 if s == 0 else 0.45)
        lengths = [o["length"] for o in outs if o["found"]]
        ax.set_title(f"{title}\nseed 0: {outs[0]['length']:.1f} m, {outs[0]['iterations']} samples\n"
                     f"seeds 0-4: {len(lengths)}/5 found, {min(lengths):.1f}-{max(lengths):.1f} m",
                     fontsize=8)
        print(f"  {title}: seed0 {outs[0]['length']:.2f} m, it {outs[0]['iterations']}, "
              f"found {len(lengths)}/5, {min(lengths):.2f}-{max(lengths):.2f}")
    inner_labels(axes)
    ex.savefig(fig, IMG / "point_planners.png")


def fig_bit_star():
    """BIT* as published against upstream's simplified version (seed 4)."""
    budgets = [80, 120, 160, 200, 300, 400]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1))
    curves = {}
    for ax, variant, colour in ((axes[0], "bit_star", ex.BLUE), (axes[1], "upstream", ex.ORANGE)):
        out = ex.call(T + "batch_informed_rrt_star", seed=4, variant=variant, **BIT_SCENE)
        draw_scene(ax, BIT_SCENE, legend=variant == "bit_star")
        ax.plot(*ex.xy(out["path"]), "-o", color=colour, lw=2, ms=3, zorder=3)
        ax.set_title(f'variant="{variant}", max_iter=300, seed=4\n{out["length"]:.2f} m')
        curves[variant] = [ex.call(T + "batch_informed_rrt_star", seed=4, variant=variant,
                                   max_iter=m, **BIT_SCENE)["length"] for m in budgets]
        axes[2].plot(budgets, curves[variant], "-o", color=colour, ms=4, label=f'variant="{variant}"')
        print(f"  bit* {variant}: {[round(v, 2) for v in curves[variant]]}")
    straight = math.dist(BIT_SCENE["start"], BIT_SCENE["goal"])
    axes[2].axhline(straight, color=ex.GREY, ls="--", lw=1, label=f"straight line ({straight:.2f} m)")
    axes[2].set_xlabel("max_iter")
    axes[2].set_ylabel("path length [m]")
    axes[2].set_ylim(0, 35)
    axes[2].set_title("length against the budget (seed 4)")
    axes[2].legend(loc="center right", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "bit_star_variants.png")


def prm_scene():
    """Demo scene of probabilistic_road_map.py: a walled box with two partitions."""
    pts = [[float(i), 0.0] for i in range(60)]
    pts += [[60.0, float(i)] for i in range(60)]
    pts += [[float(i), 60.0] for i in range(61)]
    pts += [[0.0, float(i)] for i in range(61)]
    pts += [[20.0, float(i)] for i in range(40)]
    pts += [[40.0, 60.0 - i] for i in range(40)]
    return dict(start=[10.0, 10.0], goal=[50.0, 50.0], obstacles=pts, robot_radius=5.0)


def fig_prm_smoothing():
    """``smooth_path`` on a raw RRT path and on a PRM path."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    raw = ex.call(T + "rrt", seed=0, **RRT_SCENE)
    smooth = ex.call(T + "smooth_path", path=raw["path"], obstacles=RRT_SCENE["obstacles"],
                     robot_radius=RRT_SCENE["robot_radius"], seed=0)
    draw_scene(axes[0], RRT_SCENE)
    axes[0].plot(*ex.xy(raw["path"]), "-o", color=ex.GREY, lw=1.2, ms=3, zorder=3,
                 label=f"rrt, seed 0: {raw['length']:.1f} m")
    axes[0].plot(*ex.xy(smooth["path"]), "-o", color=ex.BLUE, lw=2, ms=3, zorder=4,
                 label=f"smooth_path: {smooth['length']:.1f} m")
    axes[0].legend(loc="lower right", fontsize=7, frameon=True)
    axes[0].set_title(f"smooth_path on an RRT path (collision_free={smooth['collision_free']})")

    scene = prm_scene()
    road = ex.call(T + "prm", seed=0, **scene)
    # prm takes points; smooth_path takes circles, so pass them with radius 0.
    discs = [[x, y, 0.0] for x, y in scene["obstacles"]]
    short = ex.call(T + "smooth_path", path=road["path"], obstacles=discs,
                    robot_radius=scene["robot_radius"], seed=0)
    ax = axes[1]
    ax.plot(*ex.xy(scene["obstacles"]), ".", color="black", ms=2)
    ax.plot(*scene["start"], "o", color=ex.GREEN, ms=7)
    ax.plot(*scene["goal"], "*", color=ex.RED, ms=11)
    ax.plot(*ex.xy(road["path"]), "-o", color=ex.GREY, lw=1.2, ms=3,
            label=f"prm, seed 0: {road['length']:.1f} m")
    ax.plot(*ex.xy(short["path"]), "-o", color=ex.BLUE, lw=2, ms=3,
            label=f"smooth_path: {short['length']:.1f} m")
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ex.equal(ax, f"prm on obstacle points (robot_radius=5), {road['iterations']} nodes expanded")
    print(f"  rrt {raw['length']:.2f} -> {smooth['length']:.2f} ({smooth['collision_free']}); "
          f"prm {road['length']:.2f} -> {short['length']:.2f} ({short['collision_free']}), "
          f"prm it {road['iterations']}")
    ex.savefig(fig, IMG / "prm_smoothing.png")


def fig_lqr():
    """LQR roll-outs (both Riccati options) and LQR-RRT* on its demo scene."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    ax = axes[0]
    goals = [[6.0, 7.0], [10.0, 2.0], [-1.0, 9.0]]
    for goal in goals:
        for riccati, colour in (("matrix", ex.BLUE), ("upstream", ex.ORANGE)):
            out = ex.call(T + "lqr_planner", start=[0.0, 0.0], goal=goal, riccati=riccati)
            ax.plot(*ex.xy(out["path"]), "-o", color=colour, lw=1.6, ms=4,
                    label=f'riccati="{riccati}"' if goal is goals[0] else None)
            print(f"  lqr_planner {goal} {riccati}: {out['length']:.2f} m, {len(out['path'])} points, "
                  f"gain {[round(g, 4) for g in out['gain']]}, found {out['found']}")
        ax.plot(*goal, "*", color=ex.RED, ms=11)
    ax.plot(0, 0, "o", color=ex.GREEN, ms=7)
    ax.set_xlim(-11.5, 11.5)
    ax.set_ylim(-1.5, 13.5)
    ax.legend(loc="upper right", fontsize=7, frameon=True)
    ex.equal(ax, "lqr_planner: roll-outs from (0, 0) to three goals")

    ax = axes[1]
    draw_scene(ax, LQR_SCENE)
    for label, extra, colour in (
            ('variant="checked" (default)', {}, ex.BLUE),
            ('variant="upstream", riccati="upstream"',
             dict(variant="upstream", riccati="upstream", stay_in_bounds=False), ex.ORANGE)):
        out = ex.call(T + "lqr_rrt_star", seed=0, max_iter=80, **LQR_SCENE, **extra)
        ax.plot(*ex.xy(out["path"]), "-", color=colour, lw=1.8, zorder=3,
                label=f"{label}: {out['length']:.1f} m")
        print(f"  lqr_rrt_star {label}: {out['found']} {out['length']:.2f} m")
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ax.set_title("lqr_rrt_star, max_iter=80, seed=0")
    ex.savefig(fig, IMG / "lqr.png")


# --------------------------------------------------------------------------
# Car-like robots
# --------------------------------------------------------------------------

def plot_directions(ax, out, lw=2.0):
    """Forward stretches blue, reversing stretches orange."""
    path, dirs = out["path"], out["directions"]
    start = 0
    for i in range(1, len(path) + 1):
        if i == len(path) or dirs[i] != dirs[start]:
            ax.plot(*ex.xy(path[start:i + 1]), "-", lw=lw, zorder=3,
                    color=ex.BLUE if dirs[start] > 0 else ex.ORANGE)
            start = i
    ax.plot([], [], "-", color=ex.BLUE, lw=lw, label="forward")
    ax.plot([], [], "-", color=ex.ORANGE, lw=lw, label="reversing")


def fig_car_planners():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
    for ax, name, scene, extra in (
            (axes[0], "rrt_dubins", DUBINS_SCENE, dict(max_iter=100)),
            (axes[1], "rrt_star_dubins", DUBINS_SCENE, dict(max_iter=100)),
            (axes[2], "rrt_star_reeds_shepp", RS_SCENE, dict(max_iter=60))):
        out = ex.call(T + name, seed=0, **extra, **scene)
        draw_scene(ax, scene)
        if "directions" in out:
            plot_directions(ax, out)
            ax.legend(loc="lower right", fontsize=7, frameon=True)
        else:
            ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, lw=2, zorder=3)
        for k in range(0, len(out["path"]), 25):
            ax.add_patch(Polygon(car_outline(*out["path"][k], out["yaw"][k]), fc="none",
                                 ec="black", lw=0.7, zorder=4))
        ax.set_title(f"{name}, max_iter={extra['max_iter']}, seed=0\n{out['length']:.1f} m")
        print(f"  {name}: {out['found']} {out['length']:.2f} m, {len(out['path'])} points")
    inner_labels(axes)
    ex.savefig(fig, IMG / "car_planners.png")


def fig_yaw_check():
    """A goal heading of pi: the default reaches it, upstream's comparison never does."""
    scene = dict(DUBINS_SCENE, goal=[10.0, 10.0, math.pi])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), sharey=True)
    for ax, yaw_check, colour in ((axes[0], "wrapped", ex.BLUE), (axes[1], "upstream", ex.ORANGE)):
        outs = [ex.call(T + "rrt_dubins", seed=s, max_iter=100, yaw_check=yaw_check, **scene)
                for s in range(5)]
        draw_scene(ax, scene)
        for s, out in enumerate(outs):
            if out["found"]:
                ax.plot(*ex.xy(out["path"]), "-", color=colour, zorder=3,
                        lw=2 if s == 0 else 0.9, alpha=1.0 if s == 0 else 0.5)
        n = sum(o["found"] for o in outs)
        note = f"seed 0: {outs[0]['length']:.1f} m" if outs[0]["found"] else f"seed 0: {outs[0]['reason']}"
        ax.set_title(f'rrt_dubins, goal yaw = pi, yaw_check="{yaw_check}"\n'
                     f"{n}/5 seeds found; {note}", fontsize=8.5)
        print(f"  yaw_check {yaw_check}: {[round(o['length'], 2) for o in outs]}")
    inner_labels(axes)
    ex.savefig(fig, IMG / "yaw_check.png")


def closed_loop():
    """closed_loop_rrt_star: the simulated drive, its speed and steering, and a GIF."""
    scene = dict(RS_SCENE, bounds=[-2.0, -2.0, 20.0, 20.0], max_iter=40)
    best = ex.call(T + "closed_loop_rrt_star", seed=4, **scene)
    upstream = ex.call(T + "closed_loop_rrt_star", seed=4, candidates="upstream", **scene)
    for name, out in (("all", best), ("upstream", upstream)):
        print(f"  closed_loop {name}: {out['found']} {out['travel_time']:.2f} s, {out['length']:.2f} m, "
              f"{len(out['path'])} states, end {out['path'][-1]}, vmin {min(out['v']):.2f}")

    view = dict(scene, bounds=[-2.0, -2.0, 12.0, 20.0])   # the drive stays in this part
    fig = plt.figure(figsize=(11, 5.8))
    grid = fig.add_gridspec(2, 2, width_ratios=[0.8, 1.2])
    ax = fig.add_subplot(grid[:, 0])
    draw_scene(ax, view)
    ax.plot(*ex.xy(best["reference_path"]), "--", color=ex.GREY, lw=1.2, zorder=3,
            label="reference_path (Reeds-Shepp plan)")
    ax.plot(*ex.xy(upstream["path"]), "-", color=ex.ORANGE, lw=1.6, zorder=3,
            label=f'candidates="upstream": {upstream["travel_time"]:.2f} s')
    ax.plot(*ex.xy(best["path"]), "-", color=ex.BLUE, lw=2, zorder=4,
            label=f'candidates="all": {best["travel_time"]:.2f} s')
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ax.set_title("closed_loop_rrt_star, max_iter=40, seed=4", fontsize=9)
    for row, key, label in ((0, "v", "speed v [m/s]"), (1, "steer", "steering [deg]")):
        axp = fig.add_subplot(grid[row, 1])
        for out, colour in ((upstream, ex.ORANGE), (best, ex.BLUE)):
            values = np.degrees(out[key]) if key == "steer" else out[key]
            axp.plot(out["time"], values, color=colour, lw=1.4)
        axp.axhline(0, color="black", lw=0.6)
        axp.set_ylabel(label)
        if row:
            axp.set_xlabel("time [s]")
    fig.tight_layout()
    ex.savefig(fig, IMG / "closed_loop.png")

    path, yaw, v, t = best["path"], best["yaw"], best["v"], best["time"]
    idx = ex.frame_indices(len(path), 62)
    fig, ax = plt.subplots(figsize=(3.9, 5.6))
    draw_scene(ax, view)
    ax.plot(*ex.xy(best["reference_path"]), "--", color=ex.GREY, lw=1)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2, zorder=4)
    car = Polygon(car_outline(*path[0], yaw[0]), fc=ex.BLUE, ec="black", lw=0.8, alpha=0.8, zorder=6)
    ax.add_patch(car)
    title = ax.set_title("", fontsize=9)

    def update(i):
        k = idx[i]
        trail.set_data(*ex.xy(path[:k + 1]))
        car.set_xy(car_outline(*path[k], yaw[k]))
        car.set_facecolor(ex.BLUE if v[k] >= 0 else ex.ORANGE)
        title.set_text(f"t = {t[k]:4.1f} s, v = {v[k]:+.1f} m/s")

    ex.save_gif(fig, update, len(idx), IMG / "closed_loop.gif", fps=10)


# --------------------------------------------------------------------------
# GaP graph: park forward if a forward-only path exists, otherwise reverse in
# --------------------------------------------------------------------------

#: A parking bay between two parked cars (circles); the car must end nose out.
PARK = dict(start=[2.0, 3.5, 0.0], goal=[6.0, 0.9, math.pi / 2], bounds=[0.0, 0.0, 12.0, 6.0],
            obstacles=[[4.5, 0.9, 0.9], [7.5, 0.9, 0.9]], robot_radius=0.4, seed=0)
#: Outline drawn for the parking car (the planner itself checks a disc of robot_radius).
CAR = dict(length=0.9, width=0.6, rear=0.2)


def build_graph(out: Path) -> Path:
    """One subgraph. ``forward`` asks for a forward-only (Dubins) path; when it
    reports ``found: False`` the conditional edge routes to ``reversing``
    (Reeds-Shepp). Each outcome is a separate exit of the subgraph."""
    sg = Subgraph(name="park_sg")
    sg.add_node("forward", type="tool", tool="sampling-planning.rrt_star_dubins",
                inputs={**PARK, "max_iter": 150})
    sg.add_exit("forward_only")
    sg.add_node("reversing", type="tool", tool="sampling-planning.rrt_star_reeds_shepp",
                inputs={**PARK, "max_iter": 60})
    sg.add_exit("with_reversing")
    sg.add_exit("no_path")
    sg.set_on_error("error")                       # a raise anywhere → "error" exit
    sg.add_edge("START", "forward")
    # The planners report "no path within the budget" as found=False; they do not raise.
    sg.add_conditional_edges("forward", {"True": "forward_only", "False": "reversing"},
                             router_field="found")
    sg.add_conditional_edges("reversing", {"True": "with_reversing", "False": "no_path"},
                             router_field="found")
    for name in ("forward_only", "with_reversing", "no_path"):
        sg.add_edge(name, "END")

    wf = Workflow(name="park_with_fallback",
                  description="Forward-only Dubins RRT* into a parking bay, falling back to "
                              "Reeds-Shepp RRT* (reversing allowed).")
    wf.add_subgraph(sg)
    wf.add_node("park", type="subgraph", ref="park_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "park")
    wf.add_conditional_edges(
        "park", {"forward_only": "done", "with_reversing": "done",
                 "no_path": "abort", "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "park_with_fallback", wf_json)

    forward = ex.node_output(trace, "park_sg.forward")
    out = ex.node_output(trace, "park_sg.reversing")
    path, yaw, dirs = out["path"], out["yaw"], out["directions"]
    print(f"  forward: {forward['found']} ({forward['reason']}); reversing: {out['found']} "
          f"{out['length']:.2f} m, {dirs.count(-1)} of {len(dirs)} points reversing")

    def scene_axes(figsize):
        fig, ax = plt.subplots(figsize=figsize)
        draw_scene(ax, PARK)
        b = PARK["bounds"]
        ax.plot([b[0], b[2], b[2], b[0], b[0]], [b[1], b[1], b[3], b[3], b[1]], "-",
                color="black", lw=1)
        return fig, ax

    fig, ax = scene_axes((6.4, 3.9))
    plot_directions(ax, out)
    for k in list(range(0, len(path), 6)) + [len(path) - 1]:
        ax.add_patch(Polygon(car_outline(*path[k], yaw[k], **CAR), fc="none", ec="black",
                             lw=0.6, zorder=4))
    ax.legend(loc="upper right", fontsize=7, frameon=True)
    ax.set_title(f"forward: found={forward['found']} ({forward['reason']})\n"
                 f"reversing: found={out['found']}, {out['length']:.1f} m", fontsize=8)
    ex.savefig(fig, IMG / "graph_result.png")

    fig, ax = scene_axes((5.6, 3.5))
    trail, = ax.plot([], [], color=ex.GREY, lw=1.5, zorder=3)
    car = Polygon(car_outline(*path[0], yaw[0], **CAR), fc=ex.BLUE, ec="black", lw=0.8,
                  alpha=0.85, zorder=6)
    ax.add_patch(car)
    title = ax.set_title("")

    def update(i):
        k = min(i, len(path) - 1)                  # hold the last pose for a few frames
        trail.set_data(*ex.xy(path[:k + 1]))
        car.set_xy(car_outline(*path[k], yaw[k], **CAR))
        car.set_facecolor(ex.BLUE if dirs[k] > 0 else ex.ORANGE)
        title.set_text("rrt_star_reeds_shepp path: "
                       + ("driving forward" if dirs[k] > 0 else "reversing"))

    ex.save_gif(fig, update, len(path) + 6, IMG / "graph_result.gif", fps=10)
    print("nodes that ran:", ran)


if __name__ == "__main__":
    fig_point_planners()
    fig_prm_smoothing()
    fig_bit_star()
    fig_lqr()
    fig_car_planners()
    fig_yaw_check()
    closed_loop()
    graph_example()
