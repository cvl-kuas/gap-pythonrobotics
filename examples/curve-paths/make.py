"""Figures, animation and the GaP graph of the curve-paths examples.

    python examples/curve-paths/make.py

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

IMG = ex.out_dir(__file__)


def arc_length(path) -> np.ndarray:
    """Distance travelled along a sampled path, for the curvature plots."""
    p = np.asarray(path)
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def pose_arrow(ax, pose, color, size=1.0):
    ax.annotate("", xy=(pose[0] + size * math.cos(pose[2]), pose[1] + size * math.sin(pose[2])),
                xytext=(pose[0], pose[1]),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})


# --------------------------------------------------------------------------
# Waypoint tools
# --------------------------------------------------------------------------

#: A staircase route such as a grid planner returns.
WAYPOINTS = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [8.0, 3.0], [8.0, 6.0], [12.0, 6.0], [14.0, 8.0]]


def fig_waypoint_splines():
    """Four ways through (or near) the same waypoints, and their curvature."""
    cubic = ex.call("curve-paths.cubic_spline", waypoints=WAYPOINTS, ds=0.05)
    interp = ex.call("curve-paths.bspline", waypoints=WAYPOINTS, n_points=300,
                     mode="interpolation")
    approx = ex.call("curve-paths.bspline", waypoints=WAYPOINTS, n_points=300,
                     mode="approximation", smoothing=2.0)
    catmull = ex.call("curve-paths.catmull_rom", waypoints=WAYPOINTS, n_points=40)
    rows = [("cubic_spline", cubic, ex.BLUE, "-"),
            ("bspline interpolation", interp, ex.ORANGE, "--"),
            ("bspline approximation (smoothing=2)", approx, ex.GREEN, "-"),
            ("catmull_rom", catmull, ex.PURPLE, "-.")]

    fig, (ax, ak) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.plot(*ex.xy(WAYPOINTS), "o:", color="black", ms=6, lw=0.8, label="waypoints")
    for name, out, color, ls in rows:
        ax.plot(*ex.xy(out["path"]), ls, color=color, lw=1.8,
                label=f"{name}: {arc_length(out['path'])[-1]:.1f} m")
        if "curvature" in out:
            worst = max(abs(k) for k in out["curvature"])
            ak.plot(arc_length(out["path"]), out["curvature"], ls, color=color, lw=1.5,
                    label=f"{name.split(' (')[0]}: max |k| = {worst:.2f}")
    ex.equal(ax, "paths")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ak.set_xlabel("distance along the path [m]")
    ak.set_ylabel("curvature [1/m]")
    ak.set_title("curvature (catmull_rom returns none)")
    ak.legend(loc="lower left", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "waypoint_splines.png")
    end_gap = math.dist(cubic["path"][-1], WAYPOINTS[-1])
    print(f"cubic_spline ends {end_gap:.3f} m short; bspline approx starts at "
          f"{[round(v, 2) for v in approx['path'][0]]}")


# --------------------------------------------------------------------------
# Pose tools
# --------------------------------------------------------------------------

def fig_pose_curves():
    """bezier, clothoid and eta3_spline: one smooth curve between poses."""
    start, goal = [0.0, 0.0, 0.0], [10.0, 6.0, math.pi / 2]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), gridspec_kw={"height_ratios": [1.5, 1]})

    ax, ak = axes[:, 0]
    for offset, color in ((3.0, ex.BLUE), (1.5, ex.ORANGE)):
        out = ex.call("curve-paths.bezier", start=start, goal=goal, offset=offset)
        ax.plot(*ex.xy(out["path"]), color=color, lw=2, label=f"offset={offset:g}")
        ax.plot(*ex.xy(out["control_points"]), "s:", color=color, ms=4, lw=0.8)
        ak.plot(arc_length(out["path"]), out["curvature"], color=color, lw=1.6,
                label=f"offset={offset:g}")
    ex.equal(ax, "bezier (squares: control points)")

    ax, ak = axes[:, 1]
    out = ex.call("curve-paths.clothoid", start=start, goal=goal)
    ax.plot(*ex.xy(out["path"]), color=ex.GREEN, lw=2, label=f"{out['length']:.1f} m")
    ak.plot(arc_length(out["path"]), out["curvature"], color=ex.GREEN, lw=1.6,
            label=f"rate {out['curvature_rate']:.3f} 1/m$^2$")
    ex.equal(ax, "clothoid")

    ax, ak = axes[:, 2]
    poses = [[0.0, 0.0, 0.0], [5.0, 1.5, math.pi / 4], [10.0, 6.0, math.pi / 2]]
    plain = ex.call("curve-paths.eta3_spline", poses=poses, n_points=201)
    k_mid = 0.15
    bent = ex.call("curve-paths.eta3_spline", poses=poses, n_points=201,
                   kappa=[[0.0, 0.0, k_mid, 0.0], [k_mid, 0.0, 0.0, 0.0]])
    for out, color, label in ((plain, ex.PURPLE, "kappa: zeros (default)"),
                              (bent, ex.RED, f"kappa={k_mid} at the middle pose")):
        ax.plot(*ex.xy(out["path"]), color=color, lw=2, label=label)
        ak.plot(arc_length(out["path"]), out["curvature"], color=color, lw=1.6, label=label)
    pose_arrow(ax, poses[1], "black", 1.5)
    ex.equal(ax, "eta3_spline (through 3 poses)")

    for ax, ak in axes.T:
        pose_arrow(ax, start, "black", 1.5)
        pose_arrow(ax, goal, "black", 1.5)
        ax.set_xlim(-1.5, 12.5)
        ax.set_ylim(-1.5, 8.5)
        ax.legend(loc="upper left", fontsize=7.5, frameon=True)
        ak.set_xlabel("distance along the path [m]")
        ak.set_ylabel("curvature [1/m]")
        ak.legend(fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "pose_curves.png")


# --------------------------------------------------------------------------
# Dubins and Reeds-Shepp
# --------------------------------------------------------------------------

def word_curvature(modes, lengths, curvature):
    """Step plot data (distance, curvature) of an L/S/R word."""
    sign = {"L": 1.0, "S": 0.0, "R": -1.0}
    dist, ks, total = [], [], 0.0
    for mode, length in zip(modes, lengths, strict=True):
        dist += [total, total + abs(length)]
        ks += [sign[mode] * curvature] * 2
        total += abs(length)
    return dist, ks


def split_by_direction(path, directions):
    """Consecutive runs of equal driving direction: [(direction, points), ...]."""
    runs, first = [], 0
    for i in range(1, len(path) + 1):
        if i == len(path) or directions[i] != directions[first]:
            runs.append((directions[first], path[first:i]))
            first = i
    return runs


def fig_dubins_reeds_shepp():
    """Forward only against reversing allowed, for two pose pairs."""
    curvature = 0.5                                   # turning radius 2 m
    cases = [([0.0, 0.0, 0.0], [1.0, 3.0, math.pi], "turn around"),
             ([0.0, 0.0, 0.0], [-3.0, 1.0, 0.0], "goal behind the car")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), gridspec_kw={"height_ratios": [1.9, 1]})
    for (ax, ak), (start, goal, what) in zip(axes.T, cases, strict=True):
        dub = ex.call("curve-paths.dubins", start=start, goal=goal, curvature=curvature,
                      step_size=0.05)
        rs = ex.call("curve-paths.reeds_shepp", start=start, goal=goal, curvature=curvature,
                     step_size=0.05)
        ax.plot(*ex.xy(dub["path"]), color=ex.BLUE, lw=2,
                label=f"dubins {''.join(dub['modes'])}: {dub['length']:.2f} m")
        label = f"reeds_shepp {''.join(rs['modes'])}: {rs['length']:.2f} m"
        for direction, points in split_by_direction(rs["path"], rs["directions"]):
            ax.plot(*ex.xy(points), "-" if direction > 0 else "--", color=ex.ORANGE, lw=2.4,
                    label=label)
            label = None
        pose_arrow(ax, start, ex.GREEN)
        pose_arrow(ax, goal, ex.RED)
        ex.equal(ax)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5, frameon=True,
                  ncols=2, title=f"{what}: start (green) to goal (red); dashed = reversing")
        ax.margins(0.12)
        ak.plot(*word_curvature(dub["modes"], dub["lengths"], curvature), color=ex.BLUE, lw=1.8,
                label="dubins")
        ak.plot(*word_curvature(rs["modes"], rs["lengths"], curvature), color=ex.ORANGE, lw=1.8,
                label="reeds_shepp")
        ak.set_ylim(-0.7, 1.0)
        ak.set_xlabel("distance driven [m]")
        ak.set_ylabel("curvature [1/m]")
        ak.legend(loc="upper right", fontsize=7.5, frameon=True, ncols=2)
        print(what, "dubins", dub["modes"], [round(v, 2) for v in dub["lengths"]],
              "rs", rs["modes"], [round(v, 2) for v in rs["lengths"]])
    ex.savefig(fig, IMG / "dubins_reeds_shepp.png")


def car_outline(x, y, yaw, length=4.0, width=1.8, rear=1.0):
    """Corners of a car whose rear axle is at (x, y)."""
    body = np.array([[-rear, -width / 2], [length - rear, -width / 2],
                     [length - rear, width / 2], [-rear, width / 2], [-rear, -width / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    return body @ np.array([[c, s], [-s, c]]) + [x, y]


def gif_parking():
    """A car backs into a bay along a Reeds-Shepp path."""
    start, goal = [0.0, 0.0, 0.0], [7.0, -4.5, math.pi / 2]
    out = ex.call("curve-paths.reeds_shepp", start=start, goal=goal, curvature=1 / 4.5,
                  step_size=0.15)
    path, yaw, directions = out["path"], out["yaw"], out["directions"]
    idx = ex.frame_indices(len(path), 60)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for direction, points in split_by_direction(path, directions):
        ax.plot(*ex.xy(points), "-" if direction > 0 else "--", color=ex.GREY, lw=1)
    ax.plot(*car_outline(*goal).T, ":", color=ex.RED, lw=1.5)
    ax.plot(*car_outline(*start).T, ":", color=ex.GREEN, lw=1.5)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2)
    car, = ax.plot([], [], color="black", lw=2)
    nose, = ax.plot([], [], color="black", lw=2)
    ex.equal(ax)
    ax.set_xlim(-2.5, 13)
    ax.set_ylim(-7, 5)
    title = ax.set_title("")
    words = "".join(out["modes"])

    def update(i):
        k = idx[i]
        trail.set_data(*ex.xy(path[:k + 1]))
        car.set_data(*car_outline(*path[k], yaw[k]).T)
        nose.set_data([path[k][0], path[k][0] + 3 * math.cos(yaw[k])],
                      [path[k][1], path[k][1] + 3 * math.sin(yaw[k])])
        title.set_text(f"reeds_shepp {words}, {out['length']:.1f} m — "
                       + ("forward" if directions[k] > 0 else "reversing"))

    ex.save_gif(fig, update, len(idx), IMG / "reeds_shepp_parking.gif", fps=12)
    print("parking", out["modes"], [round(v, 2) for v in out["lengths"]])


# --------------------------------------------------------------------------
# Quintic polynomial
# --------------------------------------------------------------------------

def fig_quintic():
    """A timed manoeuvre; the duration is the shortest one tried that meets the limits."""
    scene = dict(start=[10.0, 10.0, math.radians(10.0)], goal=[30.0, -10.0, math.radians(20.0)],
                 start_speed=1.0, goal_speed=1.0, start_accel=0.1, goal_accel=0.1)
    brisk = ex.call("curve-paths.quintic_polynomial", max_accel=1.0, max_jerk=0.5, **scene)
    gentle = ex.call("curve-paths.quintic_polynomial", max_accel=0.4, max_jerk=0.1, **scene)
    fine = ex.call("curve-paths.quintic_polynomial", max_accel=0.4, max_jerk=0.1, time_step=1.0,
                   **scene)
    none = ex.call("curve-paths.quintic_polynomial", max_accel=0.4, max_jerk=0.1, max_time=20.0,
                   **scene)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
    ax = axes[0]
    for out, color, label in ((brisk, ex.BLUE, "max_jerk=0.5"),
                              (gentle, ex.ORANGE, "max_jerk=0.1"),
                              (fine, ex.GREEN, "max_jerk=0.1, time_step=1")):
        label = f"{label}: {out['duration']:.0f} s"
        ax.plot(*ex.xy(out["path"]), color=color, lw=1.8, label=label)
        ax.plot(*ex.xy(out["path"][::10]), "o", color=color, ms=3)
        for a2, key in zip(axes[1:], ("v", "a", "jerk"), strict=True):
            a2.plot(out["time"], out[key], color=color, lw=1.6)
    pose_arrow(ax, scene["start"], ex.GREEN, 3)
    pose_arrow(ax, scene["goal"], ex.RED, 3)
    ex.equal(ax, "quintic_polynomial (dots: every 1 s)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    for a2, name in zip(axes[1:], ("speed v [m/s]", "acceleration a [m/s$^2$]",
                                   "jerk [m/s$^3$]"), strict=True):
        a2.set_xlabel("time [s]")
        a2.set_title(name)
    for limit, color in ((0.5, ex.BLUE), (0.1, ex.ORANGE)):
        for sign in (1, -1):
            axes[3].axhline(sign * limit, color=color, ls=":", lw=1.2)
    axes[3].text(29.5, 0.5, "limits", color=ex.GREY, va="bottom", ha="right", fontsize=7.5)
    ex.savefig(fig, IMG / "quintic_polynomial.png")
    print("quintic durations:", brisk["duration"], gentle["duration"], fine["duration"],
          "| max_time=20 ->", none["found"], none["reason"])


# --------------------------------------------------------------------------
# GaP graph: route -> spline -> curvature check -> loosened B-spline
# --------------------------------------------------------------------------

G_START, G_GOAL = [5.0, 5.0], [25.0, 25.0]
G_WALLS = ([[float(x), y] for x in range(0, 31) for y in (0.0, 30.0)]
           + [[x, float(y)] for y in range(1, 30) for x in (0.0, 30.0)]
           + [[10.0, float(y)] for y in range(1, 20)]
           + [[20.0, float(y)] for y in range(11, 30)])
G_RADIUS = 1.5            # robot radius [m]: A* margin and the clearance the curve must keep
G_MAX_CURVATURE = 0.6     # the vehicle's limit [1/m]


def build_graph(out: Path) -> Path:
    """A* route, a cubic spline through it, a script that checks the spline's
    curvature, and — when it is too sharp — a script that loops over
    ``curve-paths.bspline`` with growing smoothing until the curve is gentle
    enough and still clear of the obstacles."""
    sg = Subgraph(name="smooth_sg")
    sg.add_node("route", type="tool", tool="grid-planning.a_star",
                inputs={"start": G_START, "goal": G_GOAL, "obstacles": G_WALLS,
                        "resolution": 1.0, "robot_radius": G_RADIUS})
    sg.add_node("spline", type="tool", tool="curve-paths.cubic_spline",
                inputs={"waypoints": Ref("route.path"), "ds": 0.2})
    sg.add_node("check", type="script", script="scripts/check.py",
                inputs={"curvature": Ref("spline.curvature"), "max_curvature": G_MAX_CURVATURE})
    sg.add_node("loosen", type="script", script="scripts/loosen.py",
                inputs={"waypoints": Ref("route.path"), "obstacles": G_WALLS,
                        "max_curvature": G_MAX_CURVATURE, "clearance": G_RADIUS,
                        "smoothings": [0.1, 0.3, 1.0, 3.0]})
    for name in ("interpolated", "approximated", "too_sharp", "no_route"):
        sg.add_exit(name)
        sg.add_edge(name, "END")
    sg.set_on_error("error")
    sg.add_edge("START", "route")
    sg.add_conditional_edges("route", {"True": "spline", "False": "no_route"},
                             router_field="found")
    sg.add_edge("spline", "check")
    sg.add_conditional_edges("check", {"True": "interpolated", "False": "loosen"},
                             router_field="ok")
    sg.add_conditional_edges("loosen", {"True": "approximated", "False": "too_sharp"},
                             router_field="ok")

    wf = Workflow(name="smooth_within_curvature",
                  description="A* route, cubic spline, curvature check; when too sharp, a "
                              "B-spline loosened step by step under a clearance check.")
    wf.add_subgraph(sg)
    wf.add_node("smooth", type="subgraph", ref="smooth_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "smooth")
    wf.add_conditional_edges(
        "smooth", {"interpolated": "done", "approximated": "done", "too_sharp": "abort",
                   "no_route": "abort", "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "smooth_within_curvature", wf_json)

    route = ex.node_output(trace, "smooth_sg.route")
    spline = ex.node_output(trace, "smooth_sg.spline")
    check = ex.node_output(trace, "smooth_sg.check")
    loose = ex.node_output(trace, "smooth_sg.loosen")
    fig, (ax, ak) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax.plot(*ex.xy(G_WALLS), ".", color="black", ms=3)
    ax.plot(*ex.xy(route["path"]), "-", color=ex.GREY, lw=1, label="route: A* cells")
    ax.plot(*ex.xy(spline["path"]), "-", color=ex.ORANGE, lw=1.5, label="spline: cubic_spline")
    ax.plot(*ex.xy(loose["path"]), "-", color=ex.BLUE, lw=2.2,
            label=f"loosen: bspline, smoothing={loose['smoothing']:g}")
    ax.plot(*G_START, "o", color=ex.GREEN, ms=7)
    ax.plot(*G_GOAL, "*", color=ex.RED, ms=11)
    ex.equal(ax, f"clearance of the B-spline: {loose['min_clearance']:.2f} m "
                 f"(needs {G_RADIUS} m)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ak.plot(spline["s"], spline["curvature"], color=ex.ORANGE, lw=1.2,
            label=f"spline: max |k| = {check['max_curvature']:.2f}")
    ak.plot(arc_length(loose["path"]), loose["curvature"], color=ex.BLUE, lw=1.8,
            label=f"loosen: max |k| = {loose['max_curvature']:.2f}")
    for sign in (1, -1):
        ak.axhline(sign * G_MAX_CURVATURE, color=ex.RED, ls=":", lw=1.2)
    ak.text(0.5, G_MAX_CURVATURE, "limit", color=ex.RED, va="bottom", fontsize=7.5)
    ak.set_xlabel("distance along the path [m]")
    ak.set_ylabel("curvature [1/m]")
    ak.set_title("check: ok=" + str(check["ok"]) + " -> loosen: ok=" + str(loose["ok"]))
    ak.legend(loc="lower right", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")
    print("nodes that ran:", ran)
    print("loosen tried [smoothing, max |k|, clearance]:",
          [[round(v, 2) for v in row] for row in loose["tried"]])


if __name__ == "__main__":
    fig_waypoint_splines()
    fig_pose_curves()
    fig_dubins_reeds_shepp()
    gif_parking()
    fig_quintic()
    graph_example()
