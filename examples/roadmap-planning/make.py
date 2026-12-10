"""Figures, animations and the GaP graph of the roadmap-planning examples.

    python examples/roadmap-planning/make.py

Every path is produced by calling the registered tools (``ex.call``) or by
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
from matplotlib.patches import Circle, Polygon  # noqa: E402
from scipy.spatial import Voronoi  # noqa: E402

IMG = ex.out_dir(__file__)
VIS = "roadmap-planning.visibility_road_map"
VOR = "roadmap-planning.voronoi_road_map"

START, GOAL = [10.0, 10.0], [50.0, 50.0]
# The demo scene of PythonRobotics' visibility_road_map.py.
POLYGONS = [
    [[20.0, 20.0], [30.0, 20.0], [15.0, 30.0]],
    [[40.0, 50.0], [45.0, 40.0], [50.0, 20.0], [40.0, 40.0]],
    [[20.0, 40.0], [30.0, 45.0], [30.0, 60.0], [20.0, 50.0]],
]
# The demo scene of voronoi_road_map.py: a walled box with two partitions.
WALLS = (
    [[float(i), 0.0] for i in range(60)] + [[60.0, float(i)] for i in range(60)]
    + [[float(i), 60.0] for i in range(61)] + [[0.0, float(i)] for i in range(61)]
    + [[20.0, float(i)] for i in range(40)] + [[40.0, 60.0 - i] for i in range(40)]
)
# A sparse scene on which upstream's sampled collision check misses a point.
LATTICE = dict(
    start=[-1.0, -1.0], goal=[13.0, 13.0], robot_radius=1.0,
    obstacles=[[0.0, 1.0], [0.0, 5.0], [1.0, 2.0], [2.0, 4.0], [3.0, 12.0], [5.0, 2.0],
               [5.0, 4.0], [7.0, 5.0], [7.0, 6.0], [8.0, 10.0], [8.0, 11.0], [9.0, 4.0],
               [11.0, 3.0], [12.0, 3.0]])


def seg_dist(p, a, b):
    """Distance from point ``p`` to segment ``ab``."""
    p, a, b = (np.asarray(v, dtype=float) for v in (p, a, b))
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-300), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def clearance_to_points(path, points):
    """Smallest distance between the path's segments and the obstacle points."""
    return min(seg_dist(o, a, b) for a, b in zip(path, path[1:], strict=False) for o in points)


def clearance_to_polygons(path, polygons, step=0.25):
    """Smallest distance between points sampled along the path and the polygon edges."""
    best = math.inf
    for a, b in zip(path, path[1:], strict=False):
        n = max(1, math.ceil(math.dist(a, b) / step))
        for k in range(n + 1):
            p = [a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n]
            for poly in polygons:
                for c, d in zip(poly, poly[1:] + poly[:1], strict=True):
                    best = min(best, seg_dist(p, c, d))
    return best


def draw_polygons(ax, start=START, goal=GOAL):
    for poly in POLYGONS:
        ax.add_patch(Polygon(poly, fc="#9A9A9A", ec="black", lw=0.8, zorder=2))
    ax.plot(*start, "o", color=ex.GREEN, ms=7, label="start", zorder=5)
    ax.plot(*goal, "*", color=ex.RED, ms=11, label="goal", zorder=5)
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 68)
    ex.equal(ax)


# --------------------------------------------------------------------------
# Visibility road map
# --------------------------------------------------------------------------

def fig_visibility():
    """expand_distance moves the corners; min_clearance is what guarantees a gap."""
    cases = [dict(expand_distance=1.0), dict(expand_distance=5.0),
             dict(expand_distance=5.0, min_clearance=4.0),
             dict(expand_distance=8.0, min_clearance=4.0)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.1), sharey=True)
    for ax, kwargs in zip(axes, cases, strict=True):
        out = ex.call(VIS, start=START, goal=GOAL, obstacles=POLYGONS, **kwargs)
        draw_polygons(ax)
        label = ", ".join(f"{k}={v:g}" for k, v in kwargs.items())
        if out["found"]:
            gap = clearance_to_polygons(out["path"], POLYGONS)
            ax.plot(*ex.xy(out["path"]), "-o", color=ex.BLUE, lw=2, ms=4, zorder=4)
            note = f"{out['length']:.1f} m, {out['n_nodes']} nodes\nclosest approach {gap:.2f} m"
        else:
            note = f"found=False, {out['n_nodes']} nodes\ngoal not connected to start"
            assert "not connected" in out["reason"]
        ax.set_title(f"{label}\n{note}", fontsize=8.5)
        print(f"  visibility {label}: {out['found']} {out['length']:.2f} m, {out['n_nodes']} nodes, "
              f"{len(out['path'])} waypoints, {out['reason']}")
    for ax in axes[1:]:
        ax.set_ylabel("")
    axes[0].legend(loc="upper left", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "visibility.png")


def gif_expand_distance():
    """The same query while expand_distance grows from 0.5 m to 12 m."""
    values = [0.5 + 0.25 * i for i in range(47)]
    outs = [ex.call(VIS, start=START, goal=GOAL, obstacles=POLYGONS, expand_distance=e)
            for e in values]
    fig, ax = plt.subplots(figsize=(4.4, 4.9))
    draw_polygons(ax)
    line, = ax.plot([], [], "-o", color=ex.BLUE, lw=2, ms=4, zorder=4)
    title = ax.set_title("", fontsize=9)

    def update(i):
        out = outs[i]
        line.set_data(*ex.xy(out["path"]))
        title.set_text(f"visibility_road_map, expand_distance = {values[i]:5.2f} m\n"
                       + (f"{out['length']:.1f} m, {len(out['path'])} waypoints" if out["found"]
                          else "found=False"))

    print(f"  expand sweep: found {sum(o['found'] for o in outs)}/{len(outs)}, lengths "
          f"{outs[0]['length']:.2f} .. {outs[-1]['length']:.2f}, "
          f"monotonic {all(a['length'] <= b['length'] + 1e-9 for a, b in zip(outs, outs[1:], strict=False))}")
    ex.save_gif(fig, update, len(outs), IMG / "expand_distance.gif", fps=8)


# --------------------------------------------------------------------------
# Voronoi road map
# --------------------------------------------------------------------------

def fig_voronoi():
    """The Voronoi path against the shortest grid path with the same robot radius."""
    radius = 5.0
    out = ex.call(VOR, start=START, goal=GOAL, obstacles=WALLS, robot_radius=radius)
    short = ex.call("grid-planning.a_star", start=START, goal=GOAL, obstacles=WALLS,
                    resolution=2.0, robot_radius=radius)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    # Illustration only: the Voronoi vertices of the obstacle points, computed
    # here with scipy. The tool builds its road map from these but returns
    # only the path and the node count.
    vertices = Voronoi(np.array(WALLS)).vertices
    inside = vertices[(vertices[:, 0] > 0) & (vertices[:, 0] < 60)
                      & (vertices[:, 1] > 0) & (vertices[:, 1] < 60)]
    ax.plot(inside[:, 0], inside[:, 1], ".", color=ex.ORANGE, ms=3,
            label="Voronoi vertices of the points (scipy)")
    ax.plot(*ex.xy(WALLS), ".", color="black", ms=2)
    gap_v = clearance_to_points(out["path"], WALLS)
    gap_s = clearance_to_points(short["path"], WALLS)
    ax.plot(*ex.xy(short["path"]), "--", color=ex.GREY, lw=1.5,
            label=f"grid-planning.a_star: {short['length']:.1f} m, closest {gap_s:.1f} m")
    ax.plot(*ex.xy(out["path"]), "-o", color=ex.BLUE, lw=2, ms=3,
            label=f"voronoi_road_map: {out['length']:.1f} m, closest {gap_v:.1f} m")
    ax.plot(*START, "o", color=ex.GREEN, ms=7)
    ax.plot(*GOAL, "*", color=ex.RED, ms=11)
    ax.set_ylim(-14, 62)
    ax.legend(loc="lower center", fontsize=7, frameon=True)
    ex.equal(ax, f"voronoi_road_map, robot_radius={radius:g}: {out['n_nodes']} road-map nodes")
    print(f"  voronoi {out['length']:.2f} m gap {gap_v:.2f}, nodes {out['n_nodes']}, "
          f"waypoints {len(out['path'])}; a_star {short['length']:.2f} m gap {gap_s:.2f}; "
          f"{len(inside)} vertices drawn")
    ex.savefig(fig, IMG / "voronoi.png")


def fig_collision_check():
    """Exact segment test (default) against upstream's sampled test."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.6), sharey=True)
    radius = LATTICE["robot_radius"]
    for ax, check, colour in ((axes[0], "exact", ex.BLUE), (axes[1], "upstream", ex.ORANGE)):
        out = ex.call(VOR, collision_check=check, **LATTICE)
        gap = clearance_to_points(out["path"], LATTICE["obstacles"])
        for x, y in LATTICE["obstacles"]:
            ax.add_patch(Circle((x, y), radius, fc="#E4E4E4", ec="none", zorder=1))
        ax.plot(*ex.xy(LATTICE["obstacles"]), ".", color="black", ms=5, zorder=2)
        ax.plot(*ex.xy(out["path"]), "-o", color=colour, lw=2, ms=4, zorder=4)
        ax.plot(*LATTICE["start"], "o", color=ex.GREEN, ms=7, zorder=5)
        ax.plot(*LATTICE["goal"], "*", color=ex.RED, ms=11, zorder=5)
        ex.equal(ax, f'collision_check="{check}"\n{out["length"]:.2f} m, closest point {gap:.2f} m '
                     f"(robot_radius = {radius:g} m)")
        ax.title.set_fontsize(8.5)
        print(f"  lattice {check}: {out['length']:.2f} m, gap {gap:.3f}, path {out['path']}")
    axes[1].set_ylabel("")
    ex.savefig(fig, IMG / "collision_check.png")


# --------------------------------------------------------------------------
# GaP graph: plan a patrol tour leg by leg, smooth it, drive it
# --------------------------------------------------------------------------

STOPS = [[10.0, 10.0], [50.0, 50.0], [55.0, 12.0], [10.0, 10.0]]
TOUR = dict(stops=STOPS, obstacles=POLYGONS, expand_distance=8.0, min_clearance=3.0, spacing=4.0)


def build_graph(out: Path) -> Path:
    """One subgraph. The script node ``tour`` loops over the stops with
    ``ctx.tool("roadmap-planning.visibility_road_map", ...)``; when every leg
    is found, the tour is smoothed with a cubic spline and driven by pure
    pursuit. Both conditions route on an output field of the node before."""
    sg = Subgraph(name="patrol_sg")
    sg.add_node("tour", type="script", script="scripts/patrol.py", inputs=TOUR)
    sg.add_node("spline", type="tool", tool="curve-paths.cubic_spline",
                inputs={"waypoints": Ref("tour.path"), "ds": 0.5})
    sg.add_exit("blocked")
    sg.add_node("drive", type="tool", tool="path-tracking.simulate",
                inputs={"controller": "pure_pursuit", "path": Ref("spline.path"),
                        "target_speed": 3.0, "wheelbase": 1.0, "max_time": 200.0})
    sg.add_exit("patrolled")
    sg.add_exit("not_finished")
    sg.set_on_error("error")                       # a raise anywhere → "error" exit
    sg.add_edge("START", "tour")
    sg.add_conditional_edges("tour", {"True": "spline", "False": "blocked"}, router_field="found")
    sg.add_edge("spline", "drive")
    sg.add_conditional_edges("drive", {"True": "patrolled", "False": "not_finished"},
                             router_field="reached_goal")
    for name in ("blocked", "patrolled", "not_finished"):
        sg.add_edge(name, "END")

    wf = Workflow(name="patrol_tour",
                  description="Visibility road map from stop to stop, a cubic spline through "
                              "the tour, and a pure-pursuit drive along it.")
    wf.add_subgraph(sg)
    wf.add_node("patrol", type="subgraph", ref="patrol_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "patrol")
    wf.add_conditional_edges(
        "patrol", {"patrolled": "done", "blocked": "abort", "not_finished": "abort",
                   "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "patrol_tour", wf_json)

    tour = ex.node_output(trace, "patrol_sg.tour")
    spline = ex.node_output(trace, "patrol_sg.spline")
    drive = ex.node_output(trace, "patrol_sg.drive")
    traj = drive["trajectory"]
    gap_spline = clearance_to_polygons(spline["path"], POLYGONS)
    gap_drive = clearance_to_polygons([p[:2] for p in traj], POLYGONS)
    print(f"  tour: {tour['found']} legs {[round(v, 2) for v in tour['leg_lengths']]} total "
          f"{tour['length']:.2f}, {len(tour['corners'])} corners, {len(tour['path'])} resampled; "
          f"spline {spline['length']:.2f} m gap {gap_spline:.2f}; drive reached={drive['reached_goal']} "
          f"t={drive['time'][-1]:.1f} s, max err {drive['max_cross_track_error']:.2f}, "
          f"rms {drive['rms_cross_track_error']:.2f}, gap {gap_drive:.2f}, end {traj[-1]}")

    def scene(figsize):
        fig, ax = plt.subplots(figsize=figsize)
        draw_polygons(ax, STOPS[0], STOPS[0])
        ax.lines[-1].remove()                      # the tour ends where it starts
        ax.plot(*ex.xy(STOPS[1:-1]), "s", color=ex.RED, ms=6, zorder=5, label="stops")
        ax.plot(*ex.xy(tour["corners"]), "-", color=ex.GREY, lw=1, zorder=3,
                label="tour: road-map legs")
        return fig, ax

    fig, ax = scene((5.2, 5.5))
    ax.plot(*ex.xy(spline["path"]), "-", color=ex.ORANGE, lw=1.5, zorder=4, label="spline: cubic spline")
    ax.plot(*ex.xy(traj), "-", color=ex.BLUE, lw=2, zorder=4, label="drive: pure-pursuit rollout")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7, frameon=True)
    ax.set_title(f"tour: {tour['length']:.1f} m in {len(tour['leg_lengths'])} legs; "
                 f"drive: reached_goal={drive['reached_goal']}, {drive['time'][-1]:.0f} s\n"
                 f"max cross-track error {drive['max_cross_track_error']:.2f} m, "
                 f"closest approach to a polygon {gap_drive:.2f} m", fontsize=8)
    ex.savefig(fig, IMG / "graph_result.png")

    idx = ex.frame_indices(len(traj), 56)
    fig, ax = scene((4.2, 4.7))
    ax.plot(*ex.xy(spline["path"]), "-", color=ex.ORANGE, lw=1, zorder=4)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2, zorder=4)
    robot, = ax.plot([], [], "o", color=ex.BLUE, mec="black", ms=8, zorder=6)
    nose, = ax.plot([], [], "-", color="black", lw=1.5, zorder=7)   # heading, 3 m long
    title = ax.set_title("", fontsize=9)

    def update(i):
        k = idx[i]
        trail.set_data(*ex.xy(traj[:k + 1]))
        x, y, yaw = traj[k][:3]
        robot.set_data([x], [y])
        nose.set_data([x, x + 3.0 * math.cos(yaw)], [y, y + 3.0 * math.sin(yaw)])
        title.set_text(f"drive node (pure pursuit): t = {drive['time'][k]:5.1f} s")

    ex.save_gif(fig, update, len(idx), IMG / "graph_result.gif", fps=10)
    print("nodes that ran:", ran)


if __name__ == "__main__":
    fig_visibility()
    gif_expand_distance()
    fig_voronoi()
    fig_collision_check()
    graph_example()
