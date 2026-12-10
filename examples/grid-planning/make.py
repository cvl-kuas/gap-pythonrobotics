"""Figures, animation and the GaP graph of the grid-planning examples.

    python examples/grid-planning/make.py

Every result is produced by calling the registered tools (``ex.call``) or by
running the graph with ``gap run``; nothing is drawn from made-up data.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import ex  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402

IMG = ex.out_dir(__file__)

# The map of PythonRobotics' a_star.py: a 60 m room with two partitions.
START, GOAL = [10.0, 10.0], [50.0, 50.0]
WALLS = (
    [[float(x), y] for x in range(-10, 61, 1) for y in (-10.0, 60.0)]
    + [[x, float(y)] for y in range(-10, 61, 1) for x in (-10.0, 60.0)]
    + [[20.0, float(y)] for y in range(-10, 40)]
    + [[40.0, float(60 - y)] for y in range(0, 40)]
)
SCENE = dict(start=START, goal=GOAL, obstacles=WALLS, resolution=2.0, robot_radius=1.0)


def draw_scene(ax, obstacles=WALLS, start=START, goal=GOAL):
    ax.plot(*ex.xy(obstacles), ".", color="black", ms=2)
    ax.plot(*start, "o", color=ex.GREEN, ms=7, label="start")
    ax.plot(*goal, "*", color=ex.RED, ms=11, label="goal")
    ex.equal(ax)


def fig_search_planners():
    """The eight graph searches on one map: path length against search effort."""
    names = ["a_star", "dijkstra", "greedy_best_first", "breadth_first",
             "depth_first", "bidirectional_a_star", "bidirectional_breadth_first", "theta_star"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names, strict=True):
        out = ex.call(f"grid-planning.{name}", **SCENE)
        draw_scene(ax)
        ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, lw=2,
                marker="o" if name == "theta_star" else None, ms=4)
        ax.set_title(f"{name}\n{out['length']:.1f} m, {out['expanded']} cells expanded")
    for ax in axes[0]:
        ax.set_xlabel("")
    for ax in axes[:, 1:].flat:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "search_planners.png")


def fig_variants():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, variant in zip(axes, ["beam", "iterative_deepening", "dynamic_weighting", "jump_point"],
                           strict=True):
        # jump_point searches over obstacle corners; in this open room the
        # nearest corner is 14 cells away, beyond the default max_corner=5.
        extra = {"max_corner": 20.0} if variant == "jump_point" else {}
        out = ex.call("grid-planning.a_star_variant", variant=variant, **extra, **SCENE)
        draw_scene(ax)
        style = dict(marker="o", ms=4) if variant == "jump_point" else {}
        ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, lw=2, **style)
        note = f"{out['length']:.1f} m, {out['expanded']} expanded" if out["found"] else out["reason"]
        ax.set_title(f"{variant}\n{note}")
    ex.savefig(fig, IMG / "a_star_variants.png")


def fig_potential_field():
    """A sparse scene where the field works and a wall that traps it."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    open_obs = [[15.0, 25.0], [5.0, 15.0], [20.0, 26.0], [25.0, 25.0]]
    out = ex.call("grid-planning.potential_field", start=[0.0, 10.0], goal=[30.0, 30.0],
                  obstacles=open_obs, resolution=0.5, robot_radius=5.0)
    draw_scene(axes[0], open_obs, [0.0, 10.0], [30.0, 30.0])
    axes[0].plot(*ex.xy(out["path"]), color=ex.BLUE, lw=2)
    axes[0].set_title(f"potential_field: found={out['found']}, {out['length']:.1f} m")
    wall = [[15.0, float(y)] for y in range(10, 31, 2)]
    out = ex.call("grid-planning.potential_field", start=[0.0, 20.0], goal=[30.0, 20.0],
                  obstacles=wall, resolution=0.5, robot_radius=5.0)
    draw_scene(axes[1], wall, [0.0, 20.0], [30.0, 20.0])
    axes[1].plot(*ex.xy(out["path"]), color=ex.ORANGE, lw=2)
    axes[1].set_title(f"local minimum: found={out['found']}\n{out['reason']}", fontsize=8)
    ex.savefig(fig, IMG / "potential_field.png")


def fig_bug():
    obstacles = ([[float(x), float(y)] for x in range(20, 40) for y in range(20, 40)]
                 + [[float(x), float(y)] for x in range(60, 100) for y in range(40, 80)]
                 + [[float(x), float(y)] for x in range(120, 140) for y in range(80, 100)])
    start, goal = [0.0, 0.0], [167.0, 50.0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, variant in zip(axes, ["bug0", "bug1", "bug2"], strict=True):
        out = ex.call("grid-planning.bug", variant=variant, start=start, goal=goal,
                      obstacles=obstacles, resolution=1.0, robot_radius=0.0)
        draw_scene(ax, obstacles, start, goal)
        ax.plot(*ex.xy(out["path"]), color=ex.BLUE, lw=1.6)
        ax.set_title(f"bug: {variant} — found={out['found']}, {out['length']:.0f} m")
    ex.savefig(fig, IMG / "bug.png")


def fig_flow_field():
    obstacles = ([[float(x), 12.0] for x in range(5, 16)] + [[12.0, float(y)] for y in range(2, 9)])
    zones = [[float(x), float(y), 6.0] for x in range(2, 9) for y in range(4, 9)]
    out = ex.call("grid-planning.flow_field", start=[2.0, 2.0], goal=[16.0, 17.0],
                  obstacles=obstacles, bounds=[0.0, 0.0, 19.0, 19.0], resolution=1.0,
                  robot_radius=0.0, cost_zones=zones)
    field = np.array(out["integration_field"]).T          # [iy][ix] for imshow
    flow = np.array(out["flow"])
    ox, oy = out["origin"]
    res = out["resolution"]
    fig, ax = plt.subplots(figsize=(5.6, 5))
    shown = np.ma.masked_less(field, 0)
    im = ax.imshow(shown, origin="lower", cmap="viridis_r",
                   extent=[ox - res / 2, ox + res * field.shape[1] - res / 2,
                           oy - res / 2, oy + res * field.shape[0] - res / 2])
    ix, iy = np.meshgrid(np.arange(flow.shape[0]), np.arange(flow.shape[1]), indexing="ij")
    ax.quiver(ox + ix * res, oy + iy * res, flow[..., 0], flow[..., 1],
              color="white", scale=30, width=0.004)
    ax.plot(*ex.xy(zones), "s", color=ex.ORANGE, ms=3, alpha=0.5, label="slow terrain")
    ax.plot(*ex.xy(obstacles), "s", color="black", ms=6)
    ax.plot(*ex.xy(out["path"]), color=ex.RED, lw=2, label="path from start")
    ax.plot(2, 2, "o", color=ex.GREEN)
    ax.plot(16, 17, "*", color=ex.RED, ms=12)
    fig.colorbar(im, ax=ax, label="cost to goal", shrink=0.8)
    ax.grid(False)
    ax.legend(loc="lower right", frameon=True)
    ex.equal(ax, "flow_field: cost-to-goal and move directions")
    ex.savefig(fig, IMG / "flow_field.png")


def replanning():
    """D* and D* Lite drive the same map while a wall appears; animate D* Lite."""
    base = dict(start=[10.0, 10.0], goal=[50.0, 50.0], resolution=1.0, robot_radius=0.0,
                obstacles=WALLS)
    # A wall across the corridor between the partitions, noticed after 30 moves.
    appear = 30
    new = [[float(x), 30.0, appear] for x in range(21, 34)]
    plan = ex.call("grid-planning.a_star", **base)
    lite = ex.call("grid-planning.d_star_lite", new_obstacles=new, **base)
    dstar = ex.call("grid-planning.d_star", new_obstacles=new, **base)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    for ax, out, name in ((axes[0], dstar, "d_star"), (axes[1], lite, "d_star_lite")):
        draw_scene(ax)
        ax.plot(*ex.xy(plan["path"]), "--", color=ex.GREY, lw=1.2, label="plan without the new wall")
        ax.plot(*ex.xy(new), "s", color=ex.RED, ms=4, label="wall that appears")
        ax.plot(*ex.xy(out["path"]), color=ex.BLUE, lw=2, label="cells driven")
        ax.set_title(f"{name}: {out['length']:.1f} m driven, {out['replans']} replans")
    axes[0].legend(loc="lower right", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "replanning.png")

    path = lite["path"]
    idx = ex.frame_indices(len(path), 70)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    draw_scene(ax)
    ax.plot(*ex.xy(plan["path"]), "--", color=ex.GREY, lw=1)
    wall, = ax.plot([], [], "s", color=ex.RED, ms=4)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2)
    robot, = ax.plot([], [], "o", color=ex.BLUE, ms=8)
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        trail.set_data(*ex.xy(path[:k + 1]))
        robot.set_data([path[k][0]], [path[k][1]])
        if k >= appear:
            wall.set_data(*ex.xy(new))
        title.set_text(f"d_star_lite: move {k}" + ("  (wall reported, replanned)" if k >= appear else ""))

    ex.save_gif(fig, update, len(idx), IMG / "d_star_lite.gif", fps=10)


# --------------------------------------------------------------------------
# GaP graph: plan with a wide safety margin, fall back to a tight one, smooth
# --------------------------------------------------------------------------

#: Posts that narrow the gap at the end of the first partition to 10 m.
POSTS = [[20.0, 50.0]]


def build_graph(out: Path) -> Path:
    """One subgraph. ``wide`` plans with a 6 m margin; when it reports
    ``found: False`` the conditional edge routes to ``tight`` (1 m margin).
    Whichever succeeded feeds its own spline node."""
    scene = dict(start=START, goal=GOAL, obstacles=WALLS + POSTS, resolution=1.0)
    sg = Subgraph(name="plan_sg")
    sg.add_node("wide", type="tool", tool="grid-planning.a_star",
                inputs={**scene, "robot_radius": 6.0})
    sg.add_node("tight", type="tool", tool="grid-planning.a_star",
                inputs={**scene, "robot_radius": 1.0})
    sg.add_node("smooth_wide", type="tool", tool="curve-paths.cubic_spline",
                inputs={"waypoints": Ref("wide.path"), "ds": 0.5})
    sg.add_node("smooth_tight", type="tool", tool="curve-paths.cubic_spline",
                inputs={"waypoints": Ref("tight.path"), "ds": 0.5})
    sg.add_exit("planned_wide")
    sg.add_exit("planned_tight")
    sg.add_exit("blocked")
    sg.set_on_error("error")                       # a raise anywhere → "error" exit
    sg.add_edge("START", "wide")
    # Tools report an unreachable goal as found=False, they do not raise.
    sg.add_conditional_edges("wide", {"True": "smooth_wide", "False": "tight"},
                             router_field="found")
    sg.add_conditional_edges("tight", {"True": "smooth_tight", "False": "blocked"},
                             router_field="found")
    for src, dst in [("smooth_wide", "planned_wide"), ("smooth_tight", "planned_tight"),
                     ("planned_wide", "END"), ("planned_tight", "END"), ("blocked", "END")]:
        sg.add_edge(src, dst)

    wf = Workflow(name="plan_with_fallback",
                  description="A* with a wide safety margin, falling back to a tight one, "
                              "then a cubic spline through the route.")
    wf.add_subgraph(sg)
    wf.add_node("plan", type="subgraph", ref="plan_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "plan")
    wf.add_conditional_edges(
        "plan", {"planned_wide": "done", "planned_tight": "done",
                 "blocked": "abort", "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "plan_with_fallback", wf_json)

    wide = ex.node_output(trace, "plan_sg.wide")
    tight = ex.node_output(trace, "plan_sg.tight")
    smooth = ex.node_output(trace, "plan_sg.smooth_tight")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    draw_scene(ax)
    ax.plot(*ex.xy(POSTS), "s", color="black", ms=5)
    ax.plot(*ex.xy(tight["path"]), "-", color=ex.GREY, lw=1, label="tight: A* route (1 m margin)")
    ax.plot(*ex.xy(smooth["path"]), "-", color=ex.BLUE, lw=2.2, label="smooth_tight: cubic spline")
    ax.set_title(f"wide: found={wide['found']} ({wide['reason']})\n"
                 f"tight: found={tight['found']}, {tight['length']:.1f} m", fontsize=8)
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")
    print("nodes that ran:", ran)


if __name__ == "__main__":
    fig_search_planners()
    fig_variants()
    fig_potential_field()
    fig_bug()
    fig_flow_field()
    replanning()
    graph_example()
