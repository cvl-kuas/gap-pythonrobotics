"""Figures, animations and the GaP graph of the spacetime-planning examples.

    python examples/spacetime-planning/make.py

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
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402

IMG = ex.out_dir(__file__)
B = "spacetime-planning."
GRID = [21, 21]                                    # PythonRobotics' demo grid
COLOURS = [ex.BLUE, ex.ORANGE, ex.GREEN, ex.PURPLE, ex.RED, "#56B4E9"]


def obstacles(arrangement, n, grid=GRID, t_max=98, **kw):
    return ex.call(B + "random_dynamic_obstacles", grid_size=grid, n=n, t_max=t_max,
                   arrangement=arrangement, **kw)["trajectories"]


def at(trajectory, t):
    """Cell of an obstacle or robot at step ``t`` (it stays on its last cell)."""
    return trajectory[min(t, len(trajectory) - 1)]


def waits(path):
    return sum(1 for a, b in zip(path, path[1:], strict=False) if a[:2] == b[:2])


def grid_axes(ax, grid, title=None):
    ax.set_xlim(-0.6, grid[0] - 0.4)
    ax.set_ylim(-0.6, grid[1] - 0.4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(0, grid[0], 5 if grid[0] > 12 else 2))
    ax.set_yticks(range(0, grid[1], 5 if grid[1] > 12 else 2))
    ax.set_xlabel("x [cell]")
    ax.set_ylabel("y [cell]")
    if title:
        ax.set_title(title)


class Scene:
    """Artists of one grid panel: moving obstacles, robots with trails, goals."""

    def __init__(self, ax, grid, moving, paths, static=(), ms=5.0, colours=COLOURS):
        self.moving, self.paths = moving, paths
        grid_axes(ax, grid)
        if static:
            ax.plot(*ex.xy(static), "s", color=ex.GREY, ms=ms * 1.6)
        self.obs, = ax.plot([], [], "s", color="black", ms=ms)
        self.trails, self.robots = [], []
        for path, colour in zip(paths, colours, strict=False):
            if not path:
                continue
            ax.plot(*path[0][:2], "o", mfc="none", color=colour, ms=ms + 3)
            ax.plot(*path[-1][:2], "*", color=colour, ms=ms + 6)
            self.trails.append(ax.plot([], [], "-", color=colour, lw=1.6, alpha=0.7)[0])
            self.robots.append(ax.plot([], [], "o", color=colour, ms=ms + 2, mec="white")[0])
        self.shown = [p for p in paths if p]

    def draw(self, t):
        self.obs.set_data(*ex.xy([at(tr, t) for tr in self.moving]) if self.moving else ([], []))
        for path, trail, robot in zip(self.shown, self.trails, self.robots, strict=True):
            k = min(t, len(path) - 1)
            trail.set_data(*ex.xy(path[:k + 1]))
            robot.set_data([path[k][0]], [path[k][1]])


# --------------------------------------------------------------------------
# The obstacle generator
# --------------------------------------------------------------------------

def fig_obstacles():
    """The three arrangements: where every obstacle is during the first 30 steps."""
    cases = [("random", dict(n=40, seed=1)), ("side_to_side", dict(n=250)),
             ("narrow_corridor", dict(n=20))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (name, kw) in zip(axes, cases, strict=True):
        moving = obstacles(name, **kw)
        grid_axes(ax, GRID, f'arrangement="{name}", n={kw["n"]}\n{len(moving)} trajectories')
        for tr in moving:
            ax.plot(*ex.xy(tr[:31]), "-", color=ex.BLUE, lw=1.2, alpha=0.6)
        ax.plot(*ex.xy([tr[0] for tr in moving]), "s", color="black", ms=4, label="cell at t = 0")
        ax.plot([], [], "-", color=ex.BLUE, label="cells visited, t = 0..30")
    for ax in axes[1:]:
        ax.set_ylabel("")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
    ex.savefig(fig, IMG / "obstacles.png")


# --------------------------------------------------------------------------
# One robot: space-time A* and SIPP
# --------------------------------------------------------------------------

def single_robot():
    """Upstream's sweeping scene: both planners arrive at the same step."""
    moving = obstacles("side_to_side", 250)        # one sweeper per row
    scene = dict(grid_size=GRID, start=[1, 18], goal=[19, 19], dynamic_obstacles=moving,
                 max_time=98)
    a_star = ex.call(B + "space_time_a_star", **scene)
    sipp = ex.call(B + "safe_interval", **scene)
    print(f"sweeping scene: a_star t={a_star['arrival_time']} expanded={a_star['expanded']}, "
          f"sipp t={sipp['arrival_time']} expanded={sipp['expanded']}")

    # Static summary: distance to the goal over time, and the search effort.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.1, 1.3, 0.8]})
    grid_axes(axes[0], GRID, "paths (obstacles drawn at t = 0)")
    axes[0].plot(*ex.xy([tr[0] for tr in moving]), "s", color="black", ms=4)
    for out, colour, name, ls in ((a_star, ex.BLUE, "space_time_a_star", "-"),
                                  (sipp, ex.ORANGE, "safe_interval", "--")):
        axes[0].plot(*ex.xy(out["path"]), ls, color=colour, lw=2, label=name)
        dist = [abs(x - 19) + abs(y - 19) for x, y, _ in out["path"]]
        axes[1].plot(range(len(dist)), dist, ls, color=colour, lw=2,
                     label=f"{name}: arrives at t = {out['arrival_time']}")
    axes[0].plot(1, 18, "o", color=ex.GREEN, ms=7)
    axes[0].plot(19, 19, "*", color=ex.RED, ms=11)
    axes[0].legend(loc="lower right", fontsize=7, frameon=True)
    axes[1].set_xlabel("time step t")
    axes[1].set_ylabel("Manhattan distance to goal [cells]")
    axes[1].set_title("progress towards the goal")
    axes[1].legend(fontsize=7)
    bars = axes[2].bar(["space_time\n_a_star", "safe\n_interval"],
                       [a_star["expanded"], sipp["expanded"]], color=[ex.BLUE, ex.ORANGE])
    axes[2].bar_label(bars)
    axes[2].set_title("nodes expanded")
    axes[2].grid(axis="x", visible=False)
    ex.savefig(fig, IMG / "single_robot.png")

    fig, ax = plt.subplots(figsize=(4.6, 4.8))
    view = Scene(ax, GRID, moving, [a_star["path"]])
    title = ax.set_title("")
    n = a_star["arrival_time"] + 5

    def update(t):
        view.draw(t)
        title.set_text(f"space_time_a_star: t = {min(t, a_star['arrival_time'])}"
                       + ("  (arrived)" if t >= a_star["arrival_time"] else ""))

    ex.save_gif(fig, update, n, IMG / "space_time_a_star.gif", fps=8)


def sipp_random():
    """A crowded random scene, solved with safe_interval."""
    moving = obstacles("random", 160, seed=4, avoid_points=[[1, 1], [19, 19]])
    scene = dict(grid_size=GRID, start=[1, 1], goal=[19, 19], dynamic_obstacles=moving, max_time=98)
    sipp = ex.call(B + "safe_interval", **scene)
    a_star = ex.call(B + "space_time_a_star", **scene)
    print(f"random scene: sipp t={sipp['arrival_time']} expanded={sipp['expanded']} "
          f"waits={waits(sipp['path'])}; a_star t={a_star['arrival_time']} "
          f"expanded={a_star['expanded']}")
    fig, ax = plt.subplots(figsize=(4.6, 4.8))
    view = Scene(ax, GRID, moving, [sipp["path"]], colours=[ex.ORANGE])
    title = ax.set_title("")
    arrival = sipp["arrival_time"]

    def update(t):
        view.draw(t)
        k = min(t, arrival)
        waiting = 0 < k and sipp["path"][k][:2] == sipp["path"][k - 1][:2] and t <= arrival
        title.set_text(f"safe_interval: t = {k}"
                       + ("  (arrived)" if t >= arrival else "  (waiting)" if waiting else ""))

    ex.save_gif(fig, update, arrival + 5, IMG / "safe_interval.gif", fps=8)
    return sipp, a_star


def sipp_variants():
    """The 5 x 5 scene where upstream's SIPP is twice as slow as A*."""
    moving = [
        [[3, 3], [3, 3], [3, 3], [3, 2], [3, 2], [3, 2], [3, 2], [3, 3], [3, 3], [3, 3], [3, 4],
         [3, 4], [3, 4]],
        [[1, 2], [1, 1], [1, 1], [2, 1], [2, 1], [2, 1], [2, 1], [1, 1], [1, 1], [1, 1], [1, 1],
         [1, 1], [1, 1]],
        [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1],
         [1, 1], [1, 1]]]
    scene = dict(grid_size=[5, 5], start=[2, 0], goal=[2, 4], dynamic_obstacles=moving,
                 max_time=12, after_end="vanish")
    runs = [("space_time_a_star", ex.call(B + "space_time_a_star", **scene), ex.BLUE),
            ('safe_interval\nvariant="corrected"', ex.call(B + "safe_interval", **scene), ex.ORANGE),
            ('safe_interval\nvariant="upstream"',
             ex.call(B + "safe_interval", variant="upstream", **scene), ex.RED)]
    print("5x5 scene arrivals:", [out["arrival_time"] for _, out, _ in runs])
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.5), sharey=True)
    views = [Scene(ax, [5, 5], moving, [out["path"]], ms=9, colours=[colour])
             for ax, (_, out, colour) in zip(axes, runs, strict=True)]
    titles = [ax.set_title("", fontsize=8) for ax in axes]
    for ax in axes[1:]:
        ax.set_ylabel("")
    hold = 4                                          # frames per time step

    def update(i):
        t = i // hold
        for view, title, (name, out, _) in zip(views, titles, runs, strict=True):
            view.draw(t)
            done = t >= out["arrival_time"]
            title.set_text(f"{name}\nt = {min(t, out['arrival_time'])}"
                           + ("  (arrived)" if done else ""))

    ex.save_gif(fig, update, 11 * hold, IMG / "sipp_variants.gif", fps=8)


# --------------------------------------------------------------------------
# Several robots
# --------------------------------------------------------------------------

def fleet():
    """Six robots through upstream's corridor wall, parked or vanishing at the goal."""
    moving = obstacles("narrow_corridor", 20)
    robots = [{"start": [1, i], "goal": [19, 19 - i]} for i in range(1, 7)]
    kw = dict(grid_size=GRID, robots=robots, dynamic_obstacles=moving, max_time=98,
              planner="safe_interval")
    stay = ex.call(B + "priority_based", **kw)
    vanish = ex.call(B + "priority_based", at_goal="vanish", **kw)
    for name, out in (("stay", stay), ("vanish", vanish)):
        print(f"corridor at_goal={name}: arrivals={out['arrival_times']} "
              f"makespan={out['makespan']} sum={out['sum_of_costs']} expanded={out['expanded']}")

    fig, ax = plt.subplots(figsize=(4.8, 5.0))
    view = Scene(ax, GRID, moving, stay["paths"])
    title = ax.set_title("")
    idx = list(range(0, stay["makespan"] + 1)) + [stay["makespan"]] * 5

    def update(i):
        t = idx[i]
        view.draw(t)
        arrived = sum(1 for a in stay["arrival_times"] if a <= t)
        title.set_text(f"priority_based, 6 robots: t = {t}, {arrived} arrived")

    ex.save_gif(fig, update, len(idx), IMG / "priority_based.gif", fps=8)

    # When does each robot stand still, and when does it arrive?
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, sharex=True)
    for ax, out, name in ((axes[0], stay, 'at_goal="stay" (default)'),
                          (axes[1], vanish, 'at_goal="vanish" (upstream)')):
        for r, (path, colour) in enumerate(zip(out["paths"], COLOURS, strict=True)):
            moves = [(a[2], 1) for a, b in zip(path, path[1:], strict=False) if a[:2] != b[:2]]
            held = [(a[2], 1) for a, b in zip(path, path[1:], strict=False) if a[:2] == b[:2]]
            ax.broken_barh(moves, (r - 0.35, 0.7), color=colour)
            ax.broken_barh(held, (r - 0.35, 0.7), color=colour, alpha=0.3)
            ax.plot(path[-1][2], r, "*", color="black", ms=8)
        ax.set_title(f"{name}\nmakespan {out['makespan']}, sum of costs {out['sum_of_costs']}")
        ax.set_xlabel("time step t")
        ax.set_yticks(range(len(robots)))
        ax.set_yticklabels([f"robot {r}" for r in range(len(robots))])
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].plot([], [], "s", color=ex.GREY, label="moving")
    axes[0].plot([], [], "s", color=ex.GREY, alpha=0.3, label="waiting")
    axes[0].plot([], [], "*", color="black", label="arrival")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), fontsize=7, ncol=3)
    ex.savefig(fig, IMG / "priority_timeline.png")


# --------------------------------------------------------------------------
# GaP graph: plan a fleet in the given order, re-plan longest-first on failure
# --------------------------------------------------------------------------

AISLE_GRID = [12, 8]
#: Shelves on both sides of a dead-end aisle (column x = 8, rows 4..7).
SHELVES = [[x, y] for y in range(4, 8) for x in (7, 9)]
#: Robot 0 has the shortest trip and parks at the aisle entrance.
ROBOTS = [{"start": [6, 2], "goal": [8, 4]},
          {"start": [0, 0], "goal": [8, 7]},
          {"start": [2, 6], "goal": [8, 6]}]


def build_graph(out: Path) -> Path:
    """``traffic`` generates moving obstacles; ``given`` plans the robots in
    list order. When it reports ``found: False`` the conditional edge routes
    to ``longest_first``, which plans the same fleet in another order."""
    keep_clear = [r[k] for r in ROBOTS for k in ("start", "goal")] + SHELVES + [[8, 5]]
    fleet_in = {"grid_size": AISLE_GRID, "robots": ROBOTS, "static_obstacles": SHELVES,
                "dynamic_obstacles": Ref("traffic.trajectories"), "max_time": 40}
    sg = Subgraph(name="fleet_sg")
    sg.add_node("traffic", type="tool", tool=B + "random_dynamic_obstacles",
                inputs={"grid_size": AISLE_GRID, "n": 6, "t_max": 40, "seed": 2,
                        "avoid_points": keep_clear})
    sg.add_node("given", type="tool", tool=B + "priority_based", inputs=fleet_in)
    sg.add_node("longest_first", type="tool", tool=B + "priority_based",
                inputs={**fleet_in, "priority": "longest_first"})
    sg.add_exit("planned")
    sg.add_exit("replanned")
    sg.add_exit("blocked")
    sg.set_on_error("error")
    sg.add_edge("START", "traffic")
    sg.add_edge("traffic", "given")
    # A fleet that cannot be planned is found=False with a reason, not a raise.
    sg.add_conditional_edges("given", {"True": "planned", "False": "longest_first"},
                             router_field="found")
    sg.add_conditional_edges("longest_first", {"True": "replanned", "False": "blocked"},
                             router_field="found")
    for name in ("planned", "replanned", "blocked"):
        sg.add_edge(name, "END")

    wf = Workflow(name="fleet_with_reordering",
                  description="Prioritised multi-robot planning among moving obstacles; "
                              "when the given priority order fails, plan longest-first.")
    wf.add_subgraph(sg)
    wf.add_node("fleet", type="subgraph", ref="fleet_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "fleet")
    wf.add_conditional_edges(
        "fleet", {"planned": "done", "replanned": "done", "blocked": "abort", "error": "abort"},
        router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "fleet_with_reordering", wf_json)

    moving = ex.node_output(trace, "fleet_sg.traffic")["trajectories"]
    given = ex.node_output(trace, "fleet_sg.given")
    retry = ex.node_output(trace, "fleet_sg.longest_first")
    print("nodes that ran:", ran)
    print("given:", given["found"], given["reason"], given["arrival_times"])
    print("longest_first:", retry["found"], retry["order"], retry["arrival_times"])

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    views = [Scene(axes[0], AISLE_GRID, moving, given["paths"], static=SHELVES, ms=7),
             Scene(axes[1], AISLE_GRID, moving, retry["paths"], static=SHELVES, ms=7)]
    # Goals of the robots the first attempt could not plan.
    for robot, path, colour in zip(ROBOTS, given["paths"], COLOURS, strict=False):
        if not path:
            axes[0].plot(*robot["start"], "o", mfc="none", color=colour, ms=10)
            axes[0].plot(*robot["goal"], "*", mfc="none", color=colour, ms=13)
    axes[1].set_ylabel("")
    titles = [ax.set_title("", fontsize=8) for ax in axes]
    last = retry["makespan"]
    idx = list(range(last + 1)) + [last] * 6

    def update(i):
        t = idx[i]
        for view in views:
            view.draw(t)
        titles[0].set_text(f"given: found={given['found']}\n{given['reason'].split(':')[0]}: no path")
        titles[1].set_text(f"longest_first: found={retry['found']}, order {retry['order']}\n"
                           f"t = {t}, arrivals {retry['arrival_times']}")

    ex.save_gif(fig, update, len(idx), IMG / "graph_result.gif", fps=8)


if __name__ == "__main__":
    fig_obstacles()
    single_robot()
    sipp_random()
    sipp_variants()
    fleet()
    graph_example()
