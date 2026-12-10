"""Figures, animations and the GaP graph of the coverage-planning examples.

    python examples/coverage-planning/make.py

Every path is produced by calling the registered tools (``ex.call``) or by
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
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

IMG = ex.out_dir(__file__)
SWEEP = "coverage-planning.grid_sweep"
WAVE = "coverage-planning.wavefront"
STC = "coverage-planning.spiral_spanning_tree"

# The maps PythonRobotics ships as PNG images (WavefrontCPP/map and
# SpiralSpanningTreeCPP/map), 1 = obstacle, as (width, [(hex row, repeat)]).
MAPS = {
    "test": (44, [("0", 8), ("f00f", 4), ("f00000000f", 4), ("f00fffffff", 4),
                  ("fffffff", 16), ("ffffffff", 4), ("fffffffff", 4)]),
    "test_2": (48, [("ffffffff00ff", 8), ("ff00000", 4), ("fff0000", 4), ("0", 8),
                    ("ffff0000ffff", 16)]),
}
# Polygons of grid_based_sweep_coverage_path_planner.py's demo, with their resolution.
POLYGONS = {
    "a": ([[0.0, 0.0], [20.0, -20.0], [50.0, 0.0], [100.0, 30.0], [130.0, 60.0],
           [40.0, 80.0], [0.0, 0.0]], 5.0),
    "c": ([[0.0, 0.0], [20.0, -80.0], [50.0, 0.0], [200.0, 30.0], [130.0, 60.0],
           [40.0, 80.0], [0.0, 0.0]], 5.0),
}
OCC = ListedColormap(["white", "#9A9A9A"])


def grid_of(name):
    """Occupancy grid ``[ix][iy]`` of an upstream map."""
    width, rows = MAPS[name]
    return [[int(c) for c in format(int(h, 16), f"0{width}b")] for h, n in rows for _ in range(n)]


def draw_grid(ax, grid, origin=(0.0, 0.0), res=1.0, cmap=OCC, vmax=1):
    """Cells as an image: cell (ix, iy) is centred on origin + [ix, iy] * res."""
    cells = np.asarray(grid, dtype=float)
    extent = [origin[0] - res / 2, origin[0] + (cells.shape[0] - 0.5) * res,
              origin[1] - res / 2, origin[1] + (cells.shape[1] - 0.5) * res]
    image = ax.imshow(cells.T, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=vmax,
                      interpolation="nearest", zorder=0)
    ax.grid(False)
    ex.equal(ax)
    return image


def ordered_line(ax, path, lw=1.4):
    """The path coloured from dark (first waypoint) to light (last)."""
    pts = np.asarray(path, dtype=float)
    segments = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segments, cmap="viridis", lw=lw, zorder=3)
    lc.set_array(np.arange(len(segments)))
    ax.add_collection(lc)
    return lc


def ends(ax, path, legend=False):
    ax.plot(*path[0], "o", color=ex.GREEN, mec="black", ms=7, zorder=5, label="first waypoint")
    ax.plot(*path[-1], "s", color=ex.RED, mec="black", ms=6, zorder=5, label="last waypoint")
    if legend:
        ax.legend(loc="upper left", fontsize=7, frameon=True)


def jumps(cells):
    """Index of every step that moves more than one cell."""
    return [i for i, (a, b) in enumerate(zip(cells, cells[1:], strict=False))
            if max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1]


# --------------------------------------------------------------------------
# grid_sweep
# --------------------------------------------------------------------------

def fig_grid_sweep():
    cases = [("a", 1, 1), ("a", -1, -1), ("c", 1, 1), ("c", 1, -1)]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.9))
    for ax, (name, moving, sweeping) in zip(axes, cases, strict=True):
        polygon, res = POLYGONS[name]
        out = ex.call(SWEEP, polygon=polygon, resolution=res, moving_direction=moving,
                      sweeping_direction=sweeping)
        ax.plot(*ex.xy(polygon), "-", color="black", lw=1.2)
        ordered_line(ax, out["path"])
        ends(ax, out["path"], legend=ax is axes[0])
        ex.equal(ax, f"moving_direction={moving}, sweeping_direction={sweeping}\n"
                     f"{out['length']:.0f} m, {len(out['path'])} waypoints, "
                     f"coverage {out['coverage_ratio']:.0%}")
        ax.title.set_fontsize(8.5)
        ax.margins(0.08)
        print(f"  sweep {name} {moving:+d} {sweeping:+d}: {out['length']:.1f} m, {len(out['path'])} wp, "
              f"{out['n_covered']}/{out['n_free']}, {out['reason']}")
    for ax in axes[1:]:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "grid_sweep.png")


def gif_grid_sweep():
    polygon, res = POLYGONS["a"]
    out = ex.call(SWEEP, polygon=polygon, resolution=res)
    path = out["path"]
    idx = ex.frame_indices(len(path), 56)
    fig, ax = plt.subplots(figsize=(4.6, 3.7))
    ax.plot(*ex.xy(polygon), "-", color="black", lw=1.2)
    swath, = ax.plot([], [], "-", color=ex.BLUE, alpha=0.25, lw=9, solid_capstyle="butt")
    trail, = ax.plot([], [], "-", color=ex.BLUE, lw=1.2)
    robot, = ax.plot([], [], "o", color=ex.ORANGE, mec="black", ms=7)
    ex.equal(ax)
    ax.margins(0.08)
    title = ax.set_title("", fontsize=9)

    def update(i):
        k = idx[i]
        swath.set_data(*ex.xy(path[:k + 1]))
        trail.set_data(*ex.xy(path[:k + 1]))
        robot.set_data([path[k][0]], [path[k][1]])
        title.set_text(f"grid_sweep, resolution = {res:g} m: waypoint {k + 1} of {len(path)}")

    ex.save_gif(fig, update, len(idx), IMG / "grid_sweep.gif", fps=10)


# --------------------------------------------------------------------------
# wavefront and spiral_spanning_tree
# --------------------------------------------------------------------------

def fig_wavefront():
    """Both transforms on one map, and the dead-end handling on the other."""
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.0))
    grid = grid_of("test")
    for ax, transform in zip(axes[:2], ["distance", "path"], strict=True):
        out = ex.call(WAVE, grid=grid, start=[43.0, 0.0], goal=[0.0, 0.0], transform_type=transform)
        draw_grid(ax, grid)
        ordered_line(ax, out["path"], lw=1.1)
        ends(ax, out["path"], legend=transform == "distance")
        ax.set_title(f'transform_type="{transform}"\n{out["length"]:.0f} m, '
                     f"coverage {out['coverage_ratio']:.0%} of {out['n_free']} cells", fontsize=8.5)
        print(f"  wavefront test {transform}: {out['length']:.1f} m, {len(out['path'])} wp, "
              f"{out['n_covered']}/{out['n_free']}")
    grid = grid_of("test_2")
    for ax, mode in zip(axes[2:], ["connected", "upstream"], strict=True):
        out = ex.call(WAVE, grid=grid, start=[10.0, 0.0], goal=[10.0, 40.0], backtracking=mode)
        draw_grid(ax, grid)
        ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, lw=1.1, zorder=3)
        far = jumps(out["cells"])
        for i in far:
            ax.plot(*ex.xy(out["path"][i:i + 2]), "-o", color=ex.RED, lw=2.2, ms=4, zorder=4)
        ax.set_xlim(9.5, 20.5)
        ax.set_ylim(14.5, 25.5)
        ax.set_title(f'backtracking="{mode}" (detail)\n{len(out["path"])} waypoints, '
                     f"{len(far)} step(s) longer than one cell", fontsize=8.5)
        print(f"  wavefront test_2 {mode}: {out['length']:.1f} m, {len(out['path'])} wp, "
              f"{out['n_covered']}/{out['n_free']}, jumps "
              f"{[(out['cells'][i], out['cells'][i + 1]) for i in far]}")
    for ax in axes[1:]:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "wavefront.png")


def fig_spiral():
    """The spanning tree and the tour around it; upstream's open path."""
    grid = grid_of("test_2")
    out = ex.call(STC, grid=grid, start=[20.0, 0.0])
    up = ex.call(STC, grid=grid, start=[20.0, 0.0], tour="upstream")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})

    ax = axes[0]
    draw_grid(ax, grid)
    for a, b in out["edges"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", color=ex.ORANGE, lw=1.6, zorder=2)
    ax.plot(*ex.xy(out["route"]), ".", color=ex.ORANGE, ms=3, zorder=2)
    ax.plot(*out["path"][0], "o", color=ex.GREEN, mec="black", ms=7, zorder=5)
    ax.set_title(f"edges: spanning tree of the 2x2 mega cells\n{len(out['edges'])} edges", fontsize=8.5)

    ax = axes[1]
    draw_grid(ax, grid)
    for a, b in out["edges"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", color=ex.ORANGE, lw=1.0, alpha=0.6, zorder=2)
    ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, lw=0.9, zorder=3)
    ax.plot(*out["path"][0], "o", color=ex.GREEN, mec="black", ms=7, zorder=5)
    closed = out["path"][0] == out["path"][-1]
    ax.set_title(f"path: the tour around the tree (closed={closed})\n{out['length']:.0f} m, "
                 f"coverage {out['coverage_ratio']:.0%} of {out['n_free']} cells", fontsize=8.5)
    ax.set_ylabel("")

    ax = axes[2]
    draw_grid(ax, grid)
    ax.plot(*ex.xy(out["path"]), "-", color=ex.BLUE, lw=3.5, alpha=0.35, zorder=3,
            label='tour="circumnavigate"')
    ax.plot(*ex.xy(up["path"]), "-", color=ex.RED, lw=1.3, zorder=4, label='tour="upstream"')
    ax.plot(*up["path"][0], "o", color=ex.RED, mec="black", ms=6, zorder=5, label="upstream: first")
    ax.plot(*up["path"][-1], "s", color=ex.RED, mec="black", ms=6, zorder=5, label="upstream: last")
    ax.plot(*out["path"][0], "o", color=ex.GREEN, mec="black", ms=7, zorder=5)
    ax.set_xlim(15.5, 24.5)
    ax.set_ylim(-0.6, 8.5)
    ax.legend(loc="upper right", fontsize=7, frameon=True)
    ax.set_title(f'tour="upstream" near the start (detail)\n{up["n_covered"]} of {up["n_free"]} cells, '
                 f"{len(up['path']) - len({tuple(c) for c in up['cells']})} cells repeated",
                 fontsize=8.5)
    ax.set_ylabel("")
    print(f"  stc: {out['length']:.1f} m, {len(out['path'])} wp, {out['n_covered']}/{out['n_free']}, "
          f"{len(out['edges'])} edges, {len(out['route'])} route, closed {closed}; upstream "
          f"{up['length']:.1f} m, {len(up['path'])} wp, {up['n_covered']}/{up['n_free']}, "
          f"first {up['path'][0]} last {up['path'][-1]}")
    ex.savefig(fig, IMG / "spiral_spanning_tree.png")


def gif_grid_coverage():
    """Wavefront and Spiral-STC covering the same map, side by side."""
    grid = grid_of("test_2")
    occupied = np.asarray(grid)
    runs = [
        ("wavefront: start to goal", ex.call(WAVE, grid=grid, start=[10.0, 0.0], goal=[10.0, 40.0])),
        ("spiral_spanning_tree: closed tour", ex.call(STC, grid=grid, start=[20.0, 0.0])),
    ]
    frames = 64
    shades = ListedColormap(["white", "#9A9A9A", "#A9CCE3"])      # free, obstacle, covered
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.3))
    artists = []
    for ax, (name, out) in zip(axes, runs, strict=True):
        image = draw_grid(ax, occupied, cmap=shades, vmax=2)
        ax.plot(*out["path"][0], "o", color=ex.GREEN, mec="black", ms=6, zorder=4)
        ax.plot(*out["path"][-1], "s", color=ex.RED, mec="black", ms=5, zorder=4)
        robot, = ax.plot([], [], "o", color=ex.ORANGE, mec="black", ms=7, zorder=5)
        artists.append((image, robot, ax, name, out, ex.frame_indices(len(out["cells"]), frames)))
    axes[1].set_ylabel("")

    def update(i):
        for image, robot, ax, name, out, idx in artists:
            k = idx[min(i, len(idx) - 1)]
            state = occupied.astype(float).copy()
            for ix, iy in out["cells"][:k + 1]:
                state[ix, iy] = 2
            image.set_data(state.T)
            robot.set_data([out["path"][k][0]], [out["path"][k][1]])
            done = len({tuple(c) for c in out["cells"][:k + 1]})
            ax.set_title(f"{name}\n{done} of {out['n_free']} cells covered", fontsize=8.5)

    ex.save_gif(fig, update, frames, IMG / "grid_coverage.gif", fps=10)


# --------------------------------------------------------------------------
# GaP graph: build the map, try the closed tour, fall back to wavefront
# --------------------------------------------------------------------------

RES = 0.5                                   # cell size = footprint of the robot [m]
ROOM = dict(width=24, height=20, resolution=RES, center=[6.0, 5.0],     # 12 m x 10 m
            polygons=[[[3.2, 2.7], [8.3, 3.4], [7.6, 6.7], [3.0, 5.1]]],  # a table
            inflate_cells=1)
DOCK = [0.25, 0.25]                         # where the robot starts and must return to
REQUIRED = 0.95


def build_graph(out: Path) -> Path:
    """One subgraph. The script node ``map`` builds the occupancy grid by
    calling the ``mapping`` grid tools with ``ctx.tool`` (one of them in a
    loop), Spiral-STC plans a closed tour, and the script node ``check``
    compares its ``coverage_ratio`` with ``REQUIRED``: when the tour leaves
    too many cells out, the graph falls back to ``wavefront``."""
    sg = Subgraph(name="cover_sg")
    sg.add_node("map", type="script", script="scripts/build_map.py", inputs=ROOM)
    grid = {"grid": Ref("map.grid"), "origin": Ref("map.origin"), "resolution": RES}
    sg.add_node("tour", type="tool", tool="coverage-planning.spiral_spanning_tree",
                inputs={**grid, "start": DOCK})
    sg.add_node("check", type="script", script="scripts/check.py",
                inputs={"coverage_ratio": Ref("tour.coverage_ratio"), "n_free": Ref("tour.n_free"),
                        "n_covered": Ref("tour.n_covered"), "required": REQUIRED})
    sg.add_exit("closed_tour")
    sg.add_node("sweep", type="tool", tool="coverage-planning.wavefront",
                inputs={**grid, "start": DOCK, "goal": DOCK})
    sg.add_exit("swept")
    sg.add_exit("unreachable")
    sg.set_on_error("error")                       # e.g. an odd-sized grid makes Spiral-STC raise
    for src, dst in [("START", "map"), ("map", "tour"), ("tour", "check"),
                     ("closed_tour", "END"), ("swept", "END"), ("unreachable", "END")]:
        sg.add_edge(src, dst)
    # A float cannot be routed on directly, so ``check`` turns it into a boolean.
    sg.add_conditional_edges("check", {"True": "closed_tour", "False": "sweep"},
                             router_field="enough")
    sg.add_conditional_edges("sweep", {"True": "swept", "False": "unreachable"},
                             router_field="found")

    wf = Workflow(name="cover_room",
                  description="Occupancy grid from the mapping tools, a Spiral-STC tour, and a "
                              "wavefront sweep when the tour leaves too many cells out.")
    wf.add_subgraph(sg)
    wf.add_node("cover", type="subgraph", ref="cover_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "cover")
    wf.add_conditional_edges(
        "cover", {"closed_tour": "done", "swept": "done", "unreachable": "abort",
                  "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "cover_room", wf_json)

    room = ex.node_output(trace, "cover_sg.map")
    tour = ex.node_output(trace, "cover_sg.tour")
    check = ex.node_output(trace, "cover_sg.check")
    sweep = ex.node_output(trace, "cover_sg.sweep")
    origin = room["origin"]
    state = np.asarray(room["grid"]) + np.asarray(room["raw_grid"])   # 0 free, 1 inflation, 2 obstacle
    shades = ListedColormap(["white", "#D9D9D9", "#7F7F7F"])
    print(f"  map origin {origin} shape {state.shape}; obstacle cells {room['obstacle_cells']}, "
          f"inflated {room['inflated_cells']}; tour {tour['n_covered']}/{tour['n_free']} "
          f"= {tour['coverage_ratio']:.3f}, {tour['length']:.1f} m; check {check}; sweep "
          f"{sweep['n_covered']}/{sweep['n_free']}, {sweep['length']:.1f} m, {len(sweep['path'])} wp, "
          f"ends {sweep['path'][0]} {sweep['path'][-1]}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    ax = axes[0]
    draw_grid(ax, state, origin, RES, cmap=shades, vmax=2)
    visited = {tuple(c) for c in tour["cells"]}
    missed = [[origin[0] + ix * RES, origin[1] + iy * RES]
              for ix in range(state.shape[0]) for iy in range(state.shape[1])
              if state[ix, iy] == 0 and (ix, iy) not in visited]
    ax.plot(*ex.xy(missed), "x", color=ex.RED, ms=4, zorder=2, label="free cells not covered")
    ax.plot(*ex.xy(tour["path"]), "-", color=ex.BLUE, lw=1.1, zorder=3)
    ax.plot(*DOCK, "o", color=ex.GREEN, mec="black", ms=7, zorder=5, label="dock (start and end)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7, frameon=True)
    ax.set_title(f"tour (spiral_spanning_tree): coverage {tour['coverage_ratio']:.1%}, "
                 f"{tour['length']:.0f} m\ncheck: enough={check['enough']} "
                 f"({check['missed']} cells missed, {REQUIRED:.0%} required)", fontsize=8.5)
    ax = axes[1]
    draw_grid(ax, state, origin, RES, cmap=shades, vmax=2)
    ax.plot(*ex.xy(sweep["path"]), "-", color=ex.BLUE, lw=1.1, zorder=3)
    ax.plot(*DOCK, "o", color=ex.GREEN, mec="black", ms=7, zorder=5)
    ax.set_ylabel("")
    ax.set_title(f"sweep (wavefront, goal = start): coverage {sweep['coverage_ratio']:.1%}, "
                 f"{sweep['length']:.0f} m\n{len(sweep['path'])} waypoints for "
                 f"{sweep['n_free']} free cells", fontsize=8.5)
    ex.savefig(fig, IMG / "graph_result.png")

    cells, path = sweep["cells"], sweep["path"]
    idx = ex.frame_indices(len(cells), 60)
    live = ListedColormap(["white", "#D9D9D9", "#7F7F7F", "#A9CCE3"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = draw_grid(ax, state, origin, RES, cmap=live, vmax=3)
    ax.plot(*DOCK, "o", color=ex.GREEN, mec="black", ms=7, zorder=4)
    robot, = ax.plot([], [], "o", color=ex.ORANGE, mec="black", ms=8, zorder=5)
    title = ax.set_title("", fontsize=9)

    def update(i):
        k = idx[i]
        now = state.copy()
        for ix, iy in cells[:k + 1]:
            now[ix, iy] = 3
        image.set_data(now.T)
        robot.set_data([path[k][0]], [path[k][1]])
        title.set_text(f"sweep node (wavefront): {len({tuple(c) for c in cells[:k + 1]})} of "
                       f"{sweep['n_free']} cells covered")

    ex.save_gif(fig, update, len(idx), IMG / "graph_result.gif", fps=10)
    print("nodes that ran:", ran)


if __name__ == "__main__":
    fig_grid_sweep()
    gif_grid_sweep()
    fig_wavefront()
    fig_spiral()
    gif_grid_coverage()
    graph_example()
