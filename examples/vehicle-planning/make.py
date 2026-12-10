"""Figures, animations and the GaP graph of the vehicle-planning examples.

    python examples/vehicle-planning/make.py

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
V = "vehicle-planning."

#: Footprint of the default car, measured from the rear axle.
CAR = dict(front_length=3.3, rear_length=1.0, width=2.0)


def footprint(x, y, yaw, front_length=3.3, rear_length=1.0, width=2.0):
    """Corners of the rectangle hybrid_a_star checks; (x, y) is the rear axle."""
    body = np.array([[-rear_length, -width / 2], [front_length, -width / 2],
                     [front_length, width / 2], [-rear_length, width / 2],
                     [-rear_length, -width / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    return body @ np.array([[c, s], [-s, c]]) + [x, y]


def runs_by_direction(path, directions):
    """Consecutive runs of equal driving direction: [(direction, points), ...]."""
    runs, first = [], 0
    for i in range(1, len(path) + 1):
        if i == len(path) or directions[i] != directions[first]:
            runs.append((directions[first], path[max(first - 1, 0):i]))
            first = i
    return runs


def draw_drive(ax, out, car=CAR, every=25, label=True):
    """Path coloured by driving direction, with the footprint every few samples."""
    for k in range(0, len(out["path"]), every):
        ax.plot(*footprint(*out["path"][k], out["yaw"][k], **car).T, color=ex.GREY, lw=0.6)
    seen = set()
    for direction, points in runs_by_direction(out["path"], out["directions"]):
        name = "forward" if direction > 0 else "reversing"
        ax.plot(*ex.xy(points), "-" if direction > 0 else "--",
                color=ex.BLUE if direction > 0 else ex.RED, lw=2,
                label=name if label and name not in seen else None)
        seen.add(name)


def pose_arrow(ax, pose, color, size=3.0):
    ax.annotate("", xy=(pose[0] + size * math.cos(pose[2]), pose[1] + size * math.sin(pose[2])),
                xytext=(pose[0], pose[1]),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})


def box(width, height, extra=()):
    """Wall points 1 m apart around a width x height room, plus extra points."""
    pts = []
    for i in range(width + 1):
        pts += [[float(i), 0.0], [float(i), float(height)]]
    for i in range(1, height):
        pts += [[0.0, float(i)], [float(width), float(i)]]
    return pts + [[float(x), float(y)] for x, y in extra]


# --------------------------------------------------------------------------
# Hybrid A*
# --------------------------------------------------------------------------

def gif_hybrid_a_star():
    """The scene of PythonRobotics' hybrid_a_star.py: a 60 m room with two partitions."""
    walls = ([[float(i), 0.0] for i in range(60)] + [[60.0, float(i)] for i in range(60)]
             + [[float(i), 60.0] for i in range(61)] + [[0.0, float(i)] for i in range(61)]
             + [[20.0, float(i)] for i in range(40)] + [[40.0, 60.0 - i] for i in range(40)])
    start, goal = [10.0, 10.0, math.radians(90.0)], [50.0, 50.0, math.radians(-90.0)]
    out = ex.call(V + "hybrid_a_star", start=start, goal=goal, obstacles=walls,
                  xy_resolution=2.0, yaw_resolution=math.radians(15.0))
    path, yaw, directions = out["path"], out["yaw"], out["directions"]
    print(f"hybrid_a_star demo: found={out['found']}, {out['length']:.1f} m, "
          f"{len(path)} samples, expanded {out['expanded']}, reversing samples "
          f"{directions.count(-1)}, cost {out['cost']:.1f}")

    idx = ex.frame_indices(len(path), 64)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot(*ex.xy(walls), ".", color="black", ms=2)
    ax.plot(*ex.xy(path), "-", color=ex.GREY, lw=0.8)
    pose_arrow(ax, start, ex.GREEN, 5)
    pose_arrow(ax, goal, ex.RED, 5)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2)
    car, = ax.plot([], [], color="black", lw=1.8)
    nose, = ax.plot([], [], color="black", lw=1.8)
    ex.equal(ax)
    title = ax.set_title("hybrid_a_star")
    fig.tight_layout()

    def update(i):
        k = idx[i]
        trail.set_data(*ex.xy(path[:k + 1]))
        car.set_data(*footprint(*path[k], yaw[k]).T)
        nose.set_data([path[k][0], path[k][0] + 3.3 * math.cos(yaw[k])],
                      [path[k][1], path[k][1] + 3.3 * math.sin(yaw[k])])
        title.set_text(f"hybrid_a_star: {out['length']:.0f} m, yaw {math.degrees(yaw[k]):4.0f} deg, "
                       + ("forward" if directions[k] > 0 else "reversing"))

    ex.save_gif(fig, update, len(idx), IMG / "hybrid_a_star.gif", fps=12)


def fig_hybrid_scenes():
    """Reversing, parking and the footprint check."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    # 1. turn around in a room too narrow for a U-turn
    ax = axes[0]
    walls = box(30, 20)
    start, goal = [6.0, 10.0, 0.0], [24.0, 10.0, math.pi]
    out = ex.call(V + "hybrid_a_star", start=start, goal=goal, obstacles=walls)
    ax.plot(*ex.xy(walls), ".", color="black", ms=3)
    draw_drive(ax, out, every=18)
    pose_arrow(ax, start, ex.GREEN)
    pose_arrow(ax, goal, ex.RED)
    ex.equal(ax, f"turn around: {out['length']:.1f} m, expanded {out['expanded']}")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    print("turn around:", out["found"], round(out["length"], 2), "reverse samples",
          out["directions"].count(-1), "of", len(out["path"]))

    # 2. back into a parking bay
    ax = axes[1]
    bay = [(x, y) for x in (12.5, 16.5) for y in np.arange(0.5, 7.1, 0.5)]
    walls = box(30, 20, bay)
    start, goal = [5.0, 12.0, 0.0], [14.5, 5.5, math.pi / 2]
    out = ex.call(V + "hybrid_a_star", start=start, goal=goal, obstacles=walls,
                  xy_resolution=1.0)
    ax.plot(*ex.xy(walls), ".", color="black", ms=3)
    draw_drive(ax, out, every=15)
    pose_arrow(ax, start, ex.GREEN)
    pose_arrow(ax, goal, ex.RED)
    ex.equal(ax, f"parking bay: {out['length']:.1f} m, expanded {out['expanded']}")
    print("bay:", out["found"], round(out["length"], 2), "reverse samples",
          out["directions"].count(-1), "of", len(out["path"]))

    # 3. a 2 m gap: the default 2 m wide car does not fit, a small robot does
    ax = axes[2]
    gap_wall = [(10.0, y / 2.0) for y in range(0, 25) if not 5.0 < y / 2.0 < 7.0]
    walls = box(20, 12, gap_wall)
    scene = dict(start=[4.0, 3.0, 0.0], goal=[16.0, 9.0, 0.0], obstacles=walls,
                 xy_resolution=1.0, max_expansions=400)
    small = dict(wheelbase=0.8, width=0.8, front_length=1.0, rear_length=0.2, max_steer=0.5)
    fits = ex.call(V + "hybrid_a_star", **scene, **small)
    wide = ex.call(V + "hybrid_a_star", **scene)
    ax.plot(*ex.xy(walls), ".", color="black", ms=3)
    draw_drive(ax, fits, car={k: small[k] for k in CAR}, every=12, label=False)
    ax.plot(*footprint(*scene["start"], **CAR).T, ":", color=ex.ORANGE, lw=1.5)
    pose_arrow(ax, scene["start"], ex.GREEN, 2)
    pose_arrow(ax, scene["goal"], ex.RED, 2)
    ex.equal(ax, f"2 m gap — 0.8 m robot: found={fits['found']}, {fits['length']:.1f} m\n"
                 f"default car (dotted): found={wide['found']}")
    print("gap: small", fits["found"], round(fits["length"], 2), "| default car", wide["found"],
          wide["reason"], wide["expanded"])
    ex.savefig(fig, IMG / "hybrid_a_star_scenes.png")


# --------------------------------------------------------------------------
# Model predictive trajectory generator
# --------------------------------------------------------------------------

def fig_trajectory_generator():
    """Trajectories from the origin to target poses, and the steering that produces them."""
    targets = [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0], [5.0, 2.0, math.pi / 2],
               [8.0, -4.0, -0.8], [6.0, 6.0, 2.4], [3.0, 5.0, math.pi / 2]]
    colors = [ex.GREY, ex.BLUE, ex.ORANGE, ex.GREEN, ex.PURPLE, ex.RED]
    fig, (ax, ak, a0) = plt.subplots(1, 3, figsize=(14, 4.2))
    for target, color in zip(targets, colors, strict=True):
        out = ex.call(V + "trajectory_generator", target=target)
        pose_arrow(ax, target, color, 1.0)
        s, km, kf = out["params"]
        print("trajectory_generator", [round(v, 2) for v in target], out["converged"],
              [round(v, 3) for v in out["params"]], out["iterations"],
              round(out["final_error"], 3), out["reason"])
        if not out["converged"]:
            ax.plot(target[0], target[1], "x", color=color, ms=10, mew=2.5,
                    label=f"[{target[0]:g}, {target[1]:g}, {target[2]:.2f}]: converged=False")
            continue
        ax.plot(*ex.xy(out["path"]), color=color, lw=2,
                label=f"[{target[0]:g}, {target[1]:g}, {target[2]:.2f}]: s={s:.1f} m")
        ak.plot([0.0, s / 2, s], np.degrees([0.0, km, kf]), "o-", color=color, lw=1.2, ms=5)
    pose_arrow(ax, [0, 0, 0], "black", 1.0)
    ex.equal(ax, "trajectory_generator: targets [x, y, yaw]")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax.set_ylim(-12, 8)
    ak.set_xlabel("distance along the path [m]")
    ak.set_ylabel("steering angle [deg]")
    ak.set_title("params: steering k0, km (middle), kf (end)")

    target = [10.0, 3.0, 0.0]
    for k0, color in ((-0.3, ex.ORANGE), (0.0, ex.BLUE), (0.4, ex.GREEN)):
        out = ex.call(V + "trajectory_generator", target=target, k0=k0)
        _, km, kf = out["params"]
        a0.plot(*ex.xy(out["path"]), color=color, lw=2,
                label=f"k0={k0:+.1f}: km={km:+.2f}, kf={kf:+.2f} rad"
                if out["converged"] else f"k0={k0:+.1f}: converged=False")
        print("k0", k0, out["converged"], [round(v, 3) for v in out["params"]])
    pose_arrow(a0, target, "black", 1.0)
    pose_arrow(a0, [0, 0, 0], "black", 1.0)
    ex.equal(a0, "same target, different initial steering k0")
    a0.set_ylim(-3, 6)
    a0.legend(loc="upper left", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "trajectory_generator.png")


# --------------------------------------------------------------------------
# State lattice and its lookup table
# --------------------------------------------------------------------------

def draw_fan(ax, fan, color=ex.BLUE):
    for entry in fan["paths"]:
        ax.plot(*ex.xy(entry["path"]), color=color, lw=1, alpha=0.8)
        x, y, yaw = entry["target"]
        ax.plot(x, y, ".", color="black", ms=4)
    pose_arrow(ax, [0, 0, 0], "black", 2.0)


def fig_state_lattice():
    """The three ways of sampling terminal poses."""
    cases = [
        ("uniform_polar", dict(mode="uniform_polar", nxy=5, nh=3, d=20.0)),
        ("biased_polar, goal_angle=30 deg",
         dict(mode="biased_polar", nxy=30, nh=2, d=20.0, ns=100, goal_angle=math.radians(30.0),
              p_min=-math.radians(20.0), p_max=math.radians(20.0))),
        ("lane", dict(mode="lane", l_center=4.0, l_heading=0.0, l_width=6.0, v_width=1.0,
                      d=15.0, nxy=7)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, (name, kwargs) in zip(axes, cases, strict=True):
        fan = ex.call(V + "state_lattice", **kwargs)
        draw_fan(ax, fan)
        ex.equal(ax, f"{name}\n{fan['n_converged']} of {fan['n_requested']} targets converged")
        print("state_lattice", name, fan["n_requested"], fan["n_converged"])
    ex.savefig(fig, IMG / "state_lattice.png")


def fig_lookup_table():
    """A table computed for another vehicle, and what it changes."""
    wheelbase = 0.3
    table = ex.call(V + "lookup_table", wheelbase=wheelbase)
    rows = np.array(table["table"])
    builtin = ex.call(V + "state_lattice", wheelbase=wheelbase)
    seeded = ex.call(V + "state_lattice", wheelbase=wheelbase, lookup_table=table["table"])
    print(f"lookup_table: {table['n_converged']} of {table['n_requested']} rows; lattice "
          f"built-in {builtin['n_converged']}/{builtin['n_requested']}, seeded "
          f"{seeded['n_converged']}/{seeded['n_requested']}")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    ax = axes[0]
    ax.quiver(rows[:, 0], rows[:, 1], np.cos(rows[:, 2]), np.sin(rows[:, 2]), rows[:, 3],
              cmap="viridis", scale=14, width=0.008)
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(rows[:, 3].min(), rows[:, 3].max()))
    fig.colorbar(sm, ax=ax, label="arc length s [m]", shrink=0.8)
    ex.equal(ax, f"lookup_table(wheelbase={wheelbase}): {len(rows)} rows\n"
                 "end poses, coloured by s")
    for ax, fan, name in ((axes[1], builtin, "built-in table"),
                          (axes[2], seeded, "lookup_table=table")):
        draw_fan(ax, fan)
        ex.equal(ax, f"state_lattice, wheelbase={wheelbase}, {name}\n"
                     f"{fan['n_converged']} of {fan['n_requested']} targets converged")
        ax.set_xlim(-1, 22)
        ax.set_ylim(-16, 16)
    ex.savefig(fig, IMG / "lookup_table.png")


# --------------------------------------------------------------------------
# GaP graph: lattice steps towards a waypoint, then Hybrid A* into the bay
# --------------------------------------------------------------------------

G_CAR = dict(wheelbase=2.0, width=1.6, front_length=2.6, rear_length=0.6)
G_START = [4.0, 12.0, 0.0]
G_WAYPOINT = [27.0, 12.0]
G_BAY = [33.0, 4.0, math.pi / 2]
G_PILLARS = [[13.0, 11.0], [13.0, 12.0], [13.0, 13.0], [21.0, 15.0], [21.0, 16.0], [21.0, 17.0]]
G_BAY_WALLS = [[x, float(y)] for x in (31.0, 35.0) for y in range(1, 8)]
G_OBSTACLES = box(40, 24) + G_PILLARS + G_BAY_WALLS


def build_graph(out: Path) -> Path:
    """``table`` computes lattice seeds for this wheelbase, ``approach`` (a
    script) steps towards the waypoint with one ``state_lattice`` fan per
    step, and ``park`` runs Hybrid A* from wherever the approach ended into
    the bay."""
    sg = Subgraph(name="park_sg")
    sg.add_node("table", type="tool", tool="vehicle-planning.lookup_table",
                inputs={"wheelbase": G_CAR["wheelbase"],
                        "x_values": [4.0, 6.0, 8.0, 10.0], "y_values": [0.0, 2.0, 4.0, 6.0],
                        "yaw_values": [-0.8, -0.4, 0.0, 0.4, 0.8]})
    sg.add_node("approach", type="script", script="scripts/approach.py",
                inputs={"start": G_START, "waypoint": G_WAYPOINT, "obstacles": G_OBSTACLES,
                        "lookup_table": Ref("table.table"), "wheelbase": G_CAR["wheelbase"]})
    sg.add_node("park", type="tool", tool="vehicle-planning.hybrid_a_star",
                inputs={"start": Ref("approach.pose"), "goal": G_BAY, "obstacles": G_OBSTACLES,
                        "xy_resolution": 1.0, "max_expansions": 3000, **G_CAR})
    for name in ("parked", "no_parking_path", "stuck"):
        sg.add_exit(name)
        sg.add_edge(name, "END")
    sg.set_on_error("error")
    sg.add_edge("START", "table")
    sg.add_edge("table", "approach")
    sg.add_conditional_edges("approach", {"True": "park", "False": "stuck"},
                             router_field="reached")
    sg.add_conditional_edges("park", {"True": "parked", "False": "no_parking_path"},
                             router_field="found")

    wf = Workflow(name="approach_and_park",
                  description="State-lattice steps to a waypoint (script loop), then Hybrid A* "
                              "into a parking bay.")
    wf.add_subgraph(sg)
    wf.add_node("drive", type="subgraph", ref="park_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "drive")
    wf.add_conditional_edges(
        "drive", {"parked": "done", "no_parking_path": "abort", "stuck": "abort",
                  "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "approach_and_park", wf_json)

    table = ex.node_output(trace, "park_sg.table")
    approach = ex.node_output(trace, "park_sg.approach")
    park = ex.node_output(trace, "park_sg.park")
    car = {k: G_CAR[k] for k in CAR}
    print("nodes that ran:", ran)
    print(f"table: {table['n_converged']} of {table['n_requested']}; approach: reached="
          f"{approach['reached']} in {approach['steps']} steps, candidates per step "
          f"{[len(f) for f in approach['fans']]}, free {approach['n_free']}, pose "
          f"{[round(v, 2) for v in approach['pose']]}; park: found={park['found']}, "
          f"{park['length']:.1f} m, expanded {park['expanded']}, reverse samples "
          f"{park['directions'].count(-1)} of {len(park['path'])}")

    def scene(ax):
        ax.plot(*ex.xy(G_OBSTACLES), ".", color="black", ms=3)
        ax.plot(*G_WAYPOINT, "D", color=ex.ORANGE, ms=6, label="waypoint")
        pose_arrow(ax, G_START, ex.GREEN)
        pose_arrow(ax, G_BAY, ex.RED)
        ex.equal(ax)

    fig, ax = plt.subplots(figsize=(9, 5.4))
    scene(ax)
    for fan in approach["fans"]:
        for cand in fan:
            ax.plot(*ex.xy(cand), color=ex.GREY, lw=0.6, alpha=0.7)
    ax.plot([], [], color=ex.GREY, lw=0.8, label="approach: state_lattice candidates")
    ax.plot(*ex.xy(approach["path"]), color=ex.GREEN, lw=2.4,
            label=f"approach: driven ({approach['steps']} steps)")
    draw_drive(ax, park, car=car, every=14, label=False)
    ax.plot([], [], color=ex.BLUE, lw=2, label="park: hybrid_a_star, forward")
    ax.plot([], [], "--", color=ex.RED, lw=2, label="park: hybrid_a_star, reversing")
    ax.set_title(f"approach: reached={approach['reached']}; park: found={park['found']}, "
                 f"{park['length']:.1f} m")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")

    # The whole run as an animation: the car follows both stages.
    path = approach["path"] + park["path"]
    yaw = approach["yaw"] + park["yaw"]
    stage = ["approach (state_lattice)"] * len(approach["path"]) + [
        "park (hybrid_a_star), " + ("forward" if d > 0 else "reversing")
        for d in park["directions"]]
    idx = ex.frame_indices(len(path), 64)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    scene(ax)
    ax.plot(*ex.xy(path), color=ex.GREY, lw=0.8)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2)
    body, = ax.plot([], [], color="black", lw=1.8)
    title = ax.set_title("approach_and_park")
    fig.tight_layout()

    def update(i):
        k = idx[i]
        trail.set_data(*ex.xy(path[:k + 1]))
        body.set_data(*footprint(*path[k], yaw[k], **car).T)
        title.set_text(stage[k])

    ex.save_gif(fig, update, len(idx), IMG / "graph_run.gif", fps=12)


if __name__ == "__main__":
    gif_hybrid_a_star()
    fig_hybrid_scenes()
    fig_trajectory_generator()
    fig_state_lattice()
    fig_lookup_table()
    graph_example()
