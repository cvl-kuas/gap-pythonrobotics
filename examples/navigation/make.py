"""A cross-bundle GaP graph: plan with the planning-planar-paths skill, then
drive the path with a path-tracking controller.

    python examples/navigation/make.py

The subgraph is owned by the ``planning-planar-paths`` skill: its script
node runs the skill's canonical script (copied into ``graph/scripts/`` the
way ``gap generate`` does), which itself calls ``grid-planning`` and
``curve-paths`` through ``ctx.tool``.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import ex  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402

IMG = ex.out_dir(__file__)
SKILL_SCRIPT = ex.REPO / "skills/planning-planar-paths/scripts/plan_smooth_path.py"

START, GOAL = [5.0, 5.0], [45.0, 45.0]
# A 50 m yard: outer wall, two partitions and a round pile of crates.
OBSTACLES = (
    [[float(x), y] for x in range(0, 51, 2) for y in (0.0, 50.0)]
    + [[x, float(y)] for y in range(0, 51, 2) for x in (0.0, 50.0)]
    + [[18.0, float(y)] for y in range(0, 31, 2)]
    + [[34.0, float(y)] for y in range(20, 51, 2)]
    + [[26.0 + 3.0 * np.cos(a), 40.0 + 3.0 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 10)[:-1]]
)
OBSTACLES = [[round(float(x), 2), round(float(y), 2)] for x, y in OBSTACLES]


def build_graph(out: Path, goal: list[float]) -> Path:
    (out / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SKILL_SCRIPT, out / "scripts" / SKILL_SCRIPT.name)

    sg = Subgraph(name="navigate_sg", skill="planning-planar-paths")
    sg.add_node("plan", type="script", script=f"scripts/{SKILL_SCRIPT.name}",
                inputs={"start": START, "goal": goal, "obstacles": OBSTACLES,
                        "resolution": 1.0, "robot_radius": 2.5, "planner": "theta_star",
                        "ds": 0.2})
    sg.add_node("drive", type="tool", tool="path-tracking.simulate",
                inputs={"controller": "stanley",
                        "path": Ref("plan.path"), "yaw": Ref("plan.yaw"),
                        "target_speed": 3.0, "wheelbase": 1.2, "dt": 0.1, "max_time": 80.0})
    sg.add_exit("arrived")
    sg.add_exit("stalled")
    sg.set_on_error("no_path")          # the script raises PlanningFailed when no route exists
    sg.add_edge("START", "plan")
    sg.add_edge("plan", "drive")
    sg.add_conditional_edges("drive", {"True": "arrived", "False": "stalled"},
                             router_field="reached_goal")
    sg.add_edge("arrived", "END")
    sg.add_edge("stalled", "END")

    wf = Workflow(name="navigate", description="Plan a smooth planar path and drive it.")
    wf.add_subgraph(sg)
    wf.add_node("navigate", type="subgraph", ref="navigate_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "navigate")
    wf.add_conditional_edges("navigate", {"arrived": "done", "stalled": "abort",
                                          "no_path": "abort"}, router_field="exit")
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def draw_yard(ax):
    ax.plot(*ex.xy(OBSTACLES), "s", color="black", ms=3)
    ax.plot(*START, "o", color=ex.GREEN, ms=7)
    ax.plot(*GOAL, "*", color=ex.RED, ms=12)
    ex.equal(ax)


def main():
    wf_json = build_graph(HERE / "graph", GOAL)
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE.parent / "README.md", "navigate", wf_json)

    plan = ex.node_output(trace, "navigate_sg.plan")
    drive = ex.node_output(trace, "navigate_sg.drive")
    traj = drive["trajectory"]

    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    draw_yard(ax)
    ax.plot(*ex.xy(plan["waypoints"]), "o--", color=ex.GREY, ms=4, lw=1, label="theta_star turning points")
    ax.plot(*ex.xy(plan["path"]), color=ex.ORANGE, lw=2, label="cubic spline (plan.path)")
    ax.plot(*ex.xy(traj), color=ex.BLUE, lw=1.5, label="driven (drive.trajectory)")
    ax.set_title(f"smoothed={plan['smoothed']}, clearance {plan['clearance']:.2f} m, "
                 f"path {plan['path_length']:.1f} m\nreached_goal={drive['reached_goal']}, "
                 f"max cross-track error {drive['max_cross_track_error']:.2f} m", fontsize=8)
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "result.png")

    idx = ex.frame_indices(len(traj), 70)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    draw_yard(ax)
    ax.plot(*ex.xy(plan["path"]), color=ex.ORANGE, lw=1.5)
    trail, = ax.plot([], [], color=ex.BLUE, lw=2)
    car = ax.quiver([START[0]], [START[1]], [1.0], [0.0], color=ex.BLUE, scale=14, width=0.012,
                    pivot="mid")
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        x, y, yaw, v = traj[k]
        trail.set_data(*ex.xy(traj[:k + 1]))
        car.set_offsets([[x, y]])
        car.set_UVC([np.cos(yaw)], [np.sin(yaw)])
        title.set_text(f"t = {drive['time'][k]:.1f} s, v = {v:.1f} m/s")

    ex.save_gif(fig, update, len(idx), IMG / "drive.gif", fps=12)

    # The failure branch: a goal walled in on every side takes the on_error exit.
    blocked = build_graph(HERE / "graph_blocked", [26.0, 40.0])
    try:
        ex.run_graph(HERE / "graph_blocked")
    except RuntimeError:
        pass
    bad_trace = HERE / "graph_blocked" / "trace"
    ex.draw_graph(blocked, IMG / "graph_blocked.png", ex.visited(bad_trace), ex.errored(bad_trace))
    print("nodes that ran:", ran)


if __name__ == "__main__":
    main()
