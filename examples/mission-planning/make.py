"""Figures, animations and the GaP graph of the mission-planning examples.

    python examples/mission-planning/make.py

Every result is produced by calling the registered tools (``ex.call``) or by
running the graph with ``gap run``; nothing is drawn from made-up data. The
"world" the state machine and the tree react to (battery drain, action
durations) is a few lines of simulation in this file and in
``graph/scripts/run_tree.py``.
"""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import ex  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

IMG = ex.out_dir(__file__)
B = "mission-planning."

# --------------------------------------------------------------------------
# State machine: the patrol robot of PythonRobotics' robot_behavior_case.py
# --------------------------------------------------------------------------

MACHINE = {
    "states": ["patrolling",
               {"name": "executing_task", "on_enter": "start_task"},
               {"name": "returning_to_base", "on_enter": "plan_route_home"},
               {"name": "charging", "on_enter": "plug_in", "on_exit": "unplug"}],
    "transitions": [
        {"source": "patrolling", "event": "detect_task", "target": "executing_task"},
        {"source": "executing_task", "event": "task_complete", "target": "patrolling",
         "action": "reset_task"},
        {"source": "executing_task", "event": "low_battery", "target": "returning_to_base",
         "guard": {"name": "is_battery_low", "key": "battery", "op": "<", "value": 30}},
        {"source": "returning_to_base", "event": "reach_base", "target": "charging"},
        {"source": "charging", "event": "charge_complete", "target": "patrolling"},
    ],
    "initial": "patrolling",
}
#: Where the diagram puts each state.
POS = {"patrolling": (0.0, 1.0), "executing_task": (3.4, 1.0),
       "returning_to_base": (3.4, -1.0), "charging": (0.0, -1.0),
       "emergency_stop": (1.7, 2.6), "shutdown": (-2.4, -1.0)}
#: Where along its arrow a label sits, for the arrows that cross the middle.
LABEL_AT = {("executing_task", "charging"): 0.58}
STATE_COLOUR = {"patrolling": ex.BLUE, "executing_task": ex.ORANGE,
                "returning_to_base": ex.PURPLE, "charging": ex.GREEN}


def parse_plantuml(text: str):
    """``(initial, [(source, target, label), ...])`` of a PlantUML state diagram."""
    initial, edges = None, []
    for line in text.splitlines():
        if "-->" not in line:
            continue
        left, _, right = line.partition("-->")
        target, _, label = right.partition(":")
        if left.strip() == "[*]":
            initial = target.strip()
        else:
            edges.append((left.strip(), target.strip(), label.strip().replace("\\n", "\n")))
    return initial, edges


def draw_machine(ax, plantuml: str, active=None, fired=None, fills=None):
    """Draw the diagram a PlantUML text describes. ``active`` is the state to
    fill, ``fired`` a ``(source, event)`` to draw bold, ``fills`` extra
    ``{state: colour}``."""
    initial, edges = parse_plantuml(plantuml)
    states = list(dict.fromkeys([initial] + [s for e in edges for s in e[:2]]))
    ax.axis("off")
    ax.grid(False)
    ax.set_aspect("equal")
    for src, dst, label in edges:
        (x0, y0), (x1, y1) = POS[src], POS[dst]
        hot = fired is not None and src == fired[0] and label.split("\n")[0] == fired[1]
        rad = 0.22
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, shrinkA=30, shrinkB=30,
            connectionstyle=f"arc3,rad={rad}", lw=2.4 if hot else 1.0,
            color=ex.RED if hot else "#333333"))
        # Label on the curve (a quadratic Bezier), at parameter t.
        cx, cy = (x0 + x1) / 2 + rad * (y1 - y0), (y0 + y1) / 2 - rad * (x1 - x0)
        t = LABEL_AT.get((src, dst), 0.5)
        mx = (1 - t) ** 2 * x0 + 2 * t * (1 - t) * cx + t ** 2 * x1
        my = (1 - t) ** 2 * y0 + 2 * t * (1 - t) * cy + t ** 2 * y1
        ax.text(mx, my, label, ha="center", va="center", fontsize=7,
                color=ex.RED if hot else "#333333", weight="bold" if hot else "normal",
                bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85})
    for s in states:
        x, y = POS[s]
        fill = (fills or {}).get(s, "white")
        if s == active:
            fill = STATE_COLOUR.get(s, ex.GREY)
        ax.text(x, y, s.replace("_", "\n"), ha="center", va="center", fontsize=8,
                color="white" if s == active else "black", weight="bold",
                bbox={"boxstyle": "round,pad=0.5", "fc": fill, "ec": "black", "lw": 1.2})
    x, y = POS[initial]
    ax.annotate("", (x - 0.55, y + 0.25), (x - 1.15, y + 0.7),
                arrowprops={"arrowstyle": "-|>", "color": "black"})
    ax.plot(x - 1.2, y + 0.74, "o", color="black", ms=7)
    xs, ys = zip(*(POS[s] for s in states), strict=True)
    ax.set_xlim(min(xs) - 1.5, max(xs) + 1.1)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 1.0)


def embed(readme: Path, tag: str, block: str) -> None:
    """Replace the text between ``<!-- TAG -->`` and ``<!-- /TAG -->``."""
    text = readme.read_text(encoding="utf-8")
    start, end = f"<!-- {tag} -->", f"<!-- /{tag} -->"
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(f"{head}{start}\n{block}\n{end}{tail}", encoding="utf-8")
    print(f"embedded '{tag}' in {readme.relative_to(ex.REPO)}")


def fig_machine():
    """The diagram, drawn from the text ``state_machine_plantuml`` returns."""
    report = ex.call(B + "state_machine_validate", definition=MACHINE)
    uml = ex.call(B + "state_machine_plantuml", definition=MACHINE)["plantuml"]
    print(uml)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    draw_machine(ax, uml)
    ax.set_title(f"state_machine_plantuml, drawn  (validate: valid={report['valid']}, "
                 f"{len(report['problems'])} problems)", fontsize=9)
    ex.savefig(fig, IMG / "state_machine.png")
    # PlantUML's transition lines are valid Mermaid stateDiagram lines too.
    body = [line.replace("\\n", " ") for line in uml.splitlines()[1:-1]]
    for readme in (HERE / "README.md", HERE / "README.en.md"):   # the blocks are tool output, same in both
        if not readme.exists():
            continue
        embed(readme, "plantuml",
              "```text\n" + uml + "\n```")
        embed(readme, "statediagram",
              "```mermaid\nstateDiagram-v2\n" + "\n".join("  " + b for b in body) + "\n```")


def fig_validate():
    """A machine with an unreachable state, a dead end and a duplicate transition."""
    broken = {**MACHINE,
              "states": MACHINE["states"] + ["emergency_stop", "shutdown"],
              "transitions": MACHINE["transitions"] + [
                  {"source": "emergency_stop", "event": "reset", "target": "patrolling"},
                  {"source": "executing_task", "event": "low_battery", "target": "charging",
                   "guard": "at_base"},
                  {"source": "charging", "event": "power_off", "target": "shutdown"}]}
    report = ex.call(B + "state_machine_validate", definition=broken)
    uml = ex.call(B + "state_machine_plantuml", definition=broken)["plantuml"]
    fills = {s: "#F6C9B8" for s in report["unreachable"]}
    fills.update({s: "#FFE9A8" for s in report["terminal"]})
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 7.6), gridspec_kw={"height_ratios": [3.2, 1]})
    draw_machine(axes[0], uml, fills=fills)
    axes[0].set_title("red: unreachable, yellow: terminal (from state_machine_validate)",
                      fontsize=9)
    lines = [f"valid: {report['valid']}", f"unreachable: {report['unreachable']}",
             f"terminal: {report['terminal']}", "", "problems:"]
    for p in report["problems"]:
        lines.append(f"[{p['severity']}] {p['kind']}")
        lines += ["    " + part for part in textwrap.wrap(p["message"], 100)]
    axes[1].axis("off")
    axes[1].text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
    ex.savefig(fig, IMG / "state_machine_validate.png")
    for p in report["problems"]:
        print("validate:", p)


def simulate_machine(steps=30, tasks=(3, 11, 21)):
    """Drive the machine with a toy patrol robot. Each step the world raises
    events; ``state_machine_step`` decides; the reported actions are run here."""
    state, battery, progress, travel = None, 100.0, 0, 0
    log = []
    for k in range(steps):
        s = state or MACHINE["initial"]
        raised = []
        if s == "patrolling":
            battery -= 2
            if k in tasks:
                raised.append("detect_task")
        elif s == "executing_task":
            battery -= 9
            progress += 20
            if battery < 50:                       # the sensor warns early ...
                raised.append("low_battery")       # ... the guard decides (< 30)
            if progress >= 100:
                raised.append("task_complete")
        elif s == "returning_to_base":
            battery -= 3
            travel += 1
            if travel >= 3:
                raised.append("reach_base")
        elif s == "charging":
            battery = min(100.0, battery + 20)
            if k in tasks:
                raised.append("detect_task")       # not accepted while charging
            if battery >= 100:
                raised.append("charge_complete")
        events = []
        for event in raised:
            out = ex.call(B + "state_machine_step", definition=MACHINE, state=state,
                          event=event, context={"battery": battery})
            events.append({"event": event, "fired": out["transitioned"], "reason": out["reason"],
                           "actions": [a["name"] for a in out["actions"]]})
            state = out["state"]
            for action in out["actions"]:          # the caller runs the callbacks
                if action["name"] in ("start_task", "reset_task"):
                    progress = 0
                elif action["name"] == "plan_route_home":
                    travel = 0
            if out["transitioned"]:
                break
        log.append({"k": k, "state": s, "after": state or s, "battery": battery,
                    "events": events})
    return log


def draw_timeline(axes, log):
    """Battery (top) and state with events (bottom) over the steps."""
    top, bottom = axes
    ks = [e["k"] for e in log]
    top.plot(ks, [e["battery"] for e in log], "-o", color="black", ms=3, lw=1.2)
    top.axhline(50, color=ex.GREY, ls=":", lw=1)
    top.axhline(30, color=ex.RED, ls="--", lw=1)
    top.text(ks[-1] + 0.4, 50, "sensor warns < 50", va="bottom", ha="right", fontsize=6.5,
             color=ex.GREY)
    top.text(ks[-1] + 0.4, 30, "guard: battery < 30", va="top", ha="right", fontsize=6.5,
             color=ex.RED)
    top.set_ylabel("battery [%]")
    top.set_ylim(0, 108)
    order = list(STATE_COLOUR)
    for e in log:
        row = order.index(e["state"])
        bottom.barh(row, 1.0, left=e["k"] - 0.5, height=0.7, color=STATE_COLOUR[e["state"]])
        for j, ev in enumerate(e["events"]):
            y = -0.9                               # all events in one strip on top
            bottom.plot([e["k"], e["k"] + 0.7 * j], [row - 0.35, y + 0.12], "-",
                        color=ex.GREY, lw=0.6)
            bottom.plot(e["k"] + 0.7 * j, y, "v" if ev["fired"] else "x",
                        color="black" if ev["fired"] else ex.RED, ms=6, mew=1.6)
            bottom.text(e["k"] + 0.7 * j, y - 0.22, ev["event"], rotation=90, ha="center",
                        va="bottom", fontsize=6, color="black" if ev["fired"] else ex.RED)
    bottom.set_yticks(range(len(order)))
    bottom.set_yticklabels(order)
    bottom.set_ylim(len(order) + 0.3, -3.0)
    bottom.set_xlabel("step")
    bottom.grid(axis="y", visible=False)
    bottom.plot([], [], "v", color="black", label="event fired a transition")
    bottom.plot([], [], "x", color=ex.RED, mew=1.6, label="event rejected (clean exit)")
    bottom.legend(loc="lower left", fontsize=7, ncol=2, frameon=True)


def state_machine_run():
    log = simulate_machine()
    for e in log:
        for ev in e["events"]:
            print(f"step {e['k']:2d} {e['state']:18s} battery={e['battery']:5.1f} "
                  f"{ev['event']:15s} fired={ev['fired']} reason={ev['reason']!r} "
                  f"actions={ev['actions']}")
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.7]})
    draw_timeline(axes, log)
    axes[0].set_title("state_machine_step driven by a simulated patrol robot")
    ex.savefig(fig, IMG / "state_machine_timeline.png")

    # Animation: the diagram with the current state, next to the battery.
    uml = ex.call(B + "state_machine_plantuml", definition=MACHINE)["plantuml"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.7),
                                      gridspec_kw={"width_ratios": [1.5, 1]})
    hold = 3

    def update(i):
        e = log[i // hold]
        left.clear()
        fired = next((ev for ev in e["events"] if ev["fired"]), None)
        rejected = [ev for ev in e["events"] if not ev["fired"]]
        draw_machine(left, uml, active=e["after"],
                     fired=(e["state"], fired["event"]) if fired else None)
        note = ""
        if fired:
            note = f"{fired['event']} -> run {fired['actions']}"
        elif rejected:
            note = f"{rejected[0]['event']} rejected: {rejected[0]['reason']}"
        left.set_title(f"step {e['k']}: {note}", fontsize=8)
        right.clear()
        seen = log[:i // hold + 1]
        right.plot([s["k"] for s in seen], [s["battery"] for s in seen], "-", color="black")
        right.plot(e["k"], e["battery"], "o", color=STATE_COLOUR[e["after"]], ms=8)
        right.axhline(30, color=ex.RED, ls="--", lw=1)
        right.set_xlim(0, len(log))
        right.set_ylim(0, 108)
        right.set_xlabel("step")
        right.set_ylabel("battery [%]")
        right.set_title("battery (guard threshold dashed)", fontsize=8)

    ex.save_gif(fig, update, len(log) * hold, IMG / "state_machine.gif", fps=8)


# --------------------------------------------------------------------------
# Behaviour tree
# --------------------------------------------------------------------------

TREE_XML = """
<Selector name="Robot">
  <Sequence name="Battery low">
    <Condition name="battery &lt; 30" key="battery" op="&lt;" value="30"/>
    <Echo name="Warn" message="battery low, charging"/>
    <Charge name="Charge"/>
  </Sequence>
  <Sequence name="Patrol">
    <MoveTo name="Move to A" position="A" duration="2"/>
    <Timeout name="Within 3 s" sec="3">
      <Inspect name="Inspect A" duration="{inspect}"/>
    </Timeout>
    <WhileDoElse name="Survey while charged">
      <Condition name="battery &gt; 50" key="battery" op="&gt;" value="50"/>
      <Survey name="Survey" duration="1.5"/>
      <Echo name="Stop survey" message="battery at 50 % or less, survey ends"/>
    </WhileDoElse>
    <MoveTo name="Return" position="base" duration="2"/>
  </Sequence>
</Selector>
"""
STATUS_COLOUR = {"running": ex.ORANGE, "success": ex.GREEN, "failure": ex.RED}


def load_runner():
    """The graph's script node, so the figures use the very same tick loop."""
    spec = importlib.util.spec_from_file_location(
        "run_tree", HERE / "graph" / "scripts" / "run_tree.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


class Ctx:
    """Stand-in for the NodeContext a script node gets: only ``tool``."""

    tool = staticmethod(ex.call)


def flatten(tree, path="root", depth=0, out=None):
    """``[{path, name, type, depth, children}, ...]`` in outline order."""
    out = [] if out is None else out
    node = {"path": path, "name": tree["name"], "type": tree["type"], "depth": depth,
            "children": [f"{path}/{i}" for i in range(len(tree["children"]))]}
    out.append(node)
    for i, child in enumerate(tree["children"]):
        flatten(child, f"{path}/{i}", depth + 1, out)
    return out


def layout(nodes):
    """x of a leaf is its rank among the leaves; a parent sits above its children."""
    by_path = {n["path"]: n for n in nodes}
    x, leaf = {}, 0
    for n in reversed(nodes):                       # children before parents
        if not n["children"]:
            continue
    for n in nodes:
        if not n["children"]:
            x[n["path"]] = float(leaf)
            leaf += 1
    for n in reversed(nodes):
        if n["children"]:
            x[n["path"]] = sum(x[c] for c in n["children"]) / len(n["children"])
    return {p: (x[p], -1.25 * by_path[p]["depth"]) for p in x}


def draw_tree(ax, nodes, statuses=None):
    """Boxes are control nodes, rounded boxes decorators, plain labels leaves."""
    pos = layout(nodes)
    ax.axis("off")
    ax.grid(False)
    for n in nodes:
        for c in n["children"]:
            ax.plot([pos[n["path"]][0], pos[c][0]], [pos[n["path"]][1] - 0.3, pos[c][1] + 0.3],
                    "-", color="#555555", lw=1, zorder=1)
    for n in nodes:
        status = (statuses or {}).get(n["path"])
        fill = STATUS_COLOUR.get(status, "white")
        control = n["type"] in ("Sequence", "Selector", "WhileDoElse")
        decorator = bool(n["children"]) and not control
        label = "\n".join(textwrap.wrap(n["name"], 11)) + f"\n{n['type']}"
        ax.text(*pos[n["path"]], label, ha="center", va="center", fontsize=6.5,
                color="white" if status else "black", zorder=2,
                bbox={"boxstyle": "round,pad=0.35" if decorator else "square,pad=0.35",
                      "fc": fill, "ec": "black" if control or decorator else ex.GREY,
                      "lw": 1.4 if control else 0.8})
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)


def draw_ticks(ax, nodes, log, title):
    """Status of every node on every tick (white: not ticked)."""
    code = {"running": 1, "success": 2, "failure": 3}
    grid = [[code.get(e["nodes"].get(n["path"]), 0) for e in log] for n in nodes]
    ax.imshow(grid, aspect="auto", interpolation="nearest", vmin=0, vmax=3,
              cmap=ListedColormap(["white", ex.ORANGE, ex.GREEN, ex.RED]),
              extent=[-0.5, len(log) - 0.5, len(nodes) - 0.5, -0.5])
    ax.set_yticks(range(len(nodes)))
    ax.set_yticklabels(["   " * n["depth"] + n["name"] for n in nodes], fontsize=7, ha="left")
    ax.tick_params(axis="y", pad=112, length=0)
    ax.set_xlabel("tick")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(title, fontsize=8)
    ax.grid(False)
    for y in range(len(nodes)):
        ax.axhline(y + 0.5, color="#DDDDDD", lw=0.5)


def behaviour_tree():
    run = load_runner()
    report = ex.call(B + "behavior_tree_validate", tree=TREE_XML.format(inspect=2))
    print(report["outline"])
    print({k: report[k] for k in ("valid", "node_count", "depth", "actions", "blackboard_keys",
                                  "needs_clock")})
    bad = ex.call(B + "behavior_tree_validate", tree={"type": "Sequence", "children": [
        {"type": "Timeout", "child": {"type": "Action", "action": "inspect"}},
        {"type": "Retry", "children": []}]})
    print("invalid tree:", bad["valid"], bad["problems"])
    nodes = flatten(report["tree"])

    fig, ax = plt.subplots(figsize=(10, 4.2))
    draw_tree(ax, nodes)
    ax.set_title(f"behavior_tree_validate: {report['node_count']} nodes, depth {report['depth']}, "
                 f"actions {report['actions']}", fontsize=9)
    ex.savefig(fig, IMG / "behavior_tree.png")

    # Three missions with the same tree.
    slow = ex.call(B + "behavior_tree_validate", tree=TREE_XML.format(inspect=4))["tree"]
    runs = [("battery 100 %", run(Ctx, tree=report["tree"], battery=100.0)),
            ("battery 20 %", run(Ctx, tree=report["tree"], battery=20.0)),
            ("battery 100 %, inspection takes 4 s", run(Ctx, tree=slow, battery=100.0))]
    for name, out in runs:
        said = [m for e in out["log"] for m in e["messages"]]
        print(f"{name}: status={out['status']} ticks={out['ticks']} "
              f"battery={out['battery']} messages={said}")
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.4), sharey="row", sharex="col",
                             gridspec_kw={"height_ratios": [1, 3.2],
                                          "width_ratios": [r[1]["ticks"] + 8 for r in runs]})
    for col, (name, out) in enumerate(runs):
        log = out["log"]
        axes[0, col].plot([e["tick"] for e in log], [e["battery"] for e in log], color="black")
        axes[0, col].set_ylim(0, 108)
        axes[0, col].set_title(f"{name}\n{out['ticks']} ticks -> {out['status']}", fontsize=9)
        draw_ticks(axes[1, col], nodes, log, "")
    axes[0, 0].set_ylabel("battery [%]")
    for status, colour in STATUS_COLOUR.items():
        axes[0, 0].plot([], [], "s", color=colour, label=status)
    axes[0, 0].legend(loc="lower left", fontsize=7, ncol=3, frameon=True)
    ex.savefig(fig, IMG / "behavior_tree_ticks.png")

    # Animation of the first mission: the tree, coloured by what each tick visited.
    log = runs[0][1]["log"]
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    hold = 2

    def update(i):
        e = log[min(i // hold, len(log) - 1)]
        ax.clear()
        draw_tree(ax, nodes, e["nodes"])
        doing = ", ".join(e["actions"]) or (e["messages"][0] if e["messages"] else "-")
        ax.set_title(f"tick {e['tick']} (t = {e['now']:.1f} s): root {e['status']}, "
                     f"battery {e['battery']:.0f} %, action: {doing}", fontsize=9)

    ex.save_gif(fig, update, (len(log) + 2) * hold, IMG / "behavior_tree.gif", fps=8)


def fig_semantics():
    """Re-ticking a finished tree: the default starts again, upstream stays finished."""
    tree = {"type": "Sequence", "name": "two steps", "children": [
        {"type": "Echo", "message": "one"}, {"type": "Echo", "message": "two"}]}
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    for row, semantics in enumerate(["corrected", "upstream"]):
        memory = None
        for k in range(9):
            out = ex.call(B + "behavior_tree_tick", tree=tree, memory=memory, semantics=semantics)
            memory = out["memory"]
            ax.barh(row, 0.9, left=k - 0.45, height=0.7, color=STATUS_COLOUR[out["status"]])
            ax.text(k, row, out["status"], ha="center", va="center", fontsize=6.5, color="white")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['semantics="corrected"', 'semantics="upstream"'])
    ax.invert_yaxis()
    ax.set_xlabel("tick")
    ax.set_title("root status of a two-child Sequence that is ticked after it finished",
                 fontsize=9)
    ax.grid(False)
    ex.savefig(fig, IMG / "semantics.png")


# --------------------------------------------------------------------------
# GaP graph: validate a tree, tick it to the end in a script node, route on status
# --------------------------------------------------------------------------

def build_graph(out: Path) -> Path:
    """``check`` validates the XML and returns the tree as a dict; ``run``
    (a script node) ticks it until the root stops answering ``running``."""
    sg = Subgraph(name="mission_sg")
    sg.add_node("check", type="tool", tool=B + "behavior_tree_validate",
                inputs={"tree": TREE_XML.format(inspect=2).strip()})
    sg.add_node("run", type="script", script="scripts/run_tree.py",
                inputs={"tree": Ref("check.tree"), "battery": 62.0})
    sg.add_exit("mission_done")
    sg.add_exit("mission_failed")
    sg.add_exit("invalid_tree")
    sg.set_on_error("error")                       # run raises if max_ticks runs out
    sg.add_edge("START", "check")
    sg.add_conditional_edges("check", {"True": "run", "False": "invalid_tree"},
                             router_field="valid")
    sg.add_conditional_edges("run", {"success": "mission_done", "failure": "mission_failed"},
                             router_field="status")
    for name in ("mission_done", "mission_failed", "invalid_tree"):
        sg.add_edge(name, "END")

    wf = Workflow(name="run_mission_tree",
                  description="Validate a behaviour tree given as XML, tick it to the end "
                              "in a script node and route on the root status.")
    wf.add_subgraph(sg)
    wf.add_node("mission", type="subgraph", ref="mission_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "mission")
    wf.add_conditional_edges(
        "mission", {"mission_done": "done", "mission_failed": "abort",
                    "invalid_tree": "abort", "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "run_mission_tree", wf_json)

    check = ex.node_output(trace, "mission_sg.check")
    out = ex.node_output(trace, "mission_sg.run")
    said = [m for e in out["log"] for m in e["messages"]]
    print("nodes that ran:", ran)
    print(f"run: status={out['status']} ticks={out['ticks']} battery={out['battery']} "
          f"messages={said}")
    nodes = flatten(check["tree"])
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 3.2]})
    axes[0].plot([e["tick"] for e in out["log"]], [e["battery"] for e in out["log"]],
                 color="black")
    axes[0].axhline(50, color=ex.GREY, ls=":", lw=1)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("battery [%]")
    axes[0].set_title(f"run: {out['ticks']} ticks -> status {out['status']!r}, "
                      f"battery {out['battery']:.0f} %", fontsize=9)
    draw_ticks(axes[1], nodes, out["log"], "")
    for status, colour in STATUS_COLOUR.items():
        axes[0].plot([], [], "s", color=colour, label=status)
    axes[0].legend(loc="lower left", fontsize=7, ncol=3, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")


if __name__ == "__main__":
    fig_machine()
    fig_validate()
    state_machine_run()
    behaviour_tree()
    fig_semantics()
    graph_example()
