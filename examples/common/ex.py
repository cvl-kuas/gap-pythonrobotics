"""Shared helpers for the example scripts.

Three things live here:

* ``call`` — invoke a tool of this registry by name, exactly as a GaP graph
  node would (through ``gap_core.tools.ToolRegistry``).
* ``savefig`` / ``save_gif`` — write the figures and animations the READMEs
  embed (matplotlib only, headless).
* ``run_graph`` / ``node_output`` / ``mermaid`` — execute a workflow built
  with ``gap.builder`` and turn its ``workflow.json`` into a Mermaid diagram.
"""

from __future__ import annotations

import functools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

#: Root of this registry checkout (parent of ``examples/``).
REPO = Path(__file__).resolve().parents[2]

# One look for every figure. Colours are colour-blind safe (Okabe-Ito).
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F")
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 100, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
    "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, RED, PURPLE, GREY]),
})


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def registry():
    """ToolRegistry holding every ``@tool`` of this checkout."""
    from gap.skills import load_skills
    from gap_core.tools import ToolRegistry

    load_skills(REPO)
    reg = ToolRegistry()
    reg.discover_pending()
    return reg


def call(name: str, **kwargs: Any) -> dict:
    """Call ``<bundle>.<tool>`` the way a graph node does."""
    return registry().invoke(name, None, **kwargs)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def out_dir(script_file: str) -> Path:
    """``img/`` next to the calling script (created if missing)."""
    d = Path(script_file).resolve().parent / "img"
    d.mkdir(exist_ok=True)
    return d


def savefig(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {Path(path).resolve().relative_to(REPO)} ({path.stat().st_size // 1024} kB)")


def save_gif(fig, update, frames: int, path: Path, fps: int = 12) -> None:
    """Render ``update(i)`` for ``i in range(frames)`` into a looping GIF.

    Keep figures small (about 5 x 4 in) and ``frames`` under ~80 so a GIF
    stays below a few hundred kB.
    """
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {Path(path).resolve().relative_to(REPO)} ({path.stat().st_size // 1024} kB)")


def equal(ax, title: str | None = None) -> None:
    """Metric axes with equal scale."""
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    if title:
        ax.set_title(title)


def xy(points) -> tuple[list[float], list[float]]:
    """Split ``[[x, y, ...], ...]`` into two lists for ``ax.plot``."""
    return [p[0] for p in points], [p[1] for p in points]


def frame_indices(n: int, frames: int = 60) -> list[int]:
    """About ``frames`` evenly spaced indices into a series of length ``n``."""
    if n <= frames:
        return list(range(n))
    return [round(i * (n - 1) / (frames - 1)) for i in range(frames)]


# --------------------------------------------------------------------------
# GaP graphs
# --------------------------------------------------------------------------

def run_graph(graph_dir: Path, inputs: dict[str, Any] | None = None) -> Path:
    """``gap run <graph_dir>`` with this registry; returns the trace dir.

    Tools-only run (no robot connector). Raises if the workflow does not end
    on a success end node.
    """
    graph_dir = Path(graph_dir)
    trace = graph_dir / "trace"
    cmd = [str(Path(sys.executable).parent / "gap"), "run", str(graph_dir),
           "--skills", str(REPO), "--trace-dir", str(trace)]
    if inputs:
        cmd += ["--inputs", *[f"{k}={json.dumps(v)}" for k, v in inputs.items()]]
    done = subprocess.run(cmd, capture_output=True, text=True)
    tail = (done.stdout + done.stderr).strip().splitlines()[-3:]
    if done.returncode != 0:
        raise RuntimeError("gap run failed:\n" + "\n".join(tail))
    print(f"gap run {Path(graph_dir).resolve().relative_to(REPO)}: {tail[0] if tail else ''}")
    return trace


def node_output(trace: Path, node: str) -> dict:
    """Output of ``<subgraph>.<node>`` recorded in a trace."""
    return json.loads((Path(trace) / "node_data" / node / "output.json").read_text())


def visited(trace: Path) -> list[str]:
    """Names of the nodes that ran, in start order."""
    nodes = json.loads((Path(trace) / "dag_trace.json").read_text())["nodes"]
    ran = [n for n in nodes if n["visits"]]
    return [n["name"] for n in sorted(ran, key=lambda n: n["started_at"])]


def errored(trace: Path) -> list[str]:
    """Names of the nodes that raised."""
    nodes = json.loads((Path(trace) / "dag_trace.json").read_text())["nodes"]
    return [n["name"] for n in nodes if n["status"] == "error"]


def _refs(value: Any) -> list[str]:
    """Every ``{"$ref": "..."}`` path inside a node's inputs."""
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            return [value["$ref"]]
        return [r for v in value.values() for r in _refs(v)]
    if isinstance(value, list):
        return [r for v in value for r in _refs(v)]
    return []


def mermaid(workflow_json: Path) -> str:
    """Mermaid flowchart of a v3 ``workflow.json``.

    Solid arrows are control flow (labelled with the exit value on
    conditional edges); dotted arrows are dataflow (``$ref`` bindings,
    labelled with the field read). Each subgraph node is drawn as a box
    holding its own nodes.
    """
    wf = json.loads(Path(workflow_json).read_text())
    lines = ["flowchart LR"]

    def nid(scope: str, name: str) -> str:
        return f"{scope}__{name}".replace("-", "_").replace(".", "_")

    def emit_scope(scope, body, indent):
        pad = "  " * indent
        for name, node in body["nodes"].items():
            kind = node["type"]
            if kind == "subgraph":
                ref = node["ref"]
                lines.append(f'{pad}subgraph {nid(scope, name)}["{name} — subgraph {ref}"]')
                lines.append(f"{pad}  direction LR")
                emit_scope(ref, wf["subgraphs"][ref], indent + 1)
                lines.append(f"{pad}end")
            elif kind == "tool":
                lines.append(f'{pad}{nid(scope, name)}["{name}<br/><i>{node["tool"]}</i>"]')
            elif kind == "script":
                lines.append(f'{pad}{nid(scope, name)}[/"{name}<br/><i>{node["script"]}</i>"/]')
            elif kind == "end":
                lines.append(f'{pad}{nid(scope, name)}(["{name} ({node.get("status", "")})"])')
            else:  # noop exit markers and anything else
                lines.append(f'{pad}{nid(scope, name)}(("{name}"))')

    def entry(scope, name):
        """Node an edge into ``name`` should point at (first inner node of a subgraph)."""
        body = wf if scope == "wf" else wf["subgraphs"][scope]
        node = body["nodes"].get(name)
        if node and node["type"] == "subgraph":
            inner = wf["subgraphs"][node["ref"]]
            first = next(d for s, d in inner["edges"] if s == "START")
            return entry(node["ref"], first)
        return nid(scope, name)

    def exits(scope, name):
        """Node an edge out of ``name`` should start from."""
        body = wf if scope == "wf" else wf["subgraphs"][scope]
        node = body["nodes"].get(name)
        if node and node["type"] == "subgraph":
            return nid(scope, name)
        return nid(scope, name)

    def emit_edges(scope, body):
        for src, dst in body["edges"]:
            if src == "START" and scope == "wf":
                lines.append(f"  START((START)) --> {entry(scope, dst)}")
            elif src == "START" or dst == "END":
                continue
            else:
                lines.append(f"  {exits(scope, src)} --> {entry(scope, dst)}")
        for src, cond in body.get("conditional_edges", {}).items():
            for value, dst in cond["mapping"].items():
                if dst == "END":
                    continue
                lines.append(f'  {exits(scope, src)} -- "{value}" --> {entry(scope, dst)}')
        for name, node in body["nodes"].items():
            for ref in _refs(node.get("inputs", {})):
                head, _, field = ref.partition(".")
                if head == "in" or head not in body["nodes"]:
                    continue
                lines.append(f'  {nid(scope, head)} -. "{field}" .-> {nid(scope, name)}')

    emit_scope("wf", wf, 1)
    emit_edges("wf", wf)
    for sg_name, sg in wf["subgraphs"].items():
        emit_edges(sg_name, sg)
        # A subgraph input binds to the upstream subgraph output of the same name.
        for inp in sg.get("inputs", {}):
            for other_name, other in wf["subgraphs"].items():
                if other_name != sg_name and inp in other.get("outputs", {}):
                    producer = other["outputs"][inp]["$ref"].partition(".")[0]
                    for name, node in sg["nodes"].items():
                        if f"in.{inp}" in _refs(node.get("inputs", {})):
                            lines.append(
                                f'  {nid(other_name, producer)} -. "{inp}" .-> {nid(sg_name, name)}')
    return "\n".join(lines)


def write_mermaid(workflow_json: Path) -> Path:
    """Write ``graph.mmd`` next to ``workflow.json`` and return its path."""
    path = Path(workflow_json).with_name("graph.mmd")
    path.write_text(mermaid(workflow_json) + "\n", encoding="utf-8")
    print(f"wrote {Path(path).resolve().relative_to(REPO)}")
    return path


def embed_mermaid(readme: Path, name: str, workflow_json: Path) -> None:
    """Replace the block between ``<!-- mermaid:NAME -->`` and
    ``<!-- /mermaid:NAME -->`` in ``readme`` with the workflow's diagram, so
    the README always shows the graph that was actually built and run.

    The English version next to it (``README.en.md``) is updated the same
    way when it exists and carries the markers."""
    readme = Path(readme)
    start, end = f"<!-- mermaid:{name} -->", f"<!-- /mermaid:{name} -->"
    block = f"{start}\n```mermaid\n{mermaid(workflow_json)}\n```\n{end}"
    english = readme.with_name(readme.stem + ".en" + readme.suffix)
    for path in (readme, english):
        if path != readme and not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if start not in text or end not in text:
            if path == readme:
                raise ValueError(f"{readme} has no {start} ... {end} block")
            continue
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        path.write_text(head + block + tail, encoding="utf-8")
        print(f"embedded graph '{name}' in {path.resolve().relative_to(REPO)}")


# --------------------------------------------------------------------------
# Graph picture (matplotlib; same content as the Mermaid diagram)
# --------------------------------------------------------------------------

def _layers(nodes: list[str], edges: list[tuple[str, str]], first: list[str]) -> dict[str, int]:
    """Column of each node: longest path from the entry nodes, ignoring the
    back edges of loops."""
    succ = {n: [d for s, d in edges if s == n and d in nodes] for n in nodes}
    back, state = set(), {}

    def dfs(n):
        state[n] = 1
        for d in succ[n]:
            if state.get(d) == 1:
                back.add((n, d))
            elif d not in state:
                dfs(d)
        state[n] = 2

    for n in first + nodes:
        if n in succ and n not in state:
            dfs(n)
    col = {n: 0 for n in nodes}
    for _ in nodes:
        for n in nodes:
            for d in succ[n]:
                if (n, d) not in back:
                    col[d] = max(col[d], col[n] + 1)
    return col


def _scope_edges(body: dict) -> list[tuple[str, str, str]]:
    """``(src, dst, label)`` control edges of one scope."""
    out = [(s, d, "") for s, d in body["edges"]]
    for src, cond in body.get("conditional_edges", {}).items():
        out += [(src, dst, value) for value, dst in cond["mapping"].items()]
    return out


def draw_graph(workflow_json: Path, png: Path, ran: list[str] | None = None,
               failed: list[str] | None = None) -> None:
    """Draw a v3 workflow as a picture.

    Boxes with a grey frame are subgraphs; inside them, rectangles are tool
    or script nodes and circles are exit markers. Solid arrows are control
    flow (labelled with the routing value), dotted arrows are dataflow
    (``$ref``). Nodes listed in ``ran`` (see ``visited``) are filled, so the
    picture shows which branch a run took; nodes listed in ``failed`` (see
    ``errored``) are filled red.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    wf = json.loads(Path(workflow_json).read_text())
    ran_set = set(ran or [])
    top_edges = _scope_edges(wf)
    top_nodes = list(wf["nodes"])
    top_col = _layers(top_nodes, [(s, d) for s, d, _ in top_edges],
                      [d for s, d, _ in top_edges if s == "START"])

    # Size and inner layout of every top-level item.
    cw, rh = 3.4, 1.0                        # cell width / row height
    inner: dict[str, dict] = {}
    for name in top_nodes:
        node = wf["nodes"][name]
        if node["type"] != "subgraph":
            inner[name] = {"w": 1, "h": 1}
            continue
        sg = wf["subgraphs"][node["ref"]]
        edges = _scope_edges(sg)
        names = list(sg["nodes"])
        col = _layers(names, [(s, d) for s, d, _ in edges],
                      [d for s, d, _ in edges if s == "START"])
        rows: dict[str, int] = {}
        used: dict[int, int] = {}
        for n in names:
            rows[n] = used.get(col[n], 0)
            used[col[n]] = rows[n] + 1
        inner[name] = {"w": max(col.values()) + 1, "h": max(used.values()),
                       "col": col, "row": rows, "sg": sg, "edges": edges, "ref": node["ref"]}

    # Place top-level items: columns left to right, items of a column stacked.
    col_w = {}
    for name in top_nodes:
        col_w[top_col[name]] = max(col_w.get(top_col[name], 0), inner[name]["w"])
    col_x, x = {}, 0.0
    for c in sorted(col_w):
        col_x[c] = x
        x += col_w[c] * cw + 1.2
    pos: dict[str, tuple[float, float]] = {}
    boxes = []
    col_y: dict[int, float] = {}
    for name in top_nodes:
        c, info = top_col[name], inner[name]
        y0 = col_y.get(c, 0.0)
        col_y[c] = y0 - info["h"] * rh - 1.0
        if "sg" not in info:
            pos[name] = (col_x[c] + cw / 2, y0 - rh / 2)
            continue
        boxes.append((name, info["ref"], col_x[c], y0, info["w"] * cw, info["h"] * rh))
        for n in info["sg"]["nodes"]:
            pos[f"{name}/{n}"] = (col_x[c] + (info["col"][n] + 0.5) * cw,
                                  y0 - (info["row"][n] + 0.5) * rh)
    pos["START"] = (-1.4, -rh / 2)

    fig, ax = plt.subplots(figsize=(min(18, 0.56 * (x + 2.5)), max(2.2, 0.75 * -min(col_y.values()))))
    ax.axis("off")
    ax.grid(False)

    top_pad = [0.0]

    def node_box(key, label, sub, kind):
        cx, cy = pos[key]
        fill = "#F6C9B8" if key in bad_keys else ("#CFE5F3" if key in ran_keys else "white")
        if kind in ("noop", "end", "start"):
            ax.text(cx, cy, label, ha="center", va="center", fontsize=8,
                    bbox={"boxstyle": "round,pad=0.35,rounding_size=0.9", "fc": fill,
                          "ec": GREEN if "success" in sub or kind == "noop" else
                          (RED if "failure" in sub else "black"), "lw": 1.2})
            return
        ax.add_patch(FancyBboxPatch((cx - 1.25, cy - 0.34), 2.5, 0.68,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fill, ec="black", lw=1.0))
        if len(sub) > 22 and "." in sub and not sub.endswith(".py"):           # long name: bundle and tool on two lines
            head, _, tail = sub.partition(".")
            ax.text(cx, cy + 0.19, label, ha="center", va="center", fontsize=8, weight="bold")
            ax.text(cx, cy - 0.13, f"{head}.\n{tail}", ha="center", va="center", style="italic",
                    fontsize=5.6, linespacing=0.95)
            return
        ax.text(cx, cy + 0.12, label, ha="center", va="center", fontsize=8, weight="bold")
        ax.text(cx, cy - 0.14, sub, ha="center", va="center", fontsize=6.5, style="italic")

    def arrow(a, b, label="", dotted=False, rad=0.0):
        (x0, y0), (x1, y1) = a, b
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
            connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
            ls=":" if dotted else "-", lw=1.0, color=PURPLE if dotted else "#333333"))
        if label:
            # arc3 bulges to the right of the direction of travel for rad > 0
            sign = (-1 if x1 >= x0 else 1) * (1 if rad > 0 else -1)
            f = 0.5 if rad else 0.4                  # straight edges: label nearer the source
            mx = x0 + f * (x1 - x0)
            my = y0 + f * (y1 - y0) + (0.5 * abs(rad) * abs(x1 - x0) + 0.02) * sign * bool(rad)
            ax.text(mx, my, label, ha="center", va="center" if rad else "bottom", fontsize=6.5,
                    color=PURPLE if dotted else "#333333",
                    bbox={"fc": "white", "ec": "none", "pad": 0.5, "alpha": 0.8})

    def edge_pts(a, b):
        """Leave the right side of ``a`` and enter the left side of ``b``
        (or loop back over the top when ``b`` is not to the right)."""
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ha = 1.25 if a in rect else 0.45
        hb = 1.25 if b in rect else 0.45
        if x1 > x0 + 0.1:
            return (x0 + ha, y0), (x1 - hb, y1), 0.0
        if abs(x1 - x0) <= 0.1:
            return (x0, y0 - 0.36 * (1 if y1 < y0 else -1)), (x1, y1 + 0.36 * (1 if y1 < y0 else -1)), 0.0
        return (x0, y0 + 0.36), (x1, y1 + 0.36), 0.35

    # Which drawn keys ran.
    ran_keys, rect, bad_keys = set(), set(), set()
    for name in top_nodes:
        info = inner[name]
        if "sg" in info:
            for n, nd in info["sg"]["nodes"].items():
                if nd["type"] in ("tool", "script", "router"):
                    rect.add(f"{name}/{n}")
                if f"{info['ref']}.{n}" in ran_set:
                    ran_keys.add(f"{name}/{n}")
                if f"{info['ref']}.{n}" in set(failed or []):
                    bad_keys.add(f"{name}/{n}")

    for name, ref, bx, by, bw, bh in boxes:
        ax.add_patch(FancyBboxPatch((bx - 0.05, by - bh - 0.05), bw + 0.1, bh + 0.45,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#F6F6F6", ec=GREY, lw=1.0, zorder=0))
        ax.text(bx + 0.08, by + 0.2, f"{name}  (subgraph {ref})", fontsize=7.5,
                color="#444444", va="center")
    node_box("START", "START", "", "start")
    for name in top_nodes:
        info, node = inner[name], wf["nodes"][name]
        if "sg" not in info:
            node_box(name, name, node.get("status", ""), node["type"])
            continue
        for n, nd in info["sg"]["nodes"].items():
            sub = nd.get("tool") or nd.get("script") or ""
            node_box(f"{name}/{n}", n, sub, nd["type"])

    def anchor(name, entering):
        """Drawn key for a top-level node as an edge end."""
        info = inner.get(name)
        if not info or "sg" not in info:
            return name
        if entering:
            return f"{name}/" + next(d for s, d, _ in info["edges"] if s == "START")
        return None

    for src, dst, label in top_edges:
        b = anchor(dst, True)
        info = inner.get(src)
        if info and "sg" in info:      # leave a subgraph from the exit marker named by the label
            a = f"{src}/{label}" if f"{src}/{label}" in pos else None
            if a is None:              # on_error exit: start from the box edge
                bx = next(q for q in boxes if q[0] == src)
                p0, p1 = (bx[2] + bx[4] / 2, bx[3] - bx[5] - 0.05), (pos[b][0], pos[b][1] + 0.3)
                if pos[b][1] < p0[1]:
                    arrow(p0, p1, label)
                else:
                    arrow(p0, (pos[b][0] - 0.5, pos[b][1]), label)
                continue
            p0, p1, rad = edge_pts(a, b)
            if top_col[dst] - top_col[src] > 1:      # skips a column: arc over it
                up = pos[b][1] >= pos[a][1] - 0.1
                p0 = (pos[a][0], pos[a][1] + (0.2 if up else -0.2))
                p1 = (pos[b][0], pos[b][1] + (0.36 if up else -0.2))
                rad = -0.22 if up else 0.22
                top_pad[0] = max(top_pad[0], 0.13 * (p1[0] - p0[0]) if up else 0.0)
            arrow(p0, p1, "", rad=rad)
        else:
            p0, p1, rad = edge_pts(src, b)
            arrow(p0, p1, label, rad=rad)
    for name in top_nodes:
        info = inner[name]
        if "sg" not in info:
            continue
        for src, dst, label in info["edges"]:
            if src == "START" or dst == "END":
                continue
            p0, p1, rad = edge_pts(f"{name}/{src}", f"{name}/{dst}")
            arrow(p0, p1, label, rad=rad)
        for n, nd in info["sg"]["nodes"].items():
            fields: dict[str, list[str]] = {}          # one arrow per producer node
            for ref in _refs(nd.get("inputs", {})):
                head, _, fld = ref.partition(".")
                if head in info["sg"]["nodes"] and fld not in fields.setdefault(head, []):
                    fields[head].append(fld)
            for head, flds in fields.items():
                (x0, y0), (x1, y1) = pos[f"{name}/{head}"], pos[f"{name}/{n}"]
                arrow((x0, y0 - 0.36), (x1, y1 - 0.36), ", ".join(flds), dotted=True, rad=0.3)
    # Cross-subgraph dataflow: an input binds to the same-named output upstream.
    for name in top_nodes:
        info = inner[name]
        for inp in (info["sg"].get("inputs", {}) if "sg" in info else {}):
            users = [n for n, nd in info["sg"]["nodes"].items()
                     if f"in.{inp}" in _refs(nd.get("inputs", {}))]
            for other in top_nodes:
                oinfo = inner[other]
                if other == name or "sg" not in oinfo or inp not in oinfo["sg"].get("outputs", {}):
                    continue
                producer = oinfo["sg"]["outputs"][inp]["$ref"].partition(".")[0]
                for user in users:
                    (x0, y0), (x1, y1) = pos[f"{other}/{producer}"], pos[f"{name}/{user}"]
                    arrow((x0, y0 - 0.36), (x1, y1 - 0.36), inp, dotted=True, rad=0.25)
    ax.set_xlim(-2.1, x)
    ax.set_ylim(min(col_y.values()) + 0.1, 0.9 + top_pad[0])
    savefig(fig, Path(png))
