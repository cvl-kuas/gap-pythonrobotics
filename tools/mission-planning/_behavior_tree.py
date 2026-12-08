"""Behaviour tree, ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``MissionPlanning/BehaviorTree/behavior_tree.py``
- ``MissionPlanning/BehaviorTree/robot_behavior_case.py`` and
  ``robot_behavior_tree.xml`` (the case study the tests replay)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Upstream builds a tree of node objects that keep their own state and call
Python code. Here the tree is data — a nested dict, or upstream's XML — and
one call is one tick: the per-node state ("memory": child index of a
Sequence/Selector, start time of Sleep/Timeout/Delay, whether an Action was
already requested) comes in and goes back out, keyed by node path
(``"root"``, ``"root/0"``, ``"root/0/2"``, ...).

Node types are upstream's: ``Sequence``, ``Selector``, ``WhileDoElse``
(control); ``Inverter``, ``Timeout``, ``Delay``, ``ForceSuccess``,
``ForceFailure`` (decorators); ``Sleep``, ``Echo`` (leaves). Upstream's
user-defined ``ActionNode`` subclasses become two data-driven leaves:

- ``Condition`` — a blackboard condition (``_conditions.py``): SUCCESS or
  FAILURE;
- ``Action`` — reported to the caller in ``requested_actions`` and RUNNING
  until the caller passes its outcome in ``action_results``. An XML tag that
  is not a built-in (``<MoveToPosition position="A"/>``) is read as such an
  Action, which is what ``register_node_builder`` is for upstream.

The tick rules are upstream's, including its one-child-per-tick control
nodes: a Sequence ticks one child per tick, answers RUNNING when that child
succeeds, and needs one more tick after its last child to answer SUCCESS
(Selector likewise).

Differences from upstream:

- The clock is the ``now`` argument, not ``time.time()``; nothing sleeps and
  ``Echo`` messages are returned instead of printed.
- ``semantics="corrected"`` (default) fixes four upstream defects;
  ``semantics="upstream"`` reproduces them:

  1. ``InverterNode`` turns RUNNING into FAILURE (its docstring says RUNNING
     stays RUNNING). Corrected: RUNNING passes through.
  2. ``WhileDoElseNode`` raises ``ValueError("Unknown status")`` when its
     condition child is RUNNING. Corrected: it answers RUNNING.
  3. Nothing is ever rewound: ``reset()`` clears only the displayed status,
     so a finished Sequence/Selector keeps its child index (it answers
     SUCCESS/FAILURE again without ticking anything, or resumes at the child
     that failed) and Sleep/Timeout/Delay keep their start time (a Timeout
     that expired once fails forever). Corrected: when a node finishes with
     SUCCESS or FAILURE the memory of its whole subtree is cleared, so the
     next tick starts it afresh (and a Timeout that expires abandons its
     running child).
  4. ``<Timeout>`` without a ``name`` is called ``"SelectorNode"``; here it
     is ``"TimeoutNode"`` in both modes.
"""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET

from . import _conditions

SUCCESS, FAILURE, RUNNING = "success", "failure", "running"
SEMANTICS = ("corrected", "upstream")

CONTROL = ("Sequence", "Selector", "WhileDoElse")
DECORATOR = ("Inverter", "Timeout", "Delay", "ForceSuccess", "ForceFailure")
LEAF = ("Sleep", "Echo", "Condition", "Action")
TIMED = ("Sleep", "Timeout", "Delay")
_CANONICAL = {t.lower(): t for t in CONTROL + DECORATOR + LEAF}
_CONDITION_ATTRS = ("key", "op", "value", "value_key")


def _canonical(type_name) -> str | None:
    if not isinstance(type_name, str):
        return None
    return _CANONICAL.get(type_name.replace("_", "").replace("-", "").lower())


def _json_or_text(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def _from_xml(element) -> dict:
    """One XML element → the dict form (children are converted recursively)."""
    attrs = dict(element.attrib)
    node: dict = {"type": element.tag}
    if "name" in attrs:
        node["name"] = attrs.pop("name")
    kind = _canonical(element.tag)
    if kind is None:
        # A user-defined node: upstream needs a registered builder; here it is
        # an Action named after the tag, with the attributes as parameters.
        node.update(type="Action", action=element.tag, params=attrs)
    elif kind in TIMED:
        if "sec" in attrs:
            node["sec"] = attrs["sec"]
    elif kind == "Echo":
        if "message" in attrs:
            node["message"] = attrs["message"]
    elif kind == "Condition":
        cond = {k: attrs[k] for k in _CONDITION_ATTRS if k in attrs}
        if "value" in cond:
            cond["value"] = _json_or_text(cond["value"])
        # A bare key keeps the string form, so that "!key" negates as in dicts.
        node["condition"] = cond["key"] if list(cond) == ["key"] else cond
    elif kind == "Action":
        if "action" in attrs:
            node["action"] = attrs.pop("action")
        node["params"] = attrs
    children = [_from_xml(child) for child in element]
    if children:
        node["children"] = children
    return node


def _float(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


def _normalise(raw, path: str, problems: list) -> dict:
    def problem(kind, message):
        problems.append({"kind": kind, "path": path, "message": f"{path}: {message}"})

    if not isinstance(raw, dict):
        problem("malformed", "a node must be a dict")
        return {"type": "Invalid", "name": "?", "children": []}
    kind = _canonical(raw.get("type"))
    name = raw.get("name")
    if name is not None and not isinstance(name, str):
        problem("malformed", "'name' must be a string")
        name = None
    node: dict = {"type": kind or "Invalid", "name": name, "children": []}

    children = raw.get("children")
    if "child" in raw:
        if children is not None:
            problem("malformed", "give 'child' or 'children', not both")
        children = [raw["child"]]
    if children is None:
        children = []
    if not isinstance(children, list | tuple):
        problem("malformed", "'children' must be a list")
        children = []
    node["children"] = [_normalise(c, f"{path}/{i}", problems) for i, c in enumerate(children)]
    n = len(children)

    if kind is None:
        problem("unknown_type", f"unknown node type {raw.get('type')!r}")
        node["name"] = name or "?"
        return node
    if kind in CONTROL:
        if n == 0:
            problem("children", f"{kind} needs at least one child")
        elif kind == "WhileDoElse" and n not in (2, 3):
            problem("children", f"WhileDoElse needs 2 or 3 children (condition, do[, else]), got {n}")
    elif kind in DECORATOR:
        if n != 1:
            problem("children", f"{kind} needs exactly one child, got {n}")
    elif n != 0:
        problem("children", f"{kind} is a leaf and takes no children, got {n}")

    if kind in TIMED:
        sec = _float(raw.get("sec"))
        if sec is None:
            problem("parameter", f"{kind} needs a finite number 'sec' [s]")
            sec = 0.0
        node["sec"] = sec
    elif kind == "Echo":
        if not isinstance(raw.get("message"), str):
            problem("parameter", "Echo needs a string 'message'")
        node["message"] = raw.get("message") if isinstance(raw.get("message"), str) else ""
    elif kind == "Condition":
        cond = raw.get("condition", raw.get("key"))
        issues = ["Condition needs a 'condition'"] if cond is None else _conditions.check(cond)
        for issue in issues:
            problem("condition", issue)
        node["condition"] = copy.deepcopy(cond) if not issues else False
        if node["name"] is None:
            node["name"] = _conditions.label(cond) if not issues else "Condition"
    elif kind == "Action":
        action = raw.get("action", name)
        if not isinstance(action, str) or not action:
            problem("parameter", "Action needs an 'action' name (or a 'name')")
            action = "?"
        params = raw.get("params", {})
        if not isinstance(params, dict):
            problem("parameter", "'params' must be a dict")
            params = {}
        node["action"] = action
        node["params"] = copy.deepcopy(params)
        if node["name"] is None:
            node["name"] = action
    if node["name"] is None:
        node["name"] = kind + "Node"  # upstream's default: the class name
    return node


def parse(tree) -> tuple[dict | None, list[dict]]:
    """Read a dict or XML tree; returns ``(normalised tree | None, problems)``."""
    problems: list[dict] = []
    if isinstance(tree, str):
        try:
            tree = _from_xml(ET.fromstring(tree))
        except ET.ParseError as exc:
            return None, [{"kind": "xml", "path": "root", "message": f"XML does not parse: {exc}"}]
    elif not isinstance(tree, dict):
        return None, [{"kind": "malformed", "path": "root",
                       "message": "tree must be a nested dict or an XML string"}]
    return _normalise(tree, "root", problems), problems


def walk(node: dict, path: str = "root"):
    yield path, node
    for i, child in enumerate(node["children"]):
        yield from walk(child, f"{path}/{i}")


def outline(node: dict, indent: int = 0) -> str:
    """Upstream ``BehaviorTree.to_text`` without the status colours."""
    pad = "  " * indent
    if node["type"] in CONTROL:
        text = f"{pad}[{node['name']}]\n"
    elif node["type"] in DECORATOR:
        text = f"{pad}({node['name']})\n"
    else:
        text = f"{pad}<{node['name']}>\n"
    return text + "".join(outline(child, indent + 2) for child in node["children"])


def describe(tree) -> dict:
    """Validation report plus a few facts about the tree."""
    root, problems = parse(tree)
    if root is None:
        return {"valid": False, "problems": problems, "tree": None, "node_count": 0, "depth": 0,
                "actions": [], "blackboard_keys": [], "needs_clock": False, "outline": ""}
    nodes = list(walk(root))
    actions, keys = [], []
    for _, node in nodes:
        if node["type"] == "Action" and node["action"] not in actions:
            actions.append(node["action"])
        if node["type"] == "Condition":
            keys += [k for k in _conditions.keys(node["condition"]) if k not in keys]
    return {
        "valid": not problems,
        "problems": problems,
        "tree": root,
        "node_count": len(nodes),
        "depth": max(path.count("/") for path, _ in nodes) + 1,
        "actions": actions,
        "blackboard_keys": keys,
        "needs_clock": any(node["type"] in TIMED for _, node in nodes),
        "outline": outline(root) if not problems else "",
    }


class _Tick:
    def __init__(self, blackboard, memory, action_results, now, upstream):
        self.blackboard = blackboard
        self.memory = memory
        self.results = action_results
        self.now = now
        self.upstream = upstream
        self.trace: list[dict] = []
        self.requested: list[dict] = []
        self.messages: list[dict] = []

    def clear(self, path: str) -> None:
        """Forget the memory of ``path`` and everything below it."""
        if self.upstream:
            return
        prefix = path + "/"
        for key in [k for k in self.memory if k == path or k.startswith(prefix)]:
            del self.memory[key]

    def start_time(self, path: str, node: dict) -> float:
        if self.now is None:
            raise ValueError(f"{path}: {node['type']} needs the clock; pass now [s]")
        return self.memory.setdefault(path, {}).setdefault("start_time", self.now)

    def tick(self, node: dict, path: str) -> str:
        entry = {"path": path, "name": node["name"], "type": node["type"], "status": None}
        self.trace.append(entry)
        status = getattr(self, "_" + node["type"].lower())(node, path)
        entry["status"] = status
        if status != RUNNING:
            self.clear(path)
        return status

    def child(self, node: dict, path: str, index: int = 0) -> str:
        return self.tick(node["children"][index], f"{path}/{index}")

    # ---- control nodes ----
    def _series(self, node, path, stop_on: str, advance_on: str) -> str:
        index = self.memory.get(path, {}).get("index", 0)
        if index >= len(node["children"]):
            return advance_on
        status = self.child(node, path, index)
        if status == stop_on:
            return stop_on
        if status == advance_on:
            self.memory.setdefault(path, {})["index"] = index + 1
        return RUNNING

    def _sequence(self, node, path) -> str:
        return self._series(node, path, stop_on=FAILURE, advance_on=SUCCESS)

    def _selector(self, node, path) -> str:
        return self._series(node, path, stop_on=SUCCESS, advance_on=FAILURE)

    def _whiledoelse(self, node, path) -> str:
        condition = self.child(node, path, 0)
        if condition == SUCCESS:
            self.child(node, path, 1)
            return RUNNING
        if condition == FAILURE:
            return self.child(node, path, 2) if len(node["children"]) == 3 else SUCCESS
        if self.upstream:
            raise ValueError("Unknown status")  # upstream: a RUNNING condition is an error
        return RUNNING

    # ---- decorators ----
    def _inverter(self, node, path) -> str:
        status = self.child(node, path)
        if status == RUNNING and not self.upstream:
            return RUNNING
        return SUCCESS if status == FAILURE else FAILURE

    def _timeout(self, node, path) -> str:
        if self.now - self.start_time(path, node) > node["sec"]:
            return FAILURE
        return self.child(node, path)

    def _delay(self, node, path) -> str:
        if self.now - self.start_time(path, node) > node["sec"]:
            return self.child(node, path)
        return RUNNING

    def _forcesuccess(self, node, path) -> str:
        status = self.child(node, path)
        return SUCCESS if status == FAILURE else status

    def _forcefailure(self, node, path) -> str:
        status = self.child(node, path)
        return FAILURE if status == SUCCESS else status

    # ---- leaves ----
    def _sleep(self, node, path) -> str:
        return SUCCESS if self.now - self.start_time(path, node) > node["sec"] else RUNNING

    def _echo(self, node, path) -> str:
        self.messages.append({"path": path, "name": node["name"], "message": node["message"]})
        return SUCCESS

    def _condition(self, node, path) -> str:
        try:
            return SUCCESS if _conditions.evaluate(node["condition"], self.blackboard) else FAILURE
        except _conditions.MissingKey as exc:
            self.trace[-1]["note"] = f"{exc.key!r} is not on the blackboard"
            return FAILURE

    def _action(self, node, path) -> str:
        result = self.results.get(path, self.results.get(node["name"]))
        state = self.memory.get(path, {})
        if result in (SUCCESS, FAILURE):
            if "started" in state:
                del state["started"]
            return result
        if result not in (None, RUNNING):
            raise ValueError(f"action_results[{path!r}] must be 'success', 'failure' or"
                             f" 'running', got {result!r}")
        self.requested.append({"path": path, "name": node["name"], "action": node["action"],
                               "params": copy.deepcopy(node["params"]),
                               "started": not state.get("started", False)})
        self.memory.setdefault(path, {})["started"] = True
        return RUNNING


def tick(tree, blackboard=None, memory=None, action_results=None, now=None,
         semantics="corrected") -> dict:
    """Tick the tree once (upstream ``BehaviorTree.tick``)."""
    if semantics not in SEMANTICS:
        raise ValueError(f"semantics must be one of {SEMANTICS}")
    root, problems = parse(tree)
    if problems:
        raise ValueError("invalid behaviour tree: " + "; ".join(p["message"] for p in problems))
    for label, value in (("blackboard", blackboard), ("memory", memory),
                         ("action_results", action_results)):
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"{label} must be a dict")
    if now is not None:
        now = _float(now)
        if now is None:
            raise ValueError("now must be a finite number [s]")
    paths = {path for path, _ in walk(root)}
    memory = copy.deepcopy(memory) if memory else {}
    for path, state in memory.items():
        if path not in paths or not isinstance(state, dict):
            raise ValueError(f"memory entry {path!r} does not belong to this tree;"
                             " pass the memory returned by the previous tick of the same tree")
    run = _Tick(blackboard or {}, memory, action_results or {}, now, semantics == "upstream")
    status = run.tick(root, "root")
    return {
        "status": status,
        "memory": {path: state for path, state in memory.items() if state},
        "running_nodes": [{"path": e["path"], "name": e["name"], "type": e["type"]}
                          for e in run.trace if e["status"] == RUNNING],
        "requested_actions": run.requested,
        "messages": run.messages,
        "trace": run.trace,
    }
