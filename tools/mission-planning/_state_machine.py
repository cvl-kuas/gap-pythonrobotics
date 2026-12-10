"""Finite state machine, ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``MissionPlanning/StateMachine/state_machine.py``
- ``MissionPlanning/StateMachine/robot_behavior_case.py`` (the case study the
  tests replay)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Upstream's ``StateMachine`` object holds the current state and Python
callbacks. Here the machine is a plain *definition*::

    {"states": ["idle", {"name": "busy", "on_enter": "start_motor"}],
     "transitions": [{"source": "idle", "event": "go", "target": "busy",
                      "guard": "ready", "action": "log_start"}],
     "initial": "idle"}

and one call processes one event: it takes the current state in and hands
the new state back, together with the *names* of the callbacks upstream
would have run, in upstream's order (transition ``action``, then
``on_exit`` of the source, then ``on_enter`` of the target; a
self-transition only runs its ``action``).

Differences from upstream:

- Guards are blackboard conditions (see ``_conditions.py``) instead of
  callables; actions and enter/exit hooks are reported, not called. Upstream
  looks hooks up by naming convention (``on_enter_<state>`` on the model);
  here a state declares them explicitly.
- An event with no transition from the current state is a clean exit
  (``transitioned: False`` plus a ``reason``); upstream raises ``ValueError``
  (``strict=True`` restores that).
- Upstream keys its table by ``(source, event)``, so a second transition for
  the same pair silently replaces the first. By default the transitions of
  a pair are tried in definition order and the first whose guard passes
  fires; ``on_duplicate="upstream"`` keeps only the last one.
- Upstream bug: a guard given by name that the model does not define is
  dropped, so the transition always fires. By default a guard whose key is
  missing from the context blocks the transition;
  ``missing_guard="upstream"`` lets it pass.
- Problem messages number transitions by their position in the definition,
  also after an entry that was rejected; a transition rejected for its guard
  or action still counts for reachability.
- ``plantuml`` returns the diagram text (and the PlantUML server encoding of
  it) but never contacts the server or draws anything.
"""

from __future__ import annotations

import base64
import string
import zlib

from . import _conditions

ON_DUPLICATE = ("first_match", "upstream")
MISSING_GUARD = ("block", "upstream")


def _problem(kind: str, message: str, severity: str = "error") -> dict:
    return {"kind": kind, "severity": severity, "message": message}


def _parse_states(raw, problems: list) -> dict | None:
    """``{name: {"on_enter": str|None, "on_exit": str|None}}`` in declaration order."""
    if raw is None:
        return None
    items = []
    if isinstance(raw, dict):
        for name, spec in raw.items():
            items.append({"name": name, **spec} if isinstance(spec, dict) else
                         {"name": name} if spec is None else spec)
    elif isinstance(raw, list | tuple):
        items = [{"name": s} if isinstance(s, str) else s for s in raw]
    else:
        problems.append(_problem("malformed", "'states' must be a list or a dict"))
        return {}
    states: dict = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            problems.append(_problem("malformed", f"state {item!r} must be a name or a dict with a 'name'"))
            continue
        hooks = {}
        for hook in ("on_enter", "on_exit"):
            value = item.get(hook)
            if value is not None and (not isinstance(value, str) or not value):
                problems.append(_problem("malformed", f"state {item['name']!r}: '{hook}' must be an action name"))
                value = None
            hooks[hook] = value
        if item["name"] in states:
            problems.append(_problem("duplicate_state", f"state {item['name']!r} is declared twice"))
        states[item["name"]] = hooks
    return states


def analyse(definition) -> dict:
    """Normalise a definition and list everything that is wrong with it."""
    problems: list[dict] = []
    if not isinstance(definition, dict):
        raise ValueError("definition must be a dict with 'transitions' and 'initial'")
    declared = _parse_states(definition.get("states"), problems)
    states = dict(declared) if declared is not None else {}

    raw_transitions = definition.get("transitions")
    if not isinstance(raw_transitions, list | tuple):
        problems.append(_problem("malformed", "'transitions' must be a list"))
        raw_transitions = []
    transitions = []
    numbers: list[int] = []  # definition index of each kept transition, for messages
    edges: list[tuple] = []  # (source, target) of every well-formed entry, for reachability
    for i, raw in enumerate(raw_transitions):
        where = f"transition {i}"
        if not isinstance(raw, dict):
            problems.append(_problem("malformed", f"{where}: must be a dict"))
            continue
        bad = [k for k in ("source", "event", "target") if not isinstance(raw.get(k), str) or not raw[k]]
        if bad:
            problems.append(_problem("malformed", f"{where}: missing or non-string {', '.join(bad)}"))
            continue
        edges.append((raw["source"], raw["target"]))
        guard, action = raw.get("guard"), raw.get("action")
        if guard is not None:
            issues = _conditions.check(guard, f"{where} guard")
            if issues:
                problems += [_problem("bad_guard", m) for m in issues]
                continue
        if action is not None and (not isinstance(action, str) or not action):
            problems.append(_problem("malformed", f"{where}: 'action' must be an action name"))
            continue
        for end in ("source", "target"):
            if declared is None:
                states.setdefault(raw[end], {"on_enter": None, "on_exit": None})
            elif raw[end] not in states:
                problems.append(_problem(
                    "unknown_state", f"{where}: {end} {raw[end]!r} is not a declared state"))
        transitions.append({"source": raw["source"], "event": raw["event"],
                            "target": raw["target"], "guard": guard, "action": action})
        numbers.append(i)

    initial = definition.get("initial")
    if not isinstance(initial, str) or not initial:
        problems.append(_problem("unknown_state", "'initial' must name a state"))
        initial = None
    elif initial not in states:
        if declared is None and not transitions:
            states[initial] = {"on_enter": None, "on_exit": None}
        else:
            problems.append(_problem("unknown_state", f"initial state {initial!r} is not a state"))
            initial = None

    seen: dict = {}
    for i, t in zip(numbers, transitions, strict=True):
        pair = (t["source"], t["event"])
        if pair in seen:
            problems.append(_problem(
                "duplicate_transition",
                f"transitions {seen[pair]} and {i} both leave {t['source']!r} on {t['event']!r}"
                " (tried in order; upstream keeps only the last)", "warning"))
        else:
            seen[pair] = i

    reachable: list[str] = []
    if initial is not None:
        frontier = [initial]
        while frontier:
            state = frontier.pop(0)
            if state in reachable:
                continue
            reachable.append(state)
            # Entries rejected above (bad guard or action) still count as edges,
            # so one bad guard does not also report everything behind it.
            frontier += [target for source, target in edges
                         if source == state and target in states]
        for state in states:
            if state not in reachable:
                problems.append(_problem(
                    "unreachable_state", f"state {state!r} cannot be reached from {initial!r}",
                    "warning"))
    events: list[str] = []
    for t in transitions:
        if t["event"] not in events:
            events.append(t["event"])
    sources = {t["source"] for t in transitions}
    return {
        "states": states,
        "transitions": transitions,
        "initial": initial,
        "events": events,
        "reachable": reachable,
        "unreachable": [s for s in states if s not in reachable] if initial is not None else [],
        "terminal": [s for s in states if s not in sources],
        "problems": problems,
    }


def _checked(definition) -> dict:
    info = analyse(definition)
    errors = [p["message"] for p in info["problems"] if p["severity"] == "error"]
    if errors:
        raise ValueError("invalid state machine definition: " + "; ".join(errors))
    return info


def step(definition, state, event, context, on_duplicate="first_match",
         missing_guard="block", strict=False) -> dict:
    """Process one event (upstream ``StateMachine.process``)."""
    if on_duplicate not in ON_DUPLICATE:
        raise ValueError(f"on_duplicate must be one of {ON_DUPLICATE}")
    if missing_guard not in MISSING_GUARD:
        raise ValueError(f"missing_guard must be one of {MISSING_GUARD}")
    info = _checked(definition)
    states, transitions = info["states"], info["transitions"]
    if state is None:
        state = info["initial"]
    if state not in states:
        raise ValueError(f"current state {state!r} is not a state of the machine")
    if not isinstance(event, str) or not event:
        raise ValueError("event must be a non-empty string")
    if context is None:
        context = {}
    if not isinstance(context, dict):
        raise ValueError("context must be a dict")

    def result(new_state, transition, actions, reason):
        return {
            "state": new_state,
            "transitioned": transition is not None,
            "changed": new_state != state,
            "transition": dict(transition) if transition is not None else None,
            "actions": actions,
            "events": [e for e in info["events"]
                       if any(t["source"] == new_state and t["event"] == e for t in transitions)],
            "reason": reason,
        }

    if event not in info["events"]:
        if strict:
            raise ValueError(f"Invalid event: {event}")
        return result(state, None, [], f"unknown event {event!r}")
    candidates = [t for t in transitions if t["source"] == state and t["event"] == event]
    if not candidates:
        if strict:
            raise ValueError(f"invalid transition: <{state}> : [{event}]")
        return result(state, None, [], f"no transition from {state!r} on {event!r}")
    if on_duplicate == "upstream":
        candidates = candidates[-1:]

    failed = []
    for t in candidates:
        if t["guard"] is not None:
            try:
                passed = _conditions.evaluate(t["guard"], context)
            except _conditions.MissingKey as exc:
                passed = missing_guard == "upstream"
                if not passed:
                    failed.append(f"guard {_conditions.label(t['guard'])!r} blocked"
                                  f" ({exc.key!r} is not in the context)")
                    continue
            if not passed:
                failed.append(f"guard {_conditions.label(t['guard'])!r} failed")
                continue
        actions = []
        if t["action"] is not None:
            actions.append({"kind": "action", "name": t["action"]})
        if t["source"] != t["target"]:
            if states[t["source"]]["on_exit"] is not None:
                actions.append({"kind": "on_exit", "name": states[t["source"]]["on_exit"]})
            if states[t["target"]]["on_enter"] is not None:
                actions.append({"kind": "on_enter", "name": states[t["target"]]["on_enter"]})
        return result(t["target"], t, actions, "ok")
    return result(state, None, [], "; ".join(failed))


def deflate_and_encode(plantuml_text: str) -> str:
    """Upstream ``deflate_and_encode``: the PlantUML server text encoding."""
    plantuml_alphabet = string.digits + string.ascii_uppercase + string.ascii_lowercase + "-_"
    base64_alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
    table = bytes.maketrans(base64_alphabet.encode(), plantuml_alphabet.encode())
    compressed = zlib.compress(plantuml_text.encode("utf-8"))[2:-4]
    return base64.b64encode(compressed).translate(table).decode("utf-8")


def plantuml(definition, state=None) -> dict:
    """Upstream ``generate_plantuml`` without the network call and the plot."""
    info = _checked(definition)
    if state is None:
        state = info["initial"]
    if state not in info["states"]:
        raise ValueError(f"state {state!r} is not a state of the machine")
    lines = ["@startuml", "[*] --> " + state]
    for t in info["transitions"]:
        line = f"{t['source']} --> {t['target']} : {t['event']}"
        extras = []
        if t["guard"] is not None:
            extras.append(f"[{_conditions.label(t['guard'])}]")
        if t["action"] is not None:
            extras.append(f"/ {t['action']}")
        if extras:
            line += "\\n" + " ".join(extras)
        lines.append(line)
    lines.append("@enduml")
    text = "\n".join(lines)
    return {"plantuml": text, "encoded": deflate_and_encode(text)}
