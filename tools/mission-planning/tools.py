"""mission-planning tool bundle — state machine and behaviour tree from PythonRobotics.

Thin typed ``@tool`` wrappers; the logic lives in ``_state_machine.py`` and
``_behavior_tree.py`` (guards and conditions in ``_conditions.py``). Pure
Python standard library, CPU only.
"""

from __future__ import annotations

from typing import Any, TypedDict

from gap_core.tools import tool

from . import _behavior_tree, _state_machine

_TAGS = ("mission", "cpu")


class StateMachineStep(TypedDict):
    state: str  # state after the event (unchanged when nothing fired)
    transitioned: bool  # True iff a transition fired (also for a self-transition)
    changed: bool  # True iff state differs from the state before the event
    transition: dict[str, Any] | None  # the fired {source, event, target, guard, action}; None when nothing fired
    actions: list[dict[str, str]]  # callbacks to run, in order: {kind: "action" | "on_exit" | "on_enter", name}
    events: list[str]  # events that have a transition out of the new state
    reason: str  # "ok", or why nothing fired (unknown event, no transition, guard failed)


class StateMachineReport(TypedDict):
    valid: bool  # True iff no problem has severity "error" (state_machine_step would accept it)
    problems: list[dict[str, str]]  # {kind, severity: "error" | "warning", message}
    states: list[str]  # all states (declared, or collected from the transitions)
    events: list[str]  # all events, in order of first use
    initial: str | None  # the initial state; None when it is missing or unknown
    unreachable: list[str]  # states no chain of transitions reaches from the initial state
    terminal: list[str]  # states without outgoing transitions


class StateMachineDiagram(TypedDict):
    plantuml: str  # PlantUML state-diagram source (@startuml ... @enduml)
    encoded: str  # the source deflated and encoded for a PlantUML server URL (.../plantuml/img/<encoded>)


class BehaviorTreeTick(TypedDict):
    status: str  # root status of this tick: "success", "failure" or "running"
    memory: dict[str, dict[str, Any]]  # per-node state keyed by node path; pass it to the next tick
    running_nodes: list[dict[str, str]]  # {path, name, type} of every node that answered "running", root first
    requested_actions: list[dict[str, Any]]  # {path, name, action, params, started} the caller must run / keep running
    messages: list[dict[str, str]]  # {path, name, message} of the Echo nodes ticked
    trace: list[dict[str, Any]]  # {path, name, type, status[, note]} of every node ticked, in tick order


class BehaviorTreeReport(TypedDict):
    valid: bool  # True iff problems is empty (behavior_tree_tick would accept the tree)
    problems: list[dict[str, str]]  # {kind, path, message}
    tree: dict[str, Any] | None  # the tree as a normalised nested dict (also for XML input); None if unreadable
    node_count: int  # number of nodes
    depth: int  # number of levels (1 for a single leaf)
    actions: list[str]  # distinct action names the tree can request
    blackboard_keys: list[str]  # blackboard keys the Condition nodes read
    needs_clock: bool  # True iff the tree has Sleep/Timeout/Delay nodes, i.e. ticks need `now`
    outline: str  # indented text view: [control], (decorator), <leaf>; "" when invalid


@tool(name="mission-planning.state_machine_step",
      summary="Process one event in a data-defined finite state machine; returns the new state and the callbacks to run.",
      tags=_TAGS)
def state_machine_step(
    definition: dict[str, Any],
    event: str,
    state: str | None = None,
    context: dict[str, Any] | None = None,
    on_duplicate: str = "first_match",
    missing_guard: str = "block",
    strict: bool = False,
) -> StateMachineStep:
    """One event through a finite state machine (PythonRobotics ``StateMachine.process``).

    The guard of the matching transition is evaluated against ``context``;
    if it passes, the transition fires and ``actions`` lists what to run:
    the transition's ``action``, then ``on_exit`` of the source state, then
    ``on_enter`` of the target (a self-transition only has its ``action``).

    Args:
        definition: ``{"states": [...], "transitions": [...], "initial": name}``.
            A state is a name or ``{"name", "on_enter"?, "on_exit"?}`` (action
            names); ``states`` may be omitted, the states are then the ones
            the transitions mention. A transition is ``{"source", "event",
            "target", "guard"?, "action"?}``. A guard is a context key
            (``"battery_low"``, ``"!door_open"``), a comparison ``{"key":
            "battery", "op": "<", "value": 30}`` (ops ``== != < <= > >= in
            not_in truthy falsy exists``; ``"value_key"`` compares with
            another key) or ``{"all" | "any": [...]}`` / ``{"not": ...}``.
        event: Name of the event to process.
        state: Current state; ``None`` means the definition's ``initial``.
        context: Blackboard the guards read; ``None`` is ``{}``.
        on_duplicate: Several transitions for one ``(source, event)``:
            ``"first_match"`` tries them in definition order and fires the
            first whose guard passes; ``"upstream"`` keeps only the last one
            (PythonRobotics overwrites earlier ones).
        missing_guard: A guard key absent from ``context``: ``"block"`` does
            not fire the transition; ``"upstream"`` fires it (PythonRobotics
            ignores a guard it cannot resolve).
        strict: Raise ``ValueError`` for an event that has no transition from
            the current state, as PythonRobotics does, instead of returning
            ``transitioned: False``.
    """
    return _state_machine.step(definition, state, event, context, on_duplicate=on_duplicate,
                               missing_guard=missing_guard, strict=strict)


@tool(name="mission-planning.state_machine_validate",
      summary="Check a state machine definition: unknown states, unreachable states, duplicate transitions.",
      tags=_TAGS)
def state_machine_validate(definition: dict[str, Any]) -> StateMachineReport:
    """List the problems of a state machine definition without running it.

    Errors (``state_machine_step`` raises ``ValueError`` for these): malformed
    entries, transitions or ``initial`` naming an undeclared state, invalid
    guard expressions, a state declared twice. Warnings: states that cannot
    be reached from ``initial``, and several transitions for one
    ``(source, event)`` pair.

    Args:
        definition: As for ``mission-planning.state_machine_step``.
    """
    info = _state_machine.analyse(definition)
    return {
        "valid": not any(p["severity"] == "error" for p in info["problems"]),
        "problems": info["problems"],
        "states": list(info["states"]),
        "events": info["events"],
        "initial": info["initial"],
        "unreachable": info["unreachable"],
        "terminal": info["terminal"],
    }


@tool(name="mission-planning.state_machine_plantuml",
      summary="PlantUML state-diagram text of a state machine definition.",
      tags=_TAGS)
def state_machine_plantuml(
    definition: dict[str, Any],
    state: str | None = None,
) -> StateMachineDiagram:
    """PlantUML source of the machine (PythonRobotics ``generate_plantuml``).

    Only text is produced; no server is contacted and nothing is drawn.

    Args:
        definition: As for ``mission-planning.state_machine_step``.
        state: State the ``[*]`` start arrow points to; ``None`` means the
            definition's ``initial`` (PythonRobotics uses the current state).
    """
    return _state_machine.plantuml(definition, state)


@tool(name="mission-planning.behavior_tree_tick",
      summary="Tick a data-defined behaviour tree once; returns status, node memory and the actions to run.",
      tags=_TAGS)
def behavior_tree_tick(
    tree: dict[str, Any] | str,
    blackboard: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
    action_results: dict[str, str] | None = None,
    now: float | None = None,
    semantics: str = "corrected",
) -> BehaviorTreeTick:
    """One tick of a behaviour tree (PythonRobotics ``BehaviorTree.tick``).

    Call it in a loop, feeding ``memory`` back in, until ``status`` is no
    longer ``"running"``. Run the ``requested_actions`` between ticks and
    report how they ended in ``action_results``.

    Args:
        tree: Nested dict ``{"type", "name"?, "children"?: [...], ...}`` or
            PythonRobotics' XML (``<Sequence name="..."> ... </Sequence>``).
            Types: ``Sequence``, ``Selector``, ``WhileDoElse`` (children:
            condition, do[, else]); ``Inverter``, ``ForceSuccess``,
            ``ForceFailure``, ``Timeout`` and ``Delay`` (one child; the last
            two take ``sec`` [s]); leaves ``Sleep`` (``sec`` [s]), ``Echo``
            (``message``), ``Condition`` (``condition``: an expression as
            for state-machine guards) and ``Action`` (``action`` name,
            ``params`` dict). Any other XML tag is an ``Action`` named after
            the tag with its attributes as ``params``.
        blackboard: Values the ``Condition`` nodes read; ``None`` is ``{}``.
        memory: The ``memory`` returned by the previous tick of the same
            tree; ``None`` on the first tick.
        action_results: Outcome of actions by node path (or node name):
            ``"success"``, ``"failure"`` or ``"running"``. An ``Action``
            without a result is (re-)requested and answers ``"running"``.
        now: Current time [s] on any monotonic clock; required when the tree
            has ``Sleep``, ``Timeout`` or ``Delay`` nodes.
        semantics: ``"corrected"`` (default) or ``"upstream"``, which keeps
            PythonRobotics' defects: Inverter turns RUNNING into FAILURE, a
            RUNNING WhileDoElse condition raises ``ValueError``, and finished
            nodes are never rewound (child indices and timers persist).
    """
    return _behavior_tree.tick(tree, blackboard, memory, action_results, now, semantics)


@tool(name="mission-planning.behavior_tree_validate",
      summary="Check a behaviour tree (dict or XML) and return its normalised form, actions and outline.",
      tags=_TAGS)
def behavior_tree_validate(tree: dict[str, Any] | str) -> BehaviorTreeReport:
    """List the problems of a behaviour tree without ticking it.

    Reports unknown node types, wrong child counts (control nodes need
    children, decorators exactly one, ``WhileDoElse`` two or three, leaves
    none), missing ``sec`` / ``message`` / ``action``, invalid conditions and
    XML that does not parse. ``behavior_tree_tick`` raises ``ValueError`` for
    a tree with any problem.

    Args:
        tree: Nested dict or XML string, as for
            ``mission-planning.behavior_tree_tick``.
    """
    return _behavior_tree.describe(tree)
