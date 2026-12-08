---
name: mission-planning
description: Mission logic as data, ported from PythonRobotics — a finite
  state machine (events, guarded transitions, enter/exit/transition actions)
  and a behaviour tree (Sequence, Selector, WhileDoElse, Inverter, Timeout,
  Delay, ForceSuccess/ForceFailure, Sleep, Echo, Condition, Action; dict or
  XML). Each call is one stateless step that takes the current state or node
  memory and returns the next plus the actions to run. Use when a script or
  tool step must decide what a robot does next from events and a blackboard.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [mission, state-machine, behavior-tree, task-logic, cpu]}
gap:
  requires: {}
  tools:
    - mission-planning.state_machine_step: Process one event in a data-defined finite state machine; returns the new state and the callbacks to run.
    - mission-planning.state_machine_validate: Check a state machine definition for unknown states, unreachable states and duplicate transitions.
    - mission-planning.state_machine_plantuml: PlantUML state-diagram text of a state machine definition.
    - mission-planning.behavior_tree_tick: Tick a data-defined behaviour tree once; returns status, node memory and the actions to run.
    - mission-planning.behavior_tree_validate: Check a behaviour tree (dict or XML) and return its normalised form, actions and outline.
---

# mission-planning

The state machine and behaviour tree of
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`MissionPlanning/StateMachine`, `MissionPlanning/BehaviorTree`),
repackaged as stateless typed tools. Upstream's objects hold Python
callbacks and mutable state; here the machine or tree is JSON-like data,
guards and conditions are expressions over a blackboard dict, and callbacks
are *reported* to the caller instead of being called. Pure Python standard
library — no GPU, no weights, no environment variables.

```bash
uv sync --extra mission-planning
```

State machine — one event per call, the state goes in and comes back:

```python
machine = {
    "states": ["patrolling", {"name": "executing_task", "on_enter": "start_task"},
               "returning_to_base", "charging"],
    "transitions": [
        {"source": "patrolling", "event": "detect_task", "target": "executing_task"},
        {"source": "executing_task", "event": "task_complete", "target": "patrolling",
         "action": "reset_task"},
        {"source": "executing_task", "event": "low_battery", "target": "returning_to_base",
         "guard": {"key": "battery", "op": "<", "value": 30}},
        {"source": "returning_to_base", "event": "reach_base", "target": "charging"},
        {"source": "charging", "event": "charge_complete", "target": "patrolling"},
    ],
    "initial": "patrolling",
}
out = ctx.tool("mission-planning.state_machine_step", definition=machine,
               state=None, event="detect_task", context={"battery": 80})
# {"state": "executing_task", "transitioned": True, "changed": True,
#  "transition": {"source": "patrolling", "event": "detect_task", ...},
#  "actions": [{"kind": "on_enter", "name": "start_task"}],
#  "events": ["task_complete", "low_battery"], "reason": "ok"}
```

Behaviour tree — one tick per call, the node memory goes in and comes back:

```python
tree = {"type": "Sequence", "children": [
    {"type": "Condition", "condition": {"key": "battery", "op": ">", "value": 30}},
    {"type": "Action", "action": "move_to", "params": {"position": "A"}},
    {"type": "Timeout", "sec": 5.0, "child": {"type": "Action", "action": "inspect"}},
]}
out, results = {"memory": None}, {}
while True:
    out = ctx.tool("mission-planning.behavior_tree_tick", tree=tree,
                   blackboard={"battery": 80}, memory=out["memory"],
                   action_results=results, now=clock())
    if out["status"] != "running":
        break
    # out["requested_actions"]: [{"path": "root/1", "name": "move_to",
    #   "action": "move_to", "params": {"position": "A"}, "started": True}]
    results = {a["path"]: run_or_poll(a) for a in out["requested_actions"]}
```

`tree` may also be upstream's XML (`<Sequence><Echo message="hi"/>...`).

## When to use

- A script or tool step has to keep a mode (`patrolling`, `charging`, ...)
  across calls and react to events with guards: `state_machine_step`.
- Reactive, prioritised behaviour with fallbacks and timeouts: `behavior_tree_tick` in a loop, running the
  `requested_actions` in between.
- Checking mission logic before it runs: `state_machine_validate` and
  `behavior_tree_validate`; `state_machine_plantuml` for a diagram to
  review.

## When NOT to use

- **Sequencing robot tasks in GaP.** The GaP workflow graph is the place for
  that: its nodes, edges and conditions already are the task-level state
  machine, with tracing and recovery. These tools are for mission logic
  computed *inside* a script/tool step (for example a simulated agent, a
  mode switch that outlives one graph run, or evaluating a tree a user
  supplied as data). Do not rebuild the workflow as a state machine here.
- Executing anything: the tools never call robot code. They return action
  names; the caller runs them.
- Motion or path planning — use the planning bundles (`grid-planning`,
  `sampling-planning`, ...).
- Hierarchical/parallel state charts, or behaviour-tree Parallel, Retry and
  Repeat nodes: upstream has none, so neither has this port.

## Gotchas

- **Stateless.** `state_machine_step` does not remember the state and
  `behavior_tree_tick` does not remember node memory: store `state` /
  `memory` from the result and pass them back. `state=None` is the initial
  state, `memory=None` a fresh tree. Memory is keyed by node path
  (`"root/1/0"`), so it only fits the tree that produced it; anything else
  raises `ValueError`.
- **Callback order is upstream's:** transition `action`, then `on_exit` of
  the source, then `on_enter` of the target. A self-transition
  (`source == target`) reports only its `action`; `transitioned` is `True`
  but `changed` is `False`. Entering the initial state reports nothing.
- **No transition is a clean exit**, not an error: `transitioned: False`
  with a `reason` (unknown event, no transition from this state, guard
  failed). `strict=True` raises `ValueError` as upstream does. Malformed
  definitions, unknown current states and bad option values always raise.
- **Guards.** A guard whose key is missing from `context` blocks the
  transition (upstream lets a guard it cannot resolve pass:
  `missing_guard="upstream"`). Several transitions for one
  `(source, event)` are tried in order, first passing guard wins (upstream
  silently keeps only the last: `on_duplicate="upstream"`);
  `state_machine_validate` reports them as a warning.
- **Control nodes tick one child per tick** (upstream's rule): a `Sequence`
  answers `running` when a child succeeds and needs one extra tick after
  the last child to answer `success`; `Selector` likewise. `WhileDoElse`
  answers `running` for as long as its condition holds, whatever the "do"
  child returns, and finishes through the "else" child (or with `success`
  when there is none).
- **`semantics="upstream"` keeps upstream's defects**: `Inverter` turns
  `running` into `failure`; a `running` `WhileDoElse` condition raises
  `ValueError`; and nothing is rewound when a node finishes, so a completed
  `Sequence` answers `success` forever without ticking and an expired
  `Timeout` fails forever. The default clears a node's subtree memory when
  it finishes, so trees can be re-ticked — including the root: stop ticking
  when `status` is not `running`, or the mission starts again.
- **Actions.** An `Action` answers `running` and appears in
  `requested_actions` (with `started: True` the first time) until
  `action_results` holds `"success"` or `"failure"` for its path or name.
  Results are not remembered and not consumed: pass only fresh results, or
  a stale `"success"` completes the action again when the tree comes back
  to it. Results by *name* apply to every node of that name; use paths
  when names repeat.
- **Time.** `Sleep`, `Timeout` and `Delay` compare `now` with the time of
  their first tick (strictly greater than `sec`); without `now` they raise
  `ValueError`. A `Timeout` does not interrupt a call — it only fails when
  ticked after the deadline.
- A `Condition` whose key is missing from the blackboard is `failure`, with
  a `note` in its `trace` entry. XML `Condition` values are parsed as JSON
  when possible (`value="30"` is the number 30).
- `Echo` prints nothing; its text is in `messages`.
