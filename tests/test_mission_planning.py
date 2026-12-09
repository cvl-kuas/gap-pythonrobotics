"""Unit tests for the mission-planning tool bundle (CPU-only).

Every ``UPSTREAM_*`` constant was measured by running the original
PythonRobotics code (``MissionPlanning/StateMachine``,
``MissionPlanning/BehaviorTree``): the state machine with a model that logs
its callbacks, the behaviour tree with ``time.time`` replaced by a fake
clock and every node's ``tick`` wrapped to log ``(path, name, status)``.
"""

import copy
import hashlib
import json

import pytest

ALL_TOOLS = [
    "mission-planning.state_machine_step",
    "mission-planning.state_machine_validate",
    "mission-planning.state_machine_plantuml",
    "mission-planning.behavior_tree_tick",
    "mission-planning.behavior_tree_validate",
]


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    first = "definition" if "state_machine" in name else "tree"
    assert first in desc.schema.inputs
    assert desc.schema.outputs


# ------------------------------------------------------- state machine ----

def _robot_machine(battery_full_action=True):
    """The transition table of upstream's robot_behavior_case.py ``Robot``.

    Every state gets explicit enter/exit hooks (upstream finds them by the
    ``on_enter_<state>`` naming convention on its model).
    """
    states = ["patrolling", "executing_task", "returning_to_base", "charging"]
    charge = {"source": "charging", "event": "charge_complete", "target": "patrolling"}
    if battery_full_action:
        charge["action"] = "battery_full"
    return {
        "states": [{"name": s, "on_enter": f"on_enter:{s}", "on_exit": f"on_exit:{s}"}
                   for s in states],
        "transitions": [
            {"source": "patrolling", "event": "detect_task", "target": "executing_task"},
            {"source": "executing_task", "event": "task_complete", "target": "patrolling",
             "action": "reset_task"},
            {"source": "executing_task", "event": "low_battery", "target": "returning_to_base",
             "guard": {"name": "is_battery_low", "key": "battery", "op": "<", "value": 30}},
            {"source": "returning_to_base", "event": "reach_base", "target": "charging"},
            charge,
        ],
        "initial": "patrolling",
    }


#: (event, battery, state after, callbacks in call order, ValueError text) —
#: upstream StateMachine with the Robot table and a model that defines every
#: guard, action and enter/exit hook, driven through this event sequence.
UPSTREAM_SM_STEPS = [
    ("detect_task", 100, "executing_task",
     ["on_exit:patrolling", "on_enter:executing_task"], None),
    ("low_battery", 100, "executing_task", [], None),  # guard is_battery_low fails
    ("task_complete", 100, "patrolling",
     ["action:reset_task", "on_exit:executing_task", "on_enter:patrolling"], None),
    ("detect_task", 100, "executing_task",
     ["on_exit:patrolling", "on_enter:executing_task"], None),
    ("low_battery", 20, "returning_to_base",
     ["on_exit:executing_task", "on_enter:returning_to_base"], None),
    ("reach_base", 20, "charging", ["on_exit:returning_to_base", "on_enter:charging"], None),
    ("task_complete", 20, "charging", [],
     "|robot_sm| invalid transition: <charging> : [task_complete]"),
    ("bogus", 20, "charging", [], "Invalid event: bogus"),
    ("charge_complete", 100, "patrolling",
     ["action:battery_full", "on_exit:charging", "on_enter:patrolling"], None),
    ("charge_complete", 100, "patrolling", [],
     "|robot_sm| invalid transition: <patrolling> : [charge_complete]"),
]

#: Upstream ``Robot().machine.process("detect_task")``: its enter hooks fire
#: the follow-up events themselves. (state, event) of every transition, in
#: order, and the final state / battery.
UPSTREAM_SM_CASCADE = [
    ("patrolling", "detect_task"), ("executing_task", "low_battery"),
    ("returning_to_base", "reach_base"), ("charging", "charge_complete"),
]
UPSTREAM_SM_CASCADE_ENTERED = ["executing_task", "returning_to_base", "charging", "patrolling"]
UPSTREAM_SM_CASCADE_FINAL = ("patrolling", 100)

#: ``generate_plantuml()`` of upstream's Robot (whose model has no
#: ``battery_full`` method, so that action is dropped) ...
UPSTREAM_PLANTUML = (
    "@startuml\n[*] --> patrolling\npatrolling --> executing_task : detect_task\n"
    "executing_task --> patrolling : task_complete\\n/ reset_task\n"
    "executing_task --> returning_to_base : low_battery\\n[is_battery_low]\n"
    "returning_to_base --> charging : reach_base\n"
    "charging --> patrolling : charge_complete\n@enduml")
#: ... and of the logging model, which defines it.
UPSTREAM_PLANTUML_WITH_ACTION = UPSTREAM_PLANTUML.replace(
    "charge_complete\n", "charge_complete\\n/ battery_full\n")
#: ``deflate_and_encode(UPSTREAM_PLANTUML)``.
UPSTREAM_PLANTUML_ENCODED = (
    "TP312i8m44Jl-nKv2yMx1-b_j2MiwT8MqwHiDgX_xpPYHOktdNcPOKYT15doxA4vTAQgpcP1uUZz50Rud8NGdLmM"
    "LLOmNSt9z2Jaf2ZuWTzD-dPrhOlpuZNKXgDXIlG_ooIPGx6YlM0YhV3nfgS8yQCDpPJUmYheO9zOUzo8FBmMCA4R"
    "2u7DtSqiXBQXK5FezNUU")


def _step(reg, definition, event, state=None, **kwargs):
    return reg.invoke("mission-planning.state_machine_step", None, definition=definition,
                      event=event, state=state, **kwargs)


def test_state_machine_matches_upstream_event_sequence(tool_registry):
    machine = _robot_machine()
    state = None
    for event, battery, want_state, want_calls, error in UPSTREAM_SM_STEPS:
        out = _step(tool_registry, machine, event, state, context={"battery": battery})
        # Upstream logs the guard call too; the port evaluates it internally.
        calls = [a["name"] if a["kind"] != "action" else "action:" + a["name"]
                 for a in out["actions"]]
        assert out["state"] == want_state
        assert calls == want_calls
        assert out["transitioned"] == bool(want_calls)
        assert (out["reason"] == "ok") == bool(want_calls)
        if error is not None:  # upstream raises; strict=True does too, with its message
            previous = state if state is not None else "patrolling"
            with pytest.raises(ValueError) as exc:
                _step(tool_registry, machine, event, previous, context={"battery": battery},
                      strict=True)
            assert str(exc.value) in error
        state = out["state"]


def test_state_machine_replays_upstream_robot_cascade(tool_registry):
    """Re-create upstream's Robot: its enter hooks raise the next event."""
    machine = _robot_machine(battery_full_action=False)
    robot = {"battery": 100, "task_progress": 0}
    state, pending, fired, entered = None, ["detect_task"], [], []
    while pending:
        event = pending.pop(0)
        before = state or machine["initial"]
        out = _step(tool_registry, machine, event, state, context=robot)
        state = out["state"]
        if out["transitioned"]:
            fired.append((before, event))
        for action in out["actions"]:
            if action["kind"] != "on_enter":
                continue
            entered.append(state)
            if state == "executing_task":
                while True:
                    robot["task_progress"] += 10
                    robot["battery"] -= 25
                    if robot["task_progress"] >= 100:
                        pending.append("task_complete")
                        break
                    if robot["battery"] < 30:
                        pending.append("low_battery")
                        break
            elif state == "returning_to_base":
                pending.append("reach_base")
            elif state == "charging":
                robot["battery"] = 100
                pending.append("charge_complete")
    assert fired == UPSTREAM_SM_CASCADE
    assert entered == UPSTREAM_SM_CASCADE_ENTERED
    assert (state, robot["battery"]) == UPSTREAM_SM_CASCADE_FINAL


def test_state_machine_plantuml_matches_upstream(tool_registry):
    out = tool_registry.invoke("mission-planning.state_machine_plantuml", None,
                               definition=_robot_machine(battery_full_action=False))
    assert out["plantuml"] == UPSTREAM_PLANTUML
    assert out["encoded"] == UPSTREAM_PLANTUML_ENCODED
    out = tool_registry.invoke("mission-planning.state_machine_plantuml", None,
                               definition=_robot_machine())
    assert out["plantuml"] == UPSTREAM_PLANTUML_WITH_ACTION
    out = tool_registry.invoke("mission-planning.state_machine_plantuml", None,
                               definition=_robot_machine(), state="charging")
    assert out["plantuml"].splitlines()[1] == "[*] --> charging"


def test_state_machine_self_transition_and_available_events(tool_registry):
    machine = {"transitions": [
        {"source": "a", "event": "e", "target": "a", "action": "reset_task"},
        {"source": "a", "event": "go", "target": "b"},
    ], "initial": "a"}
    # Measured upstream: a self-transition runs its action and nothing else.
    out = _step(tool_registry, machine, "e")
    assert out["state"] == "a" and out["transitioned"] and not out["changed"]
    assert out["actions"] == [{"kind": "action", "name": "reset_task"}]
    assert out["events"] == ["e", "go"]
    out = _step(tool_registry, machine, "go")
    assert out["state"] == "b" and out["changed"] and out["events"] == []
    assert out["transition"] == {"source": "a", "event": "go", "target": "b",
                                 "guard": None, "action": None}


def test_state_machine_upstream_quirks_are_selectable(tool_registry):
    machine = {"transitions": [
        {"source": "a", "event": "go", "target": "b", "guard": "no_such_guard"},
        {"source": "b", "event": "dup", "target": "a", "guard": "want_a"},
        {"source": "b", "event": "dup", "target": "c"},
    ], "initial": "a"}
    # Upstream (measured): an unresolvable guard is ignored -> state "b" ...
    assert _step(tool_registry, machine, "go", missing_guard="upstream")["state"] == "b"
    # ... the port blocks the transition unless told otherwise.
    out = _step(tool_registry, machine, "go")
    assert out["state"] == "a" and not out["transitioned"]
    assert "no_such_guard" in out["reason"]
    # Upstream (measured): the later of two (state, event) transitions wins -> "c".
    for context in ({"want_a": True}, {"want_a": False}):
        out = _step(tool_registry, machine, "dup", "b", context=context, on_duplicate="upstream")
        assert out["state"] == "c"
    # Default: definition order, first passing guard.
    assert _step(tool_registry, machine, "dup", "b", context={"want_a": True})["state"] == "a"
    assert _step(tool_registry, machine, "dup", "b", context={"want_a": False})["state"] == "c"


@pytest.mark.parametrize("guard, context, passes", [
    ("ready", {"ready": 1}, True),
    ("!ready", {"ready": 1}, False),
    ("robot.ok", {"robot": {"ok": True}}, True),
    ({"key": "n", "op": ">=", "value": 3}, {"n": 3}, True),
    ({"key": "n", "op": "in", "value": [1, 2]}, {"n": 3}, False),
    ({"key": "n", "op": "<", "value_key": "limit"}, {"n": 3, "limit": 4}, True),
    ({"key": "n", "op": "exists"}, {}, False),
    ({"all": ["a", {"not": "b"}]}, {"a": True, "b": False}, True),
    ({"any": ["a", "b"]}, {"a": False, "b": False}, False),
    (True, {}, True),
])
def test_state_machine_guard_expressions(tool_registry, guard, context, passes):
    machine = {"transitions": [{"source": "a", "event": "e", "target": "b", "guard": guard}],
               "initial": "a"}
    out = _step(tool_registry, machine, "e", context=context)
    assert out["transitioned"] is passes
    assert out["state"] == ("b" if passes else "a")
    assert ("failed" in out["reason"]) is (not passes)


def test_validate_numbers_and_reachability_survive_a_bad_guard(tool_registry):
    # Regression (found in gap-mobile's 3D port): a transition rejected for its
    # guard was dropped before the duplicate check (later transitions were
    # renumbered) and before the reachability search (everything behind it
    # was reported unreachable).
    d = {"initial": "a", "states": ["a", "b", "c"], "transitions": [
        {"source": "a", "event": "go", "target": "b",
         "guard": {"key": "battery", "op": ">="}},           # 0: no threshold
        {"source": "b", "event": "go", "target": "c"},       # 1
        {"source": "b", "event": "go", "target": "a"}]}      # 2: duplicate of 1
    out = tool_registry.invoke("mission-planning.state_machine_validate", None, definition=d)
    assert not out["valid"]
    msgs = [p["message"] for p in out["problems"]]
    assert any(m.startswith("transition 0 guard") for m in msgs), msgs
    assert any(m.startswith("transitions 1 and 2 ") for m in msgs), msgs
    assert out["unreachable"] == []
    assert not any(p["kind"] == "unreachable_state" for p in out["problems"])


def test_state_machine_validate_reports_problems(tool_registry):
    def validate(definition):
        return tool_registry.invoke("mission-planning.state_machine_validate", None,
                                    definition=definition)

    good = validate(_robot_machine())
    assert good["valid"] and good["problems"] == []
    assert good["states"] == ["patrolling", "executing_task", "returning_to_base", "charging"]
    assert good["events"] == ["detect_task", "task_complete", "low_battery", "reach_base",
                              "charge_complete"]
    assert good["unreachable"] == [] and good["terminal"] == []

    bad = validate({
        "states": ["a", "b", "island", "sink"],
        "transitions": [
            {"source": "a", "event": "e", "target": "b"},
            {"source": "a", "event": "e", "target": "sink"},
            {"source": "b", "event": "x", "target": "nowhere"},
            {"source": "island", "event": "x", "target": "a"},
            {"source": "b", "event": "y", "target": "a", "guard": {"key": "k", "op": "~"}},
            {"source": "b", "target": "a"},
        ],
        "initial": "a",
    })
    kinds = [p["kind"] for p in bad["problems"]]
    assert not bad["valid"]
    assert kinds.count("unknown_state") == 1 and "nowhere" in bad["problems"][kinds.index(
        "unknown_state")]["message"]
    assert "bad_guard" in kinds and "malformed" in kinds
    assert kinds.count("duplicate_transition") == 1
    assert bad["unreachable"] == ["island"] and kinds.count("unreachable_state") == 1
    assert bad["terminal"] == ["sink"]
    severities = {p["kind"]: p["severity"] for p in bad["problems"]}
    assert severities["duplicate_transition"] == severities["unreachable_state"] == "warning"
    assert severities["unknown_state"] == "error"

    # Warnings alone leave the machine usable.
    warned = validate({"states": ["a", "b"], "transitions": [], "initial": "a"})
    assert warned["valid"] and warned["unreachable"] == ["b"]
    assert not validate({"transitions": [], "initial": None})["valid"]


def test_state_machine_invalid_arguments_raise(tool_registry):
    machine = _robot_machine()
    with pytest.raises(ValueError, match="not a state"):
        _step(tool_registry, machine, "detect_task", "flying")
    with pytest.raises(ValueError, match="on_duplicate"):
        _step(tool_registry, machine, "detect_task", on_duplicate="last")
    with pytest.raises(ValueError, match="missing_guard"):
        _step(tool_registry, machine, "detect_task", missing_guard="ignore")
    with pytest.raises(ValueError, match="event"):
        _step(tool_registry, machine, "")
    with pytest.raises(ValueError, match="invalid state machine"):
        _step(tool_registry, {"states": ["a"], "initial": "a", "transitions": [
            {"source": "a", "event": "e", "target": "missing"}]}, "e")
    with pytest.raises(ValueError, match="cannot compare"):
        _step(tool_registry, {"initial": "a", "transitions": [
            {"source": "a", "event": "e", "target": "b",
             "guard": {"key": "n", "op": "<", "value": 3}}]}, "e", context={"n": "many"})
    with pytest.raises(ValueError, match="not a state"):
        tool_registry.invoke("mission-planning.state_machine_plantuml", None,
                             definition=machine, state="flying")


def test_state_machine_does_not_mutate_inputs(tool_registry):
    machine, context = _robot_machine(), {"battery": 10}
    machine_before, context_before = copy.deepcopy(machine), copy.deepcopy(context)
    out = _step(tool_registry, machine, "low_battery", "executing_task", context=context)
    assert out["state"] == "returning_to_base"
    out["transition"]["target"] = "elsewhere"
    tool_registry.invoke("mission-planning.state_machine_validate", None, definition=machine)
    assert machine == machine_before and context == context_before


# ------------------------------------------------------- behaviour tree ----

#: Upstream's MissionPlanning/BehaviorTree/robot_behavior_tree.xml.
ROBOT_XML = """
<Selector name="Robot Main Controller">
    <!-- Charge battery when power is low -->
    <Sequence name="Battery Management">
        <Inverter name="Low Battery Detection">
            <CheckBattery name="Check Battery" threshold="30" />
        </Inverter>
        <Echo name="Low Battery Warning" message="Battery level low! Charging needed" />
        <ChargeBattery name="Charge Battery" charge_rate="20" />
    </Sequence>
    <!-- Main task sequence -->
    <Sequence name="Patrol Task">
        <Echo name="Start Task" message="Starting patrol task" />
        <!-- Move to position A -->
        <Sequence name="Move to Position A">
            <MoveToPosition name="Move to A" position="A" move_duration="2" />
            <!-- Handle obstacles -->
            <Selector name="Obstacle Handling A">
                <Sequence name="Obstacle Present">
                    <DetectObstacle name="Detect Obstacle" obstacle_probability="0.3" />
                    <AvoidObstacle name="Avoid Obstacle" avoid_duration="1.5" />
                </Sequence>
                <Echo name="No Obstacle" message="Path clear" />
            </Selector>
            <PerformTask name="Position A Task" task_name="Check Device Status" task_duration="2" />
        </Sequence>
        <!-- Move to position B -->
        <Sequence name="Move to Position B">
            <Delay name="Short Wait" sec="1">
                <Echo name="Prepare Movement" message="Preparing to move to next position" />
            </Delay>
            <MoveToPosition name="Move to B" position="B" move_duration="3" />
            <!-- Handle obstacles with timeout -->
            <Timeout name="Limited Time Obstacle Handling" sec="2">
                <Sequence name="Obstacle Present">
                    <DetectObstacle name="Detect Obstacle" obstacle_probability="0.4" />
                    <AvoidObstacle name="Avoid Obstacle" avoid_duration="1.8" />
                </Sequence>
            </Timeout>
            <PerformTask name="Position B Task" task_name="Data Collection" task_duration="2.5" />
        </Sequence>
        <!-- Move to position C -->
        <WhileDoElse name="Conditional Move to C">
            <CheckBattery name="Check Sufficient Battery" threshold="50" />
            <Sequence name="Perform Position C Task">
                <MoveToPosition name="Move to C" position="C" move_duration="2.5" />
                <ForceSuccess name="Ensure Completion">
                    <PerformTask name="Position C Task" task_name="Environment Monitoring"
                        task_duration="2" />
                </ForceSuccess>
            </Sequence>
            <Echo name="Skip Position C" message="Insufficient power, skipping position C task" />
        </WhileDoElse>
        <Echo name="Complete Patrol" message="Patrol task completed, returning to charging station" />
        <MoveToPosition name="Return to Charging Station" position="Charging Station"
            move_duration="4" />
    </Sequence>
</Selector> """

#: ``BehaviorTree.to_text`` of the tree upstream builds from that file.
UPSTREAM_BT_OUTLINE = (
    "[Robot Main Controller]\n    [Battery Management]\n        (Low Battery Detection)\n"
    "            <Check Battery>\n        <Low Battery Warning>\n        <Charge Battery>\n"
    "    [Patrol Task]\n        <Start Task>\n        [Move to Position A]\n"
    "            <Move to A>\n            [Obstacle Handling A]\n"
    "                [Obstacle Present]\n                    <Detect Obstacle>\n"
    "                    <Avoid Obstacle>\n                <No Obstacle>\n"
    "            <Position A Task>\n        [Move to Position B]\n            (Short Wait)\n"
    "                <Prepare Movement>\n            <Move to B>\n"
    "            (Limited Time Obstacle Handling)\n                [Obstacle Present]\n"
    "                    <Detect Obstacle>\n                    <Avoid Obstacle>\n"
    "            <Position B Task>\n        [Conditional Move to C]\n"
    "            <Check Sufficient Battery>\n            [Perform Position C Task]\n"
    "                <Move to C>\n                (Ensure Completion)\n"
    "                    <Position C Task>\n            <Skip Position C>\n"
    "        <Complete Patrol>\n        <Return to Charging Station>\n")

# Upstream's robot_behavior_case.py ticked with a fake clock (tick k at
# t = 100 + 0.1 k s) after ``random.seed(seed)``. Run-length encoded: (number
# of consecutive ticks, statuses returned by upstream's custom nodes that
# tick {path: status}, root status, path and status of the last node ticked).
# The sha256 is over the full per-tick trace [[root status, [[path, name,
# status], ...]], ...] as compact JSON.

#: seed 3: no obstacle at A, obstacle avoided at B in time, C skipped -> SUCCESS.
UPSTREAM_BT_CASE_SUCCESS = [
    (1, {"root/0/0/0": "success"}, "running", "root/0/0/0", "success"),
    (1, {}, "running", "root/1/0", "success"),
    (20, {"root/1/1/0": "running"}, "running", "root/1/1/0", "running"),
    (1, {"root/1/1/0": "success"}, "running", "root/1/1/0", "success"),
    (1, {"root/1/1/1/0/0": "failure"}, "running", "root/1/1/1/0/0", "failure"),
    (1, {}, "running", "root/1/1/1/1", "success"),
    (20, {"root/1/1/2": "running"}, "running", "root/1/1/2", "running"),
    (1, {"root/1/1/2": "success"}, "running", "root/1/1/2", "success"),
    (1, {}, "running", "root/1/1", "success"),
    (11, {}, "running", "root/1/2/0", "running"),
    (1, {}, "running", "root/1/2/0/0", "success"),
    (30, {"root/1/2/1": "running"}, "running", "root/1/2/1", "running"),
    (1, {"root/1/2/1": "success"}, "running", "root/1/2/1", "success"),
    (1, {"root/1/2/2/0/0": "success"}, "running", "root/1/2/2/0/0", "success"),
    (18, {"root/1/2/2/0/1": "running"}, "running", "root/1/2/2/0/1", "running"),
    (1, {"root/1/2/2/0/1": "success"}, "running", "root/1/2/2/0/1", "success"),
    (1, {}, "running", "root/1/2/2/0", "success"),
    (25, {"root/1/2/3": "running"}, "running", "root/1/2/3", "running"),
    (1, {"root/1/2/3": "success"}, "running", "root/1/2/3", "success"),
    (1, {}, "running", "root/1/2", "success"),
    (13, {"root/1/3/0": "success", "root/1/3/1/0": "running"}, "running", "root/1/3/1/0",
     "running"),
    (1, {"root/1/3/0": "failure"}, "running", "root/1/3/2", "success"),
    (1, {}, "running", "root/1/4", "success"),
    (40, {"root/1/5": "running"}, "running", "root/1/5", "running"),
    (1, {"root/1/5": "success"}, "running", "root/1/5", "success"),
    (1, {}, "success", "root/1", "success"),
]
UPSTREAM_BT_CASE_SUCCESS_SHA256 = (
    "53352a771d62a4ecd7de9a315ff292ce88c3979ac0495f7f3438b3cbddeaf5d5")

#: seed 2: obstacle avoided at A; at B the avoidance outlasts the 2 s Timeout -> FAILURE.
UPSTREAM_BT_CASE_FAILURE = [
    (1, {"root/0/0/0": "success"}, "running", "root/0/0/0", "success"),
    (1, {}, "running", "root/1/0", "success"),
    (20, {"root/1/1/0": "running"}, "running", "root/1/1/0", "running"),
    (1, {"root/1/1/0": "success"}, "running", "root/1/1/0", "success"),
    (1, {"root/1/1/1/0/0": "success"}, "running", "root/1/1/1/0/0", "success"),
    (15, {"root/1/1/1/0/1": "running"}, "running", "root/1/1/1/0/1", "running"),
    (1, {"root/1/1/1/0/1": "success"}, "running", "root/1/1/1/0/1", "success"),
    (1, {}, "running", "root/1/1/1/0", "success"),
    (20, {"root/1/1/2": "running"}, "running", "root/1/1/2", "running"),
    (1, {"root/1/1/2": "success"}, "running", "root/1/1/2", "success"),
    (1, {}, "running", "root/1/1", "success"),
    (11, {}, "running", "root/1/2/0", "running"),
    (1, {}, "running", "root/1/2/0/0", "success"),
    (30, {"root/1/2/1": "running"}, "running", "root/1/2/1", "running"),
    (1, {"root/1/2/1": "success"}, "running", "root/1/2/1", "success"),
    (1, {"root/1/2/2/0/0": "success"}, "running", "root/1/2/2/0/0", "success"),
    (19, {"root/1/2/2/0/1": "running"}, "running", "root/1/2/2/0/1", "running"),
    (1, {"root/1/2/2/0/1": "success"}, "running", "root/1/2/2/0/1", "success"),
    (1, {}, "running", "root/1/2/2", "failure"),
    (1, {}, "failure", "root", "failure"),
]
UPSTREAM_BT_CASE_FAILURE_SHA256 = (
    "568d248b1d80747eb62e540ec6b9d4cd1151c246cdc1bacf0328efe5077e67b0")

# Small trees built with upstream's BehaviorTreeFactory (``Scripted`` is a
# custom ActionNode returning the scripted statuses). One entry per tick:
# (clock, statuses the Scripted nodes returned, root status or the
# ValueError upstream raised, paths ticked in order).
INVERTER_XML = '<Inverter><Scripted script="running,running,success,failure"/></Inverter>'
UPSTREAM_INVERTER = [
    (0, {"root/0": "running"}, "failure", ["root", "root/0"]),
    (1, {"root/0": "running"}, "failure", ["root", "root/0"]),
    (2, {"root/0": "success"}, "failure", ["root", "root/0"]),
    (3, {"root/0": "failure"}, "success", ["root", "root/0"]),
]
#: ``xml_string`` of upstream's behavior_tree.py ``main()``.
DEMO_XML = """
    <Sequence name="Sequence">
        <Echo name="Echo0" message="Hello, World0!" />
        <Delay name="Delay" sec="1.5">
            <Echo name="Echo1" message="Hello, World1!" />
        </Delay>
        <Echo name="Echo2" message="Hello, World2!" />
    </Sequence>
   """
UPSTREAM_DEMO = [
    (0.0, {}, "running", ["root", "root/0"]),
    (0.5, {}, "running", ["root", "root/1"]),
    (1.0, {}, "running", ["root", "root/1"]),
    (1.5, {}, "running", ["root", "root/1"]),
    (2.0, {}, "running", ["root", "root/1"]),
    (2.5, {}, "running", ["root", "root/1", "root/1/0"]),
    (3.0, {}, "running", ["root", "root/2"]),
    (3.5, {}, "success", ["root"]),
    (4.0, {}, "success", ["root"]),
]
RESUME_XML = ('<Sequence><Scripted name="A" script="success"/>'
              '<Scripted name="B" script="failure,success"/></Sequence>')
UPSTREAM_RESUME = [
    (0, {"root/0": "success"}, "running", ["root", "root/0"]),
    (1, {"root/1": "failure"}, "failure", ["root", "root/1"]),
    (2, {"root/1": "success"}, "running", ["root", "root/1"]),
    (3, {}, "success", ["root"]),
    (4, {}, "success", ["root"]),
]
TIMEOUT_XML = '<Timeout sec="1"><Scripted script="running"/></Timeout>'
UPSTREAM_TIMEOUT = [
    (0.0, {"root/0": "running"}, "running", ["root", "root/0"]),
    (0.6, {"root/0": "running"}, "running", ["root", "root/0"]),
    (1.2, {}, "failure", ["root"]),
    (1.8, {}, "failure", ["root"]),
    (2.4, {}, "failure", ["root"]),
]
WHILE_RUNNING_XML = ('<WhileDoElse><Scripted name="C" script="running"/>'
                     '<Echo message="do"/></WhileDoElse>')
UPSTREAM_WHILE_RUNNING = [
    (0, {"root/0": "running"}, "ValueError: Unknown status", ["root", "root/0"]),
]
WHILE_XML = ('<WhileDoElse><Scripted name="C" script="success,success,failure"/>'
             '<Scripted name="D" script="running,success"/></WhileDoElse>')
UPSTREAM_WHILE = [
    (0, {"root/0": "success", "root/1": "running"}, "running", ["root", "root/0", "root/1"]),
    (1, {"root/0": "success", "root/1": "success"}, "running", ["root", "root/0", "root/1"]),
    (2, {"root/0": "failure"}, "success", ["root", "root/0"]),
]
FORCE_XML = ('<Selector><ForceFailure><Echo message="x"/></ForceFailure>'
             '<ForceSuccess><Scripted script="running,failure"/></ForceSuccess></Selector>')
UPSTREAM_FORCE = [
    (0, {}, "running", ["root", "root/0", "root/0/0"]),
    (1, {"root/1/0": "running"}, "running", ["root", "root/1", "root/1/0"]),
    (2, {"root/1/0": "failure"}, "success", ["root", "root/1", "root/1/0"]),
    (3, {"root/1/0": "failure"}, "success", ["root", "root/1", "root/1/0"]),
]
SLEEP_XML = '<Sleep sec="1.0"/>'
UPSTREAM_SLEEP = [
    (0.0, {}, "running", ["root"]),
    (0.5, {}, "running", ["root"]),
    (1.0, {}, "running", ["root"]),
    (1.5, {}, "success", ["root"]),
    (2.0, {}, "success", ["root"]),
]
SELECTOR_FAIL_XML = ('<Selector><Scripted name="A" script="failure"/>'
                     '<Scripted name="B" script="failure"/></Selector>')
UPSTREAM_SELECTOR_FAIL = [
    (0, {"root/0": "failure"}, "running", ["root", "root/0"]),
    (1, {"root/1": "failure"}, "running", ["root", "root/1"]),
    (2, {}, "failure", ["root"]),
    (3, {}, "failure", ["root"]),
]
UPSTREAM_SMALL_CASES = [
    (INVERTER_XML, UPSTREAM_INVERTER), (DEMO_XML, UPSTREAM_DEMO), (RESUME_XML, UPSTREAM_RESUME),
    (TIMEOUT_XML, UPSTREAM_TIMEOUT), (WHILE_RUNNING_XML, UPSTREAM_WHILE_RUNNING),
    (WHILE_XML, UPSTREAM_WHILE), (FORCE_XML, UPSTREAM_FORCE), (SLEEP_XML, UPSTREAM_SLEEP),
    (SELECTOR_FAIL_XML, UPSTREAM_SELECTOR_FAIL),
]


def _tick(reg, tree, **kwargs):
    return reg.invoke("mission-planning.behavior_tree_tick", None, tree=tree, **kwargs)


def _replay(reg, tree, ticks, semantics):
    """Tick ``tree`` once per ``(now, action results)``; ValueError becomes a status."""
    memory, outs = None, []
    for now, results in ticks:
        try:
            out = _tick(reg, tree, memory=memory, action_results=results, now=now,
                        semantics=semantics)
        except ValueError as exc:
            outs.append({"status": f"ValueError: {exc}", "trace": []})
            break
        memory = out["memory"]
        outs.append(out)
    return outs


def _expand_runs(runs):
    ticks = [(results, status, last, last_status)
             for count, results, status, last, last_status in runs for _ in range(count)]
    return [(100.0 + k * 0.1,) + tick for k, tick in enumerate(ticks)]


@pytest.mark.parametrize("semantics", ["upstream", "corrected"])
@pytest.mark.parametrize("runs, digest, final, n_ticks", [
    (UPSTREAM_BT_CASE_SUCCESS, UPSTREAM_BT_CASE_SUCCESS_SHA256, "success", 195),
    (UPSTREAM_BT_CASE_FAILURE, UPSTREAM_BT_CASE_FAILURE_SHA256, "failure", 129),
])
def test_behavior_tree_matches_upstream_robot_case(tool_registry, runs, digest, final, n_ticks,
                                                   semantics):
    """The case never re-enters a finished node, so both semantics agree with upstream."""
    ticks = _expand_runs(runs)
    assert len(ticks) == n_ticks
    outs = _replay(tool_registry, ROBOT_XML, [(now, results) for now, results, *_ in ticks],
                   semantics)
    assert len(outs) == n_ticks
    for out, (_, _, status, last, last_status) in zip(outs, ticks, strict=True):
        assert out["status"] == status
        assert (out["trace"][-1]["path"], out["trace"][-1]["status"]) == (last, last_status)
    assert outs[-1]["status"] == final
    blob = json.dumps([[o["status"], [[e["path"], e["name"], e["status"]] for e in o["trace"]]]
                       for o in outs], separators=(",", ":"))
    assert hashlib.sha256(blob.encode()).hexdigest() == digest


@pytest.mark.parametrize("xml, upstream", UPSTREAM_SMALL_CASES)
def test_behavior_tree_upstream_semantics_match_upstream(tool_registry, xml, upstream):
    outs = _replay(tool_registry, xml, [(now, results) for now, results, _, _ in upstream],
                   "upstream")
    assert [o["status"] for o in outs] == [status for _, _, status, _ in upstream]
    for out, (_, _, status, paths) in zip(outs, upstream, strict=True):
        if not status.startswith("ValueError"):
            assert [e["path"] for e in out["trace"]] == paths


def _statuses(reg, xml, upstream):
    return [o["status"] for o in _replay(
        reg, xml, [(now, results) for now, results, _, _ in upstream], "corrected")]


def test_behavior_tree_corrected_semantics_fix_upstream_defects(tool_registry):
    reg = tool_registry
    # Inverter: RUNNING stays RUNNING (upstream: FAILURE).
    assert _statuses(reg, INVERTER_XML, UPSTREAM_INVERTER) == [
        "running", "running", "failure", "success"]
    # WhileDoElse: a RUNNING condition is RUNNING (upstream: ValueError).
    assert _statuses(reg, WHILE_RUNNING_XML, UPSTREAM_WHILE_RUNNING) == ["running"]
    # A finished tree starts afresh on the next tick (upstream: SUCCESS forever).
    assert _statuses(reg, DEMO_XML, UPSTREAM_DEMO) == ["running"] * 7 + ["success", "running"]
    assert _statuses(reg, SLEEP_XML, UPSTREAM_SLEEP) == [
        "running", "running", "running", "success", "running"]
    # An expired Timeout restarts its clock (upstream: FAILURE forever).
    assert _statuses(reg, TIMEOUT_XML, UPSTREAM_TIMEOUT) == [
        "running", "running", "failure", "running", "running"]
    # Nodes upstream handles correctly are untouched.
    for xml, upstream in ((WHILE_XML, UPSTREAM_WHILE), (FORCE_XML, UPSTREAM_FORCE[:3]),
                          (SELECTOR_FAIL_XML, UPSTREAM_SELECTOR_FAIL[:3])):
        assert _statuses(reg, xml, upstream) == [status for _, _, status, _ in upstream]


def test_behavior_tree_failed_sequence_restarts_from_first_child(tool_registry):
    out = _tick(tool_registry, RESUME_XML, action_results={"A": "success"})
    assert out["status"] == "running" and out["memory"] == {"root": {"index": 1}}
    out = _tick(tool_registry, RESUME_XML, memory=out["memory"], action_results={"B": "failure"})
    assert out["status"] == "failure" and out["memory"] == {}
    out = _tick(tool_registry, RESUME_XML, memory=out["memory"])
    assert [e["path"] for e in out["trace"]] == ["root", "root/0"]  # upstream resumes at B
    assert out["requested_actions"][0]["name"] == "A"


def test_behavior_tree_dict_spec_actions_and_blackboard(tool_registry):
    tree = {"type": "Sequence", "name": "mission", "children": [
        {"type": "Condition", "condition": {"key": "battery", "op": ">", "value": 30}},
        {"type": "Action", "action": "move_to", "params": {"position": "A"}},
        {"type": "Timeout", "sec": 5.0, "child": {"type": "Action", "action": "inspect"}},
        {"type": "Echo", "message": "done"},
    ]}
    board = {"battery": 80}
    out = _tick(tool_registry, tree, blackboard=board, now=0.0)
    assert out["status"] == "running" and out["requested_actions"] == []
    assert out["trace"][1] == {"path": "root/0", "name": "battery > 30", "type": "Condition",
                               "status": "success"}
    # The action is requested (started once), and keeps RUNNING until a result arrives.
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=1.0)
    request = {"path": "root/1", "name": "move_to", "action": "move_to",
               "params": {"position": "A"}, "started": True}
    assert out["requested_actions"] == [request]
    assert out["running_nodes"] == [
        {"path": "root", "name": "mission", "type": "Sequence"},
        {"path": "root/1", "name": "move_to", "type": "Action"}]
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=2.0,
                action_results={"root/1": "running"})
    assert out["requested_actions"] == [{**request, "started": False}]
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=3.0,
                action_results={"move_to": "success"})  # by name
    assert out["status"] == "running" and out["memory"] == {"root": {"index": 2}}
    # The Timeout starts at its first tick (t=4) and fails when ticked after t=9.
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=4.0)
    assert out["memory"]["root/2"] == {"start_time": 4.0}
    assert [a["action"] for a in out["requested_actions"]] == ["inspect"]
    late = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=9.5)
    assert late["status"] == "failure" and late["memory"] == {}
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=9.0,
                action_results={"root/2/0": "success"})
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=9.1)
    assert out["messages"] == [{"path": "root/3", "name": "EchoNode", "message": "done"}]
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=9.2)
    assert out["status"] == "success" and out["memory"] == {}
    # A failing or unresolvable condition fails the sequence.
    assert _tick(tool_registry, tree, blackboard={"battery": 10})["status"] == "failure"
    out = _tick(tool_registry, tree)
    assert out["status"] == "failure" and "battery" in out["trace"][1]["note"]


def test_behavior_tree_xml_and_dict_forms_agree(tool_registry):
    report = tool_registry.invoke("mission-planning.behavior_tree_validate", None,
                                  tree=ROBOT_XML)
    assert report["valid"] and report["problems"] == []
    assert report["outline"] == UPSTREAM_BT_OUTLINE
    assert (report["node_count"], report["depth"], report["needs_clock"]) == (34, 6, True)
    assert report["actions"] == ["CheckBattery", "ChargeBattery", "MoveToPosition",
                                 "DetectObstacle", "AvoidObstacle", "PerformTask"]
    move = report["tree"]["children"][1]["children"][1]["children"][0]
    assert move == {"type": "Action", "name": "Move to A", "children": [],
                    "action": "MoveToPosition",
                    "params": {"position": "A", "move_duration": "2"}}
    kwargs = dict(action_results={"root/0/0/0": "failure"}, now=5.0)
    assert _tick(tool_registry, report["tree"], **kwargs) == _tick(
        tool_registry, ROBOT_XML, **kwargs)

    xml = ('<Selector><Condition key="battery" op="&lt;" value="30"/>'
           '<Condition name="idle" key="!busy"/><Action action="dock" bay="2"/></Selector>')
    report = tool_registry.invoke("mission-planning.behavior_tree_validate", None, tree=xml)
    assert report["valid"] and report["blackboard_keys"] == ["battery", "busy"]
    assert report["actions"] == ["dock"] and not report["needs_clock"]
    assert report["tree"]["children"][0]["condition"] == {"key": "battery", "op": "<",
                                                          "value": 30}
    assert report["tree"]["children"][2]["params"] == {"bay": "2"}
    assert _tick(tool_registry, xml, blackboard={"battery": 12})["status"] == "success"


def test_behavior_tree_validate_reports_problems(tool_registry):
    def kinds(tree):
        report = tool_registry.invoke("mission-planning.behavior_tree_validate", None,
                                      tree=tree)
        assert not report["valid"] and report["outline"] == ""
        return sorted((p["kind"], p["path"]) for p in report["problems"])

    # The four structural errors upstream's factory raises for (measured: "...
    # Control node must have children", "... exactly one child", "... no
    # children", "Unknown node type: Foo") ...
    assert kinds("<Sequence/>") == [("children", "root")]
    assert kinds('<Inverter><Echo message="a"/><Echo message="b"/></Inverter>') == [
        ("children", "root")]
    assert kinds('<Echo message="a"><Echo message="b"/></Echo>') == [("children", "root")]
    assert kinds({"type": "Foo"}) == [("unknown_type", "root")]
    # ... and the rest.
    assert kinds({"type": "Sequence", "children": [
        {"type": "WhileDoElse", "children": [{"type": "Echo", "message": "only"}]},
        {"type": "Sleep"},
        {"type": "Timeout", "sec": "soon", "child": {"type": "Echo"}},
        {"type": "Condition", "condition": {"key": "k", "op": "~"}},
        {"type": "Action"},
        "not a node",
    ]}) == [("children", "root/0"), ("condition", "root/3"), ("malformed", "root/5"),
            ("parameter", "root/1"), ("parameter", "root/2"), ("parameter", "root/2/0"),
            ("parameter", "root/4")]
    assert kinds("<Sequence><Echo></Sequence>") == [("xml", "root")]
    assert kinds(42) == [("malformed", "root")]


def test_behavior_tree_invalid_arguments_raise(tool_registry):
    with pytest.raises(ValueError, match="invalid behaviour tree"):
        _tick(tool_registry, "<Sequence/>")
    with pytest.raises(ValueError, match="semantics"):
        _tick(tool_registry, DEMO_XML, now=0.0, semantics="strict")
    with pytest.raises(ValueError, match="needs the clock"):
        _tick(tool_registry, SLEEP_XML)
    with pytest.raises(ValueError, match="now"):
        _tick(tool_registry, SLEEP_XML, now=float("nan"))
    with pytest.raises(ValueError, match="does not belong"):
        _tick(tool_registry, SLEEP_XML, now=0.0, memory={"root/7": {"index": 1}})
    with pytest.raises(ValueError, match="action_results"):
        _tick(tool_registry, RESUME_XML, action_results={"A": "done"})


def test_behavior_tree_does_not_mutate_inputs(tool_registry):
    tree = {"type": "Sequence", "children": [
        {"type": "Action", "action": "grasp", "params": {"object": {"id": 3}}},
        {"type": "Sleep", "sec": 1.0},
    ]}
    first = _tick(tool_registry, tree, now=0.0)
    memory, results, board = first["memory"], {"grasp": "success"}, {"k": [1]}
    frozen = copy.deepcopy((tree, memory, results, board))
    first["requested_actions"][0]["params"]["object"]["id"] = 99
    out = _tick(tool_registry, tree, blackboard=board, memory=memory, action_results=results,
                now=1.0)
    out = _tick(tool_registry, tree, blackboard=board, memory=out["memory"], now=2.0)
    assert out["memory"] == {"root": {"index": 1}, "root/1": {"start_time": 2.0}}
    assert (tree, memory, results, board) == frozen
