"""Tick a behaviour tree until it finishes, running its actions in a toy world.

``mission-planning.behavior_tree_tick`` is one stateless step: this node keeps
the node memory between ticks, "runs" the requested actions (each takes the
``duration`` seconds given in its params and drains the battery) and reports
how they ended.
"""

from typing import Any, TypedDict

from gap import NodeContext

#: Battery change per tick while an action of this name runs [%].
DRAIN = {"MoveTo": -4.0, "Inspect": -2.0, "Survey": -3.0, "Charge": 15.0}


class Output(TypedDict):
    status: str  # "success" or "failure" of the root
    ticks: int  # number of ticks made
    battery: float  # battery at the end [%]
    log: list[dict[str, Any]]  # per tick: {tick, now, battery, status, nodes {path: status}, actions, messages}


def run(ctx: NodeContext, *, tree: dict, battery: float, dt: float = 0.5,
        max_ticks: int = 80) -> Output:
    memory, results, remaining = None, {}, {}
    log: list[dict[str, Any]] = []
    status = "running"
    for k in range(max_ticks):
        out = ctx.tool("mission-planning.behavior_tree_tick", tree=tree,
                       blackboard={"battery": battery}, memory=memory,
                       action_results=results, now=k * dt)
        memory, status = out["memory"], out["status"]
        log.append({"tick": k, "now": k * dt, "battery": battery, "status": status,
                    "nodes": {e["path"]: e["status"] for e in out["trace"]},
                    "actions": [a["name"] for a in out["requested_actions"]],
                    "messages": [m["message"] for m in out["messages"]]})
        if status != "running":
            break
        # Run the requested actions for one tick; pass only fresh results back.
        results = {}
        for action in out["requested_actions"]:
            path, kind = action["path"], action["action"]
            if action["started"]:
                remaining[path] = float(action["params"].get("duration", 0.0))
            battery = max(0.0, min(100.0, battery + DRAIN.get(kind, 0.0)))
            remaining[path] -= dt
            done = battery >= 100.0 if kind == "Charge" else remaining[path] <= 0.0
            if done:
                results[path] = "success"
    if status == "running":
        raise RuntimeError(f"tree still running after {max_ticks} ticks")
    return {"status": status, "ticks": len(log), "battery": battery, "log": log}
