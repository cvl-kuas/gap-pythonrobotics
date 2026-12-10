"""Drive along a reference by calling ``frenet_optimal`` once per control cycle.

Each cycle plans a trajectory from the current Frenet state and moves to its
second sample (one ``dt`` later), as the tool's SKILL.md prescribes. The loop
ends when the vehicle is within ``goal_tolerance`` of the end of the course
(``arrived: True``) or when a cycle finds no feasible candidate
(``arrived: False``; the state of the last good cycle is returned so that a
stopping manoeuvre can be planned from it).
"""

from __future__ import annotations

import math
from typing import TypedDict


class Output(TypedDict):
    arrived: bool  # True iff the end of the reference was reached
    cycles: int  # planning cycles run
    reason: str  # "ok", or frenet_optimal's reason for the failed cycle
    s: float  # Frenet state after the last successful cycle
    speed: float
    accel: float
    d: float
    d_d: float
    d_dd: float
    stop_s: float  # s + stop_distance: where a stopping manoeuvre should end [m]
    trail: list[list[float]]  # positions driven [[x, y], ...]
    speeds: list[float]  # Cartesian speed at each trail point [m/s]


def run(ctx, *, reference: list[list[float]], obstacles: list[list[float]],
        target_speed: float, start_speed: float, start_d: float, stop_distance: float,
        goal_tolerance: float = 2.0, max_cycles: int = 200) -> Output:
    state = {"s": 0.0, "speed": start_speed, "accel": 0.0, "d": start_d, "d_d": 0.0, "d_dd": 0.0}
    trail: list[list[float]] = []
    speeds: list[float] = []
    arrived, reason, cycles = False, "max_cycles reached", 0
    while cycles < max_cycles:
        cycles += 1
        out = ctx.tool("trajectory-generation.frenet_optimal", reference=reference,
                       obstacles=obstacles, target_speed=target_speed, **state)
        if not out["found"]:
            reason = out["reason"]
            break
        if not trail:
            trail.append(out["path"][0])
            speeds.append(out["speed"][0])
        trail.append(out["path"][1])
        speeds.append(out["speed"][1])
        state = {"s": out["s"][1], "speed": out["s_d"][1], "accel": out["s_dd"][1],
                 "d": out["d"][1], "d_d": out["d_d"][1], "d_dd": out["d_dd"][1]}
        if math.dist(out["path"][1], reference[-1]) <= goal_tolerance:
            arrived, reason = True, "ok"
            break
    return {"arrived": arrived, "cycles": cycles, "reason": reason, **state,
            "stop_s": state["s"] + stop_distance, "trail": trail, "speeds": speeds}
