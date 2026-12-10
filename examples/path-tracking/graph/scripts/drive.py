"""Drive a kinematic bicycle along a path with one of the steering step tools.

``path-tracking.simulate`` checks a controller; this is the loop a robot
would run: one ``ctx.tool`` call per control period, the controller's memory
threaded from each result into the next call, and — what the tools leave to
the caller — a target speed that ramps down so the car stops at the goal.
"""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    trajectory: list[list[float]]  # [[x, y, yaw, v], ...] every control period, start first
    time: list[float]  # time stamp [s] of each row
    stopped: bool  # True iff the car ended within 0.5 m of the path end, slower than 0.2 m/s
    final_distance: float  # distance from the last state to the path end [m]
    final_speed: float  # speed of the last state [m/s]


def run(ctx: NodeContext, *, controller: str, path: list[list[float]], yaw: list[float],
        curvature: list[float], initial_state: list[float], target_speed: float,
        wheelbase: float, max_steer: float, dt: float = 0.1, max_time: float = 120.0,
        slowdown: float = 0.4) -> Output:
    reference = {"pure_pursuit": {"path": path},
                 "stanley": {"path": path, "yaw": yaw}}.get(
                     controller, {"path": path, "yaw": yaw, "curvature": curvature})
    if controller.startswith("lqr"):
        reference["dt"] = dt
    # Path length left from each point; pure pursuit's index is measured from
    # half a wheelbase behind [x, y], so its car is that much further on.
    left = [0.0]
    for a, b in zip(path[-2::-1], path[::-1], strict=False):
        left.append(left[-1] + math.dist(a, b))
    left.reverse()
    lead = wheelbase / 2.0 if controller == "pure_pursuit" else 0.0
    state, memory, index, t = list(initial_state), {}, 0, 0.0
    rows, times = [state], [0.0]
    while t < max_time:
        # Ramp the target speed down with the path length left [1/s].
        speed = min(target_speed, slowdown * max(left[index] - lead, 0.0))
        out = ctx.tool(f"path-tracking.{controller}", state=state, target_speed=speed,
                       wheelbase=wheelbase, max_steer=max_steer, **reference, **memory)
        if controller == "pure_pursuit":
            index = out["nearest_index"]
            memory = {"last_target_index": out["target_index"], "nearest_index": index}
        elif controller.startswith("lqr"):
            index = out["target_index"]
            memory = {"prev_cross_track_error": out["cross_track_error"],
                      "prev_heading_error": out["heading_error"]}
        else:
            index = out["target_index"]
            memory = {"last_target_index": index}
        x, y, heading, v = state
        state = [x + v * math.cos(heading) * dt, y + v * math.sin(heading) * dt,
                 heading + v / wheelbase * math.tan(out["steer"]) * dt, v + out["accel"] * dt]
        t += dt
        rows.append(state)
        times.append(t)
        if math.dist(state[:2], path[-1]) <= 0.5 and abs(state[3]) <= 0.2:
            break
    distance = math.dist(state[:2], path[-1])
    return {"trajectory": rows, "time": times, "final_distance": distance,
            "final_speed": state[3], "stopped": distance <= 0.5 and abs(state[3]) <= 0.2}
