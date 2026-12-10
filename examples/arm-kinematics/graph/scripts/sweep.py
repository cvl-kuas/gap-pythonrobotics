"""Forward kinematics of every configuration of a joint path.

Loops over the path with ``ctx.tool("arm-kinematics.planar_fk", ...)`` and
returns what a downstream consumer (a plot, a collision check against other
geometry, a Cartesian speed limit) needs: every arm pose, the tip trace and
its length.
"""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    arm_points: list[list[list[float]]]  # per configuration: base, elbow, tip [[x, y], ...]
    tip_path: list[list[float]]  # [[x, y], ...] tip position per configuration [m]
    tip_length: float  # length of the tip trace [m]
    tip_error: float  # distance from the last tip position to target [m] (0 without target)


def run(
    ctx: NodeContext,
    path: list[list[float]],
    link_lengths: list[float],
    target: list[float] | None = None,
) -> Output:
    arm_points = [
        ctx.tool("arm-kinematics.planar_fk", joint_angles=q, link_lengths=link_lengths)["points"]
        for q in path
    ]
    tip_path = [p[-1] for p in arm_points]
    tip_length = sum(math.dist(a, b) for a, b in zip(tip_path, tip_path[1:], strict=False))
    # The planner snaps the goal to its grid, so the tip ends near, not on, the target.
    tip_error = math.dist(tip_path[-1], target) if target is not None else 0.0
    return {"arm_points": arm_points, "tip_path": tip_path, "tip_length": tip_length,
            "tip_error": tip_error}
