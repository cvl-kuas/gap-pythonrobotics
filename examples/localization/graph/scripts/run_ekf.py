"""Run ``localization.ekf_step`` over a whole log and judge the final belief.

One script node loops over the step tool with ``ctx.tool``; a graph node per
filter step would make the graph as long as the drive.
"""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    path: list[list[float]]  # estimated [x, y] after each step [m]
    position_std: list[float]  # sqrt(P_xx + P_yy) after each step [m]
    final_std: float  # last entry of position_std [m]
    confident: bool  # final_std <= max_std


def run(ctx: NodeContext, *, controls: list[list[float]], fixes: list[list[float] | None],
        max_std: float, dt: float = 0.1) -> Output:
    x = [0.0, 0.0, 0.0, 0.0]
    P = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    path, stds = [], []
    for u, z in zip(controls, fixes, strict=True):
        belief = ctx.tool("localization.ekf_step", x=x, P=P, u=u, z=z, dt=dt)
        x, P = belief["x"], belief["P"]
        path.append(x[:2])
        stds.append(math.sqrt(P[0][0] + P[1][1]))
    return {"path": path, "position_std": stds, "final_std": stds[-1],
            "confident": stds[-1] <= max_std}
