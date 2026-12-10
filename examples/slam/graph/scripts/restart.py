"""Multi-start ICP: retry ``slam.icp_matching`` from several initial headings.

ICP is a local method. Each attempt pre-rotates the current scan with
``slam.transform_points``, aligns it, and composes the two transforms; the
attempt with the smallest residual wins.
"""

import math
from typing import TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    transform: list[list[float]]  # best current -> previous homogeneous matrix
    mean_residual: float  # of the best attempt [m]
    good: bool  # mean_residual <= max_residual
    best_initial_yaw: float  # initial heading of the best attempt [rad]
    attempts: list[list[float]]  # [initial_yaw, mean_residual, converged (0/1), iterations]


def run(ctx: NodeContext, *, previous_points: list[list[float]],
        current_points: list[list[float]], max_residual: float, n_starts: int = 8) -> Output:
    best, attempts = None, []
    for k in range(1, n_starts):                 # k = 0 is the direct attempt already made
        yaw = 2.0 * math.pi * k / n_starts
        c, s = math.cos(yaw), math.sin(yaw)
        guess = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        rotated = ctx.tool("slam.transform_points", points=current_points,
                           transform=guess)["points"]
        icp = ctx.tool("slam.icp_matching", previous_points=previous_points,
                       current_points=rotated)
        mean = icp["error"] / len(current_points)
        attempts.append([yaw, mean, float(icp["converged"]), float(icp["iterations"])])
        if best is None or mean < best[0]:
            best = (mean, (np.array(icp["transform"]) @ np.array(guess)).tolist(), yaw)
    return {"transform": best[1], "mean_residual": best[0], "good": best[0] <= max_residual,
            "best_initial_yaw": best[2], "attempts": attempts}
