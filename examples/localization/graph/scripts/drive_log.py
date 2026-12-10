"""Simulate a drive: true states, noisy odometry, GPS fixes and landmark ranges.

Stands in for the robot's sensor log so the example graph runs without
hardware. The true motion and the dead reckoning both come from
``localization.motion_model``; the noise is seeded.
"""

import math
from typing import TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    truth: list[list[float]]  # true [x, y] after each step [m]
    dead_reckoning: list[list[float]]  # odometry-only [x, y] after each step [m]
    controls: list[list[float]]  # measured [v, yaw_rate] per step
    fixes: list[list[float] | None]  # GPS [x, y] per step, None during the outage
    ranges: list[list[list[float]]]  # per step [[range, lm_x, lm_y], ...]


def run(ctx: NodeContext, *, steps: int, gps_until: int, seed: int,
        landmarks: list[list[float]], dt: float = 0.1) -> Output:
    rng = np.random.default_rng(seed)
    x_true, x_dr = [0.0] * 4, [0.0] * 4
    out: Output = {"truth": [], "dead_reckoning": [], "controls": [], "fixes": [], "ranges": []}
    for k in range(steps):
        u = [1.0, 0.1]
        ud = [u[0] + rng.normal(0.0, 0.5), u[1] + rng.normal(0.0, math.radians(15.0))]
        x_true = ctx.tool("localization.motion_model", x=x_true, u=u, dt=dt)["x"]
        x_dr = ctx.tool("localization.motion_model", x=x_dr, u=ud, dt=dt)["x"]
        fix = [x_true[0] + rng.normal(0.0, 0.5), x_true[1] + rng.normal(0.0, 0.5)]
        out["truth"].append(x_true[:2])
        out["dead_reckoning"].append(x_dr[:2])
        out["controls"].append(ud)
        out["fixes"].append(fix if k < gps_until else None)
        out["ranges"].append(
            [[math.dist(x_true[:2], lm) + rng.normal(0.0, 0.2), lm[0], lm[1]]
             for lm in landmarks if math.dist(x_true[:2], lm) <= 20.0])
    return out
