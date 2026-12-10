"""Run ``localization.particle_filter_step`` over a whole log of landmark ranges."""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    path: list[list[float]]  # estimated [x, y] after each step [m]
    position_std: list[float]  # sqrt(P_xx + P_yy) after each step [m]
    final_std: float  # last entry of position_std [m]
    resamplings: int  # steps on which the particles were re-sampled


def run(ctx: NodeContext, *, controls: list[list[float]], ranges: list[list[list[float]]],
        n_particles: int = 100, seed: int = 0, dt: float = 0.1) -> Output:
    particles = [[0.0, 0.0, 0.0, 0.0] for _ in range(n_particles)]
    weights = None
    path, stds, resamplings = [], [], 0
    for k, (u, obs) in enumerate(zip(controls, ranges, strict=True)):
        out = ctx.tool("localization.particle_filter_step", particles=particles, weights=weights,
                       u=u, observations=obs, dt=dt, input_noise_std=[1.0, math.radians(30.0)],
                       seed=seed + k)
        particles, weights = out["particles"], out["weights"]
        path.append(out["x"][:2])
        stds.append(math.sqrt(out["P"][0][0] + out["P"][1][1]))
        resamplings += int(out["resampled"])
    return {"path": path, "position_std": stds, "final_std": stds[-1],
            "resamplings": resamplings}
