"""Loosen a B-spline until it is gentle enough, without touching obstacles.

Calls ``curve-paths.bspline`` with one smoothing value after another and
keeps the first curve whose curvature is within the limit and whose distance
to every obstacle point is at least ``clearance``.
"""

from __future__ import annotations

import math
from typing import TypedDict


class Output(TypedDict):
    ok: bool  # True iff some smoothing value met both conditions
    smoothing: float  # the value kept (the last one tried when not ok)
    max_curvature: float  # largest |curvature| of that curve [1/m]
    min_clearance: float  # its smallest distance to an obstacle point [m]
    tried: list[list[float]]  # [smoothing, max |curvature|, min clearance] per attempt
    path: list[list[float]]  # the curve [[x, y], ...]
    curvature: list[float]


def run(ctx, *, waypoints: list[list[float]], obstacles: list[list[float]],
        max_curvature: float, clearance: float, smoothings: list[float]) -> Output:
    tried: list[list[float]] = []
    out: dict = {}
    for smoothing in smoothings:
        out = ctx.tool("curve-paths.bspline", waypoints=waypoints, n_points=200,
                       mode="approximation", smoothing=smoothing)
        worst = max(abs(k) for k in out["curvature"])
        gap = min(math.dist(p, o) for p in out["path"] for o in obstacles)
        tried.append([smoothing, worst, gap])
        if worst <= max_curvature and gap >= clearance:
            return {"ok": True, "smoothing": smoothing, "max_curvature": worst,
                    "min_clearance": gap, "tried": tried, "path": out["path"],
                    "curvature": out["curvature"]}
    return {"ok": False, "smoothing": tried[-1][0], "max_curvature": tried[-1][1],
            "min_clearance": tried[-1][2], "tried": tried, "path": out["path"],
            "curvature": out["curvature"]}
