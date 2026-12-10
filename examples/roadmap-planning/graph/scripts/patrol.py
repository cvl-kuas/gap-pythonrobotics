"""Plan a patrol tour leg by leg with the visibility road map.

Calls ``roadmap-planning.visibility_road_map`` once per pair of consecutive
stops, joins the legs into one polyline and resamples it every ``spacing``
metres so that a spline through it stays close to the straight segments.
Stops at the first leg that has no path.
"""

from __future__ import annotations

import math
from typing import TypedDict


class Output(TypedDict):
    found: bool  # True iff every leg has a path
    corners: list[list[float]]  # the joined road-map waypoints [[x, y], ...]
    path: list[list[float]]  # the same polyline resampled every `spacing` metres
    leg_lengths: list[float]  # length [m] of each planned leg
    length: float  # total length [m]
    reason: str  # "ok", or which leg failed and why


def run(ctx, *, stops: list[list[float]], obstacles: list[list[list[float]]],
        expand_distance: float, min_clearance: float, spacing: float) -> Output:
    corners: list[list[float]] = [list(stops[0])]
    leg_lengths: list[float] = []
    for i, (a, b) in enumerate(zip(stops, stops[1:], strict=False)):
        leg = ctx.tool("roadmap-planning.visibility_road_map", start=a, goal=b,
                       obstacles=obstacles, expand_distance=expand_distance,
                       min_clearance=min_clearance)
        if not leg["found"]:
            return {"found": False, "corners": corners, "path": [], "leg_lengths": leg_lengths,
                    "length": sum(leg_lengths), "reason": f"leg {i} ({a} -> {b}): {leg['reason']}"}
        corners += leg["path"][1:]
        leg_lengths.append(leg["length"])
    path = [corners[0]]
    for a, b in zip(corners, corners[1:], strict=False):
        n = max(1, math.ceil(math.dist(a, b) / spacing))
        path += [[a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n]
                 for k in range(1, n + 1)]
    return {"found": True, "corners": corners, "path": path, "leg_lengths": leg_lengths,
            "length": sum(leg_lengths), "reason": "ok"}
