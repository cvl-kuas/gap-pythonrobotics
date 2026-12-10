"""Does a sampled path stay within the vehicle's curvature limit?"""

from __future__ import annotations

from typing import TypedDict


class Output(TypedDict):
    ok: bool  # True iff every sample is within the limit
    max_curvature: float  # largest |curvature| on the path [1/m]


def run(ctx, *, curvature: list[float], max_curvature: float) -> Output:
    worst = max(abs(k) for k in curvature)
    return {"ok": worst <= max_curvature, "max_curvature": worst}
