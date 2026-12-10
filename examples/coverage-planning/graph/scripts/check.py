"""Decide whether a coverage path covers enough of the free area."""

from __future__ import annotations

from typing import TypedDict


class Output(TypedDict):
    enough: bool  # True iff coverage_ratio >= required
    coverage_ratio: float  # the ratio that was checked
    missed: int  # free cells the path does not visit


def run(ctx, *, coverage_ratio: float, n_free: int, n_covered: int, required: float) -> Output:
    return {"enough": coverage_ratio >= required, "coverage_ratio": coverage_ratio,
            "missed": n_free - n_covered}
