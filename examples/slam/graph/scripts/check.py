"""Judge an ICP result by its mean nearest-neighbour residual.

``slam.icp_matching`` reports ``converged`` when its iteration stopped
cleanly, which also happens in a wrong local minimum; the residual per point
is what tells a good alignment from a bad one.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    mean_residual: float  # error / n_points [m]
    good: bool  # mean_residual <= max_residual


def run(ctx: NodeContext, *, error: float, n_points: int, max_residual: float) -> Output:
    mean = error / n_points
    return {"mean_residual": mean, "good": mean <= max_residual}
