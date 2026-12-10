"""Inflate the occupied cells of a grid map and list them as obstacle points.

A cell is occupied when its value is at least ``occupied_value``: 1.0 takes
the lidar hits only, 0.5 also the cells the scan has not seen.

``mapping.grid_map_expand`` grows obstacles by one cell per call, so a safety
margin of ``cells`` cells is a loop over that tool. The planners of
``grid-planning`` take obstacle *points*, so the occupied cell centres are
returned as such.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    grid: list[list[float]]  # the inflated grid, indexed [ix][iy]
    points: list[list[float]]  # [x, y] centre of every occupied cell of the inflated grid [m]
    count: int  # number of occupied cells
    grown: list[int]  # cells changed by each expand call


def run(ctx: NodeContext, *, grid: list[list[float]], origin: list[float], resolution: float,
        cells: int = 1, occupied_value: float = 1.0) -> Output:
    grown = []
    for _ in range(cells):
        out = ctx.tool("mapping.grid_map_expand", grid=grid, origin=origin,
                       resolution=resolution, occupied_value=occupied_value)
        grid = out["grid"]
        grown.append(out["changed"])
    points = [[origin[0] + ix * resolution, origin[1] + iy * resolution]
              for ix, column in enumerate(grid) for iy, value in enumerate(column)
              if value >= occupied_value]
    return {"grid": grid, "points": points, "count": len(points), "grown": grown}
