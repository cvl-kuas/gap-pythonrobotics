"""Build the occupancy grid of a room with the ``mapping`` grid tools.

Creates an empty grid, rasterises every obstacle polygon into it and then
inflates the obstacles by ``inflate_cells`` cells. ``mapping.grid_map_expand``
grows the occupied cells by one cell per call, so it is called in a loop.
"""

from __future__ import annotations

from typing import TypedDict


class Output(TypedDict):
    grid: list[list[float]]  # inflated occupancy grid, indexed [ix][iy] (1 = obstacle)
    raw_grid: list[list[float]]  # the grid before inflation
    origin: list[float]  # [x, y] centre of cell (0, 0) [m]
    resolution: float  # cell size [m]
    obstacle_cells: int  # cells inside the polygons
    inflated_cells: int  # cells added by the inflation


def run(ctx, *, width: int, height: int, resolution: float, center: list[float],
        polygons: list[list[list[float]]], inflate_cells: int) -> Output:
    room = ctx.tool("mapping.grid_map_create", width=width, height=height,
                    resolution=resolution, center=center)
    grid, origin = room["grid"], room["origin"]
    obstacle_cells = 0
    for polygon in polygons:
        out = ctx.tool("mapping.grid_map_set_polygon", grid=grid, origin=origin,
                       resolution=resolution, polygon=polygon)
        grid = out["grid"]
        obstacle_cells += out["changed"]
    raw_grid = grid
    inflated_cells = 0
    for _ in range(inflate_cells):
        out = ctx.tool("mapping.grid_map_expand", grid=grid, origin=origin, resolution=resolution)
        grid = out["grid"]
        inflated_cells += out["changed"]
    return {"grid": grid, "raw_grid": raw_grid, "origin": origin, "resolution": resolution,
            "obstacle_cells": obstacle_cells, "inflated_cells": inflated_cells}
