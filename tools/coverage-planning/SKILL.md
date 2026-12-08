---
name: coverage-planning
description: 2D coverage path planners ported from PythonRobotics — a
  back-and-forth sweep of a polygon, a wavefront (distance/path transform)
  planner and Spiral-STC (spanning tree coverage) on an occupancy grid.
  Each returns a list of [x, y] waypoints in metres that passes over every
  reachable free cell, plus how much of the free area it covers. Use when a
  planar robot has to visit a whole area rather than reach a point —
  mowing, vacuuming, painting, spraying, inspection or surveying.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, coverage, path-planning, grid, cpu]}
gap:
  requires: {}
  tools:
    - coverage-planning.grid_sweep: Back-and-forth (lawnmower) coverage path over the inside of a polygon.
    - coverage-planning.wavefront: Coverage path over the free cells of an occupancy grid, from a start cell to a goal cell.
    - coverage-planning.spiral_spanning_tree: Closed coverage tour of an occupancy grid that circles a spanning tree of 2x2 cell blocks (Spiral-STC).
---

# coverage-planning

Coverage path planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/GridBasedSweepCPP`, `WavefrontCPP`, `SpiralSpanningTreeCPP`),
repackaged as stateless typed tools. Upstream reads its maps from PNG
images; here they are plain occupancy grids. Pure numpy/scipy — no GPU, no
weights, no environment variables.

```bash
uv sync --extra coverage-planning
```

```python
out = ctx.tool(
    "coverage-planning.grid_sweep",
    polygon=[[0, 0], [50, 0], [50, 30], [0, 30]],   # metres
    resolution=1.3,                                 # line spacing, metres
)
# {"found": True, "path": [[x, y], ...], "length": 1056.9,
#  "n_free": 814, "n_covered": 814, "coverage_ratio": 1.0, "reason": "ok"}

out = ctx.tool(
    "coverage-planning.wavefront",
    grid=[[0, 0, 1, ...], ...],      # grid[ix][iy], >= 0.5 is an obstacle
    start=[0.25, 0.25], goal=[3.0, 2.0],            # metres
    resolution=0.25, origin=[0.0, 0.0],             # centre of cell (0, 0)
)
# {"found": True, "path": [[x, y], ...], "cells": [[ix, iy], ...],
#  "length": ..., "n_free": ..., "n_covered": ..., "coverage_ratio": 1.0,
#  "reason": "ok"}

out = ctx.tool("coverage-planning.spiral_spanning_tree",
               grid=grid, start=[0.25, 0.25], resolution=0.25)
# adds "route" (mega-cell centres) and "edges" (the spanning tree)
```

## When to use

- `grid_sweep`: the area is a polygon without holes and a lawnmower pattern
  is wanted. Lines run parallel to the polygon's longest edge, `resolution`
  apart.
- `wavefront`: the area is an occupancy grid with obstacles and the robot
  must start and finish at given places. Covers every reachable free cell.
- `spiral_spanning_tree`: an occupancy grid, the robot should come back to
  where it started and never drive over the same cell twice.

## When NOT to use

- Going from A to B — use `grid-planning` or `roadmap-planning`.
- Robots that cannot turn on the spot: the output is a polyline of cell
  centres with 90° (wavefront: 45°) turns. Smooth it with a curve bundle.
- Unknown maps: these tools plan offline on the map they are given.

## Gotchas

- **One grid convention.** `grid` is indexed `grid[ix][iy]`; the centre of
  cell `(ix, iy)` is `origin + [ix, iy] * resolution` (the `mapping`
  bundle's output can be passed as is). Values `>= occupied_threshold`
  (default 0.5, so "unknown" counts) are obstacles. `cells` are indices,
  `path` the matching positions. Set `resolution` to the robot's footprint
  width: one pass over a cell must cover it, and obstacles should be
  inflated by the robot radius beforehand.
- **Check `coverage_ratio`.** It is the share of free cells the path visits.
  `wavefront` skips free cells that are cut off from the goal and stops the
  moment it steps on the goal, so put the goal in a corner or dead end;
  `spiral_spanning_tree` only covers 2x2 blocks that are entirely free, so
  cells next to obstacles that do not line up with the 2x2 grid are left
  out; `grid_sweep` can leave a pocket of a non-convex polygon.
- **Clean exits.** Start/goal outside the grid or on an obstacle, a goal
  unreachable from the start, or a polygon too small for the resolution
  give `found: False` and a `reason`. Malformed arguments (odd-sized grid
  for `spiral_spanning_tree`, `resolution <= 0`, unknown option strings,
  directions other than ±1) raise `ValueError`.
- `grid_sweep` keeps waypoints one cell away from the polygon boundary and
  reports `found: True` with a non-`"ok"` `reason` if it had to stop in a
  dead end. Its `path` lists every cell on a sweep line but only the end of
  the repositioning run at the start of a line, so consecutive waypoints
  can be many cells apart (always on a straight, free line).
  `moving_direction` / `sweeping_direction` are ±1 relative to the longest
  edge, not to the world axes.
- `wavefront` moves 8-connected, so a diagonal step can clip the corner of
  an obstacle cell; `spiral_spanning_tree` moves 4-connected only.
  `wavefront` revisits cells when it has to back out of a dead end, so
  `len(path)` can exceed `n_covered`.
- **Corrected upstream behaviour.** PythonRobotics' wavefront jumps to the
  next unvisited cell when boxed in (through walls if need be) and computes
  the transform in a single pass that over-estimates Euclidean costs; its
  Spiral-STC path stops two cells short of closing the loop and can repeat
  a block. The defaults here return a continuous path, the exact transform
  and the closed, repeat-free tour; `backtracking="upstream"`,
  `transform_solver="upstream"` and `tour="upstream"` reproduce upstream.
- `spiral_spanning_tree` needs an even number of cells on both axes.
