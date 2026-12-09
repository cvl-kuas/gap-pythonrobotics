---
name: grid-planning
description: 2D occupancy-grid path planners ported from PythonRobotics — A*,
  Dijkstra, greedy best-first, breadth-first, depth-first, bidirectional A*
  and breadth-first, any-angle Theta*, A* variants (beam, iterative
  deepening, dynamic weighting, jump point), D* and D* Lite replanning around
  obstacles that appear while driving, a flow field with terrain costs, Bug
  0/1/2 and a potential-field planner. Obstacles are points inflated by a
  robot radius; every tool returns a start→goal list of [x, y] waypoints in
  metres. Use when a mobile base (or any planar point robot) needs a
  collision-free path through a 2D map, known or partly discovered on the way.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, path-planning, grid, cpu]}
gap:
  requires: {}
  tools:
    - grid-planning.a_star: Shortest 2D grid path with A* around inflated obstacle points.
    - grid-planning.dijkstra: Shortest 2D grid path with Dijkstra (no heuristic, optimal).
    - grid-planning.greedy_best_first: Fast, non-optimal 2D grid path with greedy best-first search.
    - grid-planning.breadth_first: 2D grid path with breadth-first search (fewest grid moves).
    - grid-planning.depth_first: 2D grid path with depth-first search (any path, usually long).
    - grid-planning.bidirectional_a_star: 2D grid path with A* grown from both start and goal.
    - grid-planning.theta_star: Any-angle 2D grid path with Theta* (few waypoints, straight segments).
    - grid-planning.potential_field: Reactive 2D path by descending an attractive/repulsive potential field.
    - grid-planning.bidirectional_breadth_first: 2D grid path with breadth-first search grown from both start and goal.
    - grid-planning.a_star_variant: 2D grid path with an A* variant (beam, iterative deepening, dynamic weighting, jump point).
    - grid-planning.d_star: Drive a 2D grid path with D*, repairing the plan when the next cell is newly blocked.
    - grid-planning.d_star_lite: Drive a 2D grid path with D* Lite, repairing the plan when new obstacles are reported.
    - grid-planning.flow_field: Cost-to-goal field and per-cell move directions over obstacles and terrain costs, plus the path from a start.
    - grid-planning.bug: Reactive 2D path with a Bug planner (bug0, bug1, bug2).
---

# grid-planning

Grid search planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/AStar`, `Dijkstra`, `BreadthFirstSearch`, `DepthFirstSearch`,
`GreedyBestFirstSearch`, `BidirectionalAStar`,
`BidirectionalBreadthFirstSearch`, `ThetaStar`, `AStar/a_star_variants.py`,
`DStar`, `DStarLite`, `FlowField`, `BugPlanning`, `PotentialFieldPlanning`),
repackaged as stateless typed tools. Pure numpy/scipy — no GPU, no weights,
no environment variables. `AStar/a_star_searching_from_two_side.py` is the
same idea as `bidirectional_a_star` and has no tool of its own; the Theta*
of `a_star_variants.py` is covered by `theta_star`.

```bash
uv sync --extra grid-planning
```

All tools share one call shape and one result shape:

```python
out = ctx.tool(
    "grid-planning.a_star",
    start=[10.0, 10.0], goal=[50.0, 50.0],
    obstacles=[[x, y], ...],        # points, metres
    resolution=2.0,                 # cell size, metres
    robot_radius=1.0,               # inflation radius, metres
    bounds=[-10, -10, 60, 60],      # optional [min_x, min_y, max_x, max_y]
)
# {"found": True, "path": [[10.0, 10.0], ...], "length": 96.2,
#  "expanded": 412, "reason": "ok"}
```

`a_star_variant` and `bug` take a required `variant`. Three tools return
more than a path:

```python
# Obstacles that appear while driving: [x, y, step] = after `step` moves.
out = ctx.tool("grid-planning.d_star_lite", start=..., goal=..., obstacles=...,
               new_obstacles=[[20.0, 20.0, 4], [21.0, 20.0, 4]])
# {"found": True, "path": [cells actually driven], "length": 136.3,
#  "replans": 1, "expanded": 5316, "reason": "ok"}

out = ctx.tool("grid-planning.flow_field", start=..., goal=..., obstacles=...,
               cost_zones=[[12.0, 3.0, 7.0]])      # [x, y, terrain cost]
# GridPath keys plus "origin", "resolution",
# "integration_field"[ix][iy] (cost-to-goal, -1.0 = blocked or cut off) and
# "flow"[ix][iy] = [dx, dy] (cell offset to move by).
```

## When to use

- A planar robot needs a path through a known map given as obstacle points
  (lidar hits, wall samples, object footprints).
- `a_star` is the default. `dijkstra` when no heuristic is wanted;
  `theta_star` for short paths with few turning points;
  `greedy_best_first` / `bidirectional_a_star` when speed matters more than
  optimality; `breadth_first` / `depth_first` mainly for teaching and
  comparison.
- `potential_field` for a cheap reactive path in sparse scenes.
- `d_star` / `d_star_lite` to see what a robot drives when obstacles turn
  up on the way: `d_star` notices one only when its next cell is blocked,
  `d_star_lite` is told of every change at the step it happens.
- `flow_field` when many robots or starts share one goal, or the ground has
  slow patches: read `flow` at any cell instead of planning again.
- `bug` for a map-free baseline ("go to the goal, follow walls");
  `bidirectional_breadth_first` and the `a_star_variant`s mainly for
  comparison and teaching.

## When NOT to use

- Arm motion planning in joint space — use the connector's motion tools or a
  planner bundle such as `curobo`.
- Paths that must respect a turning radius or velocity limits — the output
  is a geometric polyline. Smooth or re-plan it with a curve bundle.
- A live changing map: every tool is one stateless call. `d_star` and
  `d_star_lite` simulate the whole drive from a list of obstacles you
  already have; they do not keep planner state between calls. In a control
  loop, call `a_star` again from the current pose.

## Gotchas

- **Unreachable is a clean exit.** `found` is `False` and `reason` explains
  (start/goal inside an inflated obstacle, outside the bounds, or
  disconnected). Nothing is raised for an unsolvable query; a malformed one
  (`resolution <= 0`, bad `bounds`) raises `ValueError`.
- **The grid is bounded.** Without `bounds`, the grid is the bounding box of
  the obstacles plus start and goal, and the planner cannot route outside
  it. Pass `bounds` or wall obstacles for open scenes.
- **Positions snap to cell centres.** The first and last waypoints are the
  cells nearest to `start` and `goal`, up to `resolution / 2` away.
- `resolution` should be at most `robot_radius`, otherwise thin obstacles
  can fall between cell centres.
- `theta_star` returns only turning points; the other planners return every
  cell on the path. By default (upstream) its shortcuts are checked on a
  Bresenham line, which can clip the corner of an occupied cell: a segment
  may pass well inside `robot_radius` of an obstacle. Pass
  `line_of_sight="supercover"` to require every crossed cell to be free.
- `potential_field` is not complete. In a local minimum it returns
  `found: False` with the partial descent in `path`. Its `robot_radius` is
  the repulsion range, with a larger default than the search planners.
- `length` is in metres; `expanded` is a search-effort count useful for
  comparing planners.
- `d_star` / `d_star_lite` return the cells **driven**, backtracking
  included, not a plan; on failure `path` ends where the robot stopped.
  `new_obstacles` steps count moves (`0` = before the first move; row `k`
  of upstream's D* Lite `spoofed_ox` is step `k + 1`). A new obstacle on the
  robot's cell or the goal cell is skipped. Unlike upstream, obstacles are
  inflated by `robot_radius`; pass `robot_radius=0` with `resolution=1` for
  upstream's cell obstacles.
- `a_star_variant`: none of the variants is optimal and `"beam"` can miss a
  path that exists. `"jump_point"` is upstream's search over obstacle
  corners and their midpoints, not Harabor's JPS; it returns turning points
  only and needs start and goal within `max_corner` cells of a key point.
  `numerics="upstream"` restores two upstream bugs for comparison: a dynamic
  weight that turns negative after `upper_bound_depth` expansions, and a
  jump-point line-of-sight test whose segments can clip obstacle cells.
- `flow_field` costs are upstream's units (10 per straight cell, 14 per
  diagonal, plus the terrain cost of the cell entered), not metres. Fields
  are indexed `[ix][iy]` from `origin`; `-1.0` marks blocked or cut-off
  cells. Obstacles win over `cost_zones` (upstream lets terrain painted over
  a wall open the wall).
- `bug` is not complete: wall following never revisits a cell, so it can
  dead-end (`found: False`, partial `path`, `reason` starting `stuck`), and
  it stops rather than step into an obstacle. `bug1` paths include the lap
  around each obstacle; `lap="upstream"` drops it as upstream does, leaving
  a jump in the path. Without `bounds` the grid is grown by one cell so
  obstacles on its edge can be walked around.
