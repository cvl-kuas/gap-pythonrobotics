---
name: spacetime-planning
description: Grid path planning with time as a dimension, ported from
  PythonRobotics — space-time A*, safe-interval path planning (SIPP) and a
  priority-based multi-robot planner, plus a generator of moving-obstacle
  trajectories. Cells are integer [x, y]; moving obstacles are explicit
  per-time-step trajectories; paths are [x, y, t] lists with waits. Use when
  a robot on a grid must reach a goal in the fewest time steps among obstacles
  whose future motion is known, or when several robots need mutually
  collision-free grid paths.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, multi-robot, dynamic-obstacles, grid, cpu]}
gap:
  requires: {}
  tools:
    - spacetime-planning.space_time_a_star: Time-optimal path on a 2D grid among moving obstacles with space-time A*.
    - spacetime-planning.safe_interval: Time-optimal path on a 2D grid among moving obstacles with safe-interval planning (SIPP).
    - spacetime-planning.priority_based: Collision-free grid paths for several robots by prioritised space-time planning.
    - spacetime-planning.random_dynamic_obstacles: Generate moving-obstacle trajectories on a grid (random walk, sweeping column or corridor wall).
---

# spacetime-planning

Time-based grid planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/TimeBasedPathPlanning`: `SpaceTimeAStar`, `SafeInterval`,
`PriorityBasedPlanner`, `GridWithDynamicObstacles`), repackaged as stateless
typed tools. Pure numpy — no GPU, no weights, no environment variables.

```bash
uv sync --extra spacetime-planning
```

The two single-robot planners share one call shape and one result shape:

```python
moving = ctx.tool("spacetime-planning.random_dynamic_obstacles",
                  grid_size=[21, 21], n=40, t_max=98,
                  arrangement="side_to_side")["trajectories"]
out = ctx.tool(
    "spacetime-planning.space_time_a_star",
    grid_size=[21, 21],                 # [nx, ny] cells
    start=[1, 5], goal=[19, 19],        # integer cells
    static_obstacles=[],                # cells blocked at every step
    dynamic_obstacles=moving,           # [[[x, y] at t=0, [x, y] at t=1, ...], ...]
    max_time=98,                        # latest allowed arrival step
)
# {"found": True, "path": [[1, 5, 0], [2, 5, 1], ...], "arrival_time": 32,
#  "expanded": 253, "reason": "ok"}

fleet = ctx.tool(
    "spacetime-planning.priority_based",
    grid_size=[21, 21],
    robots=[{"start": [1, 1], "goal": [19, 18]},   # highest priority first
            {"start": [1, 2], "goal": [19, 17]}],
    dynamic_obstacles=moving, planner="safe_interval",
)
# {"found": True, "paths": [[[1, 1, 0], ...], [[1, 2, 0], ...]],
#  "arrival_times": [...], "order": [0, 1], "makespan": ..., "sum_of_costs": ...,
#  "expanded": ..., "reason": "ok"}
```

## When to use

- A grid robot must cross traffic whose future cells are known or predicted
  (other robots' committed paths, conveyors, patrols): the planners wait and
  detour in time, not only in space.
- `space_time_a_star` is the reference; `safe_interval` returns the same
  arrival time with far fewer expansions when obstacles sit still for long
  stretches.
- `priority_based` for a handful to a few dozen robots on one grid when a
  fast, decoupled answer is enough.
- `random_dynamic_obstacles` to build test scenes; its `side_to_side` and
  `narrow_corridor` arrangements are PythonRobotics' demo scenes.

## When NOT to use

- Static maps: `grid-planning` is simpler and works in metres with obstacle
  inflation.
- Obstacles whose motion is unknown — these tools need the whole trajectory
  up front. Re-plan every step with a short predicted trajectory instead, or
  use a reactive controller such as `path-tracking`'s dynamic window.
- Multi-robot problems that need completeness or optimal makespan /
  sum-of-costs: prioritised planning is neither (see Gotchas).
- Continuous space, diagonal moves, different speeds or robot footprints
  larger than a cell.

## Gotchas

- **Units are cells and steps.** Everything is an integer cell `[x, y]` with
  `0 <= x < nx`, `0 <= y < ny`; one step is a wait or a move to a
  4-neighbour. `path` has one `[x, y, t]` per step from `t = 0` to
  `arrival_time`, with waits written out.
- **Conflict rule (upstream's, conservative).** An obstacle reserves the cell
  it is in at `t` and the cell it just left. The robot may be in a cell at
  `t >= 1` only if that cell is unreserved at `t` and `t + 1`. So there are no
  vertex conflicts, no edge/swap conflicts, and no driving directly behind an
  obstacle or into the cell it is about to enter; arrival times can be a step
  or two later than a pure vertex+swap model. The start cell at `t = 0` is
  only required to be unoccupied.
- **After a trajectory ends** the obstacle stays on its last cell forever
  (`after_end="stay"`). `after_end="vanish"` removes it, which is what
  upstream's finite table does.
- **`max_time` is the latest arrival step.** Upstream's `time_limit = T`
  equals `max_time = T - 2` (and obstacle trajectories of `T - 1` cells,
  `t_max = T - 2`). Running out of time is `found: False`, not an error.
- **Clean exits.** Unreachable goal, start occupied at `t = 0`, start/goal
  outside the grid → `found: False` with a `reason`. Non-integer cells,
  obstacle cells outside the grid, an empty trajectory, duplicate robot
  starts or unknown option strings raise `ValueError`.
- **The path ends on arrival.** Later an obstacle may run through the goal
  cell; pass `hold_goal=True` to accept the goal only once it stays free
  (until `max_time + 1`, or forever with `after_end="stay"`).
- **`safe_interval(variant="upstream")`** reproduces PythonRobotics cell for
  cell, including its bug: it refuses to leave a cell on the last step of the
  cell's safe interval, so it can arrive later than `space_time_a_star` (8
  steps instead of 4 on one tested scene) or find nothing. The default
  `"corrected"` always matches space-time A*'s arrival time.
- **`priority_based` is greedy.** Robots plan in list order (`priority=
  "longest_first"` is upstream's ordering) and never re-plan, so a solvable
  problem can fail — `reason` names the robot; `paths` keeps what was planned
  and `[]` for the rest. Robots obey the same conflict rule among themselves
  (no shared cell, no swap, no tailgating).
- **Robots park at their goals** (`at_goal="stay"`): the goal must stay free
  from arrival on, and later robots route around it. In scenes where
  obstacles keep sweeping over a goal this cannot succeed; `at_goal="vanish"`
  is upstream's behaviour (the robot is forgotten one step after arriving, so
  others may pass through it).
- `start_hold` (default 10, upstream's value) keeps the start cells of
  not-yet-planned robots clear for steps `0..start_hold`; a low-priority
  robot may be forced off its start after that.
- `random_dynamic_obstacles(arrangement="random")` draws from
  `numpy.random.default_rng(seed)`, so it follows upstream's distribution but
  not its global-RNG number stream; obstacles may overlap each other.
  `narrow_corridor` keeps upstream's row bound (`y <= n`, i.e. up to `n + 1`
  rows minus the gap).
- Space-time A* expands many more nodes than SIPP when the search has to
  exhaust the horizon (an unreachable goal with a large `max_time`); lower
  `max_time` or use `safe_interval`.
