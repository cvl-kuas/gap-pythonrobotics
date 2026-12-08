---
name: vehicle-planning
description: Kinematically feasible planners for car-like robots ported from
  PythonRobotics — Hybrid A* (collision-free path between two poses for a
  rectangular car with a steering limit, reversing allowed), the model
  predictive trajectory generator (bicycle-model trajectory to a target
  pose), its lookup-table generator, and the state lattice planner (a fan of
  feasible trajectories to sampled terminal poses). Use when a car-like or
  Ackermann-steered robot needs a drivable path through obstacle points to a
  goal pose, or a set of drivable candidate trajectories in its own frame.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, car-like, nonholonomic, cpu]}
gap:
  requires: {}
  tools:
    - vehicle-planning.hybrid_a_star: Collision-free car path between two poses with Hybrid A* (steering limit, reversing).
    - vehicle-planning.trajectory_generator: Bicycle-model trajectory from the vehicle origin to a target pose (model predictive).
    - vehicle-planning.lookup_table: Table of trajectory parameters for a grid of target poses (seeds for state_lattice).
    - vehicle-planning.state_lattice: Fan of feasible trajectories to sampled terminal poses (state lattice planner).
---

# vehicle-planning

Car-like planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/HybridAStar`, `ModelPredictiveTrajectoryGenerator`,
`StateLatticePlanner`), repackaged as stateless typed tools. Pure
numpy/scipy — no GPU, no weights, no environment variables.

```bash
uv sync --extra vehicle-planning
```

```python
out = ctx.tool(
    "vehicle-planning.hybrid_a_star",
    start=[10.0, 10.0, 1.57], goal=[50.0, 50.0, -1.57],   # [x, y, yaw] of the rear axle
    obstacles=[[x, y], ...],                              # points, metres; include the walls
    xy_resolution=2.0, yaw_resolution=0.26,
)
# {"found": True, "path": [[10.0, 10.0], ...], "yaw": [...], "directions": [1, 1, ..., -1],
#  "length": 123.0, "cost": 283.1, "expanded": 32, "reason": "ok"}

out = ctx.tool("vehicle-planning.trajectory_generator", target=[5.0, 2.0, 1.57])
# {"converged": True, "params": [5.85, 0.20, 0.68], "path": [[0.0, 0.0], ...], "yaw": [...],
#  "final_error": 0.007, "iterations": 3, "reason": "ok"}

fan = ctx.tool("vehicle-planning.state_lattice", mode="uniform_polar", nxy=5, nh=3, d=20.0)
# {"paths": [{"target": [x, y, yaw], "params": [s, km, kf], "path": [...], "yaw": [...]}, ...],
#  "n_requested": 15, "n_converged": 15}
```

## When to use

- `hybrid_a_star`: a car, truck or Ackermann rover must drive from one pose
  to another through a known map of obstacle points, turning no tighter
  than its steering limit and reversing where needed (parking, three-point
  turns). The whole rectangular footprint is checked.
- `trajectory_generator`: one smooth, drivable trajectory from where the
  vehicle is (origin, heading +x) to a nearby target pose, with a given
  initial steering angle.
- `state_lattice`: a set of drivable candidate trajectories to score against
  a cost map — spread on an arc (`uniform_polar`), concentrated towards a
  goal bearing (`biased_polar`) or across a lane (`lane`).
- `lookup_table`: initial guesses for `state_lattice` when the vehicle model
  (wheelbase, `k0`) is far from the built-in table's.

## When NOT to use

- Holonomic or differential-drive robots that can turn in place — a
  `grid-planning` path is cheaper and shorter.
- Only two poses and no obstacles — `curve-paths.reeds_shepp` or
  `curve-paths.dubins` give the optimal curve directly.
- Speed profiles, dynamics or moving obstacles: these tools return geometry
  only. Track the result with a `path-tracking` controller.
- Arm motion planning.

## Gotchas

- **Poses are the rear-axle centre.** The footprint spans `rear_length`
  behind and `front_length` ahead of it, `width / 2` to each side.
- **No path is a clean exit.** `hybrid_a_star` returns `found: False` with a
  `reason` (start or goal in collision, open set exhausted,
  `max_expansions`); the trajectory tools return `converged: False`, and
  `state_lattice` simply omits targets that did not converge (compare
  `n_converged` with `n_requested`). Malformed arguments raise `ValueError`.
- **The obstacle bounding box is the world.** `hybrid_a_star` cannot leave
  the bounding box of `obstacles`, and needs at least one obstacle point.
  Obstacles are points: sample walls no more than `width` apart, or the
  car can pass between them.
- `hybrid_a_star` is a weighted, greedy search (as upstream): the path is
  feasible and collision-free, not optimal. The last stretch is a
  Reeds-Shepp curve at full steering lock, and `back_cost` only weighs
  reversing on that stretch; reversing elsewhere costs `switch_back_cost`
  per direction change.
- The path can contain repeated points where Reeds-Shepp segments join, and
  `directions` flips sign at a cusp — split there before tracking.
- Runtime grows quickly with scene size and with a finer `xy_resolution`
  or `yaw_resolution`; set `max_expansions` when a bounded answer matters.
- **`km`, `kf` and `k0` are steering angles** [rad] of the bicycle model
  (curvature is `tan(k) / wheelbase`), sampled at the middle and the end of
  the path, not curvatures, despite upstream's names. Nothing bounds them:
  check `params` against the vehicle's steering limit.
- Trajectories live in the vehicle frame (origin, heading +x). They end
  within `cost_threshold` of the target (default 0.1 in mixed m/rad), not
  exactly on it. `s` is rounded up to whole steps: a path has
  `ceil(s / ds) + 1` samples `ds` apart, so it is up to `ds` longer than `s`.
- The trajectory optimiser is a local Newton method: targets behind the
  vehicle or needing more than about a quarter turn usually fail unless
  `initial_params` (or the lookup table) is close.
- `biased_polar` keeps upstream's sampling quirk: it returns fewer than
  `nxy` positions (`nxy - 1` when `ns` is much larger than `nxy`), and never
  samples the bearing `a_max` itself.
- Two upstream formulas are corrected by default and selectable for
  number-for-number comparison: `single_heading="upstream"` (heading offset
  for `nh == 1` was the half-width of `[p_min, p_max]` instead of its
  centre) and `yaw_jacobian="upstream"` (yaw difference not wrapped at ±pi).
