---
name: arm-kinematics
description: Textbook serial-arm kinematics ported from PythonRobotics —
  analytic 2-link inverse kinematics, N-link planar forward kinematics and
  Jacobian pseudo-inverse IK, Denavit-Hartenberg forward kinematics, geometric
  Jacobian and iterative full-pose IK for 3D arms, a collision-free
  joint-space planner for a 2-link arm among circular obstacles, and RRT* in
  joint space for an N-joint DH arm among spheres. Works from link lengths or
  a DH table alone, in radians and metres. Use when an arm is described by
  its geometry rather than by a robot model the connector knows.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: kinematics, tags: [kinematics, inverse-kinematics, manipulation, planning, cpu]}
gap:
  requires: {}
  tools:
    - arm-kinematics.two_link_ik: Analytic inverse kinematics of a 2-link planar arm to an [x, y] target.
    - arm-kinematics.planar_fk: Forward kinematics of an N-link planar arm — every joint position and the tip.
    - arm-kinematics.planar_ik: Iterative Jacobian pseudo-inverse IK of an N-link planar arm to an [x, y] target.
    - arm-kinematics.dh_fk: Forward kinematics of a serial arm from Denavit-Hartenberg parameters.
    - arm-kinematics.dh_jacobian: 6xN geometric Jacobian of a serial arm from Denavit-Hartenberg parameters.
    - arm-kinematics.dh_ik: Iterative full-pose inverse kinematics of a DH-parameter serial arm.
    - arm-kinematics.joint_space_plan: Collision-free joint path for a 2-link planar arm among circular obstacles.
    - arm-kinematics.rrt_star_joint_plan: RRT* joint-space path for an N-joint DH arm among spherical obstacles.
---

# arm-kinematics

Serial-arm kinematics from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`ArmNavigation/two_joint_arm_to_point_control`,
`n_joint_arm_to_point_control`, `n_joint_arm_3d`,
`arm_obstacle_navigation`, `rrt_star_seven_joint_arm_control`), repackaged as stateless typed tools. The arm is
whatever the arguments say it is — link lengths or a DH table — independent
of any robot model. Pure numpy — no GPU, no weights, no environment
variables.

```bash
uv sync --extra arm-kinematics
```

Planar arms sit with their base at the origin; joint angles are relative
(joint `i` measured from link `i - 1`), counter-clockwise, in radians:

```python
ik = ctx.tool("arm-kinematics.two_link_ik", target=[1.2, 0.8], link_lengths=[1.0, 1.0])
# {"reachable": True, "joint_angles": [1.3534, -1.5308], "reason": "ok"}

fk = ctx.tool("arm-kinematics.planar_fk", joint_angles=ik["joint_angles"], link_lengths=[1.0, 1.0])
# {"points": [[0, 0], [0.216, 0.976], [1.2, 0.8]], "end_effector": [1.2, 0.8]}

plan = ctx.tool(
    "arm-kinematics.joint_space_plan",
    link_lengths=[1.0, 1.0], start=[-2.5, 0.0], goal=[0.57, 0.38],
    obstacles=[[1.75, 0.75, 0.6], [0.55, 1.5, 0.5], [0.0, -1.0, 0.25]],  # [x, y, radius]
)
# {"found": True, "path": [[-2.513, 0.0], [-2.513, 0.063], ...], "reason": "ok"}
```

3D arms are a DH table, one `[theta, alpha, a, d]` row per revolute joint:

```python
panda = [[0, pi/2, 0, 0.333], [0, -pi/2, 0, 0], [0, pi/2, 0.0825, 0.316],
         [0, -pi/2, -0.0825, 0], [0, pi/2, 0, 0.384], [0, pi/2, 0.088, 0], [0, 0, 0, 0.107]]
fk = ctx.tool("arm-kinematics.dh_fk", dh_params=panda, joint_angles=q)
# {"position": [x, y, z], "euler": [alpha, beta, gamma], "transform": 4x4, "joint_positions": [...]}
J = ctx.tool("arm-kinematics.dh_jacobian", dh_params=panda, joint_angles=q)["jacobian"]  # 6x7
ik = ctx.tool("arm-kinematics.dh_ik", dh_params=panda, joint_angles=q,
              target=[0.4, 0.1, 0.5, 0.2, 1.0, -0.3], step=0.5)
# {"converged": True, "joint_angles": [...], "position": [...], "euler": [...],
#  "error": 0.005, "iterations": 13, "reason": "ok"}

plan = ctx.tool("arm-kinematics.rrt_star_joint_plan", dh_params=panda,
                start=[0.0] * 7, goal=[1.5] * 7, joint_limits=[0.0, 2.0],
                obstacles=[[-0.3, -0.3, 0.7, 0.1], [0.0, -0.3, 0.7, 0.1],
                           [0.2, -0.1, 0.3, 0.15]],             # [x, y, z, radius]
                seed=0)
# {"found": True, "path": [[0.0] * 7, ..., [1.5] * 7], "cost": 5.02, "iterations": 31, "reason": "ok"}
```

## When to use

- Reasoning about an arm that is given only by its geometry: a teaching
  example, a custom or simulated manipulator, a quick reachability check.
- `two_link_ik` for a planar 2R arm (exact, picks the elbow branch);
  `planar_ik` for redundant planar chains; `planar_fk` to get every joint
  position, e.g. for drawing or collision checks.
- `dh_fk` / `dh_jacobian` / `dh_ik` when a DH table is available: tip pose,
  velocity mapping, manipulability, numerical IK to a full 6-D pose.
- `joint_space_plan` to move a planar 2-link arm between two configurations
  around circular obstacles without either link touching them.
- `rrt_star_joint_plan` for a collision-free joint path of a 3D arm with any
  number of joints, given only its DH table and spherical obstacles.

## When NOT to use

- Commanding a robot the connector already models — use the connector's own
  IK and motion tools, which know joint limits, self-collision and the real
  kinematic calibration. Nothing here knows joint limits.
- Collision-aware planning that must respect the real link shapes,
  self-collision or non-spherical obstacles — use a planner bundle such as
  `curobo`. `rrt_star_joint_plan` treats links as lines between DH frame
  origins and `joint_space_plan` handles two planar links only.
- Trajectory generation: outputs are joint configurations, with no timing,
  velocity or acceleration limits.
- Mobile-base path planning — use `grid-planning`.

## Gotchas

- **Unreachable and non-convergence are clean exits.** `reachable`,
  `converged` or `found` is `False` and `reason` explains; the returned
  joint angles are then the closest pose / last iterate (or `path` is `[]`).
  Malformed shapes (length mismatch, non-positive link length, DH rows that
  are not 4 long, more than 2 links for `joint_space_plan`) raise
  `ValueError`.
- **DH order is `[theta, alpha, a, d]`** (classic DH,
  `Rz(theta)·Tz(d)·Tx(a)·Rx(alpha)`), all joints revolute. `joint_angles`
  *replaces* the `theta` column; table offsets are not added to it.
- **Euler angles are ZYZ** (`R = Rz(alpha)·Ry(beta)·Rz(gamma)`) with `alpha`
  folded into `[-pi/2, pi/2]`, so `beta` may be negative. `dh_ik` targets
  must use the same convention — take them from `dh_fk` when in doubt. The
  angle differences are not wrapped, and the representation is singular at
  `beta = 0`.
- **`dh_ik` defaults are PythonRobotics' and slow**: `step=0.01` removes
  about 1 % of the error per update, so 500 updates rarely reach
  `tolerance=0.01` from far away. Pass `step=0.5` (or more iterations) for
  real use. `error` mixes metres and radians. `tolerance=0` reproduces
  upstream's fixed 500 updates.
- **`planar_ik` default tolerance is upstream's 0.1 m.** Pass a smaller
  one for precision. The result depends on the initial angles, steps are
  undamped, and returned angles are wrapped to `[-pi, pi)`.
- `planar_ik` uses the exact Jacobian by default. PythonRobotics' has an
  off-by-one in the link angles and can wander for hundreds of iterations;
  `jacobian="upstream"` reproduces it.
- `two_link_ik` with `elbow="auto"` follows upstream: `theta2 >= 0` unless
  that makes `theta1` negative. Force a branch with `"positive"` /
  `"negative"`.
- **`joint_space_plan` snaps to the grid.** The first and last
  configurations are the cells nearest `start` and `goal`, up to
  `pi / grid_size` rad away per joint. Collision is only checked at cell
  centres; use a finer `grid_size` for thin obstacles.
- The joint space is a torus (no joint limits), so a route may go the long
  way round through ±pi. The path is unwrapped — its angles can leave
  `[-pi, pi)` and the final configuration equals the goal modulo 2π.
- `search="a_star"` (default) returns a shortest grid route. Upstream's
  `astar_torus` is really greedy best-first; `search="greedy"` reproduces
  its route (often much longer) cell for cell. Unlike upstream, a colliding start
  or goal is reported instead of planned through.
- **`rrt_star_joint_plan` is random.** Pass `seed` for a reproducible
  path. Running out of `max_iter` is `found: False`; so is a start or goal
  that collides or lies outside `joint_limits`. `joint_limits` is the
  sampling box (default `[-pi, pi]` per joint) — tighten it to the arm's
  real range, the search is much faster in a small box.
- `rrt_star_joint_plan` models the arm as line segments between consecutive
  DH frame origins (zero thickness, no self-collision): inflate obstacle
  radii by the link radius plus a margin. Edges are checked every
  `path_resolution` rad, so between checks a link can graze a sphere (by
  well under a millimetre on the Panda demo) or skip a very small one.
- The RRT* path is the first one found unless `search_until_max_iter=True`;
  it is jagged (waypoints up to `expand_dis` apart) and usually 20-50 %
  longer than the straight joint-space line. `cost` is its joint-space
  length in radians.
- `variant="upstream"` reproduces PythonRobotics exactly, defects
  included: only the joint origins are collision checked (links may cut
  through a sphere), nodes stop up to `path_resolution` short of their
  target, and rewiring leaves stale costs. Use it only to compare numbers.
