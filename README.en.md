# gap-pythonrobotics

English | [日本語](README.md)

A skill registry that ports the algorithms of [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) into tool and skill bundles usable from [GaP (Graph-as-Policy)](https://github.com/graph-robots/graph-as-policy). Plotting and the demo `main()` functions are removed, and each algorithm is exposed as a stateless, typed function (`@tool`). The only dependencies are numpy and scipy (cvxpy is used only by the MPC and convex-optimisation tools in `path-tracking` and `dynamics-control`).

## Usage

Clone it next to a checkout of [graph-as-policy](https://github.com/graph-robots/graph-as-policy) and register it as a registry.

```bash
git clone https://github.com/cvl-kuas/gap-pythonrobotics
gap registry add gap-pythonrobotics ./gap-pythonrobotics
gap check                       # does each bundle work in this environment?
gap tools list                  # list every tool
gap tools show grid-planning.a_star
```

From scripts and graphs, call the tools like any other GaP tool.

```python
route = ctx.tool(
    "grid-planning.a_star",
    start=[10.0, 10.0], goal=[50.0, 50.0],
    obstacles=[[x, y], ...], resolution=2.0, robot_radius=1.0,
)
if route["found"]:
    smooth = ctx.tool("curve-paths.cubic_spline", waypoints=route["path"], ds=0.1)
```

## Bundles

### Tool bundles (`tools/`)

| Bundle | Contents | Ported from (PythonRobotics) |
|---|---|---|
| [grid-planning](tools/grid-planning/) | A\* (and variants such as beam, iterative deepening, dynamic weighting and jump point), Dijkstra, greedy best-first, breadth-first, depth-first, bidirectional A\*, bidirectional breadth-first, Theta\*, D\*, D\* Lite, potential field, Flow Field, Bug | `PathPlanning/AStar`, `DStar`, `DStarLite`, `FlowField`, `BugPlanning` and others |
| [sampling-planning](tools/sampling-planning/) | RRT (uniform / Sobol), RRT\*, Informed RRT\*, Batch Informed RRT\*, RRT-Dubins, RRT\*-Dubins, RRT\*-Reeds-Shepp, LQR planner, LQR-RRT\*, Closed-loop RRT\*, PRM, shortcut smoothing | `PathPlanning/RRT*`, `BatchInformedRRTStar`, `LQRPlanner`, `LQRRRTStar`, `ClosedLoopRRTStar`, `ProbabilisticRoadMap` |
| [roadmap-planning](tools/roadmap-planning/) | Visibility Road Map, Voronoi Road Map | `PathPlanning/VisibilityRoadMap`, `VoronoiRoadMap` |
| [coverage-planning](tools/coverage-planning/) | Coverage paths: Grid Sweep, Wavefront, Spiral Spanning Tree | `PathPlanning/GridBasedSweepCPP`, `WavefrontCPP`, `SpiralSpanningTreeCPP` |
| [spacetime-planning](tools/spacetime-planning/) | Time-expanded planning with dynamic obstacles: Space-Time A\*, Safe Interval (SIPP), prioritised multi-robot planning | `PathPlanning/TimeBasedPathPlanning` |
| [vehicle-planning](tools/vehicle-planning/) | Hybrid A\*, Model Predictive Trajectory Generator, lookup-table generation, State Lattice | `PathPlanning/HybridAStar`, `ModelPredictiveTrajectoryGenerator`, `StateLatticePlanner` |
| [trajectory-generation](tools/trajectory-generation/) | Frenet Optimal Trajectory, Frenet ⇔ Cartesian conversion, η³ trajectory (velocity profile), DMP, Elastic Bands, PSO | `PathPlanning/FrenetOptimalTrajectory`, `Eta3SplineTrajectory`, `DynamicMovementPrimitives`, `ElasticBands`, `ParticleSwarmOptimization` |
| [curve-paths](tools/curve-paths/) | Cubic spline, B-spline, Bézier, Catmull-Rom, η³ spline, clothoid, quintic polynomial, Dubins, Reeds-Shepp | `PathPlanning/CubicSpline` and others |
| [path-tracking](tools/path-tracking/) | Pure pursuit, Stanley, rear-wheel feedback, LQR (steering / speed + steering), linearised MPC, C/GMRES NMPC, move-to-pose, DWA, closed-loop simulation | `PathTracking/*`, `PathPlanning/DynamicWindowApproach` |
| [localization](tools/localization/) | EKF, EKF with speed-scale correction, UKF, CKF, EnKF, particle filter, histogram filter, GPS/IMU fusion (one step each) | `Localization/*` |
| [mapping](tools/mapping/) | Gaussian / ray-casting / LiDAR grid maps, distance field, NDT, k-means, circle and rectangle fitting, normal estimation, point-cloud sampling, general grid map (polygon fill, inflation, queries) | `Mapping/*` |
| [slam](tools/slam/) | ICP, EKF SLAM, FastSLAM 1.0 / 2.0, graph-based SLAM | `SLAM/*` |
| [arm-kinematics](tools/arm-kinematics/) | Two-link analytic IK, N-link planar FK/IK, FK / Jacobian / IK from DH parameters, joint-space path planning for a two-link arm, RRT\* for multi-joint arms | `ArmNavigation/*` |
| [dynamics-control](tools/dynamics-control/) | Inverted pendulum (LQR / MPC / simulation), 3D quintic trajectories and tracking control for a quadrotor, rocket powered landing (successive convexification), biped footstep planning | `InvertedPendulum`, `AerialNavigation/*`, `Bipedal` |
| [mission-planning](tools/mission-planning/) | State machine (single step, validation, PlantUML output), behaviour tree (tick, validation) | `MissionPlanning/*` |

Each bundle's `SKILL.md` documents the arguments, return values and gotchas of every tool, including intentional differences from upstream.

### Skill bundles (`skills/`)

| Bundle | Contents |
|---|---|
| [planning-planar-paths](skills/planning-planar-paths/) | Finds a path by grid search and smooths it with a cubic spline. If the smoothed path comes too close to an obstacle, the original polyline is returned |

## Examples

[`examples/`](examples/) contains worked examples of the algorithms in every bundle (explanations with figures and GIFs), and examples that assemble these tools into GaP graphs and run them. Start with [`examples/README.en.md`](examples/README.en.md).

## How differences from upstream are handled

Every PythonRobotics directory has been ported (`PathPlanning`, `PathTracking`, `Localization`, `Mapping`, `SLAM`, `ArmNavigation`, `AerialNavigation`, `Bipedal`, `InvertedPendulum`, `MissionPlanning`).

Where porting revealed that an upstream formula disagrees with the textbook one, **the correct (textbook) formula is the default**, and the upstream formula can still be selected by an argument. Both are tested, and the upstream variant is checked numerically against the output of PythonRobotics itself. The main ones:

| Tool | Argument | Default | Upstream formula |
|---|---|---|---|
| `slam.ekf_slam_step` | `covariance_prediction` | `"textbook"` | `"upstream"` |
| `slam.graph_slam` | `anchor` | `"fixed"` | `"soft"` |
| `localization.ekf_step` | `jacobian` | `"exact"` | `"upstream"` |
| `sampling-planning.lqr_planner` / `lqr_rrt_star` | `riccati` | `"matrix"` | `"upstream"` |
| `sampling-planning.rrt_dubins` and others | `yaw_check` | `"wrapped"` | `"upstream"` |
| `sampling-planning.batch_informed_rrt_star` | `variant` | `"bit_star"` | `"upstream"` |
| `sampling-planning.lqr_rrt_star` | `variant` | `"checked"` | `"upstream"` |
| `sampling-planning.closed_loop_rrt_star` | `candidates` | `"all"` | `"upstream"` |
| `trajectory-generation.frenet_optimal` | `sampling` / `collision_check` | `"closed"` / `"segment"` | `"upstream"` |
| `path-tracking.cgmres_nmpc` | `steer_gradient` / `gmres_update` / `cost` | `"exact"` / `"exact"` / `"arrival"` | `"upstream"` |
| `path-tracking.lqr_steer` / `lqr_speed_steer` | `feedback` | `"saturate"` | `"upstream"` |
| `trajectory-generation.frenet_optimal` | `standstill` | `"limit"` | `"upstream"` |
| `dynamics-control.quadrotor_*` | `formulas` | tilt-compensated | `"upstream"` |

Which variant becomes the default is decided by measuring accuracy (for example, for EKF SLAM the textbook formula is equal or better over 100 seeds × 3 conditions, and for `ekf_step` the exact Jacobian gives a smaller position RMSE on all 60 seeds). Details, and the other intentional differences, are in the Gotchas section of each bundle's `SKILL.md`.

## Development

The porting conventions are in [PORTING.md](PORTING.md). `tools/grid-planning/` is the reference implementation.

```bash
gap skills new <name> --kind tool --registry gap-pythonrobotics   # scaffold
gap skills check --skills .     # format check (every bundle passes)
pytest tests -q                 # CPU only, about a minute
ruff check .
```

Each test includes a numerical comparison against values measured by running PythonRobotics itself on the same input.

## Licence

MIT. The algorithm implementations derive from PythonRobotics (Copyright (c) 2016 - now Atsushi Sakai and other contributors, MIT). See [LICENSE](LICENSE).
