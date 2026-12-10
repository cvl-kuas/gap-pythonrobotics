# gap-pythonrobotics

[English](README.en.md) | 日本語

[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) のアルゴリズムを、[GaP (Graph-as-Policy)](https://github.com/graph-robots/graph-as-policy) から使えるツール／スキルバンドルとして移植したスキルレジストリです。描画とデモ用の `main()` を取り除き、状態を持たない型付き関数（`@tool`）として公開しています。依存は numpy / scipy のみです（`path-tracking` と `dynamics-control` の MPC・凸最適化だけ cvxpy を使います）。

## 使い方

[graph-as-policy](https://github.com/graph-robots/graph-as-policy) のチェックアウトの隣にクローンして、レジストリとして登録します。

```bash
git clone https://github.com/cvl-kuas/gap-pythonrobotics
gap registry add gap-pythonrobotics ./gap-pythonrobotics
gap check                       # 各バンドルがこの環境で動くか
gap tools list                  # 全ツール一覧
gap tools show grid-planning.a_star
```

スクリプトやグラフからは、ほかの GaP ツールと同じように呼びます。

```python
route = ctx.tool(
    "grid-planning.a_star",
    start=[10.0, 10.0], goal=[50.0, 50.0],
    obstacles=[[x, y], ...], resolution=2.0, robot_radius=1.0,
)
if route["found"]:
    smooth = ctx.tool("curve-paths.cubic_spline", waypoints=route["path"], ds=0.1)
```

## バンドル一覧

### ツールバンドル（`tools/`）

| バンドル | 内容 | 移植元（PythonRobotics） |
|---|---|---|
| [grid-planning](tools/grid-planning/) | A\*（および beam / 反復深化 / 動的重み / jump point などの変種）、Dijkstra、貪欲最良優先、幅優先、深さ優先、双方向 A\*、双方向幅優先、Theta\*、D\*、D\* Lite、ポテンシャル場、Flow Field、Bug | `PathPlanning/AStar`、`DStar`、`DStarLite`、`FlowField`、`BugPlanning` ほか |
| [sampling-planning](tools/sampling-planning/) | RRT（一様／Sobol）、RRT\*、Informed RRT\*、Batch Informed RRT\*、RRT-Dubins、RRT\*-Dubins、RRT\*-Reeds-Shepp、LQR プランナ、LQR-RRT\*、Closed-loop RRT\*、PRM、ショートカット平滑化 | `PathPlanning/RRT*`、`BatchInformedRRTStar`、`LQRPlanner`、`LQRRRTStar`、`ClosedLoopRRTStar`、`ProbabilisticRoadMap` |
| [roadmap-planning](tools/roadmap-planning/) | Visibility Road Map、Voronoi Road Map | `PathPlanning/VisibilityRoadMap`、`VoronoiRoadMap` |
| [coverage-planning](tools/coverage-planning/) | 被覆経路：Grid Sweep、Wavefront、Spiral Spanning Tree | `PathPlanning/GridBasedSweepCPP`、`WavefrontCPP`、`SpiralSpanningTreeCPP` |
| [spacetime-planning](tools/spacetime-planning/) | 動的障害物つきの時間拡張計画：Space-Time A\*、Safe Interval（SIPP）、優先度付き複数ロボット計画 | `PathPlanning/TimeBasedPathPlanning` |
| [vehicle-planning](tools/vehicle-planning/) | Hybrid A\*、Model Predictive Trajectory Generator、ルックアップテーブル生成、State Lattice | `PathPlanning/HybridAStar`、`ModelPredictiveTrajectoryGenerator`、`StateLatticePlanner` |
| [trajectory-generation](tools/trajectory-generation/) | Frenet Optimal Trajectory、Frenet⇔直交座標変換、η³ 軌道（速度プロファイル）、DMP、Elastic Bands、PSO | `PathPlanning/FrenetOptimalTrajectory`、`Eta3SplineTrajectory`、`DynamicMovementPrimitives`、`ElasticBands`、`ParticleSwarmOptimization` |
| [curve-paths](tools/curve-paths/) | 3次スプライン、B スプライン、ベジェ、Catmull-Rom、η³ スプライン、クロソイド、5次多項式、Dubins、Reeds-Shepp | `PathPlanning/CubicSpline` ほか |
| [path-tracking](tools/path-tracking/) | Pure pursuit、Stanley、後輪フィードバック、LQR（操舵／速度+操舵）、線形化 MPC、C/GMRES NMPC、move-to-pose、DWA、閉ループシミュレーション | `PathTracking/*`、`PathPlanning/DynamicWindowApproach` |
| [localization](tools/localization/) | EKF、速度補正つき EKF、UKF、CKF、EnKF、パーティクルフィルタ、ヒストグラムフィルタ、GPS/IMU 融合（各1ステップ） | `Localization/*` |
| [mapping](tools/mapping/) | ガウス／レイキャスト／LiDAR 格子地図、距離場、NDT、k-means、円・矩形フィッティング、法線推定、点群サンプリング、汎用格子地図（多角形塗り・膨張・問い合わせ） | `Mapping/*` |
| [slam](tools/slam/) | ICP、EKF SLAM、FastSLAM 1.0 / 2.0、グラフベース SLAM | `SLAM/*` |
| [arm-kinematics](tools/arm-kinematics/) | 2リンク解析 IK、N リンク平面 FK/IK、DH パラメータによる FK／ヤコビアン／IK、2リンクの関節空間経路計画、多関節アームの RRT\* | `ArmNavigation/*` |
| [dynamics-control](tools/dynamics-control/) | 倒立振子（LQR / MPC / シミュレーション）、クアッドロータの 3D 5次軌道と追従制御、ロケット動力着陸（逐次凸化）、二足歩行の足踏み計画 | `InvertedPendulum`、`AerialNavigation/*`、`Bipedal` |
| [mission-planning](tools/mission-planning/) | 状態機械（1ステップ・検証・PlantUML 出力）、ビヘイビアツリー（tick・検証） | `MissionPlanning/*` |

各バンドルの `SKILL.md` に、ツールごとの引数・戻り値・注意点（上流との意図的な差分を含む）を書いています。

### スキルバンドル（`skills/`）

| バンドル | 内容 |
|---|---|
| [planning-planar-paths](skills/planning-planar-paths/) | 格子探索で経路を求め、3次スプラインで平滑化する。平滑化後に障害物へ近づきすぎる場合は元の折れ線を返す |

## 動作例

[`examples/`](examples/) に、全バンドルのアルゴリズムの動作例（図・GIF つきの解説）と、これらのツールから GaP のグラフを組み立てて実行する例があります。まず [`examples/README.md`](examples/README.md) を見てください。

## 上流との差分の扱い

PythonRobotics の全ディレクトリ（`PathPlanning`、`PathTracking`、`Localization`、`Mapping`、`SLAM`、`ArmNavigation`、`AerialNavigation`、`Bipedal`、`InvertedPendulum`、`MissionPlanning`）を移植済みです。

移植中に上流の式が教科書の式と食い違っている箇所が見つかった場合は、**正しい（教科書どおりの）式を既定**にし、上流の式も引数で選べるようにしています。両方をテストしており、上流版は PythonRobotics 本体の出力と数値照合しています。主なもの：

| ツール | 引数 | 既定 | 上流の式 |
|---|---|---|---|
| `slam.ekf_slam_step` | `covariance_prediction` | `"textbook"` | `"upstream"` |
| `slam.graph_slam` | `anchor` | `"fixed"` | `"soft"` |
| `localization.ekf_step` | `jacobian` | `"exact"` | `"upstream"` |
| `sampling-planning.lqr_planner` / `lqr_rrt_star` | `riccati` | `"matrix"` | `"upstream"` |
| `sampling-planning.rrt_dubins` ほか | `yaw_check` | `"wrapped"` | `"upstream"` |
| `sampling-planning.batch_informed_rrt_star` | `variant` | `"bit_star"` | `"upstream"` |
| `sampling-planning.lqr_rrt_star` | `variant` | `"checked"` | `"upstream"` |
| `sampling-planning.closed_loop_rrt_star` | `candidates` | `"all"` | `"upstream"` |
| `trajectory-generation.frenet_optimal` | `sampling` / `collision_check` | `"closed"` / `"segment"` | `"upstream"` |
| `path-tracking.cgmres_nmpc` | `steer_gradient` / `gmres_update` / `cost` | `"exact"` / `"exact"` / `"arrival"` | `"upstream"` |
| `path-tracking.lqr_steer` / `lqr_speed_steer` | `feedback` | `"saturate"` | `"upstream"` |
| `trajectory-generation.frenet_optimal` | `standstill` | `"limit"` | `"upstream"` |
| `dynamics-control.quadrotor_*` | `formulas` | 傾き補正つき | `"upstream"` |

どちらを既定にするかは精度を実測して決めています（例：EKF SLAM は 100 シード × 3 条件で教科書式が同等以上、`ekf_step` は 60 シードすべてで厳密ヤコビアンのほうが位置 RMSE が小さい）。詳細と、その他の意図的な差分は各バンドルの `SKILL.md` の Gotchas にあります。

## 開発

移植の規約は [PORTING.md](PORTING.md) にあります。`tools/grid-planning/` が参照実装です。

```bash
gap skills new <name> --kind tool --registry gap-pythonrobotics   # 雛形
gap skills check --skills .     # 形式チェック（全バンドル PASS）
pytest tests -q                 # CPU のみ、1分ほど
ruff check .
```

各テストには、PythonRobotics 本体を同じ入力で実行して測った値との数値照合が入っています。

## ライセンス

MIT。アルゴリズムの実装は PythonRobotics（Copyright (c) 2016 - now Atsushi Sakai and other contributors、MIT）に由来します。[LICENSE](LICENSE) を参照してください。
