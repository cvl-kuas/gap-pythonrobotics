# gap-pythonrobotics

[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) のアルゴリズムを、[GaP (Graph-as-Policy)](https://github.com/graph-robots/graph-as-policy) から使えるツール／スキルバンドルとして移植したスキルレジストリです。描画とデモ用の `main()` を取り除き、状態を持たない型付き関数（`@tool`）として公開しています。依存は numpy / scipy のみです（`path-tracking` の MPC だけ cvxpy を使います）。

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
| [grid-planning](tools/grid-planning/) | A*、Dijkstra、貪欲最良優先、幅優先、深さ優先、双方向 A*、Theta*、ポテンシャル場 | `PathPlanning/AStar` ほか |
| [sampling-planning](tools/sampling-planning/) | RRT、RRT*、Informed RRT*、PRM、ショートカット平滑化 | `PathPlanning/RRT`、`RRTStar`、`InformedRRTStar`、`ProbabilisticRoadMap` |
| [curve-paths](tools/curve-paths/) | 3次スプライン、B スプライン、ベジェ、Catmull-Rom、η³ スプライン、クロソイド、5次多項式、Dubins、Reeds-Shepp | `PathPlanning/CubicSpline` ほか |
| [path-tracking](tools/path-tracking/) | Pure pursuit、Stanley、後輪フィードバック、LQR（操舵／速度+操舵）、線形化 MPC、move-to-pose、DWA、閉ループシミュレーション | `PathTracking/*`、`PathPlanning/DynamicWindowApproach` |
| [localization](tools/localization/) | EKF、UKF、CKF、EnKF、パーティクルフィルタ、ヒストグラムフィルタ（各1ステップ） | `Localization/*` |
| [mapping](tools/mapping/) | ガウス／レイキャスト／LiDAR 格子地図、距離場、NDT、k-means、円・矩形フィッティング、法線推定、点群サンプリング | `Mapping/*` |
| [slam](tools/slam/) | ICP、EKF SLAM（共分散予測は教科書式が既定、上流式も選択可）、FastSLAM 1.0 / 2.0、グラフベース SLAM | `SLAM/*` |
| [arm-kinematics](tools/arm-kinematics/) | 2リンク解析 IK、N リンク平面 FK/IK、DH パラメータによる FK／ヤコビアン／IK、2リンクの関節空間経路計画 | `ArmNavigation/*` |

各バンドルの `SKILL.md` に、ツールごとの引数・戻り値・注意点（上流との意図的な差分を含む）を書いています。

### スキルバンドル（`skills/`）

| バンドル | 内容 |
|---|---|
| [planning-planar-paths](skills/planning-planar-paths/) | 格子探索で経路を求め、3次スプラインで平滑化する。平滑化後に障害物へ近づきすぎる場合は元の折れ線を返す |

## 未移植

次のものはまだ移植していません。

- **経路計画**: D\*、D\* Lite、Hybrid A\*、LQR-RRT\*、RRT-Dubins 系、Closed-loop RRT\*、Batch Informed RRT\*、State Lattice、Frenet Optimal Trajectory、Model Predictive Trajectory Generator、Visibility / Voronoi Road Map、被覆経路（Wavefront / Grid Sweep / Spiral STC）、時間拡張計画（Space-Time A\*、SIPP、優先度付き）、Elastic Bands、Flow Field、PSO、DMP、Bug、Eta3 軌道（速度プロファイル）
- **経路追従**: C/GMRES NMPC
- **自己位置推定**: GPS/IMU 融合、速度補正付き EKF
- **アーム**: 7関節アームの RRT\*
- **その他**: `AerialNavigation`、`Bipedal`、`InvertedPendulum`、`MissionPlanning`

## 開発

移植の規約は [PORTING.md](PORTING.md) にあります。`tools/grid-planning/` が参照実装です。

```bash
gap skills new <name> --kind tool --registry gap-pythonrobotics   # 雛形
gap skills check --skills .     # 形式チェック（全バンドル PASS）
pytest tests -q                 # CPU のみ、数秒
ruff check .
```

各テストには、PythonRobotics 本体を同じ入力で実行して測った値との数値照合が入っています。

## ライセンス

MIT。アルゴリズムの実装は PythonRobotics（Copyright (c) 2016 - now Atsushi Sakai and other contributors、MIT）に由来します。[LICENSE](LICENSE) を参照してください。
