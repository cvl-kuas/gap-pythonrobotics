# 動作例

[English](README.en.md) | 日本語

各バンドルのアルゴリズムの動作例と、それらを GaP のグラフとして組み立てる例です。図と動画はすべて、各フォルダの `make.py` が**登録済みのツールを実際に呼び出して**生成しています（作図用の作り物のデータはありません）。

```bash
pip install matplotlib pillow          # 例の作図にだけ必要（ツール本体は不要）
python examples/grid-planning/make.py  # img/ と graph/ を作り直す
```

## バンドル別の例

| フォルダ | 内容 |
|---|---|
| [navigation](#gap-のグラフはどう作られるか) | 計画スキル＋追従ツールをつないだグラフ（このページで解説） |
| [grid-planning](grid-planning/) | A\* などの格子探索、D\* / D\* Lite、Flow Field、Bug、ポテンシャル場 |
| [sampling-planning](sampling-planning/) | RRT 系、BIT\*、Dubins / Reeds-Shepp つき RRT\*、LQR-RRT\*、Closed-loop RRT\*、PRM |
| [roadmap-planning](roadmap-planning/) | Visibility / Voronoi Road Map |
| [coverage-planning](coverage-planning/) | Grid Sweep、Wavefront、Spiral STC |
| [spacetime-planning](spacetime-planning/) | Space-Time A\*、SIPP、優先度付き複数ロボット計画 |
| [vehicle-planning](vehicle-planning/) | Hybrid A\*、Model Predictive Trajectory Generator、State Lattice |
| [trajectory-generation](trajectory-generation/) | Frenet Optimal Trajectory、η³ 軌道、DMP、Elastic Bands、PSO |
| [curve-paths](curve-paths/) | スプライン、ベジェ、クロソイド、Dubins、Reeds-Shepp |
| [path-tracking](path-tracking/) | Pure pursuit、Stanley、LQR、MPC、C/GMRES、DWA |
| [localization](localization/) | EKF、UKF、CKF、EnKF、パーティクルフィルタ、ヒストグラムフィルタ、GPS/IMU 融合 |
| [mapping](mapping/) | 格子地図、距離場、NDT、クラスタリング、形状フィッティング |
| [slam](slam/) | ICP、EKF SLAM、FastSLAM、グラフベース SLAM |
| [arm-kinematics](arm-kinematics/) | 2 リンク / N リンク IK、DH パラメータ、関節空間計画 |
| [dynamics-control](dynamics-control/) | 倒立振子、クアッドロータ、ロケット着陸、二足歩行 |
| [mission-planning](mission-planning/) | 状態機械、ビヘイビアツリー |

どのフォルダも同じ構成です。

```
examples/<bundle>/
├── README.md        解説（図・動画つき）
├── README.en.md     同じ解説の英語版
├── make.py          図・動画・グラフを生成するスクリプト
├── img/             生成された PNG / GIF
└── graph/           gap.builder で組んだグラフ（workflow.json と scripts/）
```

[`common/ex.py`](common/ex.py) が共通の道具です。`ex.call()` はグラフのノードと同じ経路（`ToolRegistry`）でツールを呼び、`ex.run_graph()` は `gap run` でグラフを実行し、`ex.draw_graph()` / `ex.embed_mermaid()` は `workflow.json` を図にします。

## GaP のグラフはどう作られるか

GaP では、ロボットの動作手順を**型付きのグラフ（`workflow.json`）**として表します。このレジストリのツールはそのグラフのノードになります。

```mermaid
flowchart LR
  subgraph registry["このレジストリ"]
    tool["tools/&lt;bundle&gt;/tools.py<br/>@tool つきの関数"]
    skillmd["SKILL.md<br/>説明・使いどころ・注意点"]
    script["skills/&lt;bundle&gt;/scripts/*.py<br/>run(ctx, ...)"]
  end
  subgraph author["グラフを書く 3 つの方法"]
    gen["gap generate<br/>（LLM が指示文から生成）"]
    builder["gap.builder<br/>（Python で組む）"]
    hand["JSON を手書き"]
  end
  wf["workflow.json<br/>+ scripts/"]
  val["検証<br/>構造・型・参照"]
  run["gap run<br/>実行"]
  trace["trace/<br/>各ノードの入出力"]
  skillmd --> gen
  tool --> builder
  script --> builder
  gen --> wf
  builder --> wf
  hand --> wf
  wf --> val --> run --> trace
  tool -. "ノードから呼ばれる" .-> run
```

- **ツール**（`@tool` つきの関数）は、状態を持たない型付き関数です。引数と戻り値の型からスキーマが作られ、グラフの検証に使われます。
- **`SKILL.md`** はバンドルの説明書です。`gap generate` の LLM はこれを読んで、どのツールをどうつなぐかを決めます。
- **グラフの書き方は 3 通り**ありますが、できあがるもの（`workflow.json` と `scripts/`）と、その後の検証・実行は同じです。このフォルダの例は、LLM の認証情報なしで再現できるよう、すべて `gap.builder` で組んでいます。

### グラフの部品

| 部品 | 役割 | 例 |
|---|---|---|
| `tool` ノード | ツールを 1 回呼ぶ | `path-tracking.simulate` |
| `script` ノード | Python スクリプトの `run(ctx, ...)` を呼ぶ。中で `ctx.tool()` を何度でも呼べる | スキルの正規スクリプト、フィルタを繰り返す処理 |
| サブグラフ | ノードのまとまり。スキル 1 つ分の仕事に対応し、**出口（exit）の名前**で結果を表す | `arrived` / `stalled` |
| 辺 | 制御の流れ。条件つきの辺は、ノードの出力の 1 項目（`router_field`）の値で行き先を決める | `reached_goal` が `True` なら `arrived` |
| `$ref` | データの流れ。あるノードの出力の項目を、別のノードの入力に渡す | `{"$ref": "plan.path"}` |
| `on_error` | サブグラフ内のどこかで例外が出たときの出口 | `no_path` |
| `end` ノード | グラフ全体の終了（成功／失敗） | `done` / `abort` |

### 例：経路を計画して走らせる

[`navigation/make.py`](navigation/make.py) は、次の 2 ノードからなるグラフを組みます。

1. **`plan`**（`script` ノード）— [`planning-planar-paths`](../skills/planning-planar-paths/) スキルの正規スクリプトを実行します。スクリプトの中で `grid-planning.theta_star` と `curve-paths.cubic_spline` を `ctx.tool()` で呼び、滑らかな経路を返します。経路がなければ `PlanningFailed` を送出します。
2. **`drive`**（`tool` ノード）— `path-tracking.simulate` が、その経路を Stanley 制御で走らせます。

```python
from gap.builder import Ref, Subgraph, Workflow

sg = Subgraph(name="navigate_sg", skill="planning-planar-paths")
sg.add_node("plan", type="script", script="scripts/plan_smooth_path.py",
            inputs={"start": START, "goal": GOAL, "obstacles": OBSTACLES,
                    "resolution": 1.0, "robot_radius": 2.5, "planner": "theta_star"})
sg.add_node("drive", type="tool", tool="path-tracking.simulate",
            inputs={"controller": "stanley",
                    "path": Ref("plan.path"), "yaw": Ref("plan.yaw"),     # データの流れ
                    "target_speed": 3.0, "wheelbase": 1.2})
sg.add_exit("arrived")
sg.add_exit("stalled")
sg.set_on_error("no_path")                       # 例外はこの出口へ
sg.add_edge("START", "plan")
sg.add_edge("plan", "drive")
sg.add_conditional_edges("drive", {"True": "arrived", "False": "stalled"},
                         router_field="reached_goal")   # 出力の値で分岐

wf = Workflow(name="navigate")
wf.add_subgraph(sg)
wf.add_node("navigate", type="subgraph", ref="navigate_sg")
wf.add_node("done", type="end", status="success")
wf.add_node("abort", type="end", status="failure")
wf.add_edge("START", "navigate")
wf.add_conditional_edges("navigate", {"arrived": "done", "stalled": "abort", "no_path": "abort"},
                         router_field="exit")
wf.save("graph/workflow.json")                   # 保存時に構文と構造を検証
```

保存された [`navigation/graph/workflow.json`](navigation/graph/workflow.json) を図にしたものです。実線が制御の流れ、点線がデータの流れ（`$ref`）で、塗られたノードが実際に実行されたものです。

![navigate グラフ](navigation/img/graph.png)

同じ内容の Mermaid 図（`workflow.json` から自動生成）：

<!-- mermaid:navigate -->
```mermaid
flowchart LR
  subgraph wf__navigate["navigate — subgraph navigate_sg"]
    direction LR
    navigate_sg__plan[/"plan<br/><i>scripts/plan_smooth_path.py</i>"/]
    navigate_sg__drive["drive<br/><i>path-tracking.simulate</i>"]
    navigate_sg__arrived(("arrived"))
    navigate_sg__stalled(("stalled"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> navigate_sg__plan
  wf__navigate -- "arrived" --> wf__done
  wf__navigate -- "stalled" --> wf__abort
  wf__navigate -- "no_path" --> wf__abort
  navigate_sg__plan --> navigate_sg__drive
  navigate_sg__drive -- "True" --> navigate_sg__arrived
  navigate_sg__drive -- "False" --> navigate_sg__stalled
  navigate_sg__plan -. "path" .-> navigate_sg__drive
  navigate_sg__plan -. "yaw" .-> navigate_sg__drive
```
<!-- /mermaid:navigate -->

実行は通常のグラフと同じです。ロボットをつながない「ツールのみ」の実行になります。

```bash
gap run examples/navigation/graph --skills .
```

実行すると `trace/` に各ノードの入出力が残ります。下の図は、そのトレースから `plan` と `drive` の出力を読んで描いたものです。Theta\* の折れ点（灰色）を 3 次スプライン（橙）でつなぎ、車両がそれを追従しています（青）。

![計画と走行の結果](navigation/img/result.png)

![走行の様子](navigation/img/drive.gif)

**失敗時の分岐**も同じグラフで表せます。ゴールを障害物の輪の中に置くと、`plan` のスクリプトが `PlanningFailed` を送出し（赤）、`drive` は実行されず、サブグラフは `on_error` の出口 `no_path` から `abort` へ進みます。

![経路がない場合の分岐](navigation/img/graph_blocked.png)

### LLM にグラフを書かせる場合

`gap generate` は、指示文とレジストリの `SKILL.md` を LLM に渡し、同じ形式の `workflow.json` を生成します（コーディネータ → サブグラフごとのエージェント → 検証と修正のループ）。

```bash
gap registry add gap-pythonrobotics .
export OPENROUTER_API_KEY=...
gap generate "倉庫の入口から棚 B まで障害物を避けて移動する" --out my_graph
gap run my_graph
```

この環境には LLM の認証情報がないため、`gap generate` は実行していません。このフォルダのグラフはすべて `gap.builder` で組んだものです。

### このレジストリでグラフを組むときの注意

- **経路なし・未収束は例外ではなく出力の項目で返ります**（`found`、`reached_goal`、`converged` など）。条件つきの辺の `router_field` にそのまま使えます。真偽値はキー `"True"` / `"False"` で分岐します。
- **ステップ型のツール**（フィルタの 1 ステップ、制御の 1 周期など）は、`script` ノードの中でループして呼びます。1 ステップを 1 ノードにはしません。
- **サブグラフをまたぐデータは、GaP に登録された型名でしか宣言できません**（`float`、`int`、`str`、`bool` と、`Se3Pose` などのマニピュレーション向けの型）。平面経路 `[[x, y], ...]` のようなリストに合う型は登録されていないため、リストの受け渡しは 1 つのサブグラフの中に収めるか、`script` ノードにまとめています。
