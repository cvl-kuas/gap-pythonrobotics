# vehicle-planning の動作例

[English](README.en.md) | 日本語

車のように最小旋回半径のあるロボット向けの計画ツール 4 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/vehicle-planning/make.py`）。ツールの引数と注意点は [`tools/vehicle-planning/SKILL.md`](../../tools/vehicle-planning/SKILL.md) にあります。

姿勢 `[x, y, yaw]` はすべて**後輪軸の中心**です。車体はそこから前へ `front_length`、後ろへ `rear_length`、左右へ `width / 2` の長方形として扱われます。

## Hybrid A\*：障害物の間を、切り返しも使って走る

`hybrid_a_star`

```python
out = ctx.tool("vehicle-planning.hybrid_a_star",
               start=[10.0, 10.0, 1.57], goal=[50.0, 50.0, -1.57],
               obstacles=walls,                    # [[x, y], ...] 壁も点で渡す
               xy_resolution=2.0, yaw_resolution=0.26)
# {"found": True, "path": [[10.0, 10.0], ...], "yaw": [...], "directions": [1, 1, ..., -1],
#  "length": 123.0, "cost": 283.1, "expanded": 32, "reason": "ok"}
```

![Hybrid A* の経路を走る車](img/hybrid_a_star.gif)

PythonRobotics のデモと同じ、仕切り壁が 2 枚ある 60 m 四方の部屋です。返ってきた `path` と `yaw` に沿って車体の長方形（既定は幅 2 m、後輪軸から前 3.3 m・後ろ 1 m）を動かしています。経路は 123 m で、ゴール姿勢（下向き）に合わせるため、最後はゴールの横を通り過ぎてから後退で入ります（`directions` が −1 の区間）。探索は重み付きの貪欲なものなので、経路は走行可能で衝突しませんが最短ではありません。

![切り返し・車庫入れ・狭い隙間](img/hybrid_a_star_scenes.png)

青の実線が前進、赤の破線が後退、灰色の枠が途中の車体です。

- 左：U ターンできない幅 20 m の部屋で向きを 180° 変える例です。前進で右に振り、後退して切り返します（23.0 m）。`path` は切り返し点で `directions` の符号が変わるので、追従制御に渡すときはそこで分割します。
- 中央：駐車枠（点の列 2 本）に後ろ向きで入る例です（17.4 m）。左と中央はどちらも `expanded` が 1 です。開始姿勢から Reeds-Shepp 曲線でゴールへ直接つなげられたため、格子の探索はほとんど行われていません。
- 右：幅 2 m の隙間です。幅 0.8 m の小型ロボット（`wheelbase`、`width`、`front_length`、`rear_length`、`max_steer` を指定）は通り抜けます（13.5 m）。既定の幅 2 m の車（点線の枠）は通れず、`max_expansions=400` で打ち切られて `found: False`（`reason: "no path within max_expansions=400"`）を返します。

経路がない場合は例外ではなく `found: False` と理由が返ります。車は `obstacles` の外接長方形の外へ出られないので、地図の外周も点で渡します。障害物は点なので、壁は `width` 以下の間隔で並べます。探索時間は地図の広さと分解能で急に増えるため、上限が必要なら `max_expansions` を指定します。

## 目標姿勢への 1 本の軌道

`trajectory_generator`

![目標姿勢への軌道と操舵角](img/trajectory_generator.png)

車両の原点（向きは +x）から目標姿勢 `[x, y, yaw]` まで、自転車モデルで走れる軌道を 1 本求めます。返る `params` は `[s, km, kf]`、つまり経路長と、経路の中央・終端での**操舵角**（rad）です。名前に反して曲率ではありません（曲率は `tan(k) / wheelbase`）。

- 左と中央：6 つの目標と、それぞれの操舵角です。操舵角には上限が掛かりません。橙の `[5, 2, π/2]` では終端の操舵角が 0.67 rad（約 39°）に達しているので、車両の限界は `params` を見て自分で確認します。
- 軌道は目標に `cost_threshold`（既定 0.1）以内で届いた時点で収束とみなされ、ぴったりは一致しません。
- 最適化は局所的なニュートン法です。赤の × 印 `[3, 5, π/2]` のように近くで大きく向きを変える目標は、既定の初期値では収束せず `converged: False` を返します（この例では 100 回反復して打ち切り）。車両の後ろにある目標も同様です。`initial_params` に近い値を渡すと改善します。
- 右：同じ目標 `[10, 3, 0]` でも、出発時の操舵角 `k0` によって軌道が変わります。右に切った状態（`k0 = −0.3`）からは、いったん右へ膨らんでから目標へ向かいます。

## 状態格子：走行可能な候補軌道の束

`state_lattice`（`mode="uniform_polar" | "biased_polar" | "lane"`）

```python
fan = ctx.tool("vehicle-planning.state_lattice", mode="uniform_polar", nxy=5, nh=3, d=20.0)
# {"paths": [{"target": [x, y, yaw], "params": [s, km, kf], "path": [...], "yaw": [...]}, ...],
#  "n_requested": 15, "n_converged": 15}
```

![3 通りの終端姿勢の取り方](img/state_lattice.png)

終端姿勢（黒点）を複数取り、それぞれへの軌道を `trajectory_generator` と同じ方法で求めて、車両座標系でまとめて返します。コスト地図で採点して 1 本を選ぶ、という局所計画の候補集合として使います。

- `uniform_polar`：距離 `d` の円弧上に `nxy` 点を等間隔に取り、各点で `nh` 通りの向きを試します（5 × 3 = 15 本）。
- `biased_polar`：`goal_angle`（ここでは 30°）の方向に点を密に取ります。上流の取り方の癖をそのまま残しているので、`nxy=30`、`nh=2` で 60 本ではなく 58 本になります。
- `lane`：車線の中心 `l_center` と幅 `l_width` に合わせて、横方向に並んだ終端を取ります。

収束しなかった目標は結果から除かれるだけなので、`n_converged` と `n_requested` を比べて確認します。

## 初期値の表を作る

`lookup_table`

![表と、表を使った状態格子](img/lookup_table.png)

`state_lattice` は各目標の初期値を表から引きます。組み込みの表は既定の車両（ホイールベース 1 m）で作られたものなので、車両が大きく違うと収束しない目標が出ます。左は `lookup_table(wheelbase=0.3)` が作った表（81 行）で、矢印が各行の到達姿勢、色が経路長です。ホイールベース 0.3 m の車両で `uniform_polar` の 15 本を求めると、組み込みの表では 12 本しか収束せず（中央の図。上側、つまり左前方の終端への 3 本が欠ける）、作った表を `lookup_table=` に渡すと 15 本すべて収束します（右）。

表は行 `[x, y, yaw, s, km, kf]` の並びです。`x_values`、`y_values`、`yaw_values` で、使いたい距離の範囲に合わせて作ります。

## GaP のグラフ：状態格子で近づき、Hybrid A\* で車庫に入れる

4 つのツールのうち 3 つをつないだグラフです。

1. `table`：この車両（ホイールベース 2 m）と距離（4〜10 m）に合わせた表を `lookup_table` で作ります。
2. `approach`：スクリプトノードです。1 ステップごとに `ctx.tool("vehicle-planning.state_lattice", mode="biased_polar", ...)` を経由点の方向へ向けて呼び、候補を世界座標に直して障害物との距離を調べ、操舵角が 0.6 rad を超えるものと衝突するものを捨て、残りのうち終端が経由点に最も近い 1 本を終端まで走ります。その終端の操舵角 `kf` が次のステップの `k0` になります。経由点から 3 m 以内に入れば `reached: True` です。
3. `park`：`approach` が終わった姿勢（`Ref("approach.pose")`）から駐車枠の姿勢まで、`hybrid_a_star` で経路を求めます。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で組んでいます。

```python
sg.add_node("table", type="tool", tool="vehicle-planning.lookup_table",
            inputs={"wheelbase": 2.0, "x_values": [4.0, 6.0, 8.0, 10.0],
                    "y_values": [0.0, 2.0, 4.0, 6.0], "yaw_values": [-0.8, -0.4, 0.0, 0.4, 0.8]})
sg.add_node("approach", type="script", script="scripts/approach.py",
            inputs={"start": [4.0, 12.0, 0.0], "waypoint": [27.0, 12.0], "obstacles": obstacles,
                    "lookup_table": Ref("table.table"), "wheelbase": 2.0})
sg.add_node("park", type="tool", tool="vehicle-planning.hybrid_a_star",
            inputs={"start": Ref("approach.pose"), "goal": bay, "obstacles": obstacles,
                    "xy_resolution": 1.0, "max_expansions": 3000, **car})
sg.add_conditional_edges("approach", {"True": "park", "False": "stuck"},             router_field="reached")
sg.add_conditional_edges("park",     {"True": "parked", "False": "no_parking_path"}, router_field="found")
```

スクリプトは [`graph/scripts/approach.py`](graph/scripts/approach.py) です。保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:approach_and_park -->
```mermaid
flowchart LR
  subgraph wf__drive["drive — subgraph park_sg"]
    direction LR
    park_sg__table["table<br/><i>vehicle-planning.lookup_table</i>"]
    park_sg__approach[/"approach<br/><i>scripts/approach.py</i>"/]
    park_sg__park["park<br/><i>vehicle-planning.hybrid_a_star</i>"]
    park_sg__parked(("parked"))
    park_sg__no_parking_path(("no_parking_path"))
    park_sg__stuck(("stuck"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> park_sg__table
  wf__drive -- "parked" --> wf__done
  wf__drive -- "no_parking_path" --> wf__abort
  wf__drive -- "stuck" --> wf__abort
  wf__drive -- "error" --> wf__abort
  park_sg__table --> park_sg__approach
  park_sg__approach -- "True" --> park_sg__park
  park_sg__approach -- "False" --> park_sg__stuck
  park_sg__park -- "True" --> park_sg__parked
  park_sg__park -- "False" --> park_sg__no_parking_path
  park_sg__table -. "table" .-> park_sg__approach
  park_sg__approach -. "pose" .-> park_sg__park
```
<!-- /mermaid:approach_and_park -->

`gap run examples/vehicle-planning/graph --skills .` で実行した結果です。`table` は 80 個の目標のうち 68 個が収束しました。`approach` は 3 ステップで経由点（橙の菱形）の近くに着き、`reached: True` を返しています。灰色の細線が各ステップで返ってきた候補（22、24、22 本）で、そのうち操舵角と衝突の条件を満たしたのは 4、9、7 本でした。緑が実際に走った経路で、正面の柱を左によけています。`park` は `found: True` で、15.1 m の経路のうち後半を後退で駐車枠に入ります。

![グラフの実行結果](img/graph_result.png)

![2 つの段階を通して走る車](img/graph_run.gif)

`approach` の経路選択は「終端が経由点に最も近い候補」を選ぶだけの単純なもので、行き止まりでは候補がなくなり `reached: False`（`stuck` 出口）で終わります。広い範囲の経路探索には `hybrid_a_star` や `grid-planning` を使い、状態格子はその経路に沿った局所計画に使うのが普通の組み合わせです。
