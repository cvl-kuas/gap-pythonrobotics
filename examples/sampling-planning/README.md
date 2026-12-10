# sampling-planning の動作例

[English](README.en.md) | 日本語

サンプリングベースの経路計画ツール 12 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/sampling-planning/make.py`）。ツールの引数と注意点は [`tools/sampling-planning/SKILL.md`](../../tools/sampling-planning/SKILL.md) にあります。

障害物は円 `[x, y, radius]` で渡します（`prm` だけは点 `[x, y]`）。格子はなく、連続空間で計画します。乱数を使うので、**`seed` を渡さないと呼ぶたびに経路が変わります**。この例ではすべての呼び出しに `seed` を渡しています。

```python
out = ctx.tool("sampling-planning.rrt_star",
               start=[0.0, 0.0], goal=[6.0, 10.0],
               obstacles=[[5, 5, 1], [3, 6, 2], ...],   # 円 [x, y, radius]
               bounds=[-2, -2, 15, 15], expand_dis=1.0, robot_radius=0.8, seed=0)
# {"found": True, "path": [[0.0, 0.0], ...], "length": 28.6, "iterations": 236, "reason": "ok"}
```

なお、どのツールも探索木そのものは返さないので、木が伸びていく様子の動画はありません。図に描いているのは返された経路だけです。

## 点ロボットの計画 6 通り

`rrt`（`sampler="uniform" | "sobol"`）/ `rrt_star` / `informed_rrt_star` / `batch_informed_rrt_star`

![6 通りの設定、各 5 seed](img/point_planners.png)

PythonRobotics の `rrt.py` の場面（半径 0.8 m の円形ロボット）です。濃い灰色が障害物、薄い灰色が `robot_radius` だけ膨らませた範囲です。太線が `seed=0`、細線が `seed=1`〜`4` の経路で、題に `seed=0` の経路長と使ったサンプル数（`iterations`）、5 つの seed の成否と経路長の幅を出しています。

- `rrt` は最初に見つかった経路をそのまま返します。速いですが、seed によって 22.6〜40.7 m とばらつき、通る側も変わります。
- `rrt(sampler="sobol")` は準乱数でまんべんなくサンプルするので、seed を変えても経路がほとんど変わりません（35.8〜36.8 m）。
- `rrt_star` は木をつなぎ直して短くします。既定は最初の経路で止まり、300 回・1 m 刻みではこの場面を 5 seed 中 3 つしか解けません。`max_iter=1000, search_until_max_iter=True` にすると 5 つとも解けますが、seed によってはまだ遠回り側の経路（31.3 m）が残ります。
- `informed_rrt_star` は経路が見つかったあと、それより短くなり得る楕円の中だけをサンプルします。1000 回で 5 seed とも 19.2〜19.9 m に揃います。経路長が大事で回数をかけられるときに使います。
- `batch_informed_rrt_star`（BIT\*）は既定の 300 回で 20.3〜20.8 m と、少ない回数で近い長さになります。ただしこの場面では 5 seed 中 1 つが `found: False` でした。

`found: False` は「予算内に見つからなかった」という意味で、経路が存在しない証明ではありません。`max_iter` を増やすか seed を変えて確かめてください。`rrt_star` の `expand_dis` の既定値は 30 m（100 m 級の場面向け）なので、10〜20 m の場面では上の例のように 1.0 程度を渡します。

## BIT\* の既定と `variant="upstream"`

`batch_informed_rrt_star`（`variant="bit_star" | "upstream"`）

![BIT* の 2 つの変種](img/bit_star_variants.png)

PythonRobotics の `batch_informed_rrt_star.py` の場面、`seed=4` です。既定の `"bit_star"` は論文どおりの BIT\*（辺のつなぎ直し・枝刈り・ゴールの再接続あり）で、`max_iter` を増やすと経路は短くなる一方です。予算 80 では 31.0 m の遠回りですが、120 で 10.0 m、300 で 9.28 m になります（直線距離は 8.94 m）。`"upstream"` は上流の簡略版を再現するもので、最初に見つけた経路が最終結果になり、この seed では予算をいくら増やしても 31.27 m のままです。上流と数値を突き合わせる目的以外では既定を使ってください。

## PRM と経路の平滑化

`prm` / `smooth_path`

![smooth_path の効果](img/prm_smoothing.png)

`smooth_path` は折れ線上の 2 点をランダムに選び、障害物に当たらなければ直線でつなぎ直します。左は `rrt` の経路（40.7 m）が 25.4 m になった例です。端点は変わらず、角を丸めることもしません。木を使う計画ツールでは `smooth=True` を渡せば同じ処理が中で行われます。

右は `prm` です。障害物を点（壁をサンプルした点や lidar の反射点）で受け取り、ランダムな点を結んだロードマップ上を Dijkstra で探索します。`prm` には `smooth` 引数がないので、障害物の点を半径 0 の円 `[x, y, 0]` として `smooth_path` に渡しています（124.0 m → 114.4 m）。

```python
road = ctx.tool("sampling-planning.prm", start=[10, 10], goal=[50, 50],
                obstacles=points, robot_radius=5.0, seed=0)
short = ctx.tool("sampling-planning.smooth_path", path=road["path"],
                 obstacles=[[x, y, 0.0] for x, y in points], robot_radius=5.0, seed=0)
```

`smooth_path` は衝突している入力を直しません。結果の `collision_free` を確認してください。

## LQR による操舵と LQR-RRT\*

`lqr_planner` / `lqr_rrt_star`

![LQR の軌道と LQR-RRT*](img/lqr.png)

左は障害物なしの `lqr_planner` を 3 つのゴールに対して呼んだものです。上流の線形モデルでは最初の 1 歩で x が y の誤差とほぼ同じだけ動くため、ゴールが (6, 7) なら一度 (-1.6, 7.0) へ振れてから戻ります。返る点は 4〜5 個で、1 歩が数 m あります。`riccati="upstream"` は上流の Riccati 反復の誤り（要素ごとの積）を再現するもので、ゲインが `[0, 0.05]` になります（既定は `[0.0033, 0.1003]`）。どちらもゴールには着きます。

右の `lqr_rrt_star` はこの軌道を辺に使う RRT\* です。辺が横に大きく振れるので、経路は (12, 6) 付近まで行ってからゴールへ戻っています。最短経路が欲しいだけなら `rrt_star` を使ってください。`variant="upstream"` は上流の木（辺を 1 歩あたり 5 点でしか検査しない）を再現する比較用で、この seed では既定とほぼ同じ経路になりました。

## 車両型ロボット：Dubins と Reeds-Shepp

`rrt_dubins` / `rrt_star_dubins` / `rrt_star_reeds_shepp`

![車両型の 3 種](img/car_planners.png)

姿勢 `[x, y, yaw]` から姿勢へ、曲率 `curvature`（既定 1.0、最小旋回半径 1 m）以下の経路を返します。`path` のほかに各点の向き `yaw` が返り、図の四角はそれを使って描いた車体です。

- `rrt_dubins` と `rrt_star_dubins` は前進だけです。`rrt_star_dubins` のほうが遅い代わりに短くなります（この例では 23.0 m と 22.0 m）。
- `rrt_star_reeds_shepp` は後退も使います。`directions` が 1 なら前進、-1 なら後退です。右図では障害物の間のゴールに、上から後退（橙）で入っています。

経路は `bounds` の外に出ません（`stay_in_bounds=True`）。Dubins 曲線は外へ膨らみやすいので、開始点とゴールの周りに旋回半径ぶんの余白を取ってください。

### `yaw_check="upstream"`

![ゴールの向きが pi の場合](img/yaw_check.png)

同じ場面でゴールの向きだけを pi（左向き）にして、`rrt_dubins` を `max_iter=100` で 5 つの seed について呼びました。既定の `"wrapped"` は 3 つの seed で経路を返します。`"upstream"` は上流の不具合（向きの差を ±pi に折り返さずに比べる）を再現するもので、向き pi のゴールには決して到達せず、5 つとも `found: False` です。上流の結果を再現したいとき以外は既定のままにします。

## 追従シミュレーションつきの計画：Closed-loop RRT\*

`closed_loop_rrt_star`

![走行のシミュレーション](img/closed_loop.gif)

Reeds-Shepp RRT\* で作った経路の候補を、pure pursuit で車両モデルに追従させ、障害物に当たらずゴールに着いたもののうち最も速いものを返します。返る `path` は計画ではなく**シミュレーションで走った軌跡**で、`time`、`v`、`steer`、`accel` が点ごとに付きます。追従した計画は `reference_path` です（動画の灰色の破線）。動画では前進中の車体を青、後退中を橙で描いています。

![候補の選び方と速度・舵角](img/closed_loop.png)

`candidates` は走らせる候補の集合です。既定の `"all"` はゴールに届く曲線を持つすべての木のノードを候補にします。`"upstream"` は上流と同じ候補だけを走らせます。この例（`max_iter=40, seed=4`）では `"all"` が 14.90 s、`"upstream"` が 16.95 s の走行を返しました。右の速度のグラフで負の区間が後退です。車両モデルは `curvature=1.0` より少し大回りなので、走った軌跡は計画（破線）と完全には重なりません。SKILL.md にあるとおり、seed によっては「どの計画も追従できなかった」という理由で `found: False` になります。実機の追従には `path-tracking` を使ってください。

## GaP のグラフ：前進だけで駐車を試み、だめなら後退を許す

2 台の駐車車両（円）の間の枠に、頭を通路側に向けて止める場面です。前進だけの `rrt_star_dubins`（`forward`）をまず呼び、`found` が `False` なら後退を許す `rrt_star_reeds_shepp`（`reversing`）に分岐します。ツールは「経路なし」を例外ではなく `found: False` で返すので、条件分岐にそのまま使えます。結果ごとにサブグラフの出口（`forward_only` / `with_reversing` / `no_path`）を分け、例外は `on_error` で `error` 出口に流します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
sg = Subgraph(name="park_sg")
sg.add_node("forward", type="tool", tool="sampling-planning.rrt_star_dubins",
            inputs={**PARK, "max_iter": 150})
sg.add_node("reversing", type="tool", tool="sampling-planning.rrt_star_reeds_shepp",
            inputs={**PARK, "max_iter": 60})
sg.add_exit("forward_only"); sg.add_exit("with_reversing"); sg.add_exit("no_path")
sg.set_on_error("error")
sg.add_conditional_edges("forward",   {"True": "forward_only",   "False": "reversing"}, router_field="found")
sg.add_conditional_edges("reversing", {"True": "with_reversing", "False": "no_path"},   router_field="found")
# 上位のワークフローはサブグラフの出口で分岐する
wf.add_conditional_edges("park", {"forward_only": "done", "with_reversing": "done",
                                  "no_path": "abort", "error": "abort"}, router_field="exit")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）です。

<!-- mermaid:park_with_fallback -->
```mermaid
flowchart LR
  subgraph wf__park["park — subgraph park_sg"]
    direction LR
    park_sg__forward["forward<br/><i>sampling-planning.rrt_star_dubins</i>"]
    park_sg__forward_only(("forward_only"))
    park_sg__reversing["reversing<br/><i>sampling-planning.rrt_star_reeds_shepp</i>"]
    park_sg__with_reversing(("with_reversing"))
    park_sg__no_path(("no_path"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> park_sg__forward
  wf__park -- "forward_only" --> wf__done
  wf__park -- "with_reversing" --> wf__done
  wf__park -- "no_path" --> wf__abort
  wf__park -- "error" --> wf__abort
  park_sg__forward -- "True" --> park_sg__forward_only
  park_sg__forward -- "False" --> park_sg__reversing
  park_sg__reversing -- "True" --> park_sg__with_reversing
  park_sg__reversing -- "False" --> park_sg__no_path
```
<!-- /mermaid:park_with_fallback -->

`gap run examples/sampling-planning/graph --skills .` で実行した結果です。この枠には下（`bounds` の外）からしか前進で入れないので、`forward` は 150 回の予算内で経路を見つけられず `found: False` を返し、`reversing` に分岐しました（上の図で塗られているノード）。`reversing` は 7.0 m の経路を返し、通路で向きを変えてから後退（橙）で枠に入ります。

![グラフの実行結果](img/graph_result.png)

![後退で枠に入る様子](img/graph_result.gif)
