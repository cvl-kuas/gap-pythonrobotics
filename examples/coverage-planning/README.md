# coverage-planning の動作例

[English](README.en.md) | 日本語

領域全体を塗りつぶすように走る経路（カバレッジ経路）を作るツール 3 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/coverage-planning/make.py`）。ツールの引数と注意点は [`tools/coverage-planning/SKILL.md`](../../tools/coverage-planning/SKILL.md) にあります。

どのツールも経路のほかに、空きセルのうち何割を通ったか（`coverage_ratio`）を返します。乱数は使わないので、同じ引数なら結果は毎回同じです。

```python
out = ctx.tool("coverage-planning.wavefront",
               grid=grid,                        # grid[ix][iy]、0.5 以上が障害物
               start=[10.0, 0.0], goal=[10.0, 40.0],
               resolution=1.0, origin=[0.0, 0.0])   # origin はセル (0, 0) の中心
# {"found": True, "path": [[x, y], ...], "cells": [[ix, iy], ...], "length": 1023.7,
#  "n_free": 1008, "n_covered": 1008, "coverage_ratio": 1.0, "reason": "ok"}
```

`resolution` はロボット（または作業具）の幅に合わせます。セルを 1 回通ればそのセルを塗れる、という前提だからです。

## 多角形の往復走行：Grid Sweep

`grid_sweep`

![多角形を往復で塗りつぶす](img/grid_sweep.gif)

穴のない多角形の内側を、芝刈り機のように往復して塗りつぶします。走行線は多角形の最も長い辺に平行で、`resolution` おきに並びます。動画は PythonRobotics のデモの多角形を `resolution=5` で呼んだ結果で、薄い帯は走った跡を太く描いたものです（帯の幅は目安です）。

![向きの指定と凹んだ多角形](img/grid_sweep.png)

線の色は走る順番を表し、濃い紫が最初、黄色が最後です。左の 2 枚は同じ多角形で `moving_direction` と `sweeping_direction` を変えたもので、どちらの端から始めてどちらへ進むかが変わります。この 2 つは最長辺に対する ±1 であって、世界座標の向きではありません。右の 2 枚は凹みのある多角形です。どちらも `coverage_ratio` は 100 % ですが、`sweeping_direction` によって経路長が 1609 m と 1720 m で違います。

経路の点は多角形の境界から 1 セル内側までです。SKILL.md にあるとおり、凹んだ多角形では塗り残しが出ることがあるので `coverage_ratio` を確認してください。

## 占有格子を塗りつぶす：Wavefront と Spiral-STC

`wavefront` / `spiral_spanning_tree`

![同じ地図を 2 つの方法で塗りつぶす](img/grid_coverage.gif)

PythonRobotics が画像で配っている地図（灰色が障害物）を両方のツールに渡したものです。緑の丸が開始セル、赤い四角が経路の最後のセルです。

- `wavefront` は開始セルからゴールセルまで走りながら、ゴールから届く空きセルをすべて通ります。開始と終了の場所を指定したいときに使います。
- `spiral_spanning_tree` は開始セルに戻ってくる閉じた巡回路を返し、同じセルを 2 度通りません。充電台に戻る掃除ロボットのような用途に向きます。

### Wavefront の変換の種類と行き止まりの扱い

![transform_type と backtracking](img/wavefront.png)

左の 2 枚は別の地図で `transform_type` を変えたものです（色は走る順番で、濃い紫が最初です）。`"distance"` はゴールまでのコストだけ、`"path"`（既定）はそれに障害物までの距離の項（重み `alpha`）を足した値を使って進む先を決めます。この地図ではどちらも 1024 セルすべてを通り、経路長は 1035 m と 1041 m でした。通る順番は一部で違っています。

右の 2 枚は動画と同じ地図の一部を拡大したものです。行き止まりに入ると、まだ通っていないセルまで移動する必要があります。既定の `backtracking="connected"` は空きセルを通ってつなぐので、経路は必ず隣のセルへ進みます。`"upstream"` は上流と同じく次のセルへ飛ぶので、1 セルより長い移動が 1 か所あり（赤）、障害物の角をかすめています。実機に渡す経路には既定を使ってください。

`wavefront` は 8 方向に動くので、斜めの移動が障害物セルの角をかすめることがあります。障害物はあらかじめロボットの半径ぶん膨らませておきます。また、ゴールを踏んだ時点で止まるので、ゴールは隅や行き止まりに置きます。

### Spiral-STC の全域木と巡回路

![全域木とその周りを回る経路](img/spiral_spanning_tree.png)

`spiral_spanning_tree` はセルを 2×2 ずつまとめた「メガセル」の全域木（左、`edges`）を作り、その木の周りを一周します（中央、`path`）。木の辺をまたがないので、同じセルを 2 度通らない閉じた経路になります。この地図では 1008 セルすべてを通り、長さは 1008 m です。

右は開始セル付近の拡大です。`tour="upstream"` は上流の経路を再現するもので、開始セルの隣から始まって輪を閉じる手前で終わり（赤の丸から四角まで）、1008 セルのうち 1006 セルしか通らず、4 セルを 2 度通ります。既定の `"circumnavigate"` は開始セルから始まり開始セルで終わります。

2×2 のメガセルが丸ごと空いていないと塗れないので、障害物の縁が 2×2 の区切りに合わない地図では塗り残しが出ます（次のグラフの例）。また、格子のセル数は縦横とも偶数でなければならず、奇数だと `ValueError` になります。

## GaP のグラフ：地図を作り、巡回路を試し、塗り残しが多ければ Wavefront に切り替える

12 m × 10 m の部屋にテーブル（多角形）が 1 つあり、ロボットは左下の充電台から出て戻ってきます。

1. `map`（スクリプト）：`mapping` バンドルの格子ツールを `ctx.tool` で呼んで占有格子を作ります。`mapping.grid_map_create` で空の格子を作り、`mapping.grid_map_set_polygon` でテーブルを書き込み、`mapping.grid_map_expand` を必要な回数だけ繰り返して障害物を膨らませます（`mapping` の格子は `grid[ix][iy]` と `origin` の約束が同じなので、そのまま渡せます）。
2. `tour`：`spiral_spanning_tree` で閉じた巡回路を作ります。
3. `check`（スクリプト）：`coverage_ratio` が 95 % 以上かを調べて `enough` を返します。条件分岐は値を文字列として比べるので、小数のままでは分岐に使えず、スクリプトで真偽値にしています。
4. `enough` が `False` なら `sweep`：`wavefront` を開始とゴールを同じ充電台にして呼びます。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
sg = Subgraph(name="cover_sg")
sg.add_node("map", type="script", script="scripts/build_map.py", inputs=ROOM)
grid = {"grid": Ref("map.grid"), "origin": Ref("map.origin"), "resolution": RES}
sg.add_node("tour", type="tool", tool="coverage-planning.spiral_spanning_tree",
            inputs={**grid, "start": DOCK})
sg.add_node("check", type="script", script="scripts/check.py",
            inputs={"coverage_ratio": Ref("tour.coverage_ratio"), "n_free": Ref("tour.n_free"),
                    "n_covered": Ref("tour.n_covered"), "required": 0.95})
sg.add_node("sweep", type="tool", tool="coverage-planning.wavefront",
            inputs={**grid, "start": DOCK, "goal": DOCK})
sg.set_on_error("error")          # 例：セル数が奇数だと spiral_spanning_tree が例外を出す
sg.add_conditional_edges("check", {"True": "closed_tour", "False": "sweep"},  router_field="enough")
sg.add_conditional_edges("sweep", {"True": "swept", "False": "unreachable"}, router_field="found")
```

スクリプトノードは [`graph/scripts/build_map.py`](graph/scripts/build_map.py) と [`graph/scripts/check.py`](graph/scripts/check.py) です。`build_map.py` の膨張の部分は次のとおりです。

```python
for _ in range(inflate_cells):
    out = ctx.tool("mapping.grid_map_expand", grid=grid, origin=origin, resolution=resolution)
    grid = out["grid"]
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:cover_room -->
```mermaid
flowchart LR
  subgraph wf__cover["cover — subgraph cover_sg"]
    direction LR
    cover_sg__map[/"map<br/><i>scripts/build_map.py</i>"/]
    cover_sg__tour["tour<br/><i>coverage-planning.spiral_spanning_tree</i>"]
    cover_sg__check[/"check<br/><i>scripts/check.py</i>"/]
    cover_sg__closed_tour(("closed_tour"))
    cover_sg__sweep["sweep<br/><i>coverage-planning.wavefront</i>"]
    cover_sg__swept(("swept"))
    cover_sg__unreachable(("unreachable"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> cover_sg__map
  wf__cover -- "closed_tour" --> wf__done
  wf__cover -- "swept" --> wf__done
  wf__cover -- "unreachable" --> wf__abort
  wf__cover -- "error" --> wf__abort
  cover_sg__map --> cover_sg__tour
  cover_sg__tour --> cover_sg__check
  cover_sg__check -- "True" --> cover_sg__closed_tour
  cover_sg__check -- "False" --> cover_sg__sweep
  cover_sg__sweep -- "True" --> cover_sg__swept
  cover_sg__sweep -- "False" --> cover_sg__unreachable
  cover_sg__map -. "grid" .-> cover_sg__tour
  cover_sg__map -. "origin" .-> cover_sg__tour
  cover_sg__tour -. "coverage_ratio" .-> cover_sg__check
  cover_sg__tour -. "n_free" .-> cover_sg__check
  cover_sg__tour -. "n_covered" .-> cover_sg__check
  cover_sg__map -. "grid" .-> cover_sg__sweep
  cover_sg__map -. "origin" .-> cover_sg__sweep
```
<!-- /mermaid:cover_room -->

`gap run examples/coverage-planning/graph --skills .` で実行した結果です。濃い灰色がテーブルのセル、薄い灰色が膨らませた 1 セルぶんです。`tour` の巡回路は 384 個の空きセルのうち 352 個（91.7 %）しか通らず、テーブルの周りに塗り残し（赤の ×）が 32 個できました。`check` が `enough: False` を返したので `sweep` に分岐し、`wavefront` は 384 セルすべてを通って充電台に戻っています。巡回路は 176 m、`wavefront` の経路は 199 m です。

![グラフの実行結果](img/graph_result.png)

![sweep ノードの経路を走る様子](img/graph_result.gif)
