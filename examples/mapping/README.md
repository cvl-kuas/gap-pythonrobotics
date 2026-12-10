# mapping の動作例

[English](README.en.md) | 日本語

点群から地図や形状を作るツール 15 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/mapping/make.py`）。ツールの引数と注意点は [`tools/mapping/SKILL.md`](../../tools/mapping/SKILL.md) にあります。

前半の題材は、6 m × 4 m の部屋に円柱と箱を置き、2D ライダー（2° 刻み 180 本）で 1 回スキャンした点列です（`make.py` の `lidar_scan()` が生成）。格子地図を返すツールは結果の形が共通で、`grid[ix][iy]`（x が先）、セル `(ix, iy)` の中心は `origin + [ix, iy] * resolution` です。

```python
out = ctx.tool("mapping.lidar_to_grid_map",
               points=scan,                 # [[x, y], ...] スキャン順の反射点 [m]
               resolution=0.1, sensor_origin=[-1.8, -0.8], extend_area=2.0)
# {"grid": [[0.5, 0.5, ...], ...], "origin": [-4.0, -3.0], "resolution": 0.1, "shape": [80, 60]}
```

## スキャンから占有格子を作る

`gaussian_grid_map` / `ray_casting_grid_map` / `lidar_to_grid_map`（`mode="bresenham" | "flood_fill"`）

![同じスキャンから作った 4 種類の格子地図](img/grid_maps.png)

同じ 180 点を 4 通りに地図にしたものです。白が空き（0.0）、灰色が不明（0.5）、黒が占有（1.0）、赤い三角がセンサーです。

- `gaussian_grid_map` は最も近い反射点までの距離から滑らかな尤度（点の上で 0.5）を作ります。空きと不明の区別はなく、障害物に近いほど高いコスト地図として使います。
- `ray_casting_grid_map` は反射点ごとに角度の扇形を 1 つ取り、その奥を不明にします。扇形の幅（ここでは 4°）より細かい構造は表せませんが、「反射点の陰に何が隠れているか」を粗く知るには十分です。
- `lidar_to_grid_map` の `"bresenham"` はセンサーから各反射点までの光線が通ったセルだけを空きにします。初期値が不明なので、遠方では光線と光線の間に不明のセルが点々と残ります（左下）。セル 0.1 m に対して 2° 刻みの光線は 3 m 先で約 0.1 m 離れるためです。
- `"flood_fill"` は連続する反射点を結んで輪郭を作り、センサーとつながる内側を塗りつぶすので、この穴は残りません。ただし反射点がスキャン順に並び、センサーを囲む閉じた輪郭になっている必要があります（そうでないと塗りが地図全体に漏れます）。

地図の範囲は点群の外接矩形を `extend_area / 2` ずつ広げて整数メートルに丸めたもので、4 つとも `shape: [80, 60]`、`origin: [-4.0, -3.0]` になっています。

![スキャンが一周するあいだの地図](img/lidar_to_grid_map.gif)

`"bresenham"` の地図が光線の数とともに埋まっていく様子です。各フレームは、そこまでに届いた反射点だけを渡した 1 回の呼び出しです（赤い線が最後の光線）。ツールは 1 回分の点群から地図を作るだけで、複数スキャンを時間方向に統合する機能はありません。複数スキャンを使うときは、同じ座標系に変換して連結してから渡すか、`slam` バンドルを使います。

## 障害物までの距離

`distance_map`

![距離場](img/distance_map.png)

上の `"bresenham"` の地図から値が 1.0 のセルだけを障害物として取り出し（左）、`distance_map` に渡した結果です。`edt` は最も近い障害物セルまでの距離、`sdf` は障害物の内側で負になる符号付き距離です。入力は 0/1 だけを受け付けるので、確率や 0.5（不明）を含む地図は先にしきい値で 2 値にします。経路の余裕の確認やコスト地図に使えます。

## 点のかたまりを見つける

`kmeans_clustering`

![k-means の繰り返し](img/kmeans.gif)

100 点を 4 群に分けています。ツールは最終結果だけを返すので、同じ `seed=1` のまま `max_iter` を 1 から 8 まで増やして呼び、繰り返しの進み方を並べました。コスト（点から重心までの距離の和）は 414.5 m から 126.0 m に下がり、7 回目で `converged: True` になります。初期ラベルが乱数なので必ず `seed` を渡してください。群が近いと種によって別の分け方に落ち着きますし、最初のフレームの青のように点を 1 つも持たない群ができることもあります。`max_iter` で打ち切られた場合も例外ではなく `converged: False` で返ります。

`circle_fitting` / `rectangle_fitting`

![円と長方形の当てはめ](img/shapes.png)

左は `circle_fitting` です。柱や脚のように円弧の一部（ここでは 120° と 110°、半径方向に 2 cm の雑音）しか見えていなくても、中心と半径が求まります。真値 (2.0, 1.0)・半径 1.5 m に対して (1.99, 0.99)・1.49 m、真値 (6.5, 2.0)・0.8 m に対して (6.49, 2.01)・0.80 m でした。一直線上の点（赤）は円を決められないので `found: False` が返ります。`error` は符号付き残差の和で、雑音があっても 0 に近くなるため、当てはめの良さの指標にはなりません。

右は `rectangle_fitting` です。センサー座標系の距離点を自分でクラスタに分け、クラスタごとに長方形（L 字）を当てはめます。この例は 2 辺が見えているので、灰色で示した実際の外形とほぼ一致しています。1 辺しか見えていないときは、見えた点を囲む最小の箱になり、実物より小さくなります。`yaw` は `[0, π/2)` の範囲で返り（−20° 傾けた箱は 70°）、向きの前後は分かりません。物体がくっついたり割れたりするときは `r0` を調整します。

## NDT 地図

`ndt_map`

![セルごとの正規分布](img/ndt_map.png)

上流のデモと同じ通路の点群（240 点）を 10 m のセルに分け、セルごとの平均と共分散を求めたものです。楕円は 2σ で、壁に沿って細長くなっています。3 点未満のセルは返らないので、返ったのは 28 セルです。スキャンを少数の正規分布にまとめたいとき（NDT マッチングの前処理、コンパクトな保存）に使います。

## 点群の間引きと平面の法線

`point_cloud_sampling`（`method="voxel" | "farthest" | "poisson_disk"`）

![3 通りの間引き](img/point_cloud_sampling.png)

密度にむらのある 800 点（2D でも 3D でも使えます）を間引いた結果です。

- `"voxel"` は 1 辺 `voxel_size` の格子ごとに点の**平均**を返します。元の点ではないので `indices` は空で、点数は指定できません（ここでは 98 点）。密なかたまりも疎な背景も同じ密度になります。
- `"farthest"` は互いに最も離れるように `n_points` 個を選びます。外周の点から埋まり、全体を均等に覆います。
- `"poisson_disk"` は互いに `min_distance` 以上離れた点を乱数で選びます。条件を満たす点が足りないと `n_points` より少なく返り、`complete: False` になります。

`normal_vector_estimation`

![平面の法線](img/normal_vector.png)

25° 傾いた天板（160 点、厚み方向に 2 cm の雑音）と、その上の散乱点 24 点から、RANSAC で支配的な平面の法線を求めた結果です。真の法線との差は 1.9°、内点率は 0.84 でした。注意点が 3 つあります。

- 法線の符号は任意です。図では上向きにそろえて描いています。必要ならセンサーの方向へ反転させてください。
- 平面は**全点の重心を通る**ものとして探します。平面から外れた点が多いと重心が平面から離れ、内点が数えられなくなります。実際、散乱点を 40 点に増やして 0.6 m 上に置いた場合は `found: False` になりました。先に対象の領域を切り出しておくのが安全です。
- 支配的な平面がなければ `found: False` です。立方体の中の一様な 120 点では、最良の内点率 0.22 のまま 168 回で打ち切られました。

## 格子地図を手で編集する

`grid_map_create` / `grid_map_set_polygon` / `grid_map_set_points` / `grid_map_expand` / `grid_map_query`

```python
m = ctx.tool("mapping.grid_map_create", width=60, height=40, resolution=0.1, center=[0.0, 0.0])
m = ctx.tool("mapping.grid_map_set_polygon", grid=m["grid"], origin=m["origin"],
             resolution=m["resolution"], polygon=workspace, inside=False)   # 作業領域の外を塗る
m = ctx.tool("mapping.grid_map_expand", grid=m["grid"], origin=m["origin"],
             resolution=m["resolution"])                                    # 1 セル膨張
```

![作成から問い合わせまで](img/grid_map_edit.png)

左から順に、空の地図を作って多角形を 2 回塗り（青い作業領域の**外側**を `inside=False` で 688 セル、橙の立入禁止区域の内側を 196 セル）、点で柱を 4 セル置き、`grid_map_expand` を 2 回呼んで 2 セル分膨らませ（273 セル、294 セル）、最後に経路の 26 点を `grid_map_query` で調べています（14 点が `occupied: True`）。

- どのツールも渡した地図は書き換えず、新しい地図と、変わったセル数 `changed` を返します。`grid` / `origin` / `resolution` を次の呼び出しへ渡してつなぎます。
- `grid_map_create` に渡すのは地図の**中心**で、返る `origin` はセル (0, 0) の中心（この例では `[-2.95, -1.95]`）です。
- `grid_map_set_polygon` はセルの中心が多角形の内側かどうかで判定します。セルより細い多角形は何も塗らないことがあります。
- `grid_map_expand` は 1 回で 1 セル（既定は 8 近傍）だけ膨らませます。余裕を n セル取りたいときは n 回呼びます（下のグラフのスクリプトノードがこれをしています）。
- `grid_map_query` は地図の外の点を `occupied: True`・値 `None` で返します。占有の判定は `value >= occupied_value` なので、`lidar_to_grid_map` の地図で不明（0.5）も通したくないときは `occupied_value=0.5` を渡します。
- `mode="upstream"` / `index_bounds="upstream"` は上流の不具合（左右の端での回り込みなど）を再現するためのもので、上流との比較以外では使いません。

## GaP のグラフ：スキャン → 地図 → 膨張 → A\* → 地図で経路を確かめる

1 回のスキャンから地図を作り、その上で [`grid-planning`](../grid-planning/README.md) の A\* を走らせます。ゴールは円柱の陰で、スキャンからは見えていない場所です。

1. `scan`：`lidar_to_grid_map`（`mode="flood_fill"`）で地図を作る。
2. `block_unknown`：スクリプトノード。`ctx.tool("mapping.grid_map_expand", ...)` を 2 回繰り返して 2 セル膨らませ、値が 0.5 以上（占有と不明）のセルの中心を障害物の点として返す。
3. `plan_known`：その点を障害物として A\*。**見えている空き領域だけ**を通る経路を探す。
4. `found` が `False` なら `block_hits`（同じスクリプトで、値 1.0 のセルだけ）→ `plan_any`（不明の領域も通ってよい A\*）→ `verify`（`grid_map_query` に経路を渡し、どの点が見えていないセルの上かを調べる）へ進む。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。サブグラフの入力には `float` や `int` などの登録済みの型しか使えず、リストの型はないので、地図・点列・経路のようなリストはすべて 1 つのサブグラフの中で `Ref` で渡しています。

```python
grid = {"grid": Ref("scan.grid"), "origin": Ref("scan.origin"), "resolution": Ref("scan.resolution")}
sg.add_node("scan", type="tool", tool="mapping.lidar_to_grid_map",
            inputs={"points": SCAN, "resolution": 0.1, "mode": "flood_fill",
                    "sensor_origin": SENSOR, "extend_area": 2.0})
sg.add_node("block_unknown", type="script", script="scripts/inflate.py",
            inputs={**grid, "cells": 2, "occupied_value": 0.5})
sg.add_node("plan_known", type="tool", tool="grid-planning.a_star",
            inputs={**route, "obstacles": Ref("block_unknown.points")})
sg.add_conditional_edges("plan_known", {"True": "planned", "False": "block_hits"}, router_field="found")
...
sg.add_node("verify", type="tool", tool="mapping.grid_map_query",
            inputs={**grid, "points": Ref("plan_any.path"), "occupied_value": 0.5})
```

スクリプトノード [`graph/scripts/inflate.py`](graph/scripts/inflate.py) の中身は、ステップ型のツールを `ctx.tool` で繰り返すだけです。

```python
def run(ctx: NodeContext, *, grid: list[list[float]], origin: list[float], resolution: float,
        cells: int = 1, occupied_value: float = 1.0) -> Output:
    grown = []
    for _ in range(cells):
        out = ctx.tool("mapping.grid_map_expand", grid=grid, origin=origin,
                       resolution=resolution, occupied_value=occupied_value)
        grid = out["grid"]
        grown.append(out["changed"])
    points = [[origin[0] + ix * resolution, origin[1] + iy * resolution]
              for ix, column in enumerate(grid) for iy, value in enumerate(column)
              if value >= occupied_value]
    return {"grid": grid, "points": points, "count": len(points), "grown": grown}
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:scan_to_path -->
```mermaid
flowchart LR
  subgraph wf__map_and_plan["map_and_plan — subgraph map_and_plan_sg"]
    direction LR
    map_and_plan_sg__scan["scan<br/><i>mapping.lidar_to_grid_map</i>"]
    map_and_plan_sg__block_unknown[/"block_unknown<br/><i>scripts/inflate.py</i>"/]
    map_and_plan_sg__plan_known["plan_known<br/><i>grid-planning.a_star</i>"]
    map_and_plan_sg__block_hits[/"block_hits<br/><i>scripts/inflate.py</i>"/]
    map_and_plan_sg__plan_any["plan_any<br/><i>grid-planning.a_star</i>"]
    map_and_plan_sg__verify["verify<br/><i>mapping.grid_map_query</i>"]
    map_and_plan_sg__planned(("planned"))
    map_and_plan_sg__planned_through_unknown(("planned_through_unknown"))
    map_and_plan_sg__no_route(("no_route"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> map_and_plan_sg__scan
  wf__map_and_plan -- "planned" --> wf__done
  wf__map_and_plan -- "planned_through_unknown" --> wf__done
  wf__map_and_plan -- "no_route" --> wf__abort
  wf__map_and_plan -- "error" --> wf__abort
  map_and_plan_sg__scan --> map_and_plan_sg__block_unknown
  map_and_plan_sg__block_unknown --> map_and_plan_sg__plan_known
  map_and_plan_sg__block_hits --> map_and_plan_sg__plan_any
  map_and_plan_sg__verify --> map_and_plan_sg__planned_through_unknown
  map_and_plan_sg__plan_known -- "True" --> map_and_plan_sg__planned
  map_and_plan_sg__plan_known -- "False" --> map_and_plan_sg__block_hits
  map_and_plan_sg__plan_any -- "True" --> map_and_plan_sg__verify
  map_and_plan_sg__plan_any -- "False" --> map_and_plan_sg__no_route
  map_and_plan_sg__scan -. "grid" .-> map_and_plan_sg__block_unknown
  map_and_plan_sg__scan -. "origin" .-> map_and_plan_sg__block_unknown
  map_and_plan_sg__scan -. "resolution" .-> map_and_plan_sg__block_unknown
  map_and_plan_sg__block_unknown -. "points" .-> map_and_plan_sg__plan_known
  map_and_plan_sg__scan -. "grid" .-> map_and_plan_sg__block_hits
  map_and_plan_sg__scan -. "origin" .-> map_and_plan_sg__block_hits
  map_and_plan_sg__scan -. "resolution" .-> map_and_plan_sg__block_hits
  map_and_plan_sg__block_hits -. "points" .-> map_and_plan_sg__plan_any
  map_and_plan_sg__scan -. "grid" .-> map_and_plan_sg__verify
  map_and_plan_sg__scan -. "origin" .-> map_and_plan_sg__verify
  map_and_plan_sg__scan -. "resolution" .-> map_and_plan_sg__verify
  map_and_plan_sg__plan_any -. "path" .-> map_and_plan_sg__verify
```
<!-- /mermaid:scan_to_path -->

`gap run examples/mapping/graph --skills .` で実行した結果です。左は `block_unknown` が障害物にしたセル（紫、3539 セル）で、ゴール（星）はその中にあるため、`plan_known` は `found: False`（`goal is inside an inflated obstacle`）を返しました。グラフは `block_hits` に分岐し（右、橙の 1215 セル）、`plan_any` が 5.07 m の経路を見つけ、`verify` は 43 点のうち 16 点が見えていないセルの上にあると報告しています（赤の ×）。経路のどこから先が未確認かが分かるので、そこで止まってスキャンし直す、といった判断に使えます。

![グラフの実行結果](img/graph_result.png)
