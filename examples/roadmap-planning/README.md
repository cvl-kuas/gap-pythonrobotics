# roadmap-planning の動作例

[English](README.en.md) | 日本語

ロードマップ型の経路計画ツール 2 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/roadmap-planning/make.py`）。ツールの引数と注意点は [`tools/roadmap-planning/SKILL.md`](../../tools/roadmap-planning/SKILL.md) にあります。

どちらも地図を格子に切らず、少数のノードからなるグラフ（ロードマップ）を作って Dijkstra で探索します。返る経路は折れ点の少ない折れ線です。乱数は使わないので、同じ引数なら結果は毎回同じです。

```python
out = ctx.tool("roadmap-planning.visibility_road_map",
               start=[10.0, 10.0], goal=[50.0, 50.0],
               obstacles=[[[20, 20], [30, 20], [15, 30]], ...],   # 多角形のリスト
               expand_distance=5.0)
# {"found": True, "path": [[10.0, 10.0], ..., [50.0, 50.0]], "length": 73.4, "n_nodes": 13, "reason": "ok"}
```

ツールが返すのは経路とノード数（`n_nodes`）だけで、ロードマップそのもの（ノードや辺）は返しません。

## Visibility Road Map：多角形の角を結ぶ最短経路

`visibility_road_map`

![expand_distance と min_clearance](img/visibility.png)

PythonRobotics の `visibility_road_map.py` の場面です。多角形の各頂点を外側へ `expand_distance` だけ押し出した点をノードにし、互いに見通せるノードを結んで最短経路を探します。経路の折れ点はこの押し出した頂点です。

- `expand_distance` は**頂点のずらし量であって、障害物との間隔の保証ではありません**。`expand_distance=5` の経路は多角形に 2.76 m まで近づいています（題の closest approach は `make.py` で経路と多角形の辺の距離を測った値です）。
- 間隔を保証したいときは `min_clearance` を渡します。その距離より多角形に近い辺はロードマップから除かれます。
- `expand_distance=5, min_clearance=4` では使える辺が足りなくなり、`found: False`（理由は「ゴールが開始点とつながっていない」）が返ります。`expand_distance=8` に広げると 84.6 m の経路が見つかり、最も近いところでも 4.02 m 離れています。

![expand_distance を 0.5 m から 12 m まで変えたとき](img/expand_distance.gif)

同じ問い合わせで `expand_distance` だけを 0.5 m から 12 m まで 0.25 m 刻みで変えた結果です。折れ点が多角形の角から離れていき、経路長は 63.3 m から 79.9 m まで変わります。経路の点の数（開始点とゴールを含む）も途中で 4 から 5 に変わります。

障害物が多角形で分かっていて最短に近い経路が欲しいときに使います。

## Voronoi Road Map：障害物から最も離れた経路

`voronoi_road_map`

![Voronoi 経路と格子の最短経路](img/voronoi.png)

PythonRobotics の `voronoi_road_map.py` の場面（壁を 1 m おきの点で表した部屋）です。障害物の点の Voronoi 頂点、つまり周囲の点から等距離にある場所をノードにするので、経路は通路の真ん中を通ります。橙の点は説明のために `make.py` の中で scipy を使って計算した Voronoi 頂点で、ツールの出力ではありません。

同じ `robot_radius=5` で `grid-planning.a_star` を呼んだ最短経路（灰色の破線）と比べると、Voronoi 経路は 144.2 m と長い代わりに、壁の点から最も近いところでも 9.9 m 離れています（A\* は 125.3 m、最接近 5.4 m）。最短ではなく安全な経路が欲しいときに使います。

Voronoi 頂点は障害物の点に囲まれた場所にしかできないので、この例のように周囲を壁の点で囲んでください。`max_edge_len`（既定 30 m）より長い辺は使われません。場面の大きさに合わせて調整します。

### `collision_check="upstream"`

![線分の検査方法の違い](img/collision_check.png)

障害物の点がまばらな場面です。薄い灰色の円は各点から `robot_radius`（1 m）以内の範囲です。既定の `"exact"` は線分と点の距離を正確に調べるので、経路はどの点からも 1 m より離れます（最接近 1.05 m）。`"upstream"` は上流と同じく辺の上を `robot_radius` おきにサンプルして調べるだけなので、サンプルの間にある点を見落とします。右の経路は 21.39 m と短いですが、点から 0.87 m のところを通っており、`robot_radius` を守れていません。上流の結果を再現する目的以外では既定を使ってください。

## GaP のグラフ：巡回経路を区間ごとに計画し、滑らかにして走らせる

3 つの地点を回って戻る巡回です。`type="script"` のノード `tour` が、隣り合う地点の組ごとに `ctx.tool("roadmap-planning.visibility_road_map", ...)` を呼び、区間をつないで 4 m おきに点を打ち直します。すべての区間が見つかれば（`found` が `True`）、`curve-paths.cubic_spline` で滑らかにし（`spline`）、`path-tracking.simulate` の pure pursuit で走らせます（`drive`）。`drive` の `reached_goal` でもう一度分岐します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
sg = Subgraph(name="patrol_sg")
sg.add_node("tour", type="script", script="scripts/patrol.py",
            inputs=dict(stops=STOPS, obstacles=POLYGONS, expand_distance=8.0,
                        min_clearance=3.0, spacing=4.0))
sg.add_node("spline", type="tool", tool="curve-paths.cubic_spline",
            inputs={"waypoints": Ref("tour.path"), "ds": 0.5})        # データの流れは Ref
sg.add_node("drive", type="tool", tool="path-tracking.simulate",
            inputs={"controller": "pure_pursuit", "path": Ref("spline.path"),
                    "target_speed": 3.0, "wheelbase": 1.0, "max_time": 200.0})
sg.add_conditional_edges("tour",  {"True": "spline",    "False": "blocked"},      router_field="found")
sg.add_conditional_edges("drive", {"True": "patrolled", "False": "not_finished"}, router_field="reached_goal")
```

スクリプトノードの中身は [`graph/scripts/patrol.py`](graph/scripts/patrol.py) です。区間の数だけツールを繰り返し呼ぶ処理は、区間ごとにノードを並べるよりスクリプト 1 つにまとめるほうが簡単です。

```python
def run(ctx, *, stops: list[list[float]], obstacles: list[list[list[float]]],
        expand_distance: float, min_clearance: float, spacing: float) -> Output:
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        leg = ctx.tool("roadmap-planning.visibility_road_map", start=a, goal=b, obstacles=obstacles,
                       expand_distance=expand_distance, min_clearance=min_clearance)
        if not leg["found"]:
            return {"found": False, ..., "reason": f"leg {i} ...: {leg['reason']}"}
        ...
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:patrol_tour -->
```mermaid
flowchart LR
  subgraph wf__patrol["patrol — subgraph patrol_sg"]
    direction LR
    patrol_sg__tour[/"tour<br/><i>scripts/patrol.py</i>"/]
    patrol_sg__spline["spline<br/><i>curve-paths.cubic_spline</i>"]
    patrol_sg__blocked(("blocked"))
    patrol_sg__drive["drive<br/><i>path-tracking.simulate</i>"]
    patrol_sg__patrolled(("patrolled"))
    patrol_sg__not_finished(("not_finished"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> patrol_sg__tour
  wf__patrol -- "patrolled" --> wf__done
  wf__patrol -- "blocked" --> wf__abort
  wf__patrol -- "not_finished" --> wf__abort
  wf__patrol -- "error" --> wf__abort
  patrol_sg__spline --> patrol_sg__drive
  patrol_sg__tour -- "True" --> patrol_sg__spline
  patrol_sg__tour -- "False" --> patrol_sg__blocked
  patrol_sg__drive -- "True" --> patrol_sg__patrolled
  patrol_sg__drive -- "False" --> patrol_sg__not_finished
  patrol_sg__tour -. "path" .-> patrol_sg__spline
  patrol_sg__spline -. "path" .-> patrol_sg__drive
```
<!-- /mermaid:patrol_tour -->

`gap run examples/roadmap-planning/graph --skills .` で実行した結果です。`tour` は 3 区間（84.5 m、38.3 m、45.0 m、合計 167.9 m）を返し、`drive` は 57 秒で `reached_goal: True` になりました。経路からのずれは最大 0.79 m、多角形への最接近は 3.20 m です。pure pursuit は目標点が経路の最後の点に達した時点で終わるので、走行は開始点の約 2 m 手前で止まっています。

![グラフの実行結果](img/graph_result.png)

![巡回の走行](img/graph_result.gif)

なお、`expand_distance=5.0, min_clearance=3.0` で同じグラフを実行すると、最初の区間で `found: False` になり、`blocked` 出口から `abort` で終わります。
