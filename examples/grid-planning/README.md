# grid-planning の動作例

[English](README.en.md) | 日本語

格子探索の経路計画ツール 14 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/grid-planning/make.py`）。ツールの引数と注意点は [`tools/grid-planning/SKILL.md`](../../tools/grid-planning/SKILL.md) にあります。

地図は PythonRobotics の `a_star.py` と同じ、仕切り壁が 2 枚ある 60 m 四方の部屋です。障害物は点の集まりで渡し、`robot_radius` の分だけ膨らませて扱われます。

```python
out = ctx.tool("grid-planning.a_star",
               start=[10.0, 10.0], goal=[50.0, 50.0],
               obstacles=walls, resolution=2.0, robot_radius=1.0)
# {"found": True, "path": [[10.0, 10.0], ...], "length": 104.6, "expanded": 719, "reason": "ok"}
```

## 探索系 8 種の比較

`a_star` / `dijkstra` / `greedy_best_first` / `breadth_first` / `depth_first` / `bidirectional_a_star` / `bidirectional_breadth_first` / `theta_star`

![8 種の探索の経路](img/search_planners.png)

同じ地図・同じ引数で呼び、経路長と展開したセル数（`expanded`）を題に出しています。

- `a_star`、`dijkstra`、`breadth_first` は同じ最短長（104.6 m）になり、`a_star` はヒューリスティックの分だけ展開数が少なくなります。
- `greedy_best_first` は展開数が 208 と最小ですが、経路は 116.6 m と長くなります。
- `depth_first` は経路を 1 本見つけるだけで、462 m の遠回りになります。比較・教材用です。
- `theta_star` は格子の辺に縛られない any-angle 経路で、折れ点だけを返します（99.0 m）。

## A* の変種

`a_star_variant`（`variant="beam" | "iterative_deepening" | "dynamic_weighting" | "jump_point"`）

![A* の変種](img/a_star_variants.png)

いずれも最適性の保証はありません。`beam` は候補を `beam_capacity` 個に絞るので、存在する経路を見落とすことがあります。`jump_point` は障害物の角とその中点だけをたどる上流独自の探索で、折れ点だけを返します。開始点とゴールが角から `max_corner` セル以内にないと経路が見つからないため、この広い部屋では `max_corner=20` を渡しています（既定の 5 では `found: False`）。

## 途中で障害物が現れる場合：D\* と D\* Lite

`d_star` / `d_star_lite`

![D* と D* Lite が実際に走ったセル](img/replanning.png)

走行中に `new_obstacles=[[x, y, step], ...]` で「`step` 回動いた後に現れる障害物」を渡します。返る `path` は計画ではなく**実際に走ったセル列**です。灰色の破線は壁が現れない場合の計画です。

- `d_star` は次に進むセルが塞がれて初めて気づくので、壁に沿って進みながらその都度計画を直します（この例では 4 回）。
- `d_star_lite` は障害物が報告された時点で 1 回だけ計画を直し、壁の端へ向かいます。

![D* Lite の走行](img/d_star_lite.gif)

## コスト場：Flow Field

`flow_field`

![コスト場と移動方向](img/flow_field.png)

ゴールまでのコスト（`integration_field`）と、各セルで進む向き（`flow`）を地図全体について返します。多数のロボットが同じゴールへ向かう場合に、1 回の呼び出しで全員の進路が決まります。`cost_zones`（橙色）は通れるが遅い地形で、経路（赤）はそこを避けて回り込みます。

## 地図を持たない反応型：Bug とポテンシャル場

`bug`（`variant="bug0" | "bug1" | "bug2"`）/ `potential_field`

![Bug 0/1/2](img/bug.png)

ゴールへ直進し、障害物に当たったら壁沿いに進みます。`bug1` は障害物を 1 周してゴールに最も近い点から離れ、`bug2` は開始点とゴールを結ぶ直線に戻った時点で離れます。

![ポテンシャル場](img/potential_field.png)

引力と斥力の和を下るだけなので安価ですが、完全ではありません。右図のように壁の正面では局所最小に捕まり、`found: False` と理由、そこまでの経路を返します。

## GaP のグラフ：広い余裕で計画し、だめなら狭い余裕で計画し直す

ツールは「経路なし」を例外ではなく `found: False` で返すので、グラフの条件分岐でそのまま使えます。次のグラフは、まず安全余裕 6 m で A\* を走らせ（`wide`）、`found` が `False` なら余裕 1 m でやり直し（`tight`）、成功した方の経路を 3 次スプラインで滑らかにします。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
sg = Subgraph(name="plan_sg")
sg.add_node("wide",  type="tool", tool="grid-planning.a_star", inputs={**scene, "robot_radius": 6.0})
sg.add_node("tight", type="tool", tool="grid-planning.a_star", inputs={**scene, "robot_radius": 1.0})
sg.add_node("smooth_tight", type="tool", tool="curve-paths.cubic_spline",
            inputs={"waypoints": Ref("tight.path"), "ds": 0.5})      # データの流れは Ref
sg.add_conditional_edges("wide",  {"True": "smooth_wide",  "False": "tight"},   router_field="found")
sg.add_conditional_edges("tight", {"True": "smooth_tight", "False": "blocked"}, router_field="found")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:plan_with_fallback -->
```mermaid
flowchart LR
  subgraph wf__plan["plan — subgraph plan_sg"]
    direction LR
    plan_sg__wide["wide<br/><i>grid-planning.a_star</i>"]
    plan_sg__tight["tight<br/><i>grid-planning.a_star</i>"]
    plan_sg__smooth_wide["smooth_wide<br/><i>curve-paths.cubic_spline</i>"]
    plan_sg__smooth_tight["smooth_tight<br/><i>curve-paths.cubic_spline</i>"]
    plan_sg__planned_wide(("planned_wide"))
    plan_sg__planned_tight(("planned_tight"))
    plan_sg__blocked(("blocked"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> plan_sg__wide
  wf__plan -- "planned_wide" --> wf__done
  wf__plan -- "planned_tight" --> wf__done
  wf__plan -- "blocked" --> wf__abort
  wf__plan -- "error" --> wf__abort
  plan_sg__smooth_wide --> plan_sg__planned_wide
  plan_sg__smooth_tight --> plan_sg__planned_tight
  plan_sg__wide -- "True" --> plan_sg__smooth_wide
  plan_sg__wide -- "False" --> plan_sg__tight
  plan_sg__tight -- "True" --> plan_sg__smooth_tight
  plan_sg__tight -- "False" --> plan_sg__blocked
  plan_sg__wide -. "path" .-> plan_sg__smooth_wide
  plan_sg__tight -. "path" .-> plan_sg__smooth_tight
```
<!-- /mermaid:plan_with_fallback -->

`gap run examples/grid-planning/graph --skills .` で実行した結果です。この地図では仕切りの端の隙間を柱で 10 m に狭めてあるため、`wide` は `found: False` を返し、`tight` に分岐しています（上の図で塗られているノード）。

![グラフの実行結果](img/graph_result.png)
