# curve-paths の動作例

[English](README.en.md) | 日本語

経由点や姿勢から滑らかな平面曲線を作るツール 9 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/curve-paths/make.py`）。ツールの引数と注意点は [`tools/curve-paths/SKILL.md`](../../tools/curve-paths/SKILL.md) にあります。

経由点を受け取るツールは `[[x, y], ...]`、姿勢を受け取るツールは `[x, y, yaw]`（m、rad）を渡します。どのツールも障害物は見ません。曲率の上限を守るのは `dubins` と `reeds_shepp` だけなので、ほかのツールでは返ってくる `curvature` を自分で確認します。以下の図では経路の横（または下）に曲率を並べています。

```python
ref = ctx.tool("curve-paths.cubic_spline",
               waypoints=[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [8.0, 3.0]], ds=0.05)
# {"path": [[0.0, 0.0], ...], "yaw": [...], "curvature": [...], "s": [0.0, 0.05, ...], "length": 11.0}
```

## 経由点を滑らかにつなぐ 4 種

`cubic_spline` / `bspline`（`mode="interpolation" | "approximation"`）/ `catmull_rom`

![経由点を通る曲線と曲率](img/waypoint_splines.png)

格子探索が返すような階段状の経由点 7 個を、同じ入力で 4 通りにつないでいます。右は経路に沿った曲率です。

- `cubic_spline` と `bspline` の補間モードはすべての経由点を通りますが、直角の角では膨らみ、曲率の最大値は 2 1/m を超えます（2.24 と 2.06）。
- `bspline` の近似モード（`smoothing=2`）は角を丸めるので最大曲率は 0.65 1/m まで下がり、経路も 17.3 m と最短です。その代わり経由点を通りません。始点も終点も通らず、この例の始点は (0.05, −0.05) です。
- `catmull_rom` もすべての経由点を通ります。この例では角の外側への膨らみが 4 本のうち最も小さく、経路長は 21.4 m です。ただし `curvature` を返さないので、右の図には線がありません。
- `cubic_spline` の標本は `s = 0, ds, 2ds, ...` で `length` 未満までなので、最後の標本は終点の手前で止まります（この例では 0.031 m 手前）。追従制御に渡す場合は終点の扱いに注意します。

## 2 つの姿勢を 1 本でつなぐ

`bezier` / `clothoid` / `eta3_spline`

![姿勢をつなぐ曲線と曲率](img/pose_curves.png)

左と中央は同じ始点 `[0, 0, 0]` と終点 `[10, 6, π/2]` です（矢印が姿勢）。

- `bezier` は内側の制御点を「始点と終点の距離 ÷ `offset`」だけ各姿勢の向きに沿って置きます。`offset` を小さくすると制御点が遠くなり、この例では終点手前で急に曲がるため最大曲率は 0.28 から 0.45 1/m に上がります。
- `clothoid` は曲率が距離に対して直線的に変わる曲線です（下段、変化率 `curvature_rate` は 0.017 1/m²）。ハンドルを一定の速さで切る動きに対応します。1 区間だけなので、両端の曲率を同時に 0 にはできません。
- `eta3_spline` は 3 つ以上の姿勢を通せます。`kappa` を省略すると各姿勢での曲率が 0 になるので、中間の姿勢（約 5.4 m 地点）で曲率がいったん 0 に戻ります。隣り合う区間に同じ値（ここでは 0.15）を渡すと、その値で連続につながります。
- `bezier` と `eta3_spline` の標本は曲線のパラメータについて等間隔で、距離について等間隔ではありません。

## 最小旋回半径のある車：Dubins と Reeds-Shepp

`dubins` / `reeds_shepp`

```python
park = ctx.tool("curve-paths.reeds_shepp", start=[0.0, 0.0, 0.0], goal=[-3.0, 1.0, 0.0],
                curvature=0.5,            # 1 / 最小旋回半径
                step_size=0.05)
# {"found": True, "modes": ["L", "S", "R"], "lengths": [-0.89, -1.41, -0.89], "length": 3.2,
#  "directions": [-1, -1, ...], ...}
```

![Dubins と Reeds-Shepp の比較](img/dubins_reeds_shepp.png)

どちらも最大曲率の円弧（`L` / `R`）と直線（`S`）だけでできた最短経路で、下段のとおり曲率は ±0.5 1/m と 0 しか取りません。`dubins` は前進のみ、`reeds_shepp` は後退も使います（破線）。

- 左（その場で向きを変える）：`dubins` は RLR で 10.18 m、`reeds_shepp` は途中で 0.71 m だけ後退する LRL で 6.28 m です。
- 右（車の後ろにあるゴール）：`dubins` は前進だけで大きく回るので 15.73 m、`reeds_shepp` はそのまま後退して 3.20 m です。
- `reeds_shepp` の `lengths` は符号付き（負が後退）で、`length` は走行距離の合計です。区間の切り替わり点は `path` に 2 回現れ、`directions` の符号がそこで変わります。追従制御に渡すときは切り返し点で経路を分割します。

![Reeds-Shepp の経路で車庫に入る車](img/reeds_shepp_parking.gif)

最小旋回半径 4.5 m の車が、前進で右・左と振ってから後退で枠に入る例です（RLR、13.3 m）。車の外形は後輪軸中心の `path` と `yaw` から描いています。

## 時間付きの軌道：5 次多項式

`quintic_polynomial`

![5 次多項式軌道と速度・加速度・ジャーク](img/quintic_polynomial.png)

両端の位置・速度・加速度を指定し、`max_accel` と `max_jerk` を満たす最短の所要時間を探します。同じ始点・終点で条件だけを変えた 3 本です。

- `max_accel=1.0, max_jerk=0.5`（青）は 15 秒、`max_accel=0.4, max_jerk=0.1`（橙）は 30 秒になります。制限を厳しくすると時間が延び、速度の山が低くなります。
- 試す所要時間は既定では `min_time, 2 min_time, ...`（5, 10, 15, ... 秒）だけです。`time_step=1.0` を渡すと 1 秒刻みで探すので、同じ制限で 27 秒（緑）が見つかります。
- `max_time` 未満に条件を満たす時間がなければ `found: False` を返します（橙の条件で `max_time=20` とした場合）。
- `a` と `jerk` は成分ではなく符号付きの大きさなので、符号が切り替わる時刻でグラフが跳びます。

## GaP のグラフ：曲率の上限を満たすまで平滑化をやり直す

経路計画の結果を車両が走れる曲線に直す、という使い方をグラフにしたものです。A\*（`grid-planning.a_star`）の経路を 3 次スプラインでつなぎ（`spline`）、スクリプトノード `check` が曲率を上限 0.6 1/m と比べます。上限を超えていれば、スクリプトノード `loosen` が `ctx.tool("curve-paths.bspline", ...)` を `smoothing` を大きくしながら繰り返し呼び、曲率が上限以内で、かつ障害物から 1.5 m 以上離れている最初の曲線を採用します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で組んでいます。分岐はツールの出力（`route` の `found`）にもスクリプトの出力（`check` / `loosen` の `ok`）にも同じ書き方で掛けられます。

```python
sg.add_node("spline", type="tool", tool="curve-paths.cubic_spline",
            inputs={"waypoints": Ref("route.path"), "ds": 0.2})
sg.add_node("check", type="script", script="scripts/check.py",
            inputs={"curvature": Ref("spline.curvature"), "max_curvature": 0.6})
sg.add_node("loosen", type="script", script="scripts/loosen.py",
            inputs={"waypoints": Ref("route.path"), "obstacles": walls, "max_curvature": 0.6,
                    "clearance": 1.5, "smoothings": [0.1, 0.3, 1.0, 3.0]})
sg.add_conditional_edges("route",  {"True": "spline", "False": "no_route"},          router_field="found")
sg.add_conditional_edges("check",  {"True": "interpolated", "False": "loosen"},      router_field="ok")
sg.add_conditional_edges("loosen", {"True": "approximated", "False": "too_sharp"},   router_field="ok")
```

スクリプトは [`graph/scripts/check.py`](graph/scripts/check.py) と [`graph/scripts/loosen.py`](graph/scripts/loosen.py) です。`loosen` の中心は次のループです。

```python
for smoothing in smoothings:
    out = ctx.tool("curve-paths.bspline", waypoints=waypoints, n_points=200,
                   mode="approximation", smoothing=smoothing)
    worst = max(abs(k) for k in out["curvature"])
    gap = min(math.dist(p, o) for p in out["path"] for o in obstacles)
    if worst <= max_curvature and gap >= clearance:
        return {"ok": True, ...}
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:smooth_within_curvature -->
```mermaid
flowchart LR
  subgraph wf__smooth["smooth — subgraph smooth_sg"]
    direction LR
    smooth_sg__route["route<br/><i>grid-planning.a_star</i>"]
    smooth_sg__spline["spline<br/><i>curve-paths.cubic_spline</i>"]
    smooth_sg__check[/"check<br/><i>scripts/check.py</i>"/]
    smooth_sg__loosen[/"loosen<br/><i>scripts/loosen.py</i>"/]
    smooth_sg__interpolated(("interpolated"))
    smooth_sg__approximated(("approximated"))
    smooth_sg__too_sharp(("too_sharp"))
    smooth_sg__no_route(("no_route"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> smooth_sg__route
  wf__smooth -- "interpolated" --> wf__done
  wf__smooth -- "approximated" --> wf__done
  wf__smooth -- "too_sharp" --> wf__abort
  wf__smooth -- "no_route" --> wf__abort
  wf__smooth -- "error" --> wf__abort
  smooth_sg__spline --> smooth_sg__check
  smooth_sg__route -- "True" --> smooth_sg__spline
  smooth_sg__route -- "False" --> smooth_sg__no_route
  smooth_sg__check -- "True" --> smooth_sg__interpolated
  smooth_sg__check -- "False" --> smooth_sg__loosen
  smooth_sg__loosen -- "True" --> smooth_sg__approximated
  smooth_sg__loosen -- "False" --> smooth_sg__too_sharp
  smooth_sg__route -. "path" .-> smooth_sg__spline
  smooth_sg__spline -. "curvature" .-> smooth_sg__check
  smooth_sg__route -. "path" .-> smooth_sg__loosen
```
<!-- /mermaid:smooth_within_curvature -->

`gap run examples/curve-paths/graph --skills .` で実行した結果です。A\* の経路は 1 m 格子の階段なので、すべての点を通る 3 次スプラインの最大曲率は 2.04 1/m になり、`check` は `ok: False` を返して `loosen` に分岐しました。`loosen` は `smoothing` 0.1（最大曲率 1.59）、0.3（1.89）と試し、1.0 で最大曲率 0.54 1/m、障害物までの最小距離 1.84 m となったところで終了しています。

![グラフの実行結果](img/graph_result.png)

近似モードの B スプラインは始点と終点も正確には通らない点、`smoothing` を大きくすれば曲率が単調に下がるわけではない点（0.1 より 0.3 の方が大きい）に注意します。平滑化した経路は必ず障害物との距離を確認し直します。
