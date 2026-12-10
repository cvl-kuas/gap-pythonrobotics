# trajectory-generation の動作例

[English](README.en.md) | 日本語

時間付きの軌道を作るツール 8 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/trajectory-generation/make.py`）。ツールの引数と注意点は [`tools/trajectory-generation/SKILL.md`](../../tools/trajectory-generation/SKILL.md) にあります。

## Frenet 座標での最適軌道：1 周期ごとに計画し直す

`frenet_optimal`

参照線（車線の中心など）に沿った距離 `s` と横ずれ `d` で候補軌道を多数作り、速度・加速度・曲率の制限と障害物との衝突を調べて、コスト最小の 1 本を返します。ツールは状態を持たないので、返ってきた軌道の添字 1（`dt` 秒後）を次の周期の入力にします。

```python
state = dict(s=0.0, speed=2.78, accel=0.0, d=2.0, d_d=0.0, d_dd=0.0)
while True:
    out = ctx.tool("trajectory-generation.frenet_optimal",
                   reference=course, obstacles=points, target_speed=8.33, robot_radius=2.0, **state)
    if not out["found"]:
        break
    state = {"s": out["s"][1], "speed": out["s_d"][1], "accel": out["s_dd"][1],
             "d": out["d"][1], "d_d": out["d_d"][1], "d_dd": out["d_dd"][1]}
```

![周期ごとに計画し直しながら走る様子](img/frenet_drive.gif)

PythonRobotics のデモと同じコースと障害物（× 印、点として扱い `robot_radius` = 2 m で判定）です。橙がその周期に選ばれた軌道、青が実際に走った跡、円がロボットの半径です。時速 10 km で出発し、目標の時速 30 km 付近（最大で時速 34 km）まで加速しながら、障害物を左によけて参照線へ戻ります。各周期の候補は 270 本で、障害物の近くでは通過できる候補が 37 本まで減ります。57 周期（11.4 秒）走って `s` が約 75 m（コース長 77.5 m）に達したところで、次の周期は「最良の候補がコースの終端を越える」という理由の `found: False` になり、ループを終えています。動画は 57 周期を 48 コマに間引いて表示しています。

`found: False` は例外ではなく通常の戻り値です。走行の途中で返ってきた場合は、前の周期の軌道をそのまま使い続けて次の周期でもう一度試します。

### 既定値と上流（PythonRobotics）の違い

`sampling` / `collision_check` / `standstill`（それぞれ `"upstream"` を渡すと上流と同じ動作）

![既定の動作と上流の動作の比較](img/frenet_options.png)

- **`sampling`（左）**：上流は候補の格子を `numpy.arange` で作るため上端が入らず、道路の左端 `+max_road_width` が候補にありません。左端（d = +7 m）だけが空いている壁では、既定の `"closed"` は 270 本中 10 本が通過可能で d = 7 m へよける軌道を返し、`"upstream"` は 210 本すべてが衝突で `found: False` になります。
- **`collision_check`（中央）**：上流は標本点だけで衝突を調べます。時速 30 km・`dt` = 0.2 s では標本の間隔が 1.67 m あるので、半径 0.3 m の障害物が標本の間（最も近い標本から 0.8 m）にあると、`"upstream"` は直進する軌道（橙）をそのまま返します。既定の `"segment"` は標本を結ぶ線分で調べるので、よける軌道（青）になります。
- **`standstill`（右）**：停止する軌道（`longitudinal_mode="merging_and_stopping"`）の最後の標本では速度が 0 で、横方向の傾き `dd/ds` が 0/0 になります。上流はここで向きが参照線の向きに跳び（29.8° → 38.2°）、既定の `"limit"` は進行方向の極限を返すので連続です（29.8° → 29.7°）。停止・発進を含む動きには、この問題が起きない `lateral_mode="low_speed"` も使えます。

上流と数値を一致させたい場合は 3 つとも `"upstream"` にします。

## Frenet 座標と直交座標の変換

`frenet_to_cartesian` / `cartesian_to_frenet`

![Frenet 状態を平面に描いたもの](img/frenet_frame.png)

参照線上の点（`ref_s`、`ref_x`、`ref_y`、`ref_yaw`、`ref_curvature`）を基準に、状態を相互に変換します。左は参照線の各点で `d = +3 m` と `d = −3 m` の状態を `frenet_to_cartesian` に渡して得た位置と向き（矢印）です。右はそのときの対地速度で、`ds/dt` は同じ 5 m/s でも、カーブの外側では速く（最大 9.4 m/s）、内側では遅く（最小 0.6 m/s）なります。内側で速度が 0 に近づく場所は、横ずれが曲率半径とほぼ等しくなる場所で、左図では青い線が尖って見えます。Frenet 座標は `|d|` が曲率半径より小さい範囲で使います。

ここで得た直交座標の状態を `cartesian_to_frenet` に戻すと、元の `d` と `ds/dt` に 1e-14 以下の誤差で一致します。`cartesian_to_frenet` は、渡された参照点が車両から参照線へ下ろした垂線の足であることを前提にしていて、射影はしません。`d_d` と `d_dd` は時間ではなく `s` についての微分です。

## η³ スプラインに速度プロファイルを付ける

`eta3_trajectory`

![η³ 軌道と速度指令](img/eta3_trajectory.png)

姿勢の列を通る η³ スプライン（形は [`curve-paths.eta3_spline`](../curve-paths/README.md) と同じ）に、最大速度・加速度・ジャークを守る 7 区間の速度プロファイルを付け、時刻ごとの位置、速度 `v`、角速度 `omega` を返します。左と中央は上流のデモ経路（18.6 m）で、0 から加速して 2 m/s で巡航し、止まって終わります（13.8 秒）。制限が掛かるのは接線方向の速度・加速度・ジャークだけです。曲率の大きいループでは `omega` が約 9 rad/s に達しているので、旋回の制限は返ってきた `omega` を見て別に確認します。

右は巡航に入れない短い経路（5.24 m、`max_vel=5`）です。上流の式はピーク速度を高く見積もるので、プロファイルが経路より長くなり、`velocity_profile="upstream"` では速度が 1.57 m/s から 0 付近へ跳び、負の値（−0.12 m/s）も出ます。既定の `"corrected"` はピーク 1.50 m/s で連続に加減速し、ちょうど終点で止まります。巡航区間があり `initial_accel=0` なら両者は一致します。

## 動作の手本を別の場所で再生する：DMP

`dmp_fit` / `dmp_rollout`

```python
model = ctx.tool("trajectory-generation.dmp_fit", demonstration=demo_xy, duration=4.71)
replay = ctx.tool("trajectory-generation.dmp_rollout", weights=model["weights"],
                  start=new_start, goal=new_goal, duration=4.71, dt=model["dt"])
```

![DMP の学習と再生](img/dmp.png)

`dmp_fit` は手本の軌道 1 本（上流デモのノイズ入り曲線、472 点）から基底関数 10 個の重みを求め、`dmp_rollout` はその重みを使って任意の始点・終点の間で動きを再生します。

- 左：同じ始点・終点で再生すると、ノイズをならした形で手本をなぞります（青、終点での誤差 0.05）。始点と終点を変えると（橙）、形は次元ごとに「終点 − 始点」の比で拡大されます。この例では y 方向の差が約 1.5 倍になったので、山の高さも 1.07 から 1.8 に増えています。ある次元で始点と終点が近いとその次元は平らになり、符号が逆だと形が反転します。
- 右：`duration` を 2 倍にすると、既定では同じ形を半分の速さで最後まで再生します（緑、9.4 秒）。上流はつねに手本と同じステップ数だけ積分するので、`n_steps=model["n_samples"]` を渡すと動きの途中（4.7 秒、× 印）で止まり、終点から 2.9 離れたままです。

![3 通りの再生](img/dmp_rollout.gif)

同じ時計で 3 通りの再生を並べた動画です。星印がそれぞれの終点です。`dmp_rollout` は衝突も関節の制限も見ないので、腕に使う場合は別に確認します。

## 粗い経路を締めて滑らかにする：Elastic Bands

`elastic_bands`

![Elastic Bands の更新](img/elastic_bands.png)

格子地図上の粗い経路を「泡」（障害物に触れない円）の列で覆い、縮む力と障害物から離れる力で変形させます。座標はメートルではなく**セル**で、障害物は `obstacles`（各点を中心とした一辺 `obstacle_size` セルの正方形）か `occupancy_grid` で渡します。上流デモの入力では、更新 50 回で経路長が 1445 から 1221 セルに縮み、泡の数は 11 から 37 に増えます（泡は途中で挿入・削除されます）。

![帯が締まっていく様子](img/elastic_bands.gif)

帯は縮むので、障害物との最小距離は初期の 39 セルから 19 セルに減っています。`collision_free` は地図と照合した結果で、この例では `True` です。与えられた経路を変形するだけなので、迷路のような地図で経路を探す用途には使えません。

## 粒子群で目標へ向かう

`particle_swarm`

![粒子群の最良位置の軌跡](img/particle_swarm.png)

円形の障害物（`[x, y, radius]`）の間で、粒子群の最良位置が目標へ近づいていく軌跡を返します。左は乱数の種を変えた 3 回の結果で、どれも `found: True`、長さは 125〜132 m です（直線距離は約 110 m）。軌跡は群れの最良位置の履歴なので、1 ステップで数 m 跳ぶことがあり、滑らかではありません。右の `cost_history` は 150 回の反復で 1e-10 程度まで下がっています。結果は乱数に依存するので、再現したい場合は `seed` を渡します。局所的な最適化なので、込み入った地図の経路計画には `grid-planning` などを使います。

## GaP のグラフ：車線を走り、道が塞がれていたら停止軌道を計画する

`frenet_optimal` は 1 周期分のツールなので、走行させるにはループが必要です。次のグラフでは、スクリプトノード `drive` が `ctx.tool("trajectory-generation.frenet_optimal", ...)` を周期ごとに呼びます。コースの終端に着けば `arrived: True`、通過できる候補がなくなれば `arrived: False` と最後に成功した周期の状態を返します。後者の場合は条件分岐で `brake` に進み、同じツールを `longitudinal_mode="merging_and_stopping"` で 1 回呼んで、その状態から止まる軌道を計画します。最初の `densify` は、5 点しかないコースを `curve-paths.cubic_spline` で 1.5 m 間隔に取り直しています（参照線の経由点が粗いと向きや速度がずれる、という SKILL.md の注意への対処です）。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で組んでいます。`drive` の出力のスカラー値を `Ref` で `brake` の入力につないでいます。

```python
sg.add_node("densify", type="tool", tool="curve-paths.cubic_spline",
            inputs={"waypoints": course, "ds": 1.5})
sg.add_node("drive", type="script", script="scripts/drive.py",
            inputs={"reference": Ref("densify.path"), "obstacles": obstacles,
                    "target_speed": 8.33, "start_speed": 2.78, "start_d": 2.0, "stop_distance": 18.0})
sg.add_node("brake", type="tool", tool="trajectory-generation.frenet_optimal",
            inputs={"reference": Ref("densify.path"), "obstacles": obstacles,
                    "longitudinal_mode": "merging_and_stopping", "stop_s": Ref("drive.stop_s"),
                    "s": Ref("drive.s"), "speed": Ref("drive.speed"), "accel": Ref("drive.accel"),
                    "d": Ref("drive.d"), "d_d": Ref("drive.d_d"), "d_dd": Ref("drive.d_dd")})
sg.add_conditional_edges("drive", {"True": "arrived", "False": "brake"},   router_field="arrived")
sg.add_conditional_edges("brake", {"True": "stopped", "False": "no_stop"}, router_field="found")
```

スクリプトは [`graph/scripts/drive.py`](graph/scripts/drive.py) です。保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:follow_lane_or_stop -->
```mermaid
flowchart LR
  subgraph wf__lane["lane — subgraph lane_sg"]
    direction LR
    lane_sg__densify["densify<br/><i>curve-paths.cubic_spline</i>"]
    lane_sg__drive[/"drive<br/><i>scripts/drive.py</i>"/]
    lane_sg__brake["brake<br/><i>trajectory-generation.frenet_optimal</i>"]
    lane_sg__arrived(("arrived"))
    lane_sg__stopped(("stopped"))
    lane_sg__no_stop(("no_stop"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> lane_sg__densify
  wf__lane -- "arrived" --> wf__done
  wf__lane -- "stopped" --> wf__done
  wf__lane -- "no_stop" --> wf__abort
  wf__lane -- "error" --> wf__abort
  lane_sg__densify --> lane_sg__drive
  lane_sg__drive -- "True" --> lane_sg__arrived
  lane_sg__drive -- "False" --> lane_sg__brake
  lane_sg__brake -- "True" --> lane_sg__stopped
  lane_sg__brake -- "False" --> lane_sg__no_stop
  lane_sg__densify -. "path" .-> lane_sg__drive
  lane_sg__densify -. "path" .-> lane_sg__brake
  lane_sg__drive -. "stop_s" .-> lane_sg__brake
  lane_sg__drive -. "s" .-> lane_sg__brake
  lane_sg__drive -. "speed" .-> lane_sg__brake
  lane_sg__drive -. "accel" .-> lane_sg__brake
  lane_sg__drive -. "d" .-> lane_sg__brake
  lane_sg__drive -. "d_d" .-> lane_sg__brake
  lane_sg__drive -. "d_dd" .-> lane_sg__brake
```
<!-- /mermaid:follow_lane_or_stop -->

`gap run examples/trajectory-generation/graph --skills .` で実行した結果です。この実行では `s` = 66 m の位置に道幅いっぱいの障害物の列を置いてあります。`drive` は 34 周期走ったところ（`s` = 37.0 m）で 270 本の候補すべてが衝突となり、`arrived: False` を返しました。計画の先読みが 4〜5 秒あるので、障害物の約 29 m 手前で気づいています。`brake` は 5.0 秒で止まる軌道を見つけ（`found: True`）、`s` = 61.0 m、障害物の列の約 5 m 手前で停止します。減速の最大は 2.95 m/s²、軌道と障害物の点との最小距離は 2.04 m で、`robot_radius` の 2 m をわずかに上回るだけです。

![グラフの実行結果](img/graph_result.png)

`brake` が返すのは停止までの軌道 1 本で、それを実際にたどる処理はこのグラフには含めていません。追従には `path-tracking` のツールを使います。
