# path-tracking の動作例

[English](README.en.md) | 日本語

経路追従・位置決め制御ツール 11 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/path-tracking/make.py`）。ツールの引数と注意点は [`tools/path-tracking/SKILL.md`](../../tools/path-tracking/SKILL.md) にあります。

このバンドルのツールは「制御 1 周期ぶん」です。状態と参照経路を渡すと指令（`steer`/`accel` または `v`/`omega`）が返り、ツールは何も覚えていません。制御則の記憶（前回の目標点の番号など）は戻り値に入っているので、次の呼び出しにそのまま渡します。車両を動かすのは呼び出し側で、`make.py` では運動学的な二輪モデルを 1 周期ぶん積分しています。

```python
memory = {}
while not done:
    out = ctx.tool("path-tracking.pure_pursuit", state=[x, y, yaw, v], path=path,
                   target_speed=10 / 3.6, wheelbase=2.5, max_steer=0.785, **memory)
    # state=[12.0, -4.2, -0.1, 2.78] のとき：
    # {"steer": -0.785, "accel": 0.0, "target_index": 125, "nearest_index": 104,
    #  "lookahead": 2.28, "target_point": [12.37, -5.75]}
    memory = {"last_target_index": out["target_index"], "nearest_index": out["nearest_index"]}
    apply(out["steer"], out["accel"])
```

参照経路は `curve-paths.cubic_spline` で 7 個の経由点を通したもの（長さ約 118 m）で、その出力 `path` / `yaw` / `curvature` をそのまま各ツールに渡しています。車両はホイールベース 2.5 m、最大舵角 45 度、目標速度 10 km/h です。上流の既定ホイールベースは制御則ごとに違う（2.9 m / 0.5 m / 2.5 m）ので、`wheelbase` と `max_steer` は必ず自分の車両の値を渡してください。

## 6 種の経路追従制御の比較

`simulate`（`controller="pure_pursuit" | "stanley" | "rear_wheel_feedback" | "lqr_steer" | "lqr_speed_steer"`）/ `mpc_speed_steer`

![6 種の制御の軌跡・横ずれ・速度](img/controllers.png)

経路の 2 m 横、静止状態から同じ条件で走らせた結果です。5 種の操舵則は `simulate`（閉ループをまとめて回して軌跡と横ずれを返すツール）で、`simulate` が扱わない `mpc_speed_steer` は `make.py` の中で 1 周期ずつ呼んで回しています。

```python
out = ctx.tool("path-tracking.simulate", controller="stanley", path=path, yaw=yaw,
               curvature=curvature, initial_state=[0.0, 2.0, 0.0, 0.0],
               target_speed=10 / 3.6, wheelbase=2.5, max_steer=0.785)
# {"trajectory": [[x, y, yaw, v], ...], "time": [...], "reached_goal": True,
#  "max_cross_track_error": 2.16, "rms_cross_track_error": 0.59, "reason": "ok"}
```

- `pure_pursuit` は経路の点列だけで動く堅牢な既定です。先読み点へ向かう円弧で戻るので、合流時に経路をまたいで数回振れ、カーブでも横ずれが残ります（15 秒以降で最大 0.29 m）。
- `stanley` はゆっくり合流し、行き過ぎません。カーブでの横ずれは最大 0.24 m です。
- `rear_wheel_feedback`、`lqr_steer`、`lqr_speed_steer`、`mpc_speed_steer` は曲率（MPC は予測）を使うので、合流後の横ずれは 0.04〜0.06 m に収まります。滑らかなスプライン経路に向いています。
- 速度（右下）：目標速度が一定の 4 種は終点でも 10 km/h のままで、止まりません。`simulate` の `reached_goal` は「終点に着いた」という判定で、停止までは行いません。`lqr_speed_steer` は上流のデモと同じ速度計画（最後の 40 点で減速）を使い、MPC には終点手前 7 m から下がる `speed_profile` を渡したので、この 2 つだけが減速しています。
- `lqr_speed_steer` が最初の 5 秒ほど進まないのは、上流の速度計画が経路の最初の点も減速させているためです。開始点付近にいる間は 1 km/h で這います。
- MPC の速度は一定にならず、目標の 2.78 m/s に対して 2.5〜3.3 m/s の間を揺れています。MPC は速度・加速度・舵角・舵角速度の上限を引数で明示でき、予測区間の軌道も返しますが、1 回の呼び出しに数十ミリ秒かかります（他の 5 つは 1 ミリ秒程度）。

![6 台の走行](img/controllers.gif)

## 1 回の呼び出しが返すもの

`pure_pursuit` / `stanley` / `rear_wheel_feedback` / `lqr_steer` / `lqr_speed_steer` / `mpc_speed_steer`

![1 回の呼び出しと、横ずれに対する舵角指令](img/one_step.png)

左は同じ状態から各ツールを 1 回呼んだ結果です。`pure_pursuit` は先読み点 `target_point`、`stanley` は追従している経路点 `target_index` と符号つきの横ずれ `cross_track_error`、`mpc_speed_steer` は予測区間の軌道 `predicted` を返します。

右は直線経路に対して車両を横にずらし（向きは経路と平行、10 km/h）、6 つのステップツールが返す `steer` を並べたものです。

- `stanley` 以外は 1 m ほどのずれで最大舵角に張り付きます。`stanley` は `atan(gain * e / v)` なので緩やかです。
- `lqr_steer` と `lqr_speed_steer` の既定（`feedback="saturate"`）は、フィードバック舵角を舵角の上限で切るだけです。どれだけ離れても経路へ戻る向きの最大舵角になります。
- **`feedback="upstream"`（黒の一点鎖線）は PythonRobotics と同じく、切る前にフィードバック舵角を ±π に丸めます。** そのため横ずれが約 5.4 m を超えると指令の符号が反転し、経路から離れる向きに舵を切ります。5 m 以内では既定と同じ値です（差は 2e-16 rad 以下）。上流の挙動を再現したいとき以外は既定のままにしてください。

![LQR フィードバックの既定と上流](img/lqr_wrap.png)

反転が起きるずれの大きさは一定ではなく、速度や向きの誤差で変わります（5.4 m は 10 km/h・向きの誤差なし・誤差が変化していない場合の値です）。上の図は経路の 3 m 横、静止状態から `simulate(controller="lqr_steer")` を走らせたものです。既定（`lqr_feedback="saturate"`）は経路に戻って終点に着きます（`reached_goal: True`、合流後を含む横ずれの RMS は 0.70 m）。`lqr_feedback="upstream"` は発進直後に経路から離れる向きへ舵を切り、約 11 m 離れたまま経路と平行に走り続けて `reached_goal: False` になります。

## 目標姿勢への移動：move_to_pose

`move_to_pose`

![5 つの開始姿勢からの move_to_pose](img/move_to_pose.png)

差動二輪（ユニサイクル）を目標姿勢 `[x, y, theta]` へ導く `(v, omega)` を返します。記憶は持たないので、測った姿勢を毎回渡すだけです。5 つの開始姿勢から 0.01 s 周期で回しました。

- 目標が後ろにある場合（赤）は後退で近づきます。
- 位置が `goal_tolerance`（既定 1 mm）に入ると `at_goal: True` とゼロ指令を返します。その時点の向きは目標の 90 度に対して 86〜99 度で、向きは厳密には合いません。
- 既定のゲインと速度上限（15 m/s、7 rad/s）は上流のシミュレーション用の値です。実機では `max_linear_speed` / `max_angular_speed` とゲインを必ず指定してください。

## 障害物の間を抜ける：dynamic_window

`dynamic_window`

![Dynamic Window Approach の走行](img/dynamic_window.gif)

状態 `[x, y, yaw, v, omega]`、ゴール、障害物の点（ライダーの反射点など）を渡すと、加速度の制約内で届く `(v, omega)` を総当たりで評価し、最良のものと、その指令で 3 秒進んだ予測軌道 `trajectory`（橙）を返します。候補すべての軌道は返りません。地図は上流のデモと同じです。

![走った経路と指令](img/dynamic_window.png)

- 221 周期（22.1 s）で `at_goal: True` になります。`at_goal` はゴールから `robot_radius`（1 m）以内という意味で、ツール自身は止めません。
- 速度は `max_accel` 0.2 m/s² で 1 m/s 近くまで上がり、あとは角速度だけで障害物を避けています。
- すべての候補が衝突する場合は `found: False` とゼロ指令を返します（四方を囲まれた状態で確認：`reason: "every sampled trajectory collides with an obstacle"`）。
- 貪欲な局所計画なので、凹んだ障害物には捕まります。大域経路は計画バンドルで作ってください。

## 参照状態への非線形 MPC：C/GMRES

`cgmres_simulate` / `cgmres_nmpc`

経路ではなく参照状態 `[x, y, yaw, v]`（既定は原点で静止）へ車両を導く非線形 MPC です。モデルは `yaw' = v / wheelbase * sin(steer)`、`v' = accel` で、制御則の記憶は `solution` 行列だけです。`cgmres_nmpc` が制御 1 周期ぶん、`cgmres_simulate` はそれを `steps` 回まわした閉ループです。

```python
solution, t = None, 0.0
while not done:
    t += 0.01
    out = ctx.tool("path-tracking.cgmres_nmpc", state=[x, y, yaw, v], time=t, solution=solution)
    if not out["ok"]:
        break                                  # 解が得られない：止める
    solution = out["solution"]
    apply(out["accel"], out["steer"])
```

![C/GMRES の走行](img/cgmres_nmpc.gif)

上流のデモの開始状態から `cgmres_nmpc` を 0.01 s 周期で呼び続けたものです。橙は各呼び出しが返す予測軌道 `predicted` で、予測区間（題の horizon）は 0 から始まって時間とともに伸びます。必ず `dt` ごとに、前回の `solution` と測った状態を渡して呼んでください。

![3 つの開始状態からの cgmres_simulate](img/cgmres.png)

3 つの開始状態から `cgmres_simulate`（1500 周期 = 15 秒）を走らせた結果です。丸と矢印が開始姿勢、四角が最終位置、× は `ok: False` で打ち切られた位置です。左は既定の引数、中央は PythonRobotics のソルバーをそのまま使う上流モード（`gmres_update="upstream"`、`steer_gradient="upstream"`、上流のデモと同じ時計にする `time_scale=10`）、右は参照までの距離です。

既定のコスト（`cost="arrival"`）は、上流の 2 次コストに横ずれと方位の項を足したものです。上流のコストだけでは、目標の真横で止まったままが最適解になるためです（`cost="upstream"` で上流のコストに戻せます。真横 5 m から始めた 3 本目の上流モードが動かないのはこのためです）。

下の表と要約は `make.py` が実行のたびに書き直します（図の凡例の数値も同じ実行のものです）。

<!-- cgmres:results -->
| start `[x, y, yaw, v]` | mode | `ok` | `reached` | `position_error` [m] | final speed [m/s] | `recoveries` / `escapes` / `restarts` | `max_f_norm` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `[-4.5, -2.5, 0.79, -1.0]` | default | `True` | `True` | 0.001 | -0.001 | 270 / 0 / 1 | 0.097 |
| `[5.0, -5.0, 3.00, 0.5]` | default | `True` | `True` | 0.006 | +0.003 | 318 / 0 / 1 | 0.100 |
| `[0.0, 5.0, 0.00, 0.0]` | default | `True` | `True` | 0.024 | -0.011 | 320 / 1 / 1 | 0.099 |
| `[-4.5, -2.5, 0.79, -1.0]` | upstream | `True` | `True` | 0.049 | -0.008 | 0 / 0 / 0 | 13.487 |
| `[5.0, -5.0, 3.00, 0.5]` | upstream | `False` | `False` | 7.002 | +1.000 | 0 / 0 / 0 | 71831.609 |
| `[0.0, 5.0, 0.00, 0.0]` | upstream | `True` | `False` | 5.000 | -0.000 | 0 / 0 / 0 | 5.331 |

既定の引数：3 本のうち `ok: True` が 3 本、`reached: True` が 3 本。`ok: True` の走行の `position_error` は 0.001〜0.024 m。

上流モード：3 本のうち `ok: True` が 2 本、`reached: True` が 1 本。`ok: True` の走行の `position_error` は 0.049〜5.000 m。

`cgmres_nmpc` を 700 回（7 秒ぶん）呼んだ閉ループの状態と、`cgmres_simulate` の同じ時刻の行との差は最大 4.2e-14。この間に返った `recovery` の値：`cold_start`, `newton`, `none`。
<!-- /cgmres:results -->

- `ok` は「解が得られ続けた」という意味です。参照に着いたかどうかは `reached` と `position_error` で確かめてください。
- `cgmres_simulate` は途中で打ち切らず、必ず `steps` 周期まわします。`reached` は最後の状態だけを見ます。
- 上流モードには安全策がなく、解が発散した時点で `ok: False` を返します。既定では解の最適性誤差 `f_norm` が `residual_limit`（0.1）を超えると修正してから先へ進み、その回数が `recoveries` / `restarts` に出ます。
- 用途は「小型車両を位置・向き・速度ごと 1 つの状態へ寄せる」ことです。経路追従や障害物回避には使えません（`mpc_speed_steer` や `move_to_pose` を使います）。

## GaP のグラフ：ロールアウトで制御則を確かめ、だめなら別の制御則で走る

`simulate` は失敗を例外ではなく `reached_goal: False` で返すので、グラフの条件分岐にそのまま使えます。次のグラフは、経由点からスプライン経路を作り（`spline`、点の間隔 0.5 m）、経路の 3 m 横から、制限時間 60 秒（`max_time=60`）でまず `lqr_speed_steer` を `simulate` で確かめ（`check_lqr`）、`reached_goal` が `False` なら pure pursuit で確かめ直し（`check_pp`）、通った方の制御則で実際の制御ループを回します（`drive_*`）。

`lqr_speed_steer` を先に試すのは、`simulate` の 5 種のうち終点の手前で減速するのがこれだけだからです（上の比較の速度の図）。ただし `simulate` が使う上流の速度計画は「最後の 40 点」を 1 km/h まで落とすので、点の間隔が 0.5 m のこの経路では最後の 20 m を這うことになり、60 秒では終点に着きません。これは今のツールの既定の挙動そのままで、失敗させるための引数は渡していません。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

`drive_*` は script ノードです。[`graph/scripts/drive.py`](graph/scripts/drive.py) が `ctx.tool("path-tracking.<controller>", ...)` を制御周期ごとに呼び、戻り値の記憶を次の呼び出しへ渡し、残りの経路長に応じて `target_speed` を下げて終点で止めます（ステップツールは終点で減速しないので、これは呼び出し側の仕事です）。

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
course = {"path": Ref("spline.path"), "yaw": Ref("spline.yaw"), "curvature": Ref("spline.curvature")}
sg = Subgraph(name="track_sg")
sg.add_node("spline", type="tool", tool="curve-paths.cubic_spline",
            inputs={"waypoints": WAYPOINTS, "ds": 0.5})
sg.add_node("check_lqr", type="tool", tool="path-tracking.simulate",
            inputs={"controller": "lqr_speed_steer", **course, "initial_state": start,
                    "max_time": 60.0, **vehicle})
sg.add_node("drive_pp", type="script", script="scripts/drive.py",
            inputs={"controller": "pure_pursuit", **course, "initial_state": start, **vehicle})
sg.add_conditional_edges("check_lqr", {"True": "drive_lqr", "False": "check_pp"},
                         router_field="reached_goal")
sg.add_conditional_edges("check_pp", {"True": "drive_pp", "False": "no_controller"},
                         router_field="reached_goal")
sg.set_on_error("error")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。経路のような長いリストはサブグラフの入力型にできないので、スプラインから走行までを 1 つのサブグラフに収めています。

<!-- mermaid:check_then_drive -->
```mermaid
flowchart LR
  subgraph wf__track["track — subgraph track_sg"]
    direction LR
    track_sg__spline["spline<br/><i>curve-paths.cubic_spline</i>"]
    track_sg__check_lqr["check_lqr<br/><i>path-tracking.simulate</i>"]
    track_sg__check_pp["check_pp<br/><i>path-tracking.simulate</i>"]
    track_sg__drive_lqr[/"drive_lqr<br/><i>scripts/drive.py</i>"/]
    track_sg__drive_pp[/"drive_pp<br/><i>scripts/drive.py</i>"/]
    track_sg__drove_lqr(("drove_lqr"))
    track_sg__no_controller(("no_controller"))
    track_sg__drove_pp(("drove_pp"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> track_sg__spline
  wf__track -- "drove_lqr" --> wf__done
  wf__track -- "drove_pp" --> wf__done
  wf__track -- "no_controller" --> wf__abort
  wf__track -- "error" --> wf__abort
  track_sg__drive_lqr --> track_sg__drove_lqr
  track_sg__drive_pp --> track_sg__drove_pp
  track_sg__spline --> track_sg__check_lqr
  track_sg__check_lqr -- "True" --> track_sg__drive_lqr
  track_sg__check_lqr -- "False" --> track_sg__check_pp
  track_sg__check_pp -- "True" --> track_sg__drive_pp
  track_sg__check_pp -- "False" --> track_sg__no_controller
  track_sg__spline -. "path" .-> track_sg__check_lqr
  track_sg__spline -. "yaw" .-> track_sg__check_lqr
  track_sg__spline -. "curvature" .-> track_sg__check_lqr
  track_sg__spline -. "path" .-> track_sg__check_pp
  track_sg__spline -. "yaw" .-> track_sg__check_pp
  track_sg__spline -. "curvature" .-> track_sg__check_pp
  track_sg__spline -. "path" .-> track_sg__drive_lqr
  track_sg__spline -. "yaw" .-> track_sg__drive_lqr
  track_sg__spline -. "curvature" .-> track_sg__drive_lqr
  track_sg__spline -. "path" .-> track_sg__drive_pp
  track_sg__spline -. "yaw" .-> track_sg__drive_pp
  track_sg__spline -. "curvature" .-> track_sg__drive_pp
```
<!-- /mermaid:check_then_drive -->

`gap run examples/path-tracking/graph --skills .` で実行した結果です。`check_lqr` は 60 秒の時点で終点の 12.5 m 手前を 0.28 m/s で這っており、`reached_goal: False`（`reason: "max_time reached before the goal"`）を返して `check_pp` に分岐しています（上の図で塗られているノード）。`check_pp` は 46.0 秒で終点に着きます。

![グラフの実行結果](img/graph_result.png)

左の × が `check_lqr` の 60 秒時点の位置です。右は速度で、`check_lqr`（赤）は発進直後と終点手前の 2 か所で 1 km/h に落ちています。`check_pp`（`simulate`）は目標速度一定のまま終点に達して終わりますが、`drive_pp`（script）は終点の手前で減速し、48.8 秒後、終点から 0.25 m、0.18 m/s まで落ちたところで終わっています（`stopped: True`）。
