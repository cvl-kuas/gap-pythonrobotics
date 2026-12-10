# dynamics-control の動作例

[English](README.en.md) | 日本語

動力学と最適制御のツール 8 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/dynamics-control/make.py`）。ツールの引数と注意点は [`tools/dynamics-control/SKILL.md`](../../tools/dynamics-control/SKILL.md) にあります。MPC とロケットのツールは cvxpy を使います（`uv sync --extra dynamics-control`）。

制御器のツールは 1 ステップ分（状態を渡すと指令が返る）、計画のツールは軌道全体を返します。モデルのパラメータはすべて引数です。

```python
lqr = ctx.tool("dynamics-control.inverted_pendulum_lqr", state=[0.0, 0.0, 0.3, 0.0])
# {"u": -21.28, "gain": [0.0, -5.05, 70.94, 30.65]}       state = [x, x_dot, theta, theta_dot]
run = ctx.tool("dynamics-control.inverted_pendulum_simulate", controller="mpc", max_force=10.0)
# {"ok": True, "time": [...], "states": [...], "inputs": [...], "stabilised": True, ...}
```

## 倒立振子：LQR と MPC

`inverted_pendulum_lqr` / `inverted_pendulum_mpc` / `inverted_pendulum_simulate`

![LQR と力を制限した MPC の倒立振子](img/pendulum.gif)

台車に載った振子を 0.3 rad 傾けた状態から立て直します。上が LQR、下が力を ±10 N に制限した MPC（`max_force=10`）で、どちらも `inverted_pendulum_simulate` の結果です。赤い矢印は台車に加えている力です（10 N を 1 m で描画）。力を制限した MPC は立て直しに時間がかかり、その分だけ台車が遠くまで動きます。

![振子の角度・台車位置・力](img/pendulum.png)

同じ初期状態からの 4 通りの閉ループ応答です。

- 制限なしの `LQR` と `MPC` はほぼ重なります（最初の力は −21.3 N と −21.2 N、最終的な台車位置は −1.82 m と −1.83 m）。制約がなければ LQR で十分で、計算も軽く済みます。
- `max_force` は MPC だけに効く制約です。10 N に制限すると最初の 0.3 秒ほど上限に張り付き、台車は −2.18 m まで動きます。
- 既定の重み `q_diag=[0, 1, 1, 0]` は台車の位置を見ないので、振子は立っても台車は約 1.8 m 離れたまま止まります。`q_diag[0]` に重みを置くと（紫）台車は原点へ戻ります。この例では 5 秒後に −0.04 m で、代わりに最初の力は 30 N に増えます。

シミュレータのプラントは制御器と同じ線形モデルなので、大きな角度での挙動は分かりません。

![MPC が予測する角度と力](img/pendulum_mpc.png)

1 ステップ版の `inverted_pendulum_mpc` は、最初の力 `u` のほかにホライズン全体の力 `inputs` と予測状態 `predicted` を返します。予測角度がホライズンの終わりで再び大きくなるのは、終端コストのない有限ホライズンの最適化だからです。実際には毎ステップ最初の力だけを使って解き直すので、閉ループ（上の図）は発散しません。同じ状態に対する `inverted_pendulum_lqr` の力（青丸）は制限なしの MPC とほぼ一致します。解けない制約（例えば `max_force=3, max_angle=0.6`）を渡すと、例外ではなく `ok: False`、`reason: "solver status: infeasible"` が返ります。

## 5 次多項式の 3 次元軌道

`quintic_trajectory_3d`

![5 次多項式の位置・速度・加速度](img/quintic.png)

2 つの状態（位置・速度・加速度）を指定時間で結ぶ 5 次多項式を軸ごとに解き、係数とサンプル列を返します。上段は静止から静止への区間（クアッドロータのデモの 1 辺）で、速度と加速度が両端で 0 になります。下段は両端の速度と加速度を与えた場合で、丸印が指定した境界値です。ドローンに限らず、滑らかな点から点への動きが欲しいときに使えます。速度や加速度の上限は考慮しないので、`duration` は呼び出し側で決めます。

## クアッドロータの軌道追従

`quadrotor_simulate` / `quadrotor_control_step` / `quintic_trajectory_3d`

![既定と上流互換の飛行と高度](img/quadrotor.gif)

`quadrotor_simulate` は、高度 5 m の正方形の 4 頂点を 5 次多項式の区間（1 辺 5 秒）でつなぎ、追従制御器で飛ばします。青が既定、橙が `formulas="upstream"` です（1 周、`laps=1`）。左の 3 次元図は高度の差が見えるよう z 軸を 4.6〜5.2 m に拡大しています。

![上面図・高度・追従誤差](img/quadrotor.png)

- 既定では高度は 5 m のまま（`max_altitude_error` は 0.000）、水平方向は目標から最大 0.14 m です。この誤差は姿勢ループの遅れによるもので、辺の中央（速度が最大になるところ）で大きくなります。
- `formulas="upstream"` は PythonRobotics のループを数値まで再現します。推力が機体の傾きを補正しないため、加減速で機体が傾くたびに高度が最大 0.26 m 下がり、目標からは最大 0.51 m 離れます。上流と数値を比べる用途以外では既定を使います。

![傾きに対する推力指令](img/quadrotor_thrust.png)

1 ステップ版の `quadrotor_control_step` にホバリングの目標を与え、渡す姿勢のロール角だけを変えたものです。既定では推力を `cos(roll) * cos(pitch)` で割るので、鉛直成分は機体が傾いても重さ `m * g` に保たれます。この除数は 0.5 で下限が切られているため、傾きが 60° を超えると高度の維持をあきらめます。`formulas="upstream"` の推力は傾きによらず一定で、傾いた分だけ鉛直成分が不足します。`attitude` には、その推力が実際に作用するときの姿勢を渡します。

## ロケットの動力降下

`rocket_landing`

![ロケットの着陸軌道と推力](img/rocket.gif)

逐次凸化（successive convexification）で、6 自由度ロケットの着陸軌道と飛行時間を同時に求めます。青い線が機体（機体 x 軸の向き）、橙の線が噴射（推力ベクトルの反対向き、長さは推力に比例）、赤い星が着陸点です。慣性系の x が上向きなので、図では x を縦軸にしています。推力 `U` は機体座標系で返るため、`make.py` で状態のクォータニオン（スカラーが先頭）を使って慣性系に回しています。

![全ノードの姿勢と推力・角度の推移](img/rocket.png)

上流のデモの初期状態を `nodes=30` で解いた結果で、15 回の反復で収束しました（`converged: True`、飛行時間 3.83）。前半は推力を下限 0.3 まで絞って落下し、後半は上限 5 でほぼ一杯に噴射します。ジンバル角は、推力を絞っている前半と着陸の直前に上限の 20° に達しています。質量は 3.0 から 2.87 に減ります。

- `ok` だけでなく `converged` を確認してください。反復回数が尽きた場合は `ok: True, converged: False` で、`X`、`U` は最後の反復の値です。
- 既定値は上流の正規化された問題（重力 1、初期質量 3、乾燥質量（下限）2.2、推力 0.3〜5）なので、単位は無次元です。自分の問題も同じように正規化して渡します。
- 計算時間は `nodes` とともに増えます（この環境で 15 ノード約 2 秒、30 ノード約 3 秒）。実時間のループには向きません。

## 2 足歩行の歩行パターン

`bipedal_planner`

![重心と支持脚の動き](img/biped.gif)

線形倒立振子モデルで、指定した歩幅の列から重心（CoM）の軌道と、力学的につじつまの合う着地位置を求めます。赤が重心、濃い青が現在の支持脚、黒い線は支持脚と重心を結んだものです。1 歩は `t_sup=0.8` 秒で、重心は支持脚の真上を通らず、左右の足の間を振れながら進みます。

![目標の足位置と修正後の足位置](img/biped.png)

入力の `footsteps` は 1 歩ごとの相対値 `[前方への歩幅, 左右の間隔, 向き]` で、出力は絶対座標 `[x, y, heading]` です。灰色の枠が指定どおりの足位置（`reference_footsteps`）、青が振子が実際に踏む位置（`modified_footsteps`）で、この例では最大 3.3 cm ずれます。このずれは誤差ではなく、振子の運動に合わせた修正です。橙の破線は上流互換（`com_integration="upstream"` と `walk_primitive="upstream"` の両方）の重心で、既定との差は重心で最大 4.1 cm、足位置で最大 5.1 cm です。差が大きくなるのは向きを変える 3 歩目以降です。

## GaP のグラフ：小さい力で試し、だめなら大きい力で試す

アクチュエータの選定を想定したグラフです。まず力の上限 4 N の MPC で閉ループシミュレーションを行い（`small`）、振子が落ち着かなければ 10 N でやり直します（`large`）。`inverted_pendulum_simulate` は「落ち着かなかった」「途中で QP が解けなくなった」を例外ではなく `stabilised: False` で返すので、その値で条件分岐できます。引数の誤りなどの例外は `on_error` の `error` 出口に流れます。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
common = dict(controller="mpc", initial_state=[0.0, 0.0, 0.3, 0.0], sim_time=5.0, max_angle=0.6)
sg = Subgraph(name="balance_sg")
sg.add_node("small", type="tool", tool="dynamics-control.inverted_pendulum_simulate",
            inputs={**common, "max_force": 4.0})
sg.add_node("large", type="tool", tool="dynamics-control.inverted_pendulum_simulate",
            inputs={**common, "max_force": 10.0})
sg.add_conditional_edges("small", {"True": "balanced_small", "False": "large"},    router_field="stabilised")
sg.add_conditional_edges("large", {"True": "balanced_large", "False": "too_weak"}, router_field="stabilised")
sg.set_on_error("error")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れで、ラベルは分岐の値です。

<!-- mermaid:size_the_actuator -->
```mermaid
flowchart LR
  subgraph wf__balance["balance — subgraph balance_sg"]
    direction LR
    balance_sg__small["small<br/><i>dynamics-control.inverted_pendulum_simulate</i>"]
    balance_sg__balanced_small(("balanced_small"))
    balance_sg__large["large<br/><i>dynamics-control.inverted_pendulum_simulate</i>"]
    balance_sg__balanced_large(("balanced_large"))
    balance_sg__too_weak(("too_weak"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> balance_sg__small
  wf__balance -- "balanced_small" --> wf__done
  wf__balance -- "balanced_large" --> wf__done
  wf__balance -- "too_weak" --> wf__abort
  wf__balance -- "error" --> wf__abort
  balance_sg__small -- "True" --> balance_sg__balanced_small
  balance_sg__small -- "False" --> balance_sg__large
  balance_sg__large -- "True" --> balance_sg__balanced_large
  balance_sg__large -- "False" --> balance_sg__too_weak
```
<!-- /mermaid:size_the_actuator -->

`gap run examples/dynamics-control/graph --skills .` で実行した結果です。4 N では QP は最後まで解けますが（`ok: True`）、力が上限に張り付いている間に台車が −9.3 m まで流され、5 秒では角度が許容値に収まらず `stabilised: False` になります。そのため `large` に分岐し、10 N では `stabilised: True` で `balanced_large` から抜けています。

![グラフの実行結果](img/graph_result.png)
