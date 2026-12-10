# localization の動作例

[English](README.en.md) | 日本語

自己位置推定フィルタ 11 ツールの動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/localization/make.py`）。ツールの引数と注意点は [`tools/localization/SKILL.md`](../../tools/localization/SKILL.md) にあります。

このバンドルのツールはどれも**フィルタの 1 ステップ**で、状態を持ちません。前回の信念（`x`/`P`、`particles`/`weights`、`ensemble`、`belief`/`residual`）を渡すと新しい信念が返るので、それを次の呼び出しに渡します。そのため `make.py` は走行をシミュレーションし（雑音は乱数種を固定）、周期ごとにツールを 1 回呼んでいます。

```python
x, P = [0.0, 0.0, 0.0, 0.0], np.eye(4).tolist()          # [x, y, yaw, v]
for u, z in zip(controls, fixes):                        # u = [v, yaw_rate], z = GPS の [x, y]
    out = ctx.tool("localization.ekf_step", x=x, P=P, u=u, z=z, dt=0.1)
    x, P = out["x"], out["P"]
```

走行は PythonRobotics のデモと同じで、指令 `[1 m/s, 0.1 rad/s]` で半径 10 m の円を 50 秒（500 ステップ）走ります。オドメトリには標準偏差 `[1 m/s, 30 deg/s]` の雑音を乗せています。真値と推測航法（デッドレコニング）はどちらも `localization.motion_model` を呼んで進めています。

## 6 種のフィルタを同じ走行で比べる

`motion_model` / `ekf_step` / `ukf_step` / `ckf_step` / `enkf_step` / `particle_filter_step` / `histogram_filter_step`

![同じ走行での 6 フィルタの経路と誤差](img/comparison.png)

左が経路、右が位置誤差（2 秒の移動 RMS、対数軸）です。センサはフィルタごとに違います。

| ツール | 観測 | この走行の位置 RMSE |
|---|---|---|
| `ekf_step` / `ukf_step` / `ckf_step` | GPS 相当の `[x, y]`（雑音 0.5 m） | 0.32 m（3 つともほぼ同じ） |
| `enkf_step`（20 メンバー） | ランドマーク 4 個への距離（雑音 0.2 m）と方位（1 deg）、20 m 以内 | 0.18 m |
| `particle_filter_step`（100 粒子） | 同じランドマークへの距離のみ | 0.17 m |
| `histogram_filter_step` | 距離のみ、到達 10 m・雑音 2 m、初期位置は未知、方位は既知 | 2.43 m |
| （推測航法） | なし | 6.47 m |

- 推測航法は 17 秒あたりから誤差が増え続け、最後は 10 m を超えます。どのフィルタも誤差が増えません。
- この走行は 1 ステップあたりの旋回が小さいので、`ekf_step`・`ukf_step`・`ckf_step` の差は図では見えません。ヤコビアンを書かずに済ませたいときは `ukf_step` か `ckf_step`（調整パラメータなし）を選びます。
- `histogram_filter_step` だけ誤差が大きいのは、わざと粗いセンサ（上流デモの設定）と未知の初期位置を与えているためです。詳細は下の節にあります。

### EKF：GPS の点と 3σ 楕円

![EKF の推定と共分散楕円](img/ekf.gif)

灰色の点が毎ステップの GPS 観測、赤い楕円が `P` の左上 2×2 から描いた 3σ 楕円です。観測は 0.5 m ばらつきますが、推定（青）は真値（黒）に沿い、推測航法（橙）だけが離れていきます。`z=None` を渡すと予測だけを行うので、GPS が届かない周期も同じツールで処理できます。

### 粒子フィルタとアンサンブルカルマンフィルタ：ランドマークからの距離

![粒子とアンサンブルの動き](img/landmark_filters.gif)

左が全体、右が真値のまわり 2.4 m の拡大です。赤い点が `particle_filter_step` の 100 粒子、青い四角が `enkf_step` の 20 メンバーで、緑の線はその時刻に測れているランドマークです。どちらも全粒子を原点に置いて始めています。

- 観測の行の形が違います。`particle_filter_step` と `histogram_filter_step` は `[range, lm_x, lm_y]`、`enkf_step` は `[range, bearing, lm_x, lm_y]` です。
- `seed` には毎ステップ違う値（ステップ番号）を渡します。同じ値を渡し続けると毎回同じ雑音になります。
- 粒子フィルタの `x`/`P` は再サンプリング前の値です。この走行では 500 ステップ中 316 回再サンプリングされました（`resampled`）。

### ヒストグラムフィルタ：初期位置が分からない場合

`histogram_filter_init` / `histogram_filter_step`

![格子上の信念の変化](img/histogram_filter.gif)

![信念の 4 時点](img/histogram_filter.png)

`histogram_filter_init` が一様な格子（60×60、0.5 m）を作り、`histogram_filter_step` が移動分だけずらしてぼかし、距離の観測を掛け合わせます。方位 `yaw` は既知（コンパス）として毎回渡します。

- 最初は 10 m 以内のランドマークが 1 個だけなので、信念はそのランドマークを中心とした**輪**になります（ステップ 1 と 31、誤差 6.8 m と 4.6 m）。
- 2 個目が届くと輪の交点に絞られます（ステップ 81 で 1.1 m、ステップ 150 で 0.2 m）。
- `motion_std` は**セル単位**で毎ステップ掛かるので、止まっていても信念は広がります。`residual` を次の呼び出しに渡さないと、1 セル未満の移動が失われます。
- 60×60 の信念はトレースに毎回 3600 個の数値として残ります。

## 既定のヤコビアンと `"upstream"`：`ekf_step(jacobian=...)`

`ekf_step`

![ヤコビアン 2 種の比較](img/ekf_jacobian.png)

既定の `jacobian="exact"` は「速度の状態は毎回指令値で上書きされる」という実際の運動モデルを微分したものです。`"upstream"` は PythonRobotics の行列で、速度が持ち越されるかのように微分しており、上流と同じ数値になります。

左図は同じ乱数種の走行（500 ステップ、各 20 本）で両者の位置 RMSE を比べたものです。`R` は既定（1 m）のまま、シミュレーション側の GPS 雑音だけを変えています。

| GPS 雑音 | `"exact"` | `"upstream"` | `"exact"` が良かった本数 |
|---|---|---|---|
| 1.0 m（既定の `R` と一致） | 0.47 m | 0.59 m | 20 / 20 |
| 0.5 m | 0.35 m | 0.35 m | 14 / 20 |
| 0.25 m | 0.32 m | 0.26 m | 0 / 20 |

- `R` が実際の雑音と合っていれば `"exact"` が全走行で良くなります。
- 右図のとおり `"upstream"` は `P` を大きく見積もります（位置の 1σ が 0.69 m、`"exact"` は 0.44 m）。そのぶん観測を強く信用するので、GPS が `R` より実際には良い場合（0.25 m）は `"upstream"` のほうが誤差が小さくなりました。これはヤコビアンの優劣ではなく `R` の合わせ方の問題で、`R` を実際の雑音に合わせるのが先です。
- 上流の数値を再現したいときだけ `jacobian="upstream"` を使います。

## 速度スケール係数の推定

`ekf_velocity_correction_step`

![スケール係数の推定](img/velocity_correction.png)

状態を `[x, y, yaw, v, s]` の 5 個にして、指令速度と実際の速度の比 `s` を一緒に推定します。ここではロボットが実際には指令の 0.9 倍で走っています。推測航法は 2.5 m ずれますが、フィルタは 0.09 m です。

- 既定の `jacobian="exact"` では、10 秒以降の `s` の平均が 0.89 になります（真値 0.9）。`"upstream"` は上流の数値を再現しますが、平均 1.18 と偏ります。
- `s` の推定値は 1 ステップごとには大きく揺れます。数秒の平均を使うか、係数が一定なら `Q[4][4]` を小さくします。
- 位置だけなら、同じ観測で通常の `ekf_step` も同程度（0.09 m）でした。このツールの価値は係数 `s` そのものが得られることです。
- `P` と `Q` は 5×5、既定の `R` は `diag([0.1, 0.1])**2` で、`ekf_step` とは違います。

## GPS と IMU の融合

`gps_imu_fusion_init` / `gps_imu_fusion_step`

![GPS/IMU 融合](img/gps_imu_fusion.png)

上流のシミュレーションと同じ条件です。8 の字を 50 秒走り、IMU（機体座標の `[ax, ay, yaw_rate]`、20 Hz、バイアスあり）で予測し、GPS（1 Hz、雑音 0.8 m）が届いたステップだけ `gps=[x, y]` を渡します。20〜30 秒は GPS が途切れます（灰色の帯）。

| 設定 | 位置 RMSE | 途絶中の最大誤差 |
|---|---|---|
| 8 状態（バイアスも推定、既定） | 0.66 m | 0.85 m |
| 5 状態（`estimate_bias=False`） | 2.58 m | 8.0 m |
| IMU のみ（常に `gps=None`） | 15.7 m | 17.6 m |

- 状態の長さでフィルタが決まります（8 個ならバイアスあり、5 個ならなし）。`gps_imu_fusion_init` で作るのが確実です。
- 右図はバイアスの推定値と 1σ の帯です。ジャイロのバイアスは GPS が何回か届いてから動き始め、最終的に真値（破線）の近くに落ち着きます。GPS が途切れている間は推定値が動きません。
- 初期の方位と速度はおおよそ合っている必要があります。方位が大きく違うと収束せず発散します。

## GaP のグラフ：GPS で推定し、信念が広すぎればランドマークでやり直す

フィルタの 1 ステップをグラフの 1 ノードにすると、グラフが走行と同じ長さになってしまいます。そこで **`script` ノードの中で `ctx.tool(...)` を繰り返し呼びます**。次のグラフは 3 つのスクリプトノードでできています。

1. `log`（[`scripts/drive_log.py`](graph/scripts/drive_log.py)）：センサ記録の代わりです。200 ステップの走行をシミュレーションし、GPS は最初の 8 秒だけ届きます。
2. `ekf`（[`scripts/run_ekf.py`](graph/scripts/run_ekf.py)）：記録全体に `localization.ekf_step` を回し、最後の位置の 1σ（`sqrt(Pxx + Pyy)`）が `max_std` 以下なら `confident: True` を返します。
3. `particle_filter`（[`scripts/run_pf.py`](graph/scripts/run_pf.py)）：`confident` が `False` のときだけ実行され、ランドマークへの距離で `localization.particle_filter_step` を回します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

スクリプトノードの中身は次のとおりです（`run_ekf.py` の要点）。

```python
def run(ctx: NodeContext, *, controls: list[list[float]], fixes: list[list[float] | None],
        max_std: float, dt: float = 0.1) -> Output:
    x, P = [0.0, 0.0, 0.0, 0.0], [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for u, z in zip(controls, fixes, strict=True):
        belief = ctx.tool("localization.ekf_step", x=x, P=P, u=u, z=z, dt=dt)   # z=None は予測のみ
        x, P = belief["x"], belief["P"]
        ...
    return {"path": path, "position_std": stds, "final_std": stds[-1], "confident": stds[-1] <= max_std}
```

グラフ側は [`make.py`](make.py) の `build_graph()` で組んでいます。

```python
sg = Subgraph(name="localize_sg")
sg.add_node("log", type="script", script="scripts/drive_log.py",
            inputs={"steps": 200, "gps_until": 80, "seed": 5, "landmarks": LANDMARKS})
sg.add_node("ekf", type="script", script="scripts/run_ekf.py",
            inputs={"controls": Ref("log.controls"), "fixes": Ref("log.fixes"), "max_std": 1.0})
sg.add_node("particle_filter", type="script", script="scripts/run_pf.py",
            inputs={"controls": Ref("log.controls"), "ranges": Ref("log.ranges")})
sg.add_conditional_edges("ekf", {"True": "gps_ok", "False": "particle_filter"},
                         router_field="confident")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:localize_with_fallback -->
```mermaid
flowchart LR
  subgraph wf__localize["localize — subgraph localize_sg"]
    direction LR
    localize_sg__log[/"log<br/><i>scripts/drive_log.py</i>"/]
    localize_sg__ekf[/"ekf<br/><i>scripts/run_ekf.py</i>"/]
    localize_sg__particle_filter[/"particle_filter<br/><i>scripts/run_pf.py</i>"/]
    localize_sg__gps_ok(("gps_ok"))
    localize_sg__used_landmarks(("used_landmarks"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> localize_sg__log
  wf__localize -- "gps_ok" --> wf__done
  wf__localize -- "used_landmarks" --> wf__done
  wf__localize -- "error" --> wf__abort
  localize_sg__log --> localize_sg__ekf
  localize_sg__particle_filter --> localize_sg__used_landmarks
  localize_sg__ekf -- "True" --> localize_sg__gps_ok
  localize_sg__ekf -- "False" --> localize_sg__particle_filter
  localize_sg__log -. "controls" .-> localize_sg__ekf
  localize_sg__log -. "fixes" .-> localize_sg__ekf
  localize_sg__log -. "controls" .-> localize_sg__particle_filter
  localize_sg__log -. "ranges" .-> localize_sg__particle_filter
```
<!-- /mermaid:localize_with_fallback -->

`gap run examples/localization/graph --skills .` で実行した結果です。

![グラフの実行結果](img/graph_result.png)

GPS が途切れた 8 秒以降、EKF は予測だけになり、自分で報告する 1σ（青の破線）が伸びて最後は 2.74 m になります。`max_std`（1 m）を超えるので `confident: False` となり、`particle_filter` に分岐しました（上の図で塗られているノード）。粒子フィルタの経路は位置 RMSE 0.13 m で、EKF の 1.14 m、推測航法の 2.91 m より真値に近くなっています。分岐の判定に使ったのは真値ではなく、フィルタ自身が返す `P` です。

スクリプトの中の `ctx.tool` 呼び出しもトレースに 1 回ずつ記録されます。粒子 100 個 × 200 ステップのこのグラフでは `graph/trace/` が約 20 MB になります（`trace/` は git の管理外です）。
