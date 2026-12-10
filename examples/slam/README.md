# slam の動作例

SLAM の 7 ツールの動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/slam/make.py`）。ツールの引数と注意点は [`tools/slam/SKILL.md`](../../tools/slam/SKILL.md) にあります。

フィルタ系のツール（`ekf_slam_step`、`fastslam1_step`、`fastslam2_step`）は**1 ステップ分**で、状態を持ちません。返ってきた状態を次の呼び出しに渡します。そのため `make.py` は走行をシミュレーションし（雑音は乱数種を固定）、周期ごとにツールを 1 回呼んでいます。

```python
s = {"x": [0.0, 0.0, 0.0], "P": (np.eye(3) * 1e-6).tolist()}
for u, z in zip(controls, sightings):            # u = [v, yaw_rate], z = [[range, bearing, id], ...]
    s = ctx.tool("slam.ekf_slam_step", x=s["x"], P=s["P"], u=u, observations=z, dt=0.1,
                 motion_noise_std=[0.03, 0.03, math.radians(1.0)],
                 observation_noise_std=[0.2, math.radians(2.0)], mahalanobis_gate=13.8)
# s["pose"] = [x, y, yaw], s["landmarks"] = [[x, y], ...]
```

走行は指令 `[1 m/s, 0.1 rad/s]` の円弧を 50 秒（500 ステップ）です。オドメトリの雑音は `[0.3 m/s, 10 deg/s]`、ランドマーク 8 個は 12 m 以内のときだけ距離（雑音 0.1 m）と方位（1 deg）が測れます。地図は走りながら少しずつ見つかります。

## 4 種の SLAM を同じ走行で比べる

`ekf_slam_step` / `init_particles` / `fastslam1_step` / `fastslam2_step` / `graph_slam`

![同じ走行での地図と誤差](img/comparison.png)

左が最終的な地図と経路、右が位置誤差（対数軸）です。

| ツール | 前提 | この走行の位置 RMSE |
|---|---|---|
| `ekf_slam_step` | ランドマークの識別は不要（マハラノビス距離で対応付け） | 0.23 m |
| `fastslam1_step`（100 粒子） | ランドマーク ID が必要 | 0.15 m |
| `fastslam2_step`（100 粒子） | 同上 | 0.37 m |
| `graph_slam`（2 秒おきの 25 姿勢を一括） | ID が必要、オフライン | 返り値のまま 2.26 m、最初の姿勢に合わせ直すと 0.22 m |
| （推測航法） | なし | 4.05 m |

- 3 つのフィルタはどれも 8 個のランドマークを真値から 0.6 m 以内に置きました（最大のずれは順に 0.26 m、0.18 m、0.55 m）。
- 雑音の既定値は上流デモのもので大きめです（FastSLAM は距離 3 m、EKF SLAM は方位 0.5 rad）。ここでは `motion_noise_std` と `observation_noise_std` をシミュレーションに合わせて渡しています。
- この走行では `fastslam2_step` のほうが `fastslam1_step` より誤差が大きくなりました。乱数種で順位は入れ替わるので、1 本の走行で優劣は決められません。

### EKF SLAM：地図が育つ様子

![EKF SLAM の推定と楕円](img/ekf_slam.gif)

赤い × が推定したランドマーク、赤い楕円が姿勢と各ランドマークの 3σ、緑の線がその時刻に見えているランドマークです。新しいランドマークが視界に入るたびに状態が 2 個ずつ伸びます（`n_landmarks`）。観測は `[range, bearing]` だけを読み、どのランドマークかは自分で対応付けます。`mahalanobis_gate` が小さいと同じランドマークが二重に登録されるので、ここでは 13.8 を渡しています（既定は 2.0）。

### FastSLAM 1.0 と 2.0：粒子ごとの地図

![FastSLAM の粒子](img/fastslam.gif)

紫の点が粒子の姿勢、赤い小さな点が各粒子が持っているランドマーク推定です。`init_particles` で作った粒子の集合を毎回渡して受け取ります。

- 観測は `[range, bearing, landmark_id]` で、ID はリストの添字としてそのまま使われます。小さい連続した整数にします。
- `seed` は毎ステップ変えます（`base + k`）。同じ値を使い続けると雑音が相関します。
- 粒子の集合は毎回まるごと受け渡されるので、粒子数とランドマーク数が増えるとトレースも大きくなります。

### Graph SLAM：記録全体を後から直す

`graph_slam` / `transform_points`

![Graph SLAM の結果とコスト](img/graph_slam.png)

推測航法の姿勢列と、各姿勢での観測を一括で渡します。同じランドマークを見た姿勢の組が辺になり（ここでは 25 姿勢で 411 辺）、ガウス・ニュートン法でコストが 60298 から 484 に下がって 10 回で `converged: True` になりました。

**注意点**：返ってきた経路（灰色の点線）は形は正しいのに、全体が最初の姿勢のまわりに回っています。この走行では最初の姿勢の位置は動かず、方位だけが入力から 9.1 deg ずれました。最初の姿勢が入力と一致するように全体を剛体変換し直すと（緑、`make.py` の `reanchor()` が `slam.transform_points` で実行）、位置 RMSE は 2.26 m から 0.22 m になります。`graph_slam` の結果を地図座標で使うときは、最初の姿勢の方位を確認してください。

## 既定の共分散予測と `"upstream"`：`ekf_slam_step(covariance_prediction=...)`

`ekf_slam_step`

![共分散予測 2 種の比較](img/covariance_prediction.png)

既定の `"textbook"` は共分散を `G P Gᵀ + Q` で予測します。`"upstream"` は PythonRobotics と同じ `Gᵀ P G + Q` で、上流の数値を再現します。

- 左図：ランドマーク 4 個が常に見える走行（300 ステップ）を乱数種 30 通りで比べました。位置 RMSE の平均は `"textbook"` 0.23 m、`"upstream"` 0.29 m で、30 本中 21 本で `"textbook"` が良くなりました。
- 右図（乱数種 0）：`"upstream"` はフィルタ自身が報告する 1σ（破線）が 0.11 m のまま増えず、実際の誤差（実線）は 0.4 m まで伸びます。`"textbook"` は 1σ が誤差より大きく、実際の誤差も 0.1 m 前後に収まっています。
- `"upstream"` の `P` は誤差の大きさを表していないので、ゲートや判定に使えません。上流と数値を突き合わせるときだけ使います。

## ICP によるスキャンマッチング

`icp_matching` / `transform_points`

![ICP の反復](img/icp.gif)

L 字の部屋（柱 1 本）を 2 か所から測った 2D ライダーのスキャン（180 本、雑音 2 cm）です。`icp_matching` は「現在のスキャンを前のスキャンに重ねる変換」（`previous ≈ R @ current + t`）を返し、`transform_points` でそれを適用します。動画の各コマは `max_iter=k` で打ち切ったときの変換で、29 回目で止まります。

![2D と 3D の ICP](img/icp.png)

2D では真の動き（回転 0.5 rad、並進 (0.6, 0.4) m）に対して 0.479 rad、(0.62, 0.43) m が返りました。点の対応が 2 つのスキャンで一致しないので、残差は 0 にはなりません（1 点あたり 0.086 m）。右は同じツールを 3D の点群（120 点）に使った例で、8 回で収束し、回転の誤差は 0.03 deg です。

### `converged` だけでは合否が分からない

![回転量と ICP の成否](img/icp_basin.png)

2 つのスキャンの間の回転を 0〜180 deg で変えて、結果の回転誤差（左）と 1 点あたりの残差 `error / 点数`（右）を調べました。

- ICP は局所的な手法です。この部屋では 55 deg までは合い、60 deg 以上では別の向きに落ち着きます。
- 塗りつぶした点が `converged: True`、白抜きが `False` です。**正しく合っているのに `False`**（3 件、理由は「残差が増えたので直前の変換を返す」）も、**間違った向きなのに `True`**（6 件）もあります。`converged` は反復の止まり方を表すだけです。
- 残差は合っている場合が 0.09 m 以下、間違っている場合が 0.57 m 以上で、はっきり分かれます。合否は残差で判定するのが安全です。

## GaP のグラフ：残差で判定し、だめなら初期方位を変えてやり直す

上の結果をそのままグラフにしたものです。回転 2.0 rad（約 115 deg）離れた 2 つのスキャン（各 60 点）を合わせます。

1. `icp`（ツール）：そのまま `slam.icp_matching` を呼びます。
2. `check`（[`scripts/check.py`](graph/scripts/check.py)）：`error / 点数` が `max_residual`（0.25 m）以下なら `good: True`。
3. `good` が `True` なら `apply`（`slam.transform_points`）へ、`False` なら `restart` へ分岐します。
4. `restart`（[`scripts/restart.py`](graph/scripts/restart.py)）：**スクリプトノードの中で `ctx.tool` を繰り返し呼びます**。現在のスキャンを 45 deg 刻みで回してから `icp_matching` を呼び、残差が最小の変換を返します。
5. `restart` の `good` が `True` なら `apply_restart` へ、`False` なら `no_match` で終了します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

`restart.py` の要点です。

```python
for k in range(1, n_starts):                     # k = 0 は icp ノードが試した向き
    yaw = 2.0 * math.pi * k / n_starts
    guess = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    rotated = ctx.tool("slam.transform_points", points=current_points, transform=guess)["points"]
    icp = ctx.tool("slam.icp_matching", previous_points=previous_points, current_points=rotated)
    mean = icp["error"] / len(current_points)
    if best is None or mean < best[0]:           # 合成した変換（現在 → 前）を覚えておく
        best = (mean, (np.array(icp["transform"]) @ np.array(guess)).tolist(), yaw)
```

グラフ側は [`make.py`](make.py) の `build_graph()` で組んでいます。

```python
sg.add_node("icp", type="tool", tool="slam.icp_matching",
            inputs={"previous_points": prev, "current_points": cur})
sg.add_node("check", type="script", script="scripts/check.py",
            inputs={"error": Ref("icp.error"), "n_points": len(cur), "max_residual": 0.25})
sg.add_node("apply", type="tool", tool="slam.transform_points",
            inputs={"points": cur, "transform": Ref("icp.transform")})
sg.add_node("restart", type="script", script="scripts/restart.py", inputs={...})
sg.add_conditional_edges("check",   {"True": "apply",         "False": "restart"},  router_field="good")
sg.add_conditional_edges("restart", {"True": "apply_restart", "False": "no_match"}, router_field="good")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:scan_match_with_restart -->
```mermaid
flowchart LR
  subgraph wf__match["match — subgraph match_sg"]
    direction LR
    match_sg__icp["icp<br/><i>slam.icp_matching</i>"]
    match_sg__check[/"check<br/><i>scripts/check.py</i>"/]
    match_sg__apply["apply<br/><i>slam.transform_points</i>"]
    match_sg__restart[/"restart<br/><i>scripts/restart.py</i>"/]
    match_sg__apply_restart["apply_restart<br/><i>slam.transform_points</i>"]
    match_sg__aligned(("aligned"))
    match_sg__aligned_after_restart(("aligned_after_restart"))
    match_sg__no_match(("no_match"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> match_sg__icp
  wf__match -- "aligned" --> wf__done
  wf__match -- "aligned_after_restart" --> wf__done
  wf__match -- "no_match" --> wf__abort
  wf__match -- "error" --> wf__abort
  match_sg__icp --> match_sg__check
  match_sg__apply --> match_sg__aligned
  match_sg__apply_restart --> match_sg__aligned_after_restart
  match_sg__check -- "True" --> match_sg__apply
  match_sg__check -- "False" --> match_sg__restart
  match_sg__restart -- "True" --> match_sg__apply_restart
  match_sg__restart -- "False" --> match_sg__no_match
  match_sg__icp -. "error" .-> match_sg__check
  match_sg__icp -. "transform" .-> match_sg__apply
  match_sg__restart -. "transform" .-> match_sg__apply_restart
```
<!-- /mermaid:scan_match_with_restart -->

`gap run examples/slam/graph --skills .` で実行した結果です。

![グラフの実行結果](img/graph_result.png)

- 左：`icp` の結果は残差 0.62 m で、スキャンは重なっていません。`check` が `good: False` を返し、`restart` に分岐しました。
- 中：`restart` が試した 7 つの初期方位の残差です。90 deg と 135 deg だけが `max_residual` を下回り、最小は 135 deg の 0.15 m でした。この試行の `converged` は `False` で、ここでも合否とフラグは一致していません。
- 右：`apply_restart` が返した点です。変換は回転 1.98 rad、並進 (0.60, 0.41) m で、真の動き（2.0 rad、(0.6, 0.4) m）と合っています。
