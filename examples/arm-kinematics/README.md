# arm-kinematics の動作例

[English](README.en.md) | 日本語

シリアルアームの運動学ツール 8 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/arm-kinematics/make.py`）。ツールの引数と注意点は [`tools/arm-kinematics/SKILL.md`](../../tools/arm-kinematics/SKILL.md) にあります。

アームはロボットモデルではなく引数で決まります。平面アームはリンク長のリスト、3 次元アームは DH 表（1 関節 1 行の `[theta, alpha, a, d]`）です。角度はラジアン、長さはメートルです。

```python
ik = ctx.tool("arm-kinematics.two_link_ik", target=[1.2, 0.8], link_lengths=[1.0, 1.0])
# {"reachable": True, "joint_angles": [1.3534, -1.5308], "reason": "ok"}
fk = ctx.tool("arm-kinematics.planar_fk", joint_angles=ik["joint_angles"], link_lengths=[1.0, 1.0])
# {"points": [[0, 0], [0.216, 0.976], [1.2, 0.8]], "end_effector": [1.2, 0.8]}
```

どのツールも最終結果だけを返します。反復法（`planar_ik`、`dh_ik`）の途中経過は、同じ初期角度から `max_iter=k` を増やしながら呼び出して取り出しています。アームの絵はすべて `planar_fk` または `dh_fk` が返した関節位置を結んだものです。

## 2 リンクの解析的な逆運動学

`two_link_ik` / `planar_fk`

![2 リンク IK の 2 つの解と届かない目標](img/two_link_ik.png)

左は同じ目標 `[1.2, 0.8]` に対する 2 つの解です。`elbow="positive"`（`theta2 >= 0`）と `"negative"` で選べ、既定の `"auto"` はこの目標では `"negative"` と同じ解を返します。右は可動範囲（破線、半径 `l1 + l2`）の外にある目標で、例外にはならず `reachable: False` と理由、そして目標の方向へ伸び切った姿勢を返します。

![円周上の目標を追う 2 リンクアーム](img/two_link_ik.gif)

目標（赤い星）を円周に沿って動かし、毎フレーム `two_link_ik(elbow="positive")` と `planar_fk` を呼んでいます。目標が可動範囲を出ている間は `reachable: False` になり（灰色）、アームは伸び切ったまま目標の方向を向きます。反復を含まない閉形式なので、平面 2R アームならこれが最も速く確実です。

## N リンクの反復逆運動学

`planar_ik` / `planar_fk`

![10 リンクの planar_ik と誤差の推移](img/planar_ik.png)

ヤコビ行列の擬似逆行列で関節角を更新する反復法です。10 リンクのアームをまっすぐ伸ばした状態から目標 `[-4, 5]` へ向かわせると、既定の `jacobian="exact"` は 12 回の更新で `tolerance=0.01` に入ります。`jacobian="upstream"` は PythonRobotics のリンク角の添字ずれをそのまま再現するもので、この例では誤差が数 m のまま 4000 回以上さまよい、4140 回目でようやく収束します（右図、両対数）。比較目的以外では既定のままにします。

既定の `tolerance` は上流と同じ 0.1 m と粗いので、精度が要るときは小さい値を渡します。冗長アームなので、得られる姿勢は初期角度によって変わります。

![8 リンクのアームが 4 つの目標へ順に収束する](img/planar_ik.gif)

8 リンクのアームが 4 つの目標へ順に向かいます。1 フレームが 1 回の更新で、各目標は直前の解を初期角度にして解いています。更新回数は順に 4、5、7、9 回でした。更新に減衰がないので、誤差は単調には減らず、最初の数回は大きいままのことがあります（上の右図）。

## DH 表で与える 3 次元アーム

`dh_fk` / `dh_jacobian` / `dh_ik`

![dh_fk のフレーム原点と dh_jacobian の列](img/dh_fk_jacobian.png)

PythonRobotics の 7 関節アーム（Franka Panda の DH 表）です。`dh_fk` の `joint_positions` は各フレームの原点で、結ぶとアームの骨格になります（灰色）。`dh_jacobian` は 6×7 の幾何ヤコビ行列を返し、上 3 行の各列は「その関節だけを 1 rad/s で回したときの手先速度」です。左図の色付きの線がそれで、右図はその大きさです。おおむね根元側の関節ほど手先を大きく動かし、最後の関節は回転軸が手先を通るので並進には寄与しません（0 m/s）。

![dh_ik のステップ幅と収束](img/dh_ik.png)

`dh_ik` は位置と ZYZ オイラー角の 6 次元目標への反復法です。既定の `step=0.01` は上流の値で、1 回の更新で誤差の約 1 % しか減らないため、500 回の更新でも `tolerance=0.01` に届かず `converged: False` で終わります（この例では誤差 0.032）。`step=0.1` なら 59 回、`step=0.5` なら 11 回で収束します。実用では `step=0.5` 程度を渡してください。目標のオイラー角は `dh_fk` と同じ規約である必要があるので、迷ったら `dh_fk` の出力から作ります。

![dh_ik が目標姿勢へ収束する様子](img/dh_ik.gif)

`step=0.1` の 59 回の更新を 1 フレーム 1 更新で描いたものです。薄い灰色が初期姿勢、橙の線が手先の軌跡、赤い星が目標位置です。

## 障害物を避ける関節空間の経路（2 リンク）

`joint_space_plan`

![作業空間と配置空間で見た関節空間経路](img/joint_space_plan.gif)

2 リンクアームの関節空間 `[-pi, pi)^2` を `grid_size`（既定 100）の格子に切り、どちらかのリンクが円形障害物に触れる格子を避けて経路を探します。左が作業空間、右が同じ動きを配置空間（横軸 `theta1`、縦軸 `theta2`）で見たものです。作業空間の 3 つの円が、配置空間では帯状の衝突領域（濃い灰色）になります。関節に可動域の制限はなく配置空間はトーラスなので、この例の経路は左端から出て右端から戻ってきます（`theta1` が ±pi をまたぐ）。返る `path` は巻き戻されていないので、角度が `[-pi, pi)` の外に出ることがあります。

配置空間の衝突領域はツールの出力には含まれないため、`make.py` が各格子点で `planar_fk` を呼び、リンクと円の距離から求めています。

![A* と上流の greedy の経路](img/joint_space_search.png)

上流の 2 つ目のデモ（リンク長 0.5 m と 1.5 m）です。既定の `search="a_star"` は格子上の最短経路（143 配置）を返します。`search="greedy"` は上流の `astar_torus`（実際には貪欲最良優先探索）を格子単位で再現するもので、同じ始点と終点で 227 配置の遠回りになります。開始と終了の配置は最寄りの格子点に丸められる点、衝突判定は格子点でしか行わない点に注意してください。

## 7 関節アームの RRT\*

`rrt_star_joint_plan` / `dh_fk`

![7 関節アームが球を避けて動く](img/rrt_star_arm.gif)

DH 表と球の障害物 `[x, y, z, radius]` だけから、関節空間で RRT\* を走らせます。動画は `seed=2` の経路（17 点）を 0.05 rad 刻みで補間し、各配置で `dh_fk` を呼んで描いたものです。薄い緑が開始姿勢、薄い赤が目標姿勢、細い青線が手先の軌跡です。乱数を使うので、再現したいときは必ず `seed` を渡します。`joint_limits` はサンプリングする箱で、実際の可動域（ここでは `[0, 2]`）まで狭めると探索が速くなります。

![既定と上流互換のクリアランス比較](img/rrt_star_clearance.png)

経路に沿って、リンク（フレーム原点を結ぶ線分）と球の表面との最小距離を測ったものです。既定の `variant="standard"` はリンク全体を判定するので常に 0 より上にあります（最小 0.1 cm）。`variant="upstream"` は上流と同じく関節の原点しか判定しないため、同じ `seed` でリンクが球に 5.7 cm 食い込みます。上流と数値を比べる用途以外では使いません。既定でもリンクは太さ 0 の線分として扱われるので、球の半径にリンクの半径と余裕を足しておきます。

## GaP のグラフ：肘の向きを変えて到達をやり直す

手先の目標位置から 2 リンクアームを動かす、現実的な流れをグラフにしました。まず `theta2 <= 0` の解で逆運動学を解き（`ik_neg`）、その姿勢まで関節空間で計画します（`plan_neg`）。計画ツールは「目標姿勢が障害物に当たる」「経路がない」を例外ではなく `found: False` で返すので、条件分岐でもう一方の肘（`ik_pos` → `plan_pos`）に切り替えられます。成功した経路はスクリプトノード `sweep` に渡り、`ctx.tool("arm-kinematics.planar_fk", ...)` を経路の全配置について繰り返し呼んで、アームの姿勢列と手先の軌跡を返します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
sg = Subgraph(name="reach_sg")
sg.add_node("ik_neg", type="tool", tool="arm-kinematics.two_link_ik",
            inputs={"target": [1.0, 1.0], "elbow": "negative", "link_lengths": [1.0, 1.0]})
sg.add_node("plan_neg", type="tool", tool="arm-kinematics.joint_space_plan",
            inputs={"start": [-2.5, 0.0], "goal": Ref("ik_neg.joint_angles"), ...})
sg.add_node("sweep_neg", type="script", script="scripts/sweep.py",
            inputs={"path": Ref("plan_neg.path"), ...})
sg.add_conditional_edges("ik_neg",   {"True": "plan_neg",  "False": "unreachable"}, router_field="reachable")
sg.add_conditional_edges("plan_neg", {"True": "sweep_neg", "False": "ik_pos"},      router_field="found")
sg.set_on_error("error")
```

スクリプトノードは [`graph/scripts/sweep.py`](graph/scripts/sweep.py) です。

```python
def run(ctx: NodeContext, path: list[list[float]], link_lengths: list[float],
        target: list[float] | None = None) -> Output:
    arm_points = [
        ctx.tool("arm-kinematics.planar_fk", joint_angles=q, link_lengths=link_lengths)["points"]
        for q in path
    ]
    ...
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:reach_with_elbow_fallback -->
```mermaid
flowchart LR
  subgraph wf__reach["reach — subgraph reach_sg"]
    direction LR
    reach_sg__ik_neg["ik_neg<br/><i>arm-kinematics.two_link_ik</i>"]
    reach_sg__plan_neg["plan_neg<br/><i>arm-kinematics.joint_space_plan</i>"]
    reach_sg__sweep_neg[/"sweep_neg<br/><i>scripts/sweep.py</i>"/]
    reach_sg__reached_neg(("reached_neg"))
    reach_sg__blocked(("blocked"))
    reach_sg__unreachable(("unreachable"))
    reach_sg__ik_pos["ik_pos<br/><i>arm-kinematics.two_link_ik</i>"]
    reach_sg__plan_pos["plan_pos<br/><i>arm-kinematics.joint_space_plan</i>"]
    reach_sg__sweep_pos[/"sweep_pos<br/><i>scripts/sweep.py</i>"/]
    reach_sg__reached_pos(("reached_pos"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> reach_sg__ik_neg
  wf__reach -- "reached_neg" --> wf__done
  wf__reach -- "reached_pos" --> wf__done
  wf__reach -- "unreachable" --> wf__abort
  wf__reach -- "blocked" --> wf__abort
  wf__reach -- "error" --> wf__abort
  reach_sg__ik_pos --> reach_sg__plan_pos
  reach_sg__sweep_neg --> reach_sg__reached_neg
  reach_sg__sweep_pos --> reach_sg__reached_pos
  reach_sg__ik_neg -- "True" --> reach_sg__plan_neg
  reach_sg__ik_neg -- "False" --> reach_sg__unreachable
  reach_sg__plan_neg -- "True" --> reach_sg__sweep_neg
  reach_sg__plan_neg -- "False" --> reach_sg__ik_pos
  reach_sg__plan_pos -- "True" --> reach_sg__sweep_pos
  reach_sg__plan_pos -- "False" --> reach_sg__blocked
  reach_sg__ik_neg -. "joint_angles" .-> reach_sg__plan_neg
  reach_sg__plan_neg -. "path" .-> reach_sg__sweep_neg
  reach_sg__ik_pos -. "joint_angles" .-> reach_sg__plan_pos
  reach_sg__plan_pos -. "path" .-> reach_sg__sweep_pos
```
<!-- /mermaid:reach_with_elbow_fallback -->

`gap run examples/arm-kinematics/graph --skills .` で実行した結果です。目標 `[1.0, 1.0]` に対して `ik_neg` の姿勢（橙）は上の円に当たるため `plan_neg` は `found: False`（`goal configuration collides with an obstacle`）を返し、`ik_pos` の姿勢（青）への計画に分岐しています。`plan_pos` は 100 配置の経路を返し、`sweep_pos` が求めた手先の軌跡（紫）は 7.56 m です。薄い青は途中のアーム姿勢です。

![グラフの実行結果](img/graph_result.png)
