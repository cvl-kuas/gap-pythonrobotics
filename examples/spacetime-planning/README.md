# spacetime-planning の動作例

[English](README.en.md) | 日本語

時間を次元に加えた格子経路計画ツール 4 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/spacetime-planning/make.py`）。ツールの引数と注意点は [`tools/spacetime-planning/SKILL.md`](../../tools/spacetime-planning/SKILL.md) にあります。

単位はすべてセルとステップです。ロボットは 1 ステップに 4 近傍へ 1 セル動くか、その場で待ちます。動く障害物は「各ステップにいるセルの列」で渡し、経路は待ちも書き出した `[x, y, t]` の列で返ります。動画では黒い四角が動く障害物、丸がロボット、白抜きの丸が開始セル、星がゴールです。

```python
moving = ctx.tool("spacetime-planning.random_dynamic_obstacles",
                  grid_size=[21, 21], n=250, t_max=98,
                  arrangement="side_to_side")["trajectories"]
out = ctx.tool("spacetime-planning.space_time_a_star",
               grid_size=[21, 21], start=[1, 18], goal=[19, 19],
               dynamic_obstacles=moving, max_time=98)
# {"found": True, "path": [[1, 18, 0], [1, 17, 1], ...], "arrival_time": 37,
#  "expanded": 573, "reason": "ok"}
```

## 動く障害物を作る

`random_dynamic_obstacles`（`arrangement="random" | "side_to_side" | "narrow_corridor"`）

![3 種類の配置](img/obstacles.png)

黒い四角が `t = 0` のセル、青い線が `t = 0..30` に通るセルです。

- `"random"` は各ステップで確率 0.8 でその場に留まり、残りで 4 近傍へ動くランダムウォークです。`seed` で再現でき、`avoid_points` に渡したセル（開始・ゴール）には入りません。
- `"side_to_side"` は上流のデモ配置で、行ごとに 1 個の障害物が中央の列から 2 ステップに 1 セルずつ横に動き、壁で折り返します。`n=250` を渡しても行数ぶんの 21 本しか返りません（`count` で確認できます）。
- `"narrow_corridor"` は中央の列に並んで動かない壁で、`y = 10` の 1 セルだけが開いています。

## ロボット 1 台：時空間 A\* と SIPP

`space_time_a_star` / `safe_interval`

![時空間 A* が掃引する障害物の列をくぐる](img/space_time_a_star.gif)

上流の SIPP デモと同じ場面です。21 行すべてを障害物が左右に掃引しており、ゴールへ直進すると列に追いつかれるため、経路はいったん下へ降りて、上半分と下半分の列がすれ違う隙間を抜けています。障害物がなければ 19 ステップ（マンハッタン距離）で着くところ、到着は `t = 37` です。

![2 つの計画器の比較](img/single_robot.png)

同じ場面を両方の計画器で解いた結果です。通るセルは違いますが、到着時刻はどちらも 37 で一致します。中央の図はゴールまでのマンハッタン距離で、最初の 10 ステップほどはゴールから遠ざかっていることが分かります。違いは探索量で、展開ノード数は `space_time_a_star` が 573、`safe_interval` が 150 です。SIPP は「セルが安全な時間区間」を 1 つの状態として扱うので、障害物が長く留まる場面ほど差が開きます。

![SIPP が混雑した場面を抜ける](img/safe_interval.gif)

160 個のランダムウォーク障害物（`seed=4`）の中を `safe_interval` で解いた例です。障害物がいるセルとその直前にいたセルは予約され、さらにロボットは次のステップに予約されるセルにも入れないので、すぐ後ろを付いて行くことも、すれ違いで入れ替わることもしません。この経路は 11 回その場で待ち、最短 36 ステップに対して `t = 47` で到着します。`space_time_a_star` も同じ 47 で到着し、展開数は 269 対 107 でした。

### `variant="upstream"` との違い

![5x5 の場面での 3 通りの結果](img/sipp_variants.gif)

上流の SIPP には、安全区間の最後のステップではそのセルを出られないという不具合があります。この 5×5 の場面（上流で `np.random.seed(45)` から生成された障害物）では、`space_time_a_star` と既定の `safe_interval`（`variant="corrected"`）は真っ直ぐ進んで 4 ステップで着きますが、`variant="upstream"` は右へ大きく回って 8 ステップかかります。`"upstream"` は上流と結果を突き合わせるとき以外は使いません。

## 複数台：優先度付き計画

`priority_based`

![6 台が壁の隙間を順に抜ける](img/priority_based.gif)

上流のデモと同じく、6 台が `narrow_corridor` の壁の 1 セルの隙間を抜けて反対側へ向かいます。ロボットをリストの順に 1 台ずつ計画し、後のロボットは先に決まった経路を動く障害物として扱います。ロボット同士も障害物と同じ規則に従うので、同じセルに入らず、入れ替わらず、直後に付いて行くこともありません。

![各ロボットの移動と待ち](img/priority_timeline.png)

濃い帯が移動、薄い帯が待ち、星が到着です。この例の待ちは優先度順に 0, 1, 0, 5, 10, 11 ステップで、後から計画されるロボットほど待たされます。左は既定の `at_goal="stay"` で、到着したロボットはゴールに留まり続けます。ロボット 5 のゴールは他のロボットが通る列の上にあるため、先に着いて塞ぐことができず、手前で 11 ステップ待ってから `t = 36` に到着します。右の `at_goal="vanish"`（上流の挙動）では到着の 1 ステップ後にロボットが消える扱いになるので、ロボット 5 は `t = 25` に着きます。実機で使う経路には `"stay"` を使ってください。

優先度付き計画は貪欲法で、完全でも最適でもありません。解ける問題でも順番によっては失敗し、そのときは `found: False` と、失敗したロボットを名指しする `reason` が返ります（下のグラフはこれを使います）。

## GaP のグラフ：与えた順で計画し、だめなら距離の長い順で計画し直す

行き止まりの通路（棚に挟まれた列 `x = 8`）に 3 台を入れる場面です。ロボット 0 は通路の入口、ロボット 1 と 2 は通路の奥がゴールです。リストの順に計画するとロボット 0 が先に入口に停まり、奥へ行く 2 台が入れなくなります。グラフは `given` の `found` が `False` なら `longest_first`（`priority="longest_first"`、直線距離の長いロボットから計画）に分岐します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。経路や軌跡のようなリストは 1 つのサブグラフの中で `Ref` で渡します。

```python
sg = Subgraph(name="fleet_sg")
sg.add_node("traffic", type="tool", tool="spacetime-planning.random_dynamic_obstacles",
            inputs={"grid_size": [12, 8], "n": 6, "t_max": 40, "seed": 2, "avoid_points": keep_clear})
fleet_in = {"grid_size": [12, 8], "robots": ROBOTS, "static_obstacles": SHELVES,
            "dynamic_obstacles": Ref("traffic.trajectories"), "max_time": 40}
sg.add_node("given", type="tool", tool="spacetime-planning.priority_based", inputs=fleet_in)
sg.add_node("longest_first", type="tool", tool="spacetime-planning.priority_based",
            inputs={**fleet_in, "priority": "longest_first"})
sg.add_conditional_edges("given", {"True": "planned", "False": "longest_first"}, router_field="found")
sg.add_conditional_edges("longest_first", {"True": "replanned", "False": "blocked"}, router_field="found")
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:fleet_with_reordering -->
```mermaid
flowchart LR
  subgraph wf__fleet["fleet — subgraph fleet_sg"]
    direction LR
    fleet_sg__traffic["traffic<br/><i>spacetime-planning.random_dynamic_obstacles</i>"]
    fleet_sg__given["given<br/><i>spacetime-planning.priority_based</i>"]
    fleet_sg__longest_first["longest_first<br/><i>spacetime-planning.priority_based</i>"]
    fleet_sg__planned(("planned"))
    fleet_sg__replanned(("replanned"))
    fleet_sg__blocked(("blocked"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> fleet_sg__traffic
  wf__fleet -- "planned" --> wf__done
  wf__fleet -- "replanned" --> wf__done
  wf__fleet -- "blocked" --> wf__abort
  wf__fleet -- "error" --> wf__abort
  fleet_sg__traffic --> fleet_sg__given
  fleet_sg__given -- "True" --> fleet_sg__planned
  fleet_sg__given -- "False" --> fleet_sg__longest_first
  fleet_sg__longest_first -- "True" --> fleet_sg__replanned
  fleet_sg__longest_first -- "False" --> fleet_sg__blocked
  fleet_sg__traffic -. "trajectories" .-> fleet_sg__given
  fleet_sg__traffic -. "trajectories" .-> fleet_sg__longest_first
```
<!-- /mermaid:fleet_with_reordering -->

`gap run examples/spacetime-planning/graph --skills .` で実行した結果です。左が `given` の出力で、ロボット 0（青）だけが `t = 4` に入口へ着き、`reason` は `robot 1: no path: goal is not reachable by t=40` でした（計画できなかった 2 台は開始とゴールを白抜きで示しています）。右が `longest_first` の出力で、計画順は `[1, 2, 0]` になり、ロボット 0 は奥へ行く 2 台が通路に入るまで外で待ってから入口に停まります。到着は `[16, 15, 16]` です。灰色の四角は棚（`static_obstacles`）です。

![グラフの実行結果](img/graph_result.gif)
