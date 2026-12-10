# mission-planning の動作例

[English](README.en.md) | 日本語

状態機械とビヘイビアツリーのツール 5 個の動作例です。図と動画はすべて [`make.py`](make.py) が登録済みツールを呼び出して生成したものです（`python examples/mission-planning/make.py`）。ツールの引数と注意点は [`tools/mission-planning/SKILL.md`](../../tools/mission-planning/SKILL.md) にあります。

このバンドルのツールは状態を持ちません。状態機械もツリーも JSON のデータとして渡し、1 回の呼び出しが 1 ステップです。現在の状態（`state`）やノードの記憶（`memory`）は結果から受け取って次の呼び出しに渡します。コールバックやアクションは実行されず、**名前が返るだけ**なので、実行するのは呼び出し側です。この例では、バッテリーの増減やアクションの所要時間といった「世界」の側を `make.py` と [`graph/scripts/run_tree.py`](graph/scripts/run_tree.py) の数行のシミュレーションで用意しています。

なお、GaP のグラフ自体がタスク単位の状態機械なので、ロボットの作業手順を並べる目的ではこのバンドルを使いません。スクリプトやツールの 1 ステップの**中で**モードを保ったり、データとして渡されたツリーを評価したりするためのものです。

## 状態機械

`state_machine_plantuml` / `state_machine_validate` / `state_machine_step`

PythonRobotics の `robot_behavior_case.py` と同じ巡回ロボットです。状態は 4 つ、`low_battery` の遷移にはガード `battery < 30` が付いています。

```python
machine = {
    "states": ["patrolling",
               {"name": "executing_task", "on_enter": "start_task"},
               {"name": "returning_to_base", "on_enter": "plan_route_home"},
               {"name": "charging", "on_enter": "plug_in", "on_exit": "unplug"}],
    "transitions": [
        {"source": "patrolling", "event": "detect_task", "target": "executing_task"},
        {"source": "executing_task", "event": "task_complete", "target": "patrolling",
         "action": "reset_task"},
        {"source": "executing_task", "event": "low_battery", "target": "returning_to_base",
         "guard": {"name": "is_battery_low", "key": "battery", "op": "<", "value": 30}},
        {"source": "returning_to_base", "event": "reach_base", "target": "charging"},
        {"source": "charging", "event": "charge_complete", "target": "patrolling"},
    ],
    "initial": "patrolling",
}
```

### 図にする

`state_machine_plantuml` は PlantUML のテキストを返すだけで、絵は描きません（サーバーにも接続しません）。この定義に対する出力は次のとおりです。

<!-- plantuml -->
```text
@startuml
[*] --> patrolling
patrolling --> executing_task : detect_task
executing_task --> patrolling : task_complete\n/ reset_task
executing_task --> returning_to_base : low_battery\n[is_battery_low]
returning_to_base --> charging : reach_base
charging --> patrolling : charge_complete
@enduml
```
<!-- /plantuml -->

下の図は、このテキストの遷移の行を `make.py` が読み取って matplotlib で描いたものです。矢印のラベルは「イベント」「`[ガード]`」「`/ アクション`」です。

![PlantUML テキストから描いた状態遷移図](img/state_machine.png)

PlantUML の遷移の行は Mermaid の `stateDiagram-v2` とほぼ同じ書式なので、改行（`\n`）を空白に置き換えるだけで Mermaid にもなります（`make.py` が下のブロックを生成しています）。

<!-- statediagram -->
```mermaid
stateDiagram-v2
  [*] --> patrolling
  patrolling --> executing_task : detect_task
  executing_task --> patrolling : task_complete / reset_task
  executing_task --> returning_to_base : low_battery [is_battery_low]
  returning_to_base --> charging : reach_base
  charging --> patrolling : charge_complete
```
<!-- /statediagram -->

### 実行前に検査する

![検査結果を色で示した状態遷移図](img/state_machine_validate.png)

上の定義に、誰も遷移してこない `emergency_stop`、出口のない `shutdown`、同じ `(executing_task, low_battery)` に対する 2 本目の遷移を足したものを `state_machine_validate` に渡した結果です。`unreachable`（赤）と `terminal`（黄）は一覧で返り、到達不能な状態と重複した遷移は `problems` に警告として入ります。警告だけなら `valid: True` で、そのまま実行できます。重複した遷移は既定では定義順に試され、ガードを通った最初のものが使われます（上流は最後の 1 本だけを黙って残します。`on_duplicate="upstream"`）。未宣言の状態を指す遷移などは `severity: "error"` になり、`valid: False` です。

### イベントを 1 つずつ処理する

```python
out = ctx.tool("mission-planning.state_machine_step", definition=machine,
               state="executing_task", event="low_battery", context={"battery": 47})
# {"state": "executing_task", "transitioned": False, "changed": False, "transition": None,
#  "actions": [], "events": ["task_complete", "low_battery"],
#  "reason": "guard 'is_battery_low' failed"}
```

![状態とイベントの時系列](img/state_machine_timeline.png)

30 ステップのシミュレーションです。上段がバッテリー、下段が各ステップの状態で、上の帯に並んだ印がそのステップで発生したイベントです（▼ は遷移した、× は遷移しなかった）。世界の側は、作業中にバッテリーが 50 % を切ると `low_battery` を上げ、ステップ 3・11・21 でタスクを見つけて `detect_task` を上げます。

- ステップ 8（47 %）と 12（32 %）の `low_battery` はガード `battery < 30` を満たさないので遷移しません。例外ではなく `transitioned: False` と `reason: "guard 'is_battery_low' failed"` が返ります。ステップ 13（23 %）で初めて `returning_to_base` に移ります。
- ステップ 21 の `detect_task` は充電中には遷移が定義されていないので、`reason: "no transition from 'charging' on 'detect_task'"` で無視されます。同じステップの `charge_complete` で巡回に戻ります。上流と同じく例外にしたい場合は `strict=True` を渡します。
- 遷移したときは `actions` に実行すべきコールバック名が、遷移の `action`、元の状態の `on_exit`、先の状態の `on_enter` の順に入ります。この例ではシミュレーション側が `start_task` / `reset_task` で作業の進捗を 0 に戻しています。

![状態遷移のアニメーション](img/state_machine.gif)

同じ実行を状態遷移図の上で再生したものです。塗られた状態が現在の状態、赤い矢印がそのステップで発火した遷移で、題にはイベントと `actions`（または遷移しなかった理由）を出しています。

## ビヘイビアツリー

`behavior_tree_validate` / `behavior_tree_tick`

ツリーは入れ子の dict か、上流と同じ XML で渡します。XML では `Sequence` などの既知のタグ以外はすべて「タグ名をアクション名、属性を `params` とする `Action`」になります。

```xml
<Selector name="Robot">
  <Sequence name="Battery low">
    <Condition name="battery &lt; 30" key="battery" op="&lt;" value="30"/>
    <Echo name="Warn" message="battery low, charging"/>
    <Charge name="Charge"/>
  </Sequence>
  <Sequence name="Patrol">
    <MoveTo name="Move to A" position="A" duration="2"/>
    <Timeout name="Within 3 s" sec="3">
      <Inspect name="Inspect A" duration="2"/>
    </Timeout>
    <WhileDoElse name="Survey while charged">
      <Condition name="battery &gt; 50" key="battery" op="&gt;" value="50"/>
      <Survey name="Survey" duration="1.5"/>
      <Echo name="Stop survey" message="battery at 50 % or less, survey ends"/>
    </WhileDoElse>
    <MoveTo name="Return" position="base" duration="2"/>
  </Sequence>
</Selector>
```

### 構造を確かめる

![検査結果から描いたツリー](img/behavior_tree.png)

`behavior_tree_validate` は問題の一覧に加えて、正規化した dict のツリー（`tree`）、ノード数と深さ、ツリーが要求しうるアクション名（`actions`）、`Condition` が読むキー（`blackboard_keys`）、時刻が必要か（`needs_clock`）、テキストの概形（`outline`）を返します。上の図は返ってきた `tree` を描いたもので、太枠が制御ノード、角丸がデコレータ、細枠が葉です。この XML に対する `outline` は次のとおりです（`[制御]`、`(デコレータ)`、`<葉>`）。

```text
[Robot]
    [Battery low]
        <battery < 30>
        <Warn>
        <Charge>
    [Patrol]
        <Move to A>
        (Within 3 s)
            <Inspect A>
        [Survey while charged]
            <battery > 50>
            <Survey>
            <Stop survey>
        <Return>
```

`sec` のない `Timeout` や、上流にない `Retry` ノードを含むツリーを渡すと `valid: False` になり、`problems` に `"root/0: Timeout needs a finite number 'sec' [s]"` と `"root/1: unknown node type 'Retry'"` が入ります。そのようなツリーを `behavior_tree_tick` に渡すと `ValueError` になるので、外から受け取ったツリーは先に検査します。

### tick を繰り返す

```python
out, results = {"memory": None}, {}
while True:
    out = ctx.tool("mission-planning.behavior_tree_tick", tree=tree,
                   blackboard={"battery": battery}, memory=out["memory"],
                   action_results=results, now=clock())
    if out["status"] != "running":
        break
    results = {a["path"]: run_or_poll(a) for a in out["requested_actions"]}
```

![ツリーの上で tick を再生](img/behavior_tree.gif)

バッテリー 100 % から始めた実行です。各 tick でたどられたノードを、返ってきた `trace` の状態で塗っています（橙 `running`、緑 `success`、赤 `failure`）。`Action` ノードは `requested_actions` に現れ、呼び出し側が `action_results` で `"success"` か `"failure"` を返すまで `running` のままです。ここでは [`run_tree.py`](graph/scripts/run_tree.py) が、各アクションを `duration` 秒（1 tick は 0.5 秒）かけて終わらせ、その間バッテリーを減らしています。

![3 通りの実行の tick ごとの状態](img/behavior_tree_ticks.png)

同じツリーを 3 通りに実行し、全ノードの状態を tick ごとに並べたものです（白はその tick でたどられなかったノード）。

- **左（100 %）**：tick 0 で `Battery low` が条件で失敗し、`Selector` は次の tick から `Patrol` に移ります。`WhileDoElse` は条件 `battery > 50` が成り立つあいだ `Survey` を繰り返し要求し（3 回）、条件が失敗した tick で else 側の `Stop survey` を実行して終わります。29 tick で `success` です。
- **中（20 %）**：`Battery low` の条件が成功し、警告の `Echo` のあと `Charge` が 100 % になるまで続きます。`Selector` は最初に成功した子で終わるので、巡回はせずに 10 tick で `success` になります。
- **右（点検に 4 秒かかる）**：`Timeout` は最初に tick された時刻から 3 秒を超えた tick で `failure` を返し、`Patrol`、`Robot` と順に失敗が伝わって 15 tick で `failure` になります。`Timeout` は実行中のアクションを中断するわけではなく、tick されたときに期限を見るだけです。

制御ノードは 1 tick に子を 1 つしか進めません（上流の規則）。図で `Move to A` の成功と `Within 3 s` の開始が別の tick になっているのはそのためで、`Sequence` は最後の子が成功した次の tick で `success` を返します。また `Selector` は進んだ位置を覚えているので、巡回の途中でバッテリーが 30 % を切っても `Battery low` には戻りません。毎 tick 見直したい条件は、ツリーの外（呼び出し側）で判定してください。

### `semantics="upstream"` との違い

![終了後に tick を続けたときの根の状態](img/semantics.png)

子が 2 つの `Sequence` を終了後も tick し続けた結果です。既定の `"corrected"` は終了したノードの記憶を消すので、次の tick で最初からやり直します。`"upstream"` は上流のとおり何も巻き戻さず、tick せずに `success` を返し続けます。既定の動作では、`status` が `running` でなくなったら tick をやめないとミッションがもう一度始まる点に注意してください。

## GaP のグラフ：ツリーを検査し、スクリプトノードで終わるまで tick する

`check`（`behavior_tree_validate`）が XML を検査して dict のツリーを返し、`valid` が `True` なら `run` に進みます。`run` はスクリプトノードで、`ctx.tool("mission-planning.behavior_tree_tick", ...)` を根が `running` でなくなるまで繰り返し、`memory` の受け渡しとアクションの実行（シミュレーション）を受け持ちます。最後に `run` の出力 `status` で分岐します。

![実行したグラフ（塗られたノードが実行されたもの）](img/graph.png)

グラフは [`make.py`](make.py) の `build_graph()` で `gap.builder` を使って組んでいます。

```python
sg = Subgraph(name="mission_sg")
sg.add_node("check", type="tool", tool="mission-planning.behavior_tree_validate",
            inputs={"tree": TREE_XML})
sg.add_node("run", type="script", script="scripts/run_tree.py",
            inputs={"tree": Ref("check.tree"), "battery": 62.0})
sg.add_conditional_edges("check", {"True": "run", "False": "invalid_tree"}, router_field="valid")
sg.add_conditional_edges("run", {"success": "mission_done", "failure": "mission_failed"},
                         router_field="status")
sg.set_on_error("error")     # run は max_ticks 以内に終わらなければ例外を上げる
```

スクリプトノードは `run(ctx, *, tree: dict, battery: float, ...) -> Output` を定義したファイルで、引数にはすべて型注釈が要ります。ループの中身は次のとおりです。

```python
for k in range(max_ticks):
    out = ctx.tool("mission-planning.behavior_tree_tick", tree=tree,
                   blackboard={"battery": battery}, memory=memory,
                   action_results=results, now=k * dt)
    memory, status = out["memory"], out["status"]
    if status != "running":
        break
    results = {}                                   # 新しい結果だけを次の tick に渡す
    for action in out["requested_actions"]:
        ...                                        # 1 tick ぶん実行し、終わったら results[path] = "success"
```

保存された [`graph/workflow.json`](graph/workflow.json) を図にしたものが下です。実線が制御の流れ（ラベルは分岐の値）、点線がデータの流れ（`$ref`）です。

<!-- mermaid:run_mission_tree -->
```mermaid
flowchart LR
  subgraph wf__mission["mission — subgraph mission_sg"]
    direction LR
    mission_sg__check["check<br/><i>mission-planning.behavior_tree_validate</i>"]
    mission_sg__run[/"run<br/><i>scripts/run_tree.py</i>"/]
    mission_sg__mission_done(("mission_done"))
    mission_sg__mission_failed(("mission_failed"))
    mission_sg__invalid_tree(("invalid_tree"))
  end
  wf__done(["done (success)"])
  wf__abort(["abort (failure)"])
  START((START)) --> mission_sg__check
  wf__mission -- "mission_done" --> wf__done
  wf__mission -- "mission_failed" --> wf__abort
  wf__mission -- "invalid_tree" --> wf__abort
  wf__mission -- "error" --> wf__abort
  mission_sg__check -- "True" --> mission_sg__run
  mission_sg__check -- "False" --> mission_sg__invalid_tree
  mission_sg__run -- "success" --> mission_sg__mission_done
  mission_sg__run -- "failure" --> mission_sg__mission_failed
  mission_sg__check -. "tree" .-> mission_sg__run
```
<!-- /mermaid:run_mission_tree -->

`gap run examples/mission-planning/graph --skills .` で実行した結果です。バッテリー 62 % から始めたので、点検が終わった時点で 50 % を下回っており、`WhileDoElse` の条件が最初の tick で失敗して `Survey` は一度も実行されず、`Stop survey` を経て基地へ戻ります。18 tick で `status: "success"` になり、グラフは `mission_done` から `done` に抜けました。

![グラフの実行結果](img/graph_result.png)
