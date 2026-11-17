# 担当Aから B・C への受け渡し（Day 1）

ブランチ `a/env`（PR #2）。2026-11-17 時点。検討の経緯や細かい確認内容は `docs/A_env_record.md` にある。

## 1. 環境の準備

- Python 3.12（VMはOS標準の3.12.3、手元は3.12系）
- `python3.12 -m venv .venv` を作り、`.venv/bin/pip install -r requirements.txt` で入れる
- 動作確認：`.venv/bin/python -m pytest -q tests`（48件が通ればよい）
- Stable-Baselines3 2.9.2・PyTorch 2.9.1 も `requirements.txt` に入っている（2026-11-17追加。VMでは CUDA 12.6 版、Macでは PyPI 版。実行は CPU）

## 2. コース指定環境 `flappy_exp.course_env.CourseFlappyBirdEnv`

```python
from flappy_exp.course_env import CourseFlappyBirdEnv
env = CourseFlappyBirdEnv(pipe_gap=100)                       # T3 なら pipe_gap=90
obs, info = env.reset(options={"course": [130, 140, ...]})    # 隙間の上端y（px、整数）の列
obs, reward, terminated, truncated, info = env.step(action)   # action: 0=何もしない, 1=羽ばたく
```

- **コース**：各土管の**隙間の上端y座標**を、px単位の整数で並べた列。画面の下向きが正（値が小さいほど高い）。隙間の中心ではない。コース長Lは列の長さ。
- **受け付ける値**：50〜250の整数（`top_min`・`top_max` で変えられる）。空の列、長さの不一致（`course_length=` を指定した場合）、小数・bool・文字列、範囲外の値は `ValueError` にする。
- **観測**：元の12個のまま。コースID、通常か編集か、残り本数は鳥に見せない。
- **報酬・物理**：元のまま（生存+0.1、通過+1、衝突−1、画面上端より上は−0.5）。
- **土管ID**：0始まり。ID kの上端は `course[k]`。ID ≥ Lの土管（画面に映るだけで、L本到達前に当たることはない）は最後の高さを繰り返す。**この扱いは暫定案。**

### 終了の仕方（`info`）

| 状況 | terminated | truncated | `end_reason` | `completed` |
|---|---|---|---|---|
| 衝突せずに得点がLに達した | True | False | `"success"` | True |
| 衝突した（同じステップでLに達していても失敗） | True | False | `"collision"` | False |
| `max_episode_steps` に達した（外部の上限） | False | True | `"truncated"` | False |

- `info["score"]`：通過本数（ゲーム本体の得点）。
- `info["collision_cause"]`：`"ground"`、`"pipe_upper"`、`"pipe_lower"`、`"unknown"` のいずれか。衝突していなければ `None`。
- `info["collision_pipe_id"]`：**実際に衝突した土管ID**。地面への衝突・原因不明・衝突なしのときは `None`。通過本数とは一致しないことがある（得点した直後にその土管の後半へ当たると、通過本数＝ID+1になる）。
- `info["steps"]`、`info["pipes"]`（画面上の3本のID・x・上端・下端）、`info["course_length"]`。
- 終端後に `step()` を呼ぶと `RuntimeError` になる。必ず `reset()` すること。
- SB3のベクトル環境で使う場合も、成功は `terminated` として扱われる（打切りではない）。

## 3. 単一コースの実行 `flappy_exp.runner`

```python
from flappy_exp.runner import run_course, replay_actions, sb3_policy
r = run_course(course, sb3_policy(model))      # 探索のランダム性を切った決定論的な方策
r = replay_actions(course, actions)            # 0/1の操作列をそのまま入力して再生
```

返り値（dict）：`course_length`, `passed`, `completed`, `end_reason`, `collision_cause`, `collision_pipe_id`, `steps`, `ended`。オプションで `actions`、`trace`（毎ステップの鳥・得点・土管の状態）と `fingerprint`（traceのSHA-256）も返す。

- `replay_actions` は、操作列の途中で終われば残りの数を `unused_actions` に入れる。使い切っても終わらなければ `ended=False`、`end_reason=None` を返す。**Cのチェッカーが復元した成功操作列は、`completed=True` になることで確認できる。**

## 4. Cのチェッカーと揃える点（1ステップの処理順）

1. 羽ばたき（`y > −48` のときだけ速度を−9にする）
2. 得点判定：**移動前の位置**で行う。鳥の中心x（57+17=74）が `[土管中心x, 土管中心x+4)` に入れば+1
3. 羽ばたかなかったステップだけ速度+1（上限10）→ `y += min(速度, 地面y − y − 24)`
4. 土管を−4px動かす。`x < −52` になったものは `x = 397.6` に置き直し、次のIDの高さを入れる。**このため土管の間隔は一定ではない**（最初の3本は144px、以降は165.6pxなど）
5. 衝突判定：まず地面（`y + 24 ≥ 404.48 − 1`）、次に `pygame.Rect`（座標を整数化する）で鳥（34×24）と土管（52×320）の重なり
6. 衝突なら失敗。衝突がなく得点≥Lなら成功

- 鳥のx=57で固定、初期y=244、初期速度−9。土管の初期xは288・432・576。
- 地面と土管に同時に当たった場合は `ground` と記録する（本体の判定順のため）。

## 5. 確認に使った例と結果（Mac・VMで一致）

試験用の簡易方策 `gap_controller()`（学習した鳥ではない）で飛ばした結果：

| コース | 内容 | 隙間100 | 隙間90 |
|---|---|---|---|
| flat | 130が20本 | 20本・成功 | 20本・成功 |
| updown | 100→170→100と上り下り＋70pxの段差 | 20本・成功 | 20本・成功 |
| steep80 | 100と180を交互（80pxの段差） | 20本・成功 | 1本・ID 1の上の土管に衝突 |
| boundary | 50と250を交互 | 2本・ID 2の下の土管に衝突 | 1本・ID 1の上の土管に衝突 |
| extremes | 50が10本→250が10本 | 10本・ID 10に衝突 | 10本・ID 10に衝突 |

- 10通りすべてで、同じ方策を2回実行した結果と、記録した操作列を再生した結果が、毎ステップの状態まで一致した。
- 手元Macで計算した状態列のハッシュと、VMで計算した値も一致した（`tests/test_runner.py`）。
- 重みを固定した線形方策（モデルの代わり）でも、同じ入力に同じ結果が出た。

## 6. 未確認・注意

- **実際の学習済みモデル（SB3）での決定論性は未確認。** Bの試行モデルを受け取ったら確認する。
- 環境単体の速度は、VM（単一プロセス、描画なし）でおよそ5.3万 step/s。**学習の処理速度ではない。**
- 「ID ≥ Lの土管の高さ」と「地面と土管の同時衝突の記録」は、班での確認待ち。
- 正しく通れるかの保証（通過可能性）はCのチェッカーの担当。この環境は、与えられたコースを正しく再現して記録するところまでを受け持つ。
