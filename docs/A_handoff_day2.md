# 担当Aから B・C への受け渡し（Day 2：コース選択と評価）

ブランチ `a/env`。2026-11-17 時点。Day 1 の内容は `docs/A_handoff_day1.md` にある。

## 1. コースの出し分け `flappy_exp.samplers`（Bが学習で使う）

```python
from flappy_exp.samplers import CourseSampler, SampledCourseEnv
sampler = CourseSampler(condition="C", seed=0, pool=pool, pool_name="C_seed0", stream="env3")
env = SampledCourseEnv(sampler)            # reset のたびにコースを選ぶ
counts = env.get_counts()                  # VecEnv では env_method("get_counts")
```

- **条件A**：毎エピソード、通常コースを新しく生成する（`pool` は渡さない）。
- **条件B・C**：エピソード開始時に確率0.5でプールから一様に1コースを選ぶ（繰り返し選んでよい）。それ以外は通常コースを新しく生成する。0.5はエピソードを選ぶ確率であり、ステップの割合ではない。
- **プールの形式**：`[{"course_id": "...", "heights": [20個の整数]}, ...]`。IDの重複、長さの違い、範囲外の値はエラーにする。Cの `make_pools` の出力からこの形に変換して渡す。
- **追跡**：`info` に `course_id`、`course_source`（`"normal"` か `"pool"`）、`pool_name` が入る。**観測には入れていない。**
- **数える**：`get_counts()` は `{"normal": {"episodes", "steps", "completed"}, "pool": {...}}` を返す。
- **乱数**：用途名で分けている。混合の選択は `train_mix`、通常コースの生成は `train_normal_course`。並列環境ごとに `stream` を変えること（同じだと全環境が同じコース列になる）。`reset(seed=s)` を呼ぶと、そのseedを混ぜた列で最初からやり直す。
- **学習中の通常コース生成器**（2026-11-17 決定）：`generate_normal_course`（100〜170の8段階から独立に選ぶ）を正式とし、1本ごとの通過可能性の確認は省く。Cの確認付き生成器 `sample_normal_course_heights` と規則は同じで、確認には1本約0.68秒かかるため。ランダムな3,000本がすべて通過可能だったことを根拠にした（`scripts/a_survey_normal_passability.py`）。評価用の通常コース（P1・T1など）は、Cが確認付きで生成する。

### 確認したこと（`tests/test_samplers.py`）

- 20,000回選んで、プールの選択率がB・Cとも0.5±0.02に収まった。
- プール内の選ばれ方は一様だった（χ²検定）。
- 選ばれたコースのIDと高さ列が、プールの元の値と一致した。
- 条件Aではプールを使わず、通常コースのIDは毎回新しかった。
- 300エピソード飛ばして、`get_counts()` が手で数えた値と一致した。
- Gymnasiumの環境チェッカーを通った。

## 2. 共通評価 `flappy_exp.evaluate`

```python
from flappy_exp.evaluate import ModelEntry, load_eval_set, run_evaluation, sb3_ppo_loader
models = [ModelEntry("C_seed0", "C", 0, sb3_ppo_loader("runs/trial/C_seed0/model.zip")), ...]
man = run_evaluation(models, [load_eval_set("P1.json")], out_dir="runs/trial/eval", experiment_version="trial-0")
```

- モデルは更新しない。SB3は `predict(deterministic=True)` で、探索のランダム性を切って評価する。全モデルが同じコースを同じ順で1回ずつ飛ぶ。
- **出力**：`<eval_run_id>.csv` と `<eval_run_id>.manifest.json`。
  - **正式な結果は、manifestの `status` が `"complete"` で、ファイルが `.csv` のものだけ。**
  - 読み込めないモデルや途中の失敗は、manifestの `failures` に記録する。そのモデル×セットの行は書かず、0点で埋めない。この場合は `status="incomplete"` で、CSVは `.csv.partial` のまま残る。
  - プロセスが止まった実行は `status="running"` と `.csv.partial` が残るので、未完了だと分かる。
  - 同じ評価実行IDのファイルがあれば上書きしない（エラーにする）。

### CSVの列（計画書6の最終評価CSV）

| 列 | 意味 |
|---|---|
| experiment_version | 実験版 |
| eval_run_id | 評価実行ID |
| model_id | モデルID（例 `C_seed0`、`base_seed0`） |
| condition | 条件 `A` / `B` / `C` / `base`（分岐前モデル） |
| train_seed | 学習seed |
| eval_set_version | 評価セット版 |
| set_name | セット名（P1, M, T1, T2, T3 など） |
| course_id | コースID |
| course_length | コース長L（検査用に追加した列） |
| pipe_gap | 隙間幅（検査用に追加した列） |
| passed | 通過本数（0〜L） |
| completed | 完走（1/0） |
| collision_cause | 衝突原因 `ground` / `pipe_upper` / `pipe_lower` / `unknown`。衝突なしは空欄 |
| collision_pipe_id | 衝突した土管ID。地面への衝突・原因不明・衝突なしは**空欄**（次の土管番号で埋めない） |
| steps | ステップ数 |
| end_reason | 終了理由 `success` / `collision` / `truncated` |

### 検査 `validate_results(rows, expected)`

- **集計キー**（計画書どおり：実験版・条件・学習seed・セット版・コースID）の重複を検出する。2回分のCSVを単純に連結すると、ここで止まる。
- 次の矛盾を検出する。
  - 通過本数が0〜Lの外にある
  - 完走と終了理由が食い違う
  - `success` なのに通過本数がLでない
  - 地面への衝突なのに土管IDがある
  - 土管への衝突なのにIDが空欄、またはIDが「通過本数−1」でも「通過本数」でもない
  - 衝突していないのに原因がある
- `truncated` は未完了として報告する。
- `expected`（manifestから作れる）を渡すと、各（条件, seed, セット）のコースIDが過不足なく同じ順で並んでいるかも確かめる。

**注意**：集計キーにセット名は入らない。そのため、**同じセット版の中では、コースIDをセット（T1・T2など）をまたいで一意にする必要がある。** `run_evaluation` は、重複していれば開始前にエラーにする。Cがコースに名前を付けるときは注意すること。

### 評価セットの形式（Aからの提案。Cの `courses` に合わせて調整する）

```json
{"set_name": "P1", "set_version": "P-v1", "purpose": "pilot",
 "courses": [{"course_id": "P1-0000", "heights": [130, ...], "length": 20, "pipe_gap": 100,
              "rule_version": "...", "rng": "...", "edited_pipe_ids": [], "passability": "..."}]}
```

必須は `set_name`、`set_version`、`courses[].course_id / heights / length / pipe_gap` の4つ。ほかの項目（生成規則の版、生成乱数、編集した土管ID、通過可能性の確認結果など）はそのまま保持する。

### 確認したこと（`tests/test_evaluate.py`）

Bの試運転モデルとCの予備セットPは、まだないので代わりのもので確かめた。

- モデルの代わり：簡易方策3種と、重みを固定した線形方策
- Pの代わり：試験用の小さな評価セット

確かめた内容：

- 4モデル×2セット（コース4本と2本）で、CSVが24行になった。各モデル・各セットのコースIDの順序が一致した。
- 評価を2回やり直すと同じ結果になり、`run_course` で直接飛ばした結果とも一致した。
- 読み込めないモデル、評価途中の例外、途中で止まった実行を検出できた。いずれの場合も0点の行は書かれなかった。
- 重複と各種の矛盾を検出できた。

## 3. 未確認・次に必要なもの

- **Bの試運転モデル（SB3のPPO）での評価は確認済み（2026-11-17）。** Bの確認結果を再現し、P1・P2-test・M の評価が `complete` になり、Mac と VM で結果が一致した（`docs/agent_notes/A.md`）。`stable-baselines3==2.9.2` と `torch==2.9.1`（VMは `+cu126`）は `requirements.txt` に追加済み。
- **Cの予備セットPと通常コース生成器を受け取っていない。** 届いたら、評価セットの形式とプールの形式をCと確定する。
- 再評価したときに採用する評価実行IDを決める「採用表」は、Aの案として `scripts/a_eval.py`（adopt・collect）と `flappy_exp/adoption.py` に実装した（2026-11-17）。形式はCと確定する。使い方は `docs/agent_notes/A.md` の「評価コマンドと採用表」。
- 工程7（小規模に全工程を一周する）は、BのモデルとCのプールがそろってから行う。
