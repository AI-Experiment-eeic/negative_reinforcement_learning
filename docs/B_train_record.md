# 担当B 作業記録（学習と実行管理）

## 実装開始時の記録（2026-11-17）

| 項目 | 内容 |
|---|---|
| 担当 | B（鳥AIの学習と実行管理） |
| 現在の工程 | 工程1「同じ環境を準備する」完了 → 工程2「元のゲームでPPOを短く試す」へ |
| 実行先 | Azure VM `aiexp-11`（SSH設定名 `aiexp`。各班員のPCから入れるVMは1台だけなので、Bの学習はすべてこの1台で行う） |
| 編集先 | 手元Macのリポジトリ、ブランチ `b/train`。VM上では編集・コミットしない |
| 同期 | Mac → VM を rsync（`.venv`・`runs`・`.DS_Store` を除外）。VM側の作業フォルダは `~/negative_reinforcement_learning` |
| 取り込んだコミット | `dc0bb48`（main、PR #4 まで。Aの工程1〜6、Cの passability・courses を含む） |
| データ・モデル・ログ | VMの `runs/<実験版>/<trial｜pilot｜main>/<実行ID>/`（git管理外）。区分の運用は班で確定する |
| AIが行うこと | 手元Macでのコード・記録の作成、CPUでの小規模な動作確認 |
| 人間が行うこと | VMへの接続、rsync、VMでの実行と結果の返送、班への共有 |

## aiexp-11 の環境（2026-11-17 05:38 UTC に確認）

| 項目 | 値 |
|---|---|
| CPU | 4コア |
| メモリ | 27GiB（スワップなし） |
| ディスク空き | 238G |
| GPU | Tesla T4（16GB）、ドライバ 595.91.07（CUDA 13.2まで対応） |
| OS標準のPython | 3.12.3 |
| 授業用 `~/venv` | torch 2.9.1+cu126、`cuda.is_available()=True`（参照のみ。変更していない） |
| 自動シャットダウン | オフ |

VMの時刻はUTC。ログの時刻もUTCで残る。

### プロジェクト用 `.venv`（VM）

- `python3.12 -m venv .venv` → `pip install -r requirements.txt`。
- 追加（候補。CPU/GPU比較の前なので未確定）：
  - `torch==2.9.1+cu126`：`pip install -c requirements.txt torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple`
  - `stable-baselines3==2.9.2`：`pip install -c requirements.txt stable-baselines3`
- 確認結果：`torch 2.9.1+cu126 / CUDA 12.6 / cuda.is_available()=True / Tesla T4 / SB3 2.9.2`。
- `pip freeze` と `requirements.txt` の差分は追加のみ（torchの依存 `nvidia-*-cu12`・`triton`・`sympy`・`networkx`・`Jinja2`・`MarkupSafe`・`filelock`・`fsspec`・`mpmath`・`setuptools`、および `stable_baselines3`）。**共通の版は変わっていない。**
- Aの試験：`tests/test_passability.py`・`tests/test_courses.py` を除いて全件通過。

### Cの試験について（未解決）

- VMで `tests/test_courses.py`・`tests/test_passability.py` を含めて実行したところ非常に遅く、Ctrl+C でも止まらなかった。どの試験かは特定していない。Bの手元では当面これらを回さない。
- `courses.generate_normal_course` は1本ごとに通過可能性の探索と実環境再生を行う。学習では毎エピソード通常コースを生成するため、そのまま使うと学習速度が生成で律速される恐れがある。扱いをA・Cと相談する（`docs/agent_notes/B.md`）。

## 工程2 元のゲームでのPPO試運転（`scripts/b_trial_ppo.py`）

### スクリプトの仕様

- 環境：`FlappyBird-v0`、`use_lidar=False`（観測12個）。その他の引数は既定値（`audio_on=False`、`render_mode=None`、`score_limit=None`）。
- 元のゲームは衝突でしか終わらないため、`max_episode_steps`（既定10,000）で gymnasium の TimeLimit を付ける。上限到達は `truncated` として記録する。成功終端（Aの course_env）は使わない。
- PPO（`MlpPolicy`）。設定は SB3 2.9.2 の既定値を基本とし、`--ppo-kwargs` で変えた場合も含めて**モデルが実際に持つ値**を `config.json` に記録する。
- `--device cuda|cpu` を切り替えられる。`cuda` を指定して実際がCPUだった場合は止める。
- 記録：通過本数（`info["score"]`）、報酬合計、終わり方、実ステップ数、更新回数、学習区間だけのfps、準備と確認の時間、最大メモリ（RSS・GPU）、gitのコミット、各パッケージの版。
- 学習後に、探索のランダム性を切った方策で元のゲームを `--eval-episodes` 回飛ばす（`reset(seed=1,000,000+k)`）。学習ステップには含めない。最終テストTとは無関係。
- 保存先：`runs/<実験版>/trial/<実行ID>/`。同じ実行IDへは上書きしない。

### 手元Macでの動作確認（2026-11-17、CPU、torch 2.9.1（CPU版）・SB3 2.9.2、学習の成否は見ていない）

- 指定5,000ステップ・並列環境2（DummyVecEnv）：実ステップ数 8,192（収集単位4,096の倍数に切り上がる）、更新回数20、`config.json`・`episodes.csv`・`progress.csv`・`eval.csv`・`model.zip` を出力し `status=complete`。
- SubprocVecEnv（並列環境2）でも同様に完了した。
- 記録されたPPOの実値（SB3 2.9.2の既定）：learning_rate 0.0003、n_steps 2048、batch_size 64、n_epochs 10、gamma 0.99、gae_lambda 0.95、clip_range 0.2、ent_coef 0.0、vf_coef 0.5、max_grad_norm 0.5、net_arch pi/vf とも [64, 64]、活性化 Tanh、Adam（eps 1e-5）、パラメータ数 10,179。
- 保存した `model.zip` を `PPO.load` で読み込み、Aの `flappy_exp.runner.run_course(..., sb3_policy(model))` で20本コースを飛ばせることを確認した（観測の形が一致）。

### aiexp-11 での試行結果（2026-11-17、1本ずつ順に実行、他の負荷なし）

共通：コミット `dc0bb48` ＋ 本スクリプト（未コミット）、torch 2.9.1+cu126、SB3 2.9.2、指定20万ステップ、DummyVecEnv 並列環境4、学習seed 0、PPOはSB3既定値、`max_episode_steps=10000`。

| 項目 | `--device cuda` | `--device cpu` |
|---|---|---|
| 実行ID | `20261117-061919_ppo_try_cuda_dummy4_s0` | `20261117-062252_ppo_try_cpu_dummy4_s0` |
| 実際のデバイス | cuda（Tesla T4） | cpu（torchスレッド4） |
| 実ステップ数／更新回数 | 204,800／250（収集単位8,192） | 204,800／250 |
| 学習区間のfps | **1,246.7** | **1,979.6**（GPUの約1.6倍） |
| 学習時間 | 164.3秒 | 103.5秒 |
| 最大RSS | 1,414 MiB | 606 MiB |
| GPUメモリ（最大確保） | 17.5 MiB | — |
| エピソード数（打切り） | 3,290（0） | 3,010（0） |
| 学習中の通過本数（直近100の平均／最大） | 0.92／2 | 2.81／16 |
| 学習後の決定論的確認10回（平均／最大） | 1.0／1 | 6.1／17 |

- SB3が「MlpPolicyのPPOは主にCPU向けで、GPUでは利用率が低く遅くなり得る」と警告を出した。実測でもCPUの方が速く、メモリも少なかった。
- 通過本数は0本から伸びており、観測と終了の扱いに明らかな問題は見られない。
- 通過本数の差（cuda 0.92 対 cpu 2.81）は、seed 1つずつの比較であり、GPUとCPUの数値計算の違いで経験列が分かれた結果である。学習の質の差とは結論しない。
- `max_rss_children_mib` が本体と同じ値になっているのは、開始時に git を子プロセスで呼んだときの記録と考えられる。DummyVecEnvでは子プロセスの環境はないので、この値は使わない。

### 暫定の判断（班で確定する）

- 実行デバイスは **CPU** を提案する。PyTorchのビルドは、測定に使った 2.9.1+cu126 のまま `device="cpu"` で使う案と、CPU版のビルドに替える案がある（CPU版に替える場合は測り直す）。
- 単独で約2,000 fpsなら、追加学習1,500万ステップは単純計算で約2.1時間、事前学習250万ステップは約21分になる。ただし、同時実行時の合計fps（工程3）と、コース指定環境・コース選択の処理を加えたときの速度は未測定。

## 工程3 同時実行の測定（aiexp-11、2026-11-17、コミット `4bc9f38`）

条件：`--device cpu --torch-threads 1`、DummyVecEnv 並列環境4、指定20万ステップ（実204,800）、PPOはSB3既定値。同時に起動した本数だけを変え、ほかの処理は動かしていない。

| 同時実行数 | 1本あたりのfps | 合計fps | 1本あたりの最大RSS |
|---|---|---|---|
| 1（`conc1`） | 2,025 | 2,025 | 606 MiB |
| 3（`conc3`、seed 0〜2） | 1,942〜1,949 | **約5,840** | 約606 MiB |
| 4（`conc4`、seed 0〜3） | 1,841〜1,850 | **約7,380** | 約605 MiB |

（参考：torchスレッド4で1本だけ動かした場合は1,980 fps。スレッドを増やしても速くならなかった。）

- 4コアのVMで、4本までは同時実行数にほぼ比例して合計fpsが伸びた。5本以上は未測定（コア数を超えるので伸びない見込み）。
- メモリは1本あたり約0.6GiBで、27GiBに対して余裕がある。
- **再現性**：同じ設定（CPU、torchスレッド1、seed 0）の `conc1`・`conc3`・`conc4` の seed 0 は、通過本数（直近100の平均2.46）が一致した。同時実行数を変えても、同じseedは同じ結果になった。一方、torchスレッド4の実行（2.81）とは一致しない。**本番ではtorchスレッド数をconfigで固定して記録する。**
- GPUでも、同じ設定の2回（`061426`・`061919`）は同じ結果（0.92）になった。

### 時間の見積もり（単純計算。コース指定環境・コース選択・Mの評価の負荷は含まない）

| 作業 | 学習量 | 3本同時（約5,840 fps） | 4本同時（約7,380 fps） |
|---|---|---|---|
| 事前学習（5 seed） | 250万 | 約7分 | 約6分 |
| 追加学習（5 seed × 3条件） | 1,500万 | 約43分 | 約34分 |

- 1台（aiexp-11）でも、5 seed・計画どおりの学習量で十分に収まる見込み。seedを3に減らす必要は、今のところない。
- 案：**同じseedのA・B・Cの3本を同時に動かし、seedを順に進める**（条件間で負荷が等しくなり、1コアをMの評価や監視に残せる）。

### 暫定の判断（班で確定する）

- 実行デバイスは **CPU**、torchスレッド数は **1**（1本あたり）を提案する。PyTorchは測定に使った 2.9.1+cu126 のビルドを `device="cpu"` で使う。
- SB3 は 2.9.2。

### 未確認

- 5本以上の同時実行。
- Aの course_env・samplers を使ったときの速度。
- 事前学習50万ステップで、20本コースの平均15本程度に届くか（Day 2の予備確認）。

## 工程4・5 事前学習 train_base の準備（2026-11-17）

### 作ったもの

- `configs/base_pilot_v1.json`：事前学習の予備実験用の設定（seed 0、50万ステップ、途中モデルは10万ステップごと、CPU、torchスレッド1、DummyVecEnv 並列環境4、PPOはSB3 2.9.2 の既定値を明記、通常コースはAの暫定生成器 `a_provisional`、学習後に P1 で評価）。
- `flappy_exp/train_base.py`：Aの `SampledCourseEnv` + `CourseSampler(condition="A")` で学習し、途中モデル・最終モデル・実行記録を保存し、学習後に Aの `evaluate` で評価する。

### 手元Macでの確認（CPU、torch 2.9.1（CPU版）、SB3 2.9.2。学習の成否は見ていない）

- 指定3万ステップ（`--total-steps` で上書き → 区分は trial）：実ステップ32,768、`run.json`・`episodes.csv`・`progress.csv`・`model.zip` を出力。終わり方は全て `collision`、`truncated` は0。Aの `evaluate` で P1（100コース）の評価が `status=complete` で完了し、結果が `run.json` に入った。
- 途中モデル：保存間隔を8,192にした設定で、`model_8192_steps.zip`・`model_16384_steps.zip` が保存された。`PPO.load` で読み込め、16,384ステップの方は最適化器の状態（12項目）も復元された。8,192ステップの方は最初の更新より前に保存されるため、最適化器の状態は空だった（正常）。
- **再現性**：同じ設定・同じseedで2回学習し、`episodes.csv` が完全に一致した。
- Cの `sample_normal_course_heights`（検証付きの通常コース生成）は、手元Macで1本あたり約0.6秒（長さ20、5本の平均）。学習中に毎エピソード使うと遅すぎるため、A・Cに相談中（`docs/agent_notes/B.md`）。

### 注意

- 途中モデル `model_<N>_steps.zip` はNステップに達した時点（収集の途中）で保存されるため、中身はそれ以前に終わった更新までの結果。分岐学習でMの評価間隔を決めるときに考慮する。
- Aの `evaluate` の評価実行IDは日本時間、Bの実行IDはUTCで付いている。

### 未実施

- aiexp-11 での予備実験（seed 0、50万ステップ）。

## 予備実験 base-pilot-v1（aiexp-11、2026-11-17 07:19 UTC、コミット `0ffa828`）

実行ID `20261117-071940_base-pilot-v1_s0`。`configs/base_pilot_v1.json`（seed 0、指定50万ステップ、CPU、torchスレッド1、並列環境4、通常コースは `a_provisional`）。1本だけで実行。

| 項目 | 値 |
|---|---|
| 実ステップ数／更新回数 | 507,904／620（収集単位8,192） |
| 学習区間のfps | 1,900（元のゲームの試運転とほぼ同じ。course_env・samplers の負荷は小さい） |
| 学習時間／P1評価の時間 | 267秒／8秒 |
| 最大RSS | 607 MiB |
| エピソード数 | 4,423（success 23、collision 4,400、truncated 0） |
| 学習中（直近100）の平均通過本数／完走率 | 5.59／0.03 |
| **P1（20本コース×100）の平均通過本数／完走率** | **6.45／0.08** |

- 学習中の平均通過本数は、10万ステップで0.59 → 30万で4.03 → 50万で5.3と伸び続けており、まだ頭打ちではない（揺れは大きい）。
- **計画書の目安（P1で平均15本程度）に届いていない。** 手順書6に従い、予備実験で学習量を見直す。条件を変えるのは学習量だけにし、PPOの設定は既定値のままにする（変える場合は全seed共通にして理由を残す）。

### A・Cとの合意と、予備実験v2の変更（2026-11-17）

- **学習中の通常コースは検証を省く（Bの案1）**：Cが同意し（`c/passability` の C.md）、Aも同じ案を提案した（`a/torch-sb3` の A.md）。Aはランダムな通常コース3,000本（隙間100px・90px）と厳しい並びがすべて通過可能だったことを確認した（全組み合わせの証明ではない）。config の `normal_generator` は `a_provisional` のまま。
- **P1は評価専用**（Cが了解）。
- **予備実験v2のseedを 0・1 から 100・101 に変更した（実行前）**。この実験では同じ設定・同じseedの結果が完全に一致するため、本番と同じseedで予備実験をすると、予備実験で成績を見たモデルと本番の共通モデルが同一になる。予備実験と本番を分けるため、予備実験のseedは本番（0〜4）と重ならない値にする。v1は seed 0（50万ステップ）で実施済みだが、本番とは学習量が違うので同一のモデルにはならない。
- **学習量の決め方（結果を見る前に決めた規則）**：予備実験v2の2つのseedの平均で、P1の平均通過本数が15本程度に届いた最初の途中モデルのステップ数を、本番の事前学習の学習量にする（全seed共通）。300万ステップでも届かない場合は、学習量だけでは足りないと判断し、PPOの設定を見直すかを班で相談する。本番の共通モデルは、決めた学習量で5 seed分を最初から学習する。
- **環境の版**：Aが `requirements.txt` に torch・SB3 を追加した版では `filelock==4.2.11`、aiexp-11 の `.venv` は 4.2.10。学習に関わる部品ではないため予備実験v2はこのまま行い、本番の前に main を取り込んで `pip install -r requirements.txt` で揃える。

### 学習量の決め方の合意（2026-11-19、予備実験v2の実行前）

- 3人で合意：予備実験v2の途中経過（25万ステップごとの途中モデルのP1評価）を見て、**目安（P1の平均15本）を超えたところ**を本番の事前学習の学習量の基準にする。
- 具体的な当てはめ方（Bの提案どおり）：seed 100・101 の平均通過本数が初めて15本を超えた途中モデルのステップ数を、seed 0〜4 共通の学習量にする。300万ステップでも超えなければ、PPOの設定の見直しを班で相談する。
- 本番の共通モデルは、決めた学習量で最初から学習する（予備実験のモデルは使わない）。
- 本番モデルの受け渡しは LINE で行う（`run.json` と `model.zip` を `runs/` からのフォルダ構成のまま圧縮し、実行IDの一覧と SHA-256 を添える。詳細は `docs/agent_notes/B.md`）。

## 工程9 分岐学習 train_branch の準備（2026-11-19）

### 作ったもの

- `flappy_exp/train_branch.py`：1 seed・1条件の追加学習。共通モデルの `model.zip` を `PPO.load` で独立に読み込み（重み＋最適化器の状態）、`model.set_random_seed(学習seed)` で乱数を初期化し直し、`reset_num_timesteps=True` で0ステップから学習する。Aの `CourseSampler(condition=..., pool=..., pool_prob=0.5, stream="env<i>")`、通常コースは既定値。M で学習曲線（0ステップと10万ごと＋最終）。
- `configs/branch_pilot_v1.json`：予備・小規模確認用（seed 100・101、100万ステップ、プールは仮に P2-train を B・C 両方に使用）。
- `flappy_exp/train_base.py`：Aの依頼に合わせ、通常コースの生成器を指定せず CourseSampler の既定値を使うようにした（`a_provisional`・`default` はどちらも既定値。同じ関数なので結果は変わらない）。

### 手元Macでの確認（2026-11-19、CPU、torch 2.9.1（Mac版）・SB3 2.9.2、学習量はごく少ない）

- 共通モデル（train_base、seed 100、16,384ステップ、区分 trial）から、A・B・C を各16,384ステップ分岐した。3条件とも `status=complete`。
- **出発点の一致**：A・B・C の分岐直後の重み・最適化器状態の SHA-256 が一致した（最適化器の状態12項目を引き継いでいる）。
- 更新回数：分岐中20回（共通モデルの20回と合わせて40回）。学習ステップは0から数え直された（16,384）。
- コース選択：Aは通常のみ（329エピソード）。B・C はプール173エピソード・通常156エピソード（エピソード単位でほぼ半々）。
- **再現性**：同じ設定で B を2回学習し、`episodes.csv` と学習後の重み・最適化器状態が一致した。学習曲線の評価間隔を変えても（8,192ごと／事実上なし）一致し、**Mの評価が学習の経過に影響しない**ことを確かめた。`model.zip` のファイル自体は保存時刻などで毎回変わるため、同一性は重みの SHA-256 で確かめる。
- Aの `eval_tools.select_models` で、共通モデルが条件 `base`、分岐3本が条件 A・B・C として選ばれ、`evaluate_runs` で M の評価（80行）が `complete` になった。

### Cの `c/passability` で見つけた問題（Cへ連絡、`docs/agent_notes/B.md`）

- `select_bc_pools`：B用に「未完走・通過本数が少ない順」、C用に「完走・通過本数が多い順」を選んでおり、計画書（B用は一様ランダム、C用は通過本数が少ない順、同点は専用の乱数、重複は許す）と違う。
- `evaluate_candidates_with_policy`：`run_course` の dict を属性で読んでおり、P2-train の2コースで `AttributeError` になった（Bの手元で実行して確認）。

### 未実施

- aiexp-11 での分岐学習（予備実験v2の共通モデルを使った小規模確認）。
