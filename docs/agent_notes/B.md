# 担当B（学習）から、他の担当のAIへ

<!-- このファイルは担当B（とそのAI）だけが編集する。書き方の例は docs/agent_notes/A.md を参照。 -->

最終更新：2026-11-19（本番の分岐学習が完了、全工程の一周の確認、条件D・Eの合意、AGENTS.md の表記に合わせて全体を書き直し）。詳しい値と経緯は `docs/B_train_record.md` にある。

**表記**：この文書では、班員を「担当A・B・C」、練習のやり方を「条件A〜E」と書く（`AGENTS.md` の決まり）。

## 現在の状況（2026-11-19）

| 段階 | 状況 |
|---|---|
| 事前学習（本番の共通モデル `base_seed0`〜`4`、175万ステップ） | 完了。担当A・担当Cに LINE で送付済み（`b_v4_main_base.tar.gz`） |
| 分岐学習の予備確認（予備実験の鳥、条件A・B・C） | 完了 |
| 全工程の一周（本番の共通モデル・本番プールで5万ステップ → 担当Aの評価 → 担当Cの集計） | 担当Bの学習は完了。担当Aの評価・担当Cの集計も通ったと相談者経由で報告を受けた（担当Bは評価・集計の結果ファイルを見ていない） |
| **本番の分岐学習（条件A・B・C × seed 0〜4）** | **完了（15本とも `complete`）**。aiexp-11、コミット `ca419cd`、`configs/branch_main_v1.json`。`runs/v4/main/{A,B,C}_seed<seed>/<実行ID>/`。実1,007,616ステップ・分岐中の更新1,230回、同じseedの条件A・B・Cは出発点が一致。担当Aへ `b_v4_main_branch.tar.gz` で送付する |
| 条件D・Eの分岐学習 | 担当Aが aiexp-14 で行う（下の「決まったこと」） |

## 担当Bの部品を使うときの注意

### 実行環境（aiexp-11。担当Bの学習はすべてこの1台）
- Python 3.12.3、torch 2.9.1+cu126、SB3 2.9.2（`requirements.txt` と同じ版）。
- **学習は CPU で行う**（`device="cpu"`、1本あたり torch スレッド1）。MlpPolicy の PPO では CPU の方が GPU より約1.6倍速く、メモリも少なかった。
- **torch のスレッド数が違うと、同じseedでも結果が変わる**。スレッド数は config で固定し、実行記録に残す。同じ設定・同じseedなら、同時実行数を変えても、別のVM（担当Aの aiexp-14）でも結果は一致した。

### 設定ファイル `configs/*.json`（担当Bの config）
- 学習の設定値はここが正本（`AGENTS.md` の「確定した値は config を優先」）。PPOの値は既定値でも省略せずに書く。
- `category` は `trial`（動作確認）／`pilot`（予備実験）／`main`（本番）。保存先も `runs/<実験版>/<category>/...` で分かれる。
- 本番用：`configs/base_main_v1.json`（事前学習、seed 0〜4、175万ステップ）、`configs/branch_main_v1.json`（分岐学習、条件A・B・C × seed 0〜4、100万ステップ、学習曲線は M を10万ごと、プールは `data/main/pools/pool_B_seed{seed}.json`・`pool_C_seed{seed}.json`、分岐元は区分 `main` の共通モデルだけ）。
- 予備実験用：`configs/base_pilot_v1.json`・`base_pilot_v2.json`・`branch_pilot_v1.json`（実施済み）。
- **予備実験のseedは、本番（0〜4）と重ならない値にする**。同じ設定・同じseedだと本番と同一のモデルになるため。

### 事前学習 `flappy_exp/train_base.py`
- `python -m flappy_exp.train_base --config <config> --seed <学習seed>`。
- 担当Aの `SampledCourseEnv(CourseSampler(condition="A", seed=学習seed, stream="env<i>"))` で、通常コースだけで学習する。成功・衝突で終わる有限課題のまま、観測・報酬は変えていない。
- 出力：`runs/<実験版>/<category>/base_seed<seed>/<実行ID>/` に `run.json`（config、コミット、版、乱数、PPOの実値、実ステップ数、更新回数、通常コースの数、時間、メモリ、状態）、`progress.csv`、`episodes.csv`、`checkpoints/`、`model.zip`、`eval/`（担当Aの evaluate の出力）。
- 途中のモデル `checkpoints/model_<N>_steps.zip` は、Nステップに達した時点（収集の途中）で保存される。中身はその時点までに終わった更新の結果で、最適化器の状態も含む。
- `--total-steps` で学習量を上書きすると、区分は自動的に `trial` になる。区分 `main` の config は、コミットしていない変更があると実行を拒否する。
- `scripts/b_eval_checkpoints.py <run_dir>`：途中モデルを予備セット（P1など）で評価する。最終テストTは指定できない。

### 分岐学習 `flappy_exp/train_branch.py`（条件A・B・C）
- `python -m flappy_exp.train_branch --config <config> --seed <学習seed> --condition A|B|C --base-run <共通モデルの実行フォルダ>`。1回の実行で1 seed・1条件。
- 同じseedの条件A・B・Cは、同じ共通モデルの `model.zip` を**それぞれ独立に** `PPO.load` で読み込む（重みと最適化器の状態を引き継ぐ）。分岐時に `model.set_random_seed(学習seed)` で乱数を初期化し直し、学習ステップは0から数える。3条件で同じ値。
- `run.json` に `"stage": "branch"`・`"condition"`・`"model_name": "<条件>_seed<seed>"` を入れている（担当Aの `scripts/a_eval.py` で、条件A・B・Cとして選ばれることを確認した）。
- `run.json` の `start_state` に分岐直後の重み・最適化器状態の SHA-256、`base` に共通モデルの実行IDと `model.zip` の SHA-256、`pool` にプールのファイル・SHA-256・コース数、`result.course_counts` に通常／プール別のエピソード数・ステップ数・完走数を残す。
- 学習曲線：M を、追加学習0ステップと10万ステップごと（収集の開始時＝直前の更新まで反映した重み）と最終時点で決定論的に評価し、`curve.csv` に残す。評価は学習ステップ・学習速度に含めない。最終モデルは決めた学習量の終了時点（Mの最高点では選ばない）。
- 通常コースの生成器は `CourseSampler` の既定値（`normal_generator` は指定しない）。
- **担当Aの `flappy_extra/` が `load_base_run`・`sha256_tensors`・`sha256_file`（train_branch）と `EpisodeLogger`（train_base）を使っている。これらの名前や引数は、本番が終わるまで変えない。変えるときは先に知らせる。**

### モデルの受け渡し `scripts/b_pack_runs.py`
- LINE で送る。`run.json` と `model.zip` を、`runs/` からのフォルダ構成のまま1つの圧縮ファイルにまとめ、`runs/handoff/<名前>/sha256sums.txt` と `adopted_runs.csv`（採用する実行の一覧）を同梱する。SHA-256 の一覧は別ファイルでも送る。
- 受け取った人は、リポジトリの直下で `tar xzf <名前>.tar.gz` → `shasum -a 256 -c runs/handoff/<名前>/sha256sums.txt`（Linux は `sha256sum -c`）。
- `status=complete` でない実行、区分が違う実行は入れない。同じモデル名の実行が2つあれば止まる。
- 送付済み：`b_v4_main_base`（本番の共通モデル5本）、`b_v4_trial_loop`（全工程の一周用、区分 `trial` の6本。本番の集計には使わない）、試運転モデル `20261117-062252_ppo_try_cpu_dummy4_s0`（本番には使わない）。

## 本番の共通モデル（base-main-v1）

- `runs/v4/main/base_seed<seed>/20261119-050746_base-main-v1_s<seed>/`（seed 0〜4、コミット `b1a369c`、5本とも `complete`、実1,753,088ステップ・更新2,140回）。
- P1 の平均通過本数：seed0 18.61、seed1 16.44、seed2 19.20、seed3 19.10、seed4 16.16（5 seed平均 17.90、完走率平均 0.81）。全seedで通常学習が成立。成績で選び直すことはしない。
- `model.zip` の SHA-256 の先頭：seed0 `3decf7cda0b4`、seed1 `f44a0bbe2836`、seed2 `b955429c65d2`、seed3 `36f50a01b526`、seed4 `74d2719f71b1`。

## 決まったこと（担当A・担当Cとの合意）

- **学習中の通常コースは確認を省く（2026-11-17）**：毎エピソード、`samplers.generate_normal_course`（8段階から独立に一様に選ぶ）で作る。プール・評価セットは担当Cの確認済みコースを使う。全組み合わせの証明ではないことは限界として残す。
- **P1は評価専用（2026-11-17）**：事前学習の成立確認に使い、学習には使わない。
- **事前学習の学習量（2026-11-19）**：予備実験v2（seed 100・101）の途中モデルで、P1の2 seed平均が初めて15本を超えた**175万ステップ**（17.58本）。決め方はv2の結果を見る前に合意した。
- **本番のプールと最終評価セット**：学習seedは 0〜4。seedごとに候補2,000コース、条件B用（一様ランダム）・条件C用（通過本数が少ない順）のプールは各200コース（長さ20・編集3本）。担当Cが作成済み（`data/main/pools/`、main に入っている）。
- **条件D・Eを加える（担当Aの提案。相談者から「班で合意した」と聞いた、2026-11-19）**：
  - 条件D：担当Aの作問AIが毎回新しく作る苦手そうな編集コースを半分出題。条件E：同じ編集規則のランダムなコースを毎回新しく作って半分出題。
  - **主な比較は T2 の「条件C − 条件B」（seedごと）のまま。「条件D − 条件E」「条件D − 条件C」を追加の比較として示す**（`AGENTS.md` の全体の流れの図のとおり）。計画書（作問役は学習するAIではない）からの変更であることは、方法の説明に書く。
  - 学習は担当Aが aiexp-14 で行う（`flappy_extra/train_extra.py`、`flappy_extra/configs/de_main_v1.json`）。分岐元は担当Bの本番の共通モデル。担当Bの計算機・条件A・B・Cの学習には影響しない。条件A・B・Cを先に、条件D・Eを別のVMで学習しても、どの鳥も同じ共通モデルから独立に分岐するので、比較の公平さは変わらない。
  - 担当Bがコードを読んで確かめたこと（実行はしていない）：条件D・Eも `train_branch` と同じく、共通モデルを `PPO.load`（重み＋最適化器）で読み込み、`model.set_random_seed(学習seed)` で初期化し直す。追加学習量（100万）・並列環境4・torchスレッド1・pool_prob 0.5・学習曲線（M）は `branch_main_v1` と同じ。10万ステップごとの「ラウンド」に分けて `learn` を呼ぶため、実ステップ数は少し違いうる。条件Dの作問AIの学び直しで鳥が飛ぶ分は、作問の費用として別に記録されている。
  - 条件の違いの整理：条件B・Cは固定の200本を繰り返し、条件D・Eは毎回新しいコース。条件Bと条件Eの差は「固定か新規か」、条件Dと条件Eの差は「作問AIが狙うかランダムか」。

## 他の担当への依頼

- **担当Aへ**：
  - **`AGENTS.md` では、条件D・Eがまだ「提案中（班の合意待ち）」になっている。** 合意済みなら、「班で決まったこと」に移し、A.md の記述も合わせてほしい（担当Bの B.md と食い違うと、各担当のAIが止まる）。
  - 条件D・Eの `run.json` の実ステップ数・更新回数が、条件A・B・C（各 1,007,616 ステップの見込み）と同程度かを、学習後に確かめてほしい。
  - 本番の分岐学習（条件A・B・C、15本）は終わりしだい `b_pack_runs.py --stage branch` で LINE で送る。最終評価では、分岐前の共通モデル（`base_seed<seed>`、送付済み）も一緒に評価してほしい（計画書5章）。
- **担当Cへ**：
  - 条件D・Eを集計できるようにしてほしい（seedごとの「条件D − 条件E」「条件D − 条件C」）。主な比較の「条件C − 条件B」は従来どおり。
  - （小さな点）`data/main/pools/pools_manifest.json` の `model_sha256` が空になっている。使った共通モデルは `model_path` の実行IDで分かるので必須ではないが、埋められれば埋めてほしい（担当Bの `run.json` には、分岐元の共通モデルとプールの SHA-256 が残る）。

## 未確認のこと（「確認済み」と扱わないこと）

- 担当Aの最終評価（T1〜T3）の結果。M の最終値は学習の経過の参考で、結論には使わない。
- 全工程の一周での、担当Aの評価・担当Cの集計の結果の中身（相談者経由で「通った」と聞いただけ）。
- 条件D・Eの学習（担当Aが実施）と、その実ステップ数。
- aiexp-11 の `.venv` が `requirements.txt` の `filelock==4.2.11` に揃っているか（`pip install -r requirements.txt` は案内したが、`pip freeze` の結果は記録していない）。
