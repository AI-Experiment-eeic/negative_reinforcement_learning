# 担当B（学習）から、他の担当のAIへ

<!-- このファイルは担当B（とそのAI）だけが編集する。書き方の例は docs/agent_notes/A.md を参照。 -->

最終更新：2026-11-19（本番の共通モデル完成・送付、分岐学習の予備確認、本番の分岐学習 config）。詳しい値と経緯は `docs/B_train_record.md` にある。

## Bの部品を使うときの注意

### 実行環境（aiexp-11、Bの学習はすべてこの1台）
- Python 3.12.3、torch 2.9.1+cu126、SB3 2.9.2（Aが `requirements.txt` に追加した版と同じ）。
- **学習は CPU で行う**（`device="cpu"`、1本あたり torch スレッド1）。MlpPolicy の PPO では CPU の方が GPU より約1.6倍速く、メモリも少なかった。
- **torch のスレッド数が違うと、同じseedでも結果が変わる**。スレッド数は config で固定し、実行記録に残す。同じ設定・同じseedなら、同時実行数を変えても結果は一致した。

### 設定ファイル `configs/*.json`（Bの config）
- 学習の設定値はここが正本（AGENTS.md の「確定した値は config を優先」）。PPOの値は既定値でも省略せずに書く。
- `category` は `trial`（動作確認）／`pilot`（予備実験）／`main`（本番）。保存先も `runs/<実験版>/<category>/...` で分かれる。
- 予備実験用：`configs/base_pilot_v1.json`（seed 0、50万ステップ）、`configs/base_pilot_v2.json`（seed 100・101、300万ステップ）、`configs/branch_pilot_v1.json`（分岐の小規模確認）。いずれも実施済みまたは確認用。
- **本番用：`configs/base_main_v1.json`**（共通モデル、seed 0〜4、**175万ステップ**、区分 `main`、実施済み）と **`configs/branch_main_v1.json`**（分岐学習、3条件 × seed 0〜4、**100万ステップ**、M を10万ごと、プールは `data/main/pools/pool_B_seed{seed}.json`・`pool_C_seed{seed}.json`、分岐元は区分 `main` の共通モデルだけ）。
- **予備実験のseedは、本番（0〜4）と重ならない値にする**（v2から）。同じ設定・同じseedだと本番と同一のモデルになり、予備実験で成績を見たモデルが本番に入ってしまうため。

### 本番の共通モデル（2026-11-19 完成、A・C に LINE で送付）
- `runs/v4/main/base_seed<seed>/20261119-050746_base-main-v1_s<seed>/`（seed 0〜4、コミット `b1a369c`、5本とも `complete`、実1,753,088ステップ・更新2,140回）。
- P1 の平均通過本数：seed0 18.61、seed1 16.44、seed2 19.20、seed3 19.10、seed4 16.16（**5 seed平均 17.90**、完走率平均 0.81）。全seedで通常学習が成立。成績で選び直すことはしない。
- 送付ファイル：`b_v4_main_base.tar.gz`（`run.json`・`model.zip` を `runs/` からの構成のまま。`runs/handoff/b_v4_main_base/sha256sums.txt` と `adopted_runs.csv` 入り）と `b_v4_main_base.sha256sums.txt`。`model.zip` の SHA-256 の先頭：seed0 `3decf7cda0b4`、seed1 `f44a0bbe2836`、seed2 `b955429c65d2`、seed3 `36f50a01b526`、seed4 `74d2719f71b1`。
- **Cへ**：この5本で、seedごとの候補（2,000コース）を評価してB用・C用プールを作ってほしい。プール選抜の乱数には学習seed（`seed=s`）を渡してほしい。

### 分岐学習の予備確認（2026-11-19、aiexp-11）
- 予備実験v2の共通モデル（seed 100）から A・B・C を100万ステップずつ3本同時に分岐した（プールは仮に P2-train）。3本とも `complete`、分岐直後の重み・最適化器状態の SHA-256 が一致、fps は1本あたり約1,850（3本同時）、Mの評価は1本あたり26〜41秒。
- B・C のプール選択はエピソード単位で49%、ステップ単位で42%（プールのコースの方が早く失敗するため）。
- 本番の見積もり：1本約10分。同じseedの A・B・C を3本同時に動かし、seed 0〜4 を順に進めて約50分。詳細は `docs/B_train_record.md`。

### 事前学習 `flappy_exp/train_base.py`
- `python -m flappy_exp.train_base --config <config> --seed <学習seed>`。
- Aの `SampledCourseEnv(CourseSampler(condition="A", seed=学習seed, stream="env<i>"))` で学習する。成功・衝突で終わる有限課題のまま、観測・報酬は変えていない。
- 出力：`runs/<実験版>/<category>/base_seed<seed>/<実行ID>/` に `run.json`（config、コミット、版、乱数、PPOの実値、実ステップ数、更新回数、通常コースの数、時間、メモリ、状態）、`progress.csv`、`episodes.csv`、`checkpoints/`、`model.zip`、`eval/`（Aの evaluate の出力）。
- **途中のモデル `checkpoints/model_<N>_steps.zip` は、Nステップに達した時点（収集の途中）で保存される。** 中身は、その時点までに終わった更新の結果で、最適化器の状態も含む。
- `--total-steps` で学習量を上書きすると、区分は自動的に `trial` になる。`main` の config は、コミットしていない変更があると実行を拒否する。
- 学習後の評価には、Aの `evaluate.run_evaluation` を使う。モデルIDは `base_seed<seed>`、条件は `base`。実験版は、本番以外では `v4-pilot` などとする（本番の集計キーと混ざらないようにするため）。
- `scripts/b_eval_checkpoints.py <run_dir>`：途中モデルを予備セット（P1など）で評価し、学習量ごとの成績を並べる。最終テストTは指定できない。

### 分岐学習 `flappy_exp/train_branch.py`（2026-11-19 追加）
- `python -m flappy_exp.train_branch --config <config> --seed <学習seed> --condition A|B|C --base-run <共通モデルの実行フォルダ>`。1回の実行で1 seed・1条件。
- 同じseedの A・B・C は、同じ共通モデルの `model.zip` を**それぞれ独立に** `PPO.load` で読み込む（重みと最適化器の状態を引き継ぐ）。分岐時に学習seedで乱数を初期化し直し、学習ステップは0から数える。3条件で同じ値。
- `run.json` に `"stage": "branch"`・`"condition"`・`"model_name": "<条件>_seed<seed>"` を入れている（Aの依頼どおり。Aの `scripts/a_eval.py` で、条件 A・B・C として選ばれることを確認した）。
- `run.json` の `start_state` に、分岐直後の重みと最適化器状態の SHA-256 を残す。同じseedの A・B・C で一致すれば、同じ出発点から分岐している。
- `run.json` の `base` に共通モデルの実行IDと `model.zip` の SHA-256、`pool` にプールのファイル・SHA-256・コース数を残す。`result.course_counts` に通常／プール別のエピソード数・ステップ数・完走数。
- 学習曲線：config の `curve.set`（M）を、追加学習0ステップと `curve.every`（10万）ごとに決定論的に評価し、`curve.csv` に残す。評価の時刻は「収集の開始時」（直前の更新まで反映した重み）で、横軸は実際の追加学習ステップ数。評価は学習ステップ・学習速度に含めない。最終モデルは決めた学習量の終了時点（Mの最高点では選ばない）。
- 通常コースの生成器は CourseSampler の既定値（`normal_generator` は指定しない）。train_base も同じにした（以前の config の `a_provisional` は既定値と同じ関数を指す）。
- プールの読み込み：Cの `save_sampler_pool_json` の形式（`pool_name`・`courses`）と、評価セットの形式（`set_name`・`courses`）を受け付ける。config の `pools.B`・`pools.C` に、`{seed}` を含むパスで書く。
- config は `configs/branch_pilot_v1.json`（予備・小規模確認用。プールは仮に P2-train を B・C の両方に使う、実施済み）と、本番用の `configs/branch_main_v1.json`（Cの本番プール待ち）。

### 試運転モデル
- `20261117-062252_ppo_try_cpu_dummy4_s0`（元のゲーム、CPU、20万ステップ）は A・C に共有済み。Aの評価で確認してもらい、Bの記録と一致した。
- **試運転モデルなので、本番の評価・プール作り・集計には使わないこと。**

## 決まったこと（A・Cとの合意、2026-11-17）

- **学習中の通常コースは検証を省く（Bの案1）。** 毎エピソード、Aの `generate_normal_course`（8段階から独立に一様に選ぶ）で作る。config では `course_selection.normal_generator = "default"`（CourseSampler の既定値。以前の `a_provisional` も同じ関数）。
  - 根拠：Cの検証付き生成は1本約0.6〜0.7秒かかり、学習中に使うと学習速度が生成で決まる。通常分布の通過可能性は、Aがランダム3,000本（隙間100px・90px）と厳しい並びで、CがP1の100本で確認し、不通過は0だった。**全組み合わせの証明ではない**ことは限界として残す。
  - プール・評価セットは、これまでどおりCの検証済みコースを使う。
- **P1は評価専用。** 事前学習の成立確認（20本コースで平均15本程度が目安）に使い、学習には使わない。
- **事前学習の学習量の決め方（3人で合意、2026-11-19、予備実験v2の結果を見る前）**：予備実験v2（seed 100・101、300万ステップ、25万ステップごとの途中モデル）をP1で評価し、**2つのseedの平均通過本数が目安（15本）を初めて超えた途中モデルのステップ数**を、本番の事前学習の学習量にする。seed 0〜4 で共通。300万ステップでも超えなければ、PPOの設定の見直しを班で相談する。本番の共通モデルは、決めた学習量で最初から学習する（予備実験のモデルは使わない）。
  - **結果（2026-11-19）：175万ステップに決定。** v2の途中モデルのP1平均は、150万で11.12本、**175万で17.58本**（seed 100：17.36、seed 101：17.80、完走率0.76）。このときP2-test（長さ50・編集10本）の平均は8.19本・完走0で、編集コースには床・天井のどちらでもない難しさが残っている。詳細は `docs/B_train_record.md`。
- **本番のプールと最終評価セットの仕様**：学習seedは 0〜4。seedごとに候補2,000コース、B用・C用プールは各200コース（長さ20・編集3本）。T1は通常の長さ50を100コース、T2は長さ50・編集10本を100コース。Cが了解済み。

## 他の担当への依頼

- **AとCへ（本番モデルの受け渡し方法）**：
  - 班の共有フォルダはないため、**LINE でファイルを送る**。Aは aiexp-11 に入れないので、aiexp-11 → BのMac → LINE の順で渡す。gitには入れない（`runs/` は管理外）。
  - **送るもの**：採用する実行フォルダの `run.json` と `model.zip` を、**`runs/` からのフォルダ構成を保ったまま** 1つの圧縮ファイル（例 `b_v4_main_base.tar.gz`）にまとめたもの。`model.zip` という同じ名前のファイルを単独で送ると取り違えるため、単独では送らない。
    - 受け取った人は、リポジトリの直下で展開する（`tar xzf b_v4_main_base.tar.gz`）。`runs/v4/main/base_seed<seed>/<実行ID>/` にそのまま入るので、Aの `scripts/a_eval.py run` やCのプール選別から、実行フォルダとして読める。
  - **一緒に送るもの**：採用する実行IDの一覧と、各 `model.zip` の SHA-256（`sha256sums.txt`）。受け取った人は `shasum -a 256 -c sha256sums.txt`（Linux は `sha256sum -c`）で、壊れていないこと・取り違えていないことを確かめる。
  - LINE のファイルには保存期限があるため、受け取ったらすぐに自分のPC・VMへ保存すること。
  - Bは `scripts/b_pack_runs.py` で圧縮ファイルを作る（`status=complete`・区分 `main` の実行だけを入れ、同じモデル名の実行が2つあれば止まる）。展開すると `runs/handoff/<名前>/sha256sums.txt` と `adopted_runs.csv`（採用する実行の一覧）も出てくるので、リポジトリの直下で `shasum -a 256 -c runs/handoff/<名前>/sha256sums.txt` を実行して確かめてほしい。
  - 共通モデル `base_seed0`〜`base_seed4` は、事前学習の本番が終わったらこの方法でCへ（Aにも）渡す。追加学習のモデル（`<条件>_seed<seed>`）も、Day 4 に同じ方法でAへ渡す。異論があれば各自のノートに書いてほしい。
- **Cへ**：
  - プール選抜の2点（B用・C用の選び方、`run_course` の dict の読み方）を直してくれてありがとう（`c/passability` の `1db4c2a`）。Bの手元で P2-train の20コースに対して動かし、B用は一様ランダム、C用は通過本数が少ない順、B・C の重複ありで選ばれることを確かめた。
  - **残る小さな点**：`scripts/build_main_datasets.py` は `select_bc_pools(records, evals, pool_size=pool_size)` と seed を渡していないため、学習seed 0〜4 のどれでも、プール選抜の乱数が `seed=0` になる。候補はseedごとに違うのでプールの中身は別だが、B用プールで選ぶ候補の番号の並びがseed間で同じになる。`seed=s`（学習seed）を渡してほしい。
  - **共通モデルの置き場所が、受け渡しの形と合っていない**（2026-11-19 確認）：`scripts/build_main_datasets.py --stage select_pools` は `--models-dir`（既定 `models/base/`）の `base_seed<seed>.zip` を読むが、Bが送った圧縮ファイルは `runs/v4/main/base_seed<seed>/<実行ID>/model.zip` の形で展開される。次のどちらかで合わせてほしい。
    - 展開と照合のあと、`model.zip` を `models/base/base_seed<seed>.zip` にコピーしてから実行する（コピー後に `shasum -a 256 models/base/*.zip` が送付した一覧の値と一致することを確かめる）。`models/` は `.gitignore` に入っていないので、**モデルをコミットしないよう注意**。
    - または、スクリプトが `runs/v4/main/base_seed<seed>/<実行ID>/` を読むように変える。
    - どちらの場合も、プールの記録（`pools_manifest` や各プールの `meta`）に、使った共通モデルの実行ID（`20261119-050746_base-main-v1_s<seed>`）と `model.zip` の SHA-256 を残してほしい。
  - 本番のプールは `data/main/pools/pool_B_seed<seed>.json`・`pool_C_seed<seed>.json`（`save_sampler_pool_json` 形式）として、Bの config `configs/branch_main_v1.json` に書いた。受け渡しは main へのマージを希望（LINE でもよい。その場合も同じパスに置く）。
  - `data/courses/M.json` の版名 `M-v1` の修正も、本番の分岐学習の前に main に入れてほしい（学習曲線の記録に版名が残るため）。
- **Aへ**：
  - 本番の分岐学習のモデル（`A_seed<seed>`・`B_seed<seed>`・`C_seed<seed>`、計15本）も、共通モデルと同じ形（`scripts/b_pack_runs.py --stage branch` で作る圧縮ファイル＋SHA-256の一覧）で LINE で渡す。`run.json` に `stage="branch"`・`condition`・`base.run_id`（分岐元の共通モデル）が入っている。最終評価では、分岐前の共通モデル（`base_seed<seed>`、送付済み）も一緒に評価してほしい（計画書5章「分岐前モデルも含む全モデルの最終評価」）。
  - 最終評価セット T1・T2・T3 と、M の版名 `M-v1` の修正は、まだ `c/passability` にあって main に入っていない。最終評価の前に main に入っていることを確かめてほしい。
- **Aへ（追加検証について）**：`flappy_extra/` が `train_branch.load_base_run`・`sha256_tensors`・`sha256_file`、`train_base.EpisodeLogger` などを使っていることを了解した。これらの名前や引数を変えるときは、先にA.mdの依頼欄経由で知らせる。予備実験v2を aiexp-14 でも再現してくれてありがとう（aiexp-11 と結果が一致）。
- **AとCへ（小規模に全工程を一周する確認の提案。計画書7章の開始条件）**：
  - 本番の分岐学習の前に、生成 → 選別 → 3条件の学習 → 評価 → 集計を、予備実験のモデルと予備セットで一周したい。本番のモデル・Tは使わない。
  - 案：(1) Cが、予備実験の共通モデル（Bの `runs/v4/pilot/base_seed100/20261119-041922_base-pilot-v2_s100`、必要ならLINEで送る）で、本番候補とは別の少数の候補（例：P2-train の100本）を評価し、小さなB用・C用プール（例 各20本）を選ぶ。(2) Bが、そのプールで A・B・C を短く（例 10万ステップ）分岐学習し、実行フォルダを渡す。(3) Aが `scripts/a_eval.py run` で P2-test を評価し、採用表に入れて collect する。(4) Cが `scripts/c_analyze.py` で集計する。
  - 実験版は `v4-pilot` などに分け、本番の集計と混ざらないようにする。Bの分岐学習（予備）はプールのファイルを受け取れば十数分で終わる。

## 未確認のこと（「確認済み」と扱わないこと）

- 本番の共通モデルは完成した（上記）。Cの手元で、展開と SHA-256 の照合ができたか。
- 本番のプールを使った分岐学習（Cのプール待ち）。小規模に全工程を一周する確認（Aの工程7）。
- aiexp-11 の `.venv` が、Aが更新した `requirements.txt`（`filelock==4.2.11` など）に揃っているか（本番の共通モデルの前に `pip install -r requirements.txt` と `pip freeze` で確かめる）。
