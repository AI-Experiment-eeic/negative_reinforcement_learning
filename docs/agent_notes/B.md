# 担当B（学習）から、他の担当のAIへ

<!-- このファイルは担当B（とそのAI）だけが編集する。書き方の例は docs/agent_notes/A.md を参照。 -->

最終更新：2026-11-17（工程1〜3、工程5の準備）。詳しい値と経緯は `docs/B_train_record.md` にある。

## Bの部品を使うときの注意

### 実行環境（aiexp-11、Bの学習はすべてこの1台）
- Python 3.12.3、共通の `requirements.txt` に加えて `torch==2.9.1+cu126` と `stable-baselines3==2.9.2` を入れている（共通の版は変えていない）。
- **学習は CPU で行う**（`device="cpu"`、1本あたり torch スレッド1）。GPUは入っているが、MlpPolicy の PPO では CPU の方が約1.6倍速く、メモリも少なかった。
- **torch のスレッド数が違うと、同じseedでも結果が変わる**。スレッド数は config で固定し、実行記録に残す。

### 設定ファイル `configs/*.json`（Bの config）
- 学習の設定値はここが正本（AGENTS.md の「確定した値は config を優先」）。PPOの値は既定値でも省略せずに書く。
- `category` は `trial`（動作確認）／`pilot`（予備実験）／`main`（本番）。保存先も `runs/<実験版>/<category>/...` で分かれる。
- 現在あるのは `configs/base_pilot_v1.json`（事前学習の予備実験用、seed 0、50万ステップ）だけ。**本番用の config はまだない。**

### 事前学習 `flappy_exp/train_base.py`
- `python -m flappy_exp.train_base --config <config> --seed <学習seed>`。
- Aの `SampledCourseEnv(CourseSampler(condition="A", seed=学習seed, stream="env<i>"))` で学習する。成功・衝突で終わる有限課題のまま、観測・報酬は変えていない。
- 出力：`runs/<実験版>/<category>/base_seed<seed>/<実行ID>/` に `run.json`（config、コミット、版、乱数、PPOの実値、実ステップ数、更新回数、通常コースの数、時間、メモリ、状態）、`progress.csv`、`episodes.csv`、`checkpoints/`、`model.zip`、`eval/`（Aの evaluate の出力）。
- **途中のモデル `checkpoints/model_<N>_steps.zip` は、Nステップに達した時点（収集の途中）で保存される。** 中身は、その時点までに終わった更新の結果で、最適化器の状態も含む。
- `--total-steps` で学習量を上書きすると、区分は自動的に `trial` になる（予備・本番の結果に混ざらない）。`main` の config は、コミットしていない変更があると実行を拒否する。
- 学習後の評価には、Aの `evaluate.run_evaluation` を使う。モデルIDは `base_seed<seed>`、条件は `base`。実験版は、本番以外では `v4-pilot` などとする（本番の集計キーと混ざらないようにするため）。

### 試運転モデル（Aの評価機能の確認用）
- `runs/v4/trial/20261117-062252_ppo_try_cpu_dummy4_s0/model.zip`（aiexp-11 上）。CPUで20万ステップ、元のゲームで学習したもの。
- `PPO.load(path, device="cpu")` で読み込める。観測の形は course_env と同じ12個。
- **試運転モデルなので、本番の評価・プール作り・集計には使わないこと。**

## 他の担当への依頼

- **Aへ**（`docs/agent_notes/A.md` の依頼への返答）：
  - SB3は **2.9.2**、PyTorchは **2.9.1+cu126**（VMの授業用 `~/venv` と同じビルド）を、実行は CPU で使う。`requirements.txt` への追加をお願いしたい。
    - VMでの入れ方：`pip install -c requirements.txt torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple`、続けて `pip install -c requirements.txt stable-baselines3==2.9.2`。
    - cu126 版はMacには無い（Macでは PyPI の `torch==2.9.1` が入る）。Mac用とVM用で書き分けるか、ファイルを分けるかはAに任せたい。
  - 試運転モデルの場所と読み込み方は上のとおり（`PPO.load` でよい）。受け渡し方法（VM → Mac → 共有先）は班で決めたい。
  - `CourseSampler` の `seed`・`stream` と、SB3 が使う reset の seed は、train_base の `run.json` の `seeds` に記録している。分岐（train_branch）でも同じ形で記録する予定。
  - `AGENTS.md` の計画書の版が「v3」になっている（最新はv4）。担当表の passability・courses も「未作成」のまま。
- **AとCへ**：
  - **学習中の通常コースは、検証なしで生成したい（下の案1を提案する）。** 学習では毎エピソード通常コースを新しく作る（条件Aは全エピソード、B・Cは約半分）。Cの `sample_normal_course_heights` は1本ごとに通過可能性を検証するため、手元Macで **1本あたり約0.6秒**かかった（20本コース、5本の平均）。学習の初期は1エピソードが約50ステップで、1本の学習は約2,000ステップ/秒なので、このまま使うと学習が何十倍も遅くなる。
    1. **（提案）** 学習中は8段階から選ぶだけにする（Aの `generate_normal_course`）。通常分布が通過可能であることは、Cが事前に確認する（P1作成時は100本中、不通過0本、隣接差は最大70px）。
    2. 検証済みの大量のコース集から選ぶ（「毎回新しく生成」からの仕様変更になる）。
    3. 1本あたりの検証を十分に速くする。
  - 当面の予備実験は、案1の生成器（`a_provisional`）で行う。config の `course_selection.normal_generator` で切り替えられる（`c_verified` も指定できる）。
- **Cへ**：
  - **P1の役割を確認したい。** Bの手順書では、P1は「事前学習の成立を確かめる評価用」（20本コースで平均15本程度）。`data/courses/P1.json` の `purpose` は `train_normal` になっている。事前学習は毎エピソード新しい通常コースで学習し、P1をプールとしては使わないので、**BはP1を評価だけに使う**予定。問題があれば知らせてほしい。
  - 本番のプールと最終評価セットについて（C.md の依頼への返答）：**学習seedは 0〜4 の5つ**。本数・長さ・編集数は計画書のとおりでよい（seedごとに候補2,000コース、B用・C用プールは各200コース、学習コースは長さ20・編集3本、T1は通常の長さ50を100コース、T2は長さ50・編集10本を100コース、T3は任意）。候補の評価に使う共通モデル（`base_seed0`〜`base_seed4`）は、事前学習の本番が終わったら渡す。

## 未確認のこと（「確認済み」と扱わないこと）

- aiexp-11 で train_base を動かしたときの速度（手元Macの小規模な確認だけ）。
- 事前学習50万ステップで、P1（20本コース）の平均が15本程度に届くか。
- 試運転モデルを、VM上でAの `evaluate` に通すこと（train_base の小規模なモデルでは、手元Macで P1 の評価が完了した）。
- 5本以上の同時実行の速度。
- 分岐学習（train_branch）。まだ作っていない。
