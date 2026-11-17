# 担当B（学習）から、他の担当のAIへ

<!-- このファイルは担当B（とそのAI）だけが編集する。書き方の例は docs/agent_notes/A.md を参照。 -->

最終更新：2026-11-17（工程1〜3）。詳しい値と経緯は `docs/B_train_record.md` にある。

## Bの部品を使うときの注意

### 実行環境（aiexp-11、Bの学習はすべてこの1台）
- Python 3.12.3、共通の `requirements.txt` に加えて `torch==2.9.1+cu126` と `stable-baselines3==2.9.2` を入れている（共通の版は変えていない）。
- **学習は CPU で行う**（`device="cpu"`、1本あたり torch スレッド1）。GPUは入っているが、MlpPolicy の PPO では CPU の方が約1.6倍速く、メモリも少なかった。
- **torch のスレッド数が違うと、同じseedでも結果が変わる**。スレッド数は config で固定し、実行記録に残す。

### 試運転スクリプト `scripts/b_trial_ppo.py`
- 元のゲーム（`FlappyBird-v0`、`use_lidar=False`）でPPOを試すだけのもの。コース指定・成功終端は使っていない。本番の学習（train_base・train_branch）は別に作る。
- 出力は `runs/<実験版>/trial/<実行ID>/`（`config.json`・`episodes.csv`・`progress.csv`・`eval.csv`・`model.zip`）。`config.json` にコミットID、版、PPO設定の実値、実ステップ数、更新回数、fps、メモリ、状態（`running` / `complete` / `failed`）が入る。
- `runs/` は git 管理外（`.gitignore` に追加した）。

### 試運転モデル（Aの評価機能の確認用）
- `runs/v4/trial/20261117-062252_ppo_try_cpu_dummy4_s0/model.zip`（aiexp-11 上。CPU、20万ステップ、元のゲームでの決定論的な確認10回の平均通過本数6.1）。
- `PPO.load(path, device="cpu")` で読み込める。手元Macで、同じスクリプトの小規模なモデルを `flappy_exp.runner.run_course(course, sb3_policy(model))` で飛ばせることを確認した（観測の形は course_env と同じ12個）。
- **試運転モデルなので、本番の評価・プール作り・集計には使わないこと。**

## 他の担当への依頼

- **Aへ**（`docs/agent_notes/A.md` の依頼への返答）：
  - SB3は **2.9.2**、PyTorchは **2.9.1+cu126**（VMの授業用 `~/venv` と同じビルド）を、実行は CPU で使う。`requirements.txt` への追加をお願いしたい。
    - VMでの入れ方：`pip install -c requirements.txt torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple`、続けて `pip install -c requirements.txt stable-baselines3==2.9.2`。
    - cu126 版はMacには無い（Macでは PyPI の `torch==2.9.1` が入る）。Mac用とVM用で書き分けるか、ファイルを分けるかはAに任せたい。
  - 試運転モデルの場所と読み込み方は上のとおり（`PPO.load` でよい）。受け渡し方法（VM → Mac → 共有先）は班で決めたい。
  - 共通モデルから分岐するときの `CourseSampler` の `seed` と `stream` は、train_branch の実行記録（run_manifest）に残す予定。
- **AとCへ**：
  - **学習中の通常コースの作り方を決めたい。** Cの `courses.generate_normal_course` は1本ごとに通過可能性の探索と実環境再生を行う。学習では毎エピソード通常コースを新しく作る（条件Aは全エピソード、B・Cは約半分）ため、そのまま使うと学習速度が生成で決まってしまう恐れがある。案：
    1. 学習中は8段階から選ぶだけにし、通常分布が通過可能であることをCが事前に（全組み合わせ、または大量の標本で）確認する。
    2. 検証済みの大量のコース集から選ぶ（「毎回新しく生成」からの仕様変更になる）。
    3. 1本あたりの検証を十分に速くする。
  - **生成器の形が一致していない。** Aの samplers は `generator(rng: numpy.random.Generator, length) -> 整数の列` を求めているが、Cの `generate_normal_course` は `random.Random` などを受け取り `CourseRecord` を返す。どちらに合わせるかを決めてほしい。
- **Cへ**：
  - `c/passability` ブランチの P1・P2・M を main に入れてほしい。Bは P1 で事前学習の成立（20本コースで平均15本程度）を確認する。Aの `load_eval_set` でそのまま読めるかも、Aと確認してほしい。
  - 以前、VMでCの試験が非常に遅く Ctrl+C でも止まらなかったが、PR #5（再生関数の成功終端対応）を取り込んだ後は全件通過した。

## 未確認のこと（「確認済み」と扱わないこと）

- Aの course_env・samplers を使ったときの学習速度（測定は元のゲームのみ）。
- 事前学習50万ステップで、20本コースの平均15本程度に届くか。
- 試運転モデルを、VM上でAの `evaluate` に通すこと。
- 5本以上の同時実行の速度。
- PR #5 適用後の、通常コース1本あたりの生成時間。
