# negative_reinforcement_learning

Flappy Bird で、**鳥（強化学習のAI）が苦手なコースを選んで練習させると、ランダムに選んで練習させるより、見たことのないコースで強くなるか**を調べた実験です。3人班（担当A・担当B・担当C）で行いました。

- 主な比較：同じ練習量のもとで、最終テスト T2（編集コース）の「条件C（苦手なコースを選ぶ）− 条件B（ランダムに選ぶ）」を、学習seedごとに比べる。
- 既存の敵対的環境設計やコース再利用（PAIRED、Prioritized Level Replay、ACCEL など）の考え方を使った小規模な実証で、新しいアルゴリズムの提案ではありません。

## まず見るところ

| 見たいもの | 場所 |
|---|---|
| 結果（条件ごとの平均、seedごとの比較、衝突の内訳） | `reports/v4_main_final/summary.md` |
| 主なコード | `flappy_exp/course_env.py`（コースを指定できる環境）、`flappy_exp/pools.py`（苦手プールの選抜）、`flappy_exp/train_base.py`（事前学習）、`flappy_exp/train_branch.py`（条件A・B・Cの学習）、`flappy_extra/train_extra.py`（条件D・Eの学習） |
| 学習の設定値 | `configs/base_main_v1.json`（事前学習）、`configs/branch_main_v1.json`（分岐学習） |
| 決めたことと経緯 | `docs/`（各担当の作業記録と受け渡し資料） |
| すぐできる動作確認 | 下の「環境」の手順で試験（`pytest`）を回す（数分） |

学習済みのモデルと学習ログ（`runs/`）は、サイズが大きいためリポジトリに含めていません。結果をすべてやり直す場合は、下の「再現の手順」で学習から行います（4コアのCPUで数時間）。

## 結果の要点

最終テスト（T1・T2・T3、各100コース・長さ50）の集計は `reports/v4_main_final/summary.md` にあります。

| T2（編集コース）の比較 | 平均の差（50本中の通過本数、seed 0〜4 の平均） | 勝ち／負け |
|---|---|---|
| 条件C − 条件B（主な比較） | +2.18 本（SD 12.35） | 3勝2敗 |
| 条件C − 条件A | +11.41 本 | 5勝0敗 |
| 条件B − 条件A | +9.23 本 | 4勝1敗 |
| 条件D − 条件E（追加の比較） | −1.95 本 | 2勝3敗 |

- 今回の条件では、苦手を狙った選択による追加効果（条件C − 条件B）は確認できなかった。
- 編集コースを練習に混ぜること自体には、編集コースに強くなる効果が示唆された。
- 学習seedは5つだけなので、いずれも断定はしない。

## 実験の流れ

```
事前学習（通常コースだけ、175万ステップ）→ 共通モデル base_seed0〜4（5羽）
   │ 同じ鳥から独立に枝分かれ（各100万ステップ。どの鳥も条件は1つだけ）
   ├─ 条件A：通常コースだけ
   ├─ 条件B：50%で固定プール200本（候補2,000本からランダム）、50%で通常コース
   ├─ 条件C：50%で固定プール200本（その鳥の通過本数が少ない順）、50%で通常コース
   ├─ 条件D：50%で作問AIが毎回新しく作るコース、50%で通常コース（追加の比較）
   └─ 条件E：50%で毎回新しく作るランダムな編集コース、50%で通常コース（追加の比較）
   ▼
最終テスト T1（通常）・T2（編集）・T3（隙間90pxの通常）を、全モデルで1回だけ評価 → 集計
```

- コースは、各土管の「隙間の上端のy座標」（px、整数）を並べた列で表す。
- 通常コースは、隙間の高さを100〜170pxの8段階から選ぶ。編集コースは、一部の土管を50〜250pxに動かして、隣との差が80px以上の急な段差を作る。編集コースは、隙間を90pxに狭めても通れることをチェッカーで確かめてから使う。
- 観測は flappy-bird-gymnasium 0.4.0 の12個の数値（`use_lidar=False`）のまま。コースの種類や残り本数は鳥に見せない。
- 学習法は PPO（Stable-Baselines3、小さな全結合ネット）。学習・評価は CPU、PyTorch のスレッド数は1。同じ設定・同じseedなら同じ結果になる。

## フォルダの構成

| 場所 | 中身 | 担当 |
|---|---|---|
| `flappy_exp/course_env.py` | コースを指定できる環境（成功・衝突による終了、衝突した土管の記録） | A |
| `flappy_exp/runner.py` | 1コースを飛ばす・操作列を再生する | A |
| `flappy_exp/samplers.py` | 練習中のコースの選び方（通常コースの生成、プールとの混合） | A |
| `flappy_exp/evaluate.py`、`eval_tools.py`、`adoption.py`、`video.py` | 共通の評価、採用表、比較動画 | A |
| `flappy_exp/passability.py` | 通過可能性のチェッカー | C |
| `flappy_exp/courses.py`、`pools.py` | コースの生成、条件B用・条件C用プールの選抜 | C |
| `flappy_exp/analyze.py` | 評価結果の集計 | C |
| `flappy_exp/train_base.py` | 事前学習（共通モデル） | B |
| `flappy_exp/train_branch.py` | 共通モデルからの分岐学習（条件A・B・C） | B |
| `flappy_extra/` | 作問AIと、条件D・Eの分岐学習 | A |
| `configs/` | 学習の設定（事前学習・分岐学習の本番用と予備実験用） | B |
| `scripts/` | 実行用のスクリプト（ファイル名の先頭 `a_`・`b_`・`c_` が担当） | 各担当 |
| `data/courses/` | 予備セット P1・P2-train・P2-test と、学習の途中確認用セット M | C |
| `data/main/` | 最終テスト T1・T2・T3、本番の候補コース、条件B用・条件C用プール（`pools/`） | C |
| `reports/v4_main_final/` | 最終評価の集計結果 | C |
| `tests/` | 試験 | 各担当 |
| `docs/` | 各担当の作業記録と受け渡し資料 | 各担当 |
| `AGENTS.md`、`CLAUDE.md`、`docs/agent_notes/` | 班員がAI（コーディング支援）に作業を相談するときの共通の説明書きと、担当ごとの注意。実験の決まりごとの要約も兼ねる | 各担当 |

`scripts/a_demo_video.py`・`a_intro_video.py` は発表用の説明動画を作るもので、評価には使っていません。

## 環境

- Python 3.12。依存パッケージは `requirements.txt` の版に固定（flappy-bird-gymnasium 0.4.0、gymnasium 1.4.0、stable-baselines3 2.9.2、torch 2.9.1 など。Linux では CUDA 12.6 版、macOS では PyPI 版の torch が入る）
- 試験は macOS と Ubuntu の両方で通ることを確認した。学習と評価は Azure VM（Ubuntu 24.04、4コア）の **CPU** で行った（GPU は使っていない）
- 同じ結果を出すには、PyTorch のスレッド数を設定ファイルどおり1にそろえる（スレッド数が違うと、同じseedでも結果が変わる）

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

## 再現の手順

リポジトリの直下で実行します。区分 `main`（本番）の設定ファイルは、コミットしていない変更があると実行を拒否します。

`<実行ID>` は、各実行が `runs/` の下に作るフォルダ名です。たとえば事前学習の実行IDは `ls runs/v4/main/base_seed0/` で分かります。

1. **コース集を作る**（担当C。結果は `data/` に同梱済みなので、作り直さなくてもよい。P・Mの生成は約12分）
   ```bash
   .venv/bin/python scripts/generate_course_sets.py                                  # P1・P2-train・P2-test・M → data/courses/
   .venv/bin/python scripts/build_main_datasets.py --stage eval_sets                 # T1・T2・T3 → data/main/
   .venv/bin/python scripts/build_main_datasets.py --stage candidates                # 候補（seed 0〜4 × 2,000本）→ data/main/
   ```
2. **事前学習**（担当B。seed 0〜4 の5回。5本同時に動かして約20分）
   ```bash
   .venv/bin/python -m flappy_exp.train_base --config configs/base_main_v1.json --seed 0
   ```
   出力：`runs/v4/main/base_seed<seed>/<実行ID>/`（`model.zip`、`run.json` など）
3. **プールを選ぶ**（担当C。2の共通モデルで候補を評価する。結果は `data/main/pools/` に同梱済み）
   ```bash
   .venv/bin/python scripts/build_main_datasets.py --stage select_pools --models-dir runs/v4/main
   ```
   プールは共通モデルの成績で選ぶので、2をやり直さずに同梱のプールを使う場合は、この手順は不要。
4. **分岐学習**（どれも、同じseedの共通モデル `runs/v4/main/base_seed<seed>/<実行ID>` から始める）
   - 条件A・B・C（担当B）：seed 0〜4 × 条件A・B・C の15回。同じseedの3条件を同時に動かして、seedごとに約10分
     ```bash
     .venv/bin/python -m flappy_exp.train_branch --config configs/branch_main_v1.json --seed 0 --condition C --base-run runs/v4/main/base_seed0/<実行ID>
     ```
     出力：`runs/v4/main/<条件>_seed<seed>/<実行ID>/`
   - 条件D・E（担当A）：seed 0〜4 × 条件D・E の10回。出題するコースを作る時間が、1回あたり約22〜30分加わる
     ```bash
     .venv/bin/python -m flappy_extra.train_extra --config flappy_extra/configs/de_main_v1.json --seed 0 --condition D --base-run runs/v4/main/base_seed0/<実行ID>
     ```
   - 参考の版 D14（担当A）：seed 0〜4 の5回。5の最終評価のスクリプトは、D14 の学習結果もそろっていないと止まる
     ```bash
     .venv/bin/python -m flappy_extra.train_extra --config flappy_extra/configs/d14_main_v1.json --seed 0 --condition D14 --base-run runs/v4/main/base_seed0/<実行ID>
     ```
     条件D・E・D14 の出力：`runs/extra/v4/main/<条件>_seed<seed>/<実行ID>/`
5. **最終評価**（担当A。T1〜T3 を1回だけ。base と条件A〜E に加え、参考の D14 も評価する。D14 は集計には含めない）
   ```bash
   bash scripts/a_final_eval.sh
   ```
   出力：`results/final/collected_main.csv`（本番の6条件 × 5 seed × T1〜T3 × 100コース = 9,000行）と `results/final/collected_ref.csv`（D14）
6. **集計**（担当C）
   ```bash
   .venv/bin/python scripts/c_analyze.py --input-csv results/final/collected_main.csv --out-dir reports/v4_main_final
   ```

## 注意

- 最終テスト T1〜T3 は、難易度の調整・モデルの選択・学習途中の確認には使っていない。途中の確認には M だけを使った。
- 事前学習の学習量（175万ステップ）と条件Dの版は、結果を見る前に決めた規則で選んだ。決め方と経緯は `docs/B_train_record.md` と `docs/extra/A_extra_teacher.md` にある。
- `flappy_extra/configs/` の `d2`〜`d23` は、担当Aが作問AIの改良版を開発用のテスト（P2-test）で調べたときの設定。集計の条件Dは、先に決めた規則で選んだ D1（`de_main_v1.json`）。
- 条件B用・条件C用プールは、共通モデルの成績で選んでいるため、コードだけでなく `data/main/pools/` の同梱ファイルが再現に必要。
- 限界：学習seedは5つだけ。苦手プールは練習前に1回選んだだけで、練習中に入れ替えていない。練習（20本・編集3本）とテスト（50本・編集10本）でコースの形が違う。総計算量はそろえていない。
