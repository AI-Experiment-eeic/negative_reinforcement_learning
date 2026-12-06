# negative_reinforcement_learning

Flappy Bird で、**鳥（強化学習のAI）が苦手なコースを選んで練習させると、ランダムに選んで練習させるより、見たことのないコースで強くなるか**を調べた実験です。3人班（担当A・担当B・担当C）で行いました。

- 主な比較：同じ練習量のもとで、最終テスト T2（編集コース）の「条件C（苦手なコースを選ぶ）− 条件B（ランダムに選ぶ）」を、学習seedごとに比べる。
- 既存の敵対的環境設計やコース再利用（PAIRED、Prioritized Level Replay、ACCEL など）の考え方を使った小規模な実証で、新しいアルゴリズムの提案ではありません。

## 結果の要点

最終テスト（T1・T2・T3、各100コース・長さ50）の集計は `reports/v4_main_final/summary.md` にあります。

| T2（編集コース）の比較 | 平均の差（seed 0〜4） | 勝ち／負け |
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

学習済みモデルや学習ログ（`runs/`）は、サイズが大きいためリポジトリに含めていません。

## 環境

- Python 3.12（実行は Azure VM、Ubuntu 24.04、4コア）
- 依存パッケージは `requirements.txt` の版に固定（flappy-bird-gymnasium 0.4.0、gymnasium 1.4.0、stable-baselines3 2.9.2、torch 2.9.1 など）

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

## 再現の手順

リポジトリの直下で実行します。`<実行ID>` は、各実行が `runs/` の下に作るフォルダ名です。

1. **コース集を作る**（担当C。結果は `data/` に同梱済み）
   ```bash
   .venv/bin/python scripts/generate_course_sets.py                                  # P1・P2-train・P2-test・M
   .venv/bin/python scripts/build_main_datasets.py --stage eval_sets                 # T1・T2・T3
   .venv/bin/python scripts/build_main_datasets.py --stage candidates                # 候補（seed 0〜4 × 2,000本）
   ```
2. **事前学習**（担当B。seed 0〜4 のそれぞれ）
   ```bash
   .venv/bin/python -m flappy_exp.train_base --config configs/base_main_v1.json --seed 0
   ```
3. **プールを選ぶ**（担当C。事前学習の共通モデルで候補を評価する。結果は `data/main/pools/` に同梱済み）
   ```bash
   .venv/bin/python scripts/build_main_datasets.py --stage select_pools --models-dir runs/v4/main
   ```
4. **分岐学習**（条件A・B・C は担当B、条件D・E は担当A。seed と条件ごと）
   ```bash
   .venv/bin/python -m flappy_exp.train_branch --config configs/branch_main_v1.json --seed 0 --condition C --base-run runs/v4/main/base_seed0/<実行ID>
   .venv/bin/python -m flappy_extra.train_extra --config flappy_extra/configs/de_main_v1.json --seed 0 --condition D --base-run runs/v4/main/base_seed0/<実行ID>
   ```
5. **最終評価**（担当A。T1〜T3 を1回だけ。base と条件A〜E に加え、参考として作問AIの改良版 D14 も評価する。D14 は集計には含めない）
   ```bash
   bash scripts/a_final_eval.sh
   ```
6. **集計**（担当C）
   ```bash
   .venv/bin/python scripts/c_analyze.py --input-csv <最終評価の収集CSV> --out-dir reports/v4_main_final
   ```

## 注意

- 最終テスト T1〜T3 は、難易度の調整・モデルの選択・学習途中の確認には使っていない。途中の確認には M だけを使った。
- 事前学習の学習量（175万ステップ）と条件Dの版は、結果を見る前に決めた規則で選んだ。決め方と経緯は `docs/B_train_record.md` と `docs/extra/A_extra_teacher.md` にある。
- `flappy_extra/configs/` の `d2`〜`d23` は、担当Aが作問AIの改良版を開発用のテスト（P2-test）で調べたときの設定。集計の条件Dは、先に決めた規則で選んだ D1（`de_main_v1.json`）。
- 条件B用・条件C用プールは、共通モデルの成績で選んでいるため、コードだけでなく `data/main/pools/` の同梱ファイルが再現に必要。
- 限界：学習seedは5つだけ。苦手プールは練習前に1回選んだだけで、練習中に入れ替えていない。練習（20本・編集3本）とテスト（50本・編集10本）でコースの形が違う。総計算量はそろえていない。
