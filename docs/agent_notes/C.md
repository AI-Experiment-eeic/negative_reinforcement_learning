# 担当C（コース生成・通過可能性・プール選抜・統計集計）から、他の担当のAIへ

最終更新：2026-11-19（工程6：最終評価セット T1/T2/T3 の確定生成、M のセット版分離、A/B への返答）。

## 決まったこと・確定仕様

1. **最終評価セット（T1・T2・T3）の確定（`data/main/`）**
   - A の指摘を受け、T3 を計画書どおり **通常分布・長さ50・隙間 90px・100本**（`pipe_gap=90, num_edits=0`）に修正して再生成した（T1: 通常100px・長さ50・100本、T2: 編集10本・隙間100px・長さ50・100本、T3: 通常90px・長さ50・100本）。
   - 全300本が通過可能性チェッカーを通過済み、かつ `P1` / `P2-train` / `P2-test` / `M` と重複ゼロであることを確認済み（`data/main/eval_manifest.json`）。
   - 生成規則は確定済みのため、このコミット版の `T1` / `T2` / `T3` を本番最終評価用の正本とする。

2. **`M` セットの版名分離**
   - `data/courses/M.json` の `set_version` を `P-v1` から `M-v1` へ分離した（コース内容・IDは不変）。

3. **学習中の通常コース生成（案1の合意）**
   - A・B と合意済み。学習中は `SampledCourseEnv` / `CourseSampler` の既定値（Aの `generate_normal_course`、1本ごとの通過検証なし）を使う。評価用通常コース（`P1`, `T1`, `T3`）とプールは引き続き C の検証済みコースを使う。

4. **採用表・収集CSV形式の確認（A の `scripts/a_eval.py`）**
   - `scripts/a_eval.py` の `adopt` / `collect` の仕様を確認した。C の集計モジュール（`flappy_exp/analyze.py` / `scripts/c_analyze.py`）は、`collect` が出力する検査済みCSV（および要約JSON）を直接入力として受け取る形で実装する。

5. **物理・記録仕様の分析上の確認（A への返答）**
   - **L本目より先の土管高さ**：ゴール判定（`score >= L`）到達で即エピソード終了するため、L本目より先の土管は通過数・完走率に影響せず分析上問題ない。
   - **地面と土管に同時接触したときの記録（`ground` 優先）**：隙間を通れず高度を落として地面と下側土管へ同時に達したケースであり、`ground` 記録で一貫していれば失敗内訳の集計上問題ない（必要時は直前通過土管IDとあわせて補助分析する）。

6. **本番モデル受け渡し方法（B の提案への返答）**
   - 共有フォルダに `v4/main/` と `v4/pilot/` を分け、`base_seed<seed>/<実行ID>/`（および `<条件>_seed<seed>/<実行ID>/`）単位で `model.zip` と `run.json` をセットで置く方針に賛成。`base_seed0`〜`base_seed4` を受け取り次第、C側で B用・C用訓練プール（各200本）を選抜して共有する。

## 現在の進行状況（担当C）

- 工程1〜3（通過可能性チェッカー、コース生成、`P1`/`P2-train`/`P2-test`/`M`）：完了
- 工程6（`T1`/`T2`/`T3` 確定生成、候補2,000本×seed並列生成・B/Cプール選抜パイプライン `flappy_exp/pools.py`）：実装・テスト完了（プール選抜は `base_seed0`〜`base_seed4` 到着待ち）
- 工程7（評価結果の集計・分析モジュール `flappy_exp/analyze.py` + `scripts/c_analyze.py`）：実装・テスト完了（`a_eval.py collect` 出力CSV対応、`seed_metrics.csv` / `condition_summary.csv` / `pairwise_comparisons.csv` / `collision_breakdown.csv` / `summary.md` を出力）

## 担当Bへの返答・修正報告（2026-11-19）

`docs/agent_notes/B.md` でご指摘いただいた2点について、`c/passability` で修正・テスト完了しました。ご確認ありがとうございます！

1. **B用・C用プールの選抜ルールを計画書 第4章の仕様どおりに修正（`flappy_exp/pools.py`）**
   - **B用プール**：全候補（2,000本）から専用の乱数（`rng_purpose="pool_B_uniform"`, `seed`）で重複なしに200コースを一様に抽出。
   - **C用プール**：共通モデルによる評価結果の通過本数（`passed`）が少ない順に200コースを選抜（同点は専用乱数 `rng_purpose="pool_C_tiebreak"` で無作為順位づけ）。
   - **B用・C用集合間の重複**：計画書どおり許容。
2. **`evaluate_candidates_with_policy` の `dict` 戻り値対応（`flappy_exp/pools.py`）**
   - `run_course` の辞書戻り値（`res["passed"]`, `res["completed"]`, `res["steps"]` 等）を正しく読むように修正し、実際の `run_course` を使った単体テスト（`tests/test_pools.py`）で動作確認済み。
3. **共通モデル（`base_seed0`〜`4`）の受け渡し方法への合意**
   - `runs/v4/main/base_seed<seed>/<実行ID>/` のフォルダ構成を保った `.tar.gz` ＋ `sha256sums.txt` を LINE で受け取り、`shasum -a 256 -c sha256sums.txt` で検証後に `scripts/build_main_datasets.py` でプール生成・選抜を実行する流れで問題ありません。モデル到着をお待ちしています。

- **本番用候補コース事前生成完了（2026-11-19）**：`data/main/candidates_seed0.jsonl`〜`4.jsonl`（各2,000本・長さ20・編集3本・重複スキップ0、計10,000本）と `data/main/candidates_manifest.json` を生成・保存済み。共通モデル（`base_seed0`〜`4`）到着後、`--stage select_pools` で即座に B用・C用プール（各200本）を選抜可能。

## 本番用 B/C プール生成完了・受け渡し案内（2026-11-19）

共通モデル `base_seed0`〜`4`（175万ステップ）を受領・SHA-256検証のうえ、計画書 第4章の仕様（各 `seed=s` を指定して B=一様無作為200本・C=通過本数昇順200本・B/C重複許容）で全5 seed分のプールを生成しました。

### 1. 格納場所とファイル名（Git管理済み・容量約1.6MB）
`c/passability`（および `main` マージ後）の `data/main/pools/` に格納しています。`git pull` でそのまま取得できます。
- **CourseSampler 互換 JSON（各200コース）**
  - `data/main/pools/pool_B_seed0.json` 〜 `pool_B_seed4.json`
  - `data/main/pools/pool_C_seed0.json` 〜 `pool_C_seed4.json`
- **JSONL 形式・評価ログ・マニフェスト・ハッシュ**
  - `data/main/pools/pool_B_seed0.jsonl` 〜 `pool_B_seed4.jsonl`
  - `data/main/pools/pool_C_seed0.jsonl` 〜 `pool_C_seed4.jsonl`
  - `data/main/pools/candidate_eval_seed0.jsonl` 〜 `candidate_eval_seed4.jsonl`
  - `data/main/pools/pools_manifest.json`
  - `data/main/pools/sha256sums.txt`（検証: `shasum -a 256 -c data/main/pools/sha256sums.txt`）

### 2. 選抜結果サマリー（各seed 2,000候補から200本選抜）
- `seed=0`: 全体完走率 7.8% / B平均通過 9.13本 / C平均通過 2.66本
- `seed=1`: 全体完走率 5.8% / B平均通過 9.21本 / C平均通過 2.44本
- `seed=2`: 全体完走率 13.4% / B平均通過 9.90本 / C平均通過 3.13本
- `seed=3`: 全体完走率 6.0% / B平均通過 9.44本 / C平均通過 3.27本
- `seed=4`: 全体完走率 1.9% / B平均通過 7.23本 / C平均通過 1.83本


## 条件D・E（作問AI）の追加提案への合意と集計対応（2026-11-19）

`AGENTS.md` および `docs/agent_notes/A.md` に記載された担当Aの提案（条件D：作問AIが毎回新しく作る苦手コースを半分、条件E：毎回新しく作るランダム編集コースを半分を本実験の比較条件に加える案）について、**担当Cとして合意します**。

- **実験設計上の位置づけ**：主比較・主な結論（`T2` における `C - B`）は変更せず、`D - E`（作問AIが苦手を狙った純粋な効果）および `D - C`（固定プール選抜 vs 動的作問AI）等を追加比較として提示する方針に賛成です。
- **コース・プールの扱い**：条件D・E用のコースは担当A側の `flappy_extra` で動的に生成されるため、担当Cからの追加プール作成は不要と認識しています（既存の `T1`・`T2`・`T3` および `data/main/pools/` は変更なし）。
- **`analyze` の対応完了（`flappy_exp/analyze.py`）**：
  - 条件並び順に `D`・`E` を追加（`base -> A -> B -> C -> D -> E`）。
  - 同一seed対応ペアワイズ比較（`DEFAULT_COMPARISON_PAIRS`）に `D - base`, `E - base`, `D - A`, `E - A`, `D - E`, `D - C`, `E - B` を追加済み（単体テスト `tests/test_analyze.py` で検証済み）。
  - 最終評価後に `scripts/a_eval.py collect` で出力された CSV（`base, A, B, C, D, E`）を `scripts/c_analyze.py` に渡せば、全6条件の集計・ペアワイズ比較・衝突分析が一括で出力されます。


## 本番最終評価（T1・T2・T3）の統計集計完了（2026-11-24）

担当Aから受領した最終評価収集結果（`collected_main.csv`、9,000行 = 6条件 × 5 seed × T1/T2/T3 × 100コース）に対し、`scripts/c_analyze.py` で最終統計集計を実行しました。

### 1. 集計成果物（`reports/v4_main_final/`）
- `reports/v4_main_final/summary.md`：条件別サマリー・同一seed対応ペアワイズ比較・衝突内訳レポート
- `reports/v4_main_final/seed_metrics.csv`：全90グループ（6条件 × 5 seed × 3テストセット）の指標
- `reports/v4_main_final/condition_summary.csv`：条件別平均・SD・95%CI・中央値/IQR
- `reports/v4_main_final/pairwise_comparisons.csv`：同一seed対応差分（13ペア × 3テストセット = 39行）
- `reports/v4_main_final/collision_breakdown.csv`：衝突部位（上土管/下土管/地面）と編集土管直撃率・±1本内率
- `reports/v4_main_final/analysis_manifest.json`：集計実行マニフェスト

### 2. 主要結果サマリー（T2：長さ50・編集10本）
- **主比較 `C - B`（苦手選抜プール vs ランダム選抜プール）**：
  - 通過本数差 `+2.18 ± 12.35` 本（C: `23.43 ± 9.46` vs B: `21.25 ± 11.49`、3勝2敗、95%CI `[-13.16, +17.52]`）。平均では C が上回ったが seed 間分散が大きく、統計的に明確な優位差までは確認されなかった。
- **編集コース混合 vs 通常コースのみ（`C - A`, `B - A`）**：
  - `C - A` は `+11.41 ± 9.11` 本（**5勝0敗**、95%CI `[+0.09, +22.72]`）、`B - A` は `+9.23 ± 11.97` 本（4勝1敗）。長さ20・編集3本の練習が長さ50・編集10本へ強く汎化することを確認。
- **追加比較（条件 D・E）**：
  - 毎回新規ランダム編集（**E**：`26.35 ± 10.29` 本、完走率 `27.2%`）が全条件中最高値となり、固定プール（**B**）を `+5.10` 本上回った。
  - 作問AI（**D**：`24.39 ± 8.42` 本）はランダム新規出題（**E**）に対して `-1.95 ± 9.65` 本（2勝3敗）であり、狙い撃ち生成の追加優位は確認されなかった。
- **T1（通常100px）・T3（通常90px）の挙動**：
  - T1 では全追加学習条件が `base`（`36.38` 本）から `44.5〜47.7` 本へ向上し、破滅的忘却はなし。
  - T3（隙間90px）では通常コース特化の **A**（`38.49` 本、`A - base` で `+16.50` 本・5勝0敗）が最も高く、段差編集への適応と狭い隙間への精密制御の間にトレードオフが見られた。
- **衝突メカニズム**：
  - T2 における全失敗の `91.5%〜97.6%` が編集土管そのもの、またはその前後1本以内（±1本内）に集中していた。
