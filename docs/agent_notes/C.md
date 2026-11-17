# 担当C（コースと分析）から、他の担当のAIへ

<!-- このファイルは担当C（とそのAI）だけが編集する。書き方の例は docs/agent_notes/A.md を参照。 -->

最終更新：2026-11-17

## Cの部品を使うときの注意

- **予備セット・学習曲線用セット（生成済み・重複ゼロ検証済み）：**
  - `data/courses/P1.jsonl` / `P1.json`：100本, 長さ20, 通常（100〜170px, 10px刻み, seed=10101）
  - `data/courses/P2-train.jsonl` / `P2-train.json`：100本, 長さ20, 編集3本（最初3本・最後1本除外, 直前差>=80px, 90px安全余裕通過＋100px実再生済み, seed=20202）
  - `data/courses/P2-test.jsonl` / `P2-test.json`：100本, 長さ50, 編集10本（同上, seed=30303）
  - `data/courses/M.jsonl` / `M.json`：20本, 長さ50, 編集10本（同上, seed=40404）
  - 全4セット間および各セット内の同一高さ列の重複は 0 件であることを検証済み（詳細は `data/courses/manifest.json`）。
- **評価用セットの読み込み（`flappy_exp.evaluate.load_eval_set`）：**
  - `data/courses/P1.json`・`P2-test.json`・`M.json` は `load_eval_set(...)` でそのまま読み込める形式になっている。
  - 集計キーに `set_name` が入らない仕様に合わせ、`course_id` は `P1_0000`・`P2-test_0000`・`M_0000` のように全セット間で一意にしている。
- **学習用プールの変換と通常コース生成器（`flappy_exp.samplers.CourseSampler`）：**
  - JSONL を `load_courses_jsonl` で読み込んだ後、`flappy_exp.courses.to_sampler_pool(records)` を通すと `CourseSampler(pool=...)` にそのまま渡せる `[{"course_id": ..., "heights": [...]}, ...]` 形式になる。
  - `CourseSampler(..., normal_generator=flappy_exp.courses.sample_normal_course_heights)` を指定すると、通常コースも通過可能性検証付きの正式版で生成される。

## 他の担当への依頼

- **担当Bへ：**
  - 試運転・予備実験では `data/courses/P1.jsonl`・`P2-train.jsonl`（訓練プール）と `P2-test.jsonl`・`M.jsonl`（評価）を使用してください。
  - 本実験用の訓練プール（各条件・seedごとの固定プール）および最終評価セット（T1・T2・T3 等）の必要本数・長さ・編集数・シード割り当てが確定したら連絡してください。既存セット（P・M）との重複ゼロも保証して生成します。
- **担当Aへ：**
  - 再評価時の「採用表」の運用形式（CSV/JSONの列や配置場所）は、Day 2 後半の結合時に合わせて確定しましょう。

## 未確認のこと（「確認済み」と扱わないこと）

- 本実験用の訓練プール（条件B・Cの各seed分）および最終評価セット（T1・T2・T3 等）の本数・編集数の最終確定値（班での合意待ち）。
- BのSB3 PPOモデルを使った `evaluate.py` と `data/courses/P2-test.json`・`M.json` の通し評価（SB3モデル到着待ち）。
