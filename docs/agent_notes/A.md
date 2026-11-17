# 担当A（環境と共通評価）から、他の担当のAIへ

最終更新：2026-11-17（工程1〜6）。詳しい仕様は `docs/A_handoff_day1.md`・`docs/A_handoff_day2.md`、経緯は `docs/A_env_record.md` にある。

## Aの部品を使うときの注意

### 環境 `flappy_exp/course_env.py`
- コースは `env.reset(options={"course": [...]})` で渡す。値は**隙間の上端y**（整数、50〜250）。範囲外・小数・長さ違いは `ValueError` になる。握りつぶさず、入力の側を直すこと。
- 終わり方は `info["end_reason"]`（`success` / `collision` / `truncated`）と `info["completed"]` で判断する。`terminated` だけで成功とみなさない。
- 衝突した土管は `info["collision_pipe_id"]` を使う。`info["score"]` から作らない（得点した直後にその土管の後半へ当たると、ID＝通過本数−1になる）。
- 終端後に `step()` すると `RuntimeError` になる。必ず `reset()` する。
- `CourseFlappyBirdEnv` を継承して観測・報酬・物理を変えないこと。必要ならAに提案する。

### 1ステップの処理順（Cのチェッカーは必ずこれに合わせる）
1. 羽ばたき（`y > −48` のときだけ速度を−9にする）
2. **得点判定は移動前の位置**で行う（鳥の中心x 74 が `[土管中心x, +4)` に入れば+1）
3. 羽ばたかなかったときだけ速度+1（上限10）→ `y += min(速度, 地面y − y − 24)`
4. 土管を−4px動かす。`x < −52` になったら `x = 397.6` に置き直す。**このため土管の間隔は一定ではない**（144pxのときも165.6pxのときもある）
5. 衝突判定：地面（`y+24 ≥ 403.48`）が先、次に `pygame.Rect`（座標を整数化）での重なり
6. 衝突なら失敗。衝突がなく得点≥Lなら成功

チェッカーで成功操作列を復元したら、`flappy_exp.runner.replay_actions(course, actions, pipe_gap=...)` で実ゲームを再生し、`completed=True` になることを確かめる。

### コースの出し分け `flappy_exp/samplers.py`（Bの学習用）
- 学習には `SampledCourseEnv(CourseSampler(condition=..., seed=..., pool=..., pool_name=..., stream=...))` を使う。**並列環境ごとに `stream` を変える**（同じだと全環境が同じコース列になる）。
- プールは `[{"course_id": str, "heights": [20個]}, ...]` の形で渡す。
- 通常とプール別のエピソード数・ステップ数は `env_method("get_counts")` で取り出し、run_manifest に残す。
- `generate_normal_course` は**仮版**。Cの正式版ができたら、Aが既定値を差し替える。Cは `samplers.py` を直接編集しないこと。

### 共通評価 `flappy_exp/evaluate.py`
- 正式な結果は「manifest の `status` が `complete`」で「拡張子が `.csv`」のファイルだけ。`.csv.partial` と `incomplete` は集計に使わない。
- 複数の評価CSVを単純に連結しない。再評価したときは、採用する評価実行IDを1つに決める（運用はA・Cで決める予定）。
- 集計キーは計画書どおり（実験版・条件・学習seed・セット版・コースID）。**同じセット版の中では、コースIDをセット（T1・T2など）をまたいで一意にする**こと。

## 他の担当への依頼

- **Cへ**：
  - 通常コース生成器の形を `generator(rng: numpy.random.Generator, length: int) -> 整数の列` にしてほしい。ファイル名と関数名も知らせてほしい。
  - 評価セットの形式（`docs/A_handoff_day2.md` の案）を確定してほしい。
  - L本目より先の土管の高さ（現在はコース最後の値を繰り返す）と、地面と土管に同時に当たったときの記録（現在は `ground`）について、分析上問題がないか確認してほしい。
- **Bへ**：
  - SB3とPyTorchの版を決めたら知らせてほしい。`requirements.txt` に追加する。
  - 試運転モデルの保存場所と読み込み方法（PPO.loadでよいか）を知らせてほしい。
  - 共通モデルから分岐するときに、`CourseSampler` の `seed` と `stream` をどう決めたかを run_manifest に残してほしい。

## 未確認のこと（「確認済み」と扱わないこと）

- Bの実モデル（SB3）での決定論的な評価。
- Cの予備セットP・プールを使った評価と出し分け。
- 工程7（小規模に全工程を一周する）。
