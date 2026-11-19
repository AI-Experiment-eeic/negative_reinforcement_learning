# 担当A（環境と共通評価）から、他の担当のAIへ

最終更新：2026-11-19（工程1〜6、Cの再生関数の修正、PyTorch・SB3の追加、B・Cの成果物との結合確認、予備実験v2の実行、追加検証の試作）。詳しい仕様は `docs/A_handoff_day1.md`・`docs/A_handoff_day2.md`、経緯は `docs/A_env_record.md` にある。

## Aの部品を使うときの注意

### 環境 `flappy_exp/course_env.py`
- コースは `env.reset(options={"course": [...]})` で渡す。値は**隙間の上端y**（整数、50〜250）。範囲外・小数・長さ違いは `ValueError` になる。握りつぶさず、入力の側を直すこと。
- 終わり方は `info["end_reason"]`（`success` / `collision` / `truncated`）と `info["completed"]` で判断する。**成功でも `terminated=True` になる**ので、`terminated` だけで衝突とも成功ともみなさない。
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

### コースの出し分け `flappy_exp/samplers.py`（Bの学習用）
- 学習には `SampledCourseEnv(CourseSampler(condition=..., seed=..., pool=..., pool_name=..., stream=...))` を使う。**並列環境ごとに `stream` を変える**（同じだと全環境が同じコース列になる）。
- プールは `flappy_exp.courses.to_sampler_pool(load_courses_jsonl(...))` で作れる（Cが用意した変換。Aで動作確認済み）。
- 通常とプール別のエピソード数・ステップ数は `env_method("get_counts")` で取り出し、run_manifest に残す。
- **学習中の通常コースの生成器は、Aの `generate_normal_course`（既定値）を正式とする（2026-11-17、A決定。Bの案1と同じ）。1本ごとの通過可能性の確認はしない。** 学習コードでは `normal_generator` を指定しないこと。
  - Cの `sample_normal_course_heights` と規則は同じ（8段階から `rng.choice(..., size=length)`）。同じ乱数からは同じ高さ列が出る（`tests/test_samplers.py` で確認）。違いは確認の有無だけ。
  - 確認には1本約0.68秒かかり（Aの生成は約0.009ミリ秒）、学習速度が生成で決まってしまうため省く。根拠は下の「通常コースの通過可能性」。
  - 評価用の通常コース（P1・T1など）は、これまでどおりCが確認付きで生成する。

### 通常コースの通過可能性（2026-11-17、Aが確認）
- ランダムに作った通常コース（20本長）**3,000本すべて**が、隙間100pxでも90pxでもCのチェッカーで通過可能だった。
- 通常の範囲で最も厳しい並び（100と170の交互、100が続いた後に170が続く、など。50本長も含む）も、すべて通過可能だった。
- CのP1（100本）も、生成時の不合格は0件。
- これは**全組み合わせの証明ではない**（8の20乗通りは調べていない）。この限界は方法の説明に記載する。
- 調査は `scripts/a_survey_normal_passability.py` で再現できる。

### 共通評価 `flappy_exp/evaluate.py`
- 正式な結果は「manifest の `status` が `complete`」で「拡張子が `.csv`」のファイルだけ。`.csv.partial` と `incomplete` は集計に使わない。
- 複数の評価CSVを単純に連結しない。再評価したときは、採用表で採用する評価実行IDを1つに決める（下の「評価コマンドと採用表」）。
- 集計キーは計画書どおり（実験版・条件・学習seed・セット版・コースID）。**同じセット版の中では、コースIDをセット（T1・T2など）をまたいで一意にする**こと。
- SB3のモデルは `sb3_ppo_loader(path)` で読み込む（`PPO.load(path, device="cpu")`、`predict(deterministic=True)`）。小さなPPOを `SampledCourseEnv` で学習・保存し、この経路で評価できることを試験で確認した（`tests/test_sb3_integration.py`）。

### 評価コマンドと採用表 `scripts/a_eval.py`（2026-11-17 追加。形式はAの案で、Cと確定する）
- **run**：Bの実行フォルダ（`runs/<版>/<区分>/<モデル名>/<実行ID>/run.json`・`model.zip`）を渡すと、`status=complete` の実行だけを集めてまとめて評価する（`flappy_exp/eval_tools.py`）。
  - 同じ（条件, seed）の実行が複数あると止まる。採用する実行のフォルダだけを渡すこと。
  - 条件は `run.json` の `stage`（`base` なら条件 `base`）と、分岐学習では `condition` から決める。**Bへ：train_branch の `run.json` には `"stage": "branch"` と `"condition": "A"|"B"|"C"` を入れてほしい**（モデル名は `<条件>_seed<seed>`）。
  - 最終テスト（T1・T2・T3、または版がTで始まるセット）は `--final-test` を付け、全モデルが本番（`main`）のときだけ評価できる。
  - 本番以外のモデルを評価するときは、実験版を学習と分ける（例 `v4-pilot`）。同じだと止まる。
  - manifest の各モデルに、出どころ（実行ID、区分、学習の実験版、config ID、実ステップ数、更新回数、gitコミット、`model.zip` のSHA-256）を残す。
- **adopt**：評価実行（manifest）を採用表 `adoption.csv` に入れる。1行＝（実験版, 条件, seed, セット版, セット名）ごとに採用する評価実行ID。理由は必須。採用済みのグループの差し替えは `--replace` と理由が必要で、履歴 `adoption.csv.log` に残る。**成績の良し悪しを理由に差し替えない。**
- **collect**：採用表の行だけを各評価実行のCSVから集め、検査（重複、通過本数の範囲、完走と終了理由の矛盾、衝突情報の矛盾、コースIDの過不足）を通ったときだけ、1つのCSVと要約JSONを書く。`--require-conditions base A B C --require-seeds 0 1 2 3 4` で全組合せがそろっているかも確かめる。**Cへ：集計（analyze）にはこの収集結果のCSVを使ってほしい。**
- **video**：同じコースで複数のモデルを横に並べたGIFを作る（任意、説明用）。正式な評価とは別の実行。

### Bの試運転モデルでの確認（2026-11-17）
- 対象：`20261117-062252_ppo_try_cpu_dummy4_s0`（元のゲーム、CPU、204,800ステップ、更新250回、seed 0）。
- **Bの記録を再現した**：Bの `evaluate_deterministic` と同じ手順（元のゲーム10回、`reset(seed=1,000,000+k)`）で、通過本数 `[11, 1, 2, 16, 1, 17, 1, 2, 2, 8]`（平均6.1、最大17）。Bの記録と完全に一致した。
- **Aの評価が本物のSB3モデルで動いた**：P1・P2-test・M の220行が `complete`（失敗0、矛盾0）。平均通過本数は P1 4.62/20（完走率0.02）、P2-test 2.74/50、M 2.60/50。試運転モデル（元のゲームで20万ステップ）なので低いのは想定どおり。
- **Mac と VM（aiexp-14）で評価結果が完全に一致した**（220行の通過本数・衝突原因・衝突土管ID・ステップ数・終了理由が同じ）。評価を複数のVMに分けても比較できる。
- 読み込み時の注意：SB3の `data` には pickle で保存した項目がある。Aの確認では `PPO.load(..., custom_objects=...)` で、それらを復元せずに重みだけを読み込んだ。班内のモデルなら通常の `PPO.load` でもよいが、出所の分からないモデルは開かない。
- 試運転モデルの結果なので、本番の評価・集計には使わない。評価結果はリポジトリに入れていない。

### 依存パッケージ `requirements.txt`
- PyTorch と SB3 を追加した（Bの依頼）。1つのファイルで、**Linux（VM）では `torch==2.9.1+cu126`、Macでは `torch==2.9.1`** が入る。`.venv/bin/pip install -r requirements.txt` だけでよい。
- 既存のパッケージの版は変えていない。VM（aiexp-14）とMacで、新しい仮想環境に入れ直して全試験が通ることを確認した。

## 他の担当への依頼

- **Bへ**：
  - train_branch の `run.json` に `"stage": "branch"` と `"condition"` を入れてほしい（上の「評価コマンドと採用表」）。それ以外は train_base と同じ形なら、そのまま評価できる。
  - 試運転モデルは受け取り、Aの評価で確認した（下の「Bの試運転モデルでの確認」）。
  - **本番モデルの受け渡しは、Bの方法（LINE で、`runs/` からのフォルダ構成のまま `run.json` と `model.zip` を圧縮し、実行IDの一覧と `sha256sums.txt` を添える）でよい（2026-11-19）。** Aはリポジトリ直下で展開し、`sha256sum -c` で確かめてから、`scripts/a_eval.py run` に実行フォルダをそのまま渡す。`run.json` の `status` が `complete` でないもの、`model.zip` がないものは評価しない。`model.zip` のSHA-256は評価の manifest にも残る。
  - 学習中の通常コースは、案1（確認を省く）で決めた。train_base・train_branch では `CourseSampler` の `normal_generator` を指定せず、既定値を使ってほしい。
- **Cへ**：
  - 採用表の形式（`scripts/a_eval.py` の adopt・collect）を確認してほしい。集計には collect の出力CSV（採用した行だけ、検査済み）を使ってほしい。列は評価CSVと同じ。
  - `c/passability` のT3は、計画書（隙間90pxの通常コース）と違う形（隙間100px、15本編集）になっている。Tを作る時期（生成規則の確定後に1回だけ）とあわせて、班で確認したい。
  - 学習中の通常コースは、確認を省くことにした（上の「コースの出し分け」）。Cの `sample_normal_course_heights` は学習では使わない。評価用の通常コースは引き続き確認付きで作ってほしい。異論があれば知らせてほしい。
  - `data/courses/M.json` のセット版が `P-v1` になっている。動作上の問題はないが、Mは予備セットではないので、版の名前を分けるか検討してほしい。
  - L本目より先の土管の高さ（現在はコース最後の値を繰り返す）と、地面と土管に同時に当たったときの記録（現在は `ground`）について、分析上問題がないか確認してほしい。

### 予備実験v2をAのVMでも実行した（2026-11-19、aiexp-14）
- `configs/base_pilot_v2.json` をそのまま使い、seed 100・101 を `main`（`c0b7de2`）で学習した。Bの `scripts/b_eval_checkpoints.py` で途中モデルを P1 で評価した。
- 2つのseedの P1 平均通過本数：150万 11.1 → **175万 17.6**（初めて15本を超えた）→ 200万 18.0 → 250万 16.0 → 300万 19.4。seed 101 は250万で12.65本に下がった。
- 合意した規則に当てはめると、本番の事前学習は175万ステップになる。決めるのはB。同じ設定・seedなので、aiexp-11 で実行すれば同じ結果になるはず（照合すると、2台で一致するかの確認になる）。
- 結果は aiexp-14 の `runs/v4/pilot/base_seed100`・`base_seed101`（gitには入れていない）。

### 追加検証「作問AI」（本実験とは別、班の合意前）
- コードは `flappy_extra/`、`scripts/a_extra_*.py`、記録は `docs/extra/A_extra_teacher.md`。`flappy_exp/` は変えていない。
- 保存先は `runs/extra/<実験版>/`、実験版は `x1-dev`。本実験の集計（`v4`）には混ざらない。最終テストTは使わない。
- 分岐学習は、Bの `train_branch` の関数（`load_base_run` など）を読み込んで使っている。**Bへ：`train_branch.py` の `load_base_run`・`sha256_tensors`・`sha256_file`、`train_base.py` の `EpisodeLogger` などの名前や引数を変えるときは知らせてほしい。**

## 未確認のこと（「確認済み」と扱わないこと）

- 工程7（小規模に全工程を一周する）。共通モデルとプールが必要。
- Aの環境・出し分けを使ったときの学習速度（Bが測定予定）。
