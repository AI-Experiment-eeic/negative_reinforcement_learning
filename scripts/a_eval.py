"""担当Aの評価コマンド：まとめて評価する・採用表に入れる・採用結果を集める・比較動画を作る。

使い方（リポジトリ直下で。runs/ は各VMの学習結果の置き場）：

  # 1. 評価：実行フォルダ（またはその上位）を渡す。状態が complete のものだけ使う
  .venv/bin/python scripts/a_eval.py run --runs runs/v4/pilot --category pilot \\
      --sets data/courses/P1.json --experiment-version v4-pilot --out results/eval

  # 2. 採用：評価実行IDを採用表に入れる（差し替えは --replace と理由が必須）
  .venv/bin/python scripts/a_eval.py adopt --table results/adoption.csv \\
      --manifest results/eval/<評価実行ID>.manifest.json --reason "初回の評価"

  # 3. 収集：採用した行だけを検査して 1 つの CSV にする（C に渡す）
  .venv/bin/python scripts/a_eval.py collect --table results/adoption.csv --search results/eval \\
      --out results/adopted.csv --require-conditions base A B C --require-seeds 0 1 2 3 4

  # 4. 比較動画：同じコースで複数のモデルを横に並べる（任意）
  .venv/bin/python scripts/a_eval.py video --runs <A_seed0の実行> <B_seed0の実行> <C_seed0の実行> \\
      --set data/courses/P2-test.json --course-id P2-test_0007 --out videos/seed0_P2-test_0007.gif

最終テスト（T1・T2・T3）は、`run` に --final-test を付け、本番（main）のモデルだけのときに使える。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flappy_exp import adoption  # noqa: E402
from flappy_exp.eval_tools import evaluate_runs, find_run_dirs, select_models  # noqa: E402
from flappy_exp.evaluate import load_eval_set  # noqa: E402


def cmd_run(a) -> int:
    run_dirs = find_run_dirs(a.runs)
    sets = [load_eval_set(p) for p in a.sets]
    man = evaluate_runs(run_dirs, sets, out_dir=a.out, experiment_version=a.experiment_version,
                        category=a.category, allow_final_test=a.final_test, eval_run_id=a.eval_run_id)
    print(json.dumps({k: man[k] for k in ("eval_run_id", "status", "csv", "expected_rows", "written_rows")},
                     ensure_ascii=False, indent=2))
    for f in man["failures"]:
        print("失敗:", f["model_id"], f.get("set_name", ""), f["stage"], f["error"])
    for p in man.get("problems", [])[:20]:
        print("問題:", p)
    return 0 if man["status"] == "complete" else 1


def cmd_adopt(a) -> int:
    only = None
    if a.only:
        only = [(x.split(":")[0], int(x.split(":")[1])) for x in a.only]
    rows = adoption.adopt(a.table, a.manifest, reason=a.reason, replace=a.replace, only=only)
    print(f"{len(rows)} グループを採用しました -> {a.table}")
    return 0


def cmd_collect(a) -> int:
    summary = adoption.collect(a.table, a.search, a.out, require_conditions=a.require_conditions,
                               require_seeds=a.require_seeds, require_sets=a.require_sets)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_video(a) -> int:
    from flappy_exp.video import render_side_by_side

    models = select_models(find_run_dirs(a.runs))
    s = load_eval_set(a.set)
    course = next((c for c in s.courses if c.course_id == a.course_id), None)
    if course is None:
        raise SystemExit(f"{a.set} にコース {a.course_id} がありません")
    players = [(m.model_id, m.load()) for m in models]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    infos = render_side_by_side(course.heights, players, a.out, pipe_gap=course.pipe_gap,
                                title=f"{s.set_name} {course.course_id}")
    for (label, _), info in zip(players, infos):
        print(f"{label}: {info['end_reason']} passed={info['score']} cause={info['collision_cause']} "
              f"pipe={info['collision_pipe_id']}")
    print("動画は説明用（正式な評価とは別の実行）:", a.out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="実行フォルダのモデルをまとめて評価する")
    r.add_argument("--runs", nargs="+", required=True, help="実行フォルダ、またはその上位フォルダ")
    r.add_argument("--sets", nargs="+", required=True, help="評価セットの JSON")
    r.add_argument("--experiment-version", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--category", choices=["trial", "pilot", "main"], help="この区分の実行だけを使う")
    r.add_argument("--final-test", action="store_true", help="最終テスト（T）を使う最終評価のときだけ指定")
    r.add_argument("--eval-run-id")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("adopt", help="評価実行を採用表に入れる")
    d.add_argument("--table", required=True)
    d.add_argument("--manifest", required=True)
    d.add_argument("--reason", required=True)
    d.add_argument("--replace", action="store_true", help="採用済みのグループを差し替える（理由必須）")
    d.add_argument("--only", nargs="+", help="採用するモデルを 条件:seed で限定（例 A:0 B:0）")
    d.set_defaults(func=cmd_adopt)

    c = sub.add_parser("collect", help="採用した行だけを集めて検査し、1 つの CSV にする")
    c.add_argument("--table", required=True)
    c.add_argument("--search", nargs="+", required=True, help="評価結果（manifest）を探すフォルダ")
    c.add_argument("--out", required=True)
    c.add_argument("--require-conditions", nargs="+")
    c.add_argument("--require-seeds", nargs="+", type=int)
    c.add_argument("--require-sets", nargs="+")
    c.set_defaults(func=cmd_collect)

    v = sub.add_parser("video", help="同じコースで複数のモデルを並べた GIF を作る（任意）")
    v.add_argument("--runs", nargs="+", required=True)
    v.add_argument("--set", required=True)
    v.add_argument("--course-id", required=True)
    v.add_argument("--out", required=True)
    v.set_defaults(func=cmd_video)

    a = ap.parse_args()
    try:
        return a.func(a)
    except (ValueError, FileExistsError, FileNotFoundError) as e:  # RunSelectionError は ValueError の一種
        print(f"エラー: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
