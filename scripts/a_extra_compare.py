"""担当A：条件D（作問AI）とE（毎回新しいランダムな編集コース。旧称B'）を、seedごとに比べる。

runs/extra/<実験版>/<区分>/{D,E}_seed<seed>/<実行ID>/ の complete な実行の eval.csv を集め、
分岐元の共通モデル（追加学習なし）も同じセットで評価して、seed ごとの表と「D − E」を出す。
同じ（条件, seed）の complete な実行が複数あると止まる（結果を見て選ばないため）。

使い方：
  .venv/bin/python scripts/a_extra_compare.py --experiment-version x1-dev
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flappy_exp.evaluate import CSV_COLUMNS, evaluate_policy_on_set, load_eval_set, sb3_ppo_loader  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-version", default="x1-dev")
    ap.add_argument("--category", default="*", help="区分（trial / pilot / main）。既定はすべて")
    ap.add_argument("--root", default=str(REPO / "runs" / "extra"))
    a = ap.parse_args()
    root = Path(a.root) / a.experiment_version

    runs = {}
    for rj in sorted(root.glob(f"{a.category}/*_seed*/*/run.json")):
        rec = json.loads(rj.read_text())
        if rec.get("status") != "complete":
            continue
        key = (rec["condition"], int(rec["seeds"]["train"]))
        if key in runs:
            raise SystemExit(f"同じ条件・seed の complete な実行が複数あります: {key} {runs[key]['run_id']} {rec['run_id']}")
        runs[key] = rec | {"_dir": rj.parent}
    if not runs:
        raise SystemExit(f"complete な実行がありません: {root}")

    rows = []
    for (cond, seed), rec in runs.items():
        with (rec["_dir"] / "eval.csv").open() as f:
            rows += list(csv.DictReader(f))

    # 分岐元（追加学習なし）を同じセットで評価する（seed ごとに 1 回、結果は保存して使い回す）
    set_paths = rec["args"]["eval_sets"]
    sets = [load_eval_set(p if Path(p).is_absolute() else REPO / p) for p in set_paths]
    for seed in sorted({s for _, s in runs}):
        base = next(r["base"] for (c, s), r in runs.items() if s == seed)
        cache = root / f"base_eval_seed{seed}_{base['model_sha256'][:12]}.csv"
        if not cache.exists():
            pol = sb3_ppo_loader(base["model_path"])()
            brow = []
            for s in sets:
                brow += evaluate_policy_on_set(pol, s, experiment_version=a.experiment_version,
                                               eval_run_id=f"base_eval_seed{seed}", model_id=f"base_seed{seed}",
                                               condition="base", train_seed=seed)
            with cache.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
                w.writeheader()
                w.writerows(brow)
        with cache.open() as f:
            rows += list(csv.DictReader(f))

    agg = defaultdict(list)
    for r in rows:
        agg[(r["set_name"], r["condition"], int(r["train_seed"]))].append((int(r["passed"]), int(r["completed"])))
    summary = {}
    for (sname, cond, seed), v in sorted(agg.items()):
        summary.setdefault(sname, {}).setdefault(str(seed), {})[cond] = {
            "n": len(v), "mean_passed": round(float(np.mean([p for p, _ in v])), 3),
            "completion_rate": round(float(np.mean([c for _, c in v])), 3)}
    for sname, by_seed in summary.items():
        print(f"\n== {sname}（平均通過本数 / 完走率）")
        print(f"{'seed':>6} {'base':>14} {'E':>14} {'D':>14} {'D2':>14} {'D-E':>8} {'D2-E':>8}")
        diffs = []
        diffs2 = []
        for seed, d in by_seed.items():
            cell = lambda c: f"{d[c]['mean_passed']:.2f}/{d[c]['completion_rate']:.2f}" if c in d else "-"  # noqa: E731
            diff = d["D"]["mean_passed"] - d["E"]["mean_passed"] if "D" in d and "E" in d else None
            diff2 = d["D2"]["mean_passed"] - d["E"]["mean_passed"] if "D2" in d and "E" in d else None
            if diff is not None:
                diffs.append(diff)
                d["D_minus_E_mean_passed"] = round(diff, 3)
            if diff2 is not None:
                diffs2.append(diff2)
                d["D2_minus_E_mean_passed"] = round(diff2, 3)
            print(f"{seed:>6} {cell('base'):>14} {cell('E'):>14} {cell('D'):>14} {cell('D2'):>14} "
                  f"{'' if diff is None else f'{diff:+.2f}':>8} {'' if diff2 is None else f'{diff2:+.2f}':>8}")
        if diffs:
            by_seed["mean_D_minus_E"] = round(float(np.mean(diffs)), 3)
            print(f"  seed平均の D−E: {np.mean(diffs):+.2f}（seed数 {len(diffs)}）")
        if diffs2:
            by_seed["mean_D2_minus_E"] = round(float(np.mean(diffs2)), 3)
            print(f"  seed平均の D2−E: {np.mean(diffs2):+.2f}（seed数 {len(diffs2)}）")
    cost = {f"{c}_seed{s}": {"teacher_and_generation_s": r["cost"]["teacher_and_generation_s"],
                             "train_s": r["cost"]["train_s"], "flight_steps_for_teacher": r["cost"]["flight_steps_for_teacher"],
                             "fresh": r["result"]["fresh"]} for (c, s), r in runs.items()}
    out = root / "compare.json"
    out.write_text(json.dumps({"summary": summary, "cost": cost,
                               "runs": {f"{c}_seed{s}": r["run_id"] for (c, s), r in runs.items()}},
                              ensure_ascii=False, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
