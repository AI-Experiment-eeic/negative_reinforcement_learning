"""担当B：train_base の途中モデルを予備セットで評価し、学習量ごとの成績を並べる。

予備実験で「事前学習に何ステップ必要か」を決めるための補助。評価には A の evaluate を使い、
モデルは更新せず、探索のランダム性を切って全コースを1回ずつ飛ばす。評価は学習ステップに含めない。
**最終テストT（T1・T2・T3）を指定しないこと。** 予備セットP（と学習曲線用のM）だけを使う。

出力：<run_dir>/eval_checkpoints/
  <eval_run_id>.csv / .manifest.json   途中モデルごとの A の evaluate の出力
  summary.csv                          途中モデルごと・セットごとの平均通過本数と完走率

使い方（作業フォルダで）：
  .venv/bin/python scripts/b_eval_checkpoints.py runs/v4/pilot/base_seed0/<実行ID>
  .venv/bin/python scripts/b_eval_checkpoints.py <run_dir> --sets data/courses/P1.json data/courses/P2-test.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flappy_exp.evaluate import ModelEntry, load_eval_set, read_results_csv, run_evaluation, sb3_ppo_loader  # noqa: E402

FORBIDDEN_SET_NAMES = ("T1", "T2", "T3")


def main() -> int:
    p = argparse.ArgumentParser(description="train_base の途中モデルを予備セットで評価する")
    p.add_argument("run_dir")
    p.add_argument("--sets", nargs="+", default=["data/courses/P1.json"])
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    rec = json.loads((run_dir / "run.json").read_text())
    if rec.get("status") != "complete":
        raise SystemExit(f"学習が完了していない実行です（status={rec.get('status')}）: {run_dir}")
    if rec.get("category") == "main":
        raise SystemExit("本番（main）のモデルの途中評価は、このスクリプトでは行いません（予備実験用）")

    sets = []
    for s in args.sets:
        es = load_eval_set(REPO / s if not Path(s).is_absolute() else s)
        if es.set_name in FORBIDDEN_SET_NAMES or es.set_name.startswith("T"):
            raise SystemExit(f"最終テスト {es.set_name} は使いません")
        sets.append(es)

    models = []
    for ck in (run_dir / "checkpoints").glob("model_*_steps.zip"):
        m = re.fullmatch(r"model_(\d+)_steps\.zip", ck.name)
        if m:
            models.append((int(m.group(1)), ck))
    models.sort()
    final = run_dir / "model.zip"
    if final.exists():
        models.append((int(rec["result"]["num_timesteps"]), final))

    out_dir = run_dir / "eval_checkpoints"
    seed = int(rec["seeds"]["train"])
    base_version = f"{rec['experiment_version']}-{rec['category']}"
    summary = []
    for steps, path in models:
        label = "final" if path.name == "model.zip" else "ckpt"
        man = run_evaluation(
            [ModelEntry(f"{rec['model_name']}@{steps}", "base", seed, sb3_ppo_loader(path))],
            sets,
            out_dir=out_dir,
            experiment_version=f"{base_version}-{label}{steps}",
        )
        if man["status"] != "complete":
            raise SystemExit(f"{path.name} の評価が完了しませんでした: {man.get('failures')}")
        rows = read_results_csv(out_dir / man["csv"])
        for name in [s.set_name for s in sets]:
            rs = [r for r in rows if r["set_name"] == name]
            row = {
                "model": path.name,
                "steps": steps,
                "set_name": name,
                "n_courses": len(rs),
                "mean_passed": round(float(np.mean([r["passed"] for r in rs])), 3),
                "completion_rate": round(float(np.mean([r["completed"] for r in rs])), 3),
                "eval_run_id": man["eval_run_id"],
            }
            summary.append(row)
            print(f"{steps:>9} steps  {name:<10} mean_passed={row['mean_passed']:>6}  completed={row['completion_rate']}", flush=True)

    with (out_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"summary -> {out_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
