"""担当A：作問AIの改良ループで、1つの版（D3 など）を条件E と比べて判定し、原因分析の材料を出す。

判定（開発用テストだけ。最終テストTは使わない）：
  - 主：最終モデル（100万ステップ）の P2-test 平均通過本数で、seed 0〜4 のうち何羽が E に勝ったか（4羽以上で合格）
  - 確認：75万・100万ステップの2時点の P2-test 平均で、何羽が E に勝ったか（揺れに強い確認）
分析：
  - 練習中の「新しいコース」での通過本数・完走率（難しさ）、通常コースでの成績
  - 出題した難所の位置（前半・中盤・後半）、大きな下り段差の割合、最も起きやすい型の内訳
  - 作問AIの各ラウンドの学習データでの失敗の型

使い方（VM 上、リポジトリ直下で）：
  .venv/bin/python scripts/a_extra_loop_check.py --cond D3
出力：runs/extra/v4/loop/<cond>.json（E の75万ステップの評価は runs/extra/v4/loop/E_ckpt750k.json に保存して使い回す）
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flappy_exp.evaluate import load_eval_set, sb3_ppo_loader  # noqa: E402
from flappy_exp.runner import run_course  # noqa: E402

ROOT = REPO / "runs" / "extra" / "v4" / "main"
OUT = REPO / "runs" / "extra" / "v4" / "loop"
SEEDS = range(5)


def run_dir(cond: str, seed: int) -> Path:
    ds = [Path(d) for d in glob.glob(str(ROOT / f"{cond}_seed{seed}" / "*"))
          if json.loads((Path(d) / "run.json").read_text()).get("status") == "complete"]
    if len(ds) != 1:
        raise SystemExit(f"{cond}_seed{seed} の complete な実行が {len(ds)} 個あります（1個のはず）")
    return ds[0]


def p2_final(d: Path) -> float:
    rows = [r for r in csv.DictReader((d / "eval.csv").open()) if r["set_name"] == "P2-test"]
    return float(np.mean([int(r["passed"]) for r in rows]))


def _eval_p2(path: str) -> float:
    s = load_eval_set(REPO / "data/courses/P2-test.json")
    pol = sb3_ppo_loader(path)()
    return float(np.mean([run_course(c.heights, pol, pipe_gap=c.pipe_gap)["passed"] for c in s.courses]))


def p2_ckpt750(conds_seeds):
    paths = [str(run_dir(c, s) / "checkpoints" / "model_750000_steps.zip") for c, s in conds_seeds]
    with ProcessPoolExecutor(4) as ex:
        return dict(zip(conds_seeds, ex.map(_eval_p2, paths)))


def training_stats(d: Path) -> dict:
    eps = list(csv.DictReader((d / "episodes.csv").open()))
    fr = [e for e in eps if e["course_source"] == "pool"]
    nr = [e for e in eps if e["course_source"] == "normal"]
    used = {e["course_id"] for e in fr}
    cs = [json.loads(x) for x in (d / "fresh_courses.jsonl").open()]
    cs = [c for c in cs if c["course_id"] in used]
    pos = [i for c in cs for i in c["edited_pipe_ids"]]
    steps = [c["heights"][i] - c["heights"][i - 1] for c in cs for i in c["edited_pipe_ids"]]
    rec = json.loads((d / "run.json").read_text())
    fits = [c for c in rec.get("cost", {}).get("items", []) if c["kind"] == "teacher_fit"]
    return {
        "fresh_passed": round(float(np.mean([float(e["score"]) for e in fr])), 2),
        "fresh_completion": round(float(np.mean([int(e["completed"]) for e in fr])), 3),
        "normal_passed": round(float(np.mean([float(e["score"]) for e in nr])), 2),
        "fresh_episode_share": round(len(fr) / max(len(eps), 1), 3),
        "edit_pos_thirds": [sum(p < 7 for p in pos), sum(7 <= p < 14 for p in pos), sum(p >= 14 for p in pos)],
        "mean_first_edit": round(float(np.mean([min(c["edited_pipe_ids"]) for c in cs])), 2),
        "big_down_share": round(float(np.mean([s >= 80 for s in steps])), 3),
        "big_up_share": round(float(np.mean([s <= -80 for s in steps])), 3),
        "dominant_types": dict(Counter(c.get("dominant_type") for c in cs)),
        "teacher_collect_passed": [round(f["collect_mean_passed"], 1) for f in fits],
        "teacher_failure_types_first_last": [fits[0]["failure_types"], fits[-1]["failure_types"]] if fits else [],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "E_ckpt750k.json"
    e750 = {int(k): v for k, v in json.loads(cache.read_text()).items()} if cache.exists() else None
    need = [(a.cond, s) for s in SEEDS] + ([] if e750 else [("E", s) for s in SEEDS])
    c750 = p2_ckpt750(need)
    if e750 is None:
        e750 = {s: c750[("E", s)] for s in SEEDS}
        cache.write_text(json.dumps(e750))
    rows = []
    for s in SEEDS:
        de, dd = run_dir("E", s), run_dir(a.cond, s)
        ef, df = p2_final(de), p2_final(dd)
        e2, d2 = (e750[s] + ef) / 2, (c750[(a.cond, s)] + df) / 2
        rows.append({"seed": s, "E_final": round(ef, 2), "D_final": round(df, 2), "diff_final": round(df - ef, 2),
                     "E_750k": round(e750[s], 2), "D_750k": round(c750[(a.cond, s)], 2),
                     "diff_2pt": round(d2 - e2, 2),
                     "train_D": training_stats(dd), "train_E": training_stats(de)})
    wins_final = sum(r["diff_final"] > 0 for r in rows)
    wins_2pt = sum(r["diff_2pt"] > 0 for r in rows)
    out = {"cond": a.cond, "wins_final": wins_final, "wins_2pt": wins_2pt,
           "mean_diff_final": round(float(np.mean([r["diff_final"] for r in rows])), 2),
           "mean_diff_2pt": round(float(np.mean([r["diff_2pt"] for r in rows])), 2),
           "pass": wins_final >= 4, "pass_2pt": wins_2pt >= 4, "rows": rows}
    (OUT / f"{a.cond}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"{a.cond}: 最終で {wins_final}/5 勝（平均 {out['mean_diff_final']:+.2f}）、2時点平均で {wins_2pt}/5 勝（平均 {out['mean_diff_2pt']:+.2f}）")
    for r in rows:
        t, e = r["train_D"], r["train_E"]
        print(f"  seed{r['seed']}: final {r['D_final']:.2f} vs E {r['E_final']:.2f} ({r['diff_final']:+.2f}) | "
              f"750k {r['D_750k']:.2f} vs {r['E_750k']:.2f} | 2pt {r['diff_2pt']:+.2f} | "
              f"練習の新コース {t['fresh_passed']} (E {e['fresh_passed']}) 完走 {t['fresh_completion']} (E {e['fresh_completion']}) | "
              f"下り大 {t['big_down_share']} (E {e['big_down_share']}) 位置 {t['edit_pos_thirds']} | 型 {t['dominant_types']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
