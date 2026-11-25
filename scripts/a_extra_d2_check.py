"""担当A：条件D2（作問AIの改良版）の作るコースを、予備実験の鳥で D1・E と比べる（練習はしない）。

予備の鳥ごとに：
  1. 新しいランダムな編集コース collect 本で鳥を飛ばし、作問AIを学習する（v1 と v2 の特徴量の両方）
  2. 同じ本数のコースを、D1（予測通過本数、v1）・D2（難所ごとの落ちやすさ、v2、半分ランダム）・E（ランダム）で作る
  3. 同じ鳥を飛ばし、難所の位置、通過本数、難所（とその直後）での失敗率を比べる
最終テストT・本番の鳥は使わない。乱数は用途名 "d2check/..." で、本番の学習とは別。

使い方：
  .venv/bin/python scripts/a_extra_d2_check.py --model runs/v4/pilot/base_seed100/<実行ID>/model.zip --seed 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flappy_exp.evaluate import sb3_ppo_loader  # noqa: E402
from flappy_exp.samplers import purpose_rng  # noqa: E402
from flappy_extra.encounters import fly  # noqa: E402
from flappy_extra.generator import generate, generate_mixed, load_forbidden  # noqa: E402
from flappy_extra.model import FailureModel, encounters_to_xy  # noqa: E402


def summarize(courses, flights):
    pos = [i for c in courses for i in c["edited_pipe_ids"]]
    first = [min(c["edited_pipe_ids"]) for c in courses]
    edit_enc = edit_fail = 0
    for c, f in zip(courses, flights):
        hard = set(c["edited_pipe_ids"]) | {i + 1 for i in c["edited_pipe_ids"]}
        for e in f.encounters:
            if e.pipe_id in hard:
                edit_enc += 1
                edit_fail += e.outcome != "pass"
    big = [c["heights"][i] - c["heights"][i - 1] for c in courses for i in c["edited_pipe_ids"]]
    return {
        "n": len(courses),
        "mean_edit_pos": round(float(np.mean(pos)), 2),
        "mean_first_edit": round(float(np.mean(first)), 2),
        "edit_pos_thirds": [int(sum(p < 7 for p in pos)), int(sum(7 <= p < 14 for p in pos)), int(sum(p >= 14 for p in pos))],
        "down_step_share": round(float(np.mean([d > 0 for d in big])), 3),
        "mean_passed": round(float(np.mean([f.passed for f in flights])), 2),
        "completion": round(float(np.mean([f.end_reason == "success" for f in flights])), 3),
        "fail_rate_at_hard_pipes": round(edit_fail / max(edit_enc, 1), 3),
        "hard_pipe_encounters": edit_enc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--collect", type=int, default=150)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "/main/" in a.model:
        raise SystemExit("本番の鳥は使いません（予備実験の鳥だけ）")
    policy = sb3_ppo_loader(a.model)()
    forbidden = load_forbidden([str(p) for p in sorted((REPO / "data").rglob("*.jsonl"))])
    s = a.seed

    collect, _ = generate("random", count=a.collect, rng=purpose_rng(s, "d2check/collect"), forbidden=forbidden,
                          verify=False, id_prefix="C")
    flights = [fly(c["heights"], policy, course_id=c["course_id"]) for c in collect]
    encs = [e for f in flights for e in f.encounters]
    hmap = {c["course_id"]: c["heights"] for c in collect}
    models = {}
    for v in ("v1", "v2"):
        X, y, _ = encounters_to_xy(encs, hmap, v)
        models[v] = FailureModel(feature_version=v).fit(X, y)
    forbidden |= set(hmap_t for hmap_t in (tuple(c["heights"]) for c in collect))

    kw = dict(workers=a.workers, forbidden=forbidden)
    sets = {}
    sets["D1"], _ = generate("teacher", count=a.count, rng=purpose_rng(s, "d2check/d1"), model=models["v1"],
                             score="passed", id_prefix="D1", **kw)
    sets["D2"], _ = generate_mixed(count=a.count, random_share=0.5, rng_teacher=purpose_rng(s, "d2check/d2t"),
                                   rng_random=purpose_rng(s, "d2check/d2r"), model=models["v2"], score="edit",
                                   id_prefix="D2", **kw)
    sets["E"], _ = generate("random", count=a.count, rng=purpose_rng(s, "d2check/e"), id_prefix="E", **kw)
    out = {"seed": s, "model": a.model}
    for name, courses in sets.items():
        fl = [fly(c["heights"], policy, course_id=c["course_id"]) for c in courses]
        out[name] = summarize(courses, fl)
        if name == "D2":
            t = [(c, f) for c, f in zip(courses, fl) if c["source"] == "teacher"]
            out["D2_teacher_only"] = summarize([c for c, _ in t], [f for _, f in t])
    out["v2_top_weights"] = models["v2"].top_weights(5)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    for k in ("D1", "D2", "D2_teacher_only", "E"):
        print(k, out[k])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
