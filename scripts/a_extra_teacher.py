"""担当A：追加検証「作問AI」の試作を、段階①〜④とその確認まで一度に実行する（本実験とは別）。

  ① 収集：本実験の編集規則で新しいコース（確認済み）を作り、鳥を飛ばして遭遇と失敗の直前のフレームを記録する
  ② 型分け：失敗を4つの型（head_rising / head_high / fall_late / fall_short）に分ける
  ③ 学習：配置から「通過」と各型の確率を予測するモデルを学習し、保留セット（既定は P2-train）で確かめる
  ④ 生成：作問AI（teacher）とランダム（random）で、それぞれ新しいコースを作る（確認済み・既存と重複なし）
  確認：同じ鳥を両方のコース集で飛ばし、作問AIのコースで本当に失敗しやすいかを比べる

使い方（リポジトリ直下で）：
  .venv/bin/python scripts/a_extra_teacher.py --model runs/v4/pilot/base_seed100/<実行ID>/model.zip \\
      --model-id base_seed100 --experiment-version x1-dev --workers 2

出力：runs/extra/<実験版>/<実行ID>/ に manifest.json、collect_courses.jsonl、flights_*.jsonl、
model.json、teacher.jsonl、random.jsonl、check.json。runs/ は git に入れない。
最終テスト（T1・T2・T3）は保留セットにも確認にも使えない（重複を避けるための --forbid には指定できる）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flappy_exp.evaluate import sb3_ppo_loader  # noqa: E402
from flappy_exp.samplers import purpose_rng  # noqa: E402
from flappy_extra.encounters import FAILURE_TYPES, fly  # noqa: E402
from flappy_extra.generator import generate, load_forbidden  # noqa: E402
from flappy_extra.model import FailureModel, encounters_to_xy, evaluate_model  # noqa: E402

DEFAULT_FORBID = [str(p.relative_to(REPO)) for p in sorted((REPO / "data").rglob("*.jsonl"))]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_courses(path: str):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    names = {r.get("set_name", "") for r in rows}
    if any(str(n).startswith("T") for n in names):
        raise SystemExit(f"最終テスト（{names}）は使えません: {path}")
    return [{"course_id": r["course_id"], "heights": [int(h) for h in r["heights"]]} for r in rows]


def fly_all(courses, policy):
    return [fly(c["heights"], policy, course_id=c["course_id"]) for c in courses]


def summarize_flights(flights, courses=None):
    n = len(flights)
    types = {t: sum(f.failure_type == t for f in flights) for t in FAILURE_TYPES}
    out = {
        "n_courses": n,
        "mean_passed": float(np.mean([f.passed for f in flights])),
        "completion_rate": float(np.mean([f.end_reason == "success" for f in flights])),
        "failure_rate": float(np.mean([f.end_reason == "collision" for f in flights])),
        "failure_types": types,
        "n_encounters": sum(len(f.encounters) for f in flights),
    }
    if courses and "predicted_passed" in courses[0]:
        pred = np.array([c["predicted_passed"] for c in courses])
        act = np.array([f.passed for f in flights], dtype=float)
        out["mean_predicted_passed"] = float(pred.mean())
        out["corr_predicted_vs_actual_passed"] = (
            float(np.corrcoef(pred, act)[0, 1]) if act.std() > 0 and pred.std() > 0 else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="鳥のモデル（SB3 PPO の model.zip）。予備実験のモデルを使う")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--experiment-version", default="x1-dev")
    ap.add_argument("--out-root", default="runs/extra")
    ap.add_argument("--seed", type=int, default=0, help="追加検証の乱数 seed（用途名で分ける）")
    ap.add_argument("--collect", type=int, default=300, help="①で飛ばす新しいコースの本数")
    ap.add_argument("--holdout", default="data/courses/P2-train.jsonl", help="③の確認に使う保留セット（Tは不可）")
    ap.add_argument("--gen", type=int, default=100, help="④で作るコースの本数（teacher・random それぞれ）")
    ap.add_argument("--length", type=int, default=20)
    ap.add_argument("--num-edits", type=int, default=3)
    ap.add_argument("--candidates-per-course", type=int, default=30)
    ap.add_argument("--min-share", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=30, help="失敗の直前に残すフレーム数")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--forbid", nargs="*", default=DEFAULT_FORBID, help="重複を避ける既存のコース（JSONL/JSON）")
    a = ap.parse_args()

    if a.experiment_version.startswith("v4"):
        raise SystemExit("追加検証の実験版は、本実験（v4…）と分けてください（例 x1-dev）")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"_{a.model_id}_s{a.seed}"
    out = REPO / a.out_root / a.experiment_version / run_id
    out.mkdir(parents=True, exist_ok=False)
    man = {"run_id": run_id, "experiment_version": a.experiment_version, "status": "running",
           "args": vars(a), "git_commit": _git_commit(), "model_sha256": _sha256(a.model),
           "started_at": datetime.now(timezone.utc).isoformat(), "timing_sec": {}}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2))
    T = {}

    def step(name):
        T[name] = time.time()
        print(f"[{datetime.now():%H:%M:%S}] {name}", flush=True)

    def done(name):
        man["timing_sec"][name] = round(time.time() - T[name], 2)

    policy = sb3_ppo_loader(a.model)()
    forbidden = load_forbidden(a.forbid)
    man["forbidden_courses"] = len(forbidden)

    # ① 収集
    step("collect")
    ccourses, cstats = generate("random", count=a.collect, rng=purpose_rng(a.seed, "extra-collect"),
                                length=a.length, num_edits=a.num_edits, forbidden=forbidden,
                                workers=a.workers, id_prefix="XC")
    _write_jsonl(out / "collect_courses.jsonl", ccourses)
    cflights = fly_all(ccourses, policy)
    _write_jsonl(out / "flights_collect.jsonl", [f.to_dict() for f in cflights])
    man["collect"] = {"generation": cstats, "flights": summarize_flights(cflights)}
    done("collect")

    # ③ 学習と保留セットでの確認
    step("fit")
    encs = [e for f in cflights for e in f.encounters]
    X, y, dropped = encounters_to_xy(encs, {c["course_id"]: c["heights"] for c in ccourses})
    model = FailureModel().fit(X, y)
    model.save(out / "model.json")
    hcourses = _load_courses(a.holdout)
    hflights = fly_all(hcourses, policy)
    _write_jsonl(out / "flights_holdout.jsonl", [f.to_dict() for f in hflights])
    hX, hy, hdrop = encounters_to_xy([e for f in hflights for e in f.encounters],
                                     {c["course_id"]: c["heights"] for c in hcourses})
    man["model"] = {
        "train": model.fit_info, "train_dropped_other": dropped,
        "holdout": {"set": a.holdout, "flights": summarize_flights(hflights), "dropped_other": hdrop,
                    **evaluate_model(model, hX, hy, model.fit_info["class_counts"])},
        "top_weights": model.top_weights(6),
    }
    done("fit")

    # ④ 生成
    step("generate")
    forbidden |= {tuple(c["heights"]) for c in ccourses}
    tcourses, tstats = generate("teacher", count=a.gen, rng=purpose_rng(a.seed, "extra-gen-teacher"), model=model,
                                length=a.length, num_edits=a.num_edits,
                                candidates_per_course=a.candidates_per_course, min_share=a.min_share,
                                forbidden=forbidden, workers=a.workers, id_prefix="XT")
    forbidden |= {tuple(c["heights"]) for c in tcourses}
    rcourses, rstats = generate("random", count=a.gen, rng=purpose_rng(a.seed, "extra-gen-random"), model=model,
                                length=a.length, num_edits=a.num_edits, forbidden=forbidden,
                                workers=a.workers, id_prefix="XR")
    _write_jsonl(out / "teacher.jsonl", tcourses)
    _write_jsonl(out / "random.jsonl", rcourses)
    man["generate"] = {"teacher": tstats, "random": rstats}
    done("generate")

    # 確認：作問AIのコースで本当に失敗しやすいか
    step("check")
    tf, rf = fly_all(tcourses, policy), fly_all(rcourses, policy)
    _write_jsonl(out / "flights_teacher.jsonl", [f.to_dict() for f in tf])
    _write_jsonl(out / "flights_random.jsonl", [f.to_dict() for f in rf])
    check = {"teacher": summarize_flights(tf, tcourses), "random": summarize_flights(rf, rcourses)}
    check["teacher_minus_random"] = {
        k: check["teacher"][k] - check["random"][k] for k in ("mean_passed", "completion_rate", "failure_rate")}
    (out / "check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2))
    man["check"] = check
    done("check")

    man["status"] = "complete"
    man["finished_at"] = datetime.now(timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2))
    print(json.dumps({"out": str(out.relative_to(REPO)), "holdout": man["model"]["holdout"], "check": check},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
