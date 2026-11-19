#!/usr/bin/env python3
"""本番実験用の最終評価セット（T1/T2/T3）、候補コース（seed 0〜4×2000本）、およびB/Cプール生成CLI。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flappy_exp.courses import (  # noqa: E402
    CourseRecord,
    load_courses_jsonl,
    save_courses_jsonl,
    save_eval_set_json,
)
from flappy_exp.evaluate import sb3_ppo_loader  # noqa: E402
from flappy_exp.pools import (  # noqa: E402
    evaluate_candidates_with_policy,
    generate_course_set_parallel,
    save_sampler_pool_json,
    select_bc_pools,
)


def _collect_existing_heights(paths: List[Path]) -> Set[Tuple[int, ...]]:
    seen: Set[Tuple[int, ...]] = set()
    for p in paths:
        if p.exists():
            for rec in load_courses_jsonl(p):
                seen.add(tuple(rec.heights))
    return seen


def run_eval_sets(out_dir: Path, workers: int | None) -> None:
    """最終評価セット T1（通常100本・長さ50）、T2（編集10本・長さ50・100本）、T3（応用100本）を生成する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir = ROOT / "data" / "courses"
    existing = _collect_existing_heights(
        [
            pilot_dir / "P1.jsonl",
            pilot_dir / "P2-train.jsonl",
            pilot_dir / "P2-test.jsonl",
            pilot_dir / "M.jsonl",
        ]
    )

    specs = [
        {
            "set_name": "T1",
            "mode": "normal",
            "count": 100,
            "length": 50,
            "num_edits": 0,
            "purpose": "final_eval_normal",
            "rng_purpose": "final_eval_T1",
            "rng_seed": 50101,
        },
        {
            "set_name": "T2",
            "mode": "edited",
            "count": 100,
            "length": 50,
            "num_edits": 10,
            "purpose": "final_eval_edited",
            "rng_purpose": "final_eval_T2",
            "rng_seed": 50202,
        },
        {
            "set_name": "T3",
            "mode": "normal",
            "count": 100,
            "length": 50,
            "num_edits": 0,
            "pipe_gap": 90,
            "purpose": "final_eval_narrow_gap",
            "rng_purpose": "final_eval_T3",
            "rng_seed": 50303,
        },
    ]

    manifest_entries = []
    for sp in specs:
        t0 = time.perf_counter()
        print(f"[{sp['set_name']}] 生成開始 (count={sp['count']}, length={sp['length']}, edits={sp['num_edits']})...")
        recs, stats = generate_course_set_parallel(
            count=sp["count"],
            mode=sp["mode"],
            length=sp["length"],
            num_edits=sp["num_edits"],
            pipe_gap=sp.get("pipe_gap", 100),
            set_name=sp["set_name"],
            purpose=sp["purpose"],
            rng_purpose=sp["rng_purpose"],
            rng_seed=sp["rng_seed"],
            existing_heights=existing,
            workers=workers,
        )
        for r in recs:
            existing.add(tuple(r.heights))
        jsonl_path = out_dir / f"{sp['set_name']}.jsonl"
        json_path = out_dir / f"{sp['set_name']}.json"
        save_courses_jsonl(recs, jsonl_path)
        save_eval_set_json(recs, json_path, set_version="T-v1")
        elapsed = time.perf_counter() - t0
        stats["elapsed_sec"] = round(elapsed, 2)
        stats["jsonl_file"] = str(jsonl_path.relative_to(ROOT))
        stats["eval_json_file"] = str(json_path.relative_to(ROOT))
        manifest_entries.append(stats)
        print(f"[{sp['set_name']}] 完了 ({elapsed:.2f}s, 重複スキップ={stats['duplicates_skipped']})")

    manifest_path = out_dir / "eval_manifest.json"
    manifest_path.write_text(
        json.dumps({"set_version": "T-v1", "sets": manifest_entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"最終評価セット完了: {manifest_path}")


def run_candidates(out_dir: Path, seeds: List[int], count_per_seed: int, workers: int | None) -> None:
    """seed ごとに候補コース（長さ20・編集3本・2,000本）を並列生成する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir = ROOT / "data" / "courses"
    existing = _collect_existing_heights(
        [
            pilot_dir / "P1.jsonl",
            pilot_dir / "P2-train.jsonl",
            pilot_dir / "P2-test.jsonl",
            pilot_dir / "M.jsonl",
            out_dir / "T1.jsonl",
            out_dir / "T2.jsonl",
            out_dir / "T3.jsonl",
        ]
    )
    # すでに生成済みの他seed候補とも重複しないように読み込む
    for s in seeds:
        existing |= _collect_existing_heights([out_dir / f"candidates_seed{s}.jsonl"])

    manifest_entries = []
    for s in seeds:
        set_name = f"cand_s{s}"
        t0 = time.perf_counter()
        print(f"[{set_name}] 生成開始 (seed={s}, count={count_per_seed}, length=20, edits=3)...")
        recs, stats = generate_course_set_parallel(
            count=count_per_seed,
            mode="edited",
            length=20,
            num_edits=3,
            set_name=set_name,
            purpose="pool_candidate",
            rng_purpose=f"pool_candidates_seed{s}",
            rng_seed=60000 + int(s),
            existing_heights=existing,
            workers=workers,
        )
        for r in recs:
            existing.add(tuple(r.heights))
        jsonl_path = out_dir / f"candidates_seed{s}.jsonl"
        save_courses_jsonl(recs, jsonl_path)
        elapsed = time.perf_counter() - t0
        stats["train_seed"] = int(s)
        stats["elapsed_sec"] = round(elapsed, 2)
        stats["jsonl_file"] = str(jsonl_path.relative_to(ROOT))
        manifest_entries.append(stats)
        print(f"[{set_name}] 完了 ({elapsed:.2f}s, 重複スキップ={stats['duplicates_skipped']})")

    manifest_path = out_dir / "candidates_manifest.json"
    manifest_path.write_text(
        json.dumps({"candidates": manifest_entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"候補コース生成完了: {manifest_path}")


def run_select_pools(
    out_dir: Path,
    models_dir: Path,
    seeds: List[int],
    pool_size: int,
) -> None:
    """共通モデル base_seed<s >.zip で候補を評価し、条件B用・条件C用プールを選抜する。"""
    pools_dir = out_dir / "pools"
    pools_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for s in seeds:
        cand_path = out_dir / f"candidates_seed{s}.jsonl"
        if not cand_path.exists():
            raise FileNotFoundError(f"候補ファイルが見つかりません: {cand_path}")
        flat_path = models_dir / f"base_seed{s}.zip"
        nested_matches = sorted((models_dir / f"base_seed{s}").glob("*/model.zip"))
        if nested_matches:
            model_path = nested_matches[-1]
        elif flat_path.exists():
            model_path = flat_path
        else:
            raise FileNotFoundError(f"共通モデルが見つかりません: {models_dir}/base_seed{s}/*/model.zip または {flat_path}")

        print(f"[seed={s}] 候補評価とプール選抜を開始 (model={model_path})...")
        records = load_courses_jsonl(cand_path)
        policy = sb3_ppo_loader(model_path)()
        evals = evaluate_candidates_with_policy(records, policy)
        pool_b, pool_c, summary = select_bc_pools(records, evals, pool_size=pool_size, seed=int(s))

        # 評価ログも保存
        eval_log_path = pools_dir / f"candidate_eval_seed{s}.jsonl"
        eval_log_path.write_text(
            "\n".join(json.dumps(e.__dict__, ensure_ascii=False) for e in evals) + "\n",
            encoding="utf-8",
        )

        # B用・C用プール（JSONL + CourseSampler互換JSON）
        save_courses_jsonl(pool_b, pools_dir / f"pool_B_seed{s}.jsonl")
        save_courses_jsonl(pool_c, pools_dir / f"pool_C_seed{s}.jsonl")
        save_sampler_pool_json(
            pool_b,
            pools_dir / f"pool_B_seed{s}.json",
            pool_name=f"B_seed{s}",
            meta={"condition": "B", "train_seed": int(s), **summary["pool_B"]},
        )
        save_sampler_pool_json(
            pool_c,
            pools_dir / f"pool_C_seed{s}.json",
            pool_name=f"C_seed{s}",
            meta={"condition": "C", "train_seed": int(s), **summary["pool_C"]},
        )

        summary["train_seed"] = int(s)
        summary["model_path"] = str(model_path)
        summaries.append(summary)
        print(
            f"[seed={s}] 完了: 全体完走率={summary['candidate_completed_rate']*100:.1f}%, "
            f"B平均通過={summary['pool_B']['mean_passed']:.2f}, C平均通過={summary['pool_C']['mean_passed']:.2f}"
        )

    manifest_path = pools_dir / "pools_manifest.json"
    manifest_path.write_text(
        json.dumps({"pools": summaries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"全seedのプール選抜完了: {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="本番用評価セット・候補・B/Cプール生成スクリプト")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["eval_sets", "candidates", "select_pools"],
        help="実行段階: eval_sets(T1/T2/T3生成), candidates(候補2000本×seed生成), select_pools(B/Cプール選抜)",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "main")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "base")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--count-per-seed", type=int, default=2000)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.stage == "eval_sets":
        run_eval_sets(args.out_dir, args.workers)
    elif args.stage == "candidates":
        run_candidates(args.out_dir, args.seeds, args.count_per_seed, args.workers)
    elif args.stage == "select_pools":
        run_select_pools(args.out_dir, args.models_dir, args.seeds, args.pool_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
