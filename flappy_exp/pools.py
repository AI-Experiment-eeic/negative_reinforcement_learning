"""本番用候補コースの並列生成・重複排除・共通モデルによるB/Cプール選抜（担当C）。"""

from __future__ import annotations

import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from flappy_exp.courses import (
    CourseGenerationError,
    CourseRecord,
    NORMAL_HEIGHTS,
    DEFAULT_RULE_VERSION,
    _generate_single_edited_course,
    _generate_single_normal_course,
    save_courses_jsonl,
    to_sampler_pool,
)
from flappy_exp.runner import Policy, run_course


def _deterministic_item_seed(rng_purpose: str, rng_seed: int, index: int) -> int:
    """用途名・シード・連番から決定論的な64bit整数シードを作る（並列実行でも順序不変）。"""
    payload = f"{rng_purpose}:{int(rng_seed)}:{int(index)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _generate_one_worker(task: Tuple[Any, ...]) -> CourseRecord:
    """ProcessPoolExecutor 用のトップレベルワーカー関数。"""
    (
        index,
        mode,
        length,
        num_edits,
        pipe_gap,
        verify_gap,
        min_step_diff,
        exclude_head,
        exclude_tail,
        max_attempts,
        set_name,
        purpose,
        rng_purpose,
        rng_seed,
    ) = task
    item_seed = _deterministic_item_seed(rng_purpose, rng_seed, index)
    rng = random.Random(item_seed)
    course_id = f"{set_name}_{index:04d}"
    if mode == "normal":
        return _generate_single_normal_course(
            rng=rng,
            course_id=course_id,
            set_name=set_name,
            purpose=purpose,
            rng_purpose=rng_purpose,
            rng_seed=rng_seed,
            length=length,
            pipe_gap=pipe_gap,
            max_attempts=max_attempts,
        )
    if mode == "edited":
        return _generate_single_edited_course(
            rng=rng,
            course_id=course_id,
            set_name=set_name,
            purpose=purpose,
            rng_purpose=rng_purpose,
            rng_seed=rng_seed,
            length=length,
            num_edits=num_edits,
            pipe_gap=pipe_gap,
            verify_gap=verify_gap,
            min_step_diff=min_step_diff,
            exclude_head=exclude_head,
            exclude_tail=exclude_tail,
            max_attempts=max_attempts,
        )
    raise ValueError(f"未対応の mode です: {mode!r}")


def generate_course_set_parallel(
    *,
    count: int,
    mode: str,
    length: int,
    num_edits: int = 0,
    pipe_gap: int = 100,
    verify_gap: int = 90,
    min_step_diff: int = 80,
    exclude_head: int = 3,
    exclude_tail: int = 1,
    max_attempts: int = 300,
    set_name: str,
    purpose: str,
    rng_purpose: str,
    rng_seed: int,
    existing_heights: Optional[Set[Tuple[int, ...]]] = None,
    workers: Optional[int] = None,
    chunk_size: int = 32,
) -> Tuple[List[CourseRecord], Dict[str, Any]]:
    """決定論的シードでマルチコア並列生成し、既存セットとの重複も排除して返す。"""
    if count < 1:
        raise ValueError("count は 1 以上を指定してください")
    seen: Set[Tuple[int, ...]] = set(existing_heights) if existing_heights else set()
    accepted: List[CourseRecord] = []
    next_slot = 0
    duplicates_skipped = 0
    max_slots = count * 20

    n_workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        while len(accepted) < count:
            remaining = count - len(accepted)
            batch_size = max(remaining, min(chunk_size, remaining * 2))
            if next_slot + batch_size > max_slots:
                raise CourseGenerationError(
                    f"{set_name}: 上限試行スロット {max_slots} に達しても {count} 本集まりませんでした"
                )
            tasks = [
                (
                    slot,
                    mode,
                    length,
                    num_edits,
                    pipe_gap,
                    verify_gap,
                    min_step_diff,
                    exclude_head,
                    exclude_tail,
                    max_attempts,
                    set_name,
                    purpose,
                    rng_purpose,
                    rng_seed,
                )
                for slot in range(next_slot, next_slot + batch_size)
            ]
            next_slot += batch_size
            for rec in executor.map(_generate_one_worker, tasks):
                if len(accepted) >= count:
                    break
                if rec.heights in seen:
                    duplicates_skipped += 1
                    continue
                seen.add(rec.heights)
                # 採番を 0..count-1 に揃える
                final_id = f"{set_name}_{len(accepted):04d}"
                if rec.course_id != final_id:
                    rec = CourseRecord(
                        course_id=final_id,
                        set_name=rec.set_name,
                        purpose=rec.purpose,
                        rule_version=rec.rule_version,
                        rng_purpose=rec.rng_purpose,
                        rng_seed=rec.rng_seed,
                        length=rec.length,
                        pipe_gap=rec.pipe_gap,
                        heights=rec.heights,
                        edited_pipe_ids=rec.edited_pipe_ids,
                        adjacent_diffs=rec.adjacent_diffs,
                        passability_verified=rec.passability_verified,
                        verification_gap=rec.verification_gap,
                        steps_to_goal=rec.steps_to_goal,
                    )
                accepted.append(rec)

    stats = {
        "set_name": set_name,
        "count": len(accepted),
        "mode": mode,
        "length": length,
        "num_edits": num_edits,
        "rng_purpose": rng_purpose,
        "rng_seed": rng_seed,
        "slots_evaluated": next_slot,
        "duplicates_skipped": duplicates_skipped,
        "workers": n_workers,
        "rule_version": DEFAULT_RULE_VERSION,
    }
    return accepted, stats


@dataclass(frozen=True)
class CandidateEvaluation:
    """共通モデルによる候補コース1本の評価結果。"""

    course_id: str
    passed: int
    completed: int
    steps: int
    end_reason: str
    collision_cause: str
    collision_pipe_id: Optional[int]


def evaluate_candidates_with_policy(
    records: Sequence[CourseRecord],
    policy: Policy,
) -> List[CandidateEvaluation]:
    """候補コース群を共通モデルの方策で決定論的に1回ずつ評価する。"""
    results: List[CandidateEvaluation] = []
    for rec in records:
        res = run_course(rec.heights, policy, pipe_gap=rec.pipe_gap)
        results.append(
            CandidateEvaluation(
                course_id=rec.course_id,
                passed=int(res.passed),
                completed=1 if res.completed else 0,
                steps=int(res.steps),
                end_reason=str(res.end_reason),
                collision_cause=str(res.collision_cause),
                collision_pipe_id=res.collision_pipe_id,
            )
        )
    return results


def select_bc_pools(
    records: Sequence[CourseRecord],
    evaluations: Sequence[CandidateEvaluation],
    *,
    pool_size: int = 200,
    allow_overlap_if_insufficient: bool = False,
) -> Tuple[List[CourseRecord], List[CourseRecord], Dict[str, Any]]:
    """共通モデルの評価結果から条件B用プール（失敗・高難度）と条件C用プール（成功・低難度）を選抜する。

    - 条件B用プール：未完走（completed == 0）を優先し、通過本数 passed が少ない順（同率は steps 昇順、course_id 昇順）
    - 条件C用プール：完走（completed == 1）を優先し、通過本数 passed が多い順（同率は steps 昇順、course_id 昇順）
    """
    if len(records) != len(evaluations):
        raise ValueError("records と evaluations の長さが一致しません")
    if len(records) < pool_size * 2 and not allow_overlap_if_insufficient:
        raise ValueError(
            f"重複なしで B/C 各 {pool_size} 本を選ぶには候補が {pool_size * 2} 本以上必要です（現在 {len(records)} 本）"
        )

    rec_by_id = {r.course_id: r for r in records}
    eval_by_id = {e.course_id: e for e in evaluations}
    if len(rec_by_id) != len(records) or set(rec_by_id.keys()) != set(eval_by_id.keys()):
        raise ValueError("records と evaluations の course_id 集合が一致しません")

    # 条件B用：失敗（completed=0）優先、passed 昇順、steps 昇順、course_id 昇順
    b_ranked = sorted(
        evaluations,
        key=lambda e: (e.completed, e.passed, e.steps, e.course_id),
    )
    pool_b_evals = b_ranked[:pool_size]
    b_ids = {e.course_id for e in pool_b_evals}

    # 条件C用：成功（completed=1）優先、passed 降順、steps 昇順、course_id 昇順
    c_ranked = sorted(
        evaluations,
        key=lambda e: (-e.completed, -e.passed, e.steps, e.course_id),
    )
    if allow_overlap_if_insufficient:
        pool_c_evals = c_ranked[:pool_size]
    else:
        pool_c_evals = [e for e in c_ranked if e.course_id not in b_ids][:pool_size]

    pool_b = [rec_by_id[e.course_id] for e in pool_b_evals]
    pool_c = [rec_by_id[e.course_id] for e in pool_c_evals]

    total_completed = sum(e.completed for e in evaluations)
    summary = {
        "candidate_count": len(records),
        "candidate_completed_count": total_completed,
        "candidate_completed_rate": total_completed / len(records) if records else 0.0,
        "pool_size": pool_size,
        "pool_B": {
            "count": len(pool_b),
            "completed_count": sum(e.completed for e in pool_b_evals),
            "mean_passed": sum(e.passed for e in pool_b_evals) / len(pool_b_evals),
            "min_passed": min(e.passed for e in pool_b_evals),
            "max_passed": max(e.passed for e in pool_b_evals),
        },
        "pool_C": {
            "count": len(pool_c),
            "completed_count": sum(e.completed for e in pool_c_evals),
            "mean_passed": sum(e.passed for e in pool_c_evals) / len(pool_c_evals),
            "min_passed": min(e.passed for e in pool_c_evals),
            "max_passed": max(e.passed for e in pool_c_evals),
        },
    }
    return pool_b, pool_c, summary


def save_sampler_pool_json(
    records: Sequence[CourseRecord],
    path: str | Path,
    *,
    pool_name: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """CourseSampler(pool=...) にそのまま渡せる形式の JSON とメタ情報を保存する。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pool_name": pool_name,
        "count": len(records),
        "meta": meta or {},
        "courses": to_sampler_pool(records),
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
