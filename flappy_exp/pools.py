"""本番用候補コースの並列生成・重複排除・共通モデルによるB/Cプール選抜（担当C）。

計画書 第4章「コース集を作る」の仕様:
- 学習 seed ごとに候補コース（長さ20・編集3本・2,000本）を用意する。
- 条件B用プール: 全候補から専用の乱数で重複なしに 200 コースを一様に選ぶ。
- 条件C用プール: 共通モデルで各候補を1回評価し、通過本数（passed）が少ない順に 200 コースを選ぶ。
  同点は専用の乱数で無作為に順位づけする。
- 条件B用と条件C用の集合同士の重複は許す。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from flappy_exp.courses import (
    CourseGenerationError,
    CourseRecord,
    DEFAULT_RULE_VERSION,
    generate_edited_course,
    generate_normal_course,
    to_sampler_pool,
)
from flappy_exp.runner import Policy, run_course


def _deterministic_item_seed(rng_purpose: str, rng_seed: int, index: int) -> int:
    """用途名・シード・連番から決定論的な64bit整数シードを作る（並列実行でも順序不変）。"""
    payload = f"{rng_purpose}:{int(rng_seed)}:{int(index)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _purpose_rng(rng_purpose: str, seed: int) -> random.Random:
    """用途名とシードから独立した決定論的 RNG を生成する。"""
    payload = f"{rng_purpose}:{int(seed)}".encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return random.Random(derived)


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
        return generate_normal_course(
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
        return generate_edited_course(
            rng=rng,
            course_id=course_id,
            set_name=set_name,
            purpose=purpose,
            rng_purpose=rng_purpose,
            rng_seed=rng_seed,
            length=length,
            num_edits=num_edits,
            pipe_gap=pipe_gap,
            narrow_gap=verify_gap,
            steep_threshold=min_step_diff,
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
                heights_key = tuple(rec.heights)
                if heights_key in seen:
                    duplicates_skipped += 1
                    continue
                seen.add(heights_key)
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


def _get_field(res: Any, key: str, default: Any = None) -> Any:
    """dict とオブジェクト属性の両方から安全に値を取り出す。"""
    if isinstance(res, dict):
        return res.get(key, default)
    return getattr(res, key, default)


def evaluate_candidates_with_policy(
    records: Sequence[CourseRecord],
    policy: Policy,
) -> List[CandidateEvaluation]:
    """候補コース群を共通モデルの方策で決定論的に1回ずつ評価する（Aの run_course 戻り値 dict 対応）。"""
    results: List[CandidateEvaluation] = []
    for rec in records:
        res = run_course(rec.heights, policy, pipe_gap=rec.pipe_gap)
        completed_raw = _get_field(res, "completed", False)
        cause_raw = _get_field(res, "collision_cause")
        results.append(
            CandidateEvaluation(
                course_id=rec.course_id,
                passed=int(_get_field(res, "passed", 0)),
                completed=1 if completed_raw else 0,
                steps=int(_get_field(res, "steps", 0)),
                end_reason=str(_get_field(res, "end_reason", "")),
                collision_cause="" if cause_raw is None else str(cause_raw),
                collision_pipe_id=_get_field(res, "collision_pipe_id"),
            )
        )
    return results


def select_bc_pools(
    records: Sequence[CourseRecord],
    evaluations: Sequence[CandidateEvaluation],
    *,
    pool_size: int = 200,
    seed: int = 0,
    rng_purpose_b: str = "pool_B_uniform",
    rng_purpose_c: str = "pool_C_tiebreak",
) -> Tuple[List[CourseRecord], List[CourseRecord], Dict[str, Any]]:
    """計画書 第4章に従い、条件B用プール（一様無作為200本）と条件C用プール（通過本数が少ない200本）を選抜する。

- 条件B用プール: 全候補から専用の乱数（rng_purpose_b, seed）で重複なしに pool_size 本を一様に選ぶ。
- 条件C用プール: 通過本数 passed が少ない順に pool_size 本を選ぶ。同点は専用の乱数（rng_purpose_c, seed）で無作為に順位づけする。
- 条件B用と条件C用の集合同士の重複は許す。
    """
    if len(records) != len(evaluations):
        raise ValueError("records と evaluations の長さが一致しません")
    if len(records) < pool_size:
        raise ValueError(
            f"プールサイズ {pool_size} に対して候補数が不足しています（現在 {len(records)} 本）"
        )

    rec_by_id = {r.course_id: r for r in records}
    eval_by_id = {e.course_id: e for e in evaluations}
    if len(rec_by_id) != len(records) or set(rec_by_id.keys()) != set(eval_by_id.keys()):
        raise ValueError("records と evaluations の course_id 集合が一致しません")

    # 入力順を course_id 昇順に正規化してから専用乱数で処理
    ordered_evals = sorted(evaluations, key=lambda e: e.course_id)

    # 1. 条件B用プール: 全候補から重複なしで pool_size 本を一様サンプリング
    rng_b = _purpose_rng(rng_purpose_b, seed)
    b_indices = sorted(rng_b.sample(range(len(ordered_evals)), pool_size))
    pool_b_evals = [ordered_evals[i] for i in b_indices]

    # 2. 条件C用プール: passed 昇順（同点は専用乱数で無作為順位づけ）
    rng_c = _purpose_rng(rng_purpose_c, seed)
    tie_breakers = {e.course_id: rng_c.random() for e in ordered_evals}
    c_ranked = sorted(
        ordered_evals,
        key=lambda e: (e.passed, tie_breakers[e.course_id], e.course_id),
    )
    pool_c_evals = c_ranked[:pool_size]

    pool_b = [rec_by_id[e.course_id] for e in pool_b_evals]
    pool_c = [rec_by_id[e.course_id] for e in pool_c_evals]

    b_ids = {e.course_id for e in pool_b_evals}
    c_ids = {e.course_id for e in pool_c_evals}
    overlap_count = len(b_ids & c_ids)

    total_completed = sum(e.completed for e in evaluations)
    summary = {
        "candidate_count": len(records),
        "candidate_completed_count": total_completed,
        "candidate_completed_rate": total_completed / len(records) if records else 0.0,
        "pool_size": pool_size,
        "seed": int(seed),
        "rng_purpose_b": rng_purpose_b,
        "rng_purpose_c": rng_purpose_c,
        "overlap_between_B_and_C": overlap_count,
        "pool_B": {
            "selection_rule": "uniform_without_replacement",
            "count": len(pool_b),
            "completed_count": sum(e.completed for e in pool_b_evals),
            "mean_passed": sum(e.passed for e in pool_b_evals) / len(pool_b_evals),
            "min_passed": min(e.passed for e in pool_b_evals),
            "max_passed": max(e.passed for e in pool_b_evals),
        },
        "pool_C": {
            "selection_rule": "lowest_passed_with_random_tiebreak",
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
