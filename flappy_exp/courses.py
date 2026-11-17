"""通常コース・編集コースの生成と検証記録（担当C：courses）。

計画書（改訂版 4.0）および担当C手順書に従い、以下を実装する：
- 通常コース：100〜170px の10px刻み（8段階）から独立に高さを選択する。
- 編集コース：最初の3本と最後の1本を除いた位置から異なる k 本を選び、
  直前の土管との高さ差の絶対値が 80px 以上になるよう 50〜250px（10px刻み）へ変更する。
- 安全余裕検証：編集コースは隙間 90px で通過可能性を調べ、その成功操作列を
  元の 100px 実環境で再生して得点到達を確認したものを採用する。
- 上限回数制御：失敗が続く場合は上限回数で停止し、理由を報告する。
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from flappy_exp.passability import (
    check_course_passability,
    replay_actions_in_env,
    verify_course_with_margin,
)

NORMAL_HEIGHTS: Tuple[int, ...] = tuple(range(100, 171, 10))  # 100..170 (8段階)
EDIT_HEIGHTS: Tuple[int, ...] = tuple(range(50, 251, 10))  # 50..250 (21段階)
DEFAULT_STEEP_THRESHOLD = 80
DEFAULT_RULE_VERSION = "v4.0-init"


@dataclass
class CourseRecord:
    """コース1本分の必須データと検証記録（計画書 第6章準拠）。"""

    set_name: str
    purpose: str
    course_id: str
    heights: List[int]
    length: int
    pipe_gap: int
    rule_version: str
    rng_purpose: str
    rng_seed: int
    edited_pipe_ids: List[int]
    adjacent_diffs: List[int]
    passability_verified: bool
    verification_gap: int
    steps_to_goal: int
    verified_actions: List[int]
    attempts_used: int

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "CourseRecord":
        return cls(**data)


@dataclass
class GenerationStats:
    """コース集生成時の統計と所要時間。"""

    set_name: str
    purpose: str
    requested_count: int
    generated_count: int
    total_attempts: int
    rejected_attempts: int
    elapsed_sec: float


class CourseGenerationError(RuntimeError):
    """上限試行回数内に必要本数のコースを生成できなかった場合のエラー。"""


def compute_adjacent_diffs(heights: Sequence[int]) -> List[int]:
    """隣接する土管の上端高さの差（heights[i] - heights[i-1]）を返す。下りが正、上りが負。"""
    return [int(heights[i]) - int(heights[i - 1]) for i in range(1, len(heights))]


def generate_normal_course(
    rng: random.Random,
    *,
    length: int,
    set_name: str,
    purpose: str,
    course_id: str,
    rng_purpose: str,
    rng_seed: int,
    pipe_gap: int = 100,
    rule_version: str = DEFAULT_RULE_VERSION,
    normal_heights: Sequence[int] = NORMAL_HEIGHTS,
    verify_in_env: bool = True,
    max_attempts: int = 200,
) -> CourseRecord:
    """通常コースを1本生成し、通過可能性（および実環境再生）を検証して返す。"""
    if length < 1:
        raise ValueError("length は 1 以上を指定してください")

    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        heights = [int(rng.choice(normal_heights)) for _ in range(length)]
        res = check_course_passability(heights, pipe_gap=pipe_gap)
        if not res.passable or res.actions is None or res.steps_to_goal is None:
            last_reason = res.reason
            continue

        if verify_in_env:
            replay = replay_actions_in_env(heights, res.actions, pipe_gap=pipe_gap)
            if not replay["success"]:
                last_reason = f"実環境再生に失敗: {replay}"
                continue

        return CourseRecord(
            set_name=set_name,
            purpose=purpose,
            course_id=course_id,
            heights=heights,
            length=length,
            pipe_gap=pipe_gap,
            rule_version=rule_version,
            rng_purpose=rng_purpose,
            rng_seed=rng_seed,
            edited_pipe_ids=[],
            adjacent_diffs=compute_adjacent_diffs(heights),
            passability_verified=True,
            verification_gap=pipe_gap,
            steps_to_goal=res.steps_to_goal,
            verified_actions=list(res.actions),
            attempts_used=attempt,
        )

    raise CourseGenerationError(
        f"通常コース {course_id} の生成が上限 {max_attempts} 回に達しました（最後の理由: {last_reason}）"
    )


def generate_edited_course(
    rng: random.Random,
    *,
    length: int,
    num_edits: int,
    set_name: str,
    purpose: str,
    course_id: str,
    rng_purpose: str,
    rng_seed: int,
    pipe_gap: int = 100,
    narrow_gap: int = 90,
    steep_threshold: int = DEFAULT_STEEP_THRESHOLD,
    rule_version: str = DEFAULT_RULE_VERSION,
    normal_heights: Sequence[int] = NORMAL_HEIGHTS,
    edit_heights: Sequence[int] = EDIT_HEIGHTS,
    max_attempts: int = 300,
) -> CourseRecord:
    """編集コースを1本生成し、狭い隙間(narrow_gap)での通過と元隙間(pipe_gap)での実再生を検証して返す。"""
    # 最初の3本(0,1,2)と最後の1本(length-1)を除く位置: index 3 .. length-2
    editable_indices = list(range(3, length - 1))
    if num_edits < 0 or num_edits > len(editable_indices):
        raise ValueError(
            f"length={length} に対して編集可能位置は {len(editable_indices)} 本です（指定 num_edits={num_edits}）"
        )

    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        heights = [int(rng.choice(normal_heights)) for _ in range(length)]
        chosen_ids = sorted(rng.sample(editable_indices, num_edits))

        possible = True
        for pid in chosen_ids:
            prev_h = heights[pid - 1]
            candidates = [
                h for h in edit_heights if abs(int(h) - prev_h) >= steep_threshold
            ]
            if not candidates:
                possible = False
                last_reason = f"土管ID {pid}（直前高さ {prev_h}）に対して差 {steep_threshold}px 以上の候補がありません"
                break
            heights[pid] = int(rng.choice(candidates))

        if not possible:
            continue

        # 全ての編集土管で直前との差が steep_threshold 以上になっていることを再確認
        if any(abs(heights[pid] - heights[pid - 1]) < steep_threshold for pid in chosen_ids):
            last_reason = "編集後の直前高さ差条件を満たしませんでした"
            continue

        ok, narrow_res, _ = verify_course_with_margin(
            heights, narrow_gap=narrow_gap, normal_gap=pipe_gap
        )
        if not ok or narrow_res.actions is None or narrow_res.steps_to_goal is None:
            last_reason = narrow_res.reason
            continue

        return CourseRecord(
            set_name=set_name,
            purpose=purpose,
            course_id=course_id,
            heights=heights,
            length=length,
            pipe_gap=pipe_gap,
            rule_version=rule_version,
            rng_purpose=rng_purpose,
            rng_seed=rng_seed,
            edited_pipe_ids=chosen_ids,
            adjacent_diffs=compute_adjacent_diffs(heights),
            passability_verified=True,
            verification_gap=narrow_gap,
            steps_to_goal=narrow_res.steps_to_goal,
            verified_actions=list(narrow_res.actions),
            attempts_used=attempt,
        )

    raise CourseGenerationError(
        f"編集コース {course_id} の生成が上限 {max_attempts} 回に達しました（最後の理由: {last_reason}）"
    )


def generate_course_set(
    *,
    count: int,
    mode: str,
    length: int,
    set_name: str,
    purpose: str,
    rng_purpose: str,
    rng_seed: int,
    num_edits: int = 3,
    pipe_gap: int = 100,
    narrow_gap: int = 90,
    steep_threshold: int = DEFAULT_STEEP_THRESHOLD,
    rule_version: str = DEFAULT_RULE_VERSION,
    max_attempts_per_course: int = 300,
) -> Tuple[List[CourseRecord], GenerationStats]:
    """指定本数のコースセットを生成し、レコード一覧と統計情報を返す。"""
    if mode not in ("normal", "edited"):
        raise ValueError(f"未対応の mode です: {mode}（'normal' または 'edited' を指定）")

    rng = random.Random(rng_seed)
    records: List[CourseRecord] = []
    total_attempts = 0
    t0 = time.perf_counter()

    for idx in range(count):
        course_id = f"{set_name}_{idx:04d}"
        if mode == "normal":
            rec = generate_normal_course(
                rng,
                length=length,
                set_name=set_name,
                purpose=purpose,
                course_id=course_id,
                rng_purpose=rng_purpose,
                rng_seed=rng_seed,
                pipe_gap=pipe_gap,
                rule_version=rule_version,
                verify_in_env=True,
                max_attempts=max_attempts_per_course,
            )
        else:
            rec = generate_edited_course(
                rng,
                length=length,
                num_edits=num_edits,
                set_name=set_name,
                purpose=purpose,
                course_id=course_id,
                rng_purpose=rng_purpose,
                rng_seed=rng_seed,
                pipe_gap=pipe_gap,
                narrow_gap=narrow_gap,
                steep_threshold=steep_threshold,
                rule_version=rule_version,
                max_attempts=max_attempts_per_course,
            )
        total_attempts += rec.attempts_used
        records.append(rec)

    elapsed = time.perf_counter() - t0
    stats = GenerationStats(
        set_name=set_name,
        purpose=purpose,
        requested_count=count,
        generated_count=len(records),
        total_attempts=total_attempts,
        rejected_attempts=total_attempts - len(records),
        elapsed_sec=elapsed,
    )
    return records, stats


def save_courses_jsonl(records: Sequence[CourseRecord], path: str | Path) -> None:
    """コースレコードの列を JSONL 形式で保存する。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def load_courses_jsonl(path: str | Path) -> List[CourseRecord]:
    """JSONL ファイルからコースレコードの列を読み込む。"""
    in_path = Path(path)
    records: List[CourseRecord] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(CourseRecord.from_dict(json.loads(line)))
    return records


def find_duplicate_heights(
    records_a: Sequence[CourseRecord], records_b: Sequence[CourseRecord]
) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """2つのコース集の間で高さ列が完全一致するペア (id_a, id_b, heights) を返す。"""
    map_a: Dict[Tuple[int, ...], List[str]] = {}
    for rec in records_a:
        key = tuple(rec.heights)
        map_a.setdefault(key, []).append(rec.course_id)

    duplicates: List[Tuple[str, str, Tuple[int, ...]]] = []
    for rec_b in records_b:
        key = tuple(rec_b.heights)
        if key in map_a:
            for id_a in map_a[key]:
                duplicates.append((id_a, rec_b.course_id, key))
    return duplicates


def to_sampler_pool(records: Sequence[CourseRecord]) -> List[Dict]:
    """CourseRecord の列を flappy_exp.samplers.CourseSampler の pool 引数形式へ変換する。"""
    return [
        {"course_id": rec.course_id, "heights": list(rec.heights)}
        for rec in records
    ]


def to_eval_set_dict(
    records: Sequence[CourseRecord],
    *,
    set_version: str = "P-v1",
    set_name: Optional[str] = None,
    purpose: Optional[str] = None,
) -> Dict:
    """CourseRecord の列を flappy_exp.evaluate.load_eval_set 互換の dict 形式へ変換する。"""
    if not records:
        raise ValueError("records が空です")
    resolved_name = set_name or records[0].set_name
    resolved_purpose = purpose or records[0].purpose
    return {
        "set_name": resolved_name,
        "set_version": set_version,
        "purpose": resolved_purpose,
        "courses": [
            {
                "course_id": rec.course_id,
                "heights": list(rec.heights),
                "length": rec.length,
                "pipe_gap": rec.pipe_gap,
                "rule_version": rec.rule_version,
                "rng_purpose": rec.rng_purpose,
                "rng_seed": rec.rng_seed,
                "edited_pipe_ids": list(rec.edited_pipe_ids),
                "adjacent_diffs": list(rec.adjacent_diffs),
                "passability_verified": rec.passability_verified,
                "verification_gap": rec.verification_gap,
                "steps_to_goal": rec.steps_to_goal,
            }
            for rec in records
        ],
    }


def save_eval_set_json(
    records: Sequence[CourseRecord],
    path: str | Path,
    *,
    set_version: str = "P-v1",
    set_name: Optional[str] = None,
    purpose: Optional[str] = None,
) -> None:
    """flappy_exp.evaluate.load_eval_set で直接読み込める JSON ファイルとして保存する。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = to_eval_set_dict(
        records, set_version=set_version, set_name=set_name, purpose=purpose
    )
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def sample_normal_course_heights(
    rng,
    length: int = 20,
    *,
    pipe_gap: int = 100,
    max_attempts: int = 200,
) -> Tuple[int, ...]:
    """flappy_exp.samplers.CourseSampler(normal_generator=...) 用の正式な通常コース生成器。

    np.random.Generator と random.Random の両方を受け付け、100〜170px の8段階から
    独立に選んだうえで、通過可能性チェッカーを通過した高さ列のみを返す。
    """
    if length < 1:
        raise ValueError("length は 1 以上を指定してください")
    for _ in range(max_attempts):
        if hasattr(rng, "choice") and hasattr(rng, "integers"):
            # numpy.random.Generator
            heights = tuple(int(x) for x in rng.choice(NORMAL_HEIGHTS, size=length))
        else:
            # random.Random
            heights = tuple(int(rng.choice(NORMAL_HEIGHTS)) for _ in range(length))
        res = check_course_passability(heights, pipe_gap=pipe_gap)
        if res.passable:
            return heights
    raise CourseGenerationError(
        f"通常コース（length={length}）が上限 {max_attempts} 回以内に生成できませんでした"
    )
