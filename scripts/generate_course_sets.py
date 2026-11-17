"""予備セット（P1, P2-train, P2-test）および学習曲線用セット（M）の一括生成スクリプト（担当C）。

仕様：
- P1       : 100本, 長さ20, 通常（100〜170px, 10px刻み）
- P2-train : 100本, 長さ20, 編集3本（最初3本・最後1本除外, 直前差>=80px, 90px安全余裕＋100px実再生）
- P2-test  : 100本, 長さ50, 編集10本（同上）
- M        :  20本, 長さ50, 編集10本（同上）

全セットで乱数用途・シードを分離し、生成後に全セット間（および各セット内）で
同一高さ列の重複が 0 件であることを検査して JSONL と manifest.json を出力する。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

# リポジトリルートをパスに追加（python scripts/generate_course_sets.py での直接実行対応）
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flappy_exp.courses import (
    DEFAULT_RULE_VERSION,
    CourseRecord,
    find_duplicate_heights,
    generate_course_set,
    save_courses_jsonl,
)


@dataclass(frozen=True)
class SetSpec:
    set_name: str
    filename: str
    purpose: str
    mode: str
    count: int
    length: int
    num_edits: int
    rng_purpose: str
    rng_seed: int


DEFAULT_SPECS: List[SetSpec] = [
    SetSpec(
        set_name="P1",
        filename="P1.jsonl",
        purpose="train_normal",
        mode="normal",
        count=100,
        length=20,
        num_edits=0,
        rng_purpose="preliminary_P1_normal_train",
        rng_seed=10101,
    ),
    SetSpec(
        set_name="P2-train",
        filename="P2-train.jsonl",
        purpose="train_edited",
        mode="edited",
        count=100,
        length=20,
        num_edits=3,
        rng_purpose="preliminary_P2_edited_train",
        rng_seed=20202,
    ),
    SetSpec(
        set_name="P2-test",
        filename="P2-test.jsonl",
        purpose="eval_edited",
        mode="edited",
        count=100,
        length=50,
        num_edits=10,
        rng_purpose="preliminary_P2_edited_test",
        rng_seed=30303,
    ),
    SetSpec(
        set_name="M",
        filename="M.jsonl",
        purpose="learning_curve_edited",
        mode="edited",
        count=20,
        length=50,
        num_edits=10,
        rng_purpose="learning_curve_M_edited",
        rng_seed=40404,
    ),
]


def check_internal_duplicates(records: Sequence[CourseRecord]) -> List[tuple[str, str]]:
    """単一セット内部で同一の高さ列を持つコースペアを返す。"""
    seen: Dict[tuple[int, ...], str] = {}
    dups: List[tuple[str, str]] = []
    for rec in records:
        key = tuple(rec.heights)
        if key in seen:
            dups.append((seen[key], rec.course_id))
        else:
            seen[key] = rec.course_id
    return dups


def run_generation(
    output_dir: Path,
    specs: Sequence[SetSpec] = DEFAULT_SPECS,
    *,
    scale_counts: float = 1.0,
    max_attempts_per_course: int = 300,
) -> Dict:
    """指定された全セットを生成・重複検査し、JSONL と manifest.json を保存する。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_sets: Dict[str, List[CourseRecord]] = {}
    summary_list: List[Dict] = []
    total_t0 = time.perf_counter()

    for spec in specs:
        target_count = max(1, int(round(spec.count * scale_counts)))
        print(
            f"[{spec.set_name}] 生成開始: count={target_count}, length={spec.length}, "
            f"mode={spec.mode}, num_edits={spec.num_edits}, seed={spec.rng_seed}"
        )
        records, stats = generate_course_set(
            count=target_count,
            mode=spec.mode,
            length=spec.length,
            num_edits=spec.num_edits,
            set_name=spec.set_name,
            purpose=spec.purpose,
            rng_purpose=spec.rng_purpose,
            rng_seed=spec.rng_seed,
            rule_version=DEFAULT_RULE_VERSION,
            max_attempts_per_course=max_attempts_per_course,
        )

        # セット内部の重複検査
        internal_dups = check_internal_duplicates(records)
        if internal_dups:
            raise RuntimeError(
                f"{spec.set_name} 内部で重複コースが検出されました: {internal_dups}"
            )

        out_path = output_dir / spec.filename
        save_courses_jsonl(records, out_path)
        generated_sets[spec.set_name] = records

        all_diffs = [abs(d) for r in records for d in r.adjacent_diffs]
        edited_diffs = [
            abs(r.heights[pid] - r.heights[pid - 1])
            for r in records
            for pid in r.edited_pipe_ids
        ]
        summary_entry = {
            "set_name": spec.set_name,
            "file": spec.filename,
            "purpose": spec.purpose,
            "mode": spec.mode,
            "count": len(records),
            "length": spec.length,
            "num_edits": spec.num_edits,
            "rng_purpose": spec.rng_purpose,
            "rng_seed": spec.rng_seed,
            "rule_version": DEFAULT_RULE_VERSION,
            "total_attempts": stats.total_attempts,
            "rejected_attempts": stats.rejected_attempts,
            "elapsed_sec": round(stats.elapsed_sec, 3),
            "mean_steps_to_goal": round(
                sum(r.steps_to_goal for r in records) / len(records), 2
            ),
            "max_abs_adjacent_diff": max(all_diffs) if all_diffs else 0,
            "min_edited_abs_diff": min(edited_diffs) if edited_diffs else None,
        }
        summary_list.append(summary_entry)
        print(
            f"[{spec.set_name}] 完了: {len(records)}本生成 (試行={stats.total_attempts}, "
            f"棄却={stats.rejected_attempts}, 所要={stats.elapsed_sec:.2f}s) -> {out_path}"
        )

    # 全セット間のクロス重複検査
    set_names = list(generated_sets.keys())
    cross_duplicates: List[Dict] = []
    for i in range(len(set_names)):
        for j in range(i + 1, len(set_names)):
            a_name, b_name = set_names[i], set_names[j]
            dups = find_duplicate_heights(
                generated_sets[a_name], generated_sets[b_name]
            )
            if dups:
                cross_duplicates.append(
                    {"set_a": a_name, "set_b": b_name, "count": len(dups)}
                )

    if cross_duplicates:
        raise RuntimeError(f"セット間で同一コースが検出されました: {cross_duplicates}")

    total_elapsed = round(time.perf_counter() - total_t0, 3)
    manifest = {
        "rule_version": DEFAULT_RULE_VERSION,
        "total_elapsed_sec": total_elapsed,
        "cross_set_duplicates": 0,
        "sets": summary_list,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n全セット生成・重複ゼロ検証完了（合計所要時間: {total_elapsed:.2f}s）")
    print(f"マニフェスト保存先: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flappy Bird 実験用コースセット（P1, P2-train, P2-test, M）を生成する"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "courses",
        help="出力先ディレクトリ（既定: data/courses）",
    )
    parser.add_argument(
        "--scale-counts",
        type=float,
        default=1.0,
        help="本数スケーリング係数（テスト用。本番は 1.0）",
    )
    args = parser.parse_args()
    run_generation(args.output_dir, scale_counts=args.scale_counts)


if __name__ == "__main__":
    main()
