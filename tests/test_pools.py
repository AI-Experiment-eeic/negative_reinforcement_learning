"""並列コース生成と B/C プール選抜（計画書 第4章仕様）のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

from flappy_exp.courses import DEFAULT_RULE_VERSION, generate_edited_course
from flappy_exp.pools import (
    evaluate_candidates_with_policy,
    generate_course_set_parallel,
    save_sampler_pool_json,
    select_bc_pools,
)
from flappy_exp.samplers import CourseSampler


def test_parallel_generation_deterministic_and_unique() -> None:
    recs1, stats1 = generate_course_set_parallel(
        count=12,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="cand_test",
        purpose="pool_candidate",
        rng_purpose="test_parallel",
        rng_seed=12345,
        workers=2,
        chunk_size=4,
    )
    recs2, stats2 = generate_course_set_parallel(
        count=12,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="cand_test",
        purpose="pool_candidate",
        rng_purpose="test_parallel",
        rng_seed=12345,
        workers=4,
        chunk_size=3,
    )
    assert len(recs1) == 12
    assert [r.heights for r in recs1] == [r.heights for r in recs2]
    assert [r.course_id for r in recs1] == [f"cand_test_{i:04d}" for i in range(12)]
    assert len({tuple(r.heights) for r in recs1}) == 12
    assert stats1["rule_version"] == DEFAULT_RULE_VERSION


def test_evaluate_candidates_with_dict_run_course_and_select_bc_pools(tmp_path: Path) -> None:
    """run_course（dict戻り値）での候補評価と、計画書第4章のB（一様）・C（苦手順＋無作為タイブレーク）選抜を検証。"""
    import random

    rng = random.Random(42)
    cands = [
        generate_edited_course(
            rng=rng,
            course_id=f"c_{i:02d}",
            set_name="cand",
            purpose="pool_candidate",
            rng_purpose="t",
            rng_seed=42,
            length=20,
            num_edits=3,
        )
        for i in range(20)
    ]

    # 実際の方策（常にフラップしない方策）で run_course の dict 戻り値を直接通す
    evals = evaluate_candidates_with_policy(cands, lambda obs, info: 0)
    assert len(evals) == 20
    assert all(isinstance(e.passed, int) and e.passed >= 0 for e in evals)

    # 選抜ロジックの検証（B: 一様無作為5本、C: passed 少ない順5本、B/C重複許容、決定論的再現）
    pool_b1, pool_c1, summary1 = select_bc_pools(cands, evals, pool_size=5, seed=0)
    pool_b2, pool_c2, _ = select_bc_pools(cands, evals, pool_size=5, seed=0)
    assert [r.course_id for r in pool_b1] == [r.course_id for r in pool_b2]
    assert [r.course_id for r in pool_c1] == [r.course_id for r in pool_c2]
    assert len({r.course_id for r in pool_b1}) == 5
    assert len({r.course_id for r in pool_c1}) == 5

    # C は全候補の中で passed が最小の5本を選んでいること
    eval_by_id = {e.course_id: e for e in evals}
    sorted_passed = sorted(e.passed for e in evals)
    c_passed = sorted(eval_by_id[r.course_id].passed for r in pool_c1)
    assert c_passed == sorted_passed[:5]
    assert "overlap_between_B_and_C" in summary1

    # CourseSampler 互換JSONとして保存して読み込めること
    out_b = tmp_path / "pool_B.json"
    out_c = tmp_path / "pool_C.json"
    save_sampler_pool_json(pool_b1, out_b, pool_name="pool_B_seed0", meta=summary1)
    save_sampler_pool_json(pool_c1, out_c, pool_name="pool_C_seed0", meta=summary1)

    data_b = json.loads(out_b.read_text(encoding="utf-8"))
    sampler_b = CourseSampler(condition="B", pool=data_b["courses"], pool_name=data_b["pool_name"], seed=0)
    sampled = sampler_b.sample()
    assert len(sampled.heights) == 20
