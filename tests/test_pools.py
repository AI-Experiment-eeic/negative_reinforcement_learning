"""並列コース生成とB/Cプール選抜のユニットテスト。"""

from __future__ import annotations

from flappy_exp.pools import (
    CandidateEvaluation,
    generate_course_set_parallel,
    select_bc_pools,
)
from flappy_exp.samplers import CourseSampler


def test_parallel_generation_deterministic_and_unique():
    """並列生成はワーカー数に関わらず同じ結果になり、重複を排除する。"""
    recs1, stats1 = generate_course_set_parallel(
        count=4,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="cand_test",
        purpose="pool_candidate",
        rng_purpose="test_parallel",
        rng_seed=777,
        workers=1,
    )
    recs2, _ = generate_course_set_parallel(
        count=4,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="cand_test",
        purpose="pool_candidate",
        rng_purpose="test_parallel",
        rng_seed=777,
        workers=2,
    )
    assert len(recs1) == 4
    assert stats1["duplicates_skipped"] == 0
    assert [r.heights for r in recs1] == [r.heights for r in recs2]
    assert len({tuple(r.heights) for r in recs1}) == 4


def test_select_bc_pools_ranking_and_sampler_compatibility():
    """B用プールは失敗・低通過順、C用プールは成功・高通過順で選抜され CourseSampler に渡せる。"""
    recs, _ = generate_course_set_parallel(
        count=6,
        mode="normal",
        length=20,
        set_name="cand_s0",
        purpose="pool_candidate",
        rng_purpose="test_select",
        rng_seed=888,
        workers=2,
    )
    # 意図的に異なるスコアを与える
    evals = [
        CandidateEvaluation("cand_s0_0000", passed=2, completed=0, steps=40, end_reason="collision", collision_cause="pipe_upper", collision_pipe_id=2),
        CandidateEvaluation("cand_s0_0001", passed=20, completed=1, steps=310, end_reason="success", collision_cause="", collision_pipe_id=None),
        CandidateEvaluation("cand_s0_0002", passed=5, completed=0, steps=90, end_reason="collision", collision_cause="ground", collision_pipe_id=None),
        CandidateEvaluation("cand_s0_0003", passed=20, completed=1, steps=295, end_reason="success", collision_cause="", collision_pipe_id=None),
        CandidateEvaluation("cand_s0_0004", passed=14, completed=0, steps=220, end_reason="collision", collision_cause="pipe_lower", collision_pipe_id=14),
        CandidateEvaluation("cand_s0_0005", passed=19, completed=0, steps=280, end_reason="collision", collision_cause="pipe_upper", collision_pipe_id=19),
    ]

    pool_b, pool_c, summary = select_bc_pools(recs, evals, pool_size=2)
    assert [r.course_id for r in pool_b] == ["cand_s0_0000", "cand_s0_0002"]
    assert [r.course_id for r in pool_c] == ["cand_s0_0003", "cand_s0_0001"]
    assert summary["candidate_completed_count"] == 2

    # Aの CourseSampler にそのまま渡せることを確認
    from flappy_exp.courses import to_sampler_pool

    sampler_b = CourseSampler(condition="B", seed=0, pool=to_sampler_pool(pool_b), pool_name="B_seed0")
    sampler_c = CourseSampler(condition="C", seed=0, pool=to_sampler_pool(pool_c), pool_name="C_seed0")
    assert sampler_b.sample().source in ("normal", "pool")
    assert sampler_c.sample().source in ("normal", "pool")
