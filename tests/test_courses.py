"""通常コース・編集コース生成器の検証テスト（Day 1 夕方 ステップ4）。"""

import pytest

from flappy_exp.courses import (
    EDIT_HEIGHTS,
    NORMAL_HEIGHTS,
    CourseGenerationError,
    find_duplicate_heights,
    generate_course_set,
    load_courses_jsonl,
    save_courses_jsonl,
)
from flappy_exp.passability import replay_actions_in_env


def test_generate_normal_courses():
    """通常コースが 100〜170px の8段階で構成され、実環境再生がすべて成功する。"""
    records, stats = generate_course_set(
        count=5,
        mode="normal",
        length=20,
        set_name="test_normal",
        purpose="unit_test",
        rng_purpose="test_normal_rng",
        rng_seed=1001,
    )
    assert len(records) == 5
    assert stats.generated_count == 5

    for rec in records:
        assert rec.length == 20
        assert len(rec.heights) == 20
        assert rec.edited_pipe_ids == []
        assert len(rec.adjacent_diffs) == 19
        assert all(h in NORMAL_HEIGHTS for h in rec.heights)
        assert rec.passability_verified is True

        replay = replay_actions_in_env(rec.heights, rec.verified_actions, pipe_gap=100)
        assert replay["success"]
        assert replay["score"] == 20


def test_generate_edited_courses_constraints_and_replay():
    """編集コースが規則（位置除外・本数k・直前差80px以上・90px通過＆100px再生）をすべて満たす。"""
    records, stats = generate_course_set(
        count=5,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="test_edited",
        purpose="unit_test",
        rng_purpose="test_edited_rng",
        rng_seed=2002,
    )
    assert len(records) == 5
    assert stats.generated_count == 5
    print(
        f"\n[生成統計] 5本生成: 総試行={stats.total_attempts}, "
        f"棄却={stats.rejected_attempts}, 所要時間={stats.elapsed_sec:.2f}s"
    )

    for rec in records:
        assert rec.length == 20
        assert len(rec.heights) == 20
        # 異なる3本が編集されていること
        assert len(rec.edited_pipe_ids) == 3
        assert len(set(rec.edited_pipe_ids)) == 3
        # 最初の3本(0,1,2)と最後の1本(19)が除外されていること
        assert all(3 <= pid <= 18 for pid in rec.edited_pipe_ids)
        # 編集された土管は 50〜250px の10px刻みで、直前との高さ差が 80px 以上
        for pid in rec.edited_pipe_ids:
            assert rec.heights[pid] in EDIT_HEIGHTS
            assert abs(rec.heights[pid] - rec.heights[pid - 1]) >= 80
        # 未編集の土管は通常8段階のまま
        for pid in range(20):
            if pid not in rec.edited_pipe_ids:
                assert rec.heights[pid] in NORMAL_HEIGHTS

        # 90px と 100px の両方で成功操作が実環境を通過すること
        replay_90 = replay_actions_in_env(rec.heights, rec.verified_actions, pipe_gap=90)
        replay_100 = replay_actions_in_env(rec.heights, rec.verified_actions, pipe_gap=100)
        assert replay_90["success"] and replay_90["score"] == 20
        assert replay_100["success"] and replay_100["score"] == 20


def test_save_load_and_duplicate_check(tmp_path):
    """JSONL 保存・読込と、セット間の同一高さ列チェックが正しく動作する。"""
    recs_a, _ = generate_course_set(
        count=3,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="pool_a",
        purpose="unit_test",
        rng_purpose="rng_a",
        rng_seed=3003,
    )
    recs_b, _ = generate_course_set(
        count=3,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="pool_b",
        purpose="unit_test",
        rng_purpose="rng_b",
        rng_seed=4004,
    )

    out_file = tmp_path / "courses.jsonl"
    save_courses_jsonl(recs_a, out_file)
    loaded = load_courses_jsonl(out_file)
    assert loaded == recs_a

    # 別seedの2セット間では重複0件
    assert find_duplicate_heights(loaded, recs_b) == []
    # 同一セット同士なら3件すべて重複検出
    assert len(find_duplicate_heights(loaded, recs_a)) == 3


def test_max_attempts_stops_cleanly():
    """通過不可能な無理な設定を与えたとき、無限ループせず上限回数で停止する。"""
    with pytest.raises(CourseGenerationError):
        generate_course_set(
            count=1,
            mode="edited",
            length=20,
            num_edits=15,
            set_name="impossible_test",
            purpose="unit_test",
            rng_purpose="rng_imp",
            rng_seed=5005,
            narrow_gap=30,
            max_attempts_per_course=3,
        )


def test_integration_with_samplers_and_evaluate(tmp_path):
    """生成したコース集が A の CourseSampler および load_eval_set とそのまま連携できる。"""
    from flappy_exp.courses import (
        sample_normal_course_heights,
        save_eval_set_json,
        to_sampler_pool,
    )
    from flappy_exp.evaluate import load_eval_set
    from flappy_exp.samplers import CourseSampler, SampledCourseEnv

    recs, _ = generate_course_set(
        count=3,
        mode="edited",
        length=20,
        num_edits=3,
        set_name="P2-train-test",
        purpose="integration",
        rng_purpose="int_rng",
        rng_seed=9090,
    )

    # 1. CourseSampler + normal_generator 連携
    pool = to_sampler_pool(recs)
    sampler = CourseSampler(
        condition="C",
        seed=0,
        length=20,
        pool=pool,
        pool_name="P2-train-test",
        normal_generator=sample_normal_course_heights,
        stream="test_stream",
    )
    env = SampledCourseEnv(sampler)
    obs, info = env.reset(seed=42)
    assert info["course_source"] in ("normal", "pool")
    assert len(obs) == 12

    # 2. load_eval_set 連携
    eval_json = tmp_path / "P2-train-test.json"
    save_eval_set_json(recs, eval_json, set_version="P-v1")
    eval_set = load_eval_set(eval_json)
    assert eval_set.set_name == "P2-train-test"
    assert eval_set.set_version == "P-v1"
    assert len(eval_set.courses) == 3
