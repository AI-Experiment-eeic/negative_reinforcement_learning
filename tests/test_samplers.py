"""工程5の確認：コースの出し分け（プール選択率・追跡・エピソード数とステップ数）。"""

import collections

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from flappy_exp.runner import gap_controller
from flappy_exp.samplers import (
    NORMAL_TOPS,
    CourseSampler,
    SampledCourseEnv,
    generate_normal_course,
    purpose_rng,
)


def make_pool(n=200, length=20, seed=0, prefix="cand"):
    rng = np.random.default_rng(seed)
    return [
        {"course_id": f"{prefix}{i:04d}", "heights": [int(x) for x in rng.integers(5, 26, size=length) * 10]}
        for i in range(n)
    ]


def test_purpose_rng_separates_purposes_and_is_reproducible():
    a1 = purpose_rng(0, "train_mix").random(5)
    a2 = purpose_rng(0, "train_mix").random(5)
    b = purpose_rng(0, "train_normal_course").random(5)
    c = purpose_rng(1, "train_mix").random(5)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, b) and not np.array_equal(a1, c)


def test_normal_course_uses_eight_levels_independently():
    rng = purpose_rng(0, "test")
    xs = np.array([generate_normal_course(rng, 20) for _ in range(2000)]).ravel()
    assert set(xs) == set(NORMAL_TOPS)
    freq = np.array([np.mean(xs == t) for t in NORMAL_TOPS])
    assert np.all(np.abs(freq - 1 / 8) < 0.01)


def test_official_normal_generator_matches_c_verified_generator():
    """学習用の通常コース生成器（確認なし）は、C の確認付き生成器と同じ高さ列を出す。

    同じ乱数状態から始めれば、C の生成器は 1 回目で確認に合格し、同じ列を返す。
    つまり両者の違いは「確認するかどうか」だけである。
    """
    from flappy_exp.courses import sample_normal_course_heights

    rng_a, rng_c = purpose_rng(7, "equivalence"), purpose_rng(7, "equivalence")
    for _ in range(5):
        assert generate_normal_course(rng_a, 20) == sample_normal_course_heights(rng_c, 20)


def test_sampler_uses_official_normal_generator_by_default():
    s = CourseSampler(condition="A", seed=0)
    assert s._normal_generator is generate_normal_course


def test_condition_A_never_uses_pool():
    s = CourseSampler(condition="A", seed=0)
    specs = [s.sample() for _ in range(1000)]
    assert all(sp.source == "normal" and sp.pool_name is None for sp in specs)
    assert len({sp.course_id for sp in specs}) == 1000  # 毎回新しいコース ID
    assert all(len(sp.heights) == 20 for sp in specs)
    with pytest.raises(ValueError):
        CourseSampler(condition="A", seed=0, pool=make_pool(), pool_name="x")


@pytest.mark.parametrize("condition", ["B", "C"])
def test_pool_rate_is_about_half_and_traceable(condition):
    pool = make_pool()
    s = CourseSampler(condition=condition, seed=3, pool=pool, pool_name=f"{condition}_seed3")
    n = 20000
    specs = [s.sample() for _ in range(n)]
    from_pool = [sp for sp in specs if sp.source == "pool"]
    rate = len(from_pool) / n
    # 二項分布の標準偏差は約 0.0035。±0.02 は約 5.6σ
    assert abs(rate - 0.5) < 0.02, rate

    # プール名とコース ID から元のコースを追える
    by_id = {p["course_id"]: tuple(p["heights"]) for p in pool}
    for sp in from_pool:
        assert sp.pool_name == f"{condition}_seed3"
        assert by_id[sp.course_id] == sp.heights

    # プール内は一様に選ばれ、繰り返し選ばれてよい
    cnt = collections.Counter(sp.course_id for sp in from_pool)
    assert len(cnt) == len(pool)
    expected = len(from_pool) / len(pool)
    chi2 = sum((c - expected) ** 2 / expected for c in cnt.values())
    assert chi2 < 280  # 自由度 199 の χ² の 99.9％点（約 270）よりやや緩い

    # 通常コースは毎回新しく生成される
    normals = [sp for sp in specs if sp.source == "normal"]
    assert len({sp.course_id for sp in normals}) == len(normals)
    assert all(set(sp.heights) <= set(NORMAL_TOPS) for sp in normals)


def test_same_seed_same_sequence_and_streams_differ():
    pool = make_pool()
    seq = lambda **kw: [s.course_id for s in (lambda smp: [smp.sample() for _ in range(300)])(
        CourseSampler(condition="C", seed=1, pool=pool, pool_name="C1", **kw))]
    assert seq() == seq()
    assert seq(stream="env0") != seq(stream="env1")


def test_sampler_rejects_bad_pools():
    with pytest.raises(ValueError):
        CourseSampler(condition="B", seed=0)  # プールなし
    with pytest.raises(ValueError):
        CourseSampler(condition="B", seed=0, pool=make_pool(), pool_name=None)
    with pytest.raises(ValueError):
        CourseSampler(condition="B", seed=0, pool=make_pool(length=19), pool_name="p")  # 長さ違い
    dup = make_pool(3) + make_pool(1)
    with pytest.raises(ValueError):
        CourseSampler(condition="B", seed=0, pool=dup, pool_name="p")  # ID 重複
    bad = make_pool(2)
    bad[1]["heights"][5] = 260
    with pytest.raises(ValueError):
        CourseSampler(condition="B", seed=0, pool=bad, pool_name="p")  # 範囲外
    with pytest.raises(ValueError):
        CourseSampler(condition="D", seed=0)


def test_sampled_env_passes_gymnasium_checker():
    env = SampledCourseEnv(CourseSampler(condition="B", seed=0, pool=make_pool(), pool_name="p"))
    check_env(env, skip_render_check=True)


def test_sampled_env_counts_episodes_and_steps_by_source():
    env = SampledCourseEnv(CourseSampler(condition="C", seed=7, pool=make_pool(), pool_name="C7"))
    policy = gap_controller()
    manual = {"normal": {"episodes": 0, "steps": 0, "completed": 0},
              "pool": {"episodes": 0, "steps": 0, "completed": 0}}
    for _ in range(300):
        obs, info = env.reset()
        src = info["course_source"]
        assert info["course_id"] and (info["pool_name"] == "C7") == (src == "pool")
        manual[src]["episodes"] += 1
        while True:
            obs, r, term, trunc, info = env.step(policy(obs, info))
            assert info["course_source"] == src
            manual[src]["steps"] += 1
            if term or trunc:
                manual[src]["completed"] += int(info["completed"])
                break
    assert env.get_counts() == manual
    assert manual["normal"]["episodes"] + manual["pool"]["episodes"] == 300
    # 観測は 12 個のまま（区分を加えていない）
    assert obs.shape == (12,)


def test_reset_with_seed_restarts_course_sequence():
    def ids(first_seed):
        env = SampledCourseEnv(CourseSampler(condition="B", seed=2, pool=make_pool(), pool_name="p"))
        out = [env.reset(seed=first_seed)[1]["course_id"]]
        out += [env.reset()[1]["course_id"] for _ in range(50)]
        return out

    assert ids(11) == ids(11)
    assert ids(11) != ids(12)


def test_sampled_env_rejects_external_course():
    env = SampledCourseEnv(CourseSampler(condition="A", seed=0))
    with pytest.raises(ValueError):
        env.reset(options={"course": [100] * 20})
