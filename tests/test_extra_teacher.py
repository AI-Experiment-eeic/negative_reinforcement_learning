"""追加検証「作問AI」（flappy_extra）の試験。本実験の部品は変えない。"""

import numpy as np
import pytest

from flappy_exp.runner import gap_controller, run_course
from flappy_exp.samplers import purpose_rng
from flappy_extra.encounters import FAILURE_TYPES, OUTCOMES, classify_failure, fly
from flappy_extra.features import N_FEATURES, diff_bin, feature_names, pipe_features
from flappy_extra.generator import _teacher_order, generate, sample_edited_heights
from flappy_extra.model import FailureModel, auc, encounters_to_xy

COURSE = [120, 150, 100, 170, 130] * 4


# ------------------------------------------------------------ ① 記録
def test_fly_success_records_every_pipe_as_pass():
    f = fly(COURSE, gap_controller(10), course_id="c")
    assert f.end_reason == "success" and f.passed == 20
    assert [e.pipe_id for e in f.encounters] == list(range(20))
    assert {e.outcome for e in f.encounters} == {"pass"}
    assert f.window == [] and f.failure_type is None


def test_fly_ground_crash_is_attributed_but_not_official():
    f = fly(COURSE, lambda o, i: 0, course_id="c")
    assert f.collision_cause == "ground" and f.collision_pipe_id is None  # 公式の記録は空のまま
    assert f.attributed_pipe_id == 0
    assert f.failure_type == "fall_late"
    (e,) = f.encounters
    assert e.pipe_id == 0 and e.outcome == "fall_late" and not e.official_collision
    assert len(f.window) == 30 and all(fr["action"] == 0 for fr in f.window)


def test_fly_pipe_crash_matches_runner():
    for policy in (lambda o, i: 1, gap_controller(0)):
        f = fly(COURSE, policy, course_id="c")
        r = run_course(COURSE, policy)
        assert (f.end_reason, f.passed, f.collision_cause, f.collision_pipe_id, f.steps) == (
            r["end_reason"], r["passed"], r["collision_cause"], r["collision_pipe_id"], r["steps"])
        last = f.encounters[-1]
        assert last.pipe_id == r["collision_pipe_id"] and last.official_collision
        assert last.outcome in FAILURE_TYPES
        assert [e.outcome for e in f.encounters[:-1]] == ["pass"] * (len(f.encounters) - 1)


def test_classify_failure_rules():
    fr = lambda a, v: {"action": a, "vel": v}  # noqa: E731
    assert classify_failure("pipe_upper", [fr(1, -9)]) == "head_rising"
    assert classify_failure("pipe_upper", [fr(0, 3)]) == "head_high"
    assert classify_failure("pipe_lower", [fr(0, 5)] * 12) == "fall_late"
    assert classify_failure("ground", [fr(1, -9)] + [fr(0, 5)] * 8) == "fall_short"
    assert classify_failure("ground", [fr(1, -9)] + [fr(0, 5)] * 9) == "fall_late"
    assert classify_failure("unknown", [fr(0, 0)]) == "other"


# ------------------------------------------------------------ ③ 特徴量とモデル
def test_features_one_hot_and_names():
    assert len(feature_names()) == N_FEATURES
    x = pipe_features([100, 100, 200, 110], 3)  # d1=-90（大きな上り）, d2=+100（大きな下り）, 高さ通常
    assert x.sum() == 5
    names = [n for n, v in zip(feature_names(), x) if v]
    assert names == ["d1_up_big", "d2_down_big", "top_normal", "d2_down_big*d1_up_big", "d1_up_big*top_normal"]
    assert [diff_bin(d) for d in (-80, -79, -30, 29, 30, 79, 80)] == [0, 1, 2, 2, 3, 3, 4]


def test_model_learns_planted_weakness():
    """「大きな下りの土管で fall_late」という弱点を埋め込んだデータから、それを学べる。"""
    rng = np.random.default_rng(0)
    courses, encs = {}, []
    from flappy_extra.encounters import Encounter
    for i in range(300):
        h, _ = sample_edited_heights(rng, 20, 3)
        cid = f"c{i}"
        courses[cid] = h
        for k in range(20):
            d1 = h[k] - h[k - 1] if k else 0
            if d1 >= 80 and rng.random() < 0.8:
                encs.append(Encounter(cid, k, h[k], "fall_late"))
                break
            encs.append(Encounter(cid, k, h[k], "pass"))
    X, y, dropped = encounters_to_xy(encs, courses)
    m = FailureModel().fit(X, y, iters=1500)
    assert dropped == 0
    down = m.predict_proba(pipe_features([150, 150, 150, 250], 3)[None])[0]
    flat = m.predict_proba(pipe_features([150, 150, 150, 150], 3)[None])[0]
    assert down[OUTCOMES.index("fall_late")] > 0.6 > 0.1 > flat[OUTCOMES.index("fall_late")]
    hard = m.course_risk([150] * 10 + [250] + [150] * 9)
    easy = m.course_risk([150] * 20)
    assert hard["expected_passed"] < easy["expected_passed"]
    assert hard["dominant_type"] == "fall_late"
    assert abs(sum(hard["expected_by_type"].values()) - hard["fail_prob"]) < 1e-9


def test_model_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    X = (rng.random((50, N_FEATURES)) < 0.2).astype(float)
    y = rng.integers(0, len(OUTCOMES), 50)
    m = FailureModel().fit(X, y, iters=50)
    m.save(tmp_path / "m.json")
    m2 = FailureModel.load(tmp_path / "m.json")
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))


def test_auc():
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5


# ------------------------------------------------------------ ④ 生成
def test_sample_edited_heights_follows_main_rule():
    rng = purpose_rng(0, "test")
    for _ in range(200):
        h, ids = sample_edited_heights(rng, 20, 3)
        assert len(h) == 20 and len(ids) == 3 and all(3 <= i <= 18 for i in ids)
        for k in range(20):
            if k in ids:
                assert 50 <= h[k] <= 250 and h[k] % 10 == 0 and abs(h[k] - h[k - 1]) >= 80
            else:
                assert 100 <= h[k] <= 170


def test_teacher_order_keeps_type_quota():
    cands = [{"predicted_difficulty": 1 - i / 100, "dominant_type": "fall_late"} for i in range(50)]
    cands += [{"predicted_difficulty": 0.1 - i / 1000, "dominant_type": "head_high"} for i in range(5)]
    order = _teacher_order(cands, count=10, min_share=0.2)
    head = order[:4]
    assert sum(c["dominant_type"] == "head_high" for c in head) == 2  # 難しさが低くても 2 本は確保
    assert order[4]["predicted_difficulty"] < head[0]["predicted_difficulty"]


@pytest.mark.parametrize("mode", ["random", "teacher"])
def test_generate_is_verified_new_and_deterministic(mode):
    rng_model = np.random.default_rng(2)
    m = FailureModel().fit((rng_model.random((80, N_FEATURES)) < 0.2).astype(float),
                           rng_model.integers(0, len(OUTCOMES), 80), iters=50)
    forbidden_h, _ = sample_edited_heights(purpose_rng(5, "g"), 20, 3)
    kw = dict(count=2, model=m, candidates_per_course=5, forbidden={forbidden_h}, workers=1)
    a, sa = generate(mode, rng=purpose_rng(5, "g"), **kw)
    b, _ = generate(mode, rng=purpose_rng(5, "g"), **kw)
    assert [c["heights"] for c in a] == [c["heights"] for c in b]
    assert sa["duplicates_skipped"] >= 1  # 同じ乱数の最初の候補は禁止集合にあるので飛ばす
    for c in a:
        assert tuple(c["heights"]) != forbidden_h
        assert c["verified_actions"] and c["source"] == mode
        r = run_course(c["heights"], lambda o, i, it=iter(c["verified_actions"]): next(it))
        assert r["completed"]  # 確認で得た操作列で、元の 100px 環境を完走できる


# ------------------------------------------------------------ 条件D・B'の出題（fresh）
def _two_samplers():
    from flappy_extra.fresh import FreshCourseSampler, FreshQueue

    def courses(tag):
        made = []

        def refill(n):
            new = [{"course_id": f"{tag}{len(made) + i}", "heights": [130] * 20} for i in range(n)]
            made.extend(new)
            return new
        return refill

    qa, qb = FreshQueue(refill=courses("a"), refill_size=3), FreshQueue(refill=courses("b"), refill_size=5)
    return (FreshCourseSampler(queue=qa, seed=7, stream="env0"), qa), (FreshCourseSampler(queue=qb, seed=7, stream="env0"), qb)


def test_fresh_sampler_matches_between_conditions_except_fresh_courses():
    """同じ seed の D と B' では、通常か新規かの決定と、通常コースの高さが完全に一致する。"""
    (sa, qa), (sb, qb) = _two_samplers()
    a = [sa.sample() for _ in range(40)]
    b = [sb.sample() for _ in range(40)]
    assert [x.source for x in a] == [x.source for x in b]
    assert [x.heights for x in a if x.source == "normal"] == [x.heights for x in b if x.source == "normal"]
    fresh = [x.course_id for x in a if x.source == "pool"]
    assert 5 < len(fresh) < 35 and len(set(fresh)) == len(fresh)  # 新しいコースは 1 回ずつ
    assert qa.on_demand_refills >= 2 and len(qa.used) == len(fresh)


def test_fresh_sampler_normal_courses_equal_main_sampler():
    """通常コースは本実験の CourseSampler（条件B）と同じ乱数列から作られる。"""
    from flappy_exp.samplers import CourseSampler

    (sa, _), _ = _two_samplers()
    main = CourseSampler(condition="B", seed=7, pool=[{"course_id": "p", "heights": [130] * 20}], pool_name="p",
                         stream="env0")
    a = [sa.sample() for _ in range(30)]
    m = [main.sample() for _ in range(30)]
    assert [x.source for x in a] == [x.source for x in m]
    assert [x.heights for x in a if x.source == "normal"] == [x.heights for x in m if x.source == "normal"]


def test_fresh_queue_drain_and_empty_error():
    from flappy_extra.fresh import FreshQueue

    q = FreshQueue()
    q.extend([{"course_id": "x", "heights": [130] * 20}] * 2)
    assert q.drain() == 2 and len(q) == 0
    with pytest.raises(RuntimeError):
        q.pop()
