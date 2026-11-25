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


# ------------------------------------------------------------ 条件D2（改良版）
def test_features_v2_adds_position_and_keeps_v1():
    from flappy_extra.features import feature_names, n_features, pos_bin

    assert n_features("v1") == N_FEATURES == 53 and n_features("v2") == 71
    assert feature_names("v2")[:53] == feature_names("v1")
    h = [150] * 20
    assert np.array_equal(pipe_features(h, 4, "v2")[:53], pipe_features(h, 4))
    assert [pos_bin(k, 20) for k in (0, 6, 7, 13, 14, 19)] == [0, 0, 1, 1, 2, 2]
    names = [n for n, v in zip(feature_names("v2"), pipe_features([150] * 15 + [250] + [150] * 4, 15, "v2")) if v]
    assert "pos_late" in names and "d1_down_big*pos_late" in names


def _planted(version, late_only):
    """「大きな下り段差で fall_late」という弱点（late_only なら後半だけ）を埋め込んだデータでモデルを作る。"""
    from flappy_extra.encounters import Encounter
    from flappy_extra.features import pos_bin

    rng = np.random.default_rng(3)
    courses, encs = {}, []
    for i in range(400):
        h, _ = sample_edited_heights(rng, 20, 3)
        cid = f"c{i}"
        courses[cid] = h
        for k in range(20):
            weak = (h[k] - h[k - 1] if k else 0) >= 80 and (not late_only or pos_bin(k, 20) == 2)
            if weak and rng.random() < 0.7:
                encs.append(Encounter(cid, k, h[k], "fall_late"))
                break
            encs.append(Encounter(cid, k, h[k], "pass"))
    X, y, _ = encounters_to_xy(encs, courses, version)
    return FailureModel(feature_version=version).fit(X, y, iters=1500)


def test_edit_risk_does_not_favor_early_positions():
    """D1 の点数は難所が早いほど高くなるが、D2 の点数（難所ごとの落ちやすさ）は位置で変わらない。"""
    m = _planted("v1", late_only=False)
    early = [150] * 3 + [250] + [150] * 16  # 3 本目に大きな下り
    late = [150] * 15 + [250] + [150] * 4  # 15 本目に同じ下り
    assert m.course_risk(early)["difficulty"] > m.course_risk(late)["difficulty"] + 0.1
    e, l_ = m.edit_risk(early, [3]), m.edit_risk(late, [15])
    assert abs(e["edit_difficulty"] - l_["edit_difficulty"]) < 1e-9
    assert e["dominant_type"] == "fall_late"


def test_edit_risk_with_position_features_learns_late_weakness():
    """後半だけが苦手な鳥なら、位置つきの特徴量（v2）で後半の難所を難しいと判断する。"""
    m = _planted("v2", late_only=True)
    early = [150] * 3 + [250] + [150] * 16
    late = [150] * 15 + [250] + [150] * 4
    assert m.edit_risk(late, [15])["edit_difficulty"] > m.edit_risk(early, [3])["edit_difficulty"] + 0.2


def test_generate_mixed_share_order_and_determinism():
    from flappy_extra.generator import generate_mixed

    m = _planted("v2", late_only=False)
    kw = dict(count=6, random_share=0.5, model=m, forbidden=set(), candidates_per_course=4, workers=1,
              score="edit", id_prefix="Z")
    a, st = generate_mixed(rng_teacher=purpose_rng(1, "t"), rng_random=purpose_rng(1, "r"), **kw)
    b, _ = generate_mixed(rng_teacher=purpose_rng(1, "t"), rng_random=purpose_rng(1, "r"), **kw)
    assert [c["heights"] for c in a] == [c["heights"] for c in b]
    assert [c["source"] for c in a] == ["teacher", "random"] * 3
    assert st["n_teacher"] == st["n_random"] == 3 and st["teacher"]["score"] == "edit"
    assert len({tuple(c["heights"]) for c in a}) == 6 and all(c["verified_actions"] for c in a)


def test_load_forbidden_reads_every_course_file_in_data():
    """data/ 以下の全 JSONL（Cの候補の評価記録など、高さのない行を含む）を読めて、P・T・プールの高さが入る。"""
    from pathlib import Path

    from flappy_extra.generator import load_forbidden

    repo = Path(__file__).resolve().parents[1]
    paths = sorted((repo / "data").rglob("*.jsonl"))
    forb = load_forbidden(paths)
    lengths = {len(h) for h in forb}
    assert 20 in lengths and len(forb) > 1000
    if (repo / "data/main/T2.jsonl").exists():
        assert 50 in lengths


def test_target_score_prefers_moderate_edits():
    """D4：落ちる確率が target に近い難所のコースを優先し、難しすぎるものと簡単すぎるものを避ける。"""
    m = _planted("v2", late_only=False)  # 大きな下り段差で落ちやすい鳥
    rng = purpose_rng(9, "target-test")
    out, st = generate("teacher", count=5, rng=rng, model=m, candidates_per_course=10, workers=1,
                       score="target", target=0.3)
    assert st["score"] == "target" and st["target"] == 0.3
    risks = [r for c in out for r in c["edit_risks"]]
    cands, _ = generate("random", count=5, rng=purpose_rng(9, "target-test-rand"), model=m, workers=1)
    rand_risks = [m.edit_risk(c["heights"], c["edited_pipe_ids"])["edit_risks"] for c in cands]
    gap = lambda rs: np.mean([abs(r - 0.3) for r in rs])  # noqa: E731
    assert gap(risks) < gap([r for rr in rand_risks for r in rr])


# ------------------------------------------------------------ 条件D5（学習の進み具合）
def test_progress_table_and_course_score():
    from flappy_extra.progress import ALL_CELLS, cell_of, course_progress, progress_table, smoothed_rate

    assert cell_of([150, 250], 1) == (4, 2) and cell_of([150, 60], 1) == (0, 0)
    assert progress_table(None, {}) is None
    prev = {(4, 2): (8, 10)}  # 大きな下りで下寄り：前は 10 回中 8 回落ちた
    cur = {(4, 2): (2, 10)}  # 今は 10 回中 2 回 → 上達中
    t = progress_table(prev, cur)
    assert set(t) == set(ALL_CELLS)
    assert abs(t[(4, 2)] - abs(smoothed_rate(2, 10) - smoothed_rate(8, 10))) < 1e-12 and t[(0, 0)] == 0
    learning = [150] * 5 + [250] + [150] * 14
    flat = [150] * 5 + [60] + [150] * 14
    assert course_progress(t, learning, [5]) > course_progress(t, flat, [5])


def test_edit_cell_counts_uses_actual_failures():
    from flappy_extra.progress import edit_cell_counts

    course = {"course_id": "c", "heights": [120, 150, 100, 170, 130] * 4, "edited_pipe_ids": [3]}
    ok = fly(course["heights"], gap_controller(10), course_id="c")
    bad = fly(course["heights"], lambda o, i: 0, course_id="c")  # 最初の土管の前で落ちる
    assert edit_cell_counts([course], [ok]) == {cell: (0, 1) for cell in [(3, 1)]}  # 170−100=+70 は「下り」
    assert edit_cell_counts([course], [bad]) == {}  # 難所まで来ていない


def test_mistake_candidates_embed_pattern_and_keep_edit_rule():
    import numpy as np
    from flappy_exp.courses import EDIT_HEIGHTS, NORMAL_HEIGHTS, DEFAULT_STEEP_THRESHOLD
    from flappy_extra.generator import _mistake_candidates
    pats = [(100, 220), (170, 50)]
    cands, _ = _mistake_candidates(np.random.default_rng(0), 200, pats, 20, 3, set())
    assert len(cands) > 150
    normal = set(int(x) for x in NORMAL_HEIGHTS)
    for c in cands:
        h, ids = c["heights"], c["edited_pipe_ids"]
        assert len(h) == 20 and len(ids) == 3 and len(set(ids)) == 3
        assert all(3 <= k <= 18 for k in ids)
        for k in ids:
            assert h[k] in EDIT_HEIGHTS and abs(h[k] - h[k - 1]) >= DEFAULT_STEEP_THRESHOLD
        for k in range(20):
            if k not in ids:
                assert h[k] in normal
        pre, hard = c["mistake_pattern"]
        assert any(h[k - 1] == pre and h[k] == hard for k in ids)


def test_mistake_patterns_from_flights():
    from types import SimpleNamespace as NS
    from flappy_extra.progress import mistake_patterns
    course = {"heights": [130] * 5 + [240] + [130] * 14, "edited_pipe_ids": [5]}
    enc = lambda pid, out: NS(pipe_id=pid, outcome=out)
    fail_at_edit = NS(encounters=[enc(i, "pass") for i in range(5)] + [enc(5, "top")])
    fail_after = NS(encounters=[enc(i, "pass") for i in range(6)] + [enc(6, "bottom")])
    fail_far = NS(encounters=[enc(i, "pass") for i in range(10)] + [enc(10, "top")])
    ok = NS(encounters=[enc(i, "pass") for i in range(20)])
    got = mistake_patterns([course] * 4, [fail_at_edit, fail_after, fail_far, ok])
    assert got == [(130, 240), (130, 240)]


def test_mistake_patterns_with_post_and_embedding():
    import numpy as np
    from types import SimpleNamespace as NS
    from flappy_extra.generator import _mistake_candidates
    from flappy_extra.progress import mistake_patterns
    course = {"heights": [130] * 5 + [240, 120] + [130] * 13, "edited_pipe_ids": [5]}
    enc = lambda pid, out: NS(pipe_id=pid, outcome=out)
    f = NS(encounters=[enc(i, "pass") for i in range(6)] + [enc(6, "bottom")])
    assert mistake_patterns([course], [f], with_post=True) == [(130, 240, 120)]
    cands, _ = _mistake_candidates(np.random.default_rng(1), 50, [(130, 240, 120)], 20, 3, set())
    for c in cands:
        h = c["heights"]
        assert any(h[k - 1] == 130 and h[k] == 240 and h[k + 1] == 120 for k in c["edited_pipe_ids"])


def test_retry_on_fail_env_requeues_failed_fresh_course_once():
    from flappy_extra.fresh import FreshCourseSampler, FreshQueue, RetryOnFailEnv
    hard = [100] * 5 + [250] + [100] * 14  # 何もしない（羽ばたかない）方策では必ず落ちる
    q = FreshQueue()
    q.extend([{"course_id": "X_0000", "heights": hard}])
    s = FreshCourseSampler(queue=q, seed=0, length=20, pool_prob=1.0, pool_name="fresh-D11")
    env = RetryOnFailEnv(s, max_retries=1, pipe_gap=100, max_episode_steps=5000)
    for expect in ["X_0000", "X_0000-retry1"]:
        env.reset()
        assert env._spec.course_id == expect
        done = False
        while not done:
            _, _, term, trunc, info = env.step(0)
            done = term or trunc
        assert info["end_reason"] == "collision"
    assert len(q) == 0 and q.retries_added == 1  # 解き直しでも落ちたが、2回目の解き直しはしない


def test_gae_positive_mean_by_hand():
    from flappy_extra.potential import gae_positive_mean
    # r=[1, 0], V=[0, 1], γ=1, λ=1, 終端：δ0 = 1+1-0 = 2, δ1 = 0+0-1 = -1 → A1=-1, A0=2-1=1 → 正の平均 (1+0)/2
    assert gae_positive_mean([1.0, 0.0], [0.0, 1.0], 1.0, 1.0) == pytest.approx(0.5)
    assert gae_positive_mean([], [], 0.99, 0.95) == 0.0


def test_potential_score_orders_candidates_by_scorer():
    calls = []

    def scorer(h):
        calls.append(tuple(h))
        return {"potential": float(sum(h)), "passed": 0}

    out, st = generate("teacher", count=3, rng=purpose_rng(0, "t-pot"), score="potential", scorer=scorer,
                       candidates_per_course=4, verify=False, id_prefix="P")
    assert len(calls) == st["candidates"] == 12
    sums = [sum(c["heights"]) for c in out]
    assert sums == sorted(sums, reverse=True) and sums[0] == max(sum(h) for h in calls)
    assert st["mean_potential_chosen"] >= st["mean_potential_candidates"]
    with pytest.raises(ValueError):
        generate("teacher", count=1, rng=purpose_rng(0, "t-pot"), score="potential", verify=False)


def test_course_potential_runs_with_real_ppo():
    from stable_baselines3 import PPO
    from flappy_exp.course_env import CourseFlappyBirdEnv
    from flappy_extra.potential import course_potential
    env = CourseFlappyBirdEnv(pipe_gap=100)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, seed=0, device="cpu")
    h = [150] * 20
    r1 = course_potential(model, h)
    r2 = course_potential(model, h)
    assert r1 == r2 and r1["potential"] >= 0.0 and r1["steps"] > 0 and 0 <= r1["passed"] <= 20


def test_d13_config_stops_teacher_for_last_rounds():
    import json
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d13_main_v1.json", "--condition", "D13", "--seed", "0",
                    "--base-run", "x"])
    cfg = json.load(open("flappy_extra/configs/d13_main_v1.json"))
    assert a.teacher_until_round == 7 and a.score == "mistake" and a.random_share == 0.5
    assert cfg["total_steps"] // cfg["fresh"]["round_steps"] - a.teacher_until_round == 3  # 最後の30万ステップ


def test_d14_config_uses_three_rounds_of_mistakes():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d14_main_v1.json", "--condition", "D14", "--seed", "0",
                    "--base-run", "x"])
    assert a.mistake_window == 3 and a.score == "mistake" and a.collect == 300 and a.random_share == 0.5


def test_soften_height_keeps_edit_rule():
    from flappy_extra.generator import soften_height
    assert soften_height(100, 250) == 230 and soften_height(170, 50) == 70
    assert soften_height(100, 190) == 180 and soften_height(100, 180) == 180  # 80px 未満にはしない
    from flappy_extra.generator import _mistake_candidates
    out, _ = _mistake_candidates(purpose_rng(0, "t-soft"), 40, [(100, 250)], 20, 3, set(), soften=1.0)
    for c in out:
        j = [i for i in c["edited_pipe_ids"] if c["heights"][i] == 230 and c["heights"][i - 1] == 100]
        assert c["softened"] and j


def test_d15_config():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d15_main_v1.json", "--condition", "D15", "--seed", "0",
                    "--base-run", "x"])
    assert a.soften == 0.5 and a.mistake_window == 3 and a.score == "mistake"


def test_d16_config():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d16_main_v1.json", "--condition", "D16", "--seed", "0",
                    "--base-run", "x"])
    assert a.random_share == 0.3 and a.mistake_window == 3 and a.collect == 300 and a.soften == 0.0


def test_novelty_prefers_rarely_practiced_edit_shapes():
    from flappy_extra.generator import edit_cells, novelty_score
    h = [150] * 20
    h[5], h[10], h[15] = 50, 250, 60
    ids = [5, 10, 15]
    assert edit_cells(h, ids) == [(150, 50), (150, 250), (150, 60)]
    assert novelty_score(h, ids, {}) == pytest.approx(1.0)
    assert novelty_score(h, ids, {(150, 50): 3}) == pytest.approx((0.5 + 1 + 1) / 3)
    seen = {}
    out, st = generate("teacher", count=5, rng=purpose_rng(0, "t-nov"), score="novelty", seen_cells=seen,
                       candidates_per_course=3, verify=False)
    assert st["mean_novelty_chosen"] == pytest.approx(1.0)
    common = edit_cells(out[0]["heights"], out[0]["edited_pipe_ids"])[0]
    seen = {common: 100}
    out2, _ = generate("teacher", count=5, rng=purpose_rng(0, "t-nov"), score="novelty", seen_cells=seen,
                       candidates_per_course=3, verify=False)
    assert all(common not in edit_cells(c["heights"], c["edited_pipe_ids"]) for c in out2)


def test_deficit_keeps_e_distribution_and_evens_out_counts():
    from flappy_extra.generator import cell_distribution, deficit_score, edit_cells
    probs = cell_distribution(purpose_rng(0, "t-cp"), 2000)
    assert sum(probs.values()) == pytest.approx(1.0)
    h = [150] * 20
    h[5], h[10], h[15] = 50, 250, 60
    ids = [5, 10, 15]
    cp = {(150, 50): 0.5, (150, 250): 0.25, (150, 60): 0.25}
    # まだ何も出していなければ、期待回数（割合×3）の平均
    assert deficit_score(h, ids, {}, cp, 0) == pytest.approx((1.5 + 0.75 + 0.75) / 3)
    # 出しすぎた形があると点数が下がる
    assert deficit_score(h, ids, {(150, 50): 10}, cp, 10) < deficit_score(h, ids, {}, cp, 10)
    # 出題を重ねると、形ごとの回数が E の割合に近づく（ランダムより偏りが小さい）
    seen, rng = {}, purpose_rng(0, "t-def")
    for _ in range(20):
        out, _ = generate("teacher", count=10, rng=rng, score="deficit", seen_cells=seen, cell_probs=probs,
                          candidates_per_course=3, verify=False)
        for c in out:
            for cell in edit_cells(c["heights"], c["edited_pipe_ids"]):
                seen[cell] = seen.get(cell, 0) + 1
    tot = sum(seen.values())
    err_def = sum(abs(seen.get(k, 0) - p * tot) for k, p in probs.items())
    rnd, _ = generate("random", count=200, rng=purpose_rng(0, "t-defr"), verify=False)
    cnt = {}
    for c in rnd:
        for cell in edit_cells(c["heights"], c["edited_pipe_ids"]):
            cnt[cell] = cnt.get(cell, 0) + 1
    err_rnd = sum(abs(cnt.get(k, 0) - p * tot) for k, p in probs.items())
    assert err_def < err_rnd


def test_d18_config():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d18_main_v1.json", "--condition", "D18", "--seed", "0",
                    "--base-run", "x"])
    assert a.score == "deficit" and a.random_share == 0.0 and a.collect == 0 and a.cell_prob_samples == 50000


def test_d19_config():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d19_main_v1.json", "--condition", "D19", "--seed", "0",
                    "--base-run", "x"])
    assert a.score == "mistake" and a.random_share == 0.75 and a.collect == 150


def test_d20_config_and_uncertainty_score():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d20_main_v1.json", "--condition", "D20", "--seed", "0",
                    "--base-run", "x"])
    assert a.score == "uncertainty" and a.random_share == 0.5 and a.collect == 0
    # 迷いの点数の大きい順に選ばれる（scorer を差し替えて確かめる）
    out, st = generate("teacher", count=4, rng=purpose_rng(0, "t-unc"), score="uncertainty", verify=False,
                       candidates_per_course=3, scorer=lambda h, ids=(): {"uncertainty": float(sum(h)), "passed": 0})
    chosen = [sum(c["heights"]) for c in out]
    assert chosen == sorted(chosen, reverse=True)


def test_d21_config_and_near_miss_margin():
    from flappy_extra.train_extra import parse_args
    from flappy_extra.potential import course_potential
    a = parse_args(["--config", "flappy_extra/configs/d21_main_v1.json", "--condition", "D21", "--seed", "0",
                    "--base-run", "x"])
    assert a.score == "near_miss" and a.random_share == 0.5 and a.collect == 0

    class Flap:  # 羽ばたかない鳥：最初の土管の前で地面に落ち、通過した難所はない
        device = "cpu"; gamma = 0.99; gae_lambda = 0.95
        class policy:
            @staticmethod
            def predict_values(x):
                import torch
                return torch.zeros(len(x), 1)
            @staticmethod
            def get_distribution(x):
                import torch
                return torch.distributions.Categorical(probs=torch.full((len(x), 2), 0.5))
        def predict(self, obs, deterministic=True):
            return 0, None
    r = course_potential(Flap(), [150] * 20, edited_pipe_ids=[5, 10, 15])
    assert r["near_miss"] is None and r["passed"] == 0
    # 通過できた難所がない候補は中央値になり、余裕の小さい順に選ばれる
    vals = iter([None, -5.0, -20.0, None, -1.0, -30.0] * 10)
    out, _ = generate("teacher", count=2, rng=purpose_rng(0, "t-nm"), score="near_miss", verify=False,
                      candidates_per_course=3, scorer=lambda h, ids=(): {"near_miss": next(vals), "passed": 0})
    assert [c["predicted_difficulty"] for c in out] == [-1.0, -5.0]


def test_d22_tilt_moves_probability_toward_failing_shapes():
    from flappy_extra.generator import tilt_cell_probs
    from flappy_extra.progress import cell_of
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/d22_main_v1.json", "--condition", "D22", "--seed", "0",
                    "--base-run", "x"])
    assert a.score == "tilt" and a.tilt == 0.5 and a.collect == 300 and a.random_share == 0.0
    base = {(150, 50): 0.5, (150, 250): 0.5}
    hard = cell_of([150, 250], 1)
    easy = cell_of([150, 50], 1)
    fails = {hard: (40, 50), easy: (5, 50)}
    out, info = tilt_cell_probs(base, fails, 0.5)
    assert sum(out.values()) == pytest.approx(1.0)
    assert out[(150, 250)] > 0.5 > out[(150, 50)]
    same, _ = tilt_cell_probs(base, fails, 0.0)
    assert same == pytest.approx(base)


def test_e3_config():
    from flappy_extra.train_extra import parse_args
    a = parse_args(["--config", "flappy_extra/configs/e3_main_v1.json", "--condition", "E3", "--seed", "0",
                    "--base-run", "x"])
    a2 = parse_args(["--config", "flappy_extra/configs/e2_main_v1.json", "--condition", "E2", "--seed", "0",
                     "--base-run", "x"])
    assert {k: v for k, v in vars(a).items() if k not in ("config", "condition", "cfg")} == \
        {k: v for k, v in vars(a2).items() if k not in ("config", "condition", "cfg")}
