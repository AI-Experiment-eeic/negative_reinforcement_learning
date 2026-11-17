"""工程4の確認：同じコースと同じ操作で、鳥の状態・得点・終了結果が一致すること。

GOLDEN の値は 2026-11-17 に手元 Mac（Python 3.12.16）で計算した。
VM でこの試験が通れば、計算機が違っても状態の列まで完全に一致していることになる。
"""

import numpy as np
import pytest

from flappy_exp.runner import RESULT_KEYS, gap_controller, replay_actions, run_course

COURSES = {
    # 高さ一定の易しいコース
    "flat": [130] * 20,
    # 上りと下りを含むコース（通常の範囲 100〜170）
    "updown": [100, 110, 120, 130, 140, 150, 160, 170, 160, 150,
               140, 130, 120, 110, 100, 170, 100, 170, 100, 170],
    # 隣り合う上端の差が 80px（急な段差の定義の下限）の上下を繰り返す
    "steep80": [100, 180] * 10,
    # 範囲の上下限（50 と 250）を交互に置く
    "boundary": [50, 250] * 5 + [50] * 10,
    # 上限・下限の高さが続き、途中で 200px の段差がある
    "extremes": [50] * 10 + [250] * 10,
}

# (コース名, 隙間幅) -> (状態の列の SHA-256, 通過本数, 終了理由, 衝突土管 ID)
GOLDEN = {
    ("flat", 100): ("a0dc048cb0444423a10163cdae9828587589fcbcbb6c0ae09e9f0097ea7942a0", 20, "success", None),
    ("flat", 90): ("70e5cb854105c9d9fb07698fbdf1852228789bcd216d294bc3f833586da85b4d", 20, "success", None),
    ("updown", 100): ("df93d282deec69b9a7d3815740d28470a30dd2aa5563404caad5258e50c447b9", 20, "success", None),
    ("updown", 90): ("71777c5059e8faaee255e94aefb70560831eaeb25220d830219e6f4bd8890ab3", 20, "success", None),
    ("steep80", 100): ("e6fa89b78abaf54934571dfc4289978940b1f1d6a961e9b4a11060fbf683f1ec", 20, "success", None),
    ("steep80", 90): ("5097e6a6253d0f52036a2eaa840bec48ce49451139ea5368ef90583e7c7b26a8", 1, "collision", 1),
    ("boundary", 100): ("0a23306ee2dc9a3d47438651285b0606f8475bdac16f809dc0eed3e47aefe282", 2, "collision", 2),
    ("boundary", 90): ("abdca7c458b9f0fd437ec625aa977ac7bbe66a7f74ee947e585d145f5e1b6830", 1, "collision", 1),
    ("extremes", 100): ("424f0e614f1c19d4f59106de03890a91497847f0becb3d315648982bda959274", 10, "collision", 10),
    ("extremes", 90): ("65513cf278ce2ba274b43e26ad68fdd0873acc97eeb5e8e8332752c255eaecab", 10, "collision", 10),
}


@pytest.mark.parametrize("name, gap", sorted(GOLDEN))
def test_same_input_same_result_and_replay(name, gap):
    course = COURSES[name]
    r1 = run_course(course, gap_controller(), pipe_gap=gap, record_actions=True, record_trace=True)
    r2 = run_course(course, gap_controller(), pipe_gap=gap, record_actions=True, record_trace=True)
    # 同じ方策で 2 回：状態の列・操作列・結果が完全に一致
    assert r1["trace"] == r2["trace"] and r1["actions"] == r2["actions"]
    assert {k: r1[k] for k in RESULT_KEYS} == {k: r2[k] for k in RESULT_KEYS}

    # 記録した操作列を再生：状態の列と結果が一致し、操作を余らせない
    rp = replay_actions(course, r1["actions"], pipe_gap=gap, record_trace=True)
    assert rp["trace"] == r1["trace"]
    assert {k: rp[k] for k in RESULT_KEYS} == {k: r1[k] for k in RESULT_KEYS}
    assert rp["ended"] and rp["unused_actions"] == 0

    # 別の計算機・別の日でも同じ（Mac で計算した値と一致）
    fp, passed, end_reason, pipe_id = GOLDEN[(name, gap)]
    assert r1["fingerprint"] == fp
    assert (r1["passed"], r1["end_reason"], r1["collision_pipe_id"]) == (passed, end_reason, pipe_id)


def test_success_and_collision_semantics():
    ok = run_course(COURSES["updown"], gap_controller())
    assert ok["completed"] and ok["end_reason"] == "success" and ok["passed"] == ok["course_length"] == 20
    ng = run_course(COURSES["boundary"], gap_controller())
    assert not ng["completed"] and ng["end_reason"] == "collision"
    assert 0 <= ng["passed"] < ng["course_length"]
    assert ng["collision_cause"] in ("pipe_upper", "pipe_lower") and ng["collision_pipe_id"] is not None


def test_deterministic_model_like_policy():
    """重みを固定した線形方策（学習済みモデルの代わり）でも、同じ入力に同じ結果が出る。"""
    w = np.random.default_rng(0).normal(size=12)
    policy = lambda obs, info: int(obs @ w > 0)
    r1 = run_course(COURSES["updown"], policy, record_trace=True)
    r2 = run_course(COURSES["updown"], policy, record_trace=True)
    assert r1["trace"] == r2["trace"]
    assert r1["fingerprint"] == "ccda6077f6f1c248fce523bfb52552864ddae1b71ea6adb42ec0d648b3d9c6fa"


def test_replay_with_too_few_actions_is_not_ended():
    r = run_course(COURSES["flat"], gap_controller(), record_actions=True)
    short = replay_actions(COURSES["flat"], r["actions"][:100])
    assert short["ended"] is False and short["end_reason"] is None and short["completed"] is False
    assert short["steps"] == 100 and short["unused_actions"] == 0


def test_replay_stops_at_end_and_reports_unused_actions():
    r = run_course(COURSES["boundary"], gap_controller(), record_actions=True)
    extra = replay_actions(COURSES["boundary"], r["actions"] + [0] * 7)
    assert extra["ended"] and extra["unused_actions"] == 7
    assert extra["steps"] == r["steps"]


def test_invalid_actions_are_rejected():
    with pytest.raises(ValueError):
        replay_actions(COURSES["flat"], [0, 2])
    with pytest.raises(ValueError):
        run_course(COURSES["flat"], lambda o, i: 3)


def test_runaway_is_truncated_not_success():
    """外部の上限に達した場合は truncated で、成功にはしない。"""
    r = run_course(COURSES["flat"], gap_controller(), max_episode_steps=50)
    assert r["end_reason"] == "truncated" and not r["completed"] and r["steps"] == 50
