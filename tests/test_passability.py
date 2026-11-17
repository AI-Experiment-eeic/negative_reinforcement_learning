"""通過可能性チェッカーと実環境再生の照合テスト（Day 1 ステップ2・3）。"""

import random

from flappy_exp.course_env import CourseFlappyBirdEnv
from flappy_exp.passability import (
    PLAYER_INIT_VEL_Y,
    PLAYER_INIT_Y,
    _check_crash_state,
    _step_bird,
    build_pipe_schedule,
    check_course_passability,
    replay_actions_in_env,
    verify_course_with_margin,
)


def test_pipe_schedule_matches_env_over_50_pipes():
    """50本コース全体で、144px・165.6px間隔と再配置境界の土管ID・x座標が実環境と完全一致する。"""
    rng = random.Random(42)
    course = [rng.choice([100, 110, 120, 130, 140, 150, 160, 170]) for _ in range(50)]
    res = check_course_passability(course, pipe_gap=100)
    assert res.passable and res.actions is not None

    schedule = build_pipe_schedule(tuple(course), pipe_gap=100)
    assert len(schedule) == len(res.actions)

    env = CourseFlappyBirdEnv(pipe_gap=100)
    try:
        env.reset(options={"course": course})
        for t, (action, frame) in enumerate(zip(res.actions, schedule)):
            _, _, terminated, _, info = env.step(action)
            assert info["end_reason"] != "collision", f"frame {t} で予期せぬ衝突"
            # 環境は L 本の得点到達で成功として終わる。終わるのは最後のフレームだけ
            is_last = t == len(res.actions) - 1
            assert terminated == is_last, f"frame {t} で終了状態が想定と異なる"
            if is_last:
                assert info["end_reason"] == "success" and info["completed"]
            assert info["score"] == frame.score_after_step

            # 実環境の pipes（x昇順）とチェッカーの pipes_after_move を照合
            checker_pipes = sorted(frame.pipes_after_move, key=lambda p: p.x)
            env_pipes = info["pipes"]
            assert len(checker_pipes) == len(env_pipes) == 3
            for cp, ep in zip(checker_pipes, env_pipes):
                assert cp.pipe_id == ep["pipe_id"]
                assert abs(cp.x - ep["x"]) < 1e-9
                assert cp.top == ep["top"]
                assert cp.bottom == ep["bottom"]
    finally:
        env.close()


def test_replay_extreme_and_long_courses():
    """通常・急な上り・急な下り・連続段差・上下限(50/250)・50本長コースで実環境再生が成功する。"""
    cases = {
        "normal_20": [130, 140, 160, 170, 100, 110, 160, 170, 110, 120, 160, 130, 150, 120, 140, 110, 170, 130, 150, 140],
        "steep_up_down": [140, 140, 140, 230, 80, 240, 60, 150, 150, 150],
        "bounds_50_250": [140, 140, 140, 50, 250, 50, 250, 140],
        "long_50_with_edits": [
            140, 130, 150, 60, 220, 90, 160, 120, 240, 70,
            150, 130, 230, 80, 160, 140, 50, 210, 100, 150,
            130, 170, 80, 220, 110, 140, 250, 90, 160, 120,
            140, 60, 200, 100, 150, 130, 230, 80, 160, 140,
            120, 210, 90, 150, 130, 170, 80, 200, 110, 140,
        ],
    }

    for name, course in cases.items():
        ok, narrow_res, replay_res = verify_course_with_margin(
            course, narrow_gap=90, normal_gap=100
        )
        assert ok, f"{name} の検証に失敗: {narrow_res.reason}"
        assert replay_res is not None and replay_res["success"]
        assert replay_res["score"] == len(course)

        direct_90 = replay_actions_in_env(course, narrow_res.actions, pipe_gap=90)
        assert direct_90["success"], f"{name} の 90px 直接再生に失敗"


def test_impossible_course_detected():
    """物理的に通過不可能な段差を正しく不可能と判定する。"""
    impossible_course = [140, 140, 140, 250, 50, 250, 50, 250, 50, 250]
    res_strict = check_course_passability(impossible_course, pipe_gap=60)
    assert not res_strict.passable


def test_crash_frame_matches_checker():
    """失敗操作列を与えたとき、衝突するフレーム番号がチェッカーと実環境で一致する。"""
    course = [140, 140, 140, 220, 80, 150]
    rng = random.Random(123)
    for _ in range(20):
        actions = [rng.choice([0, 1]) for _ in range(300)]
        replay = replay_actions_in_env(course, actions, pipe_gap=100)
        assert replay["crashed"]
        schedule = build_pipe_schedule(tuple(course), pipe_gap=100)

        y, vel = PLAYER_INIT_Y, PLAYER_INIT_VEL_Y
        checker_crash_step = None
        for step_idx, act in enumerate(actions, start=1):
            y, vel = _step_bird(y, vel, act)
            if _check_crash_state(y, schedule[step_idx - 1].pipes_after_move):
                checker_crash_step = step_idx
                break
        assert checker_crash_step == replay["crash_step"]
