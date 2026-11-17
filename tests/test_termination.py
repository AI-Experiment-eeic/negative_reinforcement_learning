"""工程3の確認：成功と失敗の終端、衝突の優先、衝突の原因と土管 ID の記録。"""

import pytest

from flappy_exp.course_env import CourseFlappyBirdEnv
from test_course_env import LONG_COURSE, simple_controller

PER_STEP_KEYS = ("end_reason", "completed", "collision_cause", "collision_pipe_id", "steps")


def run(env, policy, max_steps=3000):
    """終端まで進め、(最後の terminated, truncated, info, ステップごとの info の列) を返す。"""
    infos = []
    for _ in range(max_steps):
        _, _, terminated, truncated, info = env.step(policy(env))
        infos.append(info)
        if terminated or truncated:
            return terminated, truncated, info, infos
    pytest.fail("終端に達しなかった")


def test_success_terminates_exactly_at_L():
    env = CourseFlappyBirdEnv()
    _, info0 = env.reset(options={"course": LONG_COURSE})
    assert info0["end_reason"] is None and info0["steps"] == 0
    terminated, truncated, info, infos = run(env, simple_controller)
    L = len(LONG_COURSE)
    assert terminated and not truncated
    assert info["end_reason"] == "success" and info["completed"] is True
    assert info["score"] == L
    assert info["collision_cause"] is None and info["collision_pipe_id"] is None
    assert info["steps"] == len(infos)
    # 途中のステップは終端でなく、L 本目の得点が入ったステップで終わる
    assert all(i["end_reason"] is None for i in infos[:-1])
    assert infos[-2]["score"] == L - 1


def test_success_does_not_use_truncated_or_score_limit():
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": [150, 140]})
    terminated, truncated, info, _ = run(env, simple_controller)
    assert (terminated, truncated, info["end_reason"]) == (True, False, "success")


def test_ground_collision_has_no_pipe_id():
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": LONG_COURSE})
    terminated, truncated, info, _ = run(env, lambda e: 0)
    assert terminated and not truncated
    assert info["end_reason"] == "collision" and info["completed"] is False
    assert info["collision_cause"] == "ground"
    assert info["collision_pipe_id"] is None
    assert info["score"] == 0


def test_lower_pipe_collision_records_pipe_id():
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": [50] * 5})  # 隙間 50〜150
    _, _, info, _ = run(env, lambda e: int(e._player_y > 200))
    assert (info["collision_cause"], info["collision_pipe_id"]) == ("pipe_lower", 0)


def test_upper_pipe_collision_records_pipe_id():
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": [250] * 5})  # 隙間 250〜350
    _, _, info, _ = run(env, lambda e: int(e._player_y > 150))
    assert (info["collision_cause"], info["collision_pipe_id"]) == ("pipe_upper", 0)


@pytest.mark.parametrize("after, cause", [(1, "pipe_upper"), (0, "pipe_lower")])
def test_collision_pipe_id_is_measured_not_score(after, cause):
    """ID 3 の土管で得点した直後（通過本数 4）に、その土管の後半に当たる。

    通過本数から推定すると ID 4 と誤るが、実測では ID 3 になる。
    """
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": LONG_COURSE})
    policy = lambda e: simple_controller(e) if e._score < 4 else after
    _, _, info, _ = run(env, policy)
    assert info["score"] == 4
    assert info["end_reason"] == "collision"
    assert (info["collision_cause"], info["collision_pipe_id"]) == (cause, 3)


def test_collision_has_priority_over_reaching_L():
    """L=1 のコースで、1 本目の得点と衝突が同じステップに起きたら失敗とする。

    この操作列（42 ステップ目まで簡易制御、以後は何もしない）では、
    61 ステップ目に得点判定と下の土管への衝突が同時に起きることを確認済み。
    """
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": [150]})
    step = 0

    def policy(e):
        nonlocal step
        step += 1
        return simple_controller(e) if step <= 42 else 0

    terminated, truncated, info, infos = run(env, policy)
    assert infos[-2]["score"] == 0 and info["score"] == 1  # このステップで L に到達
    assert terminated and not truncated
    assert info["end_reason"] == "collision" and info["completed"] is False
    assert (info["collision_cause"], info["collision_pipe_id"]) == ("pipe_lower", 0)


def test_truncation_is_only_for_external_limit():
    env = CourseFlappyBirdEnv(max_episode_steps=30)
    env.reset(options={"course": LONG_COURSE})
    terminated, truncated, info, infos = run(env, simple_controller)
    assert (terminated, truncated) == (False, True)
    assert info["end_reason"] == "truncated" and info["completed"] is False
    assert info["steps"] == 30 and len(infos) == 30


def test_step_after_end_raises_and_reset_clears():
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": LONG_COURSE})
    run(env, lambda e: 0)
    with pytest.raises(RuntimeError):
        env.step(0)
    _, info = env.reset(options={"course": LONG_COURSE})
    for k in ("end_reason", "collision_cause", "collision_pipe_id"):
        assert info[k] is None
    assert info["steps"] == 0 and info["completed"] is False


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        CourseFlappyBirdEnv().step(0)


def test_reward_is_package_default():
    """報酬は変更していない（生存 +0.1、通過 +1、衝突 -1、画面上端より上 -0.5）。"""
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": LONG_COURSE})
    rewards = []
    for _ in range(2000):
        _, r, terminated, truncated, info = env.step(simple_controller(env))
        rewards.append(r)
        if terminated or truncated:
            break
    assert set(rewards) <= {0.1, 1, -1, -0.5}
    assert rewards.count(1) == len(LONG_COURSE)
