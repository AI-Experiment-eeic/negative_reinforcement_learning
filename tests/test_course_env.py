"""工程2の確認：指定したコースの配置が、土管 ID・観測・描画・衝突判定で同じものを指すこと。"""

import numpy as np
import pygame
import pytest
from flappy_bird_gymnasium.envs.constants import (
    PIPE_HEIGHT,
    PIPE_WIDTH,
    PLAYER_HEIGHT,
    PLAYER_MAX_VEL_Y,
    PLAYER_WIDTH,
)

from flappy_exp.course_env import CourseFlappyBirdEnv, validate_course

# 最初の 3 本の高さがすべて異なり、簡易制御で 12 本を完走できるコース
LONG_COURSE = [130, 140, 160, 170, 100, 110, 160, 170, 110, 120, 160, 130]
GAP = 100
BG_GRAY = (200, 200, 200)  # background=None のときの背景色


def simple_controller(env, margin=10):
    """次の土管の隙間の下端より margin px 上を下回ったら羽ばたく（試験用の簡易制御）。"""
    nxt = [p for p in env.pipes_state() if p["x"] + PIPE_WIDTH > env._player_x][0]
    return int(env._player_y + PLAYER_HEIGHT > nxt["bottom"] - margin)


def expected_obs(env):
    """pipes_state から 0.4.0 と同じ規則で 12 次元観測を作り直す。"""
    w, h = env._screen_width, env._screen_height
    pipes = []
    for p in env.pipes_state():
        if p["x"] > w:  # 0.4.0 は下の土管の x で画面外かを判定する（上下の x は同じ）
            pipes.append((w, 0, h))
        else:
            pipes.append((p["x"], p["top"], p["bottom"]))
    pipes.sort(key=lambda t: t[0])
    flat = []
    for x, top, bottom in pipes:
        flat += [x / w, top / h, bottom / h]
    flat += [env._player_y / h, env._player_vel_y / PLAYER_MAX_VEL_Y, env._player_rot / 90]
    return np.array(flat)


def test_initial_three_pipes_follow_course():
    env = CourseFlappyBirdEnv()
    _, info = env.reset(options={"course": LONG_COURSE})
    pipes = info["pipes"]
    assert [p["pipe_id"] for p in pipes] == [0, 1, 2]
    assert [p["top"] for p in pipes] == LONG_COURSE[:3]
    assert [p["bottom"] for p in pipes] == [t + GAP for t in LONG_COURSE[:3]]
    assert info["course_length"] == len(LONG_COURSE)


def test_long_flight_ids_heights_and_observation():
    """4 本目以降（再配置された土管）も列の順番どおりの高さになり、観測とも一致する。"""
    env = CourseFlappyBirdEnv()
    obs, info = env.reset(options={"course": LONG_COURSE})
    assert np.allclose(obs, expected_obs(env))

    seen_ids = set()
    prev_score = 0
    terminated = False
    while info["score"] < len(LONG_COURSE):
        obs, _, terminated, truncated, info = env.step(simple_controller(env))
        assert not truncated
        assert info["end_reason"] != "collision", f"簡易制御が {info['score']} 本目で衝突した"
        assert terminated == (info["score"] == len(LONG_COURSE))
        assert np.allclose(obs, expected_obs(env))

        ids = [p["pipe_id"] for p in info["pipes"]]
        assert ids == sorted(ids), "x の順と ID の順が一致しない"
        assert ids == list(range(ids[0], ids[0] + 3)), "ID が連番でない"
        for p in info["pipes"]:
            assert p["top"] == env.pipe_top(p["pipe_id"])
            assert p["bottom"] == p["top"] + GAP
            seen_ids.add(p["pipe_id"])

        if info["score"] != prev_score:
            assert info["score"] == prev_score + 1
            # 得点判定は移動前の位置で行われる。移動前の土管の中心 x が鳥の中心 x の [0,4) 手前にある
            bird_mid = env._player_x + PLAYER_WIDTH / 2
            passed = [
                p["pipe_id"]
                for p in info["pipes"]
                if p["x"] + 4 + PIPE_WIDTH / 2 <= bird_mid < p["x"] + 4 + PIPE_WIDTH / 2 + 4
            ]
            assert passed == [prev_score], "得点した土管の ID が通過本数と対応しない"
            prev_score = info["score"]

    assert set(range(len(LONG_COURSE))) <= seen_ids
    # コース中の土管は列どおり
    assert all(env.pipe_top(i) == LONG_COURSE[i] for i in range(len(LONG_COURSE)))


def test_render_matches_pipe_layout():
    """描画（rgb_array）の土管の隙間が、記録している上端・下端と同じ位置にある。"""
    env = CourseFlappyBirdEnv(render_mode="rgb_array", background=None)
    env.reset(options={"course": LONG_COURSE})
    checked = 0
    for t in range(400):
        _, _, terminated, _, info = env.step(simple_controller(env))
        assert not terminated
        if t % 7:
            continue
        frame = env.render()  # (H, W, 3)
        ground_y = int(env._ground["y"])
        for p in info["pipes"]:
            cx = int(p["x"]) + PIPE_WIDTH // 2
            if not (0 <= cx < env._screen_width) or 40 <= cx <= 110:  # 画面外と鳥の付近は除く
                continue
            top, bottom = p["top"], p["bottom"]
            assert tuple(frame[top - 3, cx]) != BG_GRAY, "隙間の上端より上に土管が描かれていない"
            assert tuple(frame[top + 3, cx]) == BG_GRAY, "隙間の上端の直下が背景でない"
            assert tuple(frame[bottom - 3, cx]) == BG_GRAY, "隙間の下端の直上が背景でない"
            if bottom + 3 < ground_y:
                assert tuple(frame[bottom + 3, cx]) != BG_GRAY, "隙間の下端より下に土管が描かれていない"
            checked += 1
    assert checked > 20


def test_collision_hits_the_specified_pipe():
    """隙間が 50〜150 の土管へ y≈200 で突っ込むと、ID 0 の下の土管で衝突する。"""
    course = [50] * 5
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": course})
    prev_hit = False
    for _ in range(300):
        action = int(env._player_y > 200)
        _, _, terminated, _, info = env.step(action)
        bird = pygame.Rect(env._player_x, env._player_y, PLAYER_WIDTH, PLAYER_HEIGHT)
        pipe0 = next(p for p in info["pipes"] if p["pipe_id"] == 0)
        low0 = pygame.Rect(pipe0["x"], pipe0["bottom"], PIPE_WIDTH, PIPE_HEIGHT)
        hit = bird.colliderect(low0)
        if terminated:
            assert hit, "衝突フレームで ID 0 の下の土管と重なっていない"
            assert not prev_hit
            assert env._player_y + PLAYER_HEIGHT < env._ground["y"] - 1, "地面への衝突になっている"
            assert info["score"] == 0
            return
        assert not hit, "重なっているのに終了していない"
        prev_hit = hit
    pytest.fail("衝突しなかった")


def test_pipes_beyond_course_repeat_last_height():
    env = CourseFlappyBirdEnv()
    env.reset(options={"course": [120, 150, 100]})
    for _ in range(200):
        _, _, terminated, _, info = env.step(simple_controller(env))
        if terminated:
            break
    ids = {p["pipe_id"]: p for p in info["pipes"]}
    tail = [p for pid, p in ids.items() if pid >= 3]
    assert tail, "末尾の土管まで進んでいない"
    assert all(p["top"] == 100 and not p["in_course"] for p in tail)


def test_same_course_and_actions_give_same_result():
    actions = [int(x) for x in np.random.default_rng(5).random(300) < 0.12]

    def run():
        env = CourseFlappyBirdEnv()
        obs, _ = env.reset(seed=123, options={"course": LONG_COURSE})
        traj = [obs]
        for a in actions:
            obs, r, term, trunc, info = env.step(a)
            traj.append(obs)
            if term:
                break
        return np.array(traj), info["score"], term

    a, b = run(), run()
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]


def test_reset_seed_does_not_change_course():
    env = CourseFlappyBirdEnv()
    _, i1 = env.reset(seed=1, options={"course": LONG_COURSE})
    _, i2 = env.reset(seed=999, options={"course": LONG_COURSE})
    assert i1["pipes"] == i2["pipes"]


# ---------------------------------------------------------------- 入力検査
@pytest.mark.parametrize(
    "course, kwargs",
    [
        ([], {}),
        ([100, 120], {"length": 3}),  # 短すぎる
        ([100, 120, 130, 140], {"length": 3}),  # 長すぎる
        ([100, 49], {}),  # 範囲外（下限）
        ([100, 251], {}),  # 範囲外（上限）
        ([100, 120.0], {}),  # 小数
        ([100, 120.5], {}),
        ([100, True], {}),  # bool
        ([100, "120"], {}),  # 文字列
        ("100", {}),
        (None, {}),
    ],
)
def test_validate_course_rejects(course, kwargs):
    with pytest.raises(ValueError):
        validate_course(course, **kwargs)


def test_validate_course_accepts_numpy_ints():
    assert validate_course(np.array([100, 170, 50, 250])) == (100, 170, 50, 250)


def test_env_rejects_bad_inputs():
    env = CourseFlappyBirdEnv(course_length=20)
    with pytest.raises(ValueError):
        env.reset()  # コース未指定
    with pytest.raises(ValueError):
        env.reset(options={"course": [100] * 19})
    with pytest.raises(ValueError):
        CourseFlappyBirdEnv(use_lidar=True)
    with pytest.raises(ValueError):
        CourseFlappyBirdEnv(score_limit=20)
    with pytest.raises(ValueError):
        CourseFlappyBirdEnv(top_max=320)  # 下の土管が地面にかかる
