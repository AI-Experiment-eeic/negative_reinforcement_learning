"""単一コースの実行と、操作列の再生（担当A：course_env の実行機能）。

- run_course(course, policy)：方策でコースを 1 回飛ばし、結果を 1 つの dict で返す。
- replay_actions(course, actions)：記録した操作列（0/1 の列）をそのまま入力して再生する。
  C のチェッカーが復元した成功操作列を実ゲームで確かめるときにも使う。

方策は policy(obs, info) -> 0 または 1 の関数とする。学習済みモデルは sb3_policy(model) で包む。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from flappy_exp.course_env import CourseFlappyBirdEnv

Policy = Callable[[np.ndarray, Dict[str, Any]], int]

RESULT_KEYS = (
    "course_length",
    "passed",
    "completed",
    "end_reason",
    "collision_cause",
    "collision_pipe_id",
    "steps",
)


def sb3_policy(model) -> Policy:
    """Stable-Baselines3 のモデルを、探索のランダム性を切った（deterministic=True）方策にする。"""

    def policy(obs, info):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return policy


def _state_row(env: CourseFlappyBirdEnv, action: Optional[int]) -> List:
    """再現性の比較に使う、1 ステップ後の状態（鳥・得点・3 本の土管）。"""
    row = [action, env._player_y, env._player_vel_y, env._player_rot, env._score]
    for p in env.pipes_state():
        row += [p["pipe_id"], p["x"], p["top"], p["bottom"]]
    return row


def trace_fingerprint(trace: Sequence[Sequence]) -> str:
    """状態の列の SHA-256（別の計算機で結果が一致するかを比べる用）。"""
    blob = json.dumps(trace, separators=(",", ":"), default=float).encode()
    return hashlib.sha256(blob).hexdigest()


def _result(info: Dict[str, Any], ended: bool) -> Dict[str, Any]:
    return {
        "course_length": info["course_length"],
        "passed": info["score"],  # 通過本数＝ゲーム本体の得点
        "completed": info["completed"],
        "end_reason": info["end_reason"],
        "collision_cause": info["collision_cause"],
        "collision_pipe_id": info["collision_pipe_id"],
        "steps": info["steps"],
        "ended": ended,
    }


def _make_env(env, pipe_gap, max_episode_steps):
    if env is not None:
        return env
    return CourseFlappyBirdEnv(pipe_gap=pipe_gap, max_episode_steps=max_episode_steps)


def run_course(
    course: Sequence[int],
    policy: Policy,
    *,
    pipe_gap: int = 100,
    max_episode_steps: Optional[int] = 100_000,
    env: Optional[CourseFlappyBirdEnv] = None,
    record_actions: bool = False,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """方策でコースを 1 回、終端まで飛ばす。

    返り値の項目：course_length, passed, completed, end_reason, collision_cause,
    collision_pipe_id, steps, ended（終端に達したか。run_course では常に True）。
    record_actions=True なら "actions"、record_trace=True なら "trace" と "fingerprint" を加える。
    max_episode_steps は暴走を防ぐための外部の上限で、達したら end_reason="truncated" になる。
    """
    env = _make_env(env, pipe_gap, max_episode_steps)
    obs, info = env.reset(options={"course": list(course)})
    actions: List[int] = []
    trace: List[List] = [_state_row(env, None)]
    while True:
        a = int(policy(obs, info))
        if a not in (0, 1):
            raise ValueError(f"方策の出力 {a!r} は 0 または 1 ではありません")
        obs, _, terminated, truncated, info = env.step(a)
        actions.append(a)
        if record_trace:
            trace.append(_state_row(env, a))
        if terminated or truncated:
            break
    out = _result(info, ended=True)
    if record_actions:
        out["actions"] = actions
    if record_trace:
        out["trace"] = trace
        out["fingerprint"] = trace_fingerprint(trace)
    return out


def replay_actions(
    course: Sequence[int],
    actions: Sequence[int],
    *,
    pipe_gap: int = 100,
    env: Optional[CourseFlappyBirdEnv] = None,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """操作列をそのまま入力して再生する。

    操作列の途中で終端に達したら、そこで止める（残りの操作は使わない。"unused_actions" に数を入れる）。
    操作列を使い切っても終端に達しなければ ended=False、end_reason=None を返す。
    """
    env = _make_env(env, pipe_gap, None)
    _, info = env.reset(options={"course": list(course)})
    trace: List[List] = [_state_row(env, None)]
    ended = False
    used = 0
    for a in actions:
        a = int(a)
        if a not in (0, 1):
            raise ValueError(f"操作 {a!r} は 0 または 1 ではありません")
        _, _, terminated, truncated, info = env.step(a)
        used += 1
        if record_trace:
            trace.append(_state_row(env, a))
        if terminated or truncated:
            ended = True
            break
    out = _result(info, ended=ended)
    out["unused_actions"] = len(actions) - used
    if record_trace:
        out["trace"] = trace
        out["fingerprint"] = trace_fingerprint(trace)
    return out


def gap_controller(margin: int = 10) -> Policy:
    """試験・動作確認用の簡易方策：次の土管の隙間の下端より margin px 上を下回ったら羽ばたく。

    観測（正規化された鳥の y）と info["pipes"] だけを使う。学習した鳥ではない。
    """
    from flappy_bird_gymnasium.envs.constants import PIPE_WIDTH, PLAYER_HEIGHT

    def policy(obs, info):
        player_y = obs[9] * 512  # 0.4.0 の正規化：y / screen_height(512)
        player_x = 57  # int(288 * 0.2)
        nxt = [p for p in info["pipes"] if p["x"] + PIPE_WIDTH > player_x][0]
        return int(player_y + PLAYER_HEIGHT > nxt["bottom"] - margin)

    return policy
