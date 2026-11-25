"""条件D12：コースごとの「学びしろ」（鳥の価値の予測が外れる大きさ）を測る。

考え方（Prioritized Level Replay の「正の価値損失」と同じ量）：
- 今の鳥（PPO）でコースを1回飛ばし（決定論的）、各ステップの報酬と、鳥自身の価値の予測 V を記録する。
- GAE（PPO と同じ γ・λ）で「予測より良かった／悪かった量」A_t を求め、正の部分の平均 mean(max(A_t, 0)) を点数にする。
- 点数が大きいコースは、鳥がまだ正しく見積もれていない（＝PPO の更新で学ぶ量が多い）と考える。
  「落ちやすさ」ではないので、難しすぎて何も学べないコースや、簡単すぎるコースは点数が小さくなりやすい。
- 鳥の重みは変えない（評価だけ）。最終テストTや開発用テストには使わない（新しく作った候補にだけ使う）。
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np
import torch

from flappy_exp.course_env import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH, CourseFlappyBirdEnv



def gae_positive_mean(rewards: Sequence[float], values: Sequence[float], gamma: float, lam: float,
                      last_value: float = 0.0) -> float:
    """1 本の軌跡の GAE を後ろから求め、正の部分の平均を返す（終端なら last_value=0）。"""
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if len(r) == 0:
        return 0.0
    nxt = np.append(v[1:], last_value)
    delta = r + gamma * nxt - v
    adv = np.zeros_like(delta)
    acc = 0.0
    for t in range(len(delta) - 1, -1, -1):
        acc = delta[t] + gamma * lam * acc
        adv[t] = acc
    return float(np.mean(np.maximum(adv, 0.0)))


def course_potential(model, heights: Sequence[int], *, pipe_gap: int = 100, max_episode_steps: int = 5000,
                     env: CourseFlappyBirdEnv | None = None, edited_pipe_ids: Sequence[int] = ()) -> Dict[str, float]:
    """今の鳥でコースを1回飛ばし、学びしろ（正の GAE の平均）と通過本数を返す。"""
    env = env or CourseFlappyBirdEnv(pipe_gap=pipe_gap, max_episode_steps=max_episode_steps)
    obs, info = env.reset(options={"course": list(heights)})
    obs_list, rewards, scores = [], [], []
    margins: Dict[int, float] = {}
    cur = 0
    while True:
        obs_list.append(np.asarray(obs, dtype=np.float32))
        scores.append(cur)  # このステップで向かっている土管 = これまでの通過本数
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        rewards.append(float(reward))
        cur = int(info.get("score", cur))
        # D21：土管と横に重なっている間の、隙間の上下の端までの余裕（px）の最小値を土管ごとに記録する
        px, py = env._player_x, env._player_y
        for pp in info.get("pipes", []):
            if pp["x"] < px + PLAYER_WIDTH and pp["x"] + PIPE_WIDTH > px:
                m = min(py - pp["top"], pp["bottom"] - (py + PLAYER_HEIGHT))
                margins[pp["pipe_id"]] = min(margins.get(pp["pipe_id"], m), m)
        if terminated or truncated:
            break
    with torch.no_grad():
        ot = torch.as_tensor(np.stack(obs_list), device=model.device)
        values = model.policy.predict_values(ot).cpu().numpy().reshape(-1)
        last_value = 0.0
        if truncated and not terminated:  # 外部都合の打切り：最後の観測の価値で埋める
            last_value = float(model.policy.predict_values(
                torch.as_tensor(np.asarray(obs, dtype=np.float32)[None], device=model.device)).cpu().numpy().reshape(-1)[0])
        # D20：各ステップの行動の迷い（方策のエントロピー）
        ent = model.policy.get_distribution(ot).entropy().cpu().numpy().reshape(-1)
    # 難所ごとに、その土管へ向かっている間の迷いの最大値を取り、たどり着いた難所で平均する
    # （コース全体で取ると、長く飛べた易しいコースほど点数が大きくなるため）
    sc = np.asarray(scores)
    per_edit = [float(ent[sc == k].max()) for k in edited_pipe_ids if np.any(sc == k)]
    pot = gae_positive_mean(rewards, values, float(model.gamma), float(model.gae_lambda), last_value)
    # 通過できた難所での余裕の平均（小さいほど危うく通った）。通過できた難所がなければ None
    passed_edits = [margins[k] for k in edited_pipe_ids if k < int(info.get("score", 0)) and k in margins]
    near = -float(np.mean(passed_edits)) if passed_edits else None
    return {"potential": pot, "near_miss": near, "uncertainty": float(np.mean(per_edit)) if per_edit else 0.0, "passed": int(info.get("score", 0)), "steps": len(rewards),
            "completed": bool(info.get("completed", False))}


def make_scorer(model, *, pipe_gap: int = 100, max_episode_steps: int = 5000) -> Callable[[Sequence[int]], Dict]:
    env = CourseFlappyBirdEnv(pipe_gap=pipe_gap, max_episode_steps=max_episode_steps)

    def scorer(heights: Sequence[int], edited_pipe_ids: Sequence[int] = ()) -> Dict[str, float]:
        return course_potential(model, heights, env=env, edited_pipe_ids=edited_pipe_ids)

    return scorer
