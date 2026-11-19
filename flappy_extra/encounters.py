"""鳥を飛ばして、土管ごとの「遭遇」と、失敗の直前のフレームを記録する（段階①）。

遭遇の定義：鳥の当たり判定の矩形（x 57〜91）と土管の矩形（x〜x+52）が横方向に初めて重なったとき、
その土管に遭遇したとする。重なりを抜けたら「通過」、その土管に衝突したら「衝突」。

地面への衝突について：本実験の約束どおり、公式の collision_pipe_id は空のまま（ゲームの記録をそのまま使う）。
この追加検証では、分析のために「地面に落ちたとき、次に来ていた土管」を別の列 attributed_pipe_id に入れ、
その土管の遭遇の結果を "ground" とする。公式の衝突土管IDとは混ぜない。

失敗の型（段階②。しきい値は初期案）：
- head_rising（頭打ち・羽ばたきすぎ）：上の土管に、上昇中（速度 < 0）にぶつかった
- head_high（頭打ち・下がりきれず）：上の土管に、落下中か静止中にぶつかった
- fall_late（落下・羽ばたき遅れ）：下の土管か地面に、直前 RISE_FRAMES フレーム羽ばたかずに当たった
- fall_short（落下・上がりきれず）：下の土管か地面に、直前 RISE_FRAMES フレーム以内に羽ばたいたのに当たった
RISE_FRAMES=9 は、羽ばたき（速度 −9）から重力（+1/フレーム）で上昇が止まるまでのフレーム数。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from flappy_bird_gymnasium.envs.constants import PIPE_WIDTH, PLAYER_WIDTH

from flappy_exp.course_env import CourseFlappyBirdEnv
from flappy_exp.runner import Policy

RISE_FRAMES = 9
FAILURE_TYPES = ("head_rising", "head_high", "fall_late", "fall_short")
OUTCOMES = ("pass",) + FAILURE_TYPES  # 作問AIが予測する結果（"other" は学習に使わない）

FRAME_KEYS = ("t", "y", "vel", "action", "next_pipe_id", "dx", "gap_top", "gap_bottom")


@dataclass
class Encounter:
    """鳥が 1 本の土管に遭遇した記録。"""

    course_id: str
    pipe_id: int
    top: int
    outcome: str  # pass / head_rising / head_high / fall_late / fall_short / other
    cause: Optional[str] = None  # 衝突のとき：pipe_upper / pipe_lower / ground / unknown
    official_collision: bool = False  # 公式の collision_pipe_id と一致する衝突か（地面は False）


@dataclass
class Flight:
    """1 本のコースを 1 回飛んだ結果。"""

    course_id: str
    heights: List[int]
    end_reason: str
    passed: int
    steps: int
    collision_cause: Optional[str]
    collision_pipe_id: Optional[int]
    attributed_pipe_id: Optional[int]  # 地面のときは次に来ていた土管（分析用、公式ではない）
    failure_type: Optional[str]
    encounters: List[Encounter] = field(default_factory=list)
    window: List[Dict[str, Any]] = field(default_factory=list)  # 失敗の直前のフレーム

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_failure(cause: Optional[str], window: Sequence[Dict[str, Any]]) -> str:
    """衝突原因と直前のフレームから、失敗の型を決める。"""
    if not window:
        return "other"
    last = window[-1]
    recent_flap = any(f["action"] == 1 for f in window[-RISE_FRAMES:])
    if cause == "pipe_upper":
        return "head_rising" if last["vel"] < 0 else "head_high"
    if cause in ("pipe_lower", "ground"):
        return "fall_short" if recent_flap else "fall_late"
    return "other"


def _next_pipe(pipes: Sequence[Dict[str, Any]], bird_x: int) -> Optional[Dict[str, Any]]:
    for p in pipes:  # x の昇順
        if p["in_course"] and p["x"] + PIPE_WIDTH > bird_x:
            return p
    return None


def fly(
    course: Sequence[int],
    policy: Policy,
    *,
    course_id: str = "",
    pipe_gap: int = 100,
    window: int = 30,
    max_episode_steps: int = 100_000,
    env: Optional[CourseFlappyBirdEnv] = None,
) -> Flight:
    """方策でコースを 1 回飛ばし、遭遇と失敗の直前のフレームを記録する。"""
    env = env or CourseFlappyBirdEnv(pipe_gap=pipe_gap, max_episode_steps=max_episode_steps)
    obs, info = env.reset(options={"course": list(course)})
    bird_x = int(env._player_x)
    bird_r = bird_x + PLAYER_WIDTH
    entered: Dict[int, int] = {}  # pipe_id -> top
    exited: set = set()
    frames: List[Dict[str, Any]] = []
    t = 0
    while True:
        a = int(policy(obs, info))
        obs, _, terminated, truncated, info = env.step(a)
        t += 1
        nxt = _next_pipe(info["pipes"], bird_x)
        frames.append({
            "t": t, "y": float(env._player_y), "vel": int(env._player_vel_y), "action": a,
            "next_pipe_id": None if nxt is None else int(nxt["pipe_id"]),
            "dx": None if nxt is None else float(nxt["x"] - bird_x),
            "gap_top": None if nxt is None else int(nxt["top"]),
            "gap_bottom": None if nxt is None else int(nxt["bottom"]),
        })
        if len(frames) > window:
            frames.pop(0)
        for p in info["pipes"]:
            if not p["in_course"]:
                continue
            pid = int(p["pipe_id"])
            if p["x"] < bird_r and p["x"] + PIPE_WIDTH > bird_x:
                entered.setdefault(pid, int(p["top"]))
            elif pid in entered and p["x"] + PIPE_WIDTH <= bird_x:
                exited.add(pid)
        if terminated or truncated:
            break

    reason = info["end_reason"]
    cause = info["collision_cause"]
    cpid = info["collision_pipe_id"]
    attributed = cpid
    if reason == "collision" and cpid is None:
        nxt = _next_pipe(info["pipes"], bird_x)
        attributed = None if nxt is None else int(nxt["pipe_id"])
    ftype = classify_failure(cause, frames) if reason == "collision" else None

    encs: List[Encounter] = []
    for pid in sorted(entered):
        if pid == attributed and reason == "collision":
            continue
        # 成功は最後の土管の途中（得点した時点）で終わるので、重なっている途中の土管も通過とみなす
        if pid in exited or reason == "success":
            encs.append(Encounter(course_id, pid, entered[pid], "pass"))
    if reason == "collision" and attributed is not None:
        encs.append(Encounter(course_id, attributed, int(course[attributed]), ftype, cause,
                              official_collision=cpid is not None))
    return Flight(
        course_id=course_id, heights=[int(h) for h in course], end_reason=reason, passed=int(info["score"]),
        steps=int(info["steps"]), collision_cause=cause, collision_pipe_id=cpid, attributed_pipe_id=attributed,
        failure_type=ftype, encounters=encs, window=frames if reason == "collision" else [],
    )
