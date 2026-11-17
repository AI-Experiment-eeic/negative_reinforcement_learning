"""通過可能性チェッカー（担当C：passability）。

flappy-bird-gymnasium 0.4.0 および CourseFlappyBirdEnv の物理・配置・判定順を
近似なしで再現し、コース全体を通過できる操作列が少なくとも1つ存在するかを判定する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from flappy_bird_gymnasium.envs.constants import (
    PIPE_HEIGHT,
    PIPE_VEL_X,
    PIPE_WIDTH,
    PLAYER_ACC_Y,
    PLAYER_FLAP_ACC,
    PLAYER_HEIGHT,
    PLAYER_MAX_VEL_Y,
    PLAYER_WIDTH,
)

from flappy_exp.course_env import CourseFlappyBirdEnv, validate_course

SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512
GROUND_Y = SCREEN_HEIGHT * 0.79  # 404.48
PLAYER_X = int(SCREEN_WIDTH * 0.2)  # 57
PLAYER_INIT_Y = int((SCREEN_HEIGHT - PLAYER_HEIGHT) / 2)  # 244
PLAYER_INIT_VEL_Y = -9
RECYCLE_PIPE_X = SCREEN_WIDTH + PIPE_WIDTH + (SCREEN_WIDTH * 0.2)  # 397.6


@dataclass(frozen=True)
class PipeSlotState:
    """1フレーム内の1本の土管の状態。"""

    pipe_id: int
    x: float
    top: int
    bottom: int


@dataclass(frozen=True)
class FramePipeSchedule:
    """1ステップ分の得点加算と、移動・再配置後の3本の土管配置。"""

    score_before_step: int
    score_after_step: int
    pipes_after_move: Tuple[PipeSlotState, PipeSlotState, PipeSlotState]


@dataclass
class PassabilityResult:
    """通過可能性チェックの結果。"""

    passable: bool
    pipe_gap: int
    course_length: int
    actions: Optional[List[int]] = None
    steps_to_goal: Optional[int] = None
    reason: str = ""


def _pipe_top_for_id(course: Tuple[int, ...], pipe_id: int) -> int:
    """CourseFlappyBirdEnv.pipe_top と同じ規則（L以上は末尾の値を繰り返す）。"""
    if pipe_id < len(course):
        return course[pipe_id]
    return course[-1]


def build_pipe_schedule(
    course: Tuple[int, ...],
    *,
    pipe_gap: int = 100,
    max_frames: int = 10000,
) -> List[FramePipeSchedule]:
    """コースに対する土管の横方向スケジュールを実環境と同一の浮動小数点演算で生成する。"""
    target_score = len(course)
    next_pipe_id = 0

    init_xs = [
        float(SCREEN_WIDTH),
        float(SCREEN_WIDTH + (SCREEN_WIDTH / 2)),
        float(SCREEN_WIDTH + SCREEN_WIDTH),
    ]
    slots: List[Dict] = []
    for x in init_xs:
        pid = next_pipe_id
        next_pipe_id += 1
        top = _pipe_top_for_id(course, pid)
        slots.append({"pipe_id": pid, "x": x, "top": top, "bottom": top + pipe_gap})

    player_mid_pos = PLAYER_X + PLAYER_WIDTH / 2
    score = 0
    schedule: List[FramePipeSchedule] = []

    for _ in range(max_frames):
        score_before = score

        # 1. 得点判定（移動前の位置で行う：flappy_bird_env.py と同一）
        for p in slots:
            pipe_mid_pos = p["x"] + PIPE_WIDTH / 2
            if pipe_mid_pos <= player_mid_pos < pipe_mid_pos + 4:
                score += 1

        # 2. 土管の移動と再配置（flappy_bird_env.py と同一）
        for p in slots:
            p["x"] += PIPE_VEL_X
            if p["x"] < -PIPE_WIDTH:
                pid = next_pipe_id
                next_pipe_id += 1
                top = _pipe_top_for_id(course, pid)
                p["pipe_id"] = pid
                p["x"] = RECYCLE_PIPE_X
                p["top"] = top
                p["bottom"] = top + pipe_gap

        pipes_snapshot = tuple(
            PipeSlotState(
                pipe_id=p["pipe_id"],
                x=p["x"],
                top=p["top"],
                bottom=p["bottom"],
            )
            for p in slots
        )
        schedule.append(
            FramePipeSchedule(
                score_before_step=score_before,
                score_after_step=score,
                pipes_after_move=pipes_snapshot,
            )
        )

        if score >= target_score:
            break

    return schedule


def _rects_collide(
    ax: float, ay: float, aw: int, ah: int, bx: float, by: float, bw: int, bh: int
) -> bool:
    """pygame.Rect(ax, ay, aw, ah).colliderect(pygame.Rect(bx, by, bw, bh)) と完全一致する判定。"""
    ia_x, ia_y = int(ax), int(ay)
    ib_x, ib_y = int(bx), int(by)
    return (
        ia_x < ib_x + bw
        and ia_x + aw > ib_x
        and ia_y < ib_y + bh
        and ia_y + ah > ib_y
    )


def _check_crash_state(
    player_y: int, pipes: Tuple[PipeSlotState, PipeSlotState, PipeSlotState]
) -> bool:
    """FlappyBirdEnv._check_crash と同一の衝突判定。"""
    if player_y + PLAYER_HEIGHT >= GROUND_Y - 1:
        return True

    for p in pipes:
        up_y = p.top - PIPE_HEIGHT
        low_y = p.bottom
        if _rects_collide(
            PLAYER_X, player_y, PLAYER_WIDTH, PLAYER_HEIGHT, p.x, up_y, PIPE_WIDTH, PIPE_HEIGHT
        ):
            return True
        if _rects_collide(
            PLAYER_X, player_y, PLAYER_WIDTH, PLAYER_HEIGHT, p.x, low_y, PIPE_WIDTH, PIPE_HEIGHT
        ):
            return True
    return False


def _step_bird(player_y: int, player_vel_y: int, action: int) -> Tuple[int, int]:
    """FlappyBirdEnv.step の鳥の縦方向更新（1フレーム分）。"""
    flapped = False
    if action == 1:
        if player_y > -2 * PLAYER_HEIGHT:
            player_vel_y = PLAYER_FLAP_ACC
            flapped = True

    if player_vel_y < PLAYER_MAX_VEL_Y and not flapped:
        player_vel_y += PLAYER_ACC_Y

    max_fall = GROUND_Y - player_y - PLAYER_HEIGHT
    dy = player_vel_y if player_vel_y <= max_fall else max_fall
    next_y = player_y + dy
    return next_y, player_vel_y


def check_course_passability(
    course: Sequence[int],
    *,
    pipe_gap: int = 100,
    top_min: int = 50,
    top_max: int = 250,
) -> PassabilityResult:
    """指定コースに対して、衝突せず完走（score == len(course)）する操作列を厳密探索する。"""
    validated = validate_course(course, top_min=top_min, top_max=top_max)
    target_score = len(validated)
    schedule = build_pipe_schedule(validated, pipe_gap=pipe_gap)

    if not schedule or schedule[-1].score_after_step < target_score:
        return PassabilityResult(
            passable=False,
            pipe_gap=pipe_gap,
            course_length=target_score,
            reason="スケジュール生成上限内に目標得点へ到達しませんでした",
        )

    init_state = (PLAYER_INIT_Y, PLAYER_INIT_VEL_Y)
    current_states: Dict[Tuple[int, int], Optional[Tuple[int, int, int]]] = {
        init_state: None
    }
    history: List[Dict[Tuple[int, int], Optional[Tuple[int, int, int]]]] = [
        current_states
    ]

    flap_limit_y = -2 * PLAYER_HEIGHT
    ground_crash_limit = GROUND_Y - 1 - PLAYER_HEIGHT  # ny >= ground_crash_limit で衝突

    for t, frame in enumerate(schedule):
        # そのフレームで x 方向に鳥と重なり得る土管だけを事前抽出（pygame.Rect の int 切り捨て一致）
        active_pipes: List[Tuple[int, int]] = []
        for p in frame.pipes_after_move:
            ib_x = int(p.x)
            if PLAYER_X < ib_x + PIPE_WIDTH and PLAYER_X + PLAYER_WIDTH > ib_x:
                # 衝突しないためには:
                # 上の土管: int(ny) >= int(p.top - PIPE_HEIGHT) + PIPE_HEIGHT (= p.top)
                # 下の土管: int(ny) + PLAYER_HEIGHT <= p.bottom
                active_pipes.append((p.top, p.bottom - PLAYER_HEIGHT))

        next_states: Dict[Tuple[int, int], Optional[Tuple[int, int, int]]] = {}

        for (y, vel_y) in current_states:
            # action = 0 (IDLE)
            nvel0 = vel_y + PLAYER_ACC_Y if vel_y < PLAYER_MAX_VEL_Y else vel_y
            max_fall = GROUND_Y - y - PLAYER_HEIGHT
            ny0 = y + (nvel0 if nvel0 <= max_fall else max_fall)
            if ny0 < ground_crash_limit:
                iny0 = int(ny0)
                crashed0 = False
                for safe_min_y, safe_max_y in active_pipes:
                    if iny0 < safe_min_y or iny0 > safe_max_y:
                        crashed0 = True
                        break
                if not crashed0:
                    st0 = (ny0, nvel0)
                    if st0 not in next_states:
                        next_states[st0] = (y, vel_y, 0)

            # action = 1 (FLAP)
            if y > flap_limit_y:
                nvel1 = PLAYER_FLAP_ACC
            else:
                nvel1 = vel_y + PLAYER_ACC_Y if vel_y < PLAYER_MAX_VEL_Y else vel_y
            ny1 = y + (nvel1 if nvel1 <= max_fall else max_fall)
            if ny1 < ground_crash_limit:
                iny1 = int(ny1)
                crashed1 = False
                for safe_min_y, safe_max_y in active_pipes:
                    if iny1 < safe_min_y or iny1 > safe_max_y:
                        crashed1 = True
                        break
                if not crashed1:
                    st1 = (ny1, nvel1)
                    if st1 not in next_states:
                        next_states[st1] = (y, vel_y, 1)

        if not next_states:
            return PassabilityResult(
                passable=False,
                pipe_gap=pipe_gap,
                course_length=target_score,
                reason=f"ステップ {t + 1}（通過本数 {frame.score_before_step}）で生存可能な状態がなくなりました",
            )

        history.append(next_states)
        current_states = next_states

        if frame.score_after_step >= target_score:
            goal_state = next(iter(next_states.keys()))
            actions: List[int] = []
            cur = goal_state
            for step_idx in range(t + 1, 0, -1):
                parent = history[step_idx][cur]
                assert parent is not None
                py, pvel, act = parent
                actions.append(act)
                cur = (py, pvel)
            actions.reverse()
            return PassabilityResult(
                passable=True,
                pipe_gap=pipe_gap,
                course_length=target_score,
                actions=actions,
                steps_to_goal=len(actions),
                reason="通過可能（操作列を復元済み）",
            )

    return PassabilityResult(
        passable=False,
        pipe_gap=pipe_gap,
        course_length=target_score,
        reason="目標得点に到達できませんでした",
    )


def replay_actions_in_env(
    course: Sequence[int],
    actions: Sequence[int],
    *,
    pipe_gap: int = 100,
) -> Dict:
    """実環境（CourseFlappyBirdEnv）で操作列を再生し、結果と途中経過を返す。

    環境は L 本の得点到達（成功）でも terminated=True で終わる（担当A 工程3の終端契約）。
    そのため、終了理由 info["end_reason"] が "collision" のときだけ衝突として扱う。
    """
    env = CourseFlappyBirdEnv(pipe_gap=pipe_gap)
    try:
        env.reset(options={"course": list(course)})
        score = 0
        crashed = False
        crash_step: Optional[int] = None
        end_reason: Optional[str] = None
        executed = 0
        last_pipes = env.pipes_state()

        for step_idx, action in enumerate(actions, start=1):
            _, _, terminated, truncated, info = env.step(int(action))
            executed = step_idx
            score = int(info["score"])
            last_pipes = info["pipes"]
            if terminated or truncated:
                end_reason = info["end_reason"]
                if end_reason == "collision":
                    crashed = True
                    crash_step = step_idx
                break

        reached_goal = end_reason == "success"
        return {
            "success": reached_goal,
            "crashed": crashed,
            "crash_step": crash_step,
            "score": score,
            "steps_executed": executed,
            "end_reason": end_reason,
            "last_pipes": last_pipes,
        }
    finally:
        env.close()


def verify_course_with_margin(
    course: Sequence[int],
    *,
    narrow_gap: int = 90,
    normal_gap: int = 100,
) -> Tuple[bool, PassabilityResult, Optional[Dict]]:
    """安全余裕（narrow_gap）で成功操作を探索し、実環境（normal_gap）での再生も確認する。"""
    narrow_res = check_course_passability(course, pipe_gap=narrow_gap)
    if not narrow_res.passable or narrow_res.actions is None:
        return False, narrow_res, None

    replay_res = replay_actions_in_env(
        course, narrow_res.actions, pipe_gap=normal_gap
    )
    if not replay_res["success"]:
        narrow_res.passable = False
        narrow_res.reason = f"狭い隙間({narrow_gap}px)は通過したが、{normal_gap}px実環境再生で失敗: {replay_res}"
        return False, narrow_res, replay_res

    return True, narrow_res, replay_res
