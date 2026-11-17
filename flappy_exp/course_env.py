"""コース指定環境（担当A：course_env）。

flappy-bird-gymnasium 0.4.0 の FlappyBirdEnv を継承し、土管の高さを乱数ではなく
指定したコース（各土管の「隙間の上端 y 座標」の列）から順に取り出す。

- コースは reset(options={"course": [...]}) で渡す。値は px 単位の整数で、画面の下向きが正。
- 土管には 0 始まりの ID を振る。最初の 3 本が ID 0,1,2。それ以降は再配置のたびに次の ID を割り当てる。
- 観測生成・物理・報酬は元の環境のまま変えない（use_lidar=False の 12 次元観測）。
- コース長 L を超える ID の土管は「末尾の土管」とし、高さはコース最後の値を繰り返す。
  この土管は観測には映るが、L 本の得点に達する前には衝突しない（docs/A_env_record.md 参照）。

終端の契約（工程3）：
- 成功：衝突せずに得点が L（コース長）に達したステップで terminated=True、end_reason="success"。
- 失敗：衝突したステップで terminated=True、end_reason="collision"。同じステップで得点が L に
  達していても衝突を優先して失敗とする。
- truncated は外部都合の打切り（max_episode_steps）だけに使い、end_reason="truncated" とする。
- 衝突の原因と土管 ID は、ゲームが衝突を判定した直後の実際の位置から記録する（得点からは推定しない）。
  原因は "ground"（土管 ID なし）、"pipe_upper"、"pipe_lower"、"unknown"（特定できない場合）。
"""

from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pygame
from flappy_bird_gymnasium.envs.constants import (
    PIPE_HEIGHT,
    PIPE_WIDTH,
    PLAYER_HEIGHT,
    PLAYER_WIDTH,
)
from flappy_bird_gymnasium.envs.flappy_bird_env import FlappyBirdEnv

END_SUCCESS = "success"
END_COLLISION = "collision"
END_TRUNCATED = "truncated"

CAUSE_GROUND = "ground"
CAUSE_PIPE_UPPER = "pipe_upper"
CAUSE_PIPE_LOWER = "pipe_lower"
CAUSE_UNKNOWN = "unknown"

# 計画書の編集コースの上端の範囲（初期案）。通常コース（100〜170）もこの範囲に収まる。
DEFAULT_TOP_MIN = 50
DEFAULT_TOP_MAX = 250


def validate_course(
    course: Sequence[int],
    *,
    top_min: int = DEFAULT_TOP_MIN,
    top_max: int = DEFAULT_TOP_MAX,
    length: Optional[int] = None,
) -> tuple:
    """コースを検査し、Python の int からなる tuple にして返す。不正なら ValueError を出す。

    受け付けないもの：空の列、length と一致しない長さ、整数以外（bool・小数・文字列）、
    範囲 [top_min, top_max] の外の値。
    """
    if course is None:
        raise ValueError("course が指定されていません")
    if isinstance(course, (str, bytes)):
        raise ValueError("course は整数の列で指定してください")
    try:
        values = list(course)
    except TypeError as e:
        raise ValueError("course は整数の列で指定してください") from e
    if len(values) == 0:
        raise ValueError("course が空です")
    if length is not None and len(values) != length:
        raise ValueError(f"course の長さが {len(values)} です（期待値 {length}）")

    out = []
    for i, v in enumerate(values):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral):
            raise ValueError(f"course[{i}]={v!r} は整数ではありません")
        v = int(v)
        if not (top_min <= v <= top_max):
            raise ValueError(
                f"course[{i}]={v} が範囲 [{top_min}, {top_max}] の外にあります"
            )
        out.append(v)
    return tuple(out)


class CourseFlappyBirdEnv(FlappyBirdEnv):
    """指定したコースをプレイする Flappy Bird 環境。"""

    def __init__(
        self,
        *,
        pipe_gap: int = 100,
        top_min: int = DEFAULT_TOP_MIN,
        top_max: int = DEFAULT_TOP_MAX,
        course_length: Optional[int] = None,
        max_episode_steps: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        if kwargs.pop("use_lidar", False):
            raise ValueError("本実験では use_lidar=False（12 次元観測）に固定しています")
        if kwargs.get("score_limit") is not None:
            raise ValueError(
                "score_limit は使いません（L 本到達の判定は本環境の終端契約で行います）"
            )
        super().__init__(pipe_gap=pipe_gap, use_lidar=False, **kwargs)

        ground_y = self._ground["y"]
        if not (0 < top_min <= top_max):
            raise ValueError("top_min と top_max が不正です")
        if top_max + pipe_gap >= ground_y:
            raise ValueError(
                f"top_max + pipe_gap ({top_max + pipe_gap}) が地面の高さ {ground_y} 以上です"
            )
        self._top_min = int(top_min)
        self._top_max = int(top_max)
        self._course_length = course_length
        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("max_episode_steps は正の整数で指定してください")
        self._max_episode_steps = max_episode_steps

        self._course: Optional[tuple] = None
        self._steps = 0
        self._done = True
        self._end_reason: Optional[str] = None
        self._collision_cause: Optional[str] = None
        self._collision_pipe_id: Optional[int] = None
        self._next_pipe_id = 0
        self._pending_ids: List[int] = []
        self._slot_ids: List[int] = []

    # ------------------------------------------------------------------ API
    @property
    def course(self) -> Optional[tuple]:
        return self._course

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        options = dict(options or {})
        if "course" not in options:
            raise ValueError("reset(options={'course': [...]}) でコースを指定してください")
        self._course = validate_course(
            options["course"],
            top_min=self._top_min,
            top_max=self._top_max,
            length=self._course_length,
        )
        self._next_pipe_id = 0
        self._pending_ids = []
        self._steps = 0
        self._done = False
        self._end_reason = None
        self._collision_cause = None
        self._collision_pipe_id = None

        obs, info = super().reset(seed=seed, options=options)

        # 親の reset は _get_random_pipe を 3 回呼び、その結果を順に 3 つの枠に入れる
        assert len(self._pending_ids) == len(self._upper_pipes) == 3
        self._slot_ids = list(self._pending_ids)
        self._pending_ids = []
        return obs, self._augment_info(info)

    def step(self, action):
        if self._done:
            raise RuntimeError("エピソードは終了しています。reset() を呼んでください")
        xs_before = [p["x"] for p in self._upper_pipes]
        # 親の terminated は「衝突した」ことだけを表す（0.4.0 では score_limit 未使用時に truncated は立たない）
        obs, reward, crashed, _, info = super().step(action)
        self._steps += 1

        # 親の step は枠の順に土管を動かし、画面外に出た枠で _get_random_pipe を呼ぶ。
        # 再配置された枠は x が増えているので、その枠に新しい ID を順に割り当てる。
        recycled = [
            i for i, (xb, p) in enumerate(zip(xs_before, self._upper_pipes)) if p["x"] > xb
        ]
        if len(recycled) != len(self._pending_ids):
            raise RuntimeError("土管の再配置と ID の割当てが対応しません")
        for slot, pid in zip(recycled, self._pending_ids):
            self._slot_ids[slot] = pid
        self._pending_ids = []

        terminated = truncated = False
        if crashed:  # 同じステップで L 本に達していても衝突を優先する
            terminated = True
            self._end_reason = END_COLLISION
            self._collision_cause, self._collision_pipe_id = self._classify_collision()
        elif self._score >= len(self._course):
            terminated = True
            self._end_reason = END_SUCCESS
        elif self._max_episode_steps is not None and self._steps >= self._max_episode_steps:
            truncated = True
            self._end_reason = END_TRUNCATED
        self._done = terminated or truncated

        return obs, reward, terminated, truncated, self._augment_info(info)

    def pipe_top(self, pipe_id: int) -> int:
        """土管 ID に対応する上端の高さ。L 以上の ID ではコース最後の値を返す。"""
        assert self._course is not None
        if pipe_id < len(self._course):
            return self._course[pipe_id]
        return self._course[-1]

    def pipes_state(self) -> List[Dict[str, Any]]:
        """現在の 3 本の土管（ID・x・上端・下端）を x の昇順で返す。"""
        rows = []
        for pid, up, low in zip(self._slot_ids, self._upper_pipes, self._lower_pipes):
            rows.append(
                {
                    "pipe_id": pid,
                    "x": up["x"],
                    "top": up["y"] + PIPE_HEIGHT,
                    "bottom": low["y"],
                    "in_course": pid < len(self._course),
                }
            )
        return sorted(rows, key=lambda r: r["x"])

    # ------------------------------------------------------------ internals
    def _get_random_pipe(self):
        """親の乱数生成を置き換え、コースの次の高さで土管を作る。"""
        pid = self._next_pipe_id
        self._next_pipe_id += 1
        self._pending_ids.append(pid)
        top = self.pipe_top(pid)
        # x 座標は親の実装と同じ式（0.4.0：screen_width + PIPE_WIDTH + screen_width*0.2）
        pipe_x = self._screen_width + PIPE_WIDTH + (self._screen_width * 0.2)
        return [
            {"x": pipe_x, "y": top - PIPE_HEIGHT},  # 上の土管（下端が隙間の上端）
            {"x": pipe_x, "y": top + self._pipe_gap},  # 下の土管（上端が隙間の下端）
        ]

    def _classify_collision(self):
        """衝突の原因と土管 ID を、ゲーム本体（0.4.0 の _check_crash）と同じ判定順で求める。

        地面の判定を先に行い、当たっていれば土管 ID は付けない。土管は pygame.Rect で
        重なりを調べる。重なる土管が 1 本に定まらない場合は "unknown" とする。
        """
        if self._player_y + PLAYER_HEIGHT >= self._ground["y"] - 1:
            return CAUSE_GROUND, None
        bird = pygame.Rect(self._player_x, self._player_y, PLAYER_WIDTH, PLAYER_HEIGHT)
        hits = []
        for pid, up, low in zip(self._slot_ids, self._upper_pipes, self._lower_pipes):
            if bird.colliderect(pygame.Rect(up["x"], up["y"], PIPE_WIDTH, PIPE_HEIGHT)):
                hits.append((CAUSE_PIPE_UPPER, pid))
            if bird.colliderect(pygame.Rect(low["x"], low["y"], PIPE_WIDTH, PIPE_HEIGHT)):
                hits.append((CAUSE_PIPE_LOWER, pid))
        if len(hits) == 1:
            return hits[0]
        return CAUSE_UNKNOWN, None

    def _augment_info(self, info: Dict) -> Dict:
        info = dict(info)
        info["course_length"] = len(self._course)
        info["pipes"] = self.pipes_state()
        info["steps"] = self._steps
        info["end_reason"] = self._end_reason
        info["completed"] = self._end_reason == END_SUCCESS
        info["collision_cause"] = self._collision_cause
        info["collision_pipe_id"] = self._collision_pipe_id
        return info
