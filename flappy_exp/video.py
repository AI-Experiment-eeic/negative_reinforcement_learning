"""比較動画（担当A：video、手順書 11。任意）。

同じコース・同じ表示条件で、複数の鳥（例：条件 A・B・C）を左から並べて飛ばし、GIF にする。
動画は説明用であり、結論は数値の評価に基づける。動画のための実行は正式な評価とは別の実行である。

各パネルには、ラベル、通過本数、ステップ数、画面上の土管ID を表示する。
先に終わった鳥は、最後の画面と結果（CLEAR / CRASH と衝突した場所・土管ID）を表示したまま止める。
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from flappy_exp.course_env import CourseFlappyBirdEnv  # noqa: E402
from flappy_exp.runner import Policy  # noqa: E402

PANEL_W, PANEL_H = 288, 512
_CAUSE = {"pipe_upper": "UPPER PIPE", "pipe_lower": "LOWER PIPE", "ground": "GROUND", "unknown": "UNKNOWN"}


def _fonts():
    if not pygame.font.get_init():
        pygame.font.init()
    return pygame.font.Font(None, 22), pygame.font.Font(None, 34)


def _panel(env: CourseFlappyBirdEnv, info: dict, label: str, done: bool) -> Image.Image:
    font, big = _fonts()
    s = pygame.surfarray.make_surface(env.render().transpose(1, 0, 2))

    def text(t, pos, f=font, fg=(0, 0, 0), bg=(255, 255, 255)):
        s.blit(f.render(t, True, fg, bg), pos)

    text(label, (4, 4))
    text(f"passed {info['score']}/{info['course_length']}   step {info['steps']}", (4, 24))
    for p in info["pipes"]:
        if 0 <= p["x"] < PANEL_W and p["in_course"]:
            text(f"#{p['pipe_id']}", (int(p["x"]) + 12, p["top"] - 20), fg=(255, 255, 255), bg=(40, 90, 40))
    if done:
        if info["end_reason"] == "success":
            lines, color = ["CLEAR!", f"all {info['course_length']} pipes passed"], (30, 140, 60)
        elif info["end_reason"] == "collision":
            pid = info["collision_pipe_id"]
            where = _CAUSE.get(info["collision_cause"], str(info["collision_cause"]))
            lines, color = ["CRASH", where + (f" #{pid}" if pid is not None else "")], (190, 40, 40)
        else:
            lines, color = ["STOPPED", str(info["end_reason"])], (90, 90, 90)
        y = 220
        for i, t in enumerate(lines):
            r = (big if i == 0 else font).render(t, True, (255, 255, 255), color)
            s.blit(r, ((PANEL_W - r.get_width()) // 2, y))
            y += r.get_height() + 4
    return Image.fromarray(pygame.surfarray.array3d(s).transpose(1, 0, 2))


def render_side_by_side(
    course: Sequence[int],
    players: Sequence[Tuple[str, Policy]],
    path: os.PathLike,
    *,
    pipe_gap: int = 100,
    title: Optional[str] = None,
    frame_every: int = 2,
    scale: float = 0.75,
    hold_frames: int = 25,
    max_steps: int = 20_000,
) -> List[dict]:
    """players（ラベルと方策の組）を同じコースで同時に飛ばし、横に並べた GIF を path に保存する。

    返り値は各プレイヤーの最終 info（end_reason・score・collision_* を含む）。
    """
    if not players:
        raise ValueError("players が空です")
    envs = [CourseFlappyBirdEnv(pipe_gap=pipe_gap, render_mode="rgb_array") for _ in players]
    state = []
    for env in envs:
        obs, info = env.reset(options={"course": list(course)})
        state.append([obs, info, False, None])  # obs, info, done, 最後のパネル

    def compose() -> Image.Image:
        panels = []
        for (label, _), env, st in zip(players, envs, state):
            if st[2] and st[3] is not None:
                panels.append(st[3])
            else:
                img = _panel(env, st[1], (f"{title}  " if title else "") + label, st[2])
                if st[2]:
                    st[3] = img
                panels.append(img)
        w, h = int(PANEL_W * scale), int(PANEL_H * scale)
        out = Image.new("RGB", (w * len(panels) + 4 * (len(panels) - 1), h), (255, 255, 255))
        for i, p in enumerate(panels):
            out.paste(p.resize((w, h), Image.LANCZOS), (i * (w + 4), 0))
        return out

    frames = [compose()]
    t = 0
    while not all(st[2] for st in state):
        t += 1
        if t > max_steps:
            raise RuntimeError("max_steps を超えました")
        for (label, policy), env, st in zip(players, envs, state):
            if st[2]:
                continue
            obs, _, te, tr, info = env.step(int(policy(st[0], st[1])))
            st[0], st[1] = obs, info
            if te or tr:
                st[2] = True
        if t % frame_every == 0 or all(st[2] for st in state):
            frames.append(compose())
    frames += [frames[-1]] * hold_frames
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=33 * frame_every, loop=0, optimize=True)
    # env.close() は pygame.quit() でフォントも閉じるので呼ばない（同じプロセスで続けて作れるようにする）
    return [st[1] for st in state]
