"""担当A：発表用の Flappy Bird 紹介動画（GIF）。1羽の鳥が飛ぶ様子に、遊び方の説明を重ねる。

表示すること：
- 毎コマ「羽ばたく／何もしない」を選ぶこと（羽ばたいた瞬間に「羽ばたき」の印）
- 次にくぐる土管の「すき間」（枠と文字）
- すき間をくぐると +1（くぐった本数）
- 難所（急に高さが変わる所）の印
- 土管や地面にぶつかったら終わり
正式な評価とは別の実行（説明用）。最終テストT は使わない。

例：
  .venv/bin/python scripts/a_intro_video.py \
    --model runs/v4/main/base_seed0/20261119-050746_base-main-v1_s0/model.zip \
    --set data/courses/P2-test.json --course-id P2-test_0015 --out results/demo/intro.gif
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from flappy_exp.course_env import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH, CourseFlappyBirdEnv  # noqa: E402
from flappy_exp.evaluate import sb3_ppo_loader  # noqa: E402

W, H = 288, 512
HEAD, FOOT = 52, 84
ORANGE = (217, 115, 43)
INK = (31, 42, 68)
WHITE = (255, 255, 255)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--course-id", required=True)
    ap.add_argument("--frame-every", type=int, default=2)
    ap.add_argument("--ms", type=int, default=66)
    ap.add_argument("--scale", type=float, default=1.4)
    ap.add_argument("--font", default="/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = json.load(open(a.set))
    if str(data.get("set_name", "")).startswith("T"):
        raise SystemExit("最終テストT は説明動画に使いません")
    course = next(c for c in data["courses"] if c["course_id"] == a.course_id)
    edited = set(course.get("edited_pipe_ids", []))
    f_head = ImageFont.truetype(a.font, 24)
    f_cap = ImageFont.truetype(a.font, 19)
    f_s = ImageFont.truetype(a.font, 16)
    f_big = ImageFont.truetype(a.font, 30)

    policy = sb3_ppo_loader(a.model)()
    env = CourseFlappyBirdEnv(pipe_gap=course["pipe_gap"], render_mode="rgb_array")
    obs, info = env.reset(options={"course": list(course["heights"])})
    flap_t, plus_t, last_score, done = -99, -99, 0, False

    def caption(info: dict, done: bool) -> str:
        if done:
            return "土管や地面に\nぶつかったら、終わり"
        nxt = info["score"]
        if nxt in edited:
            return "高さが急に変わる所が「難所」"
        if info["score"] == 0:
            return "毎コマ「羽ばたく」か\n「何もしない」かを選ぶ"
        return "すき間をくぐると\n+1（くぐった本数）"

    def frame(t: int, info: dict, done: bool) -> Image.Image:
        game = Image.fromarray(env.render())
        d = ImageDraw.Draw(game)
        px, py = env._player_x, env._player_y
        nxt = info["score"]
        for p in info["pipes"]:
            if not p["in_course"] or p["x"] > W or p["x"] + PIPE_WIDTH < 0:
                continue
            if p["pipe_id"] in edited:
                x, y = int(p["x"]) + 2, int(p["bottom"]) + 8
                d.rounded_rectangle((x - 4, y, x + 52, y + 24), 6, fill=ORANGE)
                d.text((x + 2, y + 2), "難所", font=f_s, fill=WHITE)
            if p["pipe_id"] == nxt and not done:  # 次にくぐる土管のすき間
                x0, x1 = int(p["x"]) - 3, int(p["x"]) + PIPE_WIDTH + 3
                d.rectangle((x0, p["top"], x1, p["bottom"]), outline=(255, 235, 59), width=3)
                # 文字はすき間の枠の上（上の土管の上）に置き、鳥に重ならないようにする
                lx, ly = max(4, min(W - 64, x0 - 2)), p["top"] - 32
                d.rounded_rectangle((lx, ly, lx + 60, ly + 26), 6, fill=INK)
                d.text((lx + 6, ly + 3), "すき間", font=f_s, fill=WHITE)
        if t - flap_t < 4 and not done:  # 羽ばたいた直後
            d.rounded_rectangle((px - 6, py - 30, px + 70, py - 6), 6, fill=WHITE)
            d.text((px, py - 29), "羽ばたき", font=f_s, fill=INK)
        if t - plus_t < 12 and not done:
            d.text((px + PLAYER_WIDTH + 4, py - 4), "+1", font=f_big, fill=(255, 235, 59), stroke_width=3, stroke_fill=INK)
        d.rounded_rectangle((6, 6, 170, 36), 8, fill=WHITE)
        d.text((14, 10), f"くぐった本数 {info['score']}", font=f_s, fill=INK)
        if done:
            msg = "ぶつかった！"
            w = d.textlength(msg, font=f_big)
            d.rounded_rectangle(((W - w) / 2 - 14, 200, (W + w) / 2 + 14, 248), 10, fill=(190, 40, 40))
            d.text(((W - w) / 2, 205), msg, font=f_big, fill=WHITE)

        out = Image.new("RGB", (W, HEAD + H + FOOT), INK)
        o = ImageDraw.Draw(out)
        title = "Flappy Bird のしくみ"
        o.text(((W - o.textlength(title, font=f_head)) / 2, 12), title, font=f_head, fill=WHITE)
        out.paste(game, (0, HEAD))
        cap = caption(info, done)
        lines = cap.split("\n")  # 改行は文の切れ目で入れておく
        y = HEAD + H + (FOOT - 26 * len(lines)) / 2
        for line in lines:
            o.text(((W - o.textlength(line, font=f_cap)) / 2, y), line, font=f_cap, fill=WHITE)
            y += 26
        return out.resize((int(out.width * a.scale), int(out.height * a.scale)), Image.LANCZOS)

    frames, t = [frame(0, info, False)], 0
    while not done and t < 20000:
        t += 1
        action = int(policy(obs, info))
        if action == 1:
            flap_t = t
        obs, _, te, tr, info = env.step(action)
        if info["score"] > last_score:
            plus_t, last_score = t, info["score"]
        done = bool(te or tr)
        if t % a.frame_every == 0 or done:
            frames.append(frame(t, info, done))
    frames += [frames[-1]] * int(2500 / a.ms)  # 最後の画面を2.5秒止める
    frames = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=a.ms, loop=0, optimize=True)
    print(info["end_reason"], "passed", info["score"], "frames", len(frames), "seconds", round(len(frames) * a.ms / 1000, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
