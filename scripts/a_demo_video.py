"""担当A：発表用の説明動画（GIF）。練習前の鳥と練習後の鳥を、同じコースで左右に並べて飛ばす。

- 日本語の見出し、難所の印（土管の上の「難所」）、くぐった本数、ぶつかった瞬間の表示を付ける。
- 正式な評価とは別の実行（説明用）。最終テストT は使わない（開発用テスト P2-test などを使う）。
- 日本語の文字は macOS のヒラギノを使う（--font で変えられる）。

例：
  .venv/bin/python scripts/a_demo_video.py \
    --left runs/v4/main/base_seed0/20261119-050746_base-main-v1_s0/model.zip --left-label "練習前の鳥" \
    --right runs/extra/v4/main/E_seed0/20261119-064022_E_s0/model.zip --right-label "難所で練習した鳥" \
    --set data/courses/P2-test.json --course-id P2-test_0015 --stop-after 20 --out results/demo/overview.gif
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from flappy_exp.course_env import CourseFlappyBirdEnv  # noqa: E402
from flappy_exp.evaluate import sb3_ppo_loader  # noqa: E402

PANEL_W, PANEL_H = 288, 512
HEAD = 64
ORANGE = (217, 115, 43)
INK = (31, 42, 68)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--left-label", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--right-label", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--course-id", required=True)
    ap.add_argument("--stop-after", type=int, default=20, help="右の鳥がこの本数をくぐったら止める")
    ap.add_argument("--frame-every", type=int, default=3)
    ap.add_argument("--ms", type=int, default=50, help="1フレームの表示時間（ミリ秒）")
    ap.add_argument("--scale", type=float, default=1.25)
    ap.add_argument("--font", default="/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = json.load(open(a.set))
    if str(data.get("set_name", "")).startswith("T"):
        raise SystemExit("最終テストT は説明動画に使いません")
    course = next(c for c in data["courses"] if c["course_id"] == a.course_id)
    edited = set(course.get("edited_pipe_ids", []))
    f_head = ImageFont.truetype(a.font, 26)
    f_small = ImageFont.truetype(a.font, 18)
    f_big = ImageFont.truetype(a.font, 34)

    players = [(a.left_label, sb3_ppo_loader(a.left)()), (a.right_label, sb3_ppo_loader(a.right)())]
    envs = [CourseFlappyBirdEnv(pipe_gap=course["pipe_gap"], render_mode="rgb_array") for _ in players]
    st = []
    for env in envs:
        obs, info = env.reset(options={"course": list(course["heights"])})
        st.append({"obs": obs, "info": info, "done": False, "last": None})

    def panel(i: int) -> Image.Image:
        s = st[i]
        if s["done"] and s["last"] is not None:
            return s["last"]
        img = Image.fromarray(envs[i].render())
        d = ImageDraw.Draw(img)
        info = s["info"]
        for p in info["pipes"]:
            if p["in_course"] and p["pipe_id"] in edited and -40 < p["x"] < PANEL_W:
                # 下の土管の上端のすぐ下に付ける（上の土管に付けると画面の外に出ることがある）
                x, y = int(p["x"]) + 2, int(p["bottom"]) + 8
                d.rounded_rectangle((x - 4, y, x + 52, y + 24), 6, fill=ORANGE)
                d.text((x + 2, y + 1), "難所", font=f_small, fill=(255, 255, 255))
        d.rounded_rectangle((6, 6, 200, 40), 8, fill=(255, 255, 255))
        d.text((14, 9), f"くぐった本数 {info['score']}", font=f_small, fill=INK)
        if s["done"]:
            msg, color = ("ぶつかった！", (190, 40, 40)) if info["end_reason"] == "collision" else ("ゴール！", (30, 140, 60))
            w = d.textlength(msg, font=f_big)
            d.rounded_rectangle(((PANEL_W - w) / 2 - 14, 210, (PANEL_W + w) / 2 + 14, 262), 10, fill=color)
            d.text(((PANEL_W - w) / 2, 214), msg, font=f_big, fill=(255, 255, 255))
            s["last"] = img
        return img

    def compose() -> Image.Image:
        gap = 12
        out = Image.new("RGB", (PANEL_W * 2 + gap, PANEL_H + HEAD), (246, 244, 238))
        d = ImageDraw.Draw(out)
        for i, (label, _) in enumerate(players):
            x0 = i * (PANEL_W + gap)
            d.rounded_rectangle((x0, 4, x0 + PANEL_W, HEAD - 8), 10, fill=INK if i == 0 else ORANGE)
            w = d.textlength(label, font=f_head)
            d.text((x0 + (PANEL_W - w) / 2, 14), label, font=f_head, fill=(255, 255, 255))
            out.paste(panel(i), (x0, HEAD))
        return out.resize((int(out.width * a.scale), int(out.height * a.scale)), Image.LANCZOS)

    frames = [compose()]
    t = 0
    while True:
        t += 1
        for (label, policy), env, s in zip(players, envs, st):
            if s["done"]:
                continue
            obs, _, te, tr, info = env.step(int(policy(s["obs"], s["info"])))
            s["obs"], s["info"] = obs, info
            s["done"] = bool(te or tr)
        right_far = st[1]["info"]["score"] >= a.stop_after
        if t % a.frame_every == 0:
            frames.append(compose())
        if (st[0]["done"] and right_far) or all(s["done"] for s in st) or t > 20000:
            break
    frames.append(compose())
    frames += [frames[-1]] * int(2000 / a.ms)  # 最後の画面を2秒止める
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # 色数を減らしてファイルを小さくする（スライドに貼りやすい大きさにする）
    pal = frames[len(frames) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=a.ms, loop=0, optimize=True)
    for (label, _), s in zip(players, st):
        print(label, s["info"]["end_reason"] if s["done"] else "running", "passed", s["info"]["score"])
    print("frames", len(frames), "seconds", round(len(frames) * a.ms / 1000, 1), a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
