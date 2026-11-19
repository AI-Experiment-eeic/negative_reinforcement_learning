"""学習中の通常コースが、確認なしでも通過可能かを大量の標本で調べる（担当A）。

flappy_exp.samplers.generate_normal_course で通常コースを作り、C のチェッカー
（flappy_exp.passability.check_course_passability）で通過可能かを調べる。
2026-11-17 の実行結果：20 本長、隙間 100px・90px とも 3,000 本中 3,000 本が通過可能
（Mac、10 並列、合計約 8 分）。この結果を根拠に、学習中は 1 本ごとの確認を省くことにした。

使い方（リポジトリ直下で）：
    .venv/bin/python scripts/a_survey_normal_passability.py --workers 10 --per-worker 300
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SURVEY_PURPOSE = "survey_normal_passability"  # 学習・評価とは別の乱数の用途名


def _work(args):
    seed, n, length, gap = args
    from flappy_exp.passability import check_course_passability
    from flappy_exp.samplers import generate_normal_course, purpose_rng

    rng = purpose_rng(seed, SURVEY_PURPOSE)
    bad = []
    for _ in range(n):
        heights = generate_normal_course(rng, length)
        if not check_course_passability(heights, pipe_gap=gap).passable:
            bad.append(list(heights))
    return n, bad


WORST_CASES = {
    "100/170 交互": [100, 170] * 10,
    "170/100 交互": [170, 100] * 10,
    "100,100,170,170 の繰り返し": [100, 100, 170, 170] * 5,
    "全部100": [100] * 20,
    "全部170": [170] * 20,
    "170が10本→100が10本": [170] * 10 + [100] * 10,
    "100が10本→170が10本": [100] * 10 + [170] * 10,
    "100/170 交互（50本長）": [100, 170] * 25,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--per-worker", type=int, default=300)
    ap.add_argument("--length", type=int, default=20)
    ap.add_argument("--gaps", type=int, nargs="+", default=[100, 90])
    ap.add_argument("--seed-base", type=int, default=1000)
    args = ap.parse_args()

    from flappy_exp.passability import check_course_passability

    any_bad = False
    for gap in args.gaps:
        t = time.time()
        jobs = [(args.seed_base + w, args.per_worker, args.length, gap) for w in range(args.workers)]
        with Pool(args.workers) as p:
            results = p.map(_work, jobs)
        total = sum(r[0] for r in results)
        bad = [b for r in results for b in r[1]]
        any_bad |= bool(bad)
        print(f"ランダム標本 length={args.length} gap={gap}: {total} 本中 通過不可 {len(bad)} 本（{time.time() - t:.0f} 秒）")
        for b in bad[:5]:
            print("  例:", b)
        for name, course in WORST_CASES.items():
            ok = check_course_passability(course, pipe_gap=gap).passable
            any_bad |= not ok
            print(f"  厳しい並び gap={gap} {name}: {'通過可' if ok else '通過不可'}")
    return 1 if any_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
