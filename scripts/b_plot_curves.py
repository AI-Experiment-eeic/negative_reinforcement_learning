"""担当B：分岐学習の学習曲線（M）を、条件ごとに seed 間の平均と標準偏差でまとめる（手順書の工程12）。

各分岐学習の実行フォルダにある `curve.csv`（追加学習ステップごとの M の平均通過本数）を集める。
`run.json` で状態・区分・条件・学習seedを確かめ、条件ごとに平均と標準偏差を出して、表とグラフにする。

- `status=complete` で、区分が `--category`（既定 main）の分岐学習（stage=branch）だけを使う。
- 同じ（条件, seed）の実行が2つ以上あれば止まる（再実行のログを黙って混ぜない）。採用する実行フォルダを直接指定する。
- 同じ条件の seed どうしで評価したステップ数が違うときは、最初の seed のステップに線形補間してそろえ、その旨を表示する。
- M は学習の経過を確かめるためのセットで、最終テストではない。結論には使わない。

使い方（作業フォルダで）：
  .venv/bin/python scripts/b_plot_curves.py
  .venv/bin/python scripts/b_plot_curves.py --runs runs/v4/main runs/extra/v4/main --conditions A B C D E
出力（既定 runs/curves/、git管理外）：
  curves_M.png         条件ごとの平均（線）と ± 標準偏差（帯）
  curves_M_summary.csv 条件・ステップごとの seed 数・平均・標準偏差・最小・最大
  curves_M_seeds.csv   seedごとの値（元データ）
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
COLORS = {"A": "#6B7384", "B": "#2F6FB0", "C": "#B8501A", "D": "#6E4E9E", "E": "#2A7A6B"}


def find_runs(paths):
    found = []
    for p in paths:
        p = Path(p)
        if not p.is_absolute():
            p = REPO / p
        if not p.exists():
            raise SystemExit(f"フォルダがありません: {p}")
        found.extend(sorted(q.parent for q in p.rglob("run.json") if "handoff" not in q.parts))
    return sorted(set(found))


def read_curve(path: Path, set_name: str):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "branch_steps" not in rows[0] or "mean_passed" not in rows[0]:
        raise SystemExit(f"{path}: branch_steps と mean_passed の列がありません")
    rows = [r for r in rows if r.get("set_name", set_name) == set_name]
    steps = np.array([int(float(r["branch_steps"])) for r in rows])
    vals = np.array([float(r["mean_passed"]) for r in rows])
    order = np.argsort(steps, kind="stable")
    return steps[order], vals[order]


def main() -> int:
    ap = argparse.ArgumentParser(description="分岐学習の学習曲線（M）を条件ごとにまとめる")
    ap.add_argument("--runs", nargs="+", default=["runs/v4/main"], help="実行フォルダ、またはその上位フォルダ")
    ap.add_argument("--category", default="main")
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--set-name", default="M")
    ap.add_argument("--max-passed", type=float, default=50, help="縦軸の上限（M は50本）")
    ap.add_argument("--out-dir", default=str(REPO / "runs" / "curves"))
    args = ap.parse_args()

    series = {}  # (condition, seed) -> (steps, vals, run_id)
    for d in find_runs(args.runs):
        rec = json.loads((d / "run.json").read_text())
        if rec.get("stage") != "branch" or rec.get("condition") not in args.conditions:
            continue
        if rec.get("category") != args.category:
            continue
        if rec.get("status") != "complete":
            raise SystemExit(f"{d}: 状態が complete ではありません（{rec.get('status')!r}）")
        curve = d / "curve.csv"
        if not curve.is_file():
            raise SystemExit(f"{d}: curve.csv がありません")
        key = (rec["condition"], int(rec["seeds"]["train"]))
        if key in series:
            raise SystemExit(
                f"条件{key[0]}・seed {key[1]} の実行が2つあります（{series[key][2]} と {rec.get('run_id')}）。"
                "採用する実行フォルダだけを --runs に指定してください"
            )
        steps, vals = read_curve(curve, args.set_name)
        series[key] = (steps, vals, rec.get("run_id"))

    if not series:
        raise SystemExit("使える学習曲線がありません（--runs・--category・--conditions を確かめてください）")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary, per_seed = [], []
    plotted = {}
    for cond in args.conditions:
        seeds = sorted(s for (c, s) in series if c == cond)
        if not seeds:
            print(f"条件{cond}：学習曲線がない（スキップ）")
            continue
        grid = series[(cond, seeds[0])][0]
        stack, interpolated = [], False
        for s in seeds:
            st, v, rid = series[(cond, s)]
            if len(st) != len(grid) or np.any(st != grid):
                interpolated = True
                v = np.interp(grid, st, v)
            stack.append(v)
            for x, y in zip(st, series[(cond, s)][1]):
                per_seed.append({"condition": cond, "seed": s, "run_id": rid, "branch_steps": int(x), "mean_passed": float(y)})
        arr = np.vstack(stack)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
        for i, x in enumerate(grid):
            summary.append({
                "condition": cond, "branch_steps": int(x), "n_seeds": len(seeds),
                "mean": round(float(mean[i]), 3), "sd": round(float(sd[i]), 3),
                "min": round(float(arr[:, i].min()), 3), "max": round(float(arr[:, i].max()), 3),
            })
        plotted[cond] = (grid, mean, sd, len(seeds))
        note = "（seedごとのステップを最初のseedにそろえて補間）" if interpolated else ""
        print(f"条件{cond}：seed {seeds}、{len(grid)}点、最初 {mean[0]:.2f} → 最後 {mean[-1]:.2f} ± {sd[-1]:.2f}{note}")

    tag = args.set_name
    for name, rows in ((f"curves_{tag}_summary.csv", summary), (f"curves_{tag}_seeds.csv", per_seed)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=200)
    for cond, (grid, mean, sd, n) in plotted.items():
        x = grid / 1e6
        color = COLORS.get(cond, None)
        ax.plot(x, mean, color=color, linewidth=3, marker="o", markersize=5, label=f"Condition {cond} (n={n})")
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
    ax.set_xlabel("Additional training steps (millions)", fontsize=16)
    ax.set_ylabel(f"Mean pipes passed on {tag} (out of {int(args.max_passed)})", fontsize=16)
    ax.set_ylim(0, args.max_passed)
    ax.set_xlim(left=0)
    ax.tick_params(labelsize=14)
    ax.grid(True, color="#D8D2C2", linewidth=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=14, frameon=False, loc="upper left")
    fig.tight_layout()
    png = out / f"curves_{tag}.png"
    fig.savefig(png)
    print(f"グラフ: {png}\n表: {out / f'curves_{tag}_summary.csv'}、{out / f'curves_{tag}_seeds.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
