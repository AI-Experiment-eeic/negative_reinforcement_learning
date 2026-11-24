"""評価結果CSVの集計・統計比較・衝突内訳分析モジュール（担当C）。

担当Aの `scripts/a_eval.py collect` が出力する検査済みCSV（または `evaluate.py` 出力CSV）を読み込み、
計画書 第10章〜第12章に従い以下の成果物を生成する:
1. seed別指標 (`seed_metrics.csv`): (condition, train_seed, set_name) ごとの完走率・平均通過本数・中央値・IQR
2. 条件別サマリー (`condition_summary.csv`): seed間の平均・SD・95%信頼区間（t分布）・最小/最大
3. 条件間ペアワイズ比較 (`pairwise_comparisons.csv`): 同一seed対応の差分・95%CI・勝敗数
4. 衝突内訳・編集土管付近の分析 (`collision_breakdown.csv`): 衝突原因内訳および `edited_pipe_ids` との距離分析
5. Markdownレポート (`summary.md`)
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from flappy_exp.evaluate import CSV_COLUMNS, read_results_csv, validate_results

# t分布の97.5%分位点（両側95%信頼区間用、自由度 df = n_seeds - 1）
_T_CRIT_95: Dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
}

DEFAULT_COMPARISON_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("A", "base"),
    ("B", "base"),
    ("C", "base"),
    ("D", "base"),
    ("E", "base"),
    ("B", "A"),
    ("C", "A"),
    ("D", "A"),
    ("E", "A"),
    ("C", "B"),
    ("D", "E"),
    ("D", "C"),
    ("E", "B"),
)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """線形補間による分位点（numpy.percentile 相当）。"""
    if not sorted_vals:
        return float("nan")
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _mean_sd_ci95(values: Sequence[float]) -> Tuple[float, float, float, float]:
    """(mean, sample_sd, ci95_low, ci95_high) を返す。n < 2 のとき sd=0, ci=nan。"""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    m = statistics.fmean(values)
    if n == 1:
        return m, 0.0, float("nan"), float("nan")
    sd = statistics.stdev(values)
    df = n - 1
    t_crit = _T_CRIT_95.get(df, 1.959963984540054)
    half = t_crit * (sd / math.sqrt(n))
    return m, sd, m - half, m + half


def load_edited_pipe_map(course_dirs: Iterable[Path]) -> Dict[str, List[int]]:
    """指定ディレクトリ群の `*.jsonl` から `course_id -> edited_pipe_ids` の辞書を構築する。"""
    mapping: Dict[str, List[int]] = {}
    for d in course_dirs:
        p = Path(d)
        if not p.exists():
            continue
        files = [p] if p.is_file() else sorted(p.glob("*.jsonl"))
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "course_id" in obj:
                        mapping[str(obj["course_id"])] = [int(x) for x in obj.get("edited_pipe_ids", [])]
    return mapping


def compute_seed_metrics(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """(experiment_version, condition, train_seed, eval_set_version, set_name) 単位の指標を算出する。"""
    groups: Dict[Tuple[str, str, int, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (
            str(r["experiment_version"]),
            str(r["condition"]),
            int(r["train_seed"]),
            str(r["eval_set_version"]),
            str(r["set_name"]),
        )
        groups.setdefault(key, []).append(r)

    out: List[Dict[str, Any]] = []
    for key in sorted(groups.keys(), key=lambda k: (k[0], k[3], k[4], k[1], k[2])):
        exp_ver, cond, seed, set_ver, set_name = key
        items = groups[key]
        n = len(items)
        passed_vals = sorted(float(x["passed"]) for x in items)
        completed_count = sum(1 for x in items if bool(x["completed"]))
        steps_vals = [float(x["steps"]) for x in items]
        q25 = _quantile(passed_vals, 0.25)
        q50 = _quantile(passed_vals, 0.50)
        q75 = _quantile(passed_vals, 0.75)
        sd_p = statistics.stdev(passed_vals) if n >= 2 else 0.0
        out.append(
            {
                "experiment_version": exp_ver,
                "condition": cond,
                "train_seed": seed,
                "eval_set_version": set_ver,
                "set_name": set_name,
                "model_id": str(items[0]["model_id"]),
                "n_courses": n,
                "completed_courses": completed_count,
                "completion_rate": completed_count / n if n else 0.0,
                "mean_passed": statistics.fmean(passed_vals),
                "sd_passed": sd_p,
                "median_passed": q50,
                "q25_passed": q25,
                "q75_passed": q75,
                "iqr_passed": q75 - q25,
                "min_passed": passed_vals[0],
                "max_passed": passed_vals[-1],
                "mean_steps": statistics.fmean(steps_vals),
            }
        )
    return out


def compute_condition_summary(
    seed_metrics: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """条件×セット単位で seed 間集約（平均・SD・95%CI）および全エピソード分布指標を算出する。"""
    sm_groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for sm in seed_metrics:
        key = (
            str(sm["experiment_version"]),
            str(sm["condition"]),
            str(sm["eval_set_version"]),
            str(sm["set_name"]),
        )
        sm_groups.setdefault(key, []).append(sm)

    ep_groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (
            str(r["experiment_version"]),
            str(r["condition"]),
            str(r["eval_set_version"]),
            str(r["set_name"]),
        )
        ep_groups.setdefault(key, []).append(r)

    cond_order = {"base": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
    sorted_keys = sorted(
        sm_groups.keys(),
        key=lambda k: (k[0], k[2], k[3], cond_order.get(k[1], 99), k[1]),
    )

    out: List[Dict[str, Any]] = []
    for key in sorted_keys:
        exp_ver, cond, set_ver, set_name = key
        sms = sorted(sm_groups[key], key=lambda x: int(x["train_seed"]))
        eps = ep_groups.get(key, [])
        n_seeds = len(sms)
        comp_rates = [float(x["completion_rate"]) for x in sms]
        mean_passeds = [float(x["mean_passed"]) for x in sms]
        med_passeds = [float(x["median_passed"]) for x in sms]
        iqr_passeds = [float(x["iqr_passed"]) for x in sms]

        cr_mean, cr_sd, cr_lo, cr_hi = _mean_sd_ci95(comp_rates)
        mp_mean, mp_sd, mp_lo, mp_hi = _mean_sd_ci95(mean_passeds)

        ep_passed = sorted(float(x["passed"]) for x in eps)
        ep_completed = sum(1 for x in eps if bool(x["completed"]))
        ep_q25 = _quantile(ep_passed, 0.25)
        ep_q50 = _quantile(ep_passed, 0.50)
        ep_q75 = _quantile(ep_passed, 0.75)

        out.append(
            {
                "experiment_version": exp_ver,
                "condition": cond,
                "eval_set_version": set_ver,
                "set_name": set_name,
                "n_seeds": n_seeds,
                "total_episodes": len(eps),
                "completion_rate_mean": cr_mean,
                "completion_rate_sd": cr_sd,
                "completion_rate_ci95_low": cr_lo,
                "completion_rate_ci95_high": cr_hi,
                "completion_rate_pooled": (ep_completed / len(eps)) if eps else 0.0,
                "mean_passed_mean": mp_mean,
                "mean_passed_sd": mp_sd,
                "mean_passed_ci95_low": mp_lo,
                "mean_passed_ci95_high": mp_hi,
                "mean_passed_min_seed": min(mean_passeds),
                "mean_passed_max_seed": max(mean_passeds),
                "seed_median_passed_mean": statistics.fmean(med_passeds),
                "seed_iqr_passed_mean": statistics.fmean(iqr_passeds),
                "pooled_median_passed": ep_q50,
                "pooled_iqr_passed": ep_q75 - ep_q25,
            }
        )
    return out


def compute_pairwise_comparisons(
    seed_metrics: Sequence[Dict[str, Any]],
    pairs: Sequence[Tuple[str, str]] = DEFAULT_COMPARISON_PAIRS,
) -> List[Dict[str, Any]]:
    """同一 train_seed で対応づけた条件間差分（target - reference）を算出する。"""
    by_ctx: Dict[Tuple[str, str, str], Dict[Tuple[str, int], Dict[str, Any]]] = {}
    for sm in seed_metrics:
        ctx = (str(sm["experiment_version"]), str(sm["eval_set_version"]), str(sm["set_name"]))
        by_ctx.setdefault(ctx, {})[(str(sm["condition"]), int(sm["train_seed"]))] = sm

    out: List[Dict[str, Any]] = []
    for ctx in sorted(by_ctx.keys()):
        exp_ver, set_ver, set_name = ctx
        table = by_ctx[ctx]
        seeds = sorted({s for (_, s) in table.keys()})
        for target, ref in pairs:
            paired_seeds = [s for s in seeds if (target, s) in table and (ref, s) in table]
            if not paired_seeds:
                continue
            diff_cr = [
                float(table[(target, s)]["completion_rate"]) - float(table[(ref, s)]["completion_rate"])
                for s in paired_seeds
            ]
            diff_mp = [
                float(table[(target, s)]["mean_passed"]) - float(table[(ref, s)]["mean_passed"])
                for s in paired_seeds
            ]
            dcr_mean, dcr_sd, dcr_lo, dcr_hi = _mean_sd_ci95(diff_cr)
            dmp_mean, dmp_sd, dmp_lo, dmp_hi = _mean_sd_ci95(diff_mp)
            wins_mp = sum(1 for d in diff_mp if d > 1e-12)
            losses_mp = sum(1 for d in diff_mp if d < -1e-12)
            ties_mp = len(diff_mp) - wins_mp - losses_mp

            out.append(
                {
                    "experiment_version": exp_ver,
                    "eval_set_version": set_ver,
                    "set_name": set_name,
                    "target_condition": target,
                    "reference_condition": ref,
                    "n_paired_seeds": len(paired_seeds),
                    "diff_completion_rate_mean": dcr_mean,
                    "diff_completion_rate_sd": dcr_sd,
                    "diff_completion_rate_ci95_low": dcr_lo,
                    "diff_completion_rate_ci95_high": dcr_hi,
                    "diff_mean_passed_mean": dmp_mean,
                    "diff_mean_passed_sd": dmp_sd,
                    "diff_mean_passed_ci95_low": dmp_lo,
                    "diff_mean_passed_ci95_high": dmp_hi,
                    "wins_mean_passed": wins_mp,
                    "ties_mean_passed": ties_mp,
                    "losses_mean_passed": losses_mp,
                }
            )
    return out


def compute_collision_breakdown(
    rows: Sequence[Dict[str, Any]],
    edited_pipe_map: Optional[Dict[str, List[int]]] = None,
) -> List[Dict[str, Any]]:
    """条件×セットごとの衝突原因内訳、および編集土管付近での衝突率を算出する。"""
    edited_pipe_map = edited_pipe_map or {}
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (
            str(r["experiment_version"]),
            str(r["condition"]),
            str(r["eval_set_version"]),
            str(r["set_name"]),
        )
        groups.setdefault(key, []).append(r)

    cond_order = {"base": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: (k[0], k[2], k[3], cond_order.get(k[1], 99), k[1]),
    )

    out: List[Dict[str, Any]] = []
    for key in sorted_keys:
        exp_ver, cond, set_ver, set_name = key
        items = groups[key]
        total = len(items)
        failures = [x for x in items if str(x["end_reason"]) != "success"]
        n_fail = len(failures)

        cause_counts: Dict[str, int] = {}
        exact_edited_hits = 0
        near_edited_hits = 0
        span_edited_hits = 0
        edited_known_failures = 0

        for f in failures:
            cause = str(f.get("collision_cause") or f.get("end_reason") or "unknown")
            cause_counts[cause] = cause_counts.get(cause, 0) + 1

            cid = str(f["course_id"])
            cpid = f.get("collision_pipe_id")
            epids = edited_pipe_map.get(cid)
            if epids and cpid not in (None, ""):
                edited_known_failures += 1
                cpid_int = int(cpid)
                if cpid_int in epids:
                    exact_edited_hits += 1
                if any(abs(cpid_int - e) <= 1 for e in epids):
                    near_edited_hits += 1
                if min(epids) <= cpid_int <= max(epids):
                    span_edited_hits += 1

        def _rate(cnt: int, denom: int) -> float:
            return (cnt / denom) if denom > 0 else 0.0

        out.append(
            {
                "experiment_version": exp_ver,
                "condition": cond,
                "eval_set_version": set_ver,
                "set_name": set_name,
                "total_episodes": total,
                "failed_episodes": n_fail,
                "failure_rate": _rate(n_fail, total),
                "pipe_upper_failures": cause_counts.get("pipe_upper", 0),
                "pipe_lower_failures": cause_counts.get("pipe_lower", 0),
                "ground_failures": cause_counts.get("ground", 0),
                "unknown_failures": cause_counts.get("unknown", 0),
                "truncated_failures": cause_counts.get("truncated", 0),
                "pipe_upper_share_of_failures": _rate(cause_counts.get("pipe_upper", 0), n_fail),
                "pipe_lower_share_of_failures": _rate(cause_counts.get("pipe_lower", 0), n_fail),
                "ground_share_of_failures": _rate(cause_counts.get("ground", 0), n_fail),
                "edited_known_failures": edited_known_failures,
                "exact_edited_pipe_share": _rate(exact_edited_hits, edited_known_failures),
                "near_edited_pipe_share": _rate(near_edited_hits, edited_known_failures),
                "within_edited_span_share": _rate(span_edited_hits, edited_known_failures),
            }
        )
    return out


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def render_markdown_report(
    condition_summary: Sequence[Dict[str, Any]],
    pairwise: Sequence[Dict[str, Any]],
    collisions: Sequence[Dict[str, Any]],
) -> str:
    """集計結果を人間可読なMarkdownレポートへ整形する。"""
    lines: List[str] = ["# 実験評価集計レポート（担当C）", ""]

    lines.append("## 1. 条件別サマリー（主指標・補助指標）")
    lines.append("")
    lines.append(
        "| 実験版 | セット | 条件 | seed数 | 完走率 (平均±SD) | 完走率 95%CI | 通過本数 (平均±SD) | 通過本数 95%CI | seed中央値平均 | seed IQR平均 |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in condition_summary:
        cr_ci = (
            f"[{r['completion_rate_ci95_low']:.3f}, {r['completion_rate_ci95_high']:.3f}]"
            if not math.isnan(float(r["completion_rate_ci95_low"]))
            else "N/A"
        )
        mp_ci = (
            f"[{r['mean_passed_ci95_low']:.2f}, {r['mean_passed_ci95_high']:.2f}]"
            if not math.isnan(float(r["mean_passed_ci95_low"]))
            else "N/A"
        )
        lines.append(
            f"| {r['experiment_version']} | {r['set_name']} ({r['eval_set_version']}) | {r['condition']} | {r['n_seeds']} "
            f"| {r['completion_rate_mean']:.3f} ± {r['completion_rate_sd']:.3f} | {cr_ci} "
            f"| {r['mean_passed_mean']:.2f} ± {r['mean_passed_sd']:.2f} | {mp_ci} "
            f"| {r['seed_median_passed_mean']:.2f} | {r['seed_iqr_passed_mean']:.2f} |"
        )
    lines.append("")

    if pairwise:
        lines.append("## 2. 条件間ペアワイズ比較（同一seed対応差分: target - reference）")
        lines.append("")
        lines.append(
            "| 実験版 | セット | 比較 | 対seed数 | 完走率差 (平均±SD) | 通過本数差 (平均±SD) | 通過本数差 95%CI | 勝/分/負 |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in pairwise:
            mp_ci = (
                f"[{r['diff_mean_passed_ci95_low']:+.2f}, {r['diff_mean_passed_ci95_high']:+.2f}]"
                if not math.isnan(float(r["diff_mean_passed_ci95_low"]))
                else "N/A"
            )
            lines.append(
                f"| {r['experiment_version']} | {r['set_name']} | {r['target_condition']} - {r['reference_condition']} | {r['n_paired_seeds']} "
                f"| {r['diff_completion_rate_mean']:+.3f} ± {r['diff_completion_rate_sd']:.3f} "
                f"| {r['diff_mean_passed_mean']:+.2f} ± {r['diff_mean_passed_sd']:.2f} | {mp_ci} "
                f"| {r['wins_mean_passed']}/{r['ties_mean_passed']}/{r['losses_mean_passed']} |"
            )
        lines.append("")

    if collisions:
        lines.append("## 3. 衝突内訳・編集土管付近の分析")
        lines.append("")
        lines.append(
            "| 実験版 | セット | 条件 | 失敗数/総数 | 上土管 | 下土管 | 地面 | 編集土管直撃率 | 編集土管±1本内率 |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in collisions:
            lines.append(
                f"| {r['experiment_version']} | {r['set_name']} | {r['condition']} "
                f"| {r['failed_episodes']}/{r['total_episodes']} "
                f"| {r['pipe_upper_failures']} ({r['pipe_upper_share_of_failures']:.1%}) "
                f"| {r['pipe_lower_failures']} ({r['pipe_lower_share_of_failures']:.1%}) "
                f"| {r['ground_failures']} ({r['ground_share_of_failures']:.1%}) "
                f"| {r['exact_edited_pipe_share']:.1%} | {r['near_edited_pipe_share']:.1%} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_analysis(
    results_csv: Path,
    out_dir: Path,
    course_dirs: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """評価CSVを検証・集計し、`out_dir` に CSV 4種と `summary.md` を書き出す。"""
    rows = read_results_csv(results_csv)
    problems = validate_results(rows)
    if problems:
        raise ValueError(f"評価CSVの検証エラー（{len(problems)}件）: {problems[:3]}")

    edited_map = load_edited_pipe_map(course_dirs) if course_dirs else {}
    seed_metrics = compute_seed_metrics(rows)
    cond_summary = compute_condition_summary(seed_metrics, rows)
    pairwise = compute_pairwise_comparisons(seed_metrics)
    collisions = compute_collision_breakdown(rows, edited_pipe_map=edited_map)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "seed_metrics.csv", seed_metrics)
    _write_csv(out_dir / "condition_summary.csv", cond_summary)
    _write_csv(out_dir / "pairwise_comparisons.csv", pairwise)
    _write_csv(out_dir / "collision_breakdown.csv", collisions)

    md_text = render_markdown_report(cond_summary, pairwise, collisions)
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")

    manifest = {
        "source_csv": str(results_csv),
        "total_rows": len(rows),
        "seed_metric_rows": len(seed_metrics),
        "condition_summary_rows": len(cond_summary),
        "pairwise_rows": len(pairwise),
        "collision_rows": len(collisions),
    }
    (out_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
