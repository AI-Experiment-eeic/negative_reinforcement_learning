"""flappy_exp/analyze.py の集計・信頼区間・ペアワイズ比較・衝突分析のテスト。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from flappy_exp.analyze import run_analysis
from flappy_exp.evaluate import CSV_COLUMNS


def _make_row(
    *,
    condition: str,
    seed: int,
    set_name: str,
    course_id: str,
    passed: int,
    length: int = 20,
    cause: str = "",
    collision_pipe_id: str = "",
) -> dict:
    completed = passed >= length
    return {
        "experiment_version": "v4-test",
        "eval_run_id": f"eval_{condition}_s{seed}",
        "model_id": f"{condition}_seed{seed}",
        "condition": condition,
        "train_seed": str(seed),
        "eval_set_version": "P-v1",
        "set_name": set_name,
        "course_id": course_id,
        "course_length": str(length),
        "pipe_gap": "100",
        "passed": str(passed),
        "completed": "1" if completed else "0",
        "collision_cause": "" if completed else cause,
        "collision_pipe_id": "" if completed else collision_pipe_id,
        "steps": str(100 + passed * 30),
        "end_reason": "success" if completed else "collision",
    }


def test_run_analysis_end_to_end(tmp_path: Path) -> None:
    course_dir = tmp_path / "courses"
    course_dir.mkdir()
    # コース c1 は pipe 5 と 12 が編集土管
    (course_dir / "P2.jsonl").write_text(
        json.dumps({"course_id": "c1", "edited_pipe_ids": [5, 12]}) + "\n"
        + json.dumps({"course_id": "c2", "edited_pipe_ids": [8]}) + "\n",
        encoding="utf-8",
    )

    csv_path = tmp_path / "collected.csv"
    rows = [
        # base seed 0: c1 は pipe 5（編集土管直撃）で失敗、c2 は pipe 7（編集土管8の直前）で失敗
        _make_row(condition="base", seed=0, set_name="P2", course_id="c1", passed=5, cause="pipe_upper", collision_pipe_id="5"),
        _make_row(condition="base", seed=0, set_name="P2", course_id="c2", passed=7, cause="pipe_lower", collision_pipe_id="7"),
        # base seed 1: c1 は完走、c2 は地面衝突（ground のときは collision_pipe_id は空欄）
        _make_row(condition="base", seed=1, set_name="P2", course_id="c1", passed=20),
        _make_row(condition="base", seed=1, set_name="P2", course_id="c2", passed=2, cause="ground", collision_pipe_id=""),
        # C seed 0: 両方完走
        _make_row(condition="C", seed=0, set_name="P2", course_id="c1", passed=20),
        _make_row(condition="C", seed=0, set_name="P2", course_id="c2", passed=20),
        # C seed 1: c1 完走、c2 は pipe 15 で失敗
        _make_row(condition="C", seed=1, set_name="P2", course_id="c1", passed=20),
        _make_row(condition="C", seed=1, set_name="P2", course_id="c2", passed=15, cause="pipe_upper", collision_pipe_id="15"),
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    out_dir = tmp_path / "report"
    manifest = run_analysis(csv_path, out_dir, course_dirs=[course_dir])
    assert manifest["total_rows"] == 8
    assert manifest["seed_metric_rows"] == 4
    assert manifest["condition_summary_rows"] == 2
    assert manifest["pairwise_rows"] == 1

    with open(out_dir / "condition_summary.csv", encoding="utf-8") as f:
        cond_rows = {r["condition"]: r for r in csv.DictReader(f)}
    assert pytest.approx(float(cond_rows["base"]["completion_rate_mean"])) == 0.25
    assert pytest.approx(float(cond_rows["C"]["completion_rate_mean"])) == 0.75
    assert pytest.approx(float(cond_rows["C"]["mean_passed_mean"])) == 18.75

    with open(out_dir / "collision_breakdown.csv", encoding="utf-8") as f:
        col_rows = {r["condition"]: r for r in csv.DictReader(f)}
    # base は 3敗（うち pipe ID がある土管衝突 2件：pipe 5 と 7）
    assert int(col_rows["base"]["failed_episodes"]) == 3
    assert int(col_rows["base"]["edited_known_failures"]) == 2
    assert pytest.approx(float(col_rows["base"]["exact_edited_pipe_share"])) == 0.5
    assert pytest.approx(float(col_rows["base"]["near_edited_pipe_share"])) == 1.0

    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "条件別サマリー" in md
    assert "C - base" in md
