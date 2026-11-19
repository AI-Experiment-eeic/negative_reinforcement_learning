"""工程6の確認：共通評価（モデル×コースごとに 1 行、CSV 項目、異常の検出）。

B の試運転モデルと C の予備セット P はまだないので、代わりに次を使う。
- モデル：簡易方策 gap_controller（余裕の違う 2 種類）と、重みを固定した線形方策
- 評価セット：試験用の小さなセット（P ではない）
"""

import json
import os

import numpy as np
import pytest

from flappy_exp.evaluate import (
    CSV_COLUMNS,
    ModelEntry,
    expected_from_manifest,
    load_eval_set,
    make_eval_set,
    read_results_csv,
    run_evaluation,
    sb3_ppo_loader,
    validate_results,
)
from flappy_exp.runner import gap_controller, run_course

COURSES = [
    ("t-flat", [130] * 10, 100),
    ("t-updown", [100, 120, 140, 160, 170, 150, 130, 110, 100, 170], 100),
    ("t-boundary", [50, 250] * 5, 100),
    ("t-gap90", [130, 140, 150, 160, 170, 160, 150, 140, 130, 120], 90),
]


def set_dict(name="TEST1", version="test-v1", courses=COURSES):
    return {
        "set_name": name,
        "set_version": version,
        "purpose": "unit-test",
        "courses": [
            {"course_id": cid, "heights": h, "length": len(h), "pipe_gap": g} for cid, h, g in courses
        ],
    }


def linear_policy(seed):
    w = np.random.default_rng(seed).normal(size=12)
    return lambda obs, info: int(obs @ w > 0)


def models():
    return [
        ModelEntry("A_seed0", "A", 0, lambda: gap_controller(10)),
        ModelEntry("B_seed0", "B", 0, lambda: gap_controller(20)),
        ModelEntry("C_seed0", "C", 0, lambda: linear_policy(0)),
        ModelEntry("base_seed0", "base", 0, lambda: gap_controller(15)),
    ]


@pytest.fixture
def eval_sets(tmp_path):
    p = tmp_path / "TEST1.json"
    p.write_text(json.dumps(set_dict()), encoding="utf-8")
    s2 = make_eval_set(set_dict("TEST2", "test-v1", [("u-" + cid, h, g) for cid, h, g in COURSES[:2]]))
    return [load_eval_set(p), s2]


def test_course_ids_must_be_unique_across_sets_of_same_version(tmp_path, eval_sets):
    """集計キー（計画書どおり：実験版・条件・seed・セット版・コース ID）にセット名は入らないため。"""
    same_ids = make_eval_set(set_dict("TEST3", "test-v1", COURSES[:1]))
    with pytest.raises(ValueError):
        run_evaluation(models()[:1], eval_sets + [same_ids], out_dir=tmp_path, experiment_version="t")
    other_version = make_eval_set(set_dict("TEST3", "test-v2", COURSES[:1]))
    man = run_evaluation(models()[:1], eval_sets + [other_version], out_dir=tmp_path,
                         experiment_version="t", eval_run_id="ok")
    assert man["status"] == "complete"


def test_one_row_per_model_and_course_with_all_columns(tmp_path, eval_sets):
    man = run_evaluation(models(), eval_sets, out_dir=tmp_path / "out", experiment_version="trial-0",
                         eval_run_id="eval-test-1")
    assert man["status"] == "complete" and man["failures"] == [] and man["problems"] == []
    path = tmp_path / "out" / "eval-test-1.csv"
    assert path.exists() and not (tmp_path / "out" / "eval-test-1.csv.partial").exists()
    rows = read_results_csv(path)
    assert len(rows) == man["expected_rows"] == man["written_rows"] == 4 * (4 + 2)
    assert list(rows[0].keys()) == list(CSV_COLUMNS)
    # 各モデル・各セットでコース ID の順序が同じ
    for m in models():
        for s in eval_sets:
            ids = [r["course_id"] for r in rows if r["model_id"] == m.model_id and r["set_name"] == s.set_name]
            assert ids == [c.course_id for c in s.courses]
    # 衝突がない行は衝突原因・土管 ID が空欄（None）
    for r in rows:
        if r["end_reason"] == "success":
            assert r["collision_cause"] is None and r["collision_pipe_id"] is None
        if r["collision_cause"] == "ground":
            assert r["collision_pipe_id"] is None
    assert validate_results(rows, expected=expected_from_manifest(man)) == []


def test_evaluation_matches_direct_run_and_is_repeatable(tmp_path, eval_sets):
    m1 = run_evaluation(models(), eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r1")
    m2 = run_evaluation(models(), eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r2")
    a = read_results_csv(tmp_path / "r1.csv")
    b = read_results_csv(tmp_path / "r2.csv")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "eval_run_id"} for r in rows]
    assert strip(a) == strip(b)  # 評価をやり直しても同じ結果（決定論的）
    # run_course で直接飛ばした結果と一致
    r = next(x for x in a if x["model_id"] == "A_seed0" and x["course_id"] == "t-gap90")
    direct = run_course(COURSES[3][1], gap_controller(10), pipe_gap=90)
    assert (r["passed"], r["end_reason"], r["steps"]) == (direct["passed"], direct["end_reason"], direct["steps"])


def test_unloadable_model_is_reported_not_zero_filled(tmp_path, eval_sets):
    def broken():
        raise FileNotFoundError("model.zip がない")

    ms = models()[:2] + [ModelEntry("C_seed0", "C", 0, broken)]
    man = run_evaluation(ms, eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r")
    assert man["status"] == "incomplete"
    assert [f["model_id"] for f in man["failures"]] == ["C_seed0"]
    assert not (tmp_path / "r.csv").exists()  # 正式な CSV は作らない
    rows = read_results_csv(tmp_path / "r.csv.partial")
    assert all(r["model_id"] != "C_seed0" for r in rows)  # 0 点の行で埋めていない
    assert any("C_seed0" not in p and "('C', 0" in p and "未評価" in p for p in man["problems"])


def test_failure_during_evaluation_writes_no_rows_for_that_set(tmp_path, eval_sets):
    calls = {"n": 0}

    def flaky_loader():
        base = gap_controller(10)

        def policy(obs, info):
            calls["n"] += 1
            if calls["n"] > 600:  # 1 つ目のセットの途中で落ちる
                raise RuntimeError("途中で失敗")
            return base(obs, info)

        return policy

    ms = [ModelEntry("B_seed0", "B", 0, flaky_loader)]
    man = run_evaluation(ms, eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r")
    assert man["status"] == "incomplete"
    rows = read_results_csv(tmp_path / "r.csv.partial")
    by_set = {s.set_name: [r for r in rows if r["set_name"] == s.set_name] for s in eval_sets}
    failed = {f["set_name"] for f in man["failures"]}
    for name, rs in by_set.items():
        # 失敗したセットは 0 行、成功したセットは全コース分（途中まで書いた行は残さない）
        assert len(rs) == (0 if name in failed else len(next(s for s in eval_sets if s.set_name == name).courses))
    assert failed


def test_interrupted_run_is_detectable(tmp_path, eval_sets):
    """プロセスが途中で止まった状態（.partial と status=running）を作り、未完了と判定できる。"""
    run_evaluation(models()[:1], eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r")
    man = json.loads((tmp_path / "r.manifest.json").read_text(encoding="utf-8"))
    # 止まった実行を模擬：status を running に戻し、CSV を .partial に戻して末尾を削る
    man["status"] = "running"
    (tmp_path / "r.manifest.json").write_text(json.dumps(man), encoding="utf-8")
    os.replace(tmp_path / "r.csv", tmp_path / "r.csv.partial")
    lines = (tmp_path / "r.csv.partial").read_text(encoding="utf-8").splitlines()
    (tmp_path / "r.csv.partial").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    rows = read_results_csv(tmp_path / "r.csv.partial")
    problems = validate_results(rows, expected=expected_from_manifest(man))
    assert any("一致しない" in p for p in problems)


def test_same_run_id_is_never_overwritten(tmp_path, eval_sets):
    run_evaluation(models()[:1], eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r")
    with pytest.raises(FileExistsError):
        run_evaluation(models()[:1], eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r")


def test_validate_detects_duplicates_and_contradictions(tmp_path, eval_sets):
    run_evaluation(models(), eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r1")
    run_evaluation(models(), eval_sets, out_dir=tmp_path, experiment_version="trial-0", eval_run_id="r2")
    a = read_results_csv(tmp_path / "r1.csv")
    b = read_results_csv(tmp_path / "r2.csv")
    # 2 回分の CSV を単純に連結すると、集計キーの重複として止まる
    assert any("重複" in p for p in validate_results(a + b))

    def broken(**change):
        r = dict(a[0])
        r.update(change)
        return validate_results([r])

    L = a[0]["course_length"]
    assert broken(passed=L + 1)
    assert broken(passed=-1)
    assert broken(completed=1, end_reason="collision", collision_cause="ground", collision_pipe_id=None)
    assert broken(completed=1, end_reason="success", passed=L - 1, collision_cause=None, collision_pipe_id=None)
    assert broken(end_reason="collision", completed=0, collision_cause="ground", collision_pipe_id=3)
    assert broken(end_reason="collision", completed=0, collision_cause="pipe_lower", collision_pipe_id=None)
    assert broken(end_reason="collision", completed=0, passed=2, collision_cause="pipe_lower", collision_pipe_id=5)
    assert broken(end_reason="success", completed=1, passed=L, collision_cause="pipe_upper", collision_pipe_id=1)
    assert broken(end_reason="truncated", completed=0, collision_cause=None, collision_pipe_id=None)
    assert broken(end_reason="???")
    ok = dict(a[0])
    ok.update(end_reason="collision", completed=0, passed=3, collision_cause="pipe_upper", collision_pipe_id=2)
    assert validate_results([ok]) == []


def test_input_checks(tmp_path, eval_sets):
    with pytest.raises(ValueError):
        make_eval_set({"set_name": "x", "set_version": "v", "courses": []})
    bad = set_dict()
    bad["courses"][0]["length"] = 11  # 長さと高さ列が合わない
    with pytest.raises(ValueError):
        make_eval_set(bad)
    dup = set_dict()
    dup["courses"][1]["course_id"] = dup["courses"][0]["course_id"]
    with pytest.raises(ValueError):
        make_eval_set(dup)
    nogap = set_dict()
    del nogap["courses"][0]["pipe_gap"]
    with pytest.raises(ValueError):
        make_eval_set(nogap)
    with pytest.raises(ValueError):  # 同じ条件・seed のモデルが 2 つ
        run_evaluation(models() + [ModelEntry("A_seed0_v2", "A", 0, lambda: gap_controller())],
                       eval_sets, out_dir=tmp_path, experiment_version="t")
    with pytest.raises(ValueError):  # 条件名の誤り
        run_evaluation([ModelEntry("X", "Z", 0, lambda: gap_controller())], eval_sets,
                       out_dir=tmp_path, experiment_version="t")
    with pytest.raises(ValueError):
        run_evaluation([], eval_sets, out_dir=tmp_path, experiment_version="t")


def test_sb3_loader_reports_missing_model(tmp_path, eval_sets):
    """SB3 が入っていない環境でも、モデルがない場合でも、読み込み失敗として記録される。"""
    ms = [ModelEntry("B_seed0", "B", 0, sb3_ppo_loader(tmp_path / "no_such_model.zip"))]
    man = run_evaluation(ms, eval_sets, out_dir=tmp_path, experiment_version="t", eval_run_id="r")
    assert man["status"] == "incomplete" and man["failures"][0]["stage"] == "load"
