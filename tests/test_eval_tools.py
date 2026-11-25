"""評価の実行スクリプト・採用表・比較動画の確認。

Bの train_base の出力（runs/<版>/<区分>/<モデル名>/<実行ID>/run.json, model.zip）と同じ形の
実行フォルダを作って試す。モデルは小さなPPOを数百ステップだけ学習したもの（学習の成否は見ない）。
"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from PIL import Image  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from flappy_exp import adoption  # noqa: E402
from flappy_exp.eval_tools import (  # noqa: E402
    RunSelectionError,
    check_evaluation_plan,
    evaluate_runs,
    find_run_dirs,
    select_models,
)
from flappy_exp.evaluate import make_eval_set, read_results_csv  # noqa: E402
from flappy_exp.runner import gap_controller  # noqa: E402
from flappy_exp.samplers import CourseSampler, SampledCourseEnv  # noqa: E402
from flappy_exp.video import render_side_by_side  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

P_SET = make_eval_set({
    "set_name": "PX", "set_version": "P-test",
    "courses": [
        {"course_id": "PX_0", "heights": [130] * 6, "length": 6, "pipe_gap": 100},
        {"course_id": "PX_1", "heights": [100, 170] * 3, "length": 6, "pipe_gap": 100},
    ],
})
T_SET = make_eval_set({
    "set_name": "T2", "set_version": "T-test",
    "courses": [{"course_id": "T2_0", "heights": [130] * 6, "length": 6, "pipe_gap": 100}],
})


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    env = DummyVecEnv([lambda: SampledCourseEnv(CourseSampler(condition="A", seed=0))])
    model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=1, seed=0, device="cpu")
    model.learn(total_timesteps=128)
    path = tmp_path_factory.mktemp("model") / "model.zip"
    model.save(path)
    return path


def make_run(root: Path, tiny_model: Path, *, stage="base", condition=None, seed=0, category="pilot",
             run_id=None, status="complete", version="v4"):
    name = f"base_seed{seed}" if stage == "base" else f"{condition}_seed{seed}"
    run_id = run_id or f"20261117-000000_{name}_{category}"
    d = root / version / category / name / run_id
    d.mkdir(parents=True)
    shutil.copy(tiny_model, d / "model.zip")
    run = {
        "run_id": run_id, "model_name": name, "stage": stage, "category": category,
        "experiment_version": version, "status": status,
        "config": {"config_id": "test", "course_selection": {"condition": condition or "A"}},
        "git": {"commit": "deadbeef"}, "seeds": {"train": seed},
        "result": {"num_timesteps": 128, "n_updates": 1},
    }
    if stage != "base":
        run["condition"] = condition
    (d / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return d


# ------------------------------------------------------------------ 評価の実行
def test_select_models_from_runs(tmp_path, tiny_model):
    make_run(tmp_path, tiny_model, seed=0)
    make_run(tmp_path, tiny_model, seed=1)
    for c in "ABC":
        make_run(tmp_path, tiny_model, stage="branch", condition=c, seed=0)
    make_run(tmp_path, tiny_model, seed=2, status="failed", run_id="failed-run")
    dirs = find_run_dirs([tmp_path])
    assert len(dirs) == 6
    with pytest.raises(RunSelectionError):  # 未完了の実行が混ざっている
        select_models(dirs)
    ok = [d for d in dirs if "failed" not in str(d)]
    models = select_models(ok)
    assert [(m.condition, m.train_seed) for m in models] == [("base", 0), ("base", 1), ("A", 0), ("B", 0), ("C", 0)]
    assert [m.model_id for m in models] == ["base_seed0", "base_seed1", "A_seed0", "B_seed0", "C_seed0"]
    assert len(models[0].meta["model_sha256"]) == 64 and models[0].meta["category"] == "pilot"


def test_conditions_d_and_e_are_selected_after_abc(tmp_path, tiny_model):
    """担当Aの提案の条件D・E（作問AI・毎回新しいランダム）も、A・B・C の後に並んで選ばれる。"""
    make_run(tmp_path, tiny_model, seed=0)
    for c in "EDCBA":
        make_run(tmp_path, tiny_model, stage="branch", condition=c, seed=0)
    models = select_models(find_run_dirs([tmp_path]))
    assert [m.condition for m in models] == ["base", "A", "B", "C", "D", "E"]
    make_run(tmp_path, tiny_model, stage="branch", condition="F", seed=1)
    with pytest.raises(RunSelectionError):
        select_models(find_run_dirs([tmp_path]))


def test_reference_condition_d14_is_selected_last(tmp_path, tiny_model):
    """参考の版 D14 も評価でき、条件A〜E の後に並ぶ。"""
    for c in ["D14", "E", "D"]:
        make_run(tmp_path, tiny_model, stage="branch", condition=c, seed=0)
    models = select_models(find_run_dirs([tmp_path]))
    assert [m.condition for m in models] == ["D", "E", "D14"]


def test_duplicate_runs_must_be_resolved_by_hand(tmp_path, tiny_model):
    make_run(tmp_path, tiny_model, seed=0, run_id="r1")
    make_run(tmp_path, tiny_model, seed=0, run_id="r2")
    with pytest.raises(RunSelectionError, match="r1, r2"):
        select_models(find_run_dirs([tmp_path]))
    one = [d for d in find_run_dirs([tmp_path]) if d.name == "r2"]
    assert select_models(one)[0].meta["run_id"] == "r2"


def test_category_filter(tmp_path, tiny_model):
    make_run(tmp_path, tiny_model, seed=0, category="trial")
    make_run(tmp_path, tiny_model, seed=0, category="pilot")
    models = select_models(find_run_dirs([tmp_path]), category="pilot")
    assert len(models) == 1 and models[0].meta["category"] == "pilot"


def test_final_test_and_experiment_version_guards(tmp_path, tiny_model):
    pilot = select_models([make_run(tmp_path, tiny_model, seed=0, category="pilot")])
    main = select_models([make_run(tmp_path, tiny_model, seed=1, category="main")])
    with pytest.raises(RunSelectionError, match="最終テスト"):
        check_evaluation_plan(main, [T_SET], experiment_version="v4", allow_final_test=False)
    with pytest.raises(RunSelectionError, match="本番"):
        check_evaluation_plan(pilot, [T_SET], experiment_version="v4-pilot", allow_final_test=True)
    with pytest.raises(RunSelectionError, match="実験版"):
        check_evaluation_plan(pilot, [P_SET], experiment_version="v4", allow_final_test=False)
    check_evaluation_plan(pilot, [P_SET], experiment_version="v4-pilot", allow_final_test=False)
    check_evaluation_plan(main, [T_SET], experiment_version="v4", allow_final_test=True)


def test_evaluate_runs_records_provenance(tmp_path, tiny_model):
    runs = tmp_path / "runs"
    make_run(runs, tiny_model, seed=0)
    for c in "ABC":
        make_run(runs, tiny_model, stage="branch", condition=c, seed=0)
    man = evaluate_runs(find_run_dirs([runs]), [P_SET], out_dir=tmp_path / "eval",
                        experiment_version="v4-pilot", eval_run_id="e1")
    assert man["status"] == "complete" and man["written_rows"] == 4 * 2
    metas = {m["model_id"]: m["meta"] for m in man["models"]}
    assert set(metas) == {"base_seed0", "A_seed0", "B_seed0", "C_seed0"}
    assert all(len(v["model_sha256"]) == 64 and v["run_id"] for v in metas.values())


def test_cli_run(tmp_path, tiny_model):
    runs = tmp_path / "runs"
    make_run(runs, tiny_model, seed=0)
    set_path = tmp_path / "PX.json"
    set_path.write_text(json.dumps({
        "set_name": "PX", "set_version": "P-test",
        "courses": [{"course_id": "PX_0", "heights": [130] * 6, "length": 6, "pipe_gap": 100}],
    }), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "a_eval.py"), "run", "--runs", str(runs), "--sets", str(set_path),
         "--experiment-version", "v4-pilot", "--out", str(tmp_path / "eval"), "--eval-run-id", "cli1"],
        capture_output=True, text=True, cwd=REPO,
    )
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "eval" / "cli1.csv").exists()


# ------------------------------------------------------------------ 採用表
@pytest.fixture
def two_eval_runs(tmp_path, tiny_model):
    runs = tmp_path / "runs"
    make_run(runs, tiny_model, seed=0)
    make_run(runs, tiny_model, stage="branch", condition="B", seed=0)
    dirs = find_run_dirs([runs])
    ev = tmp_path / "eval"
    evaluate_runs(dirs, [P_SET], out_dir=ev, experiment_version="v4-pilot", eval_run_id="e1")
    evaluate_runs(dirs, [P_SET], out_dir=ev, experiment_version="v4-pilot", eval_run_id="e2")
    return ev


def test_adopt_and_replace_with_history(tmp_path, two_eval_runs):
    table = tmp_path / "adoption.csv"
    rows = adoption.adopt(table, two_eval_runs / "e1.manifest.json", reason="初回")
    assert len(rows) == 2 and len(adoption.load_adoption(table)) == 2
    with pytest.raises(ValueError, match="採用済み"):
        adoption.adopt(table, two_eval_runs / "e1.manifest.json", reason="同じものをもう一度")
    with pytest.raises(ValueError, match="replace"):
        adoption.adopt(table, two_eval_runs / "e2.manifest.json", reason="再評価")
    with pytest.raises(ValueError, match="理由"):
        adoption.adopt(table, two_eval_runs / "e2.manifest.json", reason=" ", replace=True)
    adoption.adopt(table, two_eval_runs / "e2.manifest.json", reason="評価コードの修正後に再評価",
                   replace=True, only=[("B", 0)])
    cur = {r["condition"]: r["eval_run_id"] for r in adoption.load_adoption(table)}
    assert cur == {"base": "e1", "B": "e2"}
    log = list(csv.DictReader(open(str(table) + ".log", encoding="utf-8")))
    assert [r["action"] for r in log] == ["adopt", "adopt", "replace"]
    assert log[-1]["previous_eval_run_id"] == "e1"


def test_adopt_rejects_incomplete_runs(tmp_path, two_eval_runs):
    man = json.loads((two_eval_runs / "e1.manifest.json").read_text(encoding="utf-8"))
    man["status"] = "incomplete"
    bad = tmp_path / "bad.manifest.json"
    bad.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="complete"):
        adoption.adopt(tmp_path / "t.csv", bad, reason="x")


def test_collect_adopted_rows(tmp_path, two_eval_runs):
    table = tmp_path / "adoption.csv"
    adoption.adopt(table, two_eval_runs / "e1.manifest.json", reason="初回")
    adoption.adopt(table, two_eval_runs / "e2.manifest.json", reason="再評価", replace=True, only=[("B", 0)])
    out = tmp_path / "adopted.csv"
    summary = adoption.collect(table, [two_eval_runs], out, require_conditions=["base", "B"], require_seeds=[0])
    rows = read_results_csv(out)
    assert len(rows) == summary["rows"] == 2 * 2
    assert {(r["condition"], r["eval_run_id"]) for r in rows} == {("base", "e1"), ("B", "e2")}
    assert (tmp_path / "adopted.summary.json").exists()
    with pytest.raises(FileExistsError):
        adoption.collect(table, [two_eval_runs], out)
    # 必要な条件が採用表にない → CSV を書かずに止まる
    out2 = tmp_path / "adopted2.csv"
    with pytest.raises(ValueError, match="条件 C"):
        adoption.collect(table, [two_eval_runs], out2, require_conditions=["base", "B", "C"], require_seeds=[0])
    assert not out2.exists()


def test_collect_detects_tampered_csv(tmp_path, two_eval_runs):
    table = tmp_path / "adoption.csv"
    adoption.adopt(table, two_eval_runs / "e1.manifest.json", reason="初回")
    lines = (two_eval_runs / "e1.csv").read_text(encoding="utf-8").splitlines()
    (two_eval_runs / "e1.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # 1 行欠ける
    out = tmp_path / "adopted.csv"
    with pytest.raises(ValueError, match="一致しない"):
        adoption.collect(table, [two_eval_runs], out)
    assert not out.exists()


# ------------------------------------------------------------------ 比較動画
def test_side_by_side_video(tmp_path):
    course = [130, 140, 150, 160]
    path = tmp_path / "v.gif"
    infos = render_side_by_side(course, [("good", gap_controller(10)), ("idle", lambda o, i: 0)], path,
                                title="test", hold_frames=3)
    assert infos[0]["end_reason"] == "success" and infos[1]["end_reason"] == "collision"
    assert infos[1]["collision_cause"] == "ground"
    im = Image.open(path)
    assert im.n_frames > 10
    assert im.size == (int(288 * 0.75) * 2 + 4, int(512 * 0.75))
