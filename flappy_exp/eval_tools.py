"""Bの学習結果（実行フォルダ）から評価するモデルの一覧を作り、まとめて評価する（担当A）。

Bの train_base（今後の train_branch も同じ形の予定）は、実行ごとに
    runs/<実験版>/<区分>/<モデル名>/<実行ID>/run.json, model.zip
を作る。この run.json を読み、状態が complete のものだけを評価に回す。

安全のための決まり（計画書 5・6、手順書 9）：
- 同じ（条件, 学習seed）の実行が複数あれば止める。どれを採用するかは人が実行IDで指定する。
- 最終テスト（T）は、allow_final_test=True を明示し、かつ全モデルが本番（区分 main）の場合だけ使える。
- 本番以外のモデルを評価するときは、評価の実験版を学習の実験版と分ける（例 v4-pilot）。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from flappy_exp.evaluate import EvalSet, ModelEntry, run_evaluation, sb3_ppo_loader

BRANCH_CONDITIONS = ("A", "B", "C", "D", "E", "D2", "D14")  # D14 は最終テストで参考として評価する版（主な比較には使わない）
FINAL_TEST_SET_NAMES = ("T1", "T2", "T3")


class RunSelectionError(ValueError):
    """評価に回すモデルを一意に決められない、または条件を満たさない。"""


def sha256_file(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_run_dirs(paths: Iterable[os.PathLike]) -> List[Path]:
    """指定したフォルダ（実行フォルダそのもの、またはその上位）から run.json のあるフォルダを集める。"""
    found: List[Path] = []
    for p in paths:
        p = Path(p)
        if (p / "run.json").is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(q.parent for q in p.rglob("run.json")))
        else:
            raise FileNotFoundError(f"実行フォルダがありません: {p}")
    seen, out = set(), []
    for d in found:
        r = d.resolve()
        if r not in seen:
            seen.add(r)
            out.append(d)
    return out


def condition_of(run: Dict[str, Any]) -> str:
    """run.json から評価の条件名（base / A / B / C / D / E）を決める。"""
    stage = run.get("stage")
    if stage == "base":
        return "base"
    cond = run.get("condition") or run.get("config", {}).get("course_selection", {}).get("condition")
    if cond not in BRANCH_CONDITIONS:
        raise RunSelectionError(f"{run.get('run_id')}: 条件を決められません（stage={stage!r}, condition={cond!r}）")
    return cond


def model_entry_from_run(run_dir: os.PathLike) -> ModelEntry:
    """実行フォルダ 1 つから ModelEntry を作る。完了していない実行は受け付けない。"""
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise RunSelectionError(f"{run_dir}: 状態が complete ではありません（{run.get('status')!r}）")
    model_path = run_dir / "model.zip"
    if not model_path.is_file():
        raise RunSelectionError(f"{run_dir}: model.zip がありません")
    condition = condition_of(run)
    seed = int(run["seeds"]["train"])
    result = run.get("result", {})
    meta = {
        "run_id": run.get("run_id"),
        "run_dir": str(run_dir),
        "stage": run.get("stage"),
        "category": run.get("category"),
        "train_experiment_version": run.get("experiment_version"),
        "config_id": run.get("config", {}).get("config_id"),
        "num_timesteps": result.get("num_timesteps"),
        "n_updates": result.get("n_updates"),
        "git_commit": run.get("git", {}).get("commit"),
        "model_sha256": sha256_file(model_path),
    }
    model_id = run.get("model_name") or (f"base_seed{seed}" if condition == "base" else f"{condition}_seed{seed}")
    return ModelEntry(model_id, condition, seed, sb3_ppo_loader(model_path), meta)


def select_models(run_dirs: Sequence[os.PathLike], *, category: Optional[str] = None) -> List[ModelEntry]:
    """実行フォルダから評価するモデルを選ぶ。

    category を指定すると、その区分（trial / pilot / main）の実行だけを使う。
    同じ（条件, seed）が複数あればエラーにする（実行IDを指定して 1 つに絞ること）。
    """
    entries = []
    skipped = []
    for d in run_dirs:
        e = model_entry_from_run(d)
        if category is not None and e.meta["category"] != category:
            skipped.append(str(d))
            continue
        entries.append(e)
    if not entries:
        raise RunSelectionError("評価できるモデルがありません" + (f"（区分 {category} 以外を除外: {len(skipped)} 件）" if skipped else ""))
    groups: Dict[tuple, List[ModelEntry]] = {}
    for e in entries:
        groups.setdefault((e.condition, e.train_seed), []).append(e)
    dups = {k: v for k, v in groups.items() if len(v) > 1}
    if dups:
        lines = [f"  {k}: " + ", ".join(e.meta["run_id"] for e in v) for k, v in sorted(dups.items())]
        raise RunSelectionError(
            "同じ（条件, seed）の実行が複数あります。採用する実行のフォルダだけを指定してください:\n" + "\n".join(lines)
        )
    return sorted(entries, key=lambda e: ((("base",) + BRANCH_CONDITIONS).index(e.condition), e.train_seed))


def is_final_test(eval_set: EvalSet) -> bool:
    return eval_set.set_name in FINAL_TEST_SET_NAMES or str(eval_set.set_version).upper().startswith("T")


def check_evaluation_plan(
    models: Sequence[ModelEntry], eval_sets: Sequence[EvalSet], *, experiment_version: str, allow_final_test: bool
) -> None:
    """評価してよい組合せかを確かめる。問題があれば RunSelectionError。"""
    finals = [s.set_name for s in eval_sets if is_final_test(s)]
    categories = {m.meta.get("category") for m in models}
    train_versions = {m.meta.get("train_experiment_version") for m in models}
    if finals:
        if not allow_final_test:
            raise RunSelectionError(
                f"最終テスト {finals} が含まれています。最終評価のときだけ allow_final_test を指定してください"
                "（難易度調整・モデル選択・学習途中の確認には使わない）"
            )
        if categories != {"main"}:
            raise RunSelectionError(f"最終テストは本番（main）のモデルだけで行います。区分: {sorted(map(str, categories))}")
    if categories != {"main"} and experiment_version in train_versions:
        raise RunSelectionError(
            f"本番以外のモデルを含む評価に、本番と同じ実験版 {experiment_version!r} は使えません"
            "（例：v4-pilot。本番の集計キーと混ざらないようにするため）"
        )


def evaluate_runs(
    run_dirs: Sequence[os.PathLike],
    eval_sets: Sequence[EvalSet],
    *,
    out_dir: os.PathLike,
    experiment_version: str,
    category: Optional[str] = None,
    allow_final_test: bool = False,
    eval_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """実行フォルダのモデルを、評価セットでまとめて評価する。run_evaluation の manifest を返す。"""
    models = select_models(run_dirs, category=category)
    check_evaluation_plan(models, eval_sets, experiment_version=experiment_version, allow_final_test=allow_final_test)
    return run_evaluation(models, eval_sets, out_dir=out_dir, experiment_version=experiment_version,
                          eval_run_id=eval_run_id)
