"""採用表：どの評価実行の結果を正式に使うかを決める表（担当A。計画書 6「重複と未完了を防ぐ」、手順書 10）。

評価をやり直すと、同じモデル・同じコースの結果が複数の評価実行に残る。全CSVを単純に連結すると
重複するので、「（実験版, 条件, 学習seed, セット版, セット名）ごとに、採用する評価実行IDを 1 つ」
決めた表を作り、その行だけを集めて C に渡す。

ファイル：
- 採用表 `adoption.csv`：現在の採用（1 グループ 1 行）。
- 履歴 `adoption.csv.log`：採用・差し替えの記録（追記のみ）。差し替えには理由が必須。
- 収集結果：collect で作る、採用した行だけの CSV と、その要約 JSON。

決まり：
- 採用できるのは manifest の status が complete の評価実行だけ。
- 一度採用したグループを別の評価実行に差し替えるには replace=True と理由が必要。
  成績の良し悪しを理由に差し替えない（手順書「良い成績の方を選ばない」）。
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from flappy_exp.evaluate import CSV_COLUMNS, read_results_csv, validate_results

ADOPTION_COLUMNS = (
    "experiment_version",
    "condition",
    "train_seed",
    "eval_set_version",
    "set_name",
    "eval_run_id",
    "model_id",
    "adopted_at",
    "reason",
)
GROUP_KEY = ("experiment_version", "condition", "train_seed", "eval_set_version", "set_name")
LOG_COLUMNS = ("logged_at", "action", *ADOPTION_COLUMNS, "previous_eval_run_id")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _key(row: Dict[str, Any]) -> Tuple:
    return tuple(int(row[k]) if k == "train_seed" else str(row[k]) for k in GROUP_KEY)


def load_adoption(path: os.PathLike) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(ADOPTION_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"採用表に列が足りません: {sorted(missing)}")
        rows = [dict(r, train_seed=int(r["train_seed"])) for r in reader]
    keys = [_key(r) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"採用表に同じグループが複数あります: {path}")
    return rows


def _write_csv_atomic(path: Path, columns: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})
    os.replace(tmp, path)


def _append_log(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    log = path.with_name(path.name + ".log")
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(LOG_COLUMNS))
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LOG_COLUMNS})


def find_manifest(eval_run_id: str, search_dirs: Sequence[os.PathLike]) -> Path:
    """評価実行IDの manifest を探す（見つからない・複数ある場合はエラー）。"""
    hits = []
    for d in search_dirs:
        d = Path(d)
        direct = d / f"{eval_run_id}.manifest.json"
        if direct.is_file():
            hits.append(direct.resolve())
        else:
            hits.extend(p.resolve() for p in d.rglob(f"{eval_run_id}.manifest.json"))
    hits = sorted(set(hits))
    if not hits:
        raise FileNotFoundError(f"評価実行 {eval_run_id} の manifest が見つかりません")
    if len(hits) > 1:
        raise ValueError(f"評価実行 {eval_run_id} の manifest が複数あります: {hits}")
    return hits[0]


def _load_complete_manifest(manifest_path: Path) -> Dict[str, Any]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if man.get("status") != "complete":
        raise ValueError(f"{man.get('eval_run_id')}: status が complete ではないので採用できません（{man.get('status')}）")
    csv_path = manifest_path.with_name(str(man.get("csv")))
    if not man.get("csv") or csv_path.suffix != ".csv" or not csv_path.is_file():
        raise ValueError(f"{man.get('eval_run_id')}: 正式な CSV がありません（{man.get('csv')}）")
    return man


def adopt(
    adoption_path: os.PathLike,
    manifest_path: os.PathLike,
    *,
    reason: str,
    replace: bool = False,
    only: Optional[Sequence[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """評価実行 1 つの結果を採用表に入れる。入れた行を返す。

    only を与えると、その（条件, seed）のモデルだけを採用する。
    すでに採用済みのグループがあると、replace=True でない限りエラーにする。
    """
    if not reason or not reason.strip():
        raise ValueError("採用の理由（reason）を書いてください")
    adoption_path = Path(adoption_path)
    manifest_path = Path(manifest_path)
    man = _load_complete_manifest(manifest_path)
    current = load_adoption(adoption_path)
    by_key = {_key(r): r for r in current}

    new_rows = []
    for m in man["models"]:
        if only is not None and (m["condition"], int(m["train_seed"])) not in {(c, int(s)) for c, s in only}:
            continue
        for s in man["eval_sets"]:
            new_rows.append({
                "experiment_version": man["experiment_version"],
                "condition": m["condition"],
                "train_seed": int(m["train_seed"]),
                "eval_set_version": s["set_version"],
                "set_name": s["set_name"],
                "eval_run_id": man["eval_run_id"],
                "model_id": m["model_id"],
                "adopted_at": _now(),
                "reason": reason.strip(),
            })
    if not new_rows:
        raise ValueError("採用する行がありません（only の指定を確認してください）")

    log_rows = []
    for r in new_rows:
        k = _key(r)
        prev = by_key.get(k)
        if prev is not None:
            if prev["eval_run_id"] == r["eval_run_id"]:
                raise ValueError(f"{k} はすでに {r['eval_run_id']} で採用済みです")
            if not replace:
                raise ValueError(
                    f"{k} は {prev['eval_run_id']} で採用済みです。差し替えるなら replace=True と理由を指定してください"
                )
            log_rows.append({"logged_at": _now(), "action": "replace", **r, "previous_eval_run_id": prev["eval_run_id"]})
        else:
            log_rows.append({"logged_at": _now(), "action": "adopt", **r, "previous_eval_run_id": ""})
        by_key[k] = r

    rows = sorted(by_key.values(), key=lambda r: _key(r))
    adoption_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_atomic(adoption_path, ADOPTION_COLUMNS, rows)
    _append_log(adoption_path, log_rows)
    return new_rows


def collect(
    adoption_path: os.PathLike,
    search_dirs: Sequence[os.PathLike],
    out_csv: os.PathLike,
    *,
    require_conditions: Optional[Sequence[str]] = None,
    require_seeds: Optional[Sequence[int]] = None,
    require_sets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """採用表の行だけを各評価実行の CSV から集め、検査して 1 つの CSV にする。要約の dict を返す。

    検査に 1 つでも問題があれば、CSV を書かずに ValueError を出す（不足を 0 点で埋めない）。
    require_* を与えると、その全組合せ（条件 × seed × セット）が採用表にあるかも確かめる。
    """
    out_csv = Path(out_csv)
    if out_csv.exists():
        raise FileExistsError(f"出力先が既にあります（上書きしません）: {out_csv}")
    adoption = load_adoption(adoption_path)
    if not adoption:
        raise ValueError("採用表が空です")

    problems: List[str] = []
    if require_conditions or require_seeds or require_sets:
        have = {(r["condition"], r["train_seed"], r["set_name"]) for r in adoption}
        for c in require_conditions or sorted({r["condition"] for r in adoption}):
            for s in require_seeds or sorted({r["train_seed"] for r in adoption}):
                for n in require_sets or sorted({r["set_name"] for r in adoption}):
                    if (c, int(s), n) not in have:
                        problems.append(f"採用表に（条件 {c}, seed {s}, セット {n}）がありません")

    rows: List[Dict[str, Any]] = []
    expected: Dict[Tuple, List[str]] = {}
    sources: Dict[str, Dict[str, Any]] = {}
    cache: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]]]] = {}
    for a in adoption:
        rid = a["eval_run_id"]
        if rid not in cache:
            mp = find_manifest(rid, search_dirs)
            man = _load_complete_manifest(mp)
            cache[rid] = (man, read_results_csv(mp.with_name(man["csv"])))
            sources[rid] = {"manifest": str(mp), "finished_at": man.get("finished_at"), "host": man.get("host")}
        man, all_rows = cache[rid]
        if man["experiment_version"] != a["experiment_version"]:
            problems.append(f"{rid}: 実験版が採用表（{a['experiment_version']}）と違います")
        set_info = next((s for s in man["eval_sets"]
                         if s["set_name"] == a["set_name"] and s["set_version"] == a["eval_set_version"]), None)
        if set_info is None:
            problems.append(f"{rid}: セット {a['set_name']}（{a['eval_set_version']}）を含みません")
            continue
        g = [r for r in all_rows
             if r["condition"] == a["condition"] and r["train_seed"] == a["train_seed"]
             and r["set_name"] == a["set_name"] and r["eval_set_version"] == a["eval_set_version"]]
        if not g:
            problems.append(f"{rid}: （{a['condition']}, seed {a['train_seed']}, {a['set_name']}）の行がありません")
        if g and g[0]["model_id"] != a["model_id"]:
            problems.append(f"{rid}: モデルIDが採用表（{a['model_id']}）と違います（{g[0]['model_id']}）")
        rows.extend(g)
        expected[(a["condition"], a["train_seed"], a["eval_set_version"], a["set_name"])] = list(set_info["course_ids"])

    problems += validate_results(rows, expected=expected)
    if problems:
        raise ValueError("採用結果の検査で問題が見つかりました（CSVは書いていません）:\n" + "\n".join(problems[:50]))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_atomic(out_csv, CSV_COLUMNS, ({k: ("" if r[k] is None else r[k]) for k in CSV_COLUMNS} for r in rows))
    groups: Dict[str, int] = {}
    for r in rows:
        k = f"{r['condition']}|seed{r['train_seed']}|{r['set_name']}"
        groups[k] = groups.get(k, 0) + 1
    summary = {
        "created_at": _now(),
        "adoption": str(adoption_path),
        "out_csv": str(out_csv),
        "rows": len(rows),
        "groups": groups,
        "eval_runs": sources,
    }
    out_csv.with_name(out_csv.stem + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
