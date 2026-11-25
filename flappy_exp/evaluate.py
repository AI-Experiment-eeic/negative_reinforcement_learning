"""共通評価（担当A：evaluate）。

全モデルを同じ評価コースで、決定論的に 1 回ずつ飛ばし、モデル×コースごとに 1 行の結果を出す。
モデルは更新しない（方策は観測から行動を返すだけ）。

使い方の流れ：
    eval_set = load_eval_set("P1.json")
    run_evaluation(models, [eval_set], out_dir=..., experiment_version=...)
        -> <out_dir>/<eval_run_id>.csv と <eval_run_id>.manifest.json を作る
    rows = read_results_csv(path); problems = validate_results(rows, expected=...)

正式な結果は「manifest の status が complete」で「拡張子が .csv」のファイルだけ。
読み込めないモデルや途中の失敗は manifest の failures に残し、0 点の行で埋めない。
途中で止まった実行は .csv.partial と status=running のまま残るので、未完了だと分かる。
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import platform
import socket
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from importlib import metadata as _md
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from flappy_exp.course_env import CourseFlappyBirdEnv, validate_course
from flappy_exp.runner import Policy, run_course

CSV_COLUMNS = (
    "experiment_version",  # 実験版
    "eval_run_id",  # 評価実行 ID
    "model_id",  # モデル ID
    "condition",  # 条件（A / B / C / D / E / base）
    "train_seed",  # 学習 seed
    "eval_set_version",  # 評価セット版
    "set_name",  # セット名
    "course_id",  # コース ID
    "course_length",  # コース長 L
    "pipe_gap",  # 隙間幅
    "passed",  # 通過本数（0〜L）
    "completed",  # 完走（1/0）
    "collision_cause",  # 衝突原因（ground / pipe_upper / pipe_lower / unknown / 空欄）
    "collision_pipe_id",  # 衝突土管 ID（該当なしは空欄）
    "steps",  # ステップ数
    "end_reason",  # 終了理由（success / collision / truncated）
)
# 計画書 6「重複と未完了を防ぐ」の集計キー
KEY_COLUMNS = ("experiment_version", "condition", "train_seed", "eval_set_version", "course_id")
CONDITIONS = ("A", "B", "C", "D", "E", "D2", "D14", "base")  # D14 は最終テストで参考として評価する版（主な比較には使わない）
END_REASONS = ("success", "collision", "truncated")
COLLISION_CAUSES = ("ground", "pipe_upper", "pipe_lower", "unknown")


# ------------------------------------------------------------------ 評価セット
@dataclass(frozen=True)
class EvalCourse:
    course_id: str
    heights: Tuple[int, ...]
    pipe_gap: int


@dataclass(frozen=True)
class EvalSet:
    set_name: str
    set_version: str
    courses: Tuple[EvalCourse, ...]
    meta: Dict[str, Any] = field(default_factory=dict, compare=False)


def make_eval_set(data: Dict[str, Any]) -> EvalSet:
    """評価セットの dict を検査して EvalSet にする（形式は docs/A_handoff_day2.md の案）。"""
    for k in ("set_name", "set_version", "courses"):
        if k not in data or data[k] in (None, "", []):
            raise ValueError(f"評価セットに {k} がありません")
    courses = []
    seen = set()
    for i, c in enumerate(data["courses"]):
        for k in ("course_id", "heights", "length", "pipe_gap"):
            if k not in c:
                raise ValueError(f"courses[{i}] に {k} がありません")
        cid = str(c["course_id"])
        if cid in seen:
            raise ValueError(f"コース ID が重複しています: {cid}")
        seen.add(cid)
        heights = validate_course(c["heights"], length=int(c["length"]))
        gap = c["pipe_gap"]
        if isinstance(gap, bool) or not isinstance(gap, int) or gap <= 0:
            raise ValueError(f"courses[{i}] の pipe_gap が不正です: {gap!r}")
        courses.append(EvalCourse(cid, heights, gap))
    meta = {k: v for k, v in data.items() if k != "courses"}
    return EvalSet(str(data["set_name"]), str(data["set_version"]), tuple(courses), meta)


def load_eval_set(path: os.PathLike) -> EvalSet:
    with open(path, encoding="utf-8") as f:
        return make_eval_set(json.load(f))


# ------------------------------------------------------------------ モデル
@dataclass(frozen=True)
class ModelEntry:
    """評価するモデル 1 つ。load は方策（obs, info -> 0/1）を返す関数。

    meta は manifest にそのまま残す出どころの情報（実行ID、モデルファイルのハッシュなど）。
    """

    model_id: str
    condition: str
    train_seed: int
    load: Callable[[], Policy]
    meta: Dict[str, Any] = field(default_factory=dict, compare=False)


def sb3_ppo_loader(path: os.PathLike) -> Callable[[], Policy]:
    """Stable-Baselines3 の PPO の保存ファイルを読み込み、決定論的な方策を返す loader。"""

    def load() -> Policy:
        from stable_baselines3 import PPO  # B が版を決めてから requirements に入れる

        from flappy_exp.runner import sb3_policy

        if not Path(path).exists():
            raise FileNotFoundError(f"モデルがありません: {path}")
        model = PPO.load(path, device="cpu")
        return sb3_policy(model)

    return load


# ------------------------------------------------------------------ 評価
def evaluate_policy_on_set(
    policy: Policy,
    eval_set: EvalSet,
    *,
    experiment_version: str,
    eval_run_id: str,
    model_id: str,
    condition: str,
    train_seed: int,
    max_episode_steps: int = 100_000,
) -> List[Dict[str, Any]]:
    """1 つのモデルで評価セットの全コースを順に 1 回ずつ飛ばし、行のリストを返す。"""
    envs: Dict[int, CourseFlappyBirdEnv] = {}
    rows = []
    for c in eval_set.courses:
        env = envs.get(c.pipe_gap)
        if env is None:
            env = envs[c.pipe_gap] = CourseFlappyBirdEnv(
                pipe_gap=c.pipe_gap, max_episode_steps=max_episode_steps
            )
        r = run_course(c.heights, policy, env=env)
        rows.append(
            {
                "experiment_version": experiment_version,
                "eval_run_id": eval_run_id,
                "model_id": model_id,
                "condition": condition,
                "train_seed": int(train_seed),
                "eval_set_version": eval_set.set_version,
                "set_name": eval_set.set_name,
                "course_id": c.course_id,
                "course_length": r["course_length"],
                "pipe_gap": c.pipe_gap,
                "passed": r["passed"],
                "completed": int(r["completed"]),
                "collision_cause": r["collision_cause"],
                "collision_pipe_id": r["collision_pipe_id"],
                "steps": r["steps"],
                "end_reason": r["end_reason"],
            }
        )
    return rows


def _versions() -> Dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("flappy-bird-gymnasium", "gymnasium", "numpy", "pygame", "stable-baselines3", "torch"):
        try:
            out[pkg] = _md.version(pkg)
        except _md.PackageNotFoundError:
            pass
    return out


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def new_eval_run_id(prefix: str = "eval") -> str:
    return f"{prefix}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def run_evaluation(
    models: Sequence[ModelEntry],
    eval_sets: Sequence[EvalSet],
    *,
    out_dir: os.PathLike,
    experiment_version: str,
    eval_run_id: Optional[str] = None,
    max_episode_steps: int = 100_000,
) -> Dict[str, Any]:
    """全モデル×全評価セットを評価し、CSV と manifest を書く。manifest の dict を返す。"""
    if not models or not eval_sets:
        raise ValueError("モデルと評価セットを 1 つ以上指定してください")
    for m in models:
        if m.condition not in CONDITIONS:
            raise ValueError(f"{m.model_id}: condition は {CONDITIONS} のどれかです")
    keys = [(m.condition, int(m.train_seed)) for m in models]
    if len(set(keys)) != len(keys):
        raise ValueError("同じ (condition, train_seed) のモデルが複数あります（採用モデルを 1 つに決めてください）")
    if len({m.model_id for m in models}) != len(models):
        raise ValueError("model_id が重複しています")
    sv = [(s.set_version, s.set_name) for s in eval_sets]
    if len(set(sv)) != len(sv):
        raise ValueError("同じ評価セットが複数指定されています")
    # 集計キーにセット名は入らないので、同じセット版の中ではコース ID がセットをまたいでも一意である必要がある
    ids_by_version: Dict[str, set] = {}
    for s in eval_sets:
        ids = ids_by_version.setdefault(s.set_version, set())
        dup = ids & {c.course_id for c in s.courses}
        if dup:
            raise ValueError(
                f"セット版 {s.set_version} の中でコース ID がセットをまたいで重複しています: {sorted(dup)[:5]}"
            )
        ids |= {c.course_id for c in s.courses}

    eval_run_id = eval_run_id or new_eval_run_id()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_csv = out_dir / f"{eval_run_id}.csv"
    partial_csv = out_dir / f"{eval_run_id}.csv.partial"
    manifest_path = out_dir / f"{eval_run_id}.manifest.json"
    for p in (final_csv, partial_csv, manifest_path):
        if p.exists():
            raise FileExistsError(f"同じ評価実行 ID の結果が既にあります（上書きしません）: {p}")

    manifest: Dict[str, Any] = {
        "eval_run_id": eval_run_id,
        "experiment_version": experiment_version,
        "status": "running",
        "started_at": _now(),
        "finished_at": None,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "versions": _versions(),
        "models": [
            {"model_id": m.model_id, "condition": m.condition, "train_seed": int(m.train_seed),
             **({"meta": m.meta} if m.meta else {})}
            for m in models
        ],
        "eval_sets": [
            {"set_name": s.set_name, "set_version": s.set_version, "n_courses": len(s.courses),
             "course_ids": [c.course_id for c in s.courses]}
            for s in eval_sets
        ],
        "expected_rows": len(models) * sum(len(s.courses) for s in eval_sets),
        "written_rows": 0,
        "failures": [],
        "csv": None,
    }

    def save_manifest():
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, manifest_path)

    save_manifest()
    with open(partial_csv, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for m in models:
            try:
                policy = m.load()
            except Exception as e:  # 読み込めないモデル：行を書かずに記録する
                manifest["failures"].append(
                    {"model_id": m.model_id, "stage": "load", "error": repr(e),
                     "traceback": traceback.format_exc(limit=3)}
                )
                save_manifest()
                continue
            for s in eval_sets:
                try:
                    rows = evaluate_policy_on_set(
                        policy, s, experiment_version=experiment_version, eval_run_id=eval_run_id,
                        model_id=m.model_id, condition=m.condition, train_seed=m.train_seed,
                        max_episode_steps=max_episode_steps,
                    )
                except Exception as e:  # 途中の失敗：そのモデル×セットの行は 1 行も書かない
                    manifest["failures"].append(
                        {"model_id": m.model_id, "set_name": s.set_name, "stage": "evaluate",
                         "error": repr(e), "traceback": traceback.format_exc(limit=3)}
                    )
                    save_manifest()
                    continue
                for r in rows:
                    w.writerow(_to_csv_row(r))
                f.flush()
                manifest["written_rows"] += len(rows)
                save_manifest()

    rows = read_results_csv(partial_csv)
    problems = validate_results(rows, expected=expected_from_manifest(manifest))
    manifest["problems"] = problems
    manifest["finished_at"] = _now()
    if manifest["failures"] or problems:
        manifest["status"] = "incomplete"
        manifest["csv"] = partial_csv.name
    else:
        os.replace(partial_csv, final_csv)
        manifest["status"] = "complete"
        manifest["csv"] = final_csv.name
    save_manifest()
    return manifest


# ------------------------------------------------------------------ CSV
def _to_csv_row(r: Dict[str, Any]) -> Dict[str, Any]:
    return {k: ("" if r[k] is None else r[k]) for k in CSV_COLUMNS}


_INT_COLUMNS = ("train_seed", "course_length", "pipe_gap", "passed", "completed", "steps")


def read_results_csv(path: os.PathLike) -> List[Dict[str, Any]]:
    """CSV を読み、数値の列を int に、空欄を None にして返す。"""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(CSV_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV に列が足りません: {sorted(missing)}")
        out = []
        for raw in reader:
            row: Dict[str, Any] = {}
            for k in CSV_COLUMNS:
                v = raw[k]
                if v == "":
                    row[k] = None
                elif k in _INT_COLUMNS or k == "collision_pipe_id":
                    row[k] = int(v)
                else:
                    row[k] = v
            out.append(row)
        return out


def expected_from_manifest(manifest: Dict[str, Any]) -> Dict[Tuple, List[str]]:
    """manifest から「(condition, train_seed, set_version, set_name) -> コース ID の順序」を作る。"""
    exp = {}
    for m in manifest["models"]:
        for s in manifest["eval_sets"]:
            exp[(m["condition"], m["train_seed"], s["set_version"], s["set_name"])] = list(s["course_ids"])
    return exp


def validate_results(
    rows: Sequence[Dict[str, Any]],
    expected: Optional[Dict[Tuple, Sequence[str]]] = None,
) -> List[str]:
    """結果の行を検査し、問題の一覧（文字列）を返す。空なら問題なし。

    - 集計キー（実験版・条件・学習 seed・セット版・コース ID）の重複
    - 通過本数が 0〜L の範囲か、完走・終了理由・通過本数が矛盾しないか
    - 衝突原因と衝突土管 ID が矛盾しないか（地面・原因不明・衝突なしは土管 ID が空欄）
    - truncated（外部の上限での打切り）は未完了として報告する
    - expected を与えた場合、各（条件, seed, セット）のコース ID が過不足なく同じ順で並ぶか
    """
    problems: List[str] = []
    seen: Dict[Tuple, int] = {}
    for i, r in enumerate(rows):
        where = f"行{i + 2}（{r.get('model_id')}, {r.get('set_name')}, {r.get('course_id')}）"
        key = tuple(r.get(k) for k in KEY_COLUMNS)
        if key in seen:
            problems.append(f"{where}: 集計キーが行{seen[key] + 2}と重複")
        else:
            seen[key] = i
        L, passed, end = r.get("course_length"), r.get("passed"), r.get("end_reason")
        if not isinstance(L, int) or L <= 0:
            problems.append(f"{where}: course_length が不正 {L!r}")
            continue
        if not isinstance(passed, int) or not (0 <= passed <= L):
            problems.append(f"{where}: 通過本数 {passed!r} が 0〜{L} の外")
        if end not in END_REASONS:
            problems.append(f"{where}: 終了理由 {end!r} が不正")
        if r.get("completed") not in (0, 1):
            problems.append(f"{where}: completed {r.get('completed')!r} が 0/1 でない")
        if (r.get("completed") == 1) != (end == "success"):
            problems.append(f"{where}: 完走と終了理由が矛盾")
        if end == "success" and passed != L:
            problems.append(f"{where}: success なのに通過本数が L でない")
        if end == "truncated":
            problems.append(f"{where}: 外部の上限で打ち切られた（未完了）")
        cause, pid = r.get("collision_cause"), r.get("collision_pipe_id")
        if end == "collision":
            if cause not in COLLISION_CAUSES:
                problems.append(f"{where}: 衝突原因 {cause!r} が不正")
            elif cause in ("ground", "unknown"):
                if pid is not None:
                    problems.append(f"{where}: {cause} なのに衝突土管 ID がある")
            elif pid is None or not isinstance(passed, int) or pid not in (passed - 1, passed):
                # 衝突し得るのは、直前に得点した土管（ID=通過本数−1）か次の土管（ID=通過本数）だけ
                problems.append(f"{where}: 衝突土管 ID {pid!r} が通過本数 {passed} と矛盾")
        elif cause is not None or pid is not None:
            problems.append(f"{where}: 衝突していないのに衝突原因・土管 ID がある")

    if expected is not None:
        groups: Dict[Tuple, List[str]] = {}
        for r in rows:
            g = (r.get("condition"), r.get("train_seed"), r.get("eval_set_version"), r.get("set_name"))
            groups.setdefault(g, []).append(r.get("course_id"))
        for g, ids in expected.items():
            got = groups.get(tuple(g))
            if got is None:
                problems.append(f"{g}: 結果がない（未評価）")
            elif list(got) != list(ids):
                problems.append(
                    f"{g}: コース ID が期待と一致しない（期待 {len(ids)} 件、実際 {len(got)} 件）"
                )
        for g in groups:
            if g not in {tuple(k) for k in expected}:
                problems.append(f"{g}: 期待にない結果がある")
    return problems
