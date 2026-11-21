"""条件D（作問AI）と条件E（毎回新しいランダムな編集コース。旧称B'）を、共通モデルから分岐して学習する。

条件D・Eを本実験に組み込むことは、担当Aの提案（班の合意待ち）。本番の設定は flappy_extra/configs/de_main_v1.json。

本実験の train_branch（担当B）と同じ手順で分岐する。
- 共通モデルの model.zip を PPO.load で読み込み（重みと最適化器の状態を引き継ぐ）、model.set_random_seed(学習seed)
- 学習ステップは 0 から数える。並列環境 4、torch スレッド 1、CPU、PPO の設定は共通モデルのまま

違うのは出題だけ（flappy_extra/fresh.py）：
- エピソード開始時に確率 pool_prob で「新しく作った確認済みのコース」、残りは通常コース
- 新しいコースは 1 本ずつ 1 回だけ使う
- D：round_steps ごとに、その時点の鳥を新しいランダムなコースで飛ばし（collect 本、確認なし）、
  作問AIを学び直して、そのラウンドで出すコースを作る
- E：round_steps ごとに、同じ編集規則のランダムなコースを作る
- ラウンドの終わりに使われなかったコースは捨てる。足りなくなったら、その場で refill_size 本を補充する

作問AIのための鳥の飛行・学習・生成・確認にかかった時間とステップ数は、鳥の学習量とは別に記録する。
最終テストTは使わない。学習曲線と最終評価は P・M だけ。

使い方：
  # 本番（設定ファイルどおり。コミットしていない変更があると止まる）
  .venv/bin/python -m flappy_extra.train_extra --config flappy_extra/configs/de_main_v1.json \\
      --condition D --seed 0 --base-run runs/v4/main/base_seed0/<実行ID>
  # 試作（設定ファイルなし、または値を上書きすると区分は trial）
  .venv/bin/python -m flappy_extra.train_extra --condition D --seed 100 \\
      --base-run runs/v4/pilot/base_seed100/<実行ID>

出力：runs/extra/<実験版>/<区分>/<条件>_seed<seed>/<実行ID>/
  （run.json は本実験の分岐学習と同じ形：stage="branch"・condition・category・base。
    Aの scripts/a_eval.py run にそのまま渡せる）
  run.json, episodes.csv, progress.csv, curve.csv, eval.csv, teacher/round<r>.json（Dのみ）,
  fresh_courses.jsonl（出したコース）, model.zip
"""

from __future__ import annotations

import argparse
import re
import csv
import json
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from flappy_exp.evaluate import CSV_COLUMNS, evaluate_policy_on_set, load_eval_set
from flappy_exp.runner import run_course, sb3_policy
from flappy_exp.samplers import SampledCourseEnv, purpose_rng
from flappy_exp.train_base import EpisodeLogger, git_info, max_rss_mib, package_versions, sum_counts, utc_now, write_csv
from flappy_exp.train_branch import load_base_run, sha256_file, sha256_tensors

from flappy_extra.encounters import fly
from flappy_extra.fresh import FreshCourseSampler, FreshQueue, RetryOnFailEnv
from flappy_extra.generator import cell_distribution, edit_cells, generate, tilt_cell_probs, generate_mixed, load_forbidden
from flappy_extra.model import FailureModel, encounters_to_xy
from flappy_extra.potential import make_scorer
from flappy_extra.progress import edit_cell_counts, mistake_patterns, progress_table

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = ("D", "E", "D2")  # E = 毎回新しいランダムな編集コース（旧称 B'）、D2 = 作問AIの改良版
CONDITION_PATTERN = r"^(E[0-9]*|D[0-9]*)$"  # D3, D4, ... と、E の再現 E2, ... も受け付ける（改良のループ用）
CATEGORIES = ("trial", "pilot", "main")
# 設定ファイルのキー -> 引数名
CONFIG_MAP = {
    "experiment_version": ("experiment_version",), "category": ("category",), "base_category": ("base_category",),
    "total_steps": ("total_steps",), "checkpoint_every": ("checkpoint_every",), "n_envs": ("n_envs",),
    "torch_threads": ("torch_threads",), "pool_prob": ("pool_prob",), "curve_set": ("curve_set",),
    "eval_sets": ("eval_sets",), "workers": ("workers",),
    "course.length": ("length",), "course.num_edits": ("num_edits",),
    "fresh.round_steps": ("round_steps",), "fresh.round_courses": ("round_courses",),
    "fresh.refill_size": ("refill_size",), "fresh.collect": ("collect",),
    "fresh.candidates_per_course": ("candidates_per_course",), "fresh.min_share": ("min_share",),
    "fresh.score": ("score",), "fresh.teacher_until_round": ("teacher_until_round",), "fresh.mistake_window": ("mistake_window",), "fresh.soften": ("soften",), "fresh.feature_version": ("feature_version",), "fresh.random_share": ("random_share",),
    "fresh.target": ("target",), "fresh.teacher_window": ("teacher_window",), "fresh.mistake_post": ("mistake_post",),
    "fresh.adaptive_share": ("adaptive_share",),
    "fresh.retry_failed": ("retry_failed",),
    "fresh.cell_prob_samples": ("cell_prob_samples",),
    "fresh.tilt": ("tilt",),
}


def _config_defaults(cfg):
    out = {}
    for key, (arg,) in CONFIG_MAP.items():
        node = cfg
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if node is not None:
            out[arg] = node
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="条件D・Eの分岐学習")
    p.add_argument("--config", help="設定ファイル（本番は flappy_extra/configs/de_main_v1.json）")
    p.add_argument("--category", choices=CATEGORIES, default="trial")
    p.add_argument("--checkpoint-every", type=int, default=0, help="途中モデルを保存する間隔（0 は保存しない）")
    p.add_argument("--condition", required=True, help="D・E・D2・D3 …（作問AIの版は D<番号>）")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--base-run", required=True)
    p.add_argument("--base-category", default="pilot", help="分岐元の区分（試作では予備実験のモデル）")
    p.add_argument("--total-steps", type=int, default=1_000_000, help="本実験の branch_pilot_v1 と同じ既定値")
    p.add_argument("--round-steps", type=int, default=100_000)
    p.add_argument("--round-courses", type=int, default=120)
    p.add_argument("--refill-size", type=int, default=40)
    p.add_argument("--collect", type=int, default=150, help="D：作問AIの学び直しに飛ばすコースの本数（ラウンドごと）")
    p.add_argument("--candidates-per-course", type=int, default=30)
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--target", type=float, default=0.3, help="D4：難所ごとの落ちる確率の目標（ちょうどよい難しさ）")
    p.add_argument("--score", choices=["passed", "edit", "target", "progress", "mistake", "random", "potential", "novelty", "deficit", "uncertainty", "near_miss", "tilt"], default="passed",
                   help="作問AIの難しさの測り方（D1=passed、D2=edit）")
    p.add_argument("--feature-version", choices=["v1", "v2"], default="v1", help="特徴量の版（D2 は v2：位置つき）")
    p.add_argument("--teacher-window", type=int, default=1,
                   help="D6：作問AIの学びに使う、直近のラウンドの数（1 は今のラウンドの飛行だけ。D1〜D5 は 1）")
    p.add_argument("--mistake-post", action="store_true",
                   help="D9：落ちた形に直後の土管の高さも含める（D7・D8 は直前と難所の2本）")
    p.add_argument("--adaptive-share", action="store_true",
                   help="D10：調べる飛行（ランダムな新コース）の成績が前のラウンドより上がれば作問AIの割合を+0.1（上限0.7）、"
                        "下がれば−0.2（下限0.1）にする")
    p.add_argument("--retry-failed", type=int, default=0,
                   help="D11：新しいコースで落ちたら、そのコースをすぐもう一度出す回数の上限（0 は解き直しなし）")
    p.add_argument("--soften", type=float, default=0.0,
                   help="D15：落ちた形から作るコースのうち、難所の段差を 20px 小さくした易しい版にする割合")
    p.add_argument("--mistake-window", type=int, default=1,
                   help="D14：落ちた形を集める直近のラウンドの数（1 は今のラウンドだけ。何度も落ちる形ほど多く選ばれる）")
    p.add_argument("--teacher-until-round", type=int, default=-1,
                   help="D13：このラウンド番号以降は作問AIを止め、新しいコースをすべて E と同じ作り方にする（-1 は止めない）")
    p.add_argument("--cell-prob-samples", type=int, default=50000,
                   help="D18：E の作り方での難所の形の割合を数えるために作るコースの本数")
    p.add_argument("--tilt", type=float, default=0.5,
                   help="D22：難所の形の割合を落ちやすさで傾ける強さ（0 は E と同じ割合、1 は落ちやすさに比例）")
    p.add_argument("--random-share", type=float, default=0.0, help="D2：新しいコースのうちランダムにする割合")
    p.add_argument("--pool-prob", type=float, default=0.5)
    p.add_argument("--length", type=int, default=20)
    p.add_argument("--num-edits", type=int, default=3)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--workers", type=int, default=1, help="通過可能性の確認の並列数")
    p.add_argument("--curve-set", default="data/courses/M.json")
    p.add_argument("--eval-sets", nargs="+",
                   default=["data/courses/P2-test.json", "data/courses/M.json", "data/courses/P1.json"])
    p.add_argument("--experiment-version", default="x1-dev")
    p.add_argument("--out-root", default=str(REPO / "runs" / "extra"))
    pre, _ = p.parse_known_args(argv)
    cfg = None
    if pre.config:
        cfg = json.loads(_abs(pre.config).read_text())
        p.set_defaults(**_config_defaults(cfg))
    a = p.parse_args(argv)
    a.cfg = cfg
    a.overrides = {}
    if cfg:
        for k, v in _config_defaults(cfg).items():
            if getattr(a, k) != v:
                a.overrides[k] = {"config": v, "used": getattr(a, k)}
        if a.overrides and a.category != "trial":
            a.category = "trial"  # 設定ファイルの値を変えた実行は本番・予備として扱わない
    return a


def _abs(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else REPO / p


def _load_sets(paths: List[str]):
    sets = [load_eval_set(_abs(p)) for p in paths]
    for s in sets:
        if s.set_name.startswith("T") or s.set_version.startswith("T"):
            raise ValueError(f"追加検証の試作では最終テスト {s.set_name} を使いません")
    return sets


def eval_mean(policy, courses) -> Dict[str, float]:
    rs = [run_course(c.heights, policy, pipe_gap=c.pipe_gap) for c in courses]
    return {"mean_passed": round(float(np.mean([r["passed"] for r in rs])), 3),
            "completion_rate": round(float(np.mean([r["completed"] for r in rs])), 3)}


def main(argv=None) -> int:
    a = parse_args(argv)
    seed, cond = a.seed, a.condition
    if not re.match(CONDITION_PATTERN, cond):
        raise ValueError(f"条件は D・E・D2・D3 … のどれかです: {cond!r}")
    if a.category == "main":
        if not a.cfg:
            raise ValueError("本番（main）は設定ファイル（--config）で実行してください")
        if seed not in a.cfg.get("train_seeds", []) or cond not in a.cfg.get("conditions", []):
            raise ValueError(f"seed {seed}・条件 {cond} は設定ファイルの対象外です")
        if a.base_category != "main":
            raise ValueError("本番（main）の分岐元は、本番の共通モデルだけです")
        g = git_info()
        if g["tracked_changes"]:
            raise RuntimeError("本番（main）は、コミットされていない変更がある状態では実行しません: "
                               + ", ".join(g["tracked_changes"]))
    elif a.experiment_version.startswith("v4"):
        raise ValueError("本番以外の実行の実験版は、本実験（v4…）と分けてください（例 x1-dev）")
    base = load_base_run(_abs(a.base_run), seed=seed, required_category=a.base_category)
    curve_set = _load_sets([a.curve_set])[0]
    eval_sets = _load_sets(a.eval_sets)

    model_name = f"{cond}_seed{seed}"
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%d-%H%M%S}_{cond}_s{seed}"
    run_dir = Path(a.out_root) / a.experiment_version / a.category / model_name / run_id
    (run_dir / "teacher").mkdir(parents=True, exist_ok=False)
    rec_path = run_dir / "run.json"
    record: Dict[str, Any] = {
        "run_id": run_id, "model_name": model_name, "stage": "branch", "condition": cond,
        "category": a.category, "experiment_version": a.experiment_version, "status": "running",
        "started_utc": utc_now(), "host": socket.gethostname(), "command": " ".join([sys.executable, *sys.argv]),
        "config": a.cfg or {"config_id": None}, "config_path": a.config, "overrides": a.overrides,
        "args": {k: v for k, v in vars(a).items() if k != "cfg"},
        "git": git_info(), "versions": package_versions(), "base": base,
        "seeds": {"train": seed, "branch_reseed": seed,
                  "course_sampler": {"seed": seed, "streams": [f"env{i}" for i in range(a.n_envs)],
                                     "note": "通常コースとプールか否かの乱数は本実験の CourseSampler と同じ用途名"},
                  "extra_purposes": ["extra-collect/r<r>", "extra-gen-teacher/<tag>", "extra-gen-random/<tag>"]},
    }

    def save():
        rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))

    save()
    print(f"run_id: {run_id}\nrun_dir: {run_dir}", flush=True)

    forbidden = load_forbidden([str(p) for p in sorted((REPO / "data").rglob("*.jsonl"))])
    teacher: Dict[str, Any] = {"model": None}
    cost: List[Dict[str, Any]] = []
    fresh_log = (run_dir / "fresh_courses.jsonl").open("w")
    state = {"round": 0, "od": 0, "random_share": a.random_share, "prev_collect": None}
    share_log: List[Dict[str, Any]] = []

    def make_batch(n: int, tag: str) -> List[Dict]:
        t0 = time.perf_counter()
        if cond.startswith("E"):
            # E は以前と同じ用途名（再現性のため）。E2 以降（E の再現）は新しいコースの乱数だけを変える
            purpose = "extra-gen-random" if cond == "E" else f"extra-gen-{cond.lower()}random"
            courses, st = generate("random", count=n, rng=purpose_rng(seed, f"{purpose}/{tag}"),
                                   length=a.length, num_edits=a.num_edits, forbidden=forbidden,
                                   workers=a.workers, id_prefix=f"{cond}{seed}-{tag}")
        elif a.score == "random":
            # D11：作問AIは新しいコースを選ばない（E と同じ作り方、用途名だけ別）。違いは落ちたコースの解き直し
            courses, st = generate("random", count=n, rng=purpose_rng(seed, f"extra-gen-{cond.lower()}random/{tag}"),
                                   length=a.length, num_edits=a.num_edits, forbidden=forbidden,
                                   workers=a.workers, id_prefix=f"{cond}{seed}-{tag}")
        elif a.score == "progress" and teacher.get("progress") is None:
            # D5 の最初のラウンド（前のラウンドがなく、進み具合が分からない）は、E と同じ作り方で出す
            courses, st = generate("random", count=n, rng=purpose_rng(seed, f"extra-gen-{cond.lower()}first/{tag}"),
                                   length=a.length, num_edits=a.num_edits, forbidden=forbidden,
                                   workers=a.workers, id_prefix=f"{cond}{seed}-{tag}R")
        elif cond != "D" and state["random_share"] > 0:
            courses, st = generate_mixed(count=n, random_share=state["random_share"],
                                         rng_teacher=purpose_rng(seed, f"extra-gen-{cond.lower()}teacher/{tag}"),
                                         rng_random=purpose_rng(seed, f"extra-gen-{cond.lower()}random/{tag}"),
                                         model=teacher["model"], forbidden=forbidden, id_prefix=f"{cond}{seed}-{tag}",
                                         length=a.length, num_edits=a.num_edits,
                                         candidates_per_course=a.candidates_per_course, min_share=a.min_share,
                                         workers=a.workers, score=a.score, target=a.target,
                                         progress=teacher.get("progress"), mistakes=teacher.get("mistakes"),
                                         scorer=teacher.get("scorer"), soften=a.soften,
                                         seen_cells=teacher.get("seen_cells"),
                                         cell_probs=teacher.get("cell_probs"))
        else:
            # D（D1）は以前と同じ用途名・接頭辞（再現性のため）。D3 以降は版ごとに分ける
            purpose = "extra-gen-teacher" if cond == "D" else f"extra-gen-{cond.lower()}teacher"
            courses, st = generate("teacher", count=n, rng=purpose_rng(seed, f"{purpose}/{tag}"),
                                   model=teacher["model"], length=a.length, num_edits=a.num_edits,
                                   candidates_per_course=a.candidates_per_course, min_share=a.min_share,
                                   forbidden=forbidden, workers=a.workers, id_prefix=f"{cond}{seed}-{tag}",
                                   score="deficit" if a.score == "tilt" else a.score, target=a.target,
                                   progress=teacher.get("progress"),
                                   mistakes=teacher.get("mistakes"),
                                   seen_cells=teacher.get("seen_cells"), cell_probs=teacher.get("cell_probs"))
        forbidden.update(tuple(c["heights"]) for c in courses)
        if a.score in ("novelty", "deficit", "tilt"):
            # D17・D18・D22：出題した（練習に回した）コースの難所の形を数える。次の出題では少ない形を優先する
            for c in courses:
                for cell in edit_cells(c["heights"], c["edited_pipe_ids"]):
                    teacher["seen_cells"][cell] = teacher["seen_cells"].get(cell, 0) + 1
        for c in courses:
            fresh_log.write(json.dumps({k: v for k, v in c.items() if k != "verified_actions"},
                                       ensure_ascii=False) + "\n")
        cost.append({"kind": "generate", "tag": tag, "count": n, "seconds": round(time.perf_counter() - t0, 2),
                     "stats": st})
        return courses

    def refill(n: int) -> List[Dict]:
        state["od"] += 1
        return make_batch(n, f"r{state['round']}-od{state['od']}")

    queue = FreshQueue(refill=refill, refill_size=a.refill_size)
    vec_env = None
    logger_cb = None
    curve_rows: List[Dict[str, Any]] = []
    try:
        torch.set_num_threads(a.torch_threads)

        def make_env(i):
            def _init():
                s = FreshCourseSampler(queue=queue, seed=seed, length=a.length, pool_prob=a.pool_prob,
                                       pool_name=f"fresh-{cond}", stream=f"env{i}")
                if a.retry_failed:
                    return RetryOnFailEnv(s, max_retries=a.retry_failed, pipe_gap=100, max_episode_steps=5000)
                return SampledCourseEnv(s, pipe_gap=100, max_episode_steps=5000)
            return _init

        vec_env = DummyVecEnv([make_env(i) for i in range(a.n_envs)])
        model = PPO.load(base["model_path"], env=vec_env, device="cpu")
        n_updates0 = int(getattr(model, "_n_updates", 0))
        record["start_state"] = {"policy_sha256": sha256_tensors(model.policy.state_dict()),
                                 "optimizer_sha256": sha256_tensors(model.policy.optimizer.state_dict()),
                                 "n_updates_at_start": n_updates0}
        model.set_random_seed(seed)
        save()

        learned = {"started": False}  # 最初の learn までは、model.num_timesteps に事前学習の値が残っている

        def branch_steps() -> int:
            return int(model.num_timesteps) if learned["started"] else 0

        def curve(label):
            t0 = time.perf_counter()
            row = {"branch_steps": branch_steps(), "point": label, "set_name": curve_set.set_name,
                   **eval_mean(sb3_policy(model), curve_set.courses), "eval_s": round(time.perf_counter() - t0, 2)}
            curve_rows.append(row)
            print(f"[curve {label:>6} {row['branch_steps']:>8}] {row['set_name']} mean_passed={row['mean_passed']} "
                  f"completed={row['completion_rate']}", flush=True)

        curve("start")
        t_learn = time.perf_counter()
        logger_cb = EpisodeLogger(a.n_envs, a.round_steps, t_learn)
        cbs = [logger_cb]
        if a.checkpoint_every:
            cbs.append(CheckpointCallback(save_freq=max(a.checkpoint_every // a.n_envs, 1),
                                          save_path=str(run_dir / "checkpoints"), name_prefix="model"))
        callbacks = CallbackList(cbs)
        train_s = 0.0
        n_rounds = -(-a.total_steps // a.round_steps)
        for r in range(n_rounds):
            state["round"], state["od"] = r, 0
            teacher_off = 0 <= a.teacher_until_round <= r
            if teacher_off:
                # D13：最後の区間は E と同じ出題（作問AI分 0）。調べる飛行もしない
                state["random_share"] = 1.0
                share_log.append({"round": r, "teacher_share": 0.0, "teacher_off": True})
                record["teacher_share"] = share_log
            if a.score == "novelty":
                teacher.setdefault("seen_cells", {})  # D17：調べる飛行はしない
            elif a.score == "deficit":
                # D18：調べる飛行はしない。E の作り方での難所の形の割合を最初に1回だけ数える
                teacher.setdefault("seen_cells", {})
                if "cell_probs" not in teacher:
                    teacher["cell_probs"] = cell_distribution(purpose_rng(seed, f"extra-cellprob-{cond.lower()}"),
                                                              a.cell_prob_samples, a.length, a.num_edits)
                    record["cell_prob_kinds"] = len(teacher["cell_probs"])
            elif a.score in ("potential", "uncertainty", "near_miss"):
                # D12：調べる飛行はしない。候補はその場で今の鳥（学習中のモデル、重みは変えない）で飛ばして点数をつける
                teacher["scorer"] = make_scorer(model)
                teacher.setdefault("model", None)
            elif not cond.startswith("E") and a.score != "random" and not teacher_off:
                t0 = time.perf_counter()
                ccourses, _ = generate("random", count=a.collect, rng=purpose_rng(seed, f"extra-collect/r{r}"),
                                       length=a.length, num_edits=a.num_edits, forbidden=forbidden, verify=False,
                                       id_prefix=f"C{seed}-r{r}")
                pol = sb3_policy(model)
                flights = [fly(c["heights"], pol, course_id=c["course_id"]) for c in ccourses]
                X, y, dropped = encounters_to_xy([e for f in flights for e in f.encounters],
                                                 {c["course_id"]: c["heights"] for c in ccourses},
                                                 a.feature_version)
                # 直近 teacher_window ラウンドの飛行を合わせて学ぶ（出題の傾向がラウンドごとに急に変わらないように）
                teacher.setdefault("data", []).append((X, y))
                teacher["data"] = teacher["data"][-a.teacher_window:]
                X = np.concatenate([d[0] for d in teacher["data"]])
                y = np.concatenate([d[1] for d in teacher["data"]])
                fm = FailureModel(feature_version=a.feature_version).fit(X, y)
                teacher["model"] = fm
                fm.save(run_dir / "teacher" / f"round{r}.json")
                cells = edit_cell_counts(ccourses, flights)
                teacher["progress"] = progress_table(teacher.get("cells"), cells)
                teacher["cells"] = cells
                # D14：直近 mistake_window ラウンドの落ちた形を合わせる（続けて落ちる形ほど多く入り、選ばれやすい）
                teacher.setdefault("mistake_hist", []).append(mistake_patterns(ccourses, flights, with_post=a.mistake_post))
                teacher["mistake_hist"] = teacher["mistake_hist"][-a.mistake_window:]
                teacher["mistakes"] = [m for ms in teacher["mistake_hist"] for m in ms]
                if a.score == "tilt":
                    # D22：E の作り方での難所の形の割合を、今の鳥の落ちやすさで少しだけ傾ける（偏りは D18 と同じ方法でならす）
                    teacher.setdefault("seen_cells", {})
                    if "base_cell_probs" not in teacher:
                        teacher["base_cell_probs"] = cell_distribution(
                            purpose_rng(seed, f"extra-cellprob-{cond.lower()}"), a.cell_prob_samples, a.length, a.num_edits)
                    teacher["cell_probs"], tinfo = tilt_cell_probs(teacher["base_cell_probs"], cells, a.tilt)
                    record.setdefault("tilt_log", []).append({"round": r, **tinfo})
                collect_mean = float(np.mean([f.passed for f in flights]))
                if a.adaptive_share and state["prev_collect"] is not None:
                    tshare = 1.0 - state["random_share"]
                    tshare = min(0.7, tshare + 0.1) if collect_mean >= state["prev_collect"] else max(0.1, tshare - 0.2)
                    state["random_share"] = round(1.0 - tshare, 4)
                state["prev_collect"] = collect_mean
                share_log.append({"round": r, "collect_mean_passed": round(collect_mean, 3),
                                  "teacher_share": round(1.0 - state["random_share"], 4)})
                record["teacher_share"] = share_log  # D7：この時点の鳥が実際に落ちた難所の形
                (run_dir / "teacher" / f"round{r}_progress.json").write_text(json.dumps(
                    {"cells": {f"{k[0]},{k[1]}": v for k, v in cells.items()},
                     "progress": None if teacher["progress"] is None else
                     {f"{k[0]},{k[1]}": round(v, 4) for k, v in teacher["progress"].items()}}))
                cost.append({"kind": "teacher_fit", "round": r, "seconds": round(time.perf_counter() - t0, 2),
                             "flight_steps": int(sum(f.steps for f in flights)),
                             "collect_mean_passed": float(np.mean([f.passed for f in flights])),
                             "failure_types": {t: sum(f.failure_type == t for f in flights)
                                               for t in fm.classes[1:]},
                             "class_counts": fm.fit_info["class_counts"], "dropped_other": dropped,
                             "teacher_window_rounds": len(teacher["data"]), "fit_rows": int(len(y)),
                             "mistake_patterns": len(teacher["mistakes"])})
            discarded = queue.drain()
            if r:
                cost.append({"kind": "discard", "round": r, "unused_courses": discarded})
            queue.extend(make_batch(a.round_courses, f"r{r}"))
            target = min(a.total_steps, (r + 1) * a.round_steps)
            remaining = target - branch_steps()
            if remaining > 0:
                t0 = time.perf_counter()
                model.learn(total_timesteps=remaining, callback=callbacks, reset_num_timesteps=not learned["started"],
                            progress_bar=False)
                learned["started"] = True
                train_s += time.perf_counter() - t0
            curve("round" if r < n_rounds - 1 else "final")
            record["progress"] = {"round": r, "num_timesteps": branch_steps()}
            save()

        model_path = run_dir / "model.zip"
        model.save(model_path)
        counts = sum_counts(vec_env.env_method("get_counts"))
        vec_env.close()
        vec_env = None

        # 最終評価（P・M のみ）。A の評価と同じ列で書く
        pol = sb3_policy(model)
        rows = []
        for s in eval_sets:
            rows += evaluate_policy_on_set(pol, s, experiment_version=a.experiment_version, eval_run_id=run_id,
                                           model_id=model_name, condition=cond, train_seed=seed)
        with (run_dir / "eval.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
            w.writeheader()
            w.writerows(rows)
        eval_summary = {s.set_name: {
            "mean_passed": round(float(np.mean([x["passed"] for x in rows if x["set_name"] == s.set_name])), 3),
            "completion_rate": round(float(np.mean([x["completed"] for x in rows if x["set_name"] == s.set_name])), 3),
        } for s in eval_sets}

        eps = logger_cb.episodes
        teacher_s = sum(c["seconds"] for c in cost if "seconds" in c)
        record["result"] = {
            "num_timesteps": int(model.num_timesteps),
            "n_updates": int(getattr(model, "_n_updates", -1)) - n_updates0,
            "episodes": len(eps),
            "course_counts": counts,
            "fresh": {"added": queue.added, "used": len(queue.used), "unique_used": len(set(queue.used)),
                      "on_demand_refills": queue.on_demand_refills, "retries_added": queue.retries_added},
            "eval": eval_summary,
            "model_sha256": sha256_file(model_path),
        }
        record["cost"] = {"teacher_and_generation_s": round(teacher_s, 2), "train_s": round(train_s, 2),
                          "flight_steps_for_teacher": int(sum(c.get("flight_steps", 0) for c in cost)),
                          "items": cost}
        record["memory"] = {"max_rss_self_mib": round(max_rss_mib(), 1)}
        record["status"] = "complete"
        print(json.dumps({"result": record["result"], "cost_s": record["cost"]["teacher_and_generation_s"]},
                         ensure_ascii=False, indent=2))
        return 0
    except BaseException as exc:
        record["status"] = "failed"
        record["error"] = "".join(traceback.format_exception(exc))
        raise
    finally:
        fresh_log.close()
        if logger_cb is not None:
            write_csv(run_dir / "episodes.csv", logger_cb.episodes)
            write_csv(run_dir / "progress.csv", logger_cb.progress)
        if curve_rows:
            write_csv(run_dir / "curve.csv", curve_rows)
        if vec_env is not None:
            vec_env.close()
        record["finished_utc"] = utc_now()
        save()
        print(f"status: {record['status']} -> {rec_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
