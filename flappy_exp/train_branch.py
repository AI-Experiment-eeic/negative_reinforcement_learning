"""共通モデルから3条件を独立に追加学習する（担当B：train_branch）。

1回の実行で、1つの学習seed・1つの条件（A／B／C）を学習する。同じseedの A・B・C は、
同じ共通モデル（train_base の実行フォルダ）を**それぞれ独立に**読み込んで始める。
B を学習した後のモデルを C の出発点にすることはない。

- 出発点：共通モデルの `model.zip` を `PPO.load` で読み込む（重みと最適化器の状態の両方を引き継ぐ）。
  PPOの設定も共通モデルのものを使い、config の値と一致するかを確かめる。
- 乱数：分岐時に学習seedで初期化し直す（`model.set_random_seed(seed)`。python・numpy・torch・行動空間・
  環境の seed）。3条件で同じ値を使う。学習ステップは0から数え直す（`reset_num_timesteps=True`）。
- コース選択：条件A は通常コースのみ、B・C は確率 `pool_prob` でプール、残りは通常コース（Aの samplers）。
  通常コースの生成器は CourseSampler の既定値（班で合意）。
- 学習曲線：config の `curve.set`（M）を、追加学習0ステップと `curve.every` ごとに決定論的に評価する。
  評価は学習ステップ・学習時間に含めない。最終モデルは事前に決めた学習量の終了時点を採用する（Mの最高点では選ばない）。
- 記録：run.json に `stage="branch"`・`condition`（Aの評価コマンド用）、共通モデルの実行IDと SHA-256、
  プールのファイルと SHA-256、分岐直後の重み・最適化器状態の SHA-256（3条件で一致するはず）、
  CourseSampler の seed・stream、実ステップ数、更新回数、通常／プール別のエピソード数・ステップ数を残す。

保存先：runs/<実験版>/<区分>/<条件>_seed<seed>/<実行ID>/
  run.json, progress.csv, episodes.csv, curve.csv, checkpoints/, model.zip

使い方（作業フォルダで）：
  .venv/bin/python -m flappy_exp.train_branch --config configs/branch_pilot_v1.json \
      --seed 100 --condition B --base-run runs/v4/pilot/base_seed100/<実行ID>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from flappy_exp.runner import run_course, sb3_policy
from flappy_exp.samplers import CourseSampler, SampledCourseEnv
from flappy_exp.train_base import (
    CATEGORIES,
    REPO,
    EpisodeLogger,
    git_info,
    max_rss_mib,
    package_versions,
    ppo_actual_settings,
    sum_counts,
    utc_now,
    write_csv,
)

CONDITIONS = ("A", "B", "C")
PPO_CHECK_KEYS = (
    "learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
    "clip_range", "ent_coef", "vf_coef", "max_grad_norm",
)


# ------------------------------------------------------------------ 設定と入力
def load_config(path: os.PathLike) -> Dict[str, Any]:
    cfg = json.loads(Path(path).read_text())
    required = [
        "config_id", "experiment_version", "category", "stage", "conditions", "total_steps",
        "device", "torch_threads", "n_envs", "vec_env", "env", "course_selection", "ppo", "base", "curve",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"config に必要な項目がありません: {missing}")
    if cfg["stage"] != "branch":
        raise ValueError(f"train_branch は stage=branch の config だけを受け付けます: {cfg['stage']!r}")
    if cfg["category"] not in CATEGORIES:
        raise ValueError(f"category は {CATEGORIES} のどれかです: {cfg['category']!r}")
    if cfg["course_selection"].get("normal_generator", "default") != "default":
        raise ValueError("学習中の通常コースは CourseSampler の既定値を使う（班で合意）。normal_generator は 'default' にする")
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensors(obj: Any) -> str:
    """state_dict（入れ子の dict・list・テンソル・数値）を、順序どおりにハッシュする。"""
    h = hashlib.sha256()

    def walk(x: Any, key: str = "") -> None:
        if isinstance(x, torch.Tensor):
            h.update(key.encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x.keys(), key=str):
                walk(x[k], f"{key}/{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{key}[{i}]")
        else:
            h.update(f"{key}={x!r}".encode())

    walk(obj)
    return h.hexdigest()


def load_base_run(base_run: Path, *, seed: int, required_category: str) -> Dict[str, Any]:
    rec_path = base_run / "run.json"
    model_path = base_run / "model.zip"
    if not rec_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"共通モデルの実行フォルダに run.json と model.zip がありません: {base_run}")
    rec = json.loads(rec_path.read_text())
    if rec.get("stage") != "base":
        raise ValueError(f"分岐元は事前学習（stage=base）の実行です: {rec.get('stage')!r}")
    if rec.get("status") != "complete":
        raise ValueError(f"分岐元の事前学習が完了していません（status={rec.get('status')!r}）")
    if int(rec["seeds"]["train"]) != seed:
        raise ValueError(f"分岐元の学習seed {rec['seeds']['train']} と指定した seed {seed} が違います")
    if rec.get("category") != required_category:
        raise ValueError(
            f"分岐元の区分 {rec.get('category')!r} が config の base.required_category {required_category!r} と違います"
        )
    return {
        "run_dir": str(base_run),
        "run_id": rec.get("run_id"),
        "model_name": rec.get("model_name"),
        "category": rec.get("category"),
        "config_id": rec.get("config", {}).get("config_id"),
        "git_commit": rec.get("git", {}).get("commit"),
        "num_timesteps": rec.get("result", {}).get("num_timesteps"),
        "n_updates": rec.get("result", {}).get("n_updates"),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
    }


def load_pool(path: Path) -> Dict[str, Any]:
    """プールを読み込む。Cの make_pools の JSON（pool_name・courses）と、評価セット形式（set_name・courses）を受け付ける。"""
    data = json.loads(path.read_text())
    if isinstance(data, list):
        courses, name = data, path.stem
    else:
        courses = data["courses"]
        name = data.get("pool_name") or data.get("set_name") or path.stem
    pool = [{"course_id": str(c["course_id"]), "heights": [int(h) for h in c["heights"]]} for c in courses]
    ids_digest = hashlib.sha256("\n".join(c["course_id"] for c in pool).encode()).hexdigest()
    return {
        "path": str(path),
        "file_sha256": sha256_file(path),
        "pool_name": str(name),
        "count": len(pool),
        "course_ids_sha256": ids_digest,
        "courses": pool,
    }


# ------------------------------------------------------------------ 学習曲線（M）
class CurveEvaluator(BaseCallback):
    """収集の開始時（直前の更新まで反映した重み）に、学習曲線用のセットを決定論的に評価する。"""

    def __init__(self, courses: List[Dict[str, Any]], every: int, set_name: str, set_version: str):
        super().__init__()
        self.courses = courses
        self.every = int(every)
        self.next_eval = 0  # 追加学習0ステップでも評価する
        self.set_name = set_name
        self.set_version = set_version
        self.rows: List[Dict[str, Any]] = []
        self.eval_seconds = 0.0

    def evaluate_now(self, label: str) -> None:
        t0 = time.perf_counter()
        policy = sb3_policy(self.model)
        results = [run_course(c["heights"], policy, pipe_gap=int(c.get("pipe_gap", 100))) for c in self.courses]
        dt = time.perf_counter() - t0
        self.eval_seconds += dt
        row = {
            "branch_steps": int(self.model.num_timesteps),
            "n_updates_total": int(getattr(self.model, "_n_updates", -1)),
            "point": label,
            "set_name": self.set_name,
            "set_version": self.set_version,
            "n_courses": len(results),
            "mean_passed": round(float(np.mean([r["passed"] for r in results])), 3),
            "completion_rate": round(float(np.mean([1 if r["completed"] else 0 for r in results])), 3),
            "eval_s": round(dt, 2),
        }
        self.rows.append(row)
        print(
            f"[curve {row['point']:>5} {row['branch_steps']:>8} steps] {self.set_name} "
            f"mean_passed={row['mean_passed']} completed={row['completion_rate']} ({row['eval_s']}s)",
            flush=True,
        )

    def _on_rollout_start(self) -> None:
        if self.model.num_timesteps >= self.next_eval:
            self.evaluate_now("start" if self.model.num_timesteps == 0 else "every")
            while self.next_eval <= self.model.num_timesteps:
                self.next_eval += self.every

    def _on_step(self) -> bool:
        return True


# ------------------------------------------------------------------ 本体
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="担当B：共通モデルからの分岐学習（1 seed・1条件）")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--base-run", required=True, help="共通モデルの実行フォルダ（run.json と model.zip があるところ）")
    p.add_argument("--total-steps", type=int, default=None, help="動作確認用の上書き。指定すると区分は trial になる")
    p.add_argument("--curve-every", type=int, default=None, help="動作確認用の上書き（学習曲線の評価間隔）")
    p.add_argument("--out-root", default=str(REPO / "runs"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed, cond = int(args.seed), args.condition
    if seed not in cfg.get("train_seeds", [seed]):
        raise ValueError(f"seed {seed} は config の train_seeds {cfg['train_seeds']} に含まれていません")
    if cond not in cfg["conditions"]:
        raise ValueError(f"条件 {cond} は config の conditions {cfg['conditions']} に含まれていません")

    category = cfg["category"]
    total_steps = int(cfg["total_steps"])
    curve_every = int(cfg["curve"]["every"])
    overrides: Dict[str, Any] = {}
    if args.total_steps is not None:
        overrides["total_steps"] = {"config": total_steps, "used": int(args.total_steps)}
        total_steps = int(args.total_steps)
    if args.curve_every is not None:
        overrides["curve_every"] = {"config": curve_every, "used": int(args.curve_every)}
        curve_every = int(args.curve_every)
    if overrides:
        category = "trial"  # 上書きした実行は予備・本番として扱わない

    git = git_info()
    if category == "main" and git["tracked_changes"]:
        raise RuntimeError(
            "本番（main）は、コミットされていない変更がある状態では実行しません: " + ", ".join(git["tracked_changes"])
        )

    base = load_base_run(Path(args.base_run), seed=seed, required_category=cfg["base"]["required_category"])
    pool_info: Optional[Dict[str, Any]] = None
    if cond in ("B", "C"):
        pool_path = Path(cfg["pools"][cond].format(seed=seed))
        pool_path = pool_path if pool_path.is_absolute() else REPO / pool_path
        pool_info = load_pool(pool_path)

    from flappy_exp.evaluate import load_eval_set  # 学習曲線用セット（M）の読み込みは Aの形式に合わせる

    curve_path = Path(cfg["curve"]["set"])
    curve_set = load_eval_set(curve_path if curve_path.is_absolute() else REPO / curve_path)
    if curve_set.set_name.startswith("T"):
        raise ValueError(f"学習曲線に最終テスト {curve_set.set_name} は使いません")
    curve_courses = [{"course_id": c.course_id, "heights": list(c.heights), "pipe_gap": c.pipe_gap} for c in curve_set.courses]

    model_name = f"{cond}_seed{seed}"
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%d-%H%M%S}_{cfg['config_id']}_{cond}_s{seed}"
    run_dir = Path(args.out_root) / cfg["experiment_version"] / category / model_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(int(cfg["torch_threads"]))
    n_envs = int(cfg["n_envs"])
    env_cfg = cfg["env"]
    pool_prob = float(cfg["course_selection"].get("pool_prob", 0.5))

    record: Dict[str, Any] = {
        "run_id": run_id,
        "model_name": model_name,
        "stage": "branch",
        "condition": cond,
        "category": category,
        "experiment_version": cfg["experiment_version"],
        "status": "running",
        "started_utc": utc_now(),
        "host": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "command": " ".join([sys.executable, *sys.argv]),
        "config_path": str(Path(args.config)),
        "config": cfg,
        "overrides": overrides,
        "git": git,
        "versions": package_versions(),
        "base": base,
        "pool": {k: v for k, v in pool_info.items() if k != "courses"} if pool_info else None,
        "seeds": {
            "train": seed,
            "branch_reseed": seed,
            "course_sampler": {
                "seed": seed,
                "streams": [f"env{i}" for i in range(n_envs)],
                "reset_seeds": [seed + i for i in range(n_envs)],
                "note": "分岐時に model.set_random_seed(学習seed) で python・numpy・torch・行動空間・環境を初期化し直す（3条件で同じ値）。"
                "CourseSampler(seed=学習seed, stream='env<i>')。SB3は学習開始時に各環境を seed+i で reset し、samplers はその値も混ぜる。",
            },
        },
    }
    rec_path = run_dir / "run.json"

    def save_record() -> None:
        rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))

    save_record()
    print(f"run_id: {run_id}\nrun_dir: {run_dir}", flush=True)

    vec_env = None
    logger_cb: Optional[EpisodeLogger] = None
    curve_cb: Optional[CurveEvaluator] = None
    try:
        t_setup = time.perf_counter()

        def make_env(i: int):
            def _init():
                sampler = CourseSampler(
                    condition=cond, seed=seed, length=int(env_cfg["course_length"]),
                    pool=pool_info["courses"] if pool_info else None,
                    pool_name=pool_info["pool_name"] if pool_info else None,
                    pool_prob=pool_prob, stream=f"env{i}",
                )
                return SampledCourseEnv(
                    sampler, pipe_gap=int(env_cfg["pipe_gap"]), max_episode_steps=env_cfg.get("max_episode_steps")
                )

            return _init

        fns = [make_env(i) for i in range(n_envs)]
        vec_env = SubprocVecEnv(fns) if cfg["vec_env"] == "subproc" else DummyVecEnv(fns)

        model = PPO.load(base["model_path"], env=vec_env, device=cfg["device"])
        if model.device.type != torch.device(cfg["device"]).type:
            raise RuntimeError(f"config のデバイス {cfg['device']} と実際のデバイス {model.device} が違う")
        actual_ppo = ppo_actual_settings(model)
        mismatch = {
            k: {"config": cfg["ppo"][k], "model": actual_ppo[k]}
            for k in PPO_CHECK_KEYS
            if k in cfg["ppo"] and not np.isclose(float(cfg["ppo"][k]), float(actual_ppo[k]))
        }
        if mismatch:
            raise ValueError(f"共通モデルのPPO設定が config と違います: {mismatch}")
        n_updates_at_start = int(getattr(model, "_n_updates", 0))
        record["start_state"] = {
            "policy_sha256": sha256_tensors(model.policy.state_dict()),
            "optimizer_sha256": sha256_tensors(model.policy.optimizer.state_dict()),
            "optimizer_state_entries": len(model.policy.optimizer.state_dict()["state"]),
            "base_num_timesteps_in_model": int(model.num_timesteps),
            "n_updates_at_start": n_updates_at_start,
            "note": "同じseedの A・B・C で policy_sha256 と optimizer_sha256 が一致すれば、同じ出発点から分岐している。",
        }
        model.set_random_seed(seed)
        setup_s = time.perf_counter() - t_setup
        record["actual"] = {"device": str(model.device), "torch_num_threads": torch.get_num_threads(), "ppo": actual_ppo}
        save_record()

        t_learn = time.perf_counter()
        logger_cb = EpisodeLogger(n_envs, int(cfg.get("log_every", 100000)), t_learn)
        curve_cb = CurveEvaluator(curve_courses, curve_every, curve_set.set_name, curve_set.set_version)
        callbacks: List[BaseCallback] = [curve_cb, logger_cb]
        if cfg.get("checkpoint_every"):
            callbacks.append(
                CheckpointCallback(
                    save_freq=max(int(cfg["checkpoint_every"]) // n_envs, 1),
                    save_path=str(run_dir / "checkpoints"),
                    name_prefix="model",
                )
            )
        model.learn(
            total_timesteps=total_steps, callback=CallbackList(callbacks), reset_num_timesteps=True, progress_bar=False
        )
        learn_s = time.perf_counter() - t_learn

        model_path = run_dir / "model.zip"
        model.save(model_path)
        curve_cb.evaluate_now("final")  # 事前に決めた学習量の終了時点（採用する最終モデル）
        counts = sum_counts(vec_env.env_method("get_counts"))
        vec_env.close()
        vec_env = None

        eps = logger_cb.episodes
        last = eps[-100:]
        n_updates_total = int(getattr(model, "_n_updates", -1))
        train_s = learn_s - (curve_cb.eval_seconds - (curve_cb.rows[-1]["eval_s"] if curve_cb.rows else 0.0))
        record["result"] = {
            "num_timesteps": int(model.num_timesteps),
            "n_updates": n_updates_total - n_updates_at_start,
            "n_updates_total": n_updates_total,
            "rollout_size": model.n_steps * n_envs,
            "episodes": len(eps),
            "end_reasons": {r: sum(e["end_reason"] == r for e in eps) for r in ("success", "collision", "truncated")},
            "course_counts": counts,
            "train_score_mean_last100": round(float(np.mean([e["score"] for e in last])), 3) if last else None,
            "train_completion_rate_last100": round(float(np.mean([e["completed"] for e in last])), 3) if last else None,
            "curve_final": curve_cb.rows[-1] if curve_cb.rows else None,
            "checkpoints": sorted(p.name for p in (run_dir / "checkpoints").glob("*.zip")),
            "model_sha256": sha256_file(model_path),
        }
        record["timing"] = {
            "setup_s": round(setup_s, 2),
            "learn_s_including_curve": round(learn_s, 2),
            "curve_eval_s": round(curve_cb.eval_seconds, 2),
            "fps_train": round(model.num_timesteps / train_s, 1) if train_s > 0 else None,
            "note": "fps_train は学習曲線の評価時間を除いた値。",
        }
        record["memory"] = {"max_rss_self_mib": round(max_rss_mib(), 1)}
        record["status"] = "complete"
        print(json.dumps({k: record.get(k) for k in ("result", "timing", "memory")}, ensure_ascii=False, indent=2))
        return 0
    except BaseException as exc:
        record["status"] = "failed"
        record["error"] = "".join(traceback.format_exception(exc))
        raise
    finally:
        if logger_cb is not None:
            write_csv(run_dir / "episodes.csv", logger_cb.episodes)
            write_csv(run_dir / "progress.csv", logger_cb.progress)
        if curve_cb is not None:
            write_csv(run_dir / "curve.csv", curve_cb.rows)
        if vec_env is not None:
            vec_env.close()
        record["finished_utc"] = utc_now()
        save_record()
        print(f"status: {record['status']}  ->  {rec_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
