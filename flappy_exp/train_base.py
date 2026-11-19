"""事前学習（共通モデル）を作る（担当B：train_base）。

設定ファイル（configs/*.json）を読み、1つの学習seedについて、
Aの course_env（成功・衝突で終わる有限課題）と samplers の条件A（毎エピソード通常コースを新しく生成）で
PPOを学習する。

- 観測・報酬・物理・終端は A の環境のまま。コースの区分やIDは鳥に見せない。
- 設定値は config から読み、モデルが実際に持つ値も記録する（「既定値」とだけ書かない）。
- 途中のモデル（最適化器の状態を含む SB3 の保存形式）を checkpoint_every ごとに保存する。
- 学習後に、config の評価セット（予備セットP等）で A の evaluate を使って決定論的に評価する。
  この評価は学習ステップに含めない。最終テストTを指定することは想定しない。

保存先：runs/<実験版>/<区分>/base_seed<seed>/<実行ID>/
  run.json        実行記録（config、版、コミット、乱数、PPO実値、実ステップ数、更新回数、通常コースの数、時間、メモリ、状態）
  progress.csv    一定ステップごとの進み具合
  episodes.csv    学習中に終わった全エピソード
  checkpoints/    途中のモデル（model_<ステップ>_steps.zip）
  model.zip       最終モデル
  eval/           A の evaluate の出力（CSV と manifest）

使い方（作業フォルダで）：
  .venv/bin/python -m flappy_exp.train_base --config configs/base_pilot_v1.json --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from flappy_exp.samplers import CourseSampler, SampledCourseEnv

REPO = Path(__file__).resolve().parents[1]
CATEGORIES = ("trial", "pilot", "main")
ACTIVATIONS = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}


# ------------------------------------------------------------------ 設定
def load_config(path: os.PathLike) -> Dict[str, Any]:
    cfg = json.loads(Path(path).read_text())
    required = [
        "config_id", "experiment_version", "category", "stage", "total_steps", "checkpoint_every",
        "device", "torch_threads", "n_envs", "vec_env", "env", "course_selection", "ppo",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"config に必要な項目がありません: {missing}")
    if cfg["stage"] != "base":
        raise ValueError(f"train_base は stage=base の config だけを受け付けます: {cfg['stage']!r}")
    if cfg["category"] not in CATEGORIES:
        raise ValueError(f"category は {CATEGORIES} のどれかです: {cfg['category']!r}")
    if cfg["course_selection"].get("condition") != "A":
        raise ValueError("事前学習のコース選択は条件A（通常コースのみ）です")
    return cfg


def normal_generator_from_name(name: str):
    """None を返したときは CourseSampler の既定値（samplers.generate_normal_course）を使う。

    班の合意（学習中の通常コースは確認なしの既定値）により、"default" を使う。
    "a_provisional" は以前の config での呼び名で、既定値と同じ関数を指す。
    """
    if name in ("default", "a_provisional"):
        return None
    if name == "c_verified":
        from flappy_exp.courses import sample_normal_course_heights

        return sample_normal_course_heights
    raise ValueError(f"未知の normal_generator: {name!r}（a_provisional / c_verified）")


def ppo_kwargs_from_config(ppo_cfg: Dict[str, Any]) -> Dict[str, Any]:
    kw = {k: v for k, v in ppo_cfg.items() if k not in ("policy", "policy_kwargs")}
    pk = dict(ppo_cfg.get("policy_kwargs", {}))
    if "activation_fn" in pk:
        name = pk["activation_fn"]
        if name not in ACTIVATIONS:
            raise ValueError(f"未知の activation_fn: {name!r}")
        pk["activation_fn"] = ACTIVATIONS[name]
    if pk:
        kw["policy_kwargs"] = pk
    return kw


# ------------------------------------------------------------------ 記録の補助
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info() -> Dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception as exc:
            return f"unavailable: {exc}"

    status = run("status", "--porcelain")
    tracked_changes = [ln for ln in status.splitlines() if ln and not ln.startswith("??")]
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "tracked_changes": tracked_changes,
        "untracked": [ln[3:] for ln in status.splitlines() if ln.startswith("??")],
    }


def package_versions() -> Dict[str, Any]:
    from importlib.metadata import version

    out: Dict[str, Any] = {"python": platform.python_version()}
    for n in ["flappy-bird-gymnasium", "gymnasium", "stable-baselines3", "torch", "numpy", "pygame"]:
        try:
            out[n] = version(n)
        except Exception:
            out[n] = None
    out["torch_cuda_build"] = torch.version.cuda
    return out


def ppo_actual_settings(model: PPO) -> Dict[str, Any]:
    def at_start(v):
        return float(v(1.0)) if callable(v) else v

    policy = model.policy
    return {
        "learning_rate": at_start(model.lr_schedule),
        "n_steps": model.n_steps,
        "batch_size": model.batch_size,
        "n_epochs": model.n_epochs,
        "gamma": model.gamma,
        "gae_lambda": model.gae_lambda,
        "clip_range": at_start(model.clip_range),
        "clip_range_vf": at_start(model.clip_range_vf),
        "normalize_advantage": model.normalize_advantage,
        "ent_coef": model.ent_coef,
        "vf_coef": model.vf_coef,
        "max_grad_norm": model.max_grad_norm,
        "use_sde": model.use_sde,
        "target_kl": model.target_kl,
        "policy_class": type(policy).__name__,
        "net_arch": repr(getattr(policy, "net_arch", None)),
        "activation_fn": getattr(getattr(policy, "activation_fn", None), "__name__", None),
        "ortho_init": getattr(policy, "ortho_init", None),
        "optimizer": type(policy.optimizer).__name__,
        "optimizer_defaults": {k: repr(v) for k, v in policy.optimizer.defaults.items()},
        "n_parameters": int(sum(p.numel() for p in policy.parameters())),
    }


def max_rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform.startswith("linux") else r / (1024.0 * 1024.0)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def sum_counts(per_env: List[Dict[str, Dict[str, int]]]) -> Dict[str, Dict[str, int]]:
    total: Dict[str, Dict[str, int]] = {}
    for counts in per_env:
        for source, c in counts.items():
            t = total.setdefault(source, {k: 0 for k in c})
            for k, v in c.items():
                t[k] += int(v)
    return total


# ------------------------------------------------------------------ 学習中の記録
class EpisodeLogger(BaseCallback):
    """学習中に終わったエピソードと、一定ステップごとの進み具合を記録する。"""

    def __init__(self, n_envs: int, log_every: int, t0: float):
        super().__init__()
        self.ep_reward = np.zeros(n_envs, dtype=np.float64)
        self.episodes: List[Dict[str, Any]] = []
        self.progress: List[Dict[str, Any]] = []
        self.recent = deque(maxlen=100)
        self.log_every = log_every
        self.next_log = log_every
        self.t0 = t0

    def _on_step(self) -> bool:
        self.ep_reward += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if not done:
                continue
            info = self.locals["infos"][i]
            row = {
                "global_step": self.num_timesteps,
                "env_index": i,
                "course_id": info.get("course_id"),
                "course_source": info.get("course_source"),
                "score": info.get("score"),
                "completed": int(bool(info.get("completed"))),
                "end_reason": info.get("end_reason"),
                "collision_cause": info.get("collision_cause"),
                "steps": info.get("steps"),
                "reward_sum": round(float(self.ep_reward[i]), 4),
            }
            self.episodes.append(row)
            self.recent.append((row["score"] or 0, row["completed"]))
            self.ep_reward[i] = 0.0

        if self.num_timesteps >= self.next_log:
            elapsed = time.perf_counter() - self.t0
            scores = [s for s, _ in self.recent]
            done_rate = [c for _, c in self.recent]
            prog = {
                "global_step": self.num_timesteps,
                "elapsed_s": round(elapsed, 2),
                "fps_so_far": round(self.num_timesteps / elapsed, 1) if elapsed > 0 else None,
                "episodes": len(self.episodes),
                "mean_score_last100": round(float(np.mean(scores)), 3) if scores else None,
                "completion_rate_last100": round(float(np.mean(done_rate)), 3) if done_rate else None,
            }
            self.progress.append(prog)
            print(
                f"[{prog['global_step']:>8} steps] {prog['elapsed_s']:>8.1f}s fps={prog['fps_so_far']} "
                f"episodes={prog['episodes']} score(last100)={prog['mean_score_last100']} "
                f"completed(last100)={prog['completion_rate_last100']}",
                flush=True,
            )
            while self.next_log <= self.num_timesteps:
                self.next_log += self.log_every
        return True


# ------------------------------------------------------------------ 評価（Aの evaluate を使う）
def evaluate_after_training(
    model_path: Path, set_paths: List[str], *, out_dir: Path, experiment_version: str, model_id: str, seed: int
) -> Dict[str, Any]:
    from flappy_exp.evaluate import ModelEntry, load_eval_set, read_results_csv, run_evaluation, sb3_ppo_loader

    sets = [load_eval_set(REPO / p if not Path(p).is_absolute() else p) for p in set_paths]
    manifest = run_evaluation(
        [ModelEntry(model_id, "base", seed, sb3_ppo_loader(model_path))],
        sets,
        out_dir=out_dir,
        experiment_version=experiment_version,
    )
    summary: Dict[str, Any] = {
        "eval_run_id": manifest["eval_run_id"],
        "status": manifest["status"],
        "csv": manifest.get("csv"),
        "failures": manifest.get("failures", []),
        "by_set": {},
    }
    if manifest["status"] == "complete" and manifest.get("csv"):
        csv_path = Path(manifest["csv"])
        if not csv_path.is_absolute():
            csv_path = out_dir / csv_path.name
        rows = read_results_csv(csv_path)
        for name in sorted({r["set_name"] for r in rows}):
            rs = [r for r in rows if r["set_name"] == name]
            summary["by_set"][name] = {
                "n_courses": len(rs),
                "course_length": sorted({r["course_length"] for r in rs}),
                "mean_passed": round(float(np.mean([r["passed"] for r in rs])), 3),
                "completion_rate": round(float(np.mean([r["completed"] for r in rs])), 3),
            }
    return summary


# ------------------------------------------------------------------ 本体
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="担当B：事前学習（共通モデル）")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True, help="学習seed（config の train_seeds に含まれること）")
    p.add_argument("--total-steps", type=int, default=None, help="動作確認用の上書き。指定すると区分は trial になる")
    p.add_argument("--out-root", default=str(REPO / "runs"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(args.seed)
    if "train_seeds" in cfg and seed not in cfg["train_seeds"]:
        raise ValueError(f"seed {seed} は config の train_seeds {cfg['train_seeds']} に含まれていません")

    category = cfg["category"]
    total_steps = int(cfg["total_steps"])
    overrides: Dict[str, Any] = {}
    if args.total_steps is not None:
        overrides["total_steps"] = {"config": total_steps, "used": int(args.total_steps)}
        total_steps = int(args.total_steps)
        category = "trial"  # 上書きした実行は予備・本番として扱わない

    git = git_info()
    if category == "main" and git["tracked_changes"]:
        raise RuntimeError(
            "本番（main）は、コミットされていない変更がある状態では実行しません: " + ", ".join(git["tracked_changes"])
        )

    model_name = f"base_seed{seed}"
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%d-%H%M%S}_{cfg['config_id']}_s{seed}"
    run_dir = Path(args.out_root) / cfg["experiment_version"] / category / model_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)  # 同じ実行IDへは上書きしない

    torch.set_num_threads(int(cfg["torch_threads"]))
    n_envs = int(cfg["n_envs"])
    env_cfg = cfg["env"]
    sel = cfg["course_selection"]

    record: Dict[str, Any] = {
        "run_id": run_id,
        "model_name": model_name,
        "stage": "base",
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
        "seeds": {
            "train": seed,
            "ppo_seed": seed,
            "course_sampler": {
                "seed": seed,
                "streams": [f"env{i}" for i in range(n_envs)],
                "reset_seeds": [seed + i for i in range(n_envs)],
                "note": "CourseSampler(seed=学習seed, stream='env<i>')。SB3は学習開始時に各環境を seed+i で reset し、"
                "samplers はその値も混ぜて乱数列を作る。用途名は train_mix / train_normal_course（samplers側）。",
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
    try:
        t_setup = time.perf_counter()
        gen = normal_generator_from_name(sel["normal_generator"])

        def make_env(i: int):
            def _init():
                kwargs = {} if gen is None else {"normal_generator": gen}
                sampler = CourseSampler(
                    condition="A", seed=seed, length=int(env_cfg["course_length"]), stream=f"env{i}", **kwargs
                )
                return SampledCourseEnv(
                    sampler, pipe_gap=int(env_cfg["pipe_gap"]), max_episode_steps=env_cfg.get("max_episode_steps")
                )

            return _init

        fns = [make_env(i) for i in range(n_envs)]
        vec_env = SubprocVecEnv(fns) if cfg["vec_env"] == "subproc" else DummyVecEnv(fns)
        model = PPO(
            cfg["ppo"].get("policy", "MlpPolicy"), vec_env, device=cfg["device"], seed=seed, verbose=0,
            **ppo_kwargs_from_config(cfg["ppo"]),
        )
        if model.device.type != torch.device(cfg["device"]).type:
            raise RuntimeError(f"config のデバイス {cfg['device']} と実際のデバイス {model.device} が違う")
        setup_s = time.perf_counter() - t_setup
        record["actual"] = {
            "device": str(model.device),
            "torch_num_threads": torch.get_num_threads(),
            "ppo": ppo_actual_settings(model),
        }
        save_record()

        t_learn = time.perf_counter()
        logger_cb = EpisodeLogger(n_envs, int(cfg.get("log_every", 20000)), t_learn)
        ckpt_cb = CheckpointCallback(
            save_freq=max(int(cfg["checkpoint_every"]) // n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="model",
        )
        model.learn(total_timesteps=total_steps, callback=CallbackList([logger_cb, ckpt_cb]), progress_bar=False)
        learn_s = time.perf_counter() - t_learn

        model_path = run_dir / "model.zip"
        model.save(model_path)
        counts = sum_counts(vec_env.env_method("get_counts"))
        vec_env.close()
        vec_env = None

        eps = logger_cb.episodes
        last = eps[-100:]
        record["result"] = {
            "num_timesteps": int(model.num_timesteps),
            "n_updates": int(getattr(model, "_n_updates", -1)),
            "rollout_size": model.n_steps * n_envs,
            "episodes": len(eps),
            "end_reasons": {r: sum(e["end_reason"] == r for e in eps) for r in ("success", "collision", "truncated")},
            "course_counts": counts,
            "train_score_mean_last100": round(float(np.mean([e["score"] for e in last])), 3) if last else None,
            "train_completion_rate_last100": round(float(np.mean([e["completed"] for e in last])), 3) if last else None,
            "checkpoints": sorted(p.name for p in (run_dir / "checkpoints").glob("*.zip")),
        }
        record["timing"] = {
            "setup_s": round(setup_s, 2),
            "learn_s": round(learn_s, 2),
            "fps_learn": round(model.num_timesteps / learn_s, 1),
        }
        record["memory"] = {"max_rss_self_mib": round(max_rss_mib(), 1)}
        save_record()

        eval_sets = cfg.get("eval_after_training", {}).get("sets", [])
        if eval_sets:
            t_eval = time.perf_counter()
            ev_version = cfg["experiment_version"] if category == "main" else f"{cfg['experiment_version']}-{category}"
            record["eval"] = evaluate_after_training(
                model_path, eval_sets, out_dir=run_dir / "eval", experiment_version=ev_version,
                model_id=model_name, seed=seed,
            )
            record["timing"]["eval_s"] = round(time.perf_counter() - t_eval, 2)
            if record["eval"]["status"] != "complete":
                raise RuntimeError(f"学習後の評価が完了しなかった: {record['eval']}")

        record["status"] = "complete"
        print(json.dumps({k: record.get(k) for k in ("result", "timing", "memory", "eval")}, ensure_ascii=False, indent=2))
        return 0
    except BaseException as exc:  # Ctrl+C を含め、途中で止まったことを記録する
        record["status"] = "failed"
        record["error"] = "".join(traceback.format_exception(exc))
        raise
    finally:
        if logger_cb is not None:
            write_csv(run_dir / "episodes.csv", logger_cb.episodes)
            write_csv(run_dir / "progress.csv", logger_cb.progress)
        if vec_env is not None:
            vec_env.close()
        record["finished_utc"] = utc_now()
        save_record()
        print(f"status: {record['status']}  ->  {rec_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
