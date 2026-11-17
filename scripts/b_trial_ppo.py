"""担当B 工程2・3：元のゲームでPPOを短く試す試運転スクリプト。

- 環境は flappy-bird-gymnasium 0.4.0 の元のゲーム（FlappyBird-v0, use_lidar=False, 観測12個）。
  コース指定・成功終端（Aの course_env）は使わない。元のゲームは衝突でしか終わらないため、
  1エピソードの長さに上限を付け、上限での打切りは truncated として記録する。
- 報酬・物理・観測は元のまま。PPOの設定は SB3 の既定値を基本とし、実際に使われた値を記録する。
- 結果は runs/<実験版>/trial/<実行ID>/ に保存する（試運転専用。本番の保存先には書かない）。
  - config.json   ：実行条件、版、PPO設定の実値、時間、速度、メモリ、状態（running/complete/failed）
  - episodes.csv  ：学習中に終わった全エピソード（通過本数、長さ、報酬合計、終わり方）
  - progress.csv  ：一定ステップごとの進み具合
  - eval.csv      ：学習後に決定論的な方策で飛ばした確認結果（学習ステップには含めない）
  - model.zip     ：学習済みモデル（PPO.load で読み込める）

使い方（VMの作業フォルダで）：
  .venv/bin/python scripts/b_trial_ppo.py --device cuda
  .venv/bin/python scripts/b_trial_ppo.py --device cpu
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

import flappy_bird_gymnasium  # noqa: F401  FlappyBird-v0 を登録する
import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

REPO = Path(__file__).resolve().parents[1]
ENV_ID = "FlappyBird-v0"
ENV_KWARGS = {"use_lidar": False}  # audio_on=False, render_mode=None, score_limit=None は既定値のまま


def make_env(max_episode_steps: int):
    def _init():
        # max_episode_steps を渡すと gymnasium の TimeLimit が付く（上限到達は truncated になる）
        return gym.make(ENV_ID, max_episode_steps=max_episode_steps, **ENV_KWARGS)

    return _init


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception as exc:  # gitが使えない場合も実行は止めない
            return f"unavailable: {exc}"

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_files": run("status", "--porcelain"),
    }


def package_versions() -> dict:
    from importlib.metadata import version

    names = ["flappy-bird-gymnasium", "gymnasium", "stable-baselines3", "torch", "numpy", "pygame"]
    out = {"python": platform.python_version()}
    for n in names:
        try:
            out[n] = version(n)
        except Exception:
            out[n] = None
    out["torch_cuda_build"] = torch.version.cuda
    return out


def ppo_actual_settings(model: PPO) -> dict:
    """モデルが実際に持っている設定値（既定値ではなく実値）を取り出す。"""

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
        "policy_repr": repr(policy),
    }


def max_rss_mib(who: int) -> float:
    r = resource.getrusage(who).ru_maxrss
    # Linux は KiB、macOS はバイト単位
    return r / 1024.0 if sys.platform.startswith("linux") else r / (1024.0 * 1024.0)


class EpisodeLogger(BaseCallback):
    """学習中に終わったエピソードと、一定ステップごとの進み具合を記録する。"""

    def __init__(self, n_envs: int, log_every: int, t0: float):
        super().__init__()
        self.ep_reward = np.zeros(n_envs, dtype=np.float64)
        self.ep_len = np.zeros(n_envs, dtype=np.int64)
        self.episodes: list[dict] = []
        self.progress: list[dict] = []
        self.recent_scores: deque = deque(maxlen=100)
        self.log_every = log_every
        self.next_log = log_every
        self.t0 = t0

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]
        infos = self.locals["infos"]
        self.ep_reward += rewards
        self.ep_len += 1
        for i, done in enumerate(dones):
            if not done:
                continue
            info = infos[i]
            truncated = bool(info.get("TimeLimit.truncated", False))
            score = info.get("score")
            self.episodes.append(
                {
                    "global_step": self.num_timesteps,
                    "env_index": i,
                    "score": score,
                    "length": int(self.ep_len[i]),
                    "reward_sum": round(float(self.ep_reward[i]), 4),
                    "end": "truncated" if truncated else "terminated",
                }
            )
            if score is not None:
                self.recent_scores.append(score)
            self.ep_reward[i] = 0.0
            self.ep_len[i] = 0

        if self.num_timesteps >= self.next_log:
            elapsed = time.perf_counter() - self.t0
            row = {
                "global_step": self.num_timesteps,
                "elapsed_s": round(elapsed, 2),
                "fps_so_far": round(self.num_timesteps / elapsed, 1) if elapsed > 0 else None,
                "episodes": len(self.episodes),
                "mean_score_last100": round(float(np.mean(self.recent_scores)), 3)
                if self.recent_scores
                else None,
                "max_score_last100": max(self.recent_scores) if self.recent_scores else None,
            }
            self.progress.append(row)
            print(
                f"[{row['global_step']:>8} steps] {row['elapsed_s']:>8.1f}s "
                f"fps={row['fps_so_far']} episodes={row['episodes']} "
                f"score(last100) mean={row['mean_score_last100']} max={row['max_score_last100']}",
                flush=True,
            )
            while self.next_log <= self.num_timesteps:
                self.next_log += self.log_every
        return True


def evaluate_deterministic(model: PPO, episodes: int, max_episode_steps: int, seed_base: int) -> list[dict]:
    """学習後の確認：探索のランダム性を切って元のゲームを飛ばす（学習ステップには含めない）。"""
    env = make_env(max_episode_steps)()
    rows = []
    try:
        for k in range(episodes):
            obs, info = env.reset(seed=seed_base + k)
            total, steps = 0.0, 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            rows.append(
                {
                    "episode": k,
                    "reset_seed": seed_base + k,
                    "score": info.get("score"),
                    "length": steps,
                    "reward_sum": round(total, 4),
                    "end": "truncated" if truncated and not terminated else "terminated",
                }
            )
    finally:
        env.close()
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="担当B：元のゲームでのPPO試運転")
    p.add_argument("--device", choices=["cuda", "cpu"], required=True)
    p.add_argument("--total-steps", type=int, default=200_000, help="指定する学習ステップ数（実ステップ数は収集単位の倍数に切り上がる）")
    p.add_argument("--n-envs", type=int, default=4, help="並列環境の数")
    p.add_argument("--vec", choices=["dummy", "subproc"], default="dummy", help="dummy=1プロセス、subproc=環境ごとに別プロセス")
    p.add_argument("--seed", type=int, default=0, help="学習seed（用途：学習）")
    p.add_argument("--max-episode-steps", type=int, default=10_000, help="1エピソードの上限（到達は truncated）")
    p.add_argument("--ppo-kwargs", type=str, default="{}", help='PPOへ渡す追加設定（JSON）。例：\'{"n_steps": 1024}\'')
    p.add_argument("--torch-threads", type=int, default=None, help="PyTorchのCPUスレッド数（未指定ならPyTorchの既定）")
    p.add_argument("--eval-episodes", type=int, default=10, help="学習後の決定論的な確認の回数（0で省略）")
    p.add_argument("--log-every", type=int, default=10_000)
    p.add_argument("--experiment-version", default="v4")
    p.add_argument("--tag", default="ppo_try", help="実行IDに付ける短い名前")
    p.add_argument("--out-root", default=str(REPO / "runs"), help="保存先の最上位（既定はリポジトリの runs/）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    started_utc = datetime.now(timezone.utc)
    run_id = f"{started_utc:%Y%m%d-%H%M%S}_{args.tag}_{args.device}_{args.vec}{args.n_envs}_s{args.seed}"
    out_dir = Path(args.out_root) / args.experiment_version / "trial" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)  # 同じ実行IDへは上書きしない

    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)

    record: dict = {
        "run_id": run_id,
        "category": "trial",
        "experiment_version": args.experiment_version,
        "status": "running",
        "started_utc": utc_now(),
        "host": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "command": " ".join([sys.executable, *sys.argv]),
        "git": git_info(),
        "versions": package_versions(),
        "env": {
            "id": ENV_ID,
            "kwargs": ENV_KWARGS,
            "max_episode_steps": args.max_episode_steps,
            "note": "元のゲーム。衝突で terminated、上限到達で truncated。コース指定・成功終端は使わない。",
        },
        "requested": {
            "device": args.device,
            "total_steps": args.total_steps,
            "n_envs": args.n_envs,
            "vec_env": args.vec,
            "seed": {"purpose": "train", "value": args.seed},
            "ppo_kwargs": json.loads(args.ppo_kwargs),
            "torch_threads": args.torch_threads,
            "eval_episodes": args.eval_episodes,
        },
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"run_id: {run_id}\nout_dir: {out_dir}", flush=True)

    vec_env = None
    callback = None
    try:
        t_setup = time.perf_counter()
        fns = [make_env(args.max_episode_steps) for _ in range(args.n_envs)]
        vec_env = SubprocVecEnv(fns) if args.vec == "subproc" else DummyVecEnv(fns)
        model = PPO(
            "MlpPolicy",
            vec_env,
            device=args.device,
            seed=args.seed,
            verbose=0,
            **record["requested"]["ppo_kwargs"],
        )
        setup_s = time.perf_counter() - t_setup

        actual_device = str(model.device)
        if args.device == "cuda" and model.device.type != "cuda":
            raise RuntimeError(f"cuda を指定したが、実際のデバイスは {actual_device} だった")
        record["actual"] = {
            "device": actual_device,
            "cuda_device_name": torch.cuda.get_device_name(0) if model.device.type == "cuda" else None,
            "torch_num_threads": torch.get_num_threads(),
            "ppo": ppo_actual_settings(model),
        }
        cfg_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))

        t_learn = time.perf_counter()
        callback = EpisodeLogger(args.n_envs, args.log_every, t_learn)
        model.learn(total_timesteps=args.total_steps, callback=callback, progress_bar=False)
        learn_s = time.perf_counter() - t_learn

        model.save(out_dir / "model.zip")
        vec_env.close()
        vec_env = None

        t_eval = time.perf_counter()
        eval_rows = (
            evaluate_deterministic(model, args.eval_episodes, args.max_episode_steps, seed_base=1_000_000)
            if args.eval_episodes > 0
            else []
        )
        eval_s = time.perf_counter() - t_eval

        eps = callback.episodes
        scores = [e["score"] for e in eps if e["score"] is not None]
        last = scores[-100:]
        record["result"] = {
            "num_timesteps": int(model.num_timesteps),
            "n_updates": int(getattr(model, "_n_updates", -1)),
            "rollout_size": model.n_steps * args.n_envs,
            "episodes": len(eps),
            "episodes_truncated": sum(e["end"] == "truncated" for e in eps),
            "train_score_mean_last100": round(float(np.mean(last)), 3) if last else None,
            "train_score_max": max(scores) if scores else None,
            "eval_score_mean": round(float(np.mean([r["score"] for r in eval_rows])), 3) if eval_rows else None,
            "eval_score_max": max(r["score"] for r in eval_rows) if eval_rows else None,
            "eval_reset_seed_base": 1_000_000,
        }
        record["timing"] = {
            "setup_s": round(setup_s, 2),
            "learn_s": round(learn_s, 2),
            "eval_s": round(eval_s, 2),
            "fps_learn": round(model.num_timesteps / learn_s, 1),
            "note": "fps_learn は学習（収集＋更新）区間だけの値。環境準備と学習後の確認は含めない。",
        }
        record["memory"] = {
            "max_rss_self_mib": round(max_rss_mib(resource.RUSAGE_SELF), 1),
            "max_rss_children_mib": round(max_rss_mib(resource.RUSAGE_CHILDREN), 1),
            "cuda_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if model.device.type == "cuda"
            else None,
        }
        write_csv(out_dir / "eval.csv", eval_rows)
        record["status"] = "complete"
        print(json.dumps({"result": record["result"], "timing": record["timing"], "memory": record["memory"]}, ensure_ascii=False, indent=2))
        return 0
    except BaseException as exc:  # Ctrl+C も含めて、途中で止まったことを記録する
        record["status"] = "failed"
        record["error"] = "".join(traceback.format_exception(exc))
        raise
    finally:
        if callback is not None:
            write_csv(out_dir / "episodes.csv", callback.episodes)
            write_csv(out_dir / "progress.csv", callback.progress)
        if vec_env is not None:
            vec_env.close()
        record["finished_utc"] = utc_now()
        cfg_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(f"status: {record['status']}  ->  {cfg_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
