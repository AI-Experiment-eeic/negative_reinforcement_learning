"""SB3（PPO）のモデルを、Aの出し分け環境で短く学習し、Aの評価で読み込めることの確認。

学習の成否は見ない（数百ステップしか学習しない）。確かめるのは次の点だけ。
- SampledCourseEnv が SB3 の学習ループで動く（観測・行動・終端の形が合う）
- 保存した model.zip を sb3_ppo_loader で読み込み、run_evaluation が complete になる
- 同じモデルの評価を 2 回行うと同じ結果になる（決定論的な評価）
"""

import pytest

torch = pytest.importorskip("torch")
sb3 = pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from flappy_exp.evaluate import (  # noqa: E402
    ModelEntry,
    make_eval_set,
    read_results_csv,
    run_evaluation,
    sb3_ppo_loader,
)
from flappy_exp.samplers import CourseSampler, SampledCourseEnv  # noqa: E402


def _pool():
    return [{"course_id": f"pool{i}", "heights": [130, 140, 150, 60, 150, 140] + [130] * 14} for i in range(3)]


def test_ppo_trains_on_sampled_env_and_evaluates(tmp_path):
    torch.set_num_threads(1)

    def make(i):
        return lambda: SampledCourseEnv(
            CourseSampler(condition="C", seed=0, pool=_pool(), pool_name="p", stream=f"env{i}")
        )

    venv = DummyVecEnv([make(i) for i in range(2)])
    model = PPO("MlpPolicy", venv, n_steps=128, batch_size=64, n_epochs=1, seed=0, device="cpu")
    model.learn(total_timesteps=256)
    counts = venv.env_method("get_counts")
    assert sum(c["normal"]["steps"] + c["pool"]["steps"] for c in counts) >= 256
    path = tmp_path / "model.zip"
    model.save(path)

    eval_set = make_eval_set({
        "set_name": "SMOKE", "set_version": "smoke-v1",
        "courses": [
            {"course_id": "s0", "heights": [130] * 10, "length": 10, "pipe_gap": 100},
            {"course_id": "s1", "heights": [100, 170] * 5, "length": 10, "pipe_gap": 100},
        ],
    })
    models = [ModelEntry("C_seed0", "C", 0, sb3_ppo_loader(path))]
    m1 = run_evaluation(models, [eval_set], out_dir=tmp_path, experiment_version="smoke", eval_run_id="r1")
    m2 = run_evaluation(models, [eval_set], out_dir=tmp_path, experiment_version="smoke", eval_run_id="r2")
    assert m1["status"] == m2["status"] == "complete", (m1["failures"], m1["problems"])
    assert m1["versions"]["stable-baselines3"] == sb3.__version__
    strip = lambda rows: [{k: v for k, v in r.items() if k != "eval_run_id"} for r in rows]
    assert strip(read_results_csv(tmp_path / "r1.csv")) == strip(read_results_csv(tmp_path / "r2.csv"))
