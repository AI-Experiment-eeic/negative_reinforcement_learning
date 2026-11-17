"""コースの出し分け（担当A：samplers）。

- 条件A：毎エピソード、通常コースを新しく生成する。
- 条件B・C：エピソード開始時に確率 pool_prob（既定 0.5）でプールから一様に 1 コースを選び
  （同じコースを繰り返し選んでよい）、それ以外は通常コースを新しく生成する。

50％はエピソードを選ぶ確率であり、学習ステップの割合ではない。通常とプールそれぞれの
エピソード数・ステップ数を SampledCourseEnv が数える。どちらから選ばれたかは info にだけ入れ、
観測には加えない。

通常コースの生成器は C の courses が正式版。ここの generate_normal_course は計画書の初期案
（100〜170px を 10px 刻みの 8 段階から独立に選ぶ）に従った暫定版で、C の生成器を
normal_generator 引数で差し替えられるようにしてある。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium
import numpy as np

from flappy_exp.course_env import CourseFlappyBirdEnv, validate_course

NORMAL_TOPS: Tuple[int, ...] = tuple(range(100, 171, 10))  # 100, 110, ..., 170（8 段階）
CONDITIONS = ("A", "B", "C")
SOURCE_NORMAL = "normal"
SOURCE_POOL = "pool"


def purpose_rng(seed: int, purpose: str) -> np.random.Generator:
    """学習 seed と用途名から、用途ごとに独立した乱数生成器を作る。

    同じ seed の数字を使っても、用途名が違えば別の乱数列になる（計画書 6「乱数の用途」）。
    """
    key = int.from_bytes(hashlib.sha256(purpose.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([int(seed), key]))


def generate_normal_course(rng: np.random.Generator, length: int = 20) -> Tuple[int, ...]:
    """通常コース（暫定版）：8 段階の上端高さを独立に一様に選ぶ。C の生成器に置き換える予定。"""
    return tuple(int(x) for x in rng.choice(NORMAL_TOPS, size=length))


@dataclass(frozen=True)
class CourseSpec:
    """1 エピソードで使うコース。"""

    course_id: str
    heights: Tuple[int, ...]
    source: str  # "normal" または "pool"
    pool_name: Optional[str] = None


class CourseSampler:
    """エピソード開始時にコースを 1 つ選ぶ。"""

    def __init__(
        self,
        *,
        condition: str,
        seed: int,
        length: int = 20,
        pool: Optional[Sequence[Dict[str, Any]]] = None,
        pool_name: Optional[str] = None,
        pool_prob: float = 0.5,
        normal_generator: Callable[[np.random.Generator, int], Sequence[int]] = generate_normal_course,
        stream: str = "",
    ) -> None:
        """
        pool は {"course_id": str, "heights": [...]} の列（C の make_pools の出力から作る）。
        stream は並列環境ごとの識別名（例 "env3"）。同じ seed でも並列環境ごとに乱数列を分ける。
        """
        if condition not in CONDITIONS:
            raise ValueError(f"condition は {CONDITIONS} のどれかです: {condition!r}")
        if condition == "A":
            if pool is not None:
                raise ValueError("条件Aではプールを使いません")
        else:
            if not pool:
                raise ValueError(f"条件{condition}にはプールが必要です")
            if not pool_name:
                raise ValueError("pool_name を指定してください")
            if not (0.0 <= pool_prob <= 1.0):
                raise ValueError("pool_prob は 0〜1 です")
        self.condition = condition
        self.seed = int(seed)
        self.length = int(length)
        self.pool_prob = float(pool_prob) if condition != "A" else 0.0
        self.pool_name = pool_name
        self._normal_generator = normal_generator
        self._pool: List[CourseSpec] = []
        seen = set()
        for item in pool or []:
            cid = str(item["course_id"])
            if cid in seen:
                raise ValueError(f"プール内でコースIDが重複しています: {cid}")
            seen.add(cid)
            heights = validate_course(item["heights"], length=self.length)
            self._pool.append(CourseSpec(cid, heights, SOURCE_POOL, pool_name))

        self._stream = stream
        self.restart()

    def restart(self, reset_seed: Optional[int] = None) -> None:
        """乱数列を最初からやり直す。reset_seed を与えると、それも混ぜた別の列にする。

        環境の reset(seed=...) から呼ばれる。同じ reset_seed なら同じコース列になる。
        """
        suffix = f"/{self._stream}" if self._stream else ""
        if reset_seed is not None:
            suffix += f"/reset{int(reset_seed)}"
        self._rng_mix = purpose_rng(self.seed, f"train_mix{suffix}")  # プールか通常か、プール内のどれか
        self._rng_normal = purpose_rng(self.seed, f"train_normal_course{suffix}")  # 通常コースの生成
        self._normal_count = 0
        self._restart_tag = "" if reset_seed is None else f"-r{int(reset_seed)}"

    @property
    def pool(self) -> Tuple[CourseSpec, ...]:
        return tuple(self._pool)

    def sample(self) -> CourseSpec:
        if self._pool and self._rng_mix.random() < self.pool_prob:
            return self._pool[int(self._rng_mix.integers(len(self._pool)))]
        heights = validate_course(self._normal_generator(self._rng_normal, self.length), length=self.length)
        stream = f"-{self._stream}" if self._stream else ""
        cid = f"normal-s{self.seed}{stream}{self._restart_tag}-{self._normal_count}"
        self._normal_count += 1
        return CourseSpec(cid, heights, SOURCE_NORMAL, None)


class SampledCourseEnv(gymnasium.Env):
    """reset のたびに CourseSampler でコースを選んでプレイする環境（B の学習用）。

    観測・行動・報酬・終端は CourseFlappyBirdEnv と同じ。info に course_id・course_source・
    pool_name を加える。get_counts() で通常／プール別のエピソード数・ステップ数を返す
    （SB3 の VecEnv では env_method("get_counts") で取り出せる）。
    """

    metadata = CourseFlappyBirdEnv.metadata

    def __init__(self, sampler: CourseSampler, **env_kwargs: Any) -> None:
        self.sampler = sampler
        self.env = CourseFlappyBirdEnv(course_length=sampler.length, **env_kwargs)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.render_mode = self.env.render_mode
        self._spec: Optional[CourseSpec] = None
        self._counts = {
            s: {"episodes": 0, "steps": 0, "completed": 0} for s in (SOURCE_NORMAL, SOURCE_POOL)
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        if options and "course" in options:
            raise ValueError("SampledCourseEnv ではコースを外から指定しません")
        super().reset(seed=seed)
        if seed is not None:
            # SB3 は学習開始時に 1 度だけ seed 付きで reset する。同じ seed なら同じコース列にする
            self.sampler.restart(seed)
        self._spec = self.sampler.sample()
        obs, info = self.env.reset(seed=seed, options={"course": self._spec.heights})
        self._counts[self._spec.source]["episodes"] += 1
        return obs, self._add(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        c = self._counts[self._spec.source]
        c["steps"] += 1
        if info["completed"]:
            c["completed"] += 1
        return obs, reward, terminated, truncated, self._add(info)

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    def get_counts(self) -> Dict[str, Dict[str, int]]:
        return {s: dict(v) for s, v in self._counts.items()}

    def _add(self, info: Dict) -> Dict:
        info = dict(info)
        info["course_id"] = self._spec.course_id
        info["course_source"] = self._spec.source
        info["pool_name"] = self._spec.pool_name
        return info
