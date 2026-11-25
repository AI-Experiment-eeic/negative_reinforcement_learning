"""毎回新しいコースを出題する仕組み（条件D・E用）。

FreshCourseSampler は本実験の CourseSampler を継承し、「プールから選ぶ」部分だけを
「共有のキュー FreshQueue から、新しく作った確認済みのコースを 1 本ずつ取り出す（同じコースは 2 度使わない）」
に差し替える。通常コースの生成と、プールか通常かを決める乱数は CourseSampler と同じ用途名を使うので、
同じ seed の D と E では、どのエピソードが通常コースか・その通常コースの高さは完全に同じになる。
違うのは新しいコースの作り方（作問AIかランダムか）だけ。

キューが空になったら、refill（呼び出し側が渡す関数）でその場で補充する。補充にかかった時間とコース数は記録する。
DummyVecEnv（同じプロセス）で、全ての並列環境が同じキューを共有する前提。
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Dict, List, Optional

from flappy_exp.course_env import validate_course
from flappy_exp.samplers import SOURCE_NORMAL, SOURCE_POOL, CourseSampler, CourseSpec, SampledCourseEnv


class FreshQueue:
    def __init__(self, refill: Optional[Callable[[int], List[Dict]]] = None, refill_size: int = 40) -> None:
        self._q: deque = deque()
        self.refill = refill
        self.refill_size = int(refill_size)
        self.used: List[str] = []
        self.on_demand_refills = 0
        self.on_demand_seconds = 0.0
        self.added = 0
        self.retries_added = 0

    def extend(self, courses: List[Dict]) -> None:
        self._q.extend(courses)
        self.added += len(courses)

    def __len__(self) -> int:
        return len(self._q)

    def pop(self) -> Dict:
        if not self._q:
            if self.refill is None:
                raise RuntimeError("新しいコースのキューが空で、補充の方法がありません")
            t0 = time.perf_counter()
            self.extend(self.refill(self.refill_size))
            self.on_demand_refills += 1
            self.on_demand_seconds += time.perf_counter() - t0
        c = self._q.popleft()
        self.used.append(c["course_id"])
        return c

    def push_front(self, course: Dict) -> None:
        """条件D11：落ちたコースを、次に出題するコースとして先頭に戻す（解き直し）。"""
        self._q.appendleft(course)
        self.retries_added += 1

    def drain(self) -> int:
        """使われなかったコースを捨てる（ラウンドの終わりに、古い作問AIのコースを残さない）。"""
        n = len(self._q)
        self._q.clear()
        return n


class FreshCourseSampler(CourseSampler):
    def __init__(self, *, queue: FreshQueue, seed: int, length: int = 20, pool_prob: float = 0.5,
                 pool_name: str = "fresh", stream: str = "") -> None:
        # CourseSampler の検査を通すための仮のプール（実際には使わない）
        placeholder = [{"course_id": "_placeholder", "heights": [100] * length}]
        super().__init__(condition="B", seed=seed, length=length, pool=placeholder, pool_name=pool_name,
                         pool_prob=pool_prob, stream=stream)
        self.queue = queue

    def sample(self) -> CourseSpec:
        if self._rng_mix.random() < self.pool_prob:
            c = self.queue.pop()
            return CourseSpec(c["course_id"], validate_course(c["heights"], length=self.length), SOURCE_POOL,
                              self.pool_name)
        heights = validate_course(self._normal_generator(self._rng_normal, self.length), length=self.length)
        stream = f"-{self._stream}" if self._stream else ""
        cid = f"normal-s{self.seed}{stream}{self._restart_tag}-{self._normal_count}"
        self._normal_count += 1
        return CourseSpec(cid, heights, SOURCE_NORMAL, None)


class RetryOnFailEnv(SampledCourseEnv):
    """条件D11：新しいコース（プール側）で衝突したら、そのコースを解き直しとしてキューの先頭に戻す。

    1本のコースの解き直しは max_retries 回まで（解き直しでも落ちたら、さらにもう1回…とはしない）。
    解き直しのコースは、次にプール側を引いた並列環境（どれでもよい）に出る。
    通常コース・コースの生成・プールか通常かの乱数は E と同じで、違いは解き直しだけ。
    """

    def __init__(self, sampler: "FreshCourseSampler", max_retries: int = 1, **env_kwargs) -> None:
        super().__init__(sampler, **env_kwargs)
        self.max_retries = int(max_retries)
        self._by_id: Dict[str, Dict] = {}

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        spec = self._spec
        if terminated and spec.source == SOURCE_POOL and info.get("end_reason") == "collision":
            base_id, _, n = spec.course_id.partition("-retry")
            done = int(n) if n else 0
            if done < self.max_retries:
                self.sampler.queue.push_front({"course_id": f"{base_id}-retry{done + 1}",
                                               "heights": list(spec.heights)})
        return obs, reward, terminated, truncated, info
