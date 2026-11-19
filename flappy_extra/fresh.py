"""毎回新しいコースを出題する仕組み（条件D・B'用）。

FreshCourseSampler は本実験の CourseSampler を継承し、「プールから選ぶ」部分だけを
「共有のキュー FreshQueue から、新しく作った確認済みのコースを 1 本ずつ取り出す（同じコースは 2 度使わない）」
に差し替える。通常コースの生成と、プールか通常かを決める乱数は CourseSampler と同じ用途名を使うので、
同じ seed の D と B' では、どのエピソードが通常コースか・その通常コースの高さは完全に同じになる。
違うのは新しいコースの作り方（作問AIかランダムか）だけ。

キューが空になったら、refill（呼び出し側が渡す関数）でその場で補充する。補充にかかった時間とコース数は記録する。
DummyVecEnv（同じプロセス）で、全ての並列環境が同じキューを共有する前提。
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Dict, List, Optional

from flappy_exp.course_env import validate_course
from flappy_exp.samplers import SOURCE_NORMAL, SOURCE_POOL, CourseSampler, CourseSpec


class FreshQueue:
    def __init__(self, refill: Optional[Callable[[int], List[Dict]]] = None, refill_size: int = 40) -> None:
        self._q: deque = deque()
        self.refill = refill
        self.refill_size = int(refill_size)
        self.used: List[str] = []
        self.on_demand_refills = 0
        self.on_demand_seconds = 0.0
        self.added = 0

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
