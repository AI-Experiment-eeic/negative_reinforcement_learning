"""新しいコースを作る（段階④）。

- 候補：本実験の編集規則と同じ範囲（Cの generate_edited_course と同じ規則）で、検証なしに大量に作る。
  通常の高さ（100〜170、8段階）を並べ、最初の3本と最後の1本を除く位置から num_edits 本を選び、
  直前との差が 80px 以上になる高さ（50〜250、10px刻み）に変える。
- random（条件E用、旧称B'）：候補を作った順に、通過可能性の確認を通ったものを採用する。
- teacher（条件D用、作問AI）：候補を作問AIの予測で並べ、難しい（予測される通過本数が少ない）ものから採用する。
  偏りを防ぐため、最も起きやすい失敗の型ごとに最低限の割合（min_share）を確保する。
- どちらも、禁止集合（P・M・T・プールなど既存のコース）と、すでに採用したコースと同じ並びは使わない。
- 通過可能性：Cの verify_course_with_margin（隙間90pxで成功操作を探し、100pxの実環境で再生して成功）。
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from flappy_exp.courses import EDIT_HEIGHTS, NORMAL_HEIGHTS, DEFAULT_STEEP_THRESHOLD
from flappy_exp.passability import verify_course_with_margin

from flappy_extra.encounters import FAILURE_TYPES
from flappy_extra.model import FailureModel


def sample_edited_heights(
    rng: np.random.Generator, length: int = 20, num_edits: int = 3, steep: int = DEFAULT_STEEP_THRESHOLD
) -> Tuple[Tuple[int, ...], List[int]]:
    """本実験の編集規則で、検証なしの候補を 1 本作る。返り値は（高さの列, 編集した土管ID）。"""
    editable = list(range(3, length - 1))
    if not 0 <= num_edits <= len(editable):
        raise ValueError(f"length={length} では編集できる位置が {len(editable)} 本です（num_edits={num_edits}）")
    h = [int(x) for x in rng.choice(NORMAL_HEIGHTS, size=length)]
    ids = sorted(int(i) for i in rng.choice(editable, size=num_edits, replace=False))
    for pid in ids:
        cand = [x for x in EDIT_HEIGHTS if abs(x - h[pid - 1]) >= steep]
        h[pid] = int(rng.choice(cand))
    return tuple(h), ids


def load_forbidden(paths: Iterable[str]) -> Set[Tuple[int, ...]]:
    """既存のコース（JSONL：1行1コース、または評価セットJSON）の高さの列を集める。重複を避けるためだけに使う。"""
    out: Set[Tuple[int, ...]] = set()
    for p in paths:
        p = Path(p)
        text = p.read_text()
        if p.suffix == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    out.add(tuple(int(x) for x in json.loads(line)["heights"]))
        else:
            for c in json.loads(text)["courses"]:
                out.add(tuple(int(x) for x in c["heights"]))
    return out


def _verify(heights: Tuple[int, ...]) -> Dict:
    ok, res, _ = verify_course_with_margin(list(heights), narrow_gap=90, normal_gap=100)
    return {"ok": bool(ok), "steps_to_goal": res.steps_to_goal, "actions": list(res.actions) if ok else None,
            "reason": "" if ok else res.reason}


def _verify_in_order(cands: Sequence[Dict], count: int, workers: int, stats: Dict) -> List[Dict]:
    """候補を並び順に確認し、通ったものを count 本まで採用する（並列でも結果は並び順で決まる）。"""
    accepted: List[Dict] = []
    chunk = max(workers * 4, 1)
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        for i in range(0, len(cands), chunk):
            batch = cands[i:i + chunk]
            heights = [c["heights"] for c in batch]
            results = list(pool.map(_verify, heights)) if pool else [_verify(h) for h in heights]
            for c, r in zip(batch, results):
                stats["verified"] += 1
                if not r["ok"]:
                    stats["rejected"] += 1
                    continue
                c.update(verified_actions=r["actions"], steps_to_goal=r["steps_to_goal"])
                accepted.append(c)
                if len(accepted) >= count:
                    return accepted
    finally:
        if pool:
            pool.shutdown()
    return accepted


def _candidates(rng, n, length, num_edits, forbidden: Set) -> Tuple[List[Dict], int]:
    seen: Set = set()
    out, dup = [], 0
    for _ in range(n):
        h, ids = sample_edited_heights(rng, length, num_edits)
        if h in forbidden or h in seen:
            dup += 1
            continue
        seen.add(h)
        out.append({"heights": h, "edited_pipe_ids": ids})
    return out, dup


def generate(
    mode: str,
    *,
    count: int,
    rng: np.random.Generator,
    model: Optional[FailureModel] = None,
    length: int = 20,
    num_edits: int = 3,
    candidates_per_course: int = 30,
    min_share: float = 0.1,
    forbidden: Optional[Set[Tuple[int, ...]]] = None,
    workers: int = 1,
    id_prefix: str = "X",
    verify: bool = True,
) -> Tuple[List[Dict], Dict]:
    """mode="random"（E）または "teacher"（D、作問AI）で、確認済みの新しいコースを count 本作る。

    verify=False は、作問AIの学習データを集めるために鳥を飛ばすだけのコースに使う（出題には使わない）。
    """
    if mode not in ("random", "teacher"):
        raise ValueError(f"mode は random か teacher です: {mode}")
    if mode == "teacher" and model is None:
        raise ValueError("teacher には作問AIのモデルが必要です")
    forbidden = forbidden or set()
    n_cand = count * candidates_per_course if mode == "teacher" else count * 3
    cands, dup = _candidates(rng, n_cand, length, num_edits, forbidden)
    stats = {"mode": mode, "requested": count, "candidates": len(cands), "duplicates_skipped": dup,
             "verified": 0, "rejected": 0}

    if model is not None:
        for c in cands:
            r = model.course_risk(c["heights"])
            c.update(predicted_difficulty=r["difficulty"], predicted_passed=r["expected_passed"],
                     predicted_fail=r["fail_prob"], dominant_type=r["dominant_type"],
                     expected_by_type=r["expected_by_type"])

    if mode == "teacher":
        order = _teacher_order(cands, count, min_share)
    else:
        order = cands
    if verify:
        accepted = _verify_in_order(order, count, workers, stats)
    else:
        accepted = [dict(c) for c in order[:count]]
    if len(accepted) < count:
        raise RuntimeError(f"{mode}: 確認済みのコースが {len(accepted)}/{count} 本しか作れませんでした: {stats}")

    for i, c in enumerate(accepted):
        c["course_id"] = f"{id_prefix}_{i:04d}"
        c["heights"] = list(c["heights"])
        c["source"] = mode
    stats["verify"] = verify
    stats["accept_rate"] = round(count / stats["verified"], 4) if stats["verified"] else None
    if model is not None:
        stats["mean_predicted_passed"] = float(np.mean([c["predicted_passed"] for c in accepted]))
        stats["mean_predicted_fail"] = float(np.mean([c["predicted_fail"] for c in accepted]))
        stats["dominant_type_counts"] = {t: sum(c["dominant_type"] == t for c in accepted) for t in FAILURE_TYPES}
    return accepted, stats


def _teacher_order(cands: List[Dict], count: int, min_share: float) -> List[Dict]:
    """予測の難しさ（difficulty）の高い順に並べるが、最も起きやすい型ごとに、その型の上位 min_share×count 本を先頭に置く。

    先頭の確保分が通過可能性の確認で落ちた場合、その型の不足は補わない（実際の内訳は stats に残る）。
    """
    by_score = sorted(cands, key=lambda c: -c["predicted_difficulty"])
    quota = int(np.ceil(min_share * count))
    first: List[Dict] = []
    for t in FAILURE_TYPES:
        first += [c for c in by_score if c["dominant_type"] == t][:quota]
    chosen = {id(c) for c in first}
    first.sort(key=lambda c: -c["predicted_difficulty"])
    return first + [c for c in by_score if id(c) not in chosen]
