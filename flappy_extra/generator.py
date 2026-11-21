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
                row = json.loads(line) if line.strip() else {}
                if "heights" in row:  # 高さの列のない行（候補の評価記録など）は読み飛ばす
                    out.add(tuple(int(x) for x in row["heights"]))
        else:
            for c in json.loads(text).get("courses", []):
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
    score: str = "passed",
    target: float = 0.3,
    progress: Optional[Dict] = None,
    mistakes: Optional[Sequence[Tuple[int, int]]] = None,
    scorer=None,
    soften: float = 0.0,
    seen_cells: Optional[Dict[Tuple[int, int], int]] = None,
    cell_probs: Optional[Dict[Tuple[int, int], float]] = None,
) -> Tuple[List[Dict], Dict]:
    """mode="random"（E）または "teacher"（D、作問AI）で、確認済みの新しいコースを count 本作る。

    verify=False は、作問AIの学習データを集めるために鳥を飛ばすだけのコースに使う（出題には使わない）。
    score は作問AIの難しさの測り方：
    - "passed"（条件D1）：予測される通過本数が少ないほど難しい（model.course_risk）
    - "edit"（条件D2・D3）：難所ごとの「そこか直後で落ちる確率」の平均（model.edit_risk。位置で有利不利がない）
    - "target"（条件D4）：難所ごとの落ちる確率が target（例 0.3）に近いほど良い（ちょうどよい難しさ）。
      簡単すぎる難所と難しすぎる難所を避ける。点数は −（|落ちる確率 − target| の平均）
    - "progress"（条件D5）：難所の形ごとの「前のラウンドからの失敗率の変化の大きさ」（学習の進み具合）の平均。
      progress（flappy_extra.progress.progress_table の表）が必要
    - "mistake"（条件D7）：作問AIの予測は使わない。鳥が実際に落ちた難所の形（直前の高さ, 難所の高さ）を
      mistakes から1つ選び、新しいコースのランダムな位置に埋め込む。残りの難所は編集の規則どおりランダム。
      落ちた形がまだない（mistakes が空）ときは、ランダムな候補を使う
    - "potential"（条件D12）：作問AIの予測は使わない。候補を今の鳥で1回飛ばし、学びしろ
      （正の GAE の平均、flappy_extra.potential）が大きい順に採用する。scorer（高さ→点数の dict）が必要
    """
    if score not in ("passed", "edit", "target", "progress", "mistake", "potential", "novelty", "deficit", "uncertainty", "near_miss"):
        raise ValueError(f"score は passed・edit・target・progress・mistake・potential・novelty・deficit・uncertainty・near_miss のどれかです: {score}")
    if score in ("novelty", "deficit") and mode == "teacher" and seen_cells is None:
        raise ValueError(f"score={score} にはこれまでに練習した難所の形の数（seen_cells）が必要です")
    if score == "deficit" and mode == "teacher" and cell_probs is None:
        raise ValueError("score=deficit には E の作り方での難所の形の割合（cell_probs）が必要です")
    if score in ("potential", "uncertainty", "near_miss") and mode == "teacher" and scorer is None:
        raise ValueError("score=potential には鳥で飛ばす scorer が必要です")
    if score == "progress" and mode == "teacher" and progress is None:
        raise ValueError("score=progress には学習の進み具合の表が必要です")
    if mode not in ("random", "teacher"):
        raise ValueError(f"mode は random か teacher です: {mode}")
    if mode == "teacher" and model is None and score not in ("potential", "novelty", "deficit", "uncertainty", "near_miss"):
        raise ValueError("teacher には作問AIのモデルが必要です")
    forbidden = forbidden or set()
    n_cand = count * candidates_per_course if mode == "teacher" else count * 3
    if mode == "teacher" and score == "mistake" and mistakes:
        cands, dup = _mistake_candidates(rng, count * 3, mistakes, length, num_edits, forbidden, soften=soften)
    else:
        cands, dup = _candidates(rng, n_cand, length, num_edits, forbidden)
    stats = {"mode": mode, "requested": count, "candidates": len(cands), "duplicates_skipped": dup,
             "verified": 0, "rejected": 0}

    if mode == "teacher" and score == "novelty":
        for c in cands:
            c["predicted_difficulty"] = novelty_score(c["heights"], c["edited_pipe_ids"], seen_cells)
    elif mode == "teacher" and score == "deficit":
        total = sum(seen_cells.values())
        for c in cands:
            c["predicted_difficulty"] = deficit_score(c["heights"], c["edited_pipe_ids"], seen_cells, cell_probs, total)
    elif mode == "teacher" and score in ("potential", "uncertainty", "near_miss"):
        for c in cands:
            r = scorer(c["heights"], c["edited_pipe_ids"]) if score != "potential" else scorer(c["heights"])
            c.update(predicted_difficulty=r[score], flown_passed=r["passed"])
        if score == "near_miss":
            # D21：通過できた難所がない候補（最初の難所で落ちた）は、点数の中央値として扱う（易しい側にも難しい側にも寄せない）
            vals = [c["predicted_difficulty"] for c in cands if c["predicted_difficulty"] is not None]
            med = float(np.median(vals)) if vals else 0.0
            for c in cands:
                if c["predicted_difficulty"] is None:
                    c["predicted_difficulty"] = med
    elif model is not None and score != "mistake":
        for c in cands:
            r = model.course_risk(c["heights"])
            c.update(predicted_difficulty=r["difficulty"], predicted_passed=r["expected_passed"],
                     predicted_fail=r["fail_prob"], dominant_type=r["dominant_type"],
                     expected_by_type=r["expected_by_type"])
            if score in ("edit", "target", "progress"):
                e = model.edit_risk(c["heights"], c["edited_pipe_ids"])
                c.update(predicted_difficulty=e["edit_difficulty"], dominant_type=e["dominant_type"],
                         expected_by_type=e["expected_by_type"], edit_risks=e["edit_risks"])
                if score == "target":
                    # 並べ替えに使う値（大きいほど優先）。ちょうどよい難しさに近いほど大きい
                    c["predicted_difficulty"] = -float(np.mean([abs(r - target) for r in e["edit_risks"]]))
                if score == "progress" and progress is not None:
                    from flappy_extra.progress import course_progress
                    c["predicted_difficulty"] = course_progress(progress, c["heights"], c["edited_pipe_ids"])

    if mode == "teacher" and score == "mistake":
        order = cands  # 落ちた形はすでに鳥の実際の失敗から選んでいるので、並べ替えない
    elif mode == "teacher" and score == "deficit":
        order = _deficit_order(cands, seen_cells, cell_probs)
    elif mode == "teacher" and score in ("potential", "novelty", "uncertainty", "near_miss"):
        order = sorted(cands, key=lambda c: -c["predicted_difficulty"])  # 学びしろの大きい順（同点は作った順）
    elif mode == "teacher":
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
    stats["score"] = score
    if score == "target":
        stats["target"] = target
        stats["mean_edit_risk"] = float(np.mean([r for c in accepted for r in c["edit_risks"]]))
    stats["accept_rate"] = round(count / stats["verified"], 4) if stats["verified"] else None
    if score == "mistake":
        stats["mistake_patterns_available"] = len(mistakes or [])
        stats["from_mistakes"] = sum("mistake_pattern" in c for c in accepted)
        stats["softened"] = sum(bool(c.get("softened")) for c in accepted)
    if score in ("novelty", "deficit") and mode == "teacher":
        stats["mean_novelty_chosen"] = float(np.mean([c["predicted_difficulty"] for c in accepted]))
        stats["mean_novelty_candidates"] = float(np.mean([c["predicted_difficulty"] for c in cands]))
        stats["seen_cell_kinds"] = len(seen_cells)
    if score in ("potential", "uncertainty", "near_miss") and mode == "teacher":
        stats["mean_potential_chosen"] = float(np.mean([c["predicted_difficulty"] for c in accepted]))
        stats["mean_potential_candidates"] = float(np.mean([c["predicted_difficulty"] for c in cands]))
        stats["mean_flown_passed_chosen"] = float(np.mean([c["flown_passed"] for c in accepted]))
        stats["mean_flown_passed_candidates"] = float(np.mean([c["flown_passed"] for c in cands]))
    if model is not None and score not in ("mistake", "potential", "novelty", "deficit", "uncertainty", "near_miss"):
        stats["mean_predicted_passed"] = float(np.mean([c["predicted_passed"] for c in accepted]))
        stats["mean_predicted_fail"] = float(np.mean([c["predicted_fail"] for c in accepted]))
        stats["dominant_type_counts"] = {t: sum(c["dominant_type"] == t for c in accepted) for t in FAILURE_TYPES}
    return accepted, stats


def edit_cells(heights: Sequence[int], edited_pipe_ids: Sequence[int]) -> List[Tuple[int, int]]:
    """難所の形（直前の高さ, 難所の高さ）の一覧。"""
    return [(int(heights[i - 1]), int(heights[i])) for i in edited_pipe_ids]


def novelty_score(heights, edited_pipe_ids, seen_cells: Dict[Tuple[int, int], int]) -> float:
    """条件D17：これまでに練習した回数が少ない難所の形ほど大きい点数（1/√(1+回数) の平均）。"""
    cells = edit_cells(heights, edited_pipe_ids)
    return float(np.mean([1.0 / np.sqrt(1.0 + seen_cells.get(c, 0)) for c in cells])) if cells else 0.0


def cell_distribution(rng: np.random.Generator, n: int, length: int = 20, num_edits: int = 3) -> Dict[Tuple[int, int], float]:
    """条件D18：E と同じ作り方のコースを n 本作り（確認なし）、難所の形（直前, 難所）ごとの割合を数える。"""
    cands, _ = _candidates(rng, n, length, num_edits, set())
    counts: Dict[Tuple[int, int], int] = {}
    for c in cands:
        for cell in edit_cells(c["heights"], c["edited_pipe_ids"]):
            counts[cell] = counts.get(cell, 0) + 1
    tot = sum(counts.values())
    return {k: v / tot for k, v in counts.items()}


def tilt_cell_probs(base: Dict[Tuple[int, int], float], fail_counts: Dict, alpha: float) -> Tuple[Dict, Dict]:
    """条件D22：E の割合 base を、難所の形の落ちやすさで傾ける。

    fail_counts は flappy_extra.progress.edit_cell_counts の結果（区分したセル →（失敗, 出会い））。
    形ごとの重みは 1 + alpha × (落ちる割合 / 全体の落ちる割合 − 1)（下限 0.1）。割合は (失敗+1)/(出会い+2) でならす。
    """
    from flappy_extra.progress import cell_of, smoothed_rate
    tf = sum(v[0] for v in fail_counts.values())
    tn = sum(v[1] for v in fail_counts.values())
    overall = (tf + 1.0) / (tn + 2.0)
    out = {}
    for (pre, hard), p in base.items():
        f, n = fail_counts.get(cell_of([pre, hard], 1), (0, 0))
        w = max(0.1, 1.0 + alpha * (smoothed_rate(f, n) / overall - 1.0))
        out[(pre, hard)] = p * w
    z = sum(out.values())
    out = {k: v / z for k, v in out.items()}
    big_down = lambda d: sum(v for (a, b), v in d.items() if b - a >= DEFAULT_STEEP_THRESHOLD)
    return out, {"overall_fail": round(overall, 4), "big_down_base": round(big_down(base), 4),
                 "big_down_tilted": round(big_down(out), 4)}


def deficit_score(heights, edited_pipe_ids, seen_cells: Dict[Tuple[int, int], int],
                  cell_probs: Dict[Tuple[int, int], float], total: int) -> float:
    """条件D18：E の作り方での割合から見て、まだ足りない回数（期待回数 − 実際の回数）の平均。

    難所の形の割合を E と同じに保ったまま、出題の偏り（偶然の多い・少ない）だけをならす。
    """
    cells = edit_cells(heights, edited_pipe_ids)
    n = total + len(cells)
    return float(np.mean([cell_probs.get(c, 0.0) * n - seen_cells.get(c, 0) for c in cells])) if cells else 0.0


def _deficit_order(cands: List[Dict], seen_cells, cell_probs) -> List[Dict]:
    """条件D18：1本選ぶごとに回数を足しながら、足りない回数の平均が最も大きい候補を順に選ぶ（同じ回の中でも偏らない）。"""
    counts = dict(seen_cells)
    total = sum(counts.values())
    rest, order = list(cands), []
    while rest:
        best = max(range(len(rest)), key=lambda i: (deficit_score(rest[i]["heights"], rest[i]["edited_pipe_ids"],
                                                                  counts, cell_probs, total), -i))
        c = rest.pop(best)
        c["predicted_difficulty"] = deficit_score(c["heights"], c["edited_pipe_ids"], counts, cell_probs, total)
        order.append(c)
        for cell in edit_cells(c["heights"], c["edited_pipe_ids"]):
            counts[cell] = counts.get(cell, 0) + 1
            total += 1
    return order


def soften_height(pre: int, hard: int, step: int = 20, steep: int = DEFAULT_STEEP_THRESHOLD) -> int:
    """条件D15：難所の高さを直前の高さへ step px 近づけた、少し易しい形にする。段差は編集の規則（steep 以上）を保つ。"""
    d = hard - pre
    if abs(d) <= steep:
        return hard
    new_abs = max(abs(d) - step, steep)
    return int(pre + (new_abs if d > 0 else -new_abs))


def _mistake_candidates(rng, n, mistakes, length, num_edits, forbidden: Set, soften: float = 0.0) -> Tuple[List[Dict], int]:
    """落ちた形（直前の高さ, 難所の高さ[, 直後の高さ]）を1つ、ランダムな位置 j に埋め込む（j−1 に直前、j に難所、j+1 に直後）。

    残りの num_edits−1 本の難所は、j−1・j・j+1 以外の編集できる位置に、編集の規則どおり置く。
    """
    editable = list(range(3, length - 1))
    seen: Set = set()
    out, dup = [], 0
    for _ in range(n):
        pat = tuple(mistakes[int(rng.integers(len(mistakes)))])
        pre, hard = pat[0], pat[1]
        softened = bool(soften > 0 and rng.random() < soften)
        if softened:  # 条件D15：落ちた形の少し易しい版（段差を 20px 小さく、編集の規則は保つ）
            hard = soften_height(pre, hard)
        h = [int(x) for x in rng.choice(NORMAL_HEIGHTS, size=length)]
        j = int(rng.choice(editable))
        h[j - 1], h[j] = pre, hard
        if len(pat) == 3:  # 条件D9：直後の高さも埋め込む
            h[j + 1] = pat[2]
        rest = [p for p in editable if p not in (j - 1, j, j + 1)]
        others = sorted(int(i) for i in rng.choice(rest, size=num_edits - 1, replace=False))
        for pid in others:
            cand = [x for x in EDIT_HEIGHTS if abs(x - h[pid - 1]) >= DEFAULT_STEEP_THRESHOLD]
            h[pid] = int(rng.choice(cand))
        t = tuple(h)
        if t in forbidden or t in seen:
            dup += 1
            continue
        seen.add(t)
        out.append({"heights": t, "edited_pipe_ids": sorted(others + [j]), "mistake_pattern": list(pat),
                    "softened": softened})
    return out, dup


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


def generate_mixed(
    *,
    count: int,
    random_share: float,
    rng_teacher: np.random.Generator,
    rng_random: np.random.Generator,
    model: FailureModel,
    forbidden: Set[Tuple[int, ...]],
    id_prefix: str = "X",
    **kw,
) -> Tuple[List[Dict], Dict]:
    """条件D2：count 本のうち random_share の割合をランダム（Eと同じ作り方）、残りを作問AIで作り、交互に並べる。

    苦手な形ばかりに偏らないよう、得意な形も含むランダムなコースを一定数混ぜる。
    並べ方は決定論的で、どの位置でも作問AIとランダムの割合がほぼ random_share になる。
    """
    if not 0.0 <= random_share <= 1.0:
        raise ValueError("random_share は 0〜1 です")
    n_random = int(round(count * random_share))
    n_teacher = count - n_random
    teacher, tstats = (generate("teacher", count=n_teacher, rng=rng_teacher, model=model, forbidden=forbidden,
                                id_prefix=f"{id_prefix}T", **kw) if n_teacher else ([], {}))
    forb = set(forbidden) | {tuple(c["heights"]) for c in teacher}
    random_kw = {k: v for k, v in kw.items()
                 if k not in ("candidates_per_course", "min_share", "score", "target", "progress", "mistakes", "scorer", "soften", "seen_cells", "cell_probs")}
    randoms, rstats = (generate("random", count=n_random, rng=rng_random, model=model, forbidden=forb,
                                id_prefix=f"{id_prefix}R", **random_kw) if n_random else ([], {}))
    out, it, ir = [], iter(teacher), iter(randoms)
    for i in range(count):
        # i+1 本目までのランダムの数が floor((i+1)*share) になるように選ぶ（share=0.5 なら作問AI・ランダムの交互）
        want_random = int(np.floor((i + 1) * random_share + 1e-9)) - int(np.floor(i * random_share + 1e-9))
        src = ir if (want_random and n_random) else it
        c = next(src, None)
        if c is None:
            c = next(ir if src is it else it)
        out.append(c)
    return out, {"teacher": tstats, "random": rstats, "random_share": random_share,
                 "n_teacher": n_teacher, "n_random": n_random}
