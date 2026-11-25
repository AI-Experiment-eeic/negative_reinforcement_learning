"""学習の進み具合（learning progress）で出題を選ぶための集計（条件D5）。

難所の「形」を、直前との段差の帯（5つ）× 行き先の高さの帯（3つ）＝15 種類のセルに分ける。
ラウンドごとに、調べる飛行で、セルごとの「その難所か直後で落ちた割合」を数え、
前のラウンドとの差の大きさ（|今の失敗率 − 前の失敗率|）を学習の進み具合とする。
差が大きいセルは、鳥が今まさに上達している形か、忘れかけている形と考えて、多めに出題する。
失敗率は (失敗 + 1) / (出会い + 2) でならす（出会いが少ないセルで極端な値にならないように）。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional, Sequence, Tuple

from flappy_extra.features import diff_bin, top_bin

Cell = Tuple[int, int]
ALL_CELLS = [(d, t) for d in range(5) for t in range(3)]


def cell_of(heights: Sequence[int], k: int) -> Cell:
    d1 = int(heights[k]) - int(heights[k - 1]) if k >= 1 else 0
    return diff_bin(d1), top_bin(int(heights[k]))


def edit_cell_counts(courses, flights) -> Dict[Cell, Tuple[int, int]]:
    """難所（編集した土管）ごとに、そこまで来たか・そこか直後で落ちたかを数える。返り値はセル →（失敗, 出会い）。"""
    counts = defaultdict(lambda: [0, 0])
    for c, f in zip(courses, flights):
        fail_pipe = None
        for e in f.encounters:
            if e.outcome != "pass":
                fail_pipe = e.pipe_id
        reached = {e.pipe_id for e in f.encounters}
        for k in c["edited_pipe_ids"]:
            if k not in reached:
                continue
            cell = cell_of(c["heights"], k)
            counts[cell][1] += 1
            if fail_pipe is not None and fail_pipe in (k, k + 1):
                counts[cell][0] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def smoothed_rate(fails: int, n: int) -> float:
    return (fails + 1.0) / (n + 2.0)


def progress_table(prev: Optional[Dict[Cell, Tuple[int, int]]], cur: Dict[Cell, Tuple[int, int]]) -> Optional[Dict[Cell, float]]:
    """セルごとの学習の進み具合 |今の失敗率 − 前の失敗率|。前のラウンドがなければ None。"""
    if prev is None:
        return None
    return {cell: abs(smoothed_rate(*cur.get(cell, (0, 0))) - smoothed_rate(*prev.get(cell, (0, 0))))
            for cell in ALL_CELLS}


def course_progress(table: Dict[Cell, float], heights: Sequence[int], edited_pipe_ids: Sequence[int]) -> float:
    return float(sum(table[cell_of(heights, k)] for k in edited_pipe_ids) / max(len(edited_pipe_ids), 1))


def mistake_patterns(courses, flights, with_post: bool = False):
    """条件D7：鳥が実際に落ちた難所の形を集める。

    難所 k（編集した土管）か、その直後 k+1 で落ちた飛行について、（直前の高さ, 難所の高さ）を返す。
    直前の土管も難所（通常の高さでない）のときは、編集の規則のまま別の位置へ移せないので除く。
    with_post=True（条件D9）のときは、直後の高さも含めた（直前, 難所, 直後）を返す。直後が難所のときは除く。
    """
    from flappy_exp.courses import NORMAL_HEIGHTS
    normal = {int(x) for x in NORMAL_HEIGHTS}
    out = []
    for c, f in zip(courses, flights):
        fail_pipe = None
        for e in f.encounters:
            if e.outcome != "pass":
                fail_pipe = e.pipe_id
        if fail_pipe is None:
            continue
        h = c["heights"]
        for k in c["edited_pipe_ids"]:
            if fail_pipe in (k, k + 1) and int(h[k - 1]) in normal:
                if not with_post:
                    out.append((int(h[k - 1]), int(h[k])))
                elif k + 1 < len(h) and int(h[k + 1]) in normal:
                    out.append((int(h[k - 1]), int(h[k]), int(h[k + 1])))
                break
    return out
