"""土管の配置の特徴量（段階③の入力）。

作問AIが変えられるのはコースの高さの列だけなので、特徴量も高さの列だけから作る。
土管 k について：
- d1 = h[k] − h[k−1]（直前との段差。下向きが正なので、正は「下り」、負は「上り」）
- d2 = h[k−1] − h[k−2]（その前の段差。段差が続くかを表す）
- 高さの帯（上寄り < 100、通常 100〜170、下寄り > 170）
最初の土管で前がないときは段差 0 とする。段差は 5 つの帯に分け、帯どうしの組み合わせも特徴にする
（「大きく上った直後に大きく下る」のような並びを表すため）。値はすべて 0/1。
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

DIFF_EDGES = (-80, -30, 30, 80)  # 帯：≤−80（大きな上り）, −79〜−31, −30〜29, 30〜79, ≥80（大きな下り）
DIFF_LABELS = ("up_big", "up", "flat", "down", "down_big")
TOP_LABELS = ("high", "normal", "low")


def diff_bin(d: int) -> int:
    if d <= -80:
        return 0
    if d < -30:
        return 1
    if d < 30:
        return 2
    if d < 80:
        return 3
    return 4


def top_bin(h: int) -> int:
    return 0 if h < 100 else (1 if h <= 170 else 2)


def feature_names() -> List[str]:
    names = [f"d1_{a}" for a in DIFF_LABELS] + [f"d2_{a}" for a in DIFF_LABELS] + [f"top_{a}" for a in TOP_LABELS]
    names += [f"d2_{a}*d1_{b}" for a in DIFF_LABELS for b in DIFF_LABELS]
    names += [f"d1_{a}*top_{b}" for a in DIFF_LABELS for b in TOP_LABELS]
    return names


N_FEATURES = len(feature_names())


def pipe_features(heights: Sequence[int], k: int) -> np.ndarray:
    h = [int(x) for x in heights]
    d1 = h[k] - h[k - 1] if k >= 1 else 0
    d2 = h[k - 1] - h[k - 2] if k >= 2 else 0
    b1, b2, bt = diff_bin(d1), diff_bin(d2), top_bin(h[k])
    x = np.zeros(N_FEATURES, dtype=np.float64)
    x[b1] = 1
    x[5 + b2] = 1
    x[10 + bt] = 1
    x[13 + b2 * 5 + b1] = 1
    x[38 + b1 * 3 + bt] = 1
    return x


def course_features(heights: Sequence[int]) -> np.ndarray:
    """コースの全土管の特徴量（L × N_FEATURES）。"""
    return np.stack([pipe_features(heights, k) for k in range(len(heights))])
