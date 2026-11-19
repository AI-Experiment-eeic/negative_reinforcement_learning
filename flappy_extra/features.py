"""土管の配置の特徴量（段階③の入力）。

作問AIが変えられるのはコースの高さの列だけなので、特徴量も高さの列だけから作る。
土管 k について：
- d1 = h[k] − h[k−1]（直前との段差。下向きが正なので、正は「下り」、負は「上り」）
- d2 = h[k−1] − h[k−2]（その前の段差。段差が続くかを表す）
- 高さの帯（上寄り < 100、通常 100〜170、下寄り > 170）
最初の土管で前がないときは段差 0 とする。段差は 5 つの帯に分け、帯どうしの組み合わせも特徴にする
（「大きく上った直後に大きく下る」のような並びを表すため）。値はすべて 0/1。

版（version）：
- "v1"（条件D1）：上の 53 個。土管の位置は含まない。
- "v2"（条件D2）：v1 に、土管の位置の帯（コースの前半・中盤・後半＝長さの 1/3 ずつ）3 個と、
  「段差 × 位置」15 個を加えた 71 個。鳥が特定の位置で特定の段差に弱いことを学べるようにする。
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


POS_LABELS = ("early", "mid", "late")
VERSIONS = ("v1", "v2")


def pos_bin(k: int, length: int) -> int:
    """土管の位置の帯：前半（< L/3）、中盤（< 2L/3）、後半。"""
    return min(3 * k // length, 2)


def feature_names(version: str = "v1") -> List[str]:
    if version not in VERSIONS:
        raise ValueError(f"特徴量の版は {VERSIONS} のどれかです: {version!r}")
    names = [f"d1_{a}" for a in DIFF_LABELS] + [f"d2_{a}" for a in DIFF_LABELS] + [f"top_{a}" for a in TOP_LABELS]
    names += [f"d2_{a}*d1_{b}" for a in DIFF_LABELS for b in DIFF_LABELS]
    names += [f"d1_{a}*top_{b}" for a in DIFF_LABELS for b in TOP_LABELS]
    if version == "v2":
        names += [f"pos_{a}" for a in POS_LABELS]
        names += [f"d1_{a}*pos_{b}" for a in DIFF_LABELS for b in POS_LABELS]
    return names


N_FEATURES = len(feature_names("v1"))


def n_features(version: str = "v1") -> int:
    return len(feature_names(version))


def pipe_features(heights: Sequence[int], k: int, version: str = "v1") -> np.ndarray:
    h = [int(x) for x in heights]
    d1 = h[k] - h[k - 1] if k >= 1 else 0
    d2 = h[k - 1] - h[k - 2] if k >= 2 else 0
    b1, b2, bt = diff_bin(d1), diff_bin(d2), top_bin(h[k])
    x = np.zeros(n_features(version), dtype=np.float64)
    x[b1] = 1
    x[5 + b2] = 1
    x[10 + bt] = 1
    x[13 + b2 * 5 + b1] = 1
    x[38 + b1 * 3 + bt] = 1
    if version == "v2":
        bp = pos_bin(k, len(h))
        x[53 + bp] = 1
        x[56 + b1 * 3 + bp] = 1
    return x


def course_features(heights: Sequence[int], version: str = "v1") -> np.ndarray:
    """コースの全土管の特徴量（L × 特徴量の数）。"""
    return np.stack([pipe_features(heights, k, version) for k in range(len(heights))])
