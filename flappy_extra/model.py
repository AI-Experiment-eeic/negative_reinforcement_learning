"""作問AIの頭脳：土管の配置から「通過」と各失敗の型の確率を予測する（段階③）。

多クラスのロジスティック回帰（L2 正則化、全データの勾配降下）。軽くて、どの配置を苦手と判断したかを
重みで読める。外部ライブラリは numpy だけ。

コースの難しさ：鳥は最初の失敗で止まるので、土管 k で初めて型 t の失敗が起きる確率は
  P(k, t) = Π_{j<k} p_pass(j) × p_t(k)
とし、型 t の失敗の起きやすさ E_t = Σ_k P(k, t)、失敗する確率 = 1 − Π_k p_pass(k) = Σ_t E_t とする。
予測される通過本数 = Σ_k Π_{j≤k} p_pass(j)。難しさ difficulty = 1 − 予測通過本数 / L とし、作問AIはこれで並べる
（失敗する確率は弱い鳥ではどのコースも 1 に張り付くが、通過本数は張り付かない）。
（土管ごとの結果を独立とみなす近似。この近似の限界は記録に書く。）

条件D2の難しさ（edit_risk）：D1 の difficulty は「早く落ちるほど難しい」ので、難所をコースの最初に詰めるほど
有利になっていた（本番の5羽で、D1 の最初の難所は平均 3〜4 本目、E は 6 本目）。D2 では、位置で有利不利が
出ないよう、難所（編集した土管）ごとに「そこか直後の土管で落ちる確率」
  r(k) = 1 − p_pass(k) × p_pass(k+1)
を求め、難所について平均したものを難しさとする。位置は、特徴量 v2 の位置の帯を通してだけ効く
（鳥が本当にその位置で弱いときだけ、その位置が選ばれる）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from flappy_extra.encounters import OUTCOMES, Encounter
from flappy_extra.features import course_features, feature_names, n_features, pipe_features


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class FailureModel:
    classes: List[str] = field(default_factory=lambda: list(OUTCOMES))
    W: np.ndarray = None  # (N_FEATURES, C)
    b: np.ndarray = None  # (C,)
    l2: float = 1e-3
    fit_info: Dict = field(default_factory=dict)
    feature_version: str = "v1"

    # ------------------------------------------------------------ 学習
    def fit(self, X: np.ndarray, y: np.ndarray, *, iters: int = 3000, lr: float = 0.5) -> "FailureModel":
        n, d = X.shape
        c = len(self.classes)
        Y = np.zeros((n, c))
        Y[np.arange(n), y] = 1
        W = np.zeros((d, c))
        # 切片は出現率から始める（出現しない型は小さな確率）
        freq = (Y.sum(axis=0) + 0.5) / (n + 0.5 * c)
        b = np.log(freq)
        for _ in range(iters):
            P = _softmax(X @ W + b)
            G = (P - Y) / n
            W -= lr * (X.T @ G + self.l2 * W)
            b -= lr * G.sum(axis=0)
        self.W, self.b = W, b
        self.fit_info = {"n": int(n), "iters": iters, "lr": lr, "l2": self.l2,
                         "class_counts": {k: int(v) for k, v in zip(self.classes, Y.sum(axis=0))},
                         "train_log_loss": log_loss(self.predict_proba(X), y)}
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(X @ self.W + self.b)

    # ------------------------------------------------------------ コースの難しさ
    def course_risk(self, heights: Sequence[int]) -> Dict:
        """コースの失敗確率と、型ごとの失敗の起きやすさ、最も起きやすい型を返す。"""
        P = self.predict_proba(course_features(heights, self.feature_version))
        p_pass = P[:, 0]
        alive = np.concatenate([[1.0], np.cumprod(p_pass)[:-1]])
        first_fail = alive[:, None] * P[:, 1:]  # (L, 型)
        by_type = first_fail.sum(axis=0)
        expected_passed = float(np.cumprod(p_pass).sum())
        return {
            "fail_prob": float(1.0 - np.prod(p_pass)),
            "expected_passed": expected_passed,
            "difficulty": 1.0 - expected_passed / len(heights),
            "expected_by_type": {t: float(v) for t, v in zip(self.classes[1:], by_type)},
            "dominant_type": self.classes[1 + int(np.argmax(by_type))],
            "pipe_fail_prob": [float(1 - p) for p in p_pass],
        }

    def edit_risk(self, heights: Sequence[int], edited_pipe_ids: Sequence[int]) -> Dict:
        """条件D2の難しさ：難所ごとの「そこか直後で落ちる確率」の平均と、型ごとの内訳。"""
        P = self.predict_proba(course_features(heights, self.feature_version))
        L = len(heights)
        risks, by_type = [], np.zeros(len(self.classes) - 1)
        for k in edited_pipe_ids:
            nxt = P[k + 1] if k + 1 < L else None
            p_next_pass = nxt[0] if nxt is not None else 1.0
            risks.append(1.0 - P[k, 0] * p_next_pass)
            by_type += P[k, 1:] + (P[k, 0] * nxt[1:] if nxt is not None else 0.0)
        by_type /= max(len(edited_pipe_ids), 1)
        return {
            "edit_difficulty": float(np.mean(risks)) if risks else 0.0,
            "edit_risks": [float(r) for r in risks],
            "expected_by_type": {t: float(v) for t, v in zip(self.classes[1:], by_type)},
            "dominant_type": self.classes[1 + int(np.argmax(by_type))],
        }

    # ------------------------------------------------------------ 保存
    def to_dict(self) -> Dict:
        return {"classes": self.classes, "feature_version": self.feature_version,
                "feature_names": feature_names(self.feature_version), "l2": self.l2,
                "W": self.W.tolist(), "b": self.b.tolist(), "fit_info": self.fit_info}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path) -> "FailureModel":
        d = json.loads(Path(path).read_text())
        version = d.get("feature_version", "v1")
        if d["feature_names"] != feature_names(version):
            raise ValueError("特徴量の定義が保存時と違います")
        return cls(classes=d["classes"], W=np.array(d["W"]), b=np.array(d["b"]), l2=d["l2"], fit_info=d["fit_info"],
                   feature_version=version)

    def top_weights(self, k: int = 8) -> Dict[str, List]:
        """型ごとに、その型の確率を最も上げる特徴（通過に対する重みの差）を返す（説明用）。"""
        names = feature_names(self.feature_version)
        out = {}
        for ci, cname in enumerate(self.classes[1:], start=1):
            diff = self.W[:, ci] - self.W[:, 0]
            idx = np.argsort(-diff)[:k]
            out[cname] = [[names[i], round(float(diff[i]), 3)] for i in idx]
        return out


# ---------------------------------------------------------------- データと指標
def encounters_to_xy(encounters: Sequence[Encounter], heights_by_course: Dict[str, Sequence[int]],
                     version: str = "v1"):
    """遭遇の列を (X, y) にする。結果が "other" の遭遇は除く（除いた数も返す）。"""
    idx = {c: i for i, c in enumerate(OUTCOMES)}
    X, y, dropped = [], [], 0
    for e in encounters:
        if e.outcome not in idx:
            dropped += 1
            continue
        X.append(pipe_features(heights_by_course[e.course_id], e.pipe_id, version))
        y.append(idx[e.outcome])
    X = np.array(X) if X else np.zeros((0, n_features(version)))
    return X, np.array(y, dtype=int), dropped


def log_loss(P: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """失敗（labels=1）を高い scores で見分けられるか（0.5 が当てずっぽう、1 が完全）。同点は平均順位。"""
    labels = np.asarray(labels).astype(bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = np.asarray(scores)[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate_model(model: FailureModel, X: np.ndarray, y: np.ndarray, base_counts: Dict[str, int]) -> Dict:
    """保留データでの予測の良さ。出現率だけの予測（何も学ばない場合）と比べる。"""
    P = model.predict_proba(X)
    total = sum(base_counts.values())
    base = np.array([(base_counts.get(c, 0) + 0.5) / (total + 0.5 * len(model.classes)) for c in model.classes])
    Pb = np.tile(base, (len(y), 1))
    fail = (y != 0).astype(int)
    return {
        "n": int(len(y)),
        "n_fail": int(fail.sum()),
        "log_loss": log_loss(P, y),
        "log_loss_baseline": log_loss(Pb, y),
        "auc_fail_vs_pass": auc(1 - P[:, 0], fail),
        "type_accuracy_on_failures": float(np.mean(np.argmax(P[fail == 1, 1:], axis=1) + 1 == y[fail == 1]))
        if fail.sum() else float("nan"),
    }
