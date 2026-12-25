"""Academic baselines (Top-Hot, Markov-1, 1L/2L/3L window ablation) for EXLT v2."""

from __future__ import annotations

import numpy as np

from .core import (
    CalibrationMetrics,
    ContinuousCertaintyPredictor,
    compute_calibration_metrics,
    to_multihot,
)


class StaticHotBaseline:
    """Marginal frequency baseline: always predicts empirical prior P(e in L+1)."""

    def __init__(self, prior: np.ndarray) -> None:
        self.prior = prior.astype(np.float32)

    @classmethod
    def fit(cls, Y_train: np.ndarray) -> "StaticHotBaseline":
        return cls(np.asarray(Y_train, dtype=np.float32).mean(axis=0))

    def predict_proba(self, n_samples: int) -> np.ndarray:
        return np.broadcast_to(self.prior[None, :], (n_samples, len(self.prior))).copy()


class Markov1Baseline:
    """First-order Markov transition baseline: max_{a active in L} P(e in L+1 | a in L)."""

    def __init__(self, cond: np.ndarray) -> None:
        self.cond = cond.astype(np.float32)

    @classmethod
    def fit(cls, X_cur_train: np.ndarray, Y_train: np.ndarray) -> "Markov1Baseline":
        X = np.asarray(X_cur_train, dtype=np.float32)
        Y = np.asarray(Y_train, dtype=np.float32)
        cnt = np.maximum(X.sum(axis=0, keepdims=True).T, 1.0)
        return cls((X.T @ Y) / cnt)

    def predict_proba_from_ids(self, ids_cur: np.ndarray) -> np.ndarray:
        n_exp = self.cond.shape[0]
        clipped = np.clip(np.asarray(ids_cur, dtype=np.int32), 0, n_exp - 1)
        return self.cond[clipped].max(axis=1)


def evaluate_baselines(
    ids_cur: np.ndarray,
    ids_next: np.ndarray,
    n_experts: int,
    ids_prev: np.ndarray | None = None,
    ids_prev2: np.ndarray | None = None,
    split_ratio: float = 0.8,
    min_conf: float = 0.65,
    hot_conf: float = 0.70,
    budget: int = 2,
    lam: float = 4.0,
    steps: int = 80,
) -> dict[str, CalibrationMetrics]:
    """Run chronological train/val comparison of Top-Hot, Markov-1, EXLT 1L, 2L, and 3L."""
    n = min(len(ids_cur), len(ids_next))
    if ids_prev is not None:
        n = min(n, len(ids_prev))
    if ids_prev2 is not None:
        n = min(n, len(ids_prev2))

    split = int(n * split_ratio)
    X_cur = to_multihot(ids_cur[:n], n_experts)
    Y = to_multihot(ids_next[:n], n_experts)
    Y_tr, Y_va = Y[:split], Y[split:]

    out: dict[str, CalibrationMetrics] = {}

    # 1. Static Top-Hot
    hot = StaticHotBaseline.fit(Y_tr)
    out["top_hot"] = compute_calibration_metrics(hot.predict_proba(len(Y_va)), Y_va, min_conf, hot_conf, budget)

    # 2. Markov-1 (L -> L+1)
    mk = Markov1Baseline.fit(X_cur[:split], Y_tr)
    p_mk = mk.predict_proba_from_ids(ids_cur[split:n])
    out["markov_1"] = compute_calibration_metrics(p_mk, Y_va, min_conf, hot_conf, budget)

    # 3. EXLT 1-Layer (L -> L+1)
    m1 = ContinuousCertaintyPredictor.fit(X_cur[:split], Y_tr, lam=lam, steps=steps, min_conf=min_conf, hot_conf=hot_conf)
    out["exlt_1l"] = m1.evaluate(X_cur[split:], Y_va, min_conf=min_conf, hot_conf=hot_conf, budget=budget)

    # 4. EXLT 2-Layer (L, L-1 -> L+1)
    if ids_prev is not None:
        X_2l = np.hstack([X_cur, to_multihot(ids_prev[:n], n_experts)])
        m2 = ContinuousCertaintyPredictor.fit(X_2l[:split], Y_tr, lam=lam, steps=steps, min_conf=min_conf, hot_conf=hot_conf)
        out["exlt_2l"] = m2.evaluate(X_2l[split:], Y_va, min_conf=min_conf, hot_conf=hot_conf, budget=budget)

    # 5. EXLT v2 3-Layer (L, L-1, L-2 -> L+1)
    if ids_prev is not None and ids_prev2 is not None:
        X_3l = np.hstack([X_cur, to_multihot(ids_prev[:n], n_experts), to_multihot(ids_prev2[:n], n_experts)])
        m3 = ContinuousCertaintyPredictor.fit(X_3l[:split], Y_tr, lam=lam, steps=steps, min_conf=min_conf, hot_conf=hot_conf)
        out["exlt_3l"] = m3.evaluate(X_3l[split:], Y_va, min_conf=min_conf, hot_conf=hot_conf, budget=budget)

    return out
