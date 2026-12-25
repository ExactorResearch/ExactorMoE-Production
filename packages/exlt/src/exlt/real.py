"""Real-Valued Certainty Islands (RealEXLT) for continuous/mixed tabular data (x in R^d).

100% pure-NumPy, zero extra dependencies, and 100% White-Box:
  1. Supervised Thermometer Cuts: extracts informative per-feature thresholds (x_j >= theta)
     via fast 1D variance-reduction / Gini splitting, plus standardized signed log1p(x_j).
  2. Residual Geometric Box Islands: mines compact 2-to-3 condition axis-aligned
     hyper-rectangles on stage-1 residuals (e.g. `amount > 6750 & duration <= 37.5`).
  3. Lipschitz-Calibrated L2 Logistic Layer: combines cuts + islands into calibrated
     probabilities with explicit 3-zone partitioning (Certainty Islands vs. Ocean) and
     per-sample white-box `.explain(x)` reason codes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .core import fit_logistic


def _best_1d_split(x: np.ndarray, r: np.ndarray, min_leaf: int) -> tuple[float | None, float]:
    """Find best 1D threshold x >= thr maximizing weighted squared residual reduction."""
    n = len(x)
    if n < 2 * min_leaf:
        return None, 0.0

    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    rs = r[order]

    # Candidate split indices where value strictly changes
    diff = np.flatnonzero(xs[1:] > xs[:-1] + 1e-12)
    if len(diff) == 0:
        return None, 0.0

    valid = diff[(diff + 1 >= min_leaf) & (n - (diff + 1) >= min_leaf)]
    if len(valid) == 0:
        return None, 0.0

    csum = np.cumsum(rs, dtype=np.float64)
    tot = float(csum[-1])
    left_n = (valid + 1).astype(np.float64)
    right_n = float(n) - left_n
    left_s = csum[valid]
    right_s = tot - left_s

    # Gain = (left_s^2 / left_n + right_s^2 / right_n) - tot^2 / n
    score = (left_s * left_s) / left_n + (right_s * right_s) / right_n - (tot * tot) / n
    best_i = int(np.argmax(score))
    best_gain = float(score[best_i])
    idx = int(valid[best_i])
    thr = 0.5 * float(xs[idx] + xs[idx + 1])
    return thr, best_gain


def _extract_1d_thresholds(x: np.ndarray, y: np.ndarray, max_splits: int, min_leaf: int) -> list[float]:
    """Recursively find up to `max_splits` informative thresholds on a 1D feature."""
    r = y.astype(np.float64)
    thresholds: list[float] = []

    def recurse(mask: np.ndarray, depth: int) -> None:
        if len(thresholds) >= max_splits or depth >= 3:
            return
        xm = x[mask]
        ym = r[mask]
        if len(xm) < 2 * min_leaf or float(ym.std()) < 1e-6:
            return
        thr, gain = _best_1d_split(xm, ym, min_leaf)
        if thr is None or gain <= 1e-6:
            return
        thresholds.append(thr)
        left = mask & (x < thr)
        right = mask & (x >= thr)
        recurse(left, depth + 1)
        recurse(right, depth + 1)

    recurse(np.ones(len(x), dtype=bool), 0)
    return sorted(set(round(t, 8) for t in thresholds))[:max_splits]


@dataclass
class BoxIsland:
    """One white-box axis-aligned hyper-rectangle condition: AND of (feat, op, thr)."""

    conditions: list[tuple[int, str, float]]  # op in ("<=", ">")
    weight: float = 0.0

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        m = np.ones(len(X), dtype=bool)
        for feat, op, thr in self.conditions:
            if op == "<=":
                m &= (X[:, feat] <= thr)
            else:
                m &= (X[:, feat] > thr)
        return m.astype(np.float32)

    def format(self, feature_names: Sequence[str] | None = None) -> str:
        parts = []
        for feat, op, thr in self.conditions:
            name = feature_names[feat] if feature_names is not None else f"x{feat}"
            parts.append(f"{name} {op} {thr:.4g}")
        return " AND ".join(parts)

    def to_dict(self) -> dict:
        return {"conditions": [[int(f), op, float(t)] for f, op, t in self.conditions], "weight": float(self.weight)}

    @classmethod
    def from_dict(cls, d: dict) -> "BoxIsland":
        return cls(conditions=[(int(f), str(op), float(t)) for f, op, t in d["conditions"]], weight=float(d["weight"]))


def _mine_box_islands(
    X: np.ndarray,
    y: np.ndarray,
    p_stage1: np.ndarray,
    n_trees: int = 8,
    max_depth: int = 3,
    min_leaf: int = 15,
    top_k_islands: int = 32,
) -> list[BoxIsland]:
    """Pure-NumPy residual hyper-rectangle miner (extracts top-K pure 2-3 condition boxes)."""
    n, d = X.shape
    cur_pred = p_stage1.astype(np.float64).copy()
    resid = y.astype(np.float64) - cur_pred
    raw_candidates: list[tuple[float, list[tuple[int, str, float]], str]] = []

    # Pre-select top active/informative columns if d is very large to keep mining fast
    if d > 48:
        corr = np.abs((X - X.mean(axis=0)).T @ resid) / max(n, 1)
        cand_feats = np.argsort(-corr)[:48].tolist()
    else:
        cand_feats = list(range(d))

    for _ti in range(n_trees):
        tree_preds = np.zeros(n, dtype=np.float64)

        def build(mask: np.ndarray, conds: list[tuple[int, str, float]], depth: int) -> None:
            sup = int(mask.sum())
            if sup == 0:
                return
            mean_r = float(resid[mask].mean())
            if depth >= max_depth or sup < 2 * min_leaf or float(resid[mask].std()) < 1e-6:
                tree_preds[mask] = mean_r
                if conds and sup >= min_leaf:
                    gain = abs(mean_r) * np.sqrt(sup)
                    rstr = " & ".join(f"x{f}{op}{t:.4g}" for f, op, t in conds)
                    raw_candidates.append((gain, conds, rstr))
                return

            xm = X[mask]
            rm = resid[mask]
            best_feat, best_thr, best_gain = -1, 0.0, 0.0
            for f in cand_feats:
                thr, g = _best_1d_split(xm[:, f], rm, min_leaf)
                if thr is not None and g > best_gain:
                    best_feat, best_thr, best_gain = f, thr, g

            if best_feat < 0 or best_gain <= 1e-6:
                tree_preds[mask] = mean_r
                if conds and sup >= min_leaf:
                    gain = abs(mean_r) * np.sqrt(sup)
                    rstr = " & ".join(f"x{f}{op}{t:.4g}" for f, op, t in conds)
                    raw_candidates.append((gain, conds, rstr))
                return

            left = mask & (X[:, best_feat] <= best_thr)
            right = mask & (X[:, best_feat] > best_thr)
            build(left, conds + [(best_feat, "<=", best_thr)], depth + 1)
            build(right, conds + [(best_feat, ">", best_thr)], depth + 1)

        build(np.ones(n, dtype=bool), [], 0)
        cur_pred = np.clip(cur_pred + 0.35 * tree_preds, 0.01, 0.99)
        resid = y.astype(np.float64) - cur_pred

    raw_candidates.sort(key=lambda t: -t[0])
    seen: set[str] = set()
    islands: list[BoxIsland] = []
    for _gain, conds, rstr in raw_candidates:
        if rstr in seen:
            continue
        seen.add(rstr)
        islands.append(BoxIsland(conditions=conds))
        if len(islands) >= top_k_islands:
            break
    return islands


@dataclass
class RealPredictionExplanation:
    """White-box explanation for one real-valued sample."""

    prob: float
    logit: float
    zone: str
    top_positive_reasons: list[tuple[str, float]]
    top_negative_reasons: list[tuple[str, float]]
    active_islands: list[tuple[str, float]]


class RealCertaintyPredictor:
    """White-box Certainty Islands predictor for real-valued / mixed tabular data (x in R^d)."""

    def __init__(
        self,
        n_features: int,
        feature_names: list[str] | None,
        cut_specs: list[tuple[int, str, float, float, float]],  # (feat_idx, kind, a, b, weight)
        islands: list[BoxIsland],
        bias: float,
        min_conf: float = 0.65,
        hot_conf: float = 0.85,
    ) -> None:
        self.n_features = n_features
        self.feature_names = feature_names or [f"x{i}" for i in range(n_features)]
        self.cut_specs = cut_specs
        self.islands = islands
        self.bias = float(bias)
        self.min_conf = float(min_conf)
        self.hot_conf = float(hot_conf)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        n = len(X)
        cols: list[np.ndarray] = []
        for f_idx, kind, a, b, _w in self.cut_specs:
            xj = X[:, f_idx]
            if kind == "gt":
                cols.append((xj > a).astype(np.float32)[:, None])
            elif kind == "ge":
                cols.append((xj >= a).astype(np.float32)[:, None])
            elif kind == "zlog":
                z = (np.sign(xj) * np.log1p(np.abs(xj)) - a) / max(b, 1e-4)
                cols.append(z.astype(np.float32)[:, None])
        for isl in self.islands:
            cols.append(isl.evaluate(X)[:, None])
        return np.hstack(cols) if cols else np.zeros((n, 0), dtype=np.float32)

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
        max_splits: int = 8,
        n_islands: int = 32,
        lam: float = 6.0,
        steps: int = 450,
        min_conf: float = 0.65,
        hot_conf: float = 0.85,
    ) -> "RealCertaintyPredictor":
        """Fit supervised thermometer cuts + residual geometric box islands + calibrated logistic."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        n, d = X.shape
        min_leaf = max(10, n // 80)

        # Stage 1: Supervised 1D thermometer cuts + standardized signed log1p
        cut_specs: list[tuple[int, str, float, float, float]] = []
        s1_cols: list[np.ndarray] = []
        for j in range(d):
            xj = X[:, j]
            uniq = np.unique(xj)
            if len(uniq) <= 2:
                u0 = float(uniq.min())
                cut_specs.append((j, "gt", u0, 0.0, 0.0))
                s1_cols.append((xj > u0).astype(np.float32)[:, None])
                continue

            thrs = _extract_1d_thresholds(xj, y, max_splits=max_splits, min_leaf=min_leaf)
            for t in thrs:
                cut_specs.append((j, "ge", t, 0.0, 0.0))
                s1_cols.append((xj >= t).astype(np.float32)[:, None])

            slog = np.sign(xj) * np.log1p(np.abs(xj))
            mu = float(slog.mean())
            sd = max(float(slog.std()), 1e-4)
            cut_specs.append((j, "zlog", mu, sd, 0.0))
            s1_cols.append(((slog - mu) / sd).astype(np.float32)[:, None])

        X_s1 = np.hstack(s1_cols) if s1_cols else np.zeros((n, 0), dtype=np.float32)
        W1, b1 = fit_logistic(X_s1, y[:, None], lam=lam, steps=steps)
        p_s1 = 1.0 / (1.0 + np.exp(-np.clip(float(b1[0]) + X_s1 @ W1[:, 0], -15.0, 15.0)))

        # Stage 2: Residual geometric hyper-rectangle islands
        if n_islands > 0:
            islands = _mine_box_islands(
                X, y, p_s1,
                n_trees=10,
                max_depth=3,
                min_leaf=max(15, n // 60),
                top_k_islands=n_islands,
            )
        else:
            islands = []

        if islands:
            X_isl = np.hstack([isl.evaluate(X)[:, None] for isl in islands])
            X_s2 = np.hstack([X_s1, X_isl])
        else:
            X_s2 = X_s1

        W2, b2 = fit_logistic(X_s2, y[:, None], lam=lam * 1.25, steps=steps + 50)
        w_flat = W2[:, 0]

        n_cuts = len(cut_specs)
        final_cuts = [
            (f, k, a, b, float(w_flat[idx]))
            for idx, (f, k, a, b, _) in enumerate(cut_specs)
        ]
        for idx, isl in enumerate(islands):
            isl.weight = float(w_flat[n_cuts + idx])

        return cls(
            n_features=d,
            feature_names=list(feature_names) if feature_names is not None else None,
            cut_specs=final_cuts,
            islands=islands,
            bias=float(b2[0]),
            min_conf=min_conf,
            hot_conf=hot_conf,
        )

    def _weights_vector(self) -> np.ndarray:
        return np.asarray(
            [c[4] for c in self.cut_specs] + [isl.weight for isl in self.islands],
            dtype=np.float32,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probabilities in [0, 1] for (N, d) real inputs."""
        Z = self._transform(X)
        W = self._weights_vector()
        logits = np.clip(self.bias + Z @ W, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_zones(
        self,
        X: np.ndarray,
        min_conf: float | None = None,
        hot_conf: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Partition samples into High-Certainty Pos/Neg, Certainty Islands, and Ocean."""
        mc = self.min_conf if min_conf is None else float(min_conf)
        hc = self.hot_conf if hot_conf is None else float(hot_conf)
        p = self.predict_proba(X)
        return {
            "probs": p,
            "high_certainty_pos": p >= hc,
            "high_certainty_neg": p <= (1.0 - hc),
            "certainty_pos": (p >= mc) & (p < hc),
            "certainty_neg": (p <= (1.0 - mc)) & (p > (1.0 - hc)),
            "ocean": (p > (1.0 - mc)) & (p < mc),
            "fast_path": (p >= hc) | (p <= (1.0 - hc)),
        }

    def explain(self, x: np.ndarray, top_k: int = 5) -> RealPredictionExplanation:
        """Return white-box human-readable explanation for a single real-valued sample."""
        row = np.asarray(x, dtype=np.float32).ravel()
        if len(row) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(row)}")

        z = self._transform(row[None, :])[0]
        w = self._weights_vector()
        logit = float(np.clip(self.bias + float(np.dot(z, w)), -15.0, 15.0))
        prob = 1.0 / (1.0 + np.exp(-logit))

        if prob >= self.hot_conf:
            zone = "HIGH_CERTAINTY_POS"
        elif prob <= (1.0 - self.hot_conf):
            zone = "HIGH_CERTAINTY_NEG"
        elif prob >= self.min_conf:
            zone = "CERTAINTY_ISLAND_POS"
        elif prob <= (1.0 - self.min_conf):
            zone = "CERTAINTY_ISLAND_NEG"
        else:
            zone = "OCEAN_OF_UNCERTAINTY"

        pos_reasons: list[tuple[str, float]] = []
        neg_reasons: list[tuple[str, float]] = []
        active_islands: list[tuple[str, float]] = []

        n_cuts = len(self.cut_specs)
        for idx, (f_idx, kind, a, _b, _wt) in enumerate(self.cut_specs):
            contrib = float(z[idx] * w[idx])
            if abs(contrib) < 1e-4:
                continue
            fname = self.feature_names[f_idx]
            if kind == "gt":
                label = f"{fname} > {a:.4g} (val={row[f_idx]:.4g})"
            elif kind == "ge":
                label = f"{fname} >= {a:.4g} (val={row[f_idx]:.4g})"
            else:
                label = f"zlog({fname}={row[f_idx]:.4g})"
            if contrib > 0:
                pos_reasons.append((label, round(contrib, 4)))
            else:
                neg_reasons.append((label, round(contrib, 4)))

        for j, isl in enumerate(self.islands):
            idx = n_cuts + j
            contrib = float(z[idx] * w[idx])
            if z[idx] > 0.5 and abs(contrib) >= 1e-4:
                rlabel = f"ISLAND[{isl.format(self.feature_names)}]"
                active_islands.append((rlabel, round(contrib, 4)))
                if contrib > 0:
                    pos_reasons.append((rlabel, round(contrib, 4)))
                else:
                    neg_reasons.append((rlabel, round(contrib, 4)))

        pos_reasons.sort(key=lambda t: -t[1])
        neg_reasons.sort(key=lambda t: t[1])
        active_islands.sort(key=lambda t: -abs(t[1]))

        return RealPredictionExplanation(
            prob=round(prob, 5),
            logit=round(logit, 4),
            zone=zone,
            top_positive_reasons=pos_reasons[:top_k],
            top_negative_reasons=neg_reasons[:top_k],
            active_islands=active_islands,
        )

    def to_dict(self) -> dict:
        return {
            "format": "RealEXLT-v1",
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "cut_specs": [[int(f), k, float(a), float(b), float(w)] for f, k, a, b, w in self.cut_specs],
            "islands": [isl.to_dict() for isl in self.islands],
            "bias": self.bias,
            "min_conf": self.min_conf,
            "hot_conf": self.hot_conf,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RealCertaintyPredictor":
        if data.get("format") != "RealEXLT-v1":
            raise ValueError(f"Unsupported RealEXLT format: {data.get('format')!r}")
        return cls(
            n_features=int(data["n_features"]),
            feature_names=list(data["feature_names"]),
            cut_specs=[(int(f), str(k), float(a), float(b), float(w)) for f, k, a, b, w in data["cut_specs"]],
            islands=[BoxIsland.from_dict(d) for d in data["islands"]],
            bias=float(data["bias"]),
            min_conf=float(data.get("min_conf", 0.65)),
            hot_conf=float(data.get("hot_conf", 0.85)),
        )

    def save(self, path: str | os.PathLike) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike) -> "RealCertaintyPredictor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
