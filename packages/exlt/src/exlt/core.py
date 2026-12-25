"""Core EXLT v2 implementation: continuous certainty islands + int8 binary format.

EXLT v2 generalizes the "Islands of Certainty vs. Ocean of Uncertainty" principle
from discrete boolean cubes to continuous, calibrated half-spaces:

  - p >= min_conf (default 0.65): PCIe Certainty Island -> issue async DMA prefetch
  - p >= hot_conf (default 0.70): High-Certainty Island -> Hotness Guard allows evicting warm slots
  - p <  min_conf (default 0.65): Ocean of Uncertainty  -> early logit cutoff skips expf()
"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .native import eval_batch_native, eval_single_native, native_available

EXLT_MAGIC = b"EXLT"
EXLT_VERSION = 2
_HDR_FMT = "<4sIIIf"
_HDR_SIZE = struct.calcsize(_HDR_FMT)


def logit_threshold(prob: float) -> float:
    """Convert probability threshold p in (0, 1) to exact monotonic logit cutoff ln(p / (1 - p))."""
    if not (0.0 < prob < 1.0):
        raise ValueError(f"prob must be strictly inside (0, 1), got {prob}")
    return math.log(prob / (1.0 - prob))


def to_multihot(ids: np.ndarray, n_features: int) -> np.ndarray:
    """Convert (N, top_k) integer indices into (N, n_features) float32 multi-hot matrix."""
    ids = np.asarray(ids, dtype=np.int32)
    if ids.ndim == 1:
        ids = ids[None, :]
    n, k = ids.shape
    out = np.zeros((n, n_features), dtype=np.float32)
    rows = np.repeat(np.arange(n), k)
    cols = np.clip(ids.ravel(), 0, n_features - 1)
    out[rows, cols] = 1.0
    return out


def fit_logistic(
    X: np.ndarray,
    Y: np.ndarray,
    lam: float = 4.0,
    steps: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit vectorized multi-output L2 Logistic Regression via Nesterov accelerated GD."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Expected 2D X and Y, got X={X.shape}, Y={Y.shape}")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample count mismatch: X={X.shape[0]} vs Y={Y.shape[0]}")

    n, d = X.shape
    n_out = Y.shape[1]

    W = np.zeros((d, n_out), dtype=np.float32)
    p0 = np.clip(Y.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b = np.log(p0 / (1.0 - p0)).astype(np.float32)

    vW = np.zeros_like(W)
    vb = np.zeros_like(b)

    # Estimate spectral Lipschitz bound L = 0.25 * ||X||_2^2 / n + reg via 4 power iterations.
    # Prevents step-size oscillation on dense binary datasets while staying fast on sparse MoE traces.
    u = np.ones(d, dtype=np.float32) / math.sqrt(max(d, 1))
    lam_max = 1.0
    inv_n_f = 1.0 / max(n, 1)
    for _ in range(4):
        v = X @ u
        u_new = (X.T @ v) * inv_n_f
        norm_u = float(np.linalg.norm(u_new))
        if norm_u > 1e-8:
            lam_max = norm_u
            u = u_new / norm_u

    reg_f = float(lam / max(n, 64))
    l_lip = 0.25 * lam_max + reg_f + 1e-4
    lr = np.float32(min(1.0 / l_lip, 6.0 / math.sqrt(max(d / 128.0, 1.0))))
    mu = np.float32(0.85)
    inv_n = np.float32(inv_n_f)
    reg = np.float32(reg_f)

    for _ in range(steps):
        Wn = W + mu * vW
        bn = b + mu * vb
        logits = X @ Wn + bn
        np.clip(logits, -15.0, 15.0, out=logits)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = (probs - Y) * inv_n
        gW = X.T @ err + reg * Wn
        gb = err.sum(axis=0)
        vW = mu * vW - lr * gW
        vb = mu * vb - lr * gb
        W += vW
        b += vb

    return W, b


def pack_exlt(W: np.ndarray, b: np.ndarray, n_outputs: int | None = None) -> bytes:
    """Quantize float32 weights to symmetric int8 and serialize into EXLT v2 binary format."""
    W = np.asarray(W, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    n_inputs, n_out = W.shape
    if n_outputs is not None and n_outputs != n_out:
        raise ValueError(f"n_outputs={n_outputs} does not match W.shape[1]={n_out}")
    max_abs = float(np.max(np.abs(W)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0 / 127.0
    W_q = np.clip(np.rint(W / scale), -127, 127).astype(np.int8)
    hdr = struct.pack(_HDR_FMT, EXLT_MAGIC, EXLT_VERSION, n_out, n_inputs, scale)
    return hdr + b.tobytes() + W_q.tobytes()


@dataclass
class IslandPrediction:
    """Structured output of evaluating Continuous Certainty Islands on one routing step."""

    probs: np.ndarray
    candidates: list[tuple[int, float]]
    certainty_island_ids: list[int]
    high_certainty_ids: list[int]
    ocean_ids: list[int]
    n_ocean_skipped: int

    @property
    def ocean_skip_pct(self) -> float:
        total = int(self.probs.shape[0])
        return 100.0 * self.n_ocean_skipped / max(total, 1)


@dataclass
class CalibrationMetrics:
    """Accuracy, calibration, bandwidth-amplification, and ocean-rejection metrics."""

    min_conf: float
    hot_conf: float
    budget: int
    precision: float
    recall: float
    f1: float
    topb_precision: float
    topb_recall: float
    hot_precision: float
    hot_recall: float
    ocean_skip_pct: float
    brier_score: float
    ece: float
    io_amp: float


def compute_calibration_metrics(
    probs: np.ndarray,
    Y: np.ndarray,
    min_conf: float = 0.65,
    hot_conf: float = 0.70,
    budget: int = 2,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """Evaluate island precision/recall, Top-B hit quality, Hotness Guard precision, ECE & Brier."""
    probs = np.asarray(probs, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    tot_true = float(Y.sum())

    # PCIe Certainty Island (p >= min_conf)
    mask = probs >= min_conf
    hits = float(Y[mask].sum())
    issued = int(mask.sum())
    prec = 100.0 * hits / max(issued, 1)
    rec = 100.0 * hits / max(tot_true, 1.0)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)

    # High-Certainty Island / Hotness Guard (p >= hot_conf)
    hmask = probs >= hot_conf
    hhits = float(Y[hmask].sum())
    hiss = int(hmask.sum())
    hprec = 100.0 * hhits / max(hiss, 1)
    hrec = 100.0 * hhits / max(tot_true, 1.0)

    # Top-B bounded prefetch (matches GPU budget=2 window)
    n_tok, n_exp = probs.shape
    b_eff = min(max(budget, 1), n_exp)
    top_idx = np.argpartition(probs, -b_eff, axis=1)[:, -b_eff:]
    top_p = np.take_along_axis(probs, top_idx, axis=1)
    top_y = np.take_along_axis(Y, top_idx, axis=1)
    gate = top_p >= min_conf
    bhits = float(top_y[gate].sum())
    biss = int(gate.sum())
    bprec = 100.0 * bhits / max(biss, 1)
    brec = 100.0 * bhits / max(tot_true, 1.0)

    # IO amplification: total transferred (true + wasted) / true needed
    wasted_b = biss - bhits
    io_amp = (tot_true + wasted_b) / max(tot_true, 1.0)

    # Ocean of Uncertainty skip rate (p < min_conf)
    ocean_skip_pct = 100.0 * float((~mask).sum()) / max(probs.size, 1)

    # Calibration: Brier score & Expected Calibration Error (ECE)
    brier = float(np.mean((probs - Y) ** 2))
    flat_p = probs.ravel()
    flat_y = Y.ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_n = max(len(flat_p), 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (flat_p >= lo) & (flat_p <= hi if bi == n_bins - 1 else flat_p < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            avg_conf = float(flat_p[in_bin].mean())
            avg_acc = float(flat_y[in_bin].mean())
            ece += (cnt / total_n) * abs(avg_acc - avg_conf)

    return CalibrationMetrics(
        min_conf=min_conf,
        hot_conf=hot_conf,
        budget=budget,
        precision=round(prec, 2),
        recall=round(rec, 2),
        f1=round(f1, 2),
        topb_precision=round(bprec, 2),
        topb_recall=round(brec, 2),
        hot_precision=round(hprec, 2),
        hot_recall=round(hrec, 2),
        ocean_skip_pct=round(ocean_skip_pct, 2),
        brier_score=round(brier, 5),
        ece=round(ece, 5),
        io_amp=round(io_amp, 3),
    )


@dataclass
class ExltSidecar:
    """In-memory EXLT v2 int8 predictor matching llama.cpp's exactor-exdr.cpp wire format."""

    n_outputs: int
    n_inputs: int
    scale: float
    bias: np.ndarray       # float32 (n_outputs,)
    weights_q: np.ndarray  # int8 (n_inputs, n_outputs)
    version: int = EXLT_VERSION

    @classmethod
    def from_bytes(cls, data: bytes) -> "ExltSidecar":
        if len(data) < _HDR_SIZE:
            raise ValueError("Truncated EXLT header")
        magic, version, n_outputs, n_inputs, scale = struct.unpack_from(_HDR_FMT, data, 0)
        if magic != EXLT_MAGIC:
            raise ValueError(f"Invalid EXLT magic: {magic!r}")
        if version not in (1, 2):
            raise ValueError(f"Unsupported EXLT version: {version}")

        bias_bytes = 4 * n_outputs
        w_bytes = n_inputs * n_outputs
        expected = _HDR_SIZE + bias_bytes + w_bytes
        if len(data) < expected:
            raise ValueError(f"Truncated EXLT payload: got {len(data)}, expected {expected}")

        bias = np.frombuffer(data, dtype=np.float32, count=n_outputs, offset=_HDR_SIZE).copy()
        weights_q = (
            np.frombuffer(data, dtype=np.int8, count=w_bytes, offset=_HDR_SIZE + bias_bytes)
            .reshape(n_inputs, n_outputs)
            .copy()
        )
        return cls(
            n_outputs=n_outputs,
            n_inputs=n_inputs,
            scale=scale,
            bias=bias,
            weights_q=weights_q,
            version=version,
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ExltSidecar":
        return cls.from_bytes(Path(path).read_bytes())

    def to_bytes(self) -> bytes:
        hdr = struct.pack(_HDR_FMT, EXLT_MAGIC, self.version, self.n_outputs, self.n_inputs, self.scale)
        return hdr + self.bias.astype(np.float32).tobytes() + self.weights_q.astype(np.int8).tobytes()

    def save(self, path: str | os.PathLike) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())

    @property
    def n_history_layers(self) -> int:
        if self.n_outputs <= 0:
            return 0
        return max(1, self.n_inputs // self.n_outputs)

    @property
    def size_bytes(self) -> int:
        return _HDR_SIZE + 4 * self.n_outputs + self.n_inputs * self.n_outputs

    def summary(self) -> dict:
        w = self.weights_q
        zero_pct = 100.0 * float((w == 0).sum()) / max(w.size, 1)
        fp32_bytes = _HDR_SIZE + 4 * self.n_outputs + 4 * self.n_inputs * self.n_outputs
        return {
            "version": self.version,
            "n_outputs": self.n_outputs,
            "n_inputs": self.n_inputs,
            "history_layers": self.n_history_layers,
            "scale": round(float(self.scale), 6),
            "size_bytes": self.size_bytes,
            "size_kb": round(self.size_bytes / 1024.0, 2),
            "compression_vs_fp32": round(fp32_bytes / max(self.size_bytes, 1), 2),
            "zero_weight_pct": round(zero_pct, 2),
            "bias_min": round(float(self.bias.min()), 4),
            "bias_max": round(float(self.bias.max()), 4),
        }

    def _gather_indices(
        self,
        cur_ids: Sequence[int],
        prev_ids: Sequence[int] | None = None,
        prev2_ids: Sequence[int] | None = None,
        step_stride: int | None = None,
    ) -> list[int]:
        stride = self.n_outputs if step_stride is None else int(step_stride)
        active: list[int] = []
        for e in cur_ids:
            if 0 <= e < stride and e < self.n_inputs:
                active.append(int(e))
        if prev_ids is not None and self.n_inputs >= 2 * stride:
            for e in prev_ids:
                if 0 <= e < stride:
                    active.append(stride + int(e))
        if prev2_ids is not None and self.n_inputs >= 3 * stride:
            for e in prev2_ids:
                if 0 <= e < stride:
                    active.append(2 * stride + int(e))
        return active

    def predict_logits(
        self,
        cur_ids: Sequence[int],
        prev_ids: Sequence[int] | None = None,
        prev2_ids: Sequence[int] | None = None,
        step_stride: int | None = None,
    ) -> np.ndarray:
        """Compute quantized-accumulated logits over sparse multi-step active indices."""
        active = self._gather_indices(cur_ids, prev_ids, prev2_ids, step_stride=step_stride)
        if not active:
            return self.bias.copy()
        acc_i32 = self.weights_q[active].astype(np.int32).sum(axis=0)
        return self.bias + self.scale * acc_i32.astype(np.float32)

    def predict_sparse(
        self,
        active_ids: Sequence[int],
        min_conf: float = 0.65,
        hot_conf: float = 0.70,
        budget: int | None = None,
        use_native: bool = True,
    ) -> IslandPrediction:
        """Evaluate Continuous Certainty Islands from arbitrary flat sparse feature IDs in [0, n_inputs).

        Supports any rectangular predictor shape (e.g., 384 telemetry flags -> 32 fraud alerts).
        """
        valid = [int(i) for i in active_ids if 0 <= int(i) < self.n_inputs]
        if use_native and self.version == 2 and native_available():
            idx_arr = np.asarray(valid, dtype=np.int32)
            probs, n_ocean_skipped = eval_single_native(
                self.weights_q, self.bias, self.scale, idx_arr, min_conf
            )
        else:
            if valid:
                acc_i32 = self.weights_q[valid].astype(np.int32).sum(axis=0)
                logits = self.bias + self.scale * acc_i32.astype(np.float32)
            else:
                logits = self.bias.copy()
            probs = np.zeros(self.n_outputs, dtype=np.float32)
            if self.version == 2:
                if 0.0 < min_conf < 1.0:
                    cutoff = logit_threshold(min_conf)
                    mask = logits >= cutoff
                else:
                    mask = np.ones(self.n_outputs, dtype=bool)
                n_ocean_skipped = int((~mask).sum())
                if np.any(mask):
                    clipped = np.clip(logits[mask], -15.0, 15.0)
                    probs[mask] = 1.0 / (1.0 + np.exp(-clipped))
            else:
                probs = np.clip(logits, 0.0, 1.0)
                mask = probs >= min_conf
                n_ocean_skipped = int((~mask).sum())

        island_idx = np.where(probs >= min_conf)[0]
        order = island_idx[np.argsort(-probs[island_idx])]
        certainty_ids = [int(i) for i in order]
        high_ids = [int(i) for i in order if probs[i] >= hot_conf]
        ocean_ids = [int(i) for i in np.where(probs < min_conf)[0]]

        top_order = order[:budget] if (budget is not None and budget > 0) else order
        candidates = [(int(i), float(probs[i])) for i in top_order]

        return IslandPrediction(
            probs=probs,
            candidates=candidates,
            certainty_island_ids=certainty_ids,
            high_certainty_ids=high_ids,
            ocean_ids=ocean_ids,
            n_ocean_skipped=n_ocean_skipped,
        )

    def predict_islands(
        self,
        cur_ids: Sequence[int],
        prev_ids: Sequence[int] | None = None,
        prev2_ids: Sequence[int] | None = None,
        min_conf: float = 0.65,
        hot_conf: float = 0.70,
        budget: int | None = None,
        use_native: bool = True,
        step_stride: int | None = None,
    ) -> IslandPrediction:
        """Evaluate Continuous Certainty Islands over 1-to-3 step sparse histories."""
        active = self._gather_indices(cur_ids, prev_ids, prev2_ids, step_stride=step_stride)
        return self.predict_sparse(
            active_ids=active,
            min_conf=min_conf,
            hot_conf=hot_conf,
            budget=budget,
            use_native=use_native,
        )

    def predict_batch_indices(
        self,
        active_flat: np.ndarray,
        min_conf: float = 0.65,
        use_native: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Fast batch evaluation from (N, k_active) integer index rows."""
        idx = np.asarray(active_flat, dtype=np.int32)
        if use_native and self.version == 2 and native_available():
            return eval_batch_native(self.weights_q, self.bias, self.scale, idx, min_conf)

        n_steps = idx.shape[0]
        probs = np.zeros((n_steps, self.n_outputs), dtype=np.float32)
        use_cutoff = (self.version == 2 and 0.0 < min_conf < 1.0)
        cutoff = logit_threshold(min_conf) if use_cutoff else -1e30
        total_skipped = 0
        for s in range(n_steps):
            row = idx[s]
            valid = row[(row >= 0) & (row < self.n_inputs)]
            logits = self.bias + self.scale * self.weights_q[valid].astype(np.int32).sum(axis=0)
            if use_cutoff:
                m = logits >= cutoff
                total_skipped += int((~m).sum())
                if np.any(m):
                    probs[s, m] = 1.0 / (1.0 + np.exp(-np.clip(logits[m], -15.0, 15.0)))
            else:
                probs[s] = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
        return probs, total_skipped


def load_exlt(path: str | os.PathLike) -> ExltSidecar:
    """Load an EXLT v1/v2 sidecar file."""
    return ExltSidecar.load(path)


class ContinuousCertaintyPredictor:
    """High-level API for training, calibrating, and evaluating EXLT v2 certainty islands."""

    def __init__(
        self,
        sidecar: ExltSidecar,
        min_conf: float = 0.65,
        hot_conf: float = 0.70,
        weights_fp32: np.ndarray | None = None,
    ) -> None:
        self.sidecar = sidecar
        self.min_conf = min_conf
        self.hot_conf = hot_conf
        self._weights_fp32 = weights_fp32

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        lam: float = 4.0,
        steps: int = 80,
        min_conf: float = 0.65,
        hot_conf: float = 0.70,
    ) -> "ContinuousCertaintyPredictor":
        W, b = fit_logistic(X, Y, lam=lam * (X.shape[1] / 256.0), steps=steps)
        blob = pack_exlt(W, b, Y.shape[1])
        return cls(
            ExltSidecar.from_bytes(blob),
            min_conf=min_conf,
            hot_conf=hot_conf,
            weights_fp32=W,
        )

    def predict_proba(self, X: np.ndarray, use_fp32: bool = False) -> np.ndarray:
        """Dense batch probability prediction on (N, n_inputs) matrix."""
        X = np.asarray(X, dtype=np.float32)
        if use_fp32 and self._weights_fp32 is not None:
            W = self._weights_fp32
        else:
            W = self.sidecar.scale * self.sidecar.weights_q.astype(np.float32)
        logits = self.sidecar.bias + (X @ W)
        np.clip(logits, -15.0, 15.0, out=logits)
        return 1.0 / (1.0 + np.exp(-logits))

    # Backward-compatible alias
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X, use_fp32=False)

    def predict_sparse(
        self,
        active_ids: Sequence[int],
        min_conf: float | None = None,
        hot_conf: float | None = None,
        budget: int | None = None,
        use_native: bool = True,
    ) -> IslandPrediction:
        return self.sidecar.predict_sparse(
            active_ids=active_ids,
            min_conf=self.min_conf if min_conf is None else min_conf,
            hot_conf=self.hot_conf if hot_conf is None else hot_conf,
            budget=budget,
            use_native=use_native,
        )

    def predict_islands(
        self,
        cur_ids: Sequence[int],
        prev_ids: Sequence[int] | None = None,
        prev2_ids: Sequence[int] | None = None,
        min_conf: float | None = None,
        hot_conf: float | None = None,
        budget: int | None = None,
        use_native: bool = True,
        step_stride: int | None = None,
    ) -> IslandPrediction:
        return self.sidecar.predict_islands(
            cur_ids=cur_ids,
            prev_ids=prev_ids,
            prev2_ids=prev2_ids,
            min_conf=self.min_conf if min_conf is None else min_conf,
            hot_conf=self.hot_conf if hot_conf is None else hot_conf,
            budget=budget,
            use_native=use_native,
            step_stride=step_stride,
        )

    def evaluate(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        min_conf: float | None = None,
        hot_conf: float | None = None,
        budget: int = 2,
    ) -> CalibrationMetrics:
        probs = self.predict_proba(X)
        return compute_calibration_metrics(
            probs,
            Y,
            min_conf=self.min_conf if min_conf is None else min_conf,
            hot_conf=self.hot_conf if hot_conf is None else hot_conf,
            budget=budget,
        )

    def calibrate_thresholds(
        self,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        thresholds: Sequence[float] = (0.35, 0.45, 0.55, 0.65, 0.70, 0.75, 0.85),
        budget: int = 2,
    ) -> list[CalibrationMetrics]:
        """Sweep confidence thresholds to pick optimal PCIe & Hotness Guard boundaries."""
        probs = self.predict_proba(X_val)
        return [
            compute_calibration_metrics(probs, Y_val, min_conf=th, hot_conf=max(th, 0.70), budget=budget)
            for th in thresholds
        ]

    def quantization_delta(self, X_val: np.ndarray, Y_val: np.ndarray, budget: int = 2) -> dict[str, float]:
        """Measure int8 quantization fidelity vs original fp32 weights."""
        if self._weights_fp32 is None:
            raise RuntimeError("fp32 weights are only available immediately after .fit()")
        p_fp32 = self.predict_proba(X_val, use_fp32=True)
        p_int8 = self.predict_proba(X_val, use_fp32=False)
        m32 = compute_calibration_metrics(p_fp32, Y_val, self.min_conf, self.hot_conf, budget)
        m8 = compute_calibration_metrics(p_int8, Y_val, self.min_conf, self.hot_conf, budget)
        return {
            "max_abs_prob_diff": round(float(np.max(np.abs(p_fp32 - p_int8))), 5),
            "mean_abs_prob_diff": round(float(np.mean(np.abs(p_fp32 - p_int8))), 6),
            "fp32_prec": m32.precision,
            "int8_prec": m8.precision,
            "fp32_rec": m32.recall,
            "int8_rec": m8.recall,
            "fp32_topb_prec": m32.topb_precision,
            "int8_topb_prec": m8.topb_precision,
        }

    def save(self, path: str | os.PathLike) -> None:
        self.sidecar.save(path)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
        min_conf: float = 0.65,
        hot_conf: float = 0.70,
    ) -> "ContinuousCertaintyPredictor":
        return cls(ExltSidecar.load(path), min_conf=min_conf, hot_conf=hot_conf)
