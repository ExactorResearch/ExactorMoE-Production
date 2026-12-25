"""Activation binarization: R^d -> B^64/128 via mutual-information dims.

Follows the BinaryEML idea from micromind-ai-v2 (thresholds at medians of the
selected dims) adapted to the packed u64x2 wire format consumed by
`exactor.simplify_esop`.
"""

from __future__ import annotations

import numpy as np

try:
    from sklearn.feature_selection import mutual_info_classif  # type: ignore
except ImportError:  # pragma: no cover - sklearn is a hard dep but be graceful
    mutual_info_classif = None

MAX_MI_SAMPLES = 20000

_PARITY_LUT = np.array(
    [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.uint8
)


def pack_minterms_lohi(
    minterms_lo: np.ndarray, minterms_hi: np.ndarray | None = None
) -> tuple[list[int], list[int] | None]:
    """Normalize minterm arrays to Python int lists for the PyO3 binding."""
    lo = [int(v) for v in np.asarray(minterms_lo, dtype=np.uint64).ravel()]
    if minterms_hi is None:
        return lo, None
    hi = [int(v) for v in np.asarray(minterms_hi, dtype=np.uint64).ravel()]
    return lo, hi


def pack_minterms(indices: np.ndarray, n_bits: int) -> np.ndarray:
    """Pack a 2D boolean matrix (N x n_bits) into an (N, 2) uint64 array.

    Bit position convention matches exactor-py's MSB-first bitvec packing:
    input column j maps to integer bit (n_bits-1-j). The result always has two
    u64 lanes; lane 0 holds variables 0..63, lane 1 holds 64..127.
    """
    bits = np.asarray(indices)
    if bits.ndim == 1:
        bits = bits.reshape(1, -1)
    if bits.shape[1] != n_bits:
        raise ValueError(f"expected {n_bits} columns, got {bits.shape[1]}")
    bits = (bits > 0).astype(np.uint8)
    packed = np.zeros((bits.shape[0], 2), dtype=np.uint64)
    for j in range(n_bits):
        col = bits[:, j].astype(bool)
        bitpos = n_bits - 1 - j
        if bitpos >= 64:
            packed[:, 1] |= col.astype(np.uint64) << np.uint64(bitpos - 64)
        else:
            packed[:, 0] |= col.astype(np.uint64) << np.uint64(bitpos)
    return packed


def unpack_minterms(packed: np.ndarray, n_bits: int) -> np.ndarray:
    """Inverse of pack_minterms: (N,2) u64 -> (N, n_bits) uint8."""
    packed = np.asarray(packed, dtype=np.uint64)
    if packed.ndim == 1:
        packed = packed.reshape(-1, 1)
    x_lo = packed[:, 0]
    x_hi = packed[:, 1] if packed.shape[1] > 1 else np.zeros_like(x_lo)
    out = np.zeros((len(x_lo), n_bits), dtype=np.uint8)
    for j in range(n_bits):
        bitpos = n_bits - 1 - j
        if bitpos >= 64:
            out[:, j] = ((x_hi >> np.uint64(bitpos - 64)) & np.uint64(1)).astype(np.uint8)
        else:
            out[:, j] = ((x_lo >> np.uint64(bitpos)) & np.uint64(1)).astype(np.uint8)
    return out


class ActivationBinarizer:
    """Select top-`n_bits` hidden dims by mutual information and threshold them."""

    def __init__(self, n_bits: int = 64):
        assert n_bits in (64, 128), "Use 64 or 128 bits for SIMD alignment"
        self.n_bits = n_bits
        self.selected_dims: np.ndarray | None = None
        self.thresholds: np.ndarray | None = None

    def fit(self, H: np.ndarray, primary_expert: np.ndarray):
        H = np.asarray(H, dtype=np.float32)
        if mutual_info_classif is None:
            raise RuntimeError("scikit-learn is required for ActivationBinarizer")
        n = len(H)
        if n > MAX_MI_SAMPLES:
            rng = np.random.default_rng(42)
            idx = rng.choice(n, MAX_MI_SAMPLES, replace=False)
        else:
            idx = np.arange(n)
        mi = mutual_info_classif(
            H[idx], np.asarray(primary_expert)[idx], random_state=42
        )
        self.selected_dims = np.argsort(mi)[::-1][: self.n_bits]
        self.thresholds = np.median(H[:, self.selected_dims], axis=0).astype(np.float32)
        return self

    def transform_bool(self, H: np.ndarray) -> np.ndarray:
        """Return (N, n_bits) uint8 boolean matrix."""
        if self.selected_dims is None or self.thresholds is None:
            raise RuntimeError("Binarizer not fitted")
        H = np.asarray(H, dtype=np.float32)
        return (H[:, self.selected_dims] >= self.thresholds).astype(np.uint8)

    def transform_packed(self, H: np.ndarray) -> np.ndarray:
        """Return (N, 2) uint64 packed minterms under the MSB-first convention."""
        return pack_minterms(self.transform_bool(H), self.n_bits)

    def state_dict(self) -> dict:
        return {
            "n_bits": self.n_bits,
            "selected_dims": self.selected_dims,
            "thresholds": self.thresholds,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ActivationBinarizer":
        b = cls(n_bits=state["n_bits"])
        b.selected_dims = np.asarray(state["selected_dims"])
        b.thresholds = np.asarray(state["thresholds"], dtype=np.float32)
        return b


def packed_to_lohi(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Split (N,2) packed array into (lo, hi|None) u64 arrays for the binding."""
    packed = np.asarray(packed, dtype=np.uint64)
    if packed.ndim == 1:
        packed = packed.reshape(-1, 1)
    lo = packed[:, 0]
    hi = packed[:, 1] if packed.shape[1] > 1 else None
    if hi is not None and not np.any(hi):
        hi = None
    return lo, hi


def _split_xy(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    packed = np.asarray(packed, dtype=np.uint64)
    if packed.ndim == 1:
        packed = packed.reshape(-1, 1)
    x_lo = packed[:, 0]
    x_hi = packed[:, 1] if packed.shape[1] > 1 else np.zeros_like(x_lo)
    return x_lo, x_hi


def _parity64(v: np.ndarray) -> np.ndarray:
    """Parity (popcount mod 2) of each u64 lane, vectorized."""
    v = v.copy()
    v ^= v >> np.uint64(32)
    v ^= v >> np.uint64(16)
    v ^= v >> np.uint64(8)
    v ^= v >> np.uint64(4)
    v &= np.uint64(0xF)
    return _PARITY_LUT[v.astype(np.uint8)]



_REV64_LUT = np.array(
    [int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint64
)


def rev64(v: int) -> int:
    """Reverse the bit order of a u64."""
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    r = 0
    for i in range(8):
        r = (r << 8) | int(_REV64_LUT[(v >> (8 * i)) & 0xFF])
    return r


def masks_to_packed_order(
    pos_lo: int, pos_hi: int, neg_lo: int, neg_hi: int, n_bits: int
) -> tuple[int, int, int, int]:
    """Convert variable-indexed rule masks to packed (minterm-lane) order.

    CompiledRule masks use bit i = variable i. Packed minterms store
    variable i at bit (n_bits-1-i) of the minterm integer, split into
    lo/hi u64 lanes.
    """
    pos_lo, pos_hi = int(pos_lo), int(pos_hi)
    neg_lo, neg_hi = int(neg_lo), int(neg_hi)
    if n_bits == 64:
        return rev64(pos_lo), rev64(pos_hi), rev64(neg_lo), rev64(neg_hi)
    # n_bits == 128: vars 0..63 -> minterm hi lane (reversed),
    # vars 64..127 -> minterm lo lane (reversed).
    return rev64(pos_hi), rev64(pos_lo), rev64(neg_hi), rev64(neg_lo)


def xor_mask_to_packed_order(mask_lo: int, mask_hi: int, n_bits: int) -> tuple[int, int]:
    if n_bits == 64:
        return rev64(mask_lo), rev64(mask_hi)
    return rev64(mask_hi), rev64(mask_lo)


def rules_to_posneg_masks(rule) -> tuple[int, int, int, int]:
    """Normalize rule attribute names to (pos_lo,pos_hi,neg_lo,neg_hi)."""
    return (
        int(getattr(rule, "pos_lo", getattr(rule, "pos_mask_lo", 0))),
        int(getattr(rule, "pos_hi", getattr(rule, "pos_mask_hi", 0))),
        int(getattr(rule, "neg_lo", getattr(rule, "neg_mask_lo", 0))),
        int(getattr(rule, "neg_hi", getattr(rule, "neg_mask_hi", 0))),
    )


def eval_literals(packed: np.ndarray, pos_lo, pos_hi, neg_lo, neg_hi) -> np.ndarray:
    """Vectorized literal-mask test matching CompiledRule semantics (128-bit)."""
    x_lo, x_hi = _split_xy(packed)
    plo, phi = np.uint64(pos_lo), np.uint64(pos_hi or 0)
    nlo, nhi = np.uint64(neg_lo), np.uint64(neg_hi or 0)
    ok_lo = ((x_lo & plo) == plo) & (((~x_lo) & nlo) == nlo)
    ok_hi = ((x_hi & phi) == phi) & (((~x_hi) & nhi) == nhi)
    return ok_lo & ok_hi


def eval_xor(packed: np.ndarray, mask_lo: int, mask_hi: int, parity: int) -> np.ndarray:
    """XOR factor: parity(popcount(x & mask)) == parity over 128 bits."""
    x_lo, x_hi = _split_xy(packed)
    p = _parity64(x_lo & np.uint64(mask_lo)) ^ _parity64(x_hi & np.uint64(mask_hi))
    return (p == np.uint8(parity & 1)).astype(bool)


def _rule_n_bits(rule, n_bits=None) -> int:
    if n_bits is not None:
        return int(n_bits)
    nb = getattr(rule, "n_bits", None)
    if nb is not None:
        return int(nb)
    # fallback: nonzero hi masks imply 128-bit function
    _, phi, _, nhi = rules_to_posneg_masks(rule)
    if phi or nhi:
        return 128
    return 64


def eval_rule(packed: np.ndarray, rule, n_bits=None) -> np.ndarray:
    """Full ESOP rule evaluation: literal block AND (AND of XOR factors).

    Rule masks are variable-indexed; they are converted to packed minterm
    order internally, so `packed` must be the (N,2) u64 minterm array.
    """
    nb = _rule_n_bits(rule, n_bits)
    pos_lo, pos_hi, neg_lo, neg_hi = rules_to_posneg_masks(rule)
    pos_lo, pos_hi, neg_lo, neg_hi = masks_to_packed_order(
        pos_lo, pos_hi, neg_lo, neg_hi, nb
    )
    ok = eval_literals(packed, pos_lo, pos_hi, neg_lo, neg_hi)
    xors = getattr(rule, "xor_factors", None)
    if xors:
        for mask_lo, mask_hi, parity in xors:
            mlo, mhi = xor_mask_to_packed_order(int(mask_lo), int(mask_hi), nb)
            ok &= eval_xor(packed, mlo, mhi, parity)
    return ok


def eval_expert_rules(packed: np.ndarray, rules, n_bits=None) -> np.ndarray:
    """OR over rules: returns boolean array 'expert fires'."""
    packed = np.asarray(packed, dtype=np.uint64)
    n = packed.shape[0] if packed.ndim == 2 else len(packed)
    out = np.zeros(n, dtype=bool)
    for r in rules:
        out |= eval_rule(packed, r, n_bits=n_bits)
    return out


__all__ = [
    "ActivationBinarizer",
    "MAX_MI_SAMPLES",
    "eval_expert_rules",
    "eval_literals",
    "eval_rule",
    "eval_xor",
    "pack_minterms",
    "pack_minterms_lohi",
    "packed_to_lohi",
    "rules_to_posneg_masks",
    "masks_to_packed_order",
    "rev64",
    "unpack_minterms",
    "xor_mask_to_packed_order",
]
