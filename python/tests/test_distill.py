"""Tests for exactor-distill (require exactor-py installed)."""

import numpy as np
import pytest

from exactor_distill.binarizer import (
    ActivationBinarizer,
    eval_rule,
    pack_minterms,
    packed_to_lohi,
    unpack_minterms,
)
from exactor_distill.rules_format import (
    PackedRule,
    pack_rules_blob,
    unpack_rules_blob,
)


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(50, 64), dtype=np.uint8)
    packed = pack_minterms(bits, 64)
    back = unpack_minterms(packed, 64)
    assert np.array_equal(back, bits)


def test_pack_unpack_128():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, size=(20, 128), dtype=np.uint8)
    packed = pack_minterms(bits, 128)
    assert packed.shape == (20, 2)
    back = unpack_minterms(packed, 128)
    assert np.array_equal(back, bits)


def test_binarizer_fit_transform():
    rng = np.random.default_rng(2)
    H = rng.normal(size=(500, 64)).astype(np.float32)
    # make dim 3 strongly predictive of expert label
    y = (H[:, 3] > 0).astype(int)
    b = ActivationBinarizer(n_bits=64).fit(H, y)
    assert b.selected_dims is not None and len(b.selected_dims) == 64
    assert 3 in b.selected_dims
    packed = b.transform_packed(H)
    assert packed.shape == (500, 2)


def test_rules_blob_roundtrip():
    rules = [
        PackedRule(pos_lo=0b101, neg_lo=0b010, weight=0.7, expert_idx=0,
                   xor_factors=[(0b111, 0, 1)]),
        PackedRule(pos_lo=0, pos_hi=0xFF, neg_lo=0xFF, weight=0.3,
                   expert_idx=1),
    ]
    blob = pack_rules_blob(rules, n_bits=128)
    _, n_bits, out = unpack_rules_blob(blob)
    assert n_bits == 128
    assert len(out) == 2
    assert out[0].pos_lo == 0b101
    assert out[0].xor_factors == [(0b111, 0, 1)]
    assert out[1].pos_hi == 0xFF


def test_eval_rule_literals():
    # rule masks are variable-indexed: bit i = variable i.
    # var0 must be 1 (pos), var1 must be 0 (neg).
    r = PackedRule(pos_lo=1 << 0, neg_lo=1 << 1, weight=1.0, expert_idx=0)
    # packed minterms are MSB-first: input col0 (var0) -> bit63, col1 -> bit62
    good = pack_minterms(np.array([[1, 0] + [0] * 62], dtype=np.uint8), 64)
    bad = pack_minterms(np.array([[1, 1] + [0] * 62], dtype=np.uint8), 64)
    assert eval_rule(good, r).all()
    assert not eval_rule(bad, r).any()


def test_temperature_mapping():
    from exactor_distill.distiller import temperature_to_min_support
    assert temperature_to_min_support(0.0) == pytest.approx(0.0001)
    assert temperature_to_min_support(0.5) == pytest.approx(0.0001 * 10 ** 1.75)
    assert temperature_to_min_support(1.0) == pytest.approx(0.3162, abs=1e-3)


try:
    import exactor as _exactor
    _HAS_EXACTOR = hasattr(_exactor, "simplify_esop")
except ImportError:
    _HAS_EXACTOR = False


@pytest.mark.skipif(not _HAS_EXACTOR, reason="exactor.simplify_esop not installed")
def test_simplify_esop_parity():
    # 4-var parity function -> single XOR ESOP term
    vars_ = ["a", "b", "c", "d"]
    on = [m for m in range(16) if bin(m).count("1") % 2 == 1]
    res = _exactor.simplify_esop(vars_, on, None, None, None)
    rules = res["rules"] if isinstance(res, dict) else res
    assert len(rules) == 1
    assert len(rules[0].xor_factors) >= 1
