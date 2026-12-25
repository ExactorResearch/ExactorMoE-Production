"""EXDR v1 packed rule format for exactor-distill.

Binary layout (little-endian), shared with the C++ runtime documented in
docs/router_runtime.md:

    Global header (16 bytes):
        magic        "EXDR"            4s
        version      u32              = 1
        n_bits       u32              (64 or 128)
        max_xor      u32              (max XOR factors per rule)
        reserved     u32              = 0

    Per-rule fixed record (48 bytes):
        pos_lo       u64   literal bits that must be 1 (vars 0..63)
        pos_hi       u64   literal bits that must be 1 (vars 64..127)
        neg_lo       u64   literal bits that must be 0 (vars 0..63)
        neg_hi       u64   literal bits that must be 0 (vars 64..127)
        weight       f32   calibrated gating weight
        expert_idx   u16   index into the layer's surviving expert table
        reserved     u16   = 0
        n_xor        u8    number of XOR factors that follow
        reserved     u8[7] = 0

    Each XOR factor (24 bytes):
        mask_lo      u64   variables in the parity group (lo lane)
        mask_hi      u64   variables in the parity group (hi lane)
        parity       u8    required parity of popcount(x & mask)
        reserved     u8[7] = 0

NOTE: mask bits are indexed directly by variable index (bit i = variable i),
unlike the minterm packing which is MSB-first. This matches the CompiledRule
wire format emitted by exactor-py's simplify_esop.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

EXDR_MAGIC = b"EXDR"
EXDR_VERSION = 1
EXDR_HEADER = struct.Struct("<4sIIII")
EXDR_RULE_FIXED = struct.Struct("<QQQQfHHB7x")
EXDR_XOR = struct.Struct("<QQB7x")
MAX_XOR_FACTORS = 64


@dataclass
class PackedRule:
    """One compiled ESOP rule in the EXDR wire format."""

    pos_lo: int = 0
    pos_hi: int = 0
    neg_lo: int = 0
    neg_hi: int = 0
    weight: float = 1.0
    expert_idx: int = 0
    xor_factors: list[tuple[int, int, int]] = field(default_factory=list)
    n_bits: int = 64

    @classmethod
    def from_compiled(cls, rule, expert_idx: int = 0, weight: float | None = None) -> "PackedRule":
        """Convert an exactor.CompiledRule (or compatible object) to PackedRule."""
        xors = []
        for mask_lo, mask_hi, parity in getattr(rule, "xor_factors", []) or []:
            xors.append((int(mask_lo), int(mask_hi), int(parity) & 1))
        return cls(
            pos_lo=int(getattr(rule, "pos_lo", getattr(rule, "pos_mask_lo", 0))),
            pos_hi=int(getattr(rule, "pos_hi", getattr(rule, "pos_mask_hi", 0))),
            neg_lo=int(getattr(rule, "neg_lo", getattr(rule, "neg_mask_lo", 0))),
            neg_hi=int(getattr(rule, "neg_hi", getattr(rule, "neg_mask_hi", 0))),
            weight=float(getattr(rule, "weight", 1.0)) if weight is None else float(weight),
            expert_idx=int(expert_idx),
            xor_factors=xors,
            n_bits=64,
        )

    def to_bytes(self) -> bytes:
        n_xor = len(self.xor_factors)
        if n_xor > 255:
            raise ValueError(f"too many XOR factors: {n_xor} > 255")
        out = bytearray()
        out += EXDR_RULE_FIXED.pack(
            self.pos_lo & 0xFFFFFFFFFFFFFFFF,
            self.pos_hi & 0xFFFFFFFFFFFFFFFF,
            self.neg_lo & 0xFFFFFFFFFFFFFFFF,
            self.neg_hi & 0xFFFFFFFFFFFFFFFF,
            float(self.weight),
            self.expert_idx & 0xFFFF,
            0,
            n_xor,
        )
        for mask_lo, mask_hi, parity in self.xor_factors:
            out += EXDR_XOR.pack(
                mask_lo & 0xFFFFFFFFFFFFFFFF,
                mask_hi & 0xFFFFFFFFFFFFFFFF,
                parity & 1,
            )
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: bytes, offset: int = 0) -> "PackedRule":
        pos_lo, pos_hi, neg_lo, neg_hi, weight, expert_idx, _r, n_xor = (
            EXDR_RULE_FIXED.unpack_from(data, offset)
        )
        off = offset + EXDR_RULE_FIXED.size
        xors = []
        for _ in range(n_xor):
            mlo, mhi, parity = EXDR_XOR.unpack_from(data, off)
            xors.append((mlo, mhi, parity))
            off += EXDR_XOR.size
        return cls(
            pos_lo=pos_lo,
            pos_hi=pos_hi,
            neg_lo=neg_lo,
            neg_hi=neg_hi,
            weight=weight,
            expert_idx=expert_idx,
            xor_factors=xors,
        )


def pack_rules_blob(
    rules: list[PackedRule], n_bits: int = 64, max_xor: int = MAX_XOR_FACTORS
) -> bytes:
    """Serialize a list of PackedRule into an EXDR blob."""
    if n_bits not in (64, 128):
        raise ValueError("n_bits must be 64 or 128")
    blob = bytearray()
    actual_max = max((len(r.xor_factors) for r in rules), default=0)
    blob += EXDR_HEADER.pack(EXDR_MAGIC, EXDR_VERSION, n_bits, min(max_xor, actual_max) or max_xor, 0)
    for r in rules:
        blob += r.to_bytes()
    return bytes(blob)


def unpack_rules_blob(blob: bytes) -> tuple[int, int, list[PackedRule]]:
    """Deserialize an EXDR blob -> (version, n_bits, rules)."""
    if len(blob) < EXDR_HEADER.size:
        raise ValueError("blob too short for EXDR header")
    magic, version, n_bits, max_xor, _res = EXDR_HEADER.unpack_from(blob, 0)
    if magic != EXDR_MAGIC:
        raise ValueError(f"bad EXDR magic: {magic!r}")
    if version != EXDR_VERSION:
        raise ValueError(f"unsupported EXDR version: {version}")
    rules: list[PackedRule] = []
    off = EXDR_HEADER.size
    while off < len(blob):
        r = PackedRule.from_bytes(blob, off)
        n_xor = len(r.xor_factors)
        off += EXDR_RULE_FIXED.size + n_xor * EXDR_XOR.size
        r.n_bits = n_bits
        rules.append(r)
    return version, n_bits, rules


def rules_blob_to_array(blob: bytes) -> np.ndarray:
    """Return blob as uint8 array for GGUF tensor injection."""
    return np.frombuffer(blob, dtype=np.uint8).copy()


__all__ = [
    "EXDR_HEADER",
    "EXDR_MAGIC",
    "EXDR_RULE_FIXED",
    "EXDR_VERSION",
    "EXDR_XOR",
    "MAX_XOR_FACTORS",
    "PackedRule",
    "pack_rules_blob",
    "rules_blob_to_array",
    "unpack_rules_blob",
]
