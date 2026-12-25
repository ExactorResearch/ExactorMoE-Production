"""Rewrite EXDR rule blobs in a distilled GGUF with logit semantics + priors.

For each blk.L.exactor.rules tensor:
  - rule.weight (calibrated gating prob ~0.02-0.25) -> log(weight), so the
    downstream softmax reproduces the calibrated gating distribution
    (softmax(log p) is proportional to p) instead of an almost-flat one.
  - append one catch-all rule per surviving expert (no literals, no XOR
    factors -> fires for every token) with
        weight = log(expert_usage_prior) - PRIOR_MARGIN
    Real rule scores live in ~[-4.1, -1.4]; catch-all scores live far below
    (~[-24, -20]), so fired rules always win, while experts with no fired
    rule -- and tokens where no rule fires at all -- are ranked by the real
    per-expert usage prior instead of collapsing to indices 0..7.

Only the rules tensors change; every other tensor/metadata is copied raw.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

sys.path.insert(0, "src")
from exactor_distill.rules_format import PackedRule, pack_rules_blob, unpack_rules_blob

PRIOR_MARGIN = 20.0
MIN_WEIGHT = 1e-6


def _layer_priors(meta_blob: bytes) -> list[float]:
    """expert_usage (old ids) + expert_remap (old->new) -> prior per new idx."""
    meta = json.loads(meta_blob.decode("utf-8"))
    usage = {int(k): float(v) for k, v in meta["stats"]["expert_usage"].items()}
    remap = {int(k): int(v) for k, v in meta["expert_remap"].items()}
    inv = {v: k for k, v in remap.items()}
    n_new = meta["n_experts_new"]
    priors = []
    for new_idx in range(n_new):
        old = inv.get(new_idx)
        priors.append(max(usage.get(old, 1e-4), 1e-4) if old is not None else 1e-4)
    return priors


def upgrade_blob(blob: bytes, priors: list[float]) -> bytes:
    _ver, n_bits, rules = unpack_rules_blob(blob)
    out_rules: list[PackedRule] = []
    for r in rules:
        r.weight = math.log(max(float(r.weight), MIN_WEIGHT))
        out_rules.append(r)
    for e, prior in enumerate(priors):
        out_rules.append(
            PackedRule(
                pos_lo=0, pos_hi=0, neg_lo=0, neg_hi=0,
                weight=math.log(prior) - PRIOR_MARGIN,
                expert_idx=e, xor_factors=[], n_bits=n_bits,
            )
        )
    return pack_rules_blob(out_rules, n_bits=n_bits)


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "models/olmoe-distilled-fixed.gguf"
    dst = sys.argv[2] if len(sys.argv) > 2 else "models/olmoe-distilled-v2.gguf"

    reader = GGUFReader(src)
    arch = reader.get_field("general.architecture").parts[-1].tobytes().decode("utf-8")
    writer = GGUFWriter(dst, arch)

    for field_name, field in reader.fields.items():
        if field_name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            writer.add_key_value(field_name, field.contents(), GGUFValueType.ARRAY,
                                 sub_type=field.types[1])
        elif vtype == GGUFValueType.STRING:
            writer.add_string(field_name, field.contents())
        else:
            writer.add_key_value(field_name, field.contents(), vtype)

    metas: dict[str, bytes] = {}
    tensors = {t.name: t for t in reader.tensors}
    for name, t in tensors.items():
        if name.endswith(".exactor.meta"):
            metas[name] = bytes(np.array(t.data))

    for t in reader.tensors:
        name = t.name
        if name.endswith(".exactor.rules"):
            layer = name.split(".")[1]
            meta_name = f"blk.{layer}.exactor.meta"
            priors = _layer_priors(metas[meta_name])
            blob = upgrade_blob(bytes(np.array(t.data)), priors)
            writer.add_tensor(name, np.frombuffer(blob, dtype=np.int8).copy())
            print(f"{name}: {len(blob)} bytes (+{len(priors)} catch-all rules)")
        else:
            writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote", dst)


if __name__ == "__main__":
    main()
