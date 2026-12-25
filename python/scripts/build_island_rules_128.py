#!/usr/bin/env python3
"""Build a 128-bit islands-only GGUF.

Rewrites a distilled GGUF:
  - blk.L.exactor.dims / .thresholds  -> 128-entry binarizer state
    (from work/binary128_L{L}.npz)
  - blk.L.exactor.rules -> EXDR blob (n_bits=128) containing ONLY:
      * catch-all prior rules (log(prior)-20) for fallback ranking
      * island literal rules (weight=ISLAND_WEIGHT)
    The old 64-bit ESOP rules are dropped (incompatible bit space).
  - blk.L.exactor.meta -> refreshed json (n_bits=128 + island stats)

Usage:
    python scripts/build_island_rules_128.py \
        --src models/olmoe-distilled-v2.gguf \
        --work work --out models/olmoe-islas128.gguf
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from exactor_distill.islands import ISLAND_WEIGHT, Island  # noqa: E402
from exactor_distill.rules_format import PackedRule, pack_rules_blob  # noqa: E402
from upgrade_rules_v2 import _layer_priors  # noqa: E402

PRIOR_MARGIN = 20.0
N_BITS = 128


def _layer_island_rules(work_dir: str, layer: int, n_bits: int = N_BITS):
    cubes_path = os.path.join(work_dir, f"islands128_L{layer}_cubes.npz")
    meta_path = os.path.join(work_dir, f"islands128_L{layer}.npz")
    if not (os.path.exists(cubes_path) and os.path.exists(meta_path)):
        return [], {}
    z = np.load(cubes_path)
    meta = json.loads(np.load(meta_path)["meta"].item())
    remap = {int(k): int(v) for k, v in meta["expert_remap"].items()}
    rules = []
    for key in z.files:
        orig_e = int(key[1:])
        new_e = remap.get(orig_e)
        if new_e is None:
            continue
        for care_lo, care_hi, val_lo, val_hi, _s, _t in z[key]:
            isl = Island(int(care_lo), int(care_hi), int(val_lo), int(val_hi))
            rules.append(isl.to_packed_rule(new_e, weight=ISLAND_WEIGHT))
    return rules, meta


def _binary_state(work_dir: str, layer: int):
    p = os.path.join(work_dir, f"binary128_L{layer}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return z["selected_dims"].astype(np.int32), z["thresholds"].astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight", type=float, default=ISLAND_WEIGHT)
    args = ap.parse_args()

    reader = GGUFReader(args.src)
    arch = reader.get_field("general.architecture").parts[-1].tobytes().decode("utf-8")
    writer = GGUFWriter(args.out, arch)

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

    # pre-load per-layer meta blobs for priors
    tensors = {t.name: t for t in reader.tensors}
    metas: dict[str, bytes] = {}
    for name, t in tensors.items():
        if name.endswith(".exactor.meta"):
            metas[name] = bytes(np.array(t.data))

    skip = set()
    written_exactor = set()
    for t in reader.tensors:
        name = t.name
        if ".exactor." not in name:
            writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)
            continue
        layer = int(name.split(".")[1])
        suffix = name.rsplit(".", 1)[1]
        if suffix in ("dims", "thresholds", "rules", "meta"):
            skip.add(name)  # rewritten below, once per layer
        if suffix != "meta":
            continue
        # emit all four tensors for this layer at once
        binst = _binary_state(args.work, layer)
        isl_rules, isl_meta = _layer_island_rules(args.work, layer)
        for r in isl_rules:
            r.weight = args.weight
        priors = _layer_priors(metas.get(f"blk.{layer}.exactor.meta", b"{}"))
        catch_all = [
            PackedRule(pos_lo=0, pos_hi=0, neg_lo=0, neg_hi=0,
                       weight=math.log(max(p, 1e-4)) - PRIOR_MARGIN,
                       expert_idx=e, xor_factors=[], n_bits=N_BITS)
            for e, p in enumerate(priors)
        ]
        blob = pack_rules_blob(catch_all + isl_rules, n_bits=N_BITS)

        if binst is not None:
            dims, thr = binst
        else:
            # fallback: keep old 64-entry tensors -> cannot happen for 128
            dims = thr = None
        if dims is not None:
            writer.add_tensor(f"blk.{layer}.exactor.dims", dims)
            writer.add_tensor(f"blk.{layer}.exactor.thresholds", thr)
        writer.add_tensor(
            f"blk.{layer}.exactor.rules",
            np.frombuffer(blob, dtype=np.int8).copy(),
        )
        meta_out = dict(isl_meta) if isl_meta else {}
        meta_out["n_bits"] = N_BITS
        meta_out["islands_only"] = True
        meta_out["n_island_rules"] = len(isl_rules)
        writer.add_tensor(
            f"blk.{layer}.exactor.meta",
            np.frombuffer(json.dumps(meta_out).encode(), dtype=np.int8).copy(),
        )
        written_exactor.add(layer)
        print(
            f"blk.{layer}: dims/thresholds 128, rules={len(blob)}B "
            f"({len(catch_all)} priors + {len(isl_rules)} islands)",
            flush=True,
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
