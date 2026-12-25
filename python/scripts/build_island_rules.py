#!/usr/bin/env python3
"""Merge certainty-island rules into a distilled GGUF's EXDR blobs.

For each layer, reads work/islands_L{L}_cubes.npz + islands_L{L}.npz meta,
converts each cube to a literal-only PackedRule (weight=ISLAND_WEIGHT,
expert_idx remapped to the pruned expert space), appends them to the
existing EXDR blob, and writes a new GGUF.

Usage:
    python scripts/build_island_rules.py \
        --src models/olmoe-distilled-v2.gguf \
        --work work \
        --out models/olmoe-islas.gguf
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.islands import ISLAND_WEIGHT, Island  # noqa: E402
from exactor_distill.rules_format import PackedRule, pack_rules_blob, unpack_rules_blob  # noqa: E402


def _island_rules_for_layer(work_dir: str, layer: int):
    """Return (rules, stats) or (None, reason) if no islands for layer."""
    cubes_path = os.path.join(work_dir, f"islands_L{layer}_cubes.npz")
    meta_path = os.path.join(work_dir, f"islands_L{layer}.npz")
    if not (os.path.exists(cubes_path) and os.path.exists(meta_path)):
        return None, "missing"
    z = np.load(cubes_path)
    meta = json.loads(np.load(meta_path)["meta"].item())
    remap = {int(k): int(v) for k, v in meta["expert_remap"].items()}
    rules = []
    n_islands = 0
    for key in z.files:
        orig_e = int(key[1:])
        new_e = remap.get(orig_e)
        if new_e is None:
            continue
        arr = z[key]
        for care_lo, care_hi, val_lo, val_hi, _sup, _tok in arr:
            isl = Island(int(care_lo), int(care_hi), int(val_lo), int(val_hi))
            rules.append(isl.to_packed_rule(new_e, weight=ISLAND_WEIGHT))
            n_islands += 1
    return (rules, meta.get("heldout", {}), n_islands), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight", type=float, default=ISLAND_WEIGHT,
                    help="island confidence logit (default %(default)s)")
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

    for t in reader.tensors:
        name = t.name
        if name.endswith(".exactor.rules"):
            layer = int(name.split(".")[1])
            res, reason = _island_rules_for_layer(args.work, layer)
            if res is None:
                print(f"{name}: no islands ({reason}), copied as-is")
                writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)
                continue
            isl_rules, heldout, n_islands = res
            for r in isl_rules:
                r.weight = args.weight
            _ver, n_bits, rules = unpack_rules_blob(bytes(np.array(t.data)))
            rules.extend(isl_rules)
            blob = pack_rules_blob(rules, n_bits=n_bits)
            writer.add_tensor(name, np.frombuffer(blob, dtype=np.int8).copy())
            print(
                f"{name}: +{n_islands} island rules "
                f"(heldout cov={heldout.get('pair_coverage', 0):.3f} "
                f"prec={heldout.get('precision_on_fired', 0):.3f}), "
                f"blob {len(blob)} bytes"
            )
        else:
            writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
