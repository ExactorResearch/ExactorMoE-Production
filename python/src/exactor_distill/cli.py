"""CLI entry point for exactor-distill."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="exactor-distill")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack-rules", help="Serialize rules to EXDR blob")
    p_pack.add_argument("--rules", required=True, help="JSON file with rules")
    p_pack.add_argument("--out", required=True, help="Output .exdr file")
    p_pack.add_argument("--n-bits", type=int, default=64)

    p_eval = sub.add_parser("eval", help="Evaluate an EXDR blob on packed minterms")
    p_eval.add_argument("blob")
    p_eval.add_argument("--minterms", required=True, help=".npy file (N,2) uint64")

    p_bench = sub.add_parser("bench", help="Benchmark routing agreement")
    p_bench.add_argument("--plans", required=True, help="JSON plans file")
    p_bench.add_argument("--packed", required=True, help=".npy packed minterms")
    p_bench.add_argument("--top-k", type=int, default=2)

    args = p.parse_args(argv)

    if args.cmd == "pack-rules":
        from .rules_format import PackedRule, pack_rules_blob

        with open(args.rules, "r", encoding="utf-8") as f:
            data = json.load(f)
        rules = [PackedRule(**r) for r in data["rules"]]
        blob = pack_rules_blob(rules, n_bits=args.n_bits)
        with open(args.out, "wb") as f:
            f.write(blob)
        print(f"wrote {len(rules)} rules -> {args.out} ({len(blob)} bytes)")
        return 0

    if args.cmd == "eval":
        from .rules_format import unpack_rules_blob
        from .binarizer import eval_rule

        with open(args.blob, "rb") as f:
            blob = f.read()
        _, n_bits, rules = unpack_rules_blob(blob)
        packed = np.load(args.minterms)
        n = len(packed)
        fire = np.zeros(n, dtype=bool)
        for r in rules:
            # PackedRule has same attrs as eval_rule expects
            fire |= eval_rule(packed, r)
        print(f"{int(fire.sum())}/{n} rows fire at least one rule")
        return 0

    if args.cmd == "bench":
        print("benchmark CLI requires plan objects; use Python API benchmark_layer()")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
