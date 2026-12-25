#!/usr/bin/env python3
"""Complete llama.cpp MCT1 -> EXLT v2 workflow example.

Shows how to parse a llama.cpp `LLAMA_MOE_CACHE_TRACE` (MCT1) file, train all
L -> L+1 EXLT v2 sidecars, inspect the generated binary files, and run inference.
When invoked without arguments, synthesizes a temporary valid MCT1 trace so the
example runs out-of-the-box with zero external downloads.
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from exlt import (
    generate_synthetic_moe_trace,
    load_exlt,
    parse_mct1,
    train_from_mct1,
)


def write_demo_mct1(path: Path, n_tokens: int = 800, n_experts: int = 64, top_k: int = 6) -> None:
    """Write a valid 4-layer MCT1 binary trace matching llama-moe-cache.cpp."""
    ids_l0, ids_l1, ids_l2, ids_l3 = generate_synthetic_moe_trace(
        n_tokens=n_tokens, n_experts=n_experts, top_k=top_k, seed=99
    )
    layers_data = [ids_l0, ids_l1, ids_l2, ids_l3]
    n_layer = len(layers_data)

    with open(path, "wb") as f:
        f.write(b"MCT1")
        f.write(struct.pack("<III", n_layer, top_k, 1))  # 1 group
        # Group header
        f.write(struct.pack("<III", 0, n_experts, n_layer))
        f.write(struct.pack(f"<{n_layer}I", *range(n_layer)))
        f.write(struct.pack("<ddQQQI", 1.0, 1.0, 0, 0, 32, 1))
        f.write(struct.pack("<Q", 2 * 1024 * 1024))
        # Token-by-token routing records
        for t in range(n_tokens):
            for il in range(n_layer):
                row = layers_data[il][t].astype(np.int32)
                f.write(struct.pack("<iii", il, top_k, top_k))
                f.write(row.tobytes())


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if len(sys.argv) > 1:
            mct1_path = Path(sys.argv[1])
            print(f"Using provided MCT1 trace: {mct1_path}")
        else:
            mct1_path = tmp_dir / "demo_4layer.mct1"
            write_demo_mct1(mct1_path)
            print(f"Generated demo 4-layer MCT1 trace: {mct1_path} ({mct1_path.stat().st_size / 1024:.1f} KB)")

        # 1. Inspect MCT1 header & parsed layers
        n_layers, n_experts, top_k, layer_ids = parse_mct1(mct1_path)
        print(f"Parsed MCT1: layers={n_layers}, experts={n_experts}, top_k={top_k}, captured={len(layer_ids)}")

        # 2. Train all consecutive L -> L+1 EXLT v2 sidecars
        out_dir = tmp_dir / "sidecars"
        res = train_from_mct1(mct1_path, out_dir, lam=4.0, steps=60, workers=2)
        for r in res:
            sc = load_exlt(out_dir / f"L{r['layer']}.exlt")
            print(
                f"  L{r['layer']} -> L{r['layer'] + 1}: "
                f"in={r['n_inputs']}, out={sc.n_outputs}, size={sc.summary()['size_kb']} KB ({r['sec']}s)"
            )

        # 3. Verify live sparse prediction on final transition (L2 -> L3)
        last_L = res[-1]["layer"]
        sc = load_exlt(out_dir / f"L{last_L}.exlt")
        pred = sc.predict_islands(
            cur_ids=layer_ids[last_L][-1],
            prev_ids=layer_ids.get(last_L - 1)[-1] if (last_L - 1) in layer_ids else None,
            prev2_ids=layer_ids.get(last_L - 2)[-1] if (last_L - 2) in layer_ids else None,
            min_conf=0.65,
            hot_conf=0.70,
            budget=2,
        )
        print(
            f"\nSample prediction on L{last_L} -> L{last_L + 1}: "
            f"candidates={[(e, round(p, 3)) for e, p in pred.candidates]}, "
            f"ocean_skip={pred.ocean_skip_pct:.1f}%"
        )


if __name__ == "__main__":
    main()
