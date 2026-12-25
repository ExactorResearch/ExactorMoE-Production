#!/usr/bin/env python3
"""Build a 100% lossless MoE GGUF with EXACTOR cross-layer prefetch islands.

Copies every tensor and metadata key from the stock GGUF untouched (all 64
experts + neural routers preserved verbatim -> 0.0000% PPL change), and
injects compact cross-layer prefetch index tensors for layers L = 0..14:

    blk.{L}.exactor.dims        i32[64]   top-64 MI dims of hidden_state[L]
    blk.{L}.exactor.thresholds  f32[64]   per-dim medians
    blk.{L}.exactor.rules       i8[blob]  EXDR v1 blob (n_bits=128) where:
                                          lo (0..63)  = z_L (binarized hidden)
                                          hi (0..63)  = e_mask_L (active experts)
                                          expert_idx  = target expert in L+1
                                          weight      = Wilson lower-bound conf
    blk.{L}.exactor.meta        i8[json]  {"mode": "prefetch", ...}

Usage:
    python scripts/build_prefetch_gguf.py \
        --src models/olmoe-1b-7b-0924-q4_k_m.gguf \
        --work work \
        --out models/olmoe-prefetch.gguf \
        --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
# Allow importing gguf from sibling llama.cpp/gguf-py if not pip-installed
_GGUF_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")
)
if os.path.isdir(_GGUF_PY) and _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

from exactor_distill.binarizer import ActivationBinarizer  # noqa: E402
from exactor_distill.islands import (  # noqa: E402
    binarize_layer,
    build_hybrid_features,
    extract_prefetch_islands,
    load_layer_inputs,
)
from exactor_distill.rules_format import PackedRule, pack_rules_blob  # noqa: E402


def _load_hidden_and_ids(work_dir: str, layer: int, hidden_dim: int = 2048, top_k: int = 8):
    hpath = os.path.join(work_dir, f"cap_L{layer}_hidden.f32")
    ipath = os.path.join(work_dir, f"cap_L{layer}_topk_ids.raw")
    shp_path = os.path.join(work_dir, f"cap_L{layer}_topk_ids_shape.npy")
    n = os.path.getsize(hpath) // (4 * hidden_dim)
    if os.path.exists(shp_path):
        shp = np.load(shp_path)
        n = min(n, int(shp[0]))
        top_k = int(shp[1])
    H = np.memmap(hpath, dtype=np.float32, mode="r", shape=(n, hidden_dim))
    ids = np.fromfile(ipath, dtype=np.int8, count=n * top_k).reshape(n, top_k).astype(np.int64)
    return H, ids


def _extract_one_layer(args):
    (
        src_layer,
        dst_layer,
        work_dir,
        min_purity,
        max_islands,
        min_support,
        max_train_rows,
        max_seeds,
        train_frac,
    ) = args
    t0 = time.time()
    H_src, ids_src = _load_hidden_and_ids(work_dir, src_layer)
    _, ids_dst = _load_hidden_and_ids(work_dir, dst_layer)
    n = min(len(ids_src), len(ids_dst))

    bpath = os.path.join(work_dir, f"binary128_L{src_layer}.npz")
    if os.path.exists(bpath):
        bz = np.load(bpath)
        dims_full = bz["selected_dims"].astype(np.int64)
        thr_full = bz["thresholds"].astype(np.float32)
    else:
        # Fast 2-stage 64-bit MI binarizer toward L+1 primary expert:
        #   1) Vectorized ANOVA F-score prefilter (2048 -> 256 dims in ~20ms)
        #   2) Exact sklearn mutual_info_classif on 256 dims (~2s)
        split_fit = int(n * train_frac)
        step = max(1, split_fit // 4000)
        H_fit = np.asarray(H_src[:split_fit:step], dtype=np.float32)
        y_fit = ids_dst[:split_fit:step, 0]
        from sklearn.feature_selection import f_classif, mutual_info_classif
        f_vals, _ = f_classif(H_fit, y_fit)
        f_vals = np.nan_to_num(f_vals, nan=0.0)
        cand = np.argsort(f_vals)[::-1][:256]
        mi = mutual_info_classif(H_fit[:, cand], y_fit, random_state=42)
        dims_full = cand[np.argsort(mi)[::-1][:64]].astype(np.int64)
        thr_full = np.median(H_src[:split_fit, dims_full], axis=0).astype(np.float32)

    z_lo, z_hi = binarize_layer(H_src[:n], dims_full, thr_full)
    del H_src
    ids_src = ids_src[:n]
    ids_dst = ids_dst[:n]

    feat_lo, feat_hi, n_bits = build_hybrid_features(
        z_lo, z_hi, ids_src, mode="hybrid_128"
    )
    split = int(n * train_frac)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[:split] = True

    isls_by_exp, stats = extract_prefetch_islands(
        feat_lo, feat_hi, ids_dst,
        n_bits=n_bits,
        train_mask=train_mask,
        n_experts=64,
        min_purity=min_purity,
        max_islands_per_expert=max_islands,
        min_token_support=min_support,
        max_train_rows=max_train_rows,
        max_seeds=max_seeds,
    )

    packed_rules: list[PackedRule] = []
    for e in sorted(isls_by_exp):
        for isl in isls_by_exp[e]:
            pr = isl.to_packed_rule(expert_idx=e, weight=float(isl.confidence))
            pr.n_bits = 128
            packed_rules.append(pr)

    blob = pack_rules_blob(packed_rules, n_bits=128)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    stats["src_layer"] = src_layer
    stats["dst_layer"] = dst_layer
    stats["n_rules"] = len(packed_rules)
    stats["blob_bytes"] = len(blob)

    return (
        src_layer,
        dims_full[:64].astype(np.int32),
        thr_full[:64].astype(np.float32),
        blob,
        stats,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="stock lossless GGUF path")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", required=True, help="output GGUF path")
    ap.add_argument("--n-layers", type=int, default=16)
    ap.add_argument("--min-purity", type=float, default=0.90)
    ap.add_argument("--max-islands", type=int, default=20)
    ap.add_argument("--min-support", type=int, default=24)
    ap.add_argument("--max-train-rows", type=int, default=8000)
    ap.add_argument("--max-seeds", type=int, default=64)
    ap.add_argument("--train-frac", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-dir", default="work/prefetch_cache")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.cache_dir, exist_ok=True)

    tasks = []
    layer_artifacts: dict[int, tuple[np.ndarray, np.ndarray, bytes, dict]] = {}

    for L in range(args.n_layers - 1):
        c_blob = os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.exdr")
        c_meta = os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.json")
        c_bin = os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.npz")
        if os.path.exists(c_blob) and os.path.exists(c_meta) and os.path.exists(c_bin):
            bz = np.load(c_bin)
            with open(c_blob, "rb") as f:
                blob = f.read()
            with open(c_meta, "r", encoding="utf-8") as f:
                st = json.load(f)
            layer_artifacts[L] = (bz["dims"], bz["thr"], blob, st)
            print(f"  L{L}->L{L+1}: loaded cached ({st['n_rules']} rules, {len(blob)}B)", flush=True)
        else:
            tasks.append((
                L, L + 1, args.work, args.min_purity, args.max_islands,
                args.min_support, args.max_train_rows, args.max_seeds,
                args.train_frac,
            ))

    if tasks:
        print(f"Extracting prefetch islands for {len(tasks)} transitions (workers={args.workers})...", flush=True)
        if args.workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_extract_one_layer, t) for t in tasks]
                for fut in as_completed(futs):
                    L, dims, thr, blob, st = fut.result()
                    layer_artifacts[L] = (dims, thr, blob, st)
                    np.savez(
                        os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.npz"),
                        dims=dims, thr=thr,
                    )
                    with open(os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.exdr"), "wb") as f:
                        f.write(blob)
                    with open(os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.json"), "w", encoding="utf-8") as f:
                        json.dump(st, f, indent=2)
                    print(
                        f"  L{L}->L{L+1}: {st['n_rules']} rules, "
                        f"care={st['mean_care_bits']:.1f}b, {len(blob)}B ({st['elapsed_s']}s) "
                        f"[{len(layer_artifacts)}/{args.n_layers - 1}]",
                        flush=True,
                    )
        else:
            for t in tasks:
                L, dims, thr, blob, st = _extract_one_layer(t)
                layer_artifacts[L] = (dims, thr, blob, st)
                np.savez(
                    os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.npz"),
                    dims=dims, thr=thr,
                )
                with open(os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.exdr"), "wb") as f:
                    f.write(blob)
                with open(os.path.join(args.cache_dir, f"L{L}_p{args.min_purity:.2f}.json"), "w", encoding="utf-8") as f:
                    json.dump(st, f, indent=2)
                print(
                    f"  L{L}->L{L+1}: {st['n_rules']} rules, "
                    f"care={st['mean_care_bits']:.1f}b, {len(blob)}B ({st['elapsed_s']}s)",
                    flush=True,
                )

    total_rules = sum(v[3]["n_rules"] for v in layer_artifacts.values())
    total_bytes = sum(len(v[2]) for v in layer_artifacts.values())
    print(
        f"Total prefetch index: {len(layer_artifacts)} layers, "
        f"{total_rules} islands, {total_bytes / 1024:.1f} KB",
        flush=True,
    )

    from gguf import GGUFReader, GGUFValueType, GGUFWriter

    print(f"Writing lossless GGUF {args.out} from {args.src}...", flush=True)
    reader = GGUFReader(args.src)
    arch = reader.get_field("general.architecture").parts[-1].tobytes().decode("utf-8")
    writer = GGUFWriter(args.out, arch)

    for field_name, field in reader.fields.items():
        if field_name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            writer.add_key_value(
                field_name, field.contents(), GGUFValueType.ARRAY,
                sub_type=field.types[1],
            )
        elif vtype == GGUFValueType.STRING:
            writer.add_string(field_name, field.contents())
        else:
            writer.add_key_value(field_name, field.contents(), vtype)

    # Copy all original tensors verbatim (skip any pre-existing .exactor. tensors)
    for tensor in reader.tensors:
        if ".exactor." in tensor.name:
            continue
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)

    # Inject cross-layer prefetch index tensors for L = 0..14
    for L in sorted(layer_artifacts):
        dims, thr, blob, st = layer_artifacts[L]
        writer.add_tensor(f"blk.{L}.exactor.dims", dims.astype(np.int32))
        writer.add_tensor(f"blk.{L}.exactor.thresholds", thr.astype(np.float32))
        writer.add_tensor(
            f"blk.{L}.exactor.rules",
            np.frombuffer(blob, dtype=np.int8).copy(),
        )
        meta = {
            "mode": "prefetch",
            "feature_mode": "hybrid_128",
            "src_layer": L,
            "target_layer": L + 1,
            "n_bits": 128,
            "min_purity": args.min_purity,
            "n_rules": st["n_rules"],
            "mean_care_bits": st["mean_care_bits"],
        }
        writer.add_tensor(
            f"blk.{L}.exactor.meta",
            np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.int8).copy(),
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    in_sz = os.path.getsize(args.src)
    out_sz = os.path.getsize(args.out)
    print(
        f"Done in {time.time() - t_all:.1f}s: {args.out} "
        f"({out_sz / 1e9:.4f} GB, delta=+{(out_sz - in_sz) / 1024:.1f} KB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
