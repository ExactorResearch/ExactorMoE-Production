#!/usr/bin/env python3
"""Reconstruct MoE router top-k labels from captured hidden states.

The streaming collector saved the gate input (post-ffn_norm hidden states)
to `work/cap_L{L}_hidden.f32` but not the top-k ids/weights. The router is a
plain linear layer `ffn_gate_inp` (F32, [n_experts, hidden]) followed by
softmax + top-k, so labels can be recomputed exactly:

    logits = H @ W.T ; probs = softmax(logits) ; ids = argtopk(probs)

Outputs per layer:
    work/cap_L{L}_topk_ids.i8    (n_tokens, top_k) int8
    work/cap_L{L}_topk_probs.f16 (n_tokens, top_k) float16
    work/cap_L{L}_router_probs.f16 optional full probs if --save-all-probs

Also validates reconstruction by comparing per-expert usage against the
`expert_usage` stored in the distilled GGUF `exactor.meta` tensor.

Usage:
    python scripts/reconstruct_labels.py \
        --gguf models/olmoe-1b-7b-0924-q4_k_m.gguf \
        --meta-gguf models/olmoe-distilled-v2.gguf \
        --work work --top-k 8 --layers 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def _read_gate_weight(gguf_path: str, layer: int) -> np.ndarray:
    from gguf import GGUFReader

    name = f"blk.{layer}.ffn_gate_inp.weight"
    reader = GGUFReader(gguf_path)
    for t in reader.tensors:
        if t.name == name:
            w = np.asarray(t.data, dtype=np.float32)
            # GGUF stores (out_features, in_features) for this linear
            return w
    raise KeyError(f"{name} not found in {gguf_path}")


def _meta_usage(meta_gguf: str, layer: int) -> dict | None:
    from gguf import GGUFReader

    name = f"blk.{layer}.exactor.meta"
    reader = GGUFReader(meta_gguf)
    for t in reader.tensors:
        if t.name == name:
            meta = json.loads(bytes(t.data.tobytes()).decode("utf-8"))
            return meta.get("stats", {}).get("expert_usage")
    return None


def reconstruct_layer(
    hidden_path: str,
    W: np.ndarray,
    top_k: int,
    chunk: int = 16384,
    ids_out: str | None = None,
    probs_out: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (topk_ids int64 [n,k], topk_probs float32 [n,k], usage [n_exp])."""
    hidden_dim = W.shape[1]
    n = os.path.getsize(hidden_path) // (4 * hidden_dim)
    H = np.memmap(hidden_path, dtype=np.float32, mode="r", shape=(n, hidden_dim))
    W = np.ascontiguousarray(W.T)  # (hidden, n_exp) for H @ W
    n_exp = W.shape[1]
    ids = np.empty((n, top_k), dtype=np.int64)
    probs = np.empty((n, top_k), dtype=np.float32)
    usage = np.zeros(n_exp, dtype=np.int64)

    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        X = np.asarray(H[lo:hi])
        logits = X @ W
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        # argtopk without full sort
        part = np.argpartition(-logits, top_k, axis=1)[:, :top_k]
        part_probs = np.take_along_axis(logits, part, axis=1)
        order = np.argsort(-part_probs, axis=1)
        ids[lo:hi] = np.take_along_axis(part, order, axis=1)
        probs[lo:hi] = np.take_along_axis(part_probs, order, axis=1)
        np.add.at(usage, ids[lo:hi].ravel(), 1)
        if (lo // chunk) % 8 == 0:
            print(f"    rows {lo}/{n}", flush=True)

    if ids_out:
        np.asarray(ids, dtype=np.int8).tofile(ids_out + ".raw")
        # memmap-friendly shape file via .npy-like header not needed; keep raw
    if probs_out:
        probs.astype(np.float16).tofile(probs_out + ".raw")
    return ids, probs, usage


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="original GGUF (has ffn_gate_inp)")
    ap.add_argument("--meta-gguf", default="", help="distilled GGUF for usage validation")
    ap.add_argument("--work", default="work")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--layers", default="", help="comma list (default all with hidden files)")
    ap.add_argument("--chunk", type=int, default=16384)
    args = ap.parse_args()

    hidden_files = sorted(
        f for f in os.listdir(args.work) if f.startswith("cap_L") and f.endswith("_hidden.f32")
    )
    if args.layers:
        wanted = {int(x) for x in args.layers.split(",")}
        hidden_files = [f for f in hidden_files if int(f.split("_")[1][1:]) in wanted]

    # hidden dim from the first file size / 4 / n_rows is unknown; infer dim
    # from the gate weight (in_features) instead.
    print(f"{len(hidden_files)} layer captures in {args.work}")
    for fname in hidden_files:
        layer = int(fname.split("_")[1][1:])
        hpath = os.path.join(args.work, fname)
        W0 = _read_gate_weight(args.gguf, layer)
        hidden_dim = W0.shape[1]
        nbytes = os.path.getsize(hpath)
        n = nbytes // (4 * hidden_dim)
        H = np.memmap(hpath, dtype=np.float32, mode="r", shape=(n, hidden_dim))
        print(f"layer {layer}: hidden {n}x{hidden_dim}")
        W = W0
        print(f"  gate weight {W.shape}")
        ids_path = os.path.join(args.work, f"cap_L{layer}_topk_ids")
        probs_path = os.path.join(args.work, f"cap_L{layer}_topk_probs")
        ids, probs, usage = reconstruct_layer(
            hpath, W, args.top_k, chunk=args.chunk,
            ids_out=ids_path, probs_out=probs_path,
        )
        # store shapes for downstream consumers
        np.save(ids_path + "_shape.npy", np.array([n, args.top_k], dtype=np.int64))
        np.save(probs_path + "_shape.npy", np.array([n, args.top_k], dtype=np.int64))
        np.save(os.path.join(args.work, f"cap_L{layer}_usage.npy"), usage)

        if args.meta_gguf:
            ref = _meta_usage(args.meta_gguf, layer)
            if ref:
                ref_arr = np.zeros_like(usage, dtype=np.float64)
                for k, v in ref.items():
                    ref_arr[int(k)] = float(v)
                if ref_arr.sum() > 0:
                    ref_arr /= ref_arr.sum()
                cur = usage.astype(np.float64)
                cur /= cur.sum()
                # usage in meta counts selected-expert occurrences over tokens
                l1 = np.abs(cur - ref_arr).sum()
                print(f"  usage L1 vs meta: {l1:.4f}  (0=perfect)")
        print(f"  saved {ids_path}.raw / {probs_path}.raw  usage_top: {usage.max()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
