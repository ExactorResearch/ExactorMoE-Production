#!/usr/bin/env python3
"""POC: island rules vs EXACTOR ESOP re-synthesis on real router data.

For one MoE layer + one expert:
  1. Rebuild the 128-bit binarized activation patterns for all captured tokens.
  2. Existing artifact: certainty-island cubes (work/islands128_L{L}_cubes.npz).
  3. New artifact: EXACTOR ESOP cover synthesized from the SAME positive
     minterms (train split only, mirroring island training).
  4. Evaluate both on ALL captured tokens (vectorized bitwise) and report:
     rule counts, coverage/precision vs ground-truth top-k, and
     island-vs-ESOP decision agreement.

Usage:
    python scripts/poc_islands_esop.py --work work --layer 0 \
        --worker ../exactor-core-v128-GPU/target/release/exactor_worker.exe
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.islands import (  # noqa: E402
    _bits_to_u64,
    _cube_contains,
    load_layer_inputs,
)

N_BITS = 128
CHUNK = 8192


def binarize_all(H, dims, thr):
    """(N,2048) memmap -> (lo,hi) u64 arrays of 128-bit patterns."""
    n = H.shape[0]
    lo = np.empty(n, dtype=np.uint64)
    hi = np.empty(n, dtype=np.uint64)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        bits = (H[s:e][:, dims] >= thr).astype(np.uint8)
        l, h = _bits_to_u64(bits)
        lo[s:e] = l
        hi[s:e] = h
    return lo, hi


def mask_to_minterm(lo: int, hi: int) -> str:
    """128-bit pattern -> minterm string in worker convention (MSB-first):
    char[0] = var 127, char[127] = var 0; var i = bit i of lo/hi lanes."""
    chars = []
    for v in range(N_BITS - 1, -1, -1):
        if v < 64:
            bit = (lo >> v) & 1
        else:
            bit = (hi >> (v - 64)) & 1
        chars.append("1" if bit else "0")
    return "".join(chars)


def load_islands(cubes_path: str, expert_key: str):
    z = np.load(cubes_path)
    arr = z[expert_key]  # (n_rules, 6) u64: care_lo,care_hi,val_lo,val_hi,sup,tok_sup
    return arr


def island_fired(lo, hi, cubes) -> np.ndarray:
    m = np.zeros(len(lo), dtype=bool)
    for row in cubes:
        care_lo, care_hi, val_lo, val_hi = (int(x) for x in row[:4])
        m |= _cube_contains(lo, hi, care_lo, care_hi, val_lo, val_hi)
    return m


# ---------- ESOP cover parsing/eval ----------

def parse_cover(path: str):
    """Return list of terms; each term = list of ('lit', var, val) / ('xor', mask_lo, mask_hi, parity)."""
    terms = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            assert line.startswith("T")
            facs = []
            for tok in line[1:].split():
                if tok.startswith("v"):
                    var, val = tok[1:].split("=")
                    facs.append(("lit", int(var), int(val)))
                elif tok.startswith("x"):
                    lhs, par = tok[1:].split("=")
                    mlo = mhi = 0
                    for v in lhs.split("^"):
                        v = int(v)
                        if v < 64:
                            mlo |= 1 << v
                        else:
                            mhi |= 1 << (v - 64)
                    facs.append(("xor", mlo, mhi, int(par)))
                else:
                    raise ValueError(f"bad factor {tok!r}")
            terms.append(facs)
    return terms


def popcount64(a: np.ndarray) -> np.ndarray:
    try:
        return np.bitwise_count(a)
    except AttributeError:
        tbl = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        b = a.view(np.uint8).reshape(a.shape[0], 8)
        return tbl[b].sum(axis=1).astype(np.uint64)


def eval_term(lo, hi, facs) -> np.ndarray:
    m = np.ones(len(lo), dtype=bool)
    for f in facs:
        if f[0] == "lit":
            _, var, val = f
            if var < 64:
                bit = ((lo >> np.uint64(var)) & np.uint64(1)).astype(bool)
            else:
                bit = ((hi >> np.uint64(var - 64)) & np.uint64(1)).astype(bool)
            m &= bit == bool(val)
        else:
            _, mlo, mhi, par = f
            pc = popcount64(lo & np.uint64(mlo)) + popcount64(hi & np.uint64(mhi))
            m &= ((pc & 1).astype(np.uint64) == np.uint64(par))
        if not m.any():
            break
    return m


def esop_fired(lo, hi, terms, max_rows=None) -> np.ndarray:
    n = len(lo) if max_rows is None else min(len(lo), max_rows)
    out = np.zeros(n, dtype=bool)
    lo_s, hi_s = lo[:n], hi[:n]
    for facs in terms:
        out |= eval_term(lo_s, hi_s, facs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--worker",
                    default="../exactor-core-v128-GPU/target/release/exactor_worker.exe")
    ap.add_argument("--expert", type=int, default=None,
                    help="original expert id; default = first key in cubes npz")
    ap.add_argument("--eval-rows", type=int, default=40000,
                    help="cap rows for ESOP eval (speed)")
    args = ap.parse_args()

    L = args.layer
    t0 = time.time()

    H, ids, _ = load_layer_inputs(args.work, L)
    nb = np.load(os.path.join(args.work, f"binary128_L{L}.npz"))
    dims, thr = nb["selected_dims"].astype(np.int64), nb["thresholds"].astype(np.float32)

    print(f"[1/6] binarizing {H.shape[0]} tokens -> {N_BITS} bits ...", flush=True)
    z_lo, z_hi = binarize_all(H, dims, thr)
    n = len(z_lo)
    print(f"      done ({time.time()-t0:.0f}s)")

    cubes_path = os.path.join(args.work, f"islands128_L{L}_cubes.npz")
    zc = np.load(cubes_path)
    ekey = f"e{args.expert}" if args.expert is not None else zc.files[0]
    cubes = load_islands(cubes_path, ekey)
    e = int(ekey[1:])
    print(f"[2/6] expert {e}: {len(cubes)} island rules")

    y = (ids == e).any(axis=1)
    train_mask = (np.arange(n) % 5) != 0
    held_mask = ~train_mask
    print(f"      positives: {int(y.sum())} tokens "
          f"(train {int((train_mask & y).sum())}, held {int((held_mask & y).sum())})")

    # unique positive minterms on train split
    pos_idx = np.where(train_mask & y)[0]
    key = np.stack([z_lo[pos_idx], z_hi[pos_idx]], axis=1).view(
        np.dtype((np.void, 16))).ravel()
    uniq = np.unique(key)
    uv = uniq.view(np.uint64).reshape(-1, 2)
    print(f"[3/6] {len(uv)} unique positive minterms -> minterms file", flush=True)

    mt_path = os.path.join(args.work, f"poc_L{L}_e{e}_minterms.txt")
    with open(mt_path, "w") as f:
        for lo, hi in uv:
            f.write(mask_to_minterm(int(lo), int(hi)) + "\n")

    cover_path = os.path.join(args.work, f"poc_L{L}_e{e}_cover.esop")
    job = {"id": f"poc-L{L}-e{e}", "type": "minterms", "vars": N_BITS,
           "minterms_file": mt_path, "cover_file": cover_path}
    job_path = os.path.join(args.work, f"poc_L{L}_e{e}_job.json")
    with open(job_path, "w") as f:
        json.dump(job, f)

    print(f"[4/6] running exactor_worker ({len(uv)} minterms, 128 vars) ...",
          flush=True)
    tw = time.time()
    proc = subprocess.run(
        [args.worker, "enterprise"],
        input=json.dumps(job) + "\n",
        capture_output=True, text=True, timeout=7200,
    )
    print(f"      worker done in {time.time()-tw:.0f}s rc={proc.returncode}")
    for ln in proc.stdout.strip().splitlines():
        print("      result:", ln)
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        return 1

    terms = parse_cover(cover_path)
    print(f"[5/6] ESOP cover: {len(terms)} terms "
          f"(islands had {len(cubes)} rules)")

    # evaluation masks
    print(f"[6/6] evaluating on {n} tokens (ESOP capped at {args.eval_rows}) ...",
          flush=True)
    isl_pred = island_fired(z_lo, z_hi, cubes)

    # ESOP eval on a deterministic subset: all heldout + train sample
    eval_idx = np.concatenate([
        np.where(held_mask)[0],
        np.where(train_mask)[0][:: max(1, int(train_mask.sum() / args.eval_rows))],
    ])
    eval_idx = np.unique(eval_idx)[: args.eval_rows + int(held_mask.sum())]
    te = time.time()
    esop_sub = esop_fired(z_lo[eval_idx], z_hi[eval_idx], terms)
    print(f"      ESOP eval done ({time.time()-te:.0f}s, {len(eval_idx)} rows)")

    # align: esop only evaluated on eval_idx
    isl_sub = isl_pred[eval_idx]
    y_sub = y[eval_idx]
    held_sub = held_mask[eval_idx]

    def prf(pred, truth):
        tp = int((pred & truth).sum())
        fp = int((pred & ~truth).sum())
        fn = int((~pred & truth).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return prec, rec, tp, fp, fn

    ip, ir, *_ = prf(isl_sub, y_sub)
    ep, er, *_ = prf(esop_sub, y_sub)
    agree = float((isl_sub == esop_sub).mean())

    print("\n===== POC RESULT =====")
    print(f"layer {L} expert {e} | tokens {n} | vars {N_BITS}")
    print(f"island rules : {len(cubes)}")
    print(f"esop terms   : {len(terms)}  (worker: see result line)")
    print(f"island  prec/rec vs top-k : {ip:.3f} / {ir:.3f}")
    print(f"esop    prec/rec vs top-k : {ep:.3f} / {er:.3f}")
    print(f"island-vs-esop agreement   : {agree:.4f}")
    print(f"heldout rows evaluated     : {int(held_sub.sum())}")
    print(f"elapsed total              : {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
