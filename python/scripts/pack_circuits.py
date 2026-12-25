#!/usr/bin/env python3
"""Module 2 CLI: Pack GGUF MoE experts in circuit-defragmented EXCP v1 order.

Also supports `--bench-io` to measure physical unbuffered cold-read speedup
(`FILE_FLAG_NO_BUFFERING` on Windows) comparing scattered GGUF reads (3*k
seeks) vs contiguous circuit-packed EXCP reads on the same disk.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
_GGUF_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")
)
if os.path.isdir(_GGUF_PY) and _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

from exactor_distill.circuit_pack import (  # noqa: E402
    EXCP_ENTRY,
    EXCP_HEADER,
    pack_gguf_circuits,
)


def _bench_unbuffered_disk(gguf_path: str, excp_path: str, work_dir: str, n_steps: int = 40):
    """Compare real cold unbuffered SSD reads: scattered GGUF vs contiguous EXCP."""
    from gguf import GGUFReader

    with open(excp_path, "rb") as f:
        magic, ver, n_layers, n_experts, tbl_off, _ = EXCP_HEADER.unpack(f.read(EXCP_HEADER.size))
        assert magic == b"EXCP" and ver == 1
        f.seek(tbl_off)
        raw_tbl = f.read(n_layers * n_experts * EXCP_ENTRY.size)
    entries = [EXCP_ENTRY.unpack_from(raw_tbl, i * EXCP_ENTRY.size) for i in range(n_layers * n_experts)]

    # Load real expert byte offsets from GGUF
    reader = GGUFReader(gguf_path)
    tensors = {t.name: t for t in reader.tensors}
    gguf_spans = {}
    for L in range(n_layers):
        tg = tensors[f"blk.{L}.ffn_gate_exps.weight"]
        tu = tensors[f"blk.{L}.ffn_up_exps.weight"]
        td = tensors[f"blk.{L}.ffn_down_exps.weight"]
        gguf_spans[L] = (
            (int(tg.data_offset), tg.data.nbytes // n_experts),
            (int(tu.data_offset), tu.data.nbytes // n_experts),
            (int(td.data_offset), td.data.nbytes // n_experts),
        )

    # Pick real top-4 co-activated experts from layer L%n_layers captures
    steps = []
    for s in range(n_steps):
        L = s % n_layers
        ipath = os.path.join(work_dir, f"cap_L{L}_topk_ids.raw")
        arr = np.fromfile(ipath, dtype=np.int8)
        n_tok = len(arr) // 8
        row = arr[: n_tok * 8].reshape(n_tok, 8)[(s * 17) % n_tok]
        steps.append((L, [int(x) for x in row[:4]]))

    if os.name != "nt":
        print("Unbuffered Windows benchmark skipped on non-Windows.")
        return

    k32 = ctypes.windll.kernel32
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    INVALID_HANDLE = ctypes.c_void_p(-1).value

    def _open_unbuf(path: str):
        h = k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None)
        if h == INVALID_HANDLE:
            raise OSError(f"CreateFileW failed for {path}")
        return h

    buf = (ctypes.c_char * (16 * 1024 * 1024))()
    read_n = ctypes.c_uint32()

    def _read_span(h, off: int, sz: int):
        # Align to 4KB sector for FILE_FLAG_NO_BUFFERING
        a_off = (off // 4096) * 4096
        a_end = ((off + sz + 4095) // 4096) * 4096
        a_len = a_end - a_off
        lo = ctypes.c_long(a_off & 0xFFFFFFFF)
        hi = ctypes.c_long((a_off >> 32) & 0xFFFFFFFF)
        k32.SetFilePointer(h, lo, ctypes.byref(hi), 0)
        k32.ReadFile(h, buf, a_len, ctypes.byref(read_n), None)

    # 1. Scattered GGUF (3 seeks per expert = 12 seeks/step)
    hg = _open_unbuf(gguf_path)
    t0 = time.perf_counter()
    g_reads = 0
    for L, exps in steps:
        (og, sg), (ou, su), (od, sd) = gguf_spans[L]
        for e in exps:
            _read_span(hg, og + e * sg, sg)
            _read_span(hg, ou + e * su, su)
            _read_span(hg, od + e * sd, sd)
            g_reads += 3
    dt_gguf = time.perf_counter() - t0
    k32.CloseHandle(hg)

    # 2. Contiguous circuit-packed EXCP (coalesced adjacent ranges)
    he = _open_unbuf(excp_path)
    t0 = time.perf_counter()
    e_reads = 0
    for L, exps in steps:
        spans = []
        for e in exps:
            off, _, _, _, tb = entries[L * n_experts + e]
            spans.append((off, tb))
        spans.sort()
        merged = []
        for off, tb in spans:
            if merged and off <= merged[-1][0] + merged[-1][1]:
                end = max(merged[-1][0] + merged[-1][1], off + tb)
                merged[-1] = (merged[-1][0], end - merged[-1][0])
            else:
                merged.append((off, tb))
        for off, tb in merged:
            _read_span(he, off, tb)
            e_reads += 1
    dt_excp = time.perf_counter() - t0
    k32.CloseHandle(he)

    print(f"\n=== COLD UNBUFFERED DISK BENCHMARK ({n_steps} steps x 4 experts) ===")
    print(f"  Scattered GGUF : {dt_gguf*1000:.1f} ms ({g_reads} disk reads, {dt_gguf*1000/n_steps:.2f} ms/step)")
    print(f"  Circuit EXCP   : {dt_excp*1000:.1f} ms ({e_reads} disk reads, {dt_excp*1000/n_steps:.2f} ms/step)")
    print(f"  Speedup        : {dt_gguf/max(dt_excp,1e-9):.2f}x faster ({g_reads} -> {e_reads} I/O ops)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sidecar-dir", default="")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--bench-io", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()

    if not args.bench_only:
        t0 = time.time()
        st = pack_gguf_circuits(
            args.gguf, args.work, args.out,
            sidecar_dir=args.sidecar_dir or None,
            top_k=args.top_k, max_layers=args.max_layers,
        )
        print(
            f"Packed {args.out}: {st.n_layers} layers x {st.n_experts} experts = "
            f"{st.total_bytes/1e9:.3f} GB in {time.time()-t0:.1f}s\n"
            f"  Circuit locality: mean_dist {st.mean_dist_orig:.2f} -> {st.mean_dist_circuit:.2f} slots | "
            f"adj(<=2) {100*st.adj_frac_orig:.1f}% -> {100*st.adj_frac_circuit:.1f}%"
        )

    if args.bench_io or args.bench_only:
        _bench_unbuffered_disk(args.gguf, args.out, args.work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
