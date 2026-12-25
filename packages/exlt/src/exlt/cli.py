"""Command-line interface for exlt-v2 (train, inspect, bench, eval)."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .bench import format_markdown_report, run_full_benchmark
from .core import compute_calibration_metrics, load_exlt, to_multihot
from .domains import format_cross_domain_markdown, run_cross_domain_benchmarks
from .mct1 import load_raw_capture_dir, parse_mct1, train_from_layer_ids


def _cmd_train(args: argparse.Namespace) -> int:
    t0 = time.time()
    if args.mct1:
        n_layers, n_experts, top_k, layer_ids = parse_mct1(args.mct1)
    else:
        n_layers, n_experts, top_k = args.n_layers, args.n_experts, args.top_k
        layer_ids = load_raw_capture_dir(args.raw_dir, n_layers=n_layers, top_k=top_k)

    res = train_from_layer_ids(
        layer_ids=layer_ids,
        n_layers=n_layers,
        n_experts=n_experts,
        out_dir=args.out_dir,
        lam=args.lam,
        steps=args.steps,
        workers=args.workers,
    )
    tot_kb = sum(r["bytes"] for r in res) / 1024.0
    print(
        f"EXLT v2: trained {len(res)} sidecars (layers={n_layers}, experts={n_experts}, top_k={top_k}) "
        f"-> {tot_kb:.1f} KB in {time.time() - t0:.1f}s"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    sc = load_exlt(args.path)
    info = sc.summary()
    if args.json:
        print(json.dumps({"path": args.path, **info}, indent=2))
    else:
        print(
            f"{args.path}: version=v{info['version']}, shape={info['n_inputs']}->{info['n_outputs']} "
            f"({info['history_layers']}L), scale={info['scale']:.6f}, size={info['size_kb']} KB "
            f"({info['compression_vs_fp32']}x vs fp32), zeros={info['zero_weight_pct']}%"
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.domains:
        rows = run_cross_domain_benchmarks()
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_cross_domain_markdown(rows))
        return 0

    rep = run_full_benchmark(
        sidecar_path=args.sidecar or None,
        n_tokens=args.tokens,
        min_conf=args.conf,
        hot_conf=args.hot_conf,
        budget=args.budget,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_markdown_report(rep))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.mct1:
        n_layers, n_experts, top_k, layer_ids = parse_mct1(args.mct1)
    else:
        n_layers, n_experts, top_k = args.n_layers, args.n_experts, args.top_k
        layer_ids = load_raw_capture_dir(args.raw_dir, n_layers=n_layers, top_k=top_k)

    sidecar_dir = Path(args.sidecars)
    metrics_list = []
    for L in range(n_layers - 1):
        p = sidecar_dir / f"L{L}.exlt"
        if not p.exists() or L not in layer_ids or (L + 1) not in layer_ids:
            continue
        sc = load_exlt(p)
        ids_l = layer_ids[L]
        ids_p1 = layer_ids[L + 1]
        ids_m1 = layer_ids.get(L - 1) if sc.n_history_layers >= 2 else None
        ids_m2 = layer_ids.get(L - 2) if sc.n_history_layers >= 3 else None

        n = min(len(ids_l), len(ids_p1))
        if ids_m1 is not None:
            n = min(n, len(ids_m1))
        if ids_m2 is not None:
            n = min(n, len(ids_m2))
        start = int(n * args.skip_prefix)
        xs = [to_multihot(ids_l[start:n], n_experts)]
        if ids_m1 is not None:
            xs.append(to_multihot(ids_m1[start:n], n_experts))
        if ids_m2 is not None:
            xs.append(to_multihot(ids_m2[start:n], n_experts))
        X = np.hstack(xs)
        Y = to_multihot(ids_p1[start:n], n_experts)
        W = sc.scale * sc.weights_q.astype(np.float32)
        logits = np.clip(sc.bias + X @ W, -15.0, 15.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        m = compute_calibration_metrics(probs, Y, min_conf=args.conf, hot_conf=args.hot_conf, budget=args.budget)
        metrics_list.append(asdict(m))

    if not metrics_list:
        raise RuntimeError(f"No matching L*.exlt files found in {sidecar_dir}")

    keys = ("precision", "recall", "f1", "topb_precision", "topb_recall", "hot_precision", "ocean_skip_pct", "ece", "brier_score", "io_amp")
    mean = {k: round(float(np.mean([m[k] for m in metrics_list])), 4) for k in keys}
    print(json.dumps({"layers_evaluated": len(metrics_list), "mean": mean}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="exlt", description="EXLT v2 — Continuous Certainty Islands CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train L*.exlt sidecars from an MCT1 trace or raw capture dir")
    src = tr.add_mutually_exclusive_group(required=True)
    src.add_argument("--mct1", help="Path to llama.cpp LLAMA_MOE_CACHE_TRACE MCT1 file")
    src.add_argument("--raw-dir", help="Path to directory with cap_L*_topk_ids.raw")
    tr.add_argument("--out-dir", required=True, help="Output directory for L*.exlt files")
    tr.add_argument("--n-layers", type=int, default=48)
    tr.add_argument("--n-experts", type=int, default=128)
    tr.add_argument("--top-k", type=int, default=8)
    tr.add_argument("--lam", type=float, default=4.0)
    tr.add_argument("--steps", type=int, default=80)
    tr.add_argument("--workers", type=int, default=4)

    ins = sub.add_parser("inspect", help="Inspect an .exlt sidecar file")
    ins.add_argument("path", help="Path to L*.exlt file")
    ins.add_argument("--json", action="store_true", help="Output JSON")

    bn = sub.add_parser("bench", help="Run EXLT v2 latency, quantization, baseline & cross-domain benchmarks")
    bn.add_argument("--domains", action="store_true", help="Run non-LLM cross-domain benchmark suite (NVMe, CDN, Fraud, RecSys, Real Code)")
    bn.add_argument("--sidecar", default="", help="Optional real L*.exlt sidecar for latency microbenchmark")
    bn.add_argument("--tokens", type=int, default=4000, help="Synthetic routing trace length")
    bn.add_argument("--conf", type=float, default=0.65, help="PCIe Certainty Island threshold")
    bn.add_argument("--hot-conf", type=float, default=0.70, help="Hotness Guard threshold")
    bn.add_argument("--budget", type=int, default=2, help="Top-B prefetch budget")
    bn.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    bn.add_argument("--json-out", default="", help="Save full JSON report to file")

    ev = sub.add_parser("eval", help="Evaluate trained L*.exlt sidecars against a routing trace")
    ev_src = ev.add_mutually_exclusive_group(required=True)
    ev_src.add_argument("--mct1", help="Path to MCT1 trace")
    ev_src.add_argument("--raw-dir", help="Path to cap_L*_topk_ids.raw directory")
    ev.add_argument("--sidecars", required=True, help="Directory containing L*.exlt files")
    ev.add_argument("--n-layers", type=int, default=48)
    ev.add_argument("--n-experts", type=int, default=128)
    ev.add_argument("--top-k", type=int, default=8)
    ev.add_argument("--skip-prefix", type=float, default=0.8, help="Evaluate only tail after fraction (default 0.8)")
    ev.add_argument("--conf", type=float, default=0.65)
    ev.add_argument("--hot-conf", type=float, default=0.70)
    ev.add_argument("--budget", type=int, default=2)

    args = ap.parse_args(argv)
    if args.cmd == "train":
        return _cmd_train(args)
    if args.cmd == "inspect":
        return _cmd_inspect(args)
    if args.cmd == "bench":
        return _cmd_bench(args)
    if args.cmd == "eval":
        return _cmd_eval(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
