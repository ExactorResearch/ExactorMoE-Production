#!/usr/bin/env python3
"""Cross-domain showcase: EXLT v2 beyond LLMs.

Runs Continuous Certainty Islands across 5 non-LLM domains:
  1. NVMe / Database B-Tree Page Prefetching (128 -> 128)
  2. Edge CDN & Microservice API Cache Pre-warming (96 -> 96)
  3. Real-Time FinTech / Cyber Alert Triage (rectangular 384 -> 32)
  4. High-Throughput RecSys Embedding Shard Prefetch (rectangular 384 -> 64)
  5. Real Python Stdlib Symbol-Cache Stream (real non-LLM sequential code data)
"""

from __future__ import annotations

from exlt import format_cross_domain_markdown, run_cross_domain_benchmarks


def main() -> None:
    rows = run_cross_domain_benchmarks()
    print(format_cross_domain_markdown(rows))
    print("\nPer-domain Hotness Guard & Calibration Details:")
    for r in rows:
        mk = r["metrics"]["markov_1"]
        ex = r["metrics"]["exlt_3step"]
        qd = r["quantization_delta"]
        print(
            f"  - {r['name']:18s}: EXLT v2 HotGuard Prec={ex['hot_precision']:5.1f}%, "
            f"IO_Amp={ex['io_amp']:.3f} (vs Markov-1 {mk['io_amp']:.3f}), "
            f"int8 mean |dp|={qd['mean_abs_prob_diff']:.5f}"
        )


if __name__ == "__main__":
    main()
