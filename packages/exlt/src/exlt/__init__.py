"""EXLT v2: Continuous Certainty Islands via int8 Calibrated Logistic Transitions."""

from .baselines import Markov1Baseline, StaticHotBaseline, evaluate_baselines
from .bench import (
    bench_latency,
    format_markdown_report,
    generate_synthetic_moe_trace,
    run_full_benchmark,
)
from .domains import (
    DomainDataset,
    benchmark_domain,
    format_cross_domain_markdown,
    make_cdn_api_dataset,
    make_fraud_triage_dataset,
    make_real_code_stream_dataset,
    make_recsys_shards_dataset,
    make_storage_nvme_dataset,
    run_cross_domain_benchmarks,
)
from .core import (
    EXLT_MAGIC,
    EXLT_VERSION,
    CalibrationMetrics,
    ContinuousCertaintyPredictor,
    ExltSidecar,
    IslandPrediction,
    compute_calibration_metrics,
    fit_logistic,
    load_exlt,
    logit_threshold,
    pack_exlt,
    to_multihot,
)
from .mct1 import load_raw_capture_dir, parse_mct1, train_from_layer_ids, train_from_mct1
from .native import native_available
from .real import BoxIsland, RealCertaintyPredictor, RealPredictionExplanation

__version__ = "0.1.0"

__all__ = [
    "EXLT_MAGIC",
    "EXLT_VERSION",
    "BoxIsland",
    "CalibrationMetrics",
    "ContinuousCertaintyPredictor",
    "DomainDataset",
    "ExltSidecar",
    "IslandPrediction",
    "Markov1Baseline",
    "RealCertaintyPredictor",
    "RealPredictionExplanation",
    "StaticHotBaseline",
    "bench_latency",
    "benchmark_domain",
    "compute_calibration_metrics",
    "evaluate_baselines",
    "fit_logistic",
    "format_cross_domain_markdown",
    "format_markdown_report",
    "generate_synthetic_moe_trace",
    "load_exlt",
    "load_raw_capture_dir",
    "logit_threshold",
    "make_cdn_api_dataset",
    "make_fraud_triage_dataset",
    "make_real_code_stream_dataset",
    "make_recsys_shards_dataset",
    "make_storage_nvme_dataset",
    "native_available",
    "pack_exlt",
    "parse_mct1",
    "run_cross_domain_benchmarks",
    "run_full_benchmark",
    "to_multihot",
    "train_from_layer_ids",
    "train_from_mct1",
]
