"""Comprehensive test suite for exlt-v2 (core, C99 native parity, MCT1, baselines, CLI)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from exlt import (
    ContinuousCertaintyPredictor,
    ExltSidecar,
    RealCertaintyPredictor,
    benchmark_domain,
    evaluate_baselines,
    generate_synthetic_moe_trace,
    load_exlt,
    logit_threshold,
    make_fraud_triage_dataset,
    make_real_code_stream_dataset,
    native_available,
    parse_mct1,
    run_full_benchmark,
    to_multihot,
    train_from_mct1,
)
from exlt.cli import main as cli_main


def _write_temp_mct1(path: Path, n_tokens: int = 240, n_experts: int = 32, top_k: int = 4) -> None:
    ids0, ids1, ids2, ids3 = generate_synthetic_moe_trace(
        n_tokens=n_tokens, n_experts=n_experts, top_k=top_k, seed=11
    )
    layers_data = [ids0, ids1, ids2, ids3]
    n_layer = len(layers_data)
    with open(path, "wb") as f:
        f.write(b"MCT1")
        f.write(struct.pack("<III", n_layer, top_k, 1))
        f.write(struct.pack("<III", 0, n_experts, n_layer))
        f.write(struct.pack(f"<{n_layer}I", *range(n_layer)))
        f.write(struct.pack("<ddQQQI", 1.0, 1.0, 0, 0, 32, 1))
        f.write(struct.pack("<Q", 1024 * 1024))
        for t in range(n_tokens):
            for il in range(n_layer):
                row = layers_data[il][t].astype(np.int32)
                f.write(struct.pack("<iii", il, top_k, top_k))
                f.write(row.tobytes())


def test_fit_save_load_zones_and_cutoff_equivalence(tmp_path: Path):
    ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(
        n_tokens=600, n_experts=32, top_k=4, seed=42
    )
    n_exp = 32
    X = np.hstack([
        to_multihot(ids_cur, n_exp),
        to_multihot(ids_m1, n_exp),
        to_multihot(ids_m2, n_exp),
    ])
    Y = to_multihot(ids_next, n_exp)

    model = ContinuousCertaintyPredictor.fit(X[:480], Y[:480], steps=80, min_conf=0.65, hot_conf=0.70)
    out_file = tmp_path / "L2.exlt"
    model.save(out_file)

    sc = load_exlt(out_file)
    assert sc.version == 2
    assert sc.n_outputs == n_exp
    assert sc.n_inputs == 3 * n_exp
    assert sc.n_history_layers == 3
    assert sc.size_bytes == 20 + 4 * n_exp + (3 * n_exp) * n_exp
    assert out_file.stat().st_size == sc.size_bytes

    # Early logit cutoff must exactly match full sigmoid on every certainty-island entry
    res_cut = sc.predict_islands(ids_cur[500], ids_m1[500], ids_m2[500], min_conf=0.65, hot_conf=0.70, budget=2, use_native=False)
    res_full = sc.predict_islands(ids_cur[500], ids_m1[500], ids_m2[500], min_conf=0.0, hot_conf=0.70, use_native=False)

    for idx in res_cut.certainty_island_ids:
        assert np.isclose(res_cut.probs[idx], res_full.probs[idx], atol=1e-6)
        assert res_cut.probs[idx] >= 0.65
    for idx in res_cut.ocean_ids:
        assert res_cut.probs[idx] == 0.0
        assert res_full.probs[idx] < 0.65 + 1e-6

    assert set(res_cut.high_certainty_ids).issubset(set(res_cut.certainty_island_ids))
    assert set(res_cut.certainty_island_ids).isdisjoint(set(res_cut.ocean_ids))
    assert res_cut.n_ocean_skipped + len(res_cut.certainty_island_ids) == n_exp
    assert len(res_cut.candidates) <= 2

    # Quantization fidelity & monotonic calibration sweep
    qd = model.quantization_delta(X[480:], Y[480:], budget=2)
    assert qd["mean_abs_prob_diff"] < 0.01

    sweep = model.calibrate_thresholds(X[480:], Y[480:], thresholds=(0.35, 0.55, 0.65, 0.70, 0.85), budget=2)
    skips = [m.ocean_skip_pct for m in sweep]
    assert skips == sorted(skips)


def test_native_c99_parity_with_numpy():
    if not native_available():
        pytest.skip("C compiler not available in environment")

    ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(
        n_tokens=400, n_experts=64, top_k=6, seed=9
    )
    n_exp = 64
    X = np.hstack([to_multihot(ids_cur, n_exp), to_multihot(ids_m1, n_exp), to_multihot(ids_m2, n_exp)])
    Y = to_multihot(ids_next, n_exp)
    model = ContinuousCertaintyPredictor.fit(X[:320], Y[:320], steps=60)
    sc = model.sidecar

    # Single-step parity (with and without early cutoff)
    for min_conf in (0.0, 0.65):
        p_nat = sc.predict_islands(ids_cur[350], ids_m1[350], ids_m2[350], min_conf=min_conf, use_native=True)
        p_np = sc.predict_islands(ids_cur[350], ids_m1[350], ids_m2[350], min_conf=min_conf, use_native=False)
        assert p_nat.n_ocean_skipped == p_np.n_ocean_skipped
        assert p_nat.certainty_island_ids == p_np.certainty_island_ids
        assert np.allclose(p_nat.probs, p_np.probs, atol=1e-5)

    # Batch parity
    active = np.hstack([ids_cur[320:], ids_m1[320:] + n_exp, ids_m2[320:] + 2 * n_exp]).astype(np.int32)
    probs_nat, sk_nat = sc.predict_batch_indices(active, min_conf=0.65, use_native=True)
    probs_np, sk_np = sc.predict_batch_indices(active, min_conf=0.65, use_native=False)
    assert sk_nat == sk_np
    assert np.allclose(probs_nat, probs_np, atol=1e-5)


def test_baselines_exlt3l_beats_markov_and_tophot():
    ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(
        n_tokens=1200, n_experts=64, top_k=6, seed=5
    )
    res = evaluate_baselines(
        ids_cur=ids_cur,
        ids_next=ids_next,
        n_experts=64,
        ids_prev=ids_m1,
        ids_prev2=ids_m2,
        min_conf=0.65,
        budget=2,
        steps=70,
    )
    assert set(res.keys()) == {"top_hot", "markov_1", "exlt_1l", "exlt_2l", "exlt_3l"}
    assert res["exlt_3l"].topb_precision > res["markov_1"].topb_precision
    assert res["exlt_3l"].ece < res["markov_1"].ece


def test_mct1_roundtrip_and_cli_subcommands(tmp_path: Path, capsys):
    mct1_path = tmp_path / "demo.mct1"
    sidecars_dir = tmp_path / "sidecars"
    _write_temp_mct1(mct1_path, n_tokens=200, n_experts=32, top_k=4)

    n_layers, n_exp, top_k, layer_ids = parse_mct1(mct1_path)
    assert (n_layers, n_exp, top_k) == (4, 32, 4)
    assert len(layer_ids) == 4

    # CLI: train
    assert cli_main(["train", "--mct1", str(mct1_path), "--out-dir", str(sidecars_dir), "--steps", "30", "--workers", "2"]) == 0
    assert (sidecars_dir / "L2.exlt").exists()

    # CLI: inspect --json
    capsys.readouterr()
    assert cli_main(["inspect", str(sidecars_dir / "L2.exlt"), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["version"] == 2
    assert info["n_outputs"] == 32
    assert info["n_inputs"] == 96

    # CLI: eval
    assert cli_main(["eval", "--mct1", str(mct1_path), "--sidecars", str(sidecars_dir), "--skip-prefix", "0.5"]) == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["layers_evaluated"] == 3
    assert "topb_precision" in ev_out["mean"]

    # CLI: bench --json
    assert cli_main(["bench", "--tokens", "400", "--json"]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["sidecar_summary"]["version"] == 2
    assert "exlt_3l" in b_out["baselines"]


def test_logit_threshold_and_error_handling():
    assert np.isclose(logit_threshold(0.5), 0.0)
    assert logit_threshold(0.65) > 0.61
    with pytest.raises(ValueError):
        logit_threshold(0.0)
    with pytest.raises(ValueError):
        ExltSidecar.from_bytes(b"BAD!")


def test_load_existing_repo_sidecars_if_present():
    root = Path(__file__).resolve().parents[3]
    qwen_l16 = root / "sidecars/qwen3-30b-a3b/L16.exlt"
    if qwen_l16.exists():
        sc = ExltSidecar.load(qwen_l16)
        assert sc.version == 2
        assert sc.n_outputs == 128
        assert sc.n_inputs == 384
        pred = sc.predict_islands([110, 16, 36, 32, 67, 1, 2, 3], min_conf=0.65, hot_conf=0.70, budget=2)
        assert len(pred.candidates) <= 2
        assert pred.n_ocean_skipped >= 0

    ds_l16 = root / "sidecars/deepseek-v2-lite/L16.exlt"
    if ds_l16.exists():
        sc_ds = ExltSidecar.load(ds_l16)
        assert sc_ds.version == 2
        assert sc_ds.n_outputs == 64
        assert sc_ds.n_inputs == 192


def test_rectangular_predict_sparse_and_non_llm_domains():
    ds = make_fraud_triage_dataset(n_steps=3000, seed=303)
    res = benchmark_domain(ds, steps=80)
    assert res["shape"] == "384 -> 32"
    assert res["metrics"]["exlt_3step"]["topb_precision"] > 70.0
    assert res["metrics"]["exlt_3step"]["ece"] < res["metrics"]["markov_1"]["ece"]

    # Verify rectangular predict_sparse & step_stride parity (native vs NumPy)
    X = np.hstack([
        to_multihot(ds.ids_cur, ds.n_step_features),
        to_multihot(ds.ids_m1, ds.n_step_features),
        to_multihot(ds.ids_m2, ds.n_step_features),
    ])
    model = ContinuousCertaintyPredictor.fit(X[:2400], ds.Y_next[:2400], steps=80, min_conf=0.65, hot_conf=0.75)
    flat_ids = list(ds.ids_cur[2500]) + [int(x) + 128 for x in ds.ids_m1[2500]] + [int(x) + 256 for x in ds.ids_m2[2500]]

    p_sparse_nat = model.predict_sparse(flat_ids, use_native=True)
    p_sparse_np = model.predict_sparse(flat_ids, use_native=False)
    p_stride = model.predict_islands(ds.ids_cur[2500], ds.ids_m1[2500], ds.ids_m2[2500], step_stride=128, use_native=False)

    assert p_sparse_nat.certainty_island_ids == p_sparse_np.certainty_island_ids == p_stride.certainty_island_ids
    assert np.allclose(p_sparse_nat.probs, p_sparse_np.probs, atol=1e-5)
    assert np.allclose(p_sparse_np.probs, p_stride.probs, atol=1e-6)


def test_real_python_stdlib_non_llm_stream():
    ds = make_real_code_stream_dataset(max_windows=800)
    assert len(ds.Y_next) >= 200
    res = benchmark_domain(ds, steps=40)
    assert res["metrics"]["exlt_3step"]["ece"] < 0.05
    assert res["metrics"]["exlt_3step"]["ocean_skip_pct"] > 80.0


def test_real_certainty_predictor_whitebox_and_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(77)
    n = 900
    x0 = rng.lognormal(10.0, 0.5, size=n).astype(np.float32)
    x1 = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    x2 = rng.integers(0, 5, size=n).astype(np.float32)
    X = np.column_stack([x0, x1, x2])
    logit = 2.4 * (np.log1p(x0) - 10.0) - 6.0 * (x1 - 0.5) + 4.0 * ((x1 < 0.35) & (x2 >= 2))
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(np.float32)

    model = RealCertaintyPredictor.fit(
        X[:720], y[:720],
        feature_names=["income", "risk_ratio", "tier"],
        max_splits=5,
        n_islands=12,
        min_conf=0.65,
        hot_conf=0.80,
    )
    zones = model.predict_zones(X[720:])
    acc = float(((zones["probs"] >= 0.5) == y[720:]).mean())
    assert acc >= 0.75
    assert len(model.islands) >= 1
    if np.any(zones["fast_path"]):
        fast_acc = float(((zones["probs"][zones["fast_path"]] >= 0.5) == y[720:][zones["fast_path"]]).mean())
        assert fast_acc >= acc

    exp = model.explain(X[720], top_k=3)
    assert 0.0 <= exp.prob <= 1.0
    assert exp.zone in {
        "HIGH_CERTAINTY_POS",
        "HIGH_CERTAINTY_NEG",
        "CERTAINTY_ISLAND_POS",
        "CERTAINTY_ISLAND_NEG",
        "OCEAN_OF_UNCERTAINTY",
    }

    out = tmp_path / "real_model.json"
    model.save(out)
    reloaded = RealCertaintyPredictor.load(out)
    assert np.allclose(zones["probs"], reloaded.predict_proba(X[720:]), atol=1e-6)

