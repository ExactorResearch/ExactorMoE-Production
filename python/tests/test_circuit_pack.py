"""Tests for Module 2: circuit-based disk defragmentation (EXCP v1)."""

import numpy as np

from exactor_distill.circuit_pack import (
    EXCP_ENTRY,
    EXCP_HEADER,
    build_coactivation_matrix,
    compute_circuit_permutation,
    measure_locality_gain,
)


def test_circuit_permutation_clusters_coactivated_experts():
    rng = np.random.default_rng(123)
    # 16 experts, 4 disjoint 4-expert circuits scattered across IDs:
    circuits = [[0, 5, 10, 15], [1, 6, 11, 14], [2, 7, 8, 13], [3, 4, 9, 12]]
    n_tok = 400
    topk = np.zeros((n_tok, 4), dtype=np.int64)
    for t in range(n_tok):
        c = circuits[t % 4]
        topk[t] = rng.permutation(c)

    aff = build_coactivation_matrix(topk, n_experts=16)
    perm = compute_circuit_permutation(aff)
    assert sorted(perm) == list(range(16))

    loc = measure_locality_gain(topk, perm, window=3)
    assert loc["mean_dist_circuit"] < loc["mean_dist_orig"]
    assert loc["adj_frac_circuit"] > 0.90


def test_excp_binary_header_and_entry_sizes():
    assert EXCP_HEADER.size == 64
    assert EXCP_ENTRY.size == 24
