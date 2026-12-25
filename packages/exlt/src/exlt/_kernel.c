/*
 * EXLT v2 portable C99 sparse int8/int16 inference kernel.
 *
 * Mirrors the C++ runtime kernel used in llama.cpp (exactor-exdr.cpp):
 *   1. Sparse row gather over active multi-layer indices (L, L-1, L-2)
 *   2. Exact int16/int32 vectorizable accumulation
 *   3. Monotonic early logit cutoff: skips expf() for the Ocean of Uncertainty (p < min_conf)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline float fast_sigmoid(float x) {
    if (x < -15.0f) x = -15.0f;
    if (x >  15.0f) x =  15.0f;
    return 1.0f / (1.0f + expf(-x));
}

/*
 * Single-step sparse EXLT v2 evaluation.
 *
 * Returns the number of outputs rejected early in the Ocean of Uncertainty
 * (without evaluating expf).
 */
int32_t exlt_eval_single(
    const int8_t  * restrict weights_q,   /* [n_inputs, n_outputs] row-major */
    const float   * restrict bias,        /* [n_outputs] */
    float                    scale,
    int32_t                  n_inputs,
    int32_t                  n_outputs,
    const int32_t * restrict active_idx,  /* [n_active] indices in [0, n_inputs) */
    int32_t                  n_active,
    float                    min_conf,    /* <= 0 disables early cutoff */
    float         * restrict out_probs    /* [n_outputs], zeroed for skipped ocean */
) {
    if (n_outputs <= 0) {
        return 0;
    }

    int16_t stack_acc[512];
    int16_t * acc = (n_outputs <= 512)
        ? stack_acc
        : (int16_t *) malloc((size_t) n_outputs * sizeof(int16_t));
    if (!acc) {
        return -1;
    }

    for (int32_t j = 0; j < n_outputs; ++j) {
        acc[j] = 0;
    }

    /* Sparse int8 -> int16 accumulation (safe up to 256 active rows without overflow) */
    for (int32_t r = 0; r < n_active; ++r) {
        const int32_t idx = active_idx[r];
        if (idx < 0 || idx >= n_inputs) {
            continue;
        }
        const int8_t * restrict row = weights_q + (size_t) idx * (size_t) n_outputs;
        for (int32_t j = 0; j < n_outputs; ++j) {
            acc[j] += (int16_t) row[j];
        }
    }

    const int use_cutoff = (min_conf > 0.0f && min_conf < 1.0f);
    const float logit_cutoff = use_cutoff ? logf(min_conf / (1.0f - min_conf)) : -1e30f;

    int32_t n_skipped = 0;
    for (int32_t j = 0; j < n_outputs; ++j) {
        const float logit = bias[j] + scale * (float) acc[j];
        if (use_cutoff && logit < logit_cutoff) {
            out_probs[j] = 0.0f;
            n_skipped++;
        } else {
            out_probs[j] = fast_sigmoid(logit);
        }
    }

    if (acc != stack_acc) {
        free(acc);
    }
    return n_skipped;
}

/*
 * Batched microbenchmark / batch evaluator over N calls in tight C loop
 * (eliminates Python/ctypes per-call overhead for true kernel latency measurement).
 */
int64_t exlt_eval_batch(
    const int8_t  * restrict weights_q,
    const float   * restrict bias,
    float                    scale,
    int32_t                  n_inputs,
    int32_t                  n_outputs,
    const int32_t * restrict active_flat, /* [n_steps, k_active] */
    int32_t                  n_steps,
    int32_t                  k_active,
    float                    min_conf,
    float         * restrict out_probs_flat /* [n_steps, n_outputs] */
) {
    int64_t total_skipped = 0;
    for (int32_t s = 0; s < n_steps; ++s) {
        const int32_t * row_idx = active_flat + (size_t) s * (size_t) k_active;
        float * dst = out_probs_flat + (size_t) s * (size_t) n_outputs;
        int32_t sk = exlt_eval_single(
            weights_q, bias, scale, n_inputs, n_outputs,
            row_idx, k_active, min_conf, dst
        );
        if (sk < 0) {
            return -1;
        }
        total_skipped += sk;
    }
    return total_skipped;
}
