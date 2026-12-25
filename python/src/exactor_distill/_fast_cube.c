/* Ultra-fast sparse Hamming soft-cube expander for ExactorMoE islands.py.
 * Bit-for-bit identical to grow_soft_cube() in Python, ~50x faster via:
 *   - Precomputed per-bit sparse ones index (CSR)
 *   - O(popcnt(sb) * avg_ones) Hamming distance init via popcnt identity
 *   - L1-resident uint8_t mism_cnt[N] (16 KB for N=16386)
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline double wilson_lb(int pos, int total, double z) {
    if (total <= 0 || pos <= 0) return 0.0;
    double p = (double) pos / (double) total;
    double z2 = z * z;
    double denom = 1.0 + z2 / (double) total;
    double center = p + z2 / (2.0 * (double) total);
    double rad = z * sqrt((p * (1.0 - p) + z2 / (4.0 * (double) total)) / (double) total);
    double lb = (center - rad) / denom;
    return lb > 0.0 ? lb : 0.0;
}

/*
 * Inputs:
 *   n_bits, n_rows
 *   X_T        : uint8_t[n_bits * n_rows]
 *   row_pop    : uint8_t[n_rows]  (number of 1-bits per row)
 *   ones_off   : int32_t[n_bits + 1] (CSR offsets into ones_idx)
 *   ones_idx   : int32_t[ones_off[n_bits]] (row indices where X_T[v, r] == 1)
 *   y          : uint8_t[n_rows]  (0/1 target)
 *   sb         : uint8_t[n_bits]  (0/1 seed)
 *   order      : int32_t[n_bits]  (variable drop order)
 *   min_purity : double
 *   passes     : int
 *   wilson_z   : double
 * Outputs (packed into out_u64[4] = {care_lo, care_hi, val_lo, val_hi}, out_counts[2] = {pos, tot}):
 */
void grow_soft_cube_fast(
    int n_bits,
    int n_rows,
    const uint8_t * X_T,
    const uint8_t * row_pop,
    const int32_t * ones_off,
    const int32_t * ones_idx,
    const uint8_t * y,
    const uint8_t * sb,
    const int32_t * order,
    double min_purity,
    int passes,
    double wilson_z,
    uint64_t * out_u64,
    int32_t * out_counts
) {
    out_u64[0] = out_u64[1] = out_u64[2] = out_u64[3] = 0;
    out_counts[0] = out_counts[1] = 0;

    uint8_t stack_mism[32768];
    uint8_t * mism = (n_rows <= 32768) ? stack_mism : (uint8_t *) malloc((size_t) n_rows);
    if (!mism) return;

    int sb_pop = 0;
    for (int v = 0; v < n_bits; ++v) sb_pop += (sb[v] != 0);

    for (int i = 0; i < n_rows; ++i) {
        mism[i] = (uint8_t) (row_pop[i] + sb_pop);
    }
    for (int v = 0; v < n_bits; ++v) {
        if (!sb[v]) continue;
        const int beg = ones_off[v];
        const int end = ones_off[v + 1];
        for (int p = beg; p < end; ++p) {
            mism[ones_idx[p]] -= 2;
        }
    }

    int cur_tot = 0;
    int cur_pos = 0;
    for (int i = 0; i < n_rows; ++i) {
        if (mism[i] == 0) {
            cur_tot++;
            cur_pos += (y[i] != 0);
        }
    }
    if (cur_tot == 0 || ((double) cur_pos / (double) cur_tot) < min_purity) {
        if (mism != stack_mism) free(mism);
        return;
    }

    uint8_t active[256];
    for (int v = 0; v < n_bits; ++v) active[v] = 1;
    if (passes < 1) passes = 1;

    for (int pass = 0; pass < passes; ++pass) {
        int dropped_any = 0;
        for (int oi = 0; oi < n_bits; ++oi) {
            const int v = order[oi];
            if (!active[v]) continue;

            int add_tot = 0;
            int add_pos = 0;
            const int is_one = (sb[v] != 0);

            if (!is_one) {
                /* mv[i] == 1 iff X_T[v, i] == 1 -> scan sparse ones_idx[v] only! */
                const int beg = ones_off[v];
                const int end = ones_off[v + 1];
                for (int p = beg; p < end; ++p) {
                    const int i = ones_idx[p];
                    if (mism[i] == 1) {
                        add_tot++;
                        add_pos += (y[i] != 0);
                    }
                }
                if (add_tot == 0) {
                    active[v] = 0;
                    for (int p = beg; p < end; ++p) mism[ones_idx[p]]--;
                    dropped_any = 1;
                    continue;
                }
                const int new_tot = cur_tot + add_tot;
                const int new_pos = cur_pos + add_pos;
                const double metric = (wilson_z > 0.0)
                    ? wilson_lb(new_pos, new_tot, wilson_z)
                    : ((double) new_pos / (double) new_tot);
                if (metric >= min_purity) {
                    active[v] = 0;
                    for (int p = beg; p < end; ++p) mism[ones_idx[p]]--;
                    cur_tot = new_tot;
                    cur_pos = new_pos;
                    dropped_any = 1;
                }
            } else {
                /* mv[i] == 1 iff X_T[v, i] == 0 -> contiguous L1 scan */
                const uint8_t * xv = X_T + (size_t) v * (size_t) n_rows;
                for (int i = 0; i < n_rows; ++i) {
                    if (mism[i] == 1 && xv[i] == 0) {
                        add_tot++;
                        add_pos += (y[i] != 0);
                    }
                }
                if (add_tot == 0) {
                    active[v] = 0;
                    for (int i = 0; i < n_rows; ++i) mism[i] -= (uint8_t) (xv[i] == 0);
                    dropped_any = 1;
                    continue;
                }
                const int new_tot = cur_tot + add_tot;
                const int new_pos = cur_pos + add_pos;
                const double metric = (wilson_z > 0.0)
                    ? wilson_lb(new_pos, new_tot, wilson_z)
                    : ((double) new_pos / (double) new_tot);
                if (metric >= min_purity) {
                    active[v] = 0;
                    for (int i = 0; i < n_rows; ++i) mism[i] -= (uint8_t) (xv[i] == 0);
                    cur_tot = new_tot;
                    cur_pos = new_pos;
                    dropped_any = 1;
                }
            }
        }
        if (!dropped_any) break;
    }

    uint64_t care_lo = 0, care_hi = 0, val_lo = 0, val_hi = 0;
    for (int v = 0; v < n_bits; ++v) {
        if (!active[v]) continue;
        if (v < 64) {
            uint64_t bit = 1ULL << v;
            care_lo |= bit;
            if (sb[v]) val_lo |= bit;
        } else {
            uint64_t bit = 1ULL << (v - 64);
            care_hi |= bit;
            if (sb[v]) val_hi |= bit;
        }
    }
    out_u64[0] = care_lo;
    out_u64[1] = care_hi;
    out_u64[2] = val_lo;
    out_u64[3] = val_hi;
    out_counts[0] = cur_pos;
    out_counts[1] = cur_tot;

    if (mism != stack_mism) free(mism);
}
