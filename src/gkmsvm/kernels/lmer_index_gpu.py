"""CUDA and Metal sources for the l-mer index (kernels/lmer_index.py) and their
compiled kernels: query, fused ISM, and on Metal the fused reduce and
mutation impact. Launch sizes and limits stay in lmer_index.py."""

from __future__ import annotations

from functools import cache

_CUDA_SRC = r"""
extern "C" __global__ void lmer_index_query(
    const unsigned int* __restrict__ bx, int W, long long n_items,
    const long long* __restrict__ offsets, const int* __restrict__ ids,
    const unsigned int* __restrict__ masks, const double* __restrict__ weights,
    int n_masks, long long n_lmers, int S, double* __restrict__ out,
    const unsigned char* __restrict__ wx, int wx_stride,
    const unsigned char* __restrict__ vals, int weighted, long long diag_offset)
{
    // grid.y = query row; each thread takes one (window, neighbor) item.
    // wx [rows or 1, W], vals: window weights of the queries (wx_stride 0 when
    // the rows share one) and entries (-t 4/5, weighted = 1). diag_offset >= 0:
    // row b only gets columns >= diag_offset + b; each l-mer's entries are
    // sorted by column, so its scan runs down from the last and stops below lo
    long long it = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= n_items) return;
    int b = blockIdx.y;
    int i = (int)(it / n_masks), t = (int)(it - (long long)i * n_masks);
    long long v = (long long)(bx[(long long)b * W + i] ^ masks[t]);
    if (v >= n_lmers) return;  // padding window
    double wt = weights[t];
    double* row = out + (long long)b * S;
    int lo = diag_offset >= 0 ? (int)(diag_offset + b) : 0;
    if (weighted) wt *= wx[(long long)b * wx_stride + i];
    for (long long e = offsets[v + 1] - 1; e >= offsets[v]; e--) {
        int s = ids[e];
        if (s < lo) break;
        atomicAdd(&row[s], weighted ? wt * vals[e] : wt);
    }
}
"""

# Metal has no float64: count hits per mismatch level in int32 and combine
# levels in float64 on the CPU, so results are exact. One threadgroup of
# _METAL_QUERY_THREADS per query row, its threads striding over the row's
# (window, neighbor) items (consecutive threads take consecutive neighbors of
# a window, which the sorted masks keep close in the index). A thread per item
# over many small threadgroups had every resident group adding into the same
# row's counters, and lost to the CPU above ~2.5 index entries per l-mer.
_METAL_QUERY_HEAD = """
    uint W = (uint)params[0], n_masks = (uint)params[1], S = (uint)params[2];
    uint n_lmers = (uint)params[3], B = (uint)params[4], split = (uint)params[5];
    // split threadgroups per row (few rows: spread each over the GPU's cores)
    uint b = threadgroup_position_in_grid.x / split;
    uint part = threadgroup_position_in_grid.x - b * split;
    uint tid = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    uint n_items = W * n_masks;
    for (uint it = part * nt + tid; it < n_items; it += nt * split) {
        uint i = it / n_masks, t = it - i * n_masks;
        uint v = bx[b * W + i] ^ masks[t];
        if (v >= n_lmers) continue;
        uint base = ((uint)levels[t] * B + b) * S;
"""
_METAL_SRC = (
    _METAL_QUERY_HEAD
    + """
        for (int e = offsets[v]; e < offsets[v + 1]; e++)
            atomic_fetch_add_explicit(&counts[base + ids[e]], 1, memory_order_relaxed);
    }
"""
)
# With window weights (-t 4/5): each hit adds wx[b, i] * vals[e], exact in 64
# bits as a low uint32 word plus a carry word (bumped by the thread whose add
# wraps the low word)
_METAL_SRC_W = (
    _METAL_QUERY_HEAD
    + """
        uint wx_stride = (uint)params[6];
        uint a = (uint)wx[b * wx_stride + i];
        for (int e = offsets[v]; e < offsets[v + 1]; e++) {
            uint c = a * (uint)vals[e];
            uint old = atomic_fetch_add_explicit(&lo[base + ids[e]], c,
                                                 memory_order_relaxed);
            if (old + c < old)
                atomic_fetch_add_explicit(&hi[base + ids[e]], 1u, memory_order_relaxed);
        }
    }
"""
)
# ISM through the index on the GPU (LmerIndex.mutants): one thread block per
# (position, sequence). Its threads scatter the hits of the windows covering
# the position, before (slot 0) and after each substitution (slots 1-4), into
# a [5, S] scratch slice, then reduce sum_s coef_s (f(mutant) - f(reference))
# over the SVs, so no [mutants, S] block leaves the GPU. old [L, B, l], new
# [4, L, B, l]; slot_wt [L, R, l] the windows' weights (weighted only).
_MUTANTS_BODY = """
    long long it = item0 + GROUP;  // p * B + b
    int p = (int)(it / B), b = (int)(it % B);
    long long LB = (long long)L * B, sbase = (long long)GROUP * 5 * S;
    long long o = it * l;  // old[o + j]: window j before
    REAL dx = inv_dx[b];
    bool skip[4];  // the reference base: its windows and norm
    for (int v = 0; v < 4; v++)
        skip[v] = nw[(v * LB + it) * l] == old[o] && inv_dmut[v * LB + it] == dx;
    long long sw = ((long long)p * R + min(b, R - 1)) * l;  // slot_wt[sw + j]
    for (int slot = 0; slot < 5 * l; slot++) {
        int tgt = slot / l, j = slot - tgt * l;
        if (tgt > 0 && skip[tgt - 1]) continue;
        unsigned int u = tgt == 0 ? old[o + j] : nw[((tgt - 1) * LB + it) * l + j];
        if (u >= (unsigned int)n_lmers) continue;  // padding
        REAL a = weighted ? slot_wt[sw + j] : (REAL)1;
        long long dst = sbase + (long long)tgt * S;
        for (int t = TID; t < n_masks; t += NT) {
            unsigned int x = u ^ masks[t];
            REAL wt = a * weights[t];
            for (OFF e = offsets[x]; e < offsets[x + 1]; e++)
                SCR_ADD(dst + ids[e], weighted ? wt * (REAL)vals[e] : wt);
        }
    }
    BARRIER;
    REAL acc[4] = {0, 0, 0, 0};
    REAL sm[4];
    for (int v = 0; v < 4; v++) sm[v] = inv_dmut[v * LB + it];
    for (int s = TID; s < S; s += NT) {
        REAL r = ref[(long long)b * S + s], r0 = SCR(sbase + s), ds = inv_ds[s];
        REAL kref = r * dx * ds;
        REAL fref = rbf ? exp(gamma * kref) : kref;
        for (int v = 0; v < 4; v++) {
            if (skip[v]) continue;
            REAL k = (r + SCR(sbase + (long long)(1 + v) * S + s) - r0) * sm[v] * ds;
            acc[v] += coef[s] * ((rbf ? exp(gamma * k) : k) - fref);
        }
    }
"""

# ISM through the index on CUDA: two-pass flat-grid scatter + per-item reduce,
# matching _IMPACT_CUDA's L2-friendly layout. Consecutive blocks in
# lmer_index_mutants_hits share the same (position, sequence) item so only a
# few [5, S] scratch slices are hot in L2 at once (1 block per item with 128
# threads put hundreds of slices in DRAM). lmer_index_mutants_reduce zeroes
# the scratch in-place as it reduces, eliminating per-launch memsets.
_MUTANTS_CUDA = r"""
extern "C" __global__ void lmer_index_mutants_hits(
    const unsigned int* __restrict__ old, const unsigned int* __restrict__ nw,
    const long long* __restrict__ offsets, const int* __restrict__ ids,
    const unsigned char* __restrict__ vals, const unsigned int* __restrict__ masks,
    const double* __restrict__ weights, const double* __restrict__ slot_wt,
    const double* __restrict__ inv_dx, const double* __restrict__ inv_dmut,
    double* scratch, long long item0, int n_launch, int L, int B, int l, int S,
    int n_masks, long long n_lmers, int R, int weighted)
{
    long long n_slots = (long long)5 * l;
    long long n_total = (long long)n_launch * n_slots * n_masks;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_total) return;
    int t = (int)(tid % n_masks);
    long long rem = tid / n_masks;
    int slot = (int)(rem % n_slots);
    int g = (int)(rem / n_slots);
    int tgt = slot / l, j = slot - tgt * l;
    long long it = item0 + g;
    int p = (int)(it / B), b = (int)(it % B);
    long long LB = (long long)L * B;
    if (tgt > 0) {
        int v = tgt - 1;
        if (nw[(v * LB + it) * l] == old[it * l] && inv_dmut[v * LB + it] == inv_dx[b])
            return;
    }
    unsigned int u = tgt == 0 ? old[it * l + j] : nw[((tgt - 1) * LB + it) * l + j];
    if (u >= (unsigned int)n_lmers) return;
    unsigned int x = u ^ masks[t];
    double wt = weights[t];
    if (weighted)
        wt *= slot_wt[((long long)p * R + (b < R ? b : R - 1)) * l + j];
    double* dst = scratch + ((long long)g * 5 + tgt) * S;
    for (long long e = offsets[x]; e < offsets[x + 1]; e++)
        atomicAdd(&dst[ids[e]], weighted ? wt * (double)vals[e] : wt);
}

extern "C" __global__ void lmer_index_mutants_reduce(
    const unsigned int* __restrict__ old, const unsigned int* __restrict__ nw,
    const double* __restrict__ ref, const double* __restrict__ inv_dx,
    const double* __restrict__ inv_dmut, const double* __restrict__ inv_ds,
    const double* __restrict__ coef, double* scratch, double* __restrict__ out,
    long long item0, int L, int B, int l, int S, int rbf, double gamma, double floor_)
{
    __shared__ double red[4][32];
    int g = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    long long it = item0 + g;
    int b = (int)(it % B);
    long long LB = (long long)L * B;
    long long sbase = (long long)g * 5 * S;
    double dx = inv_dx[b];
    bool skip[4];
    double sm[4];
    for (int v = 0; v < 4; v++) {
        skip[v] = (nw[(v * LB + it) * l] == old[it * l] && inv_dmut[v * LB + it] == dx);
        sm[v] = inv_dmut[v * LB + it];
    }
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (int s = tid; s < S; s += nt) {
        double r0 = scratch[sbase + s];
        if (r0 != 0.0) scratch[sbase + s] = 0.0;
        double nv[4];
        for (int v = 0; v < 4; v++) {
            double val = scratch[sbase + (long long)(1 + v) * S + s];
            if (val != 0.0) scratch[sbase + (long long)(1 + v) * S + s] = 0.0;
            nv[v] = val;
        }
        double r = ref[(long long)b * S + s];
        double ds = inv_ds[s];
        double kref = r * dx * ds;
        double fref = rbf ? (kref != 0.0 ? exp(gamma * kref) : 1.0) : kref;
        double cs = coef[s];
        for (int v = 0; v < 4; v++) {
            if (skip[v]) continue;
            double k = (r + nv[v] - r0) * sm[v] * ds;
            double fk = rbf ? (k != 0.0 ? exp(gamma * k) : 1.0) : k;
            acc[v] += cs * (fk - fref);
        }
    }
    for (int v = 0; v < 4; v++) {
        double a = acc[v];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if ((tid & 31) == 0) red[v][tid >> 5] = a;
    }
    __syncthreads();
    if (tid < 4) {
        double total = 0.0;
        for (int q = 0; q < (nt + 31) / 32; q++) total += red[tid][q];
        out[tid * LB + it] = skip[tid] ? 0.0 : (rbf ? floor_ : 1.0) * total;
    }
}
"""

# Fused row reduction on CUDA (LmerIndex.reduce): pairs with lmer_index_query
# over chunked [rows, S] scratch, zeroing the scratch in-place as it reduces so
# no full [B, S] matrix or normalization/RBF intermediates are allocated.
_REDUCE_CUDA = r"""
extern "C" __global__ void lmer_index_reduce_rows(
    int S, const double* __restrict__ inv_dx, const double* __restrict__ inv_ds,
    const double* __restrict__ coef, int rbf, double gamma, double floor_,
    double* buf, double* __restrict__ out)
{
    __shared__ double red[32];
    int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    long long row = (long long)b * S;
    double dx = inv_dx[b], acc = 0.0;
    for (int s = tid; s < S; s += nt) {
        double k = buf[row + s];
        if (k != 0.0) buf[row + s] = 0.0;
        k *= dx * inv_ds[s];
        double fk = rbf ? (k != 0.0 ? exp(gamma * k) : 1.0) : k;
        acc += coef[s] * fk;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int q = 0; q < (nt + 31) / 32; q++) total += red[q];
        out[b] = (rbf ? floor_ : 1.0) * total;
    }
}
"""

# Mutation impact (explain.mutation_impact) on CUDA, fused as _query_impact_cpu
# and _METAL_IMPACT, over a chunk of variants with scratch s0, s1, s2 [n, S]
# float64. lmer_index_impact_hits takes one (window, neighbor) item per thread
# over a compacted list of (variant, window) pairs. pass 0, the windows where
# the alleles differ (all of them past an indel): ref's hits go to s1, alt's to
# s2. pass 1 (RBF only), the windows the alleles share: ref's hits go to s0,
# only for SVs pass 0 reached (any other has dK = 0), which
# lmer_index_impact_mark sets in a bitmap [n, ceil(S / 32)] between the passes
# (4 KiB per variant at 32k SVs, so pass 1's tests hit L1; testing s1 and s2
# in global memory made 300 bp RBF variants 1.6x slower). Then
# dK = s2 - s1, K_raw(ref) = s0 + s1, and lmer_index_impact_reduce (a block per
# variant) reduces over the SVs, zeroing the scratch for the next chunk.
# Consecutive items share a variant, so the blocks resident at once write a few
# variants' scratch rows and the atomics stay in L2 (persistent blocks each
# walking variants through their own scratch slice put them in DRAM: 9x slower).
_IMPACT_CUDA = r"""
extern "C" __global__ void lmer_index_impact_hits(
    const long long* __restrict__ pairs, long long n_items, int pass,
    const unsigned int* __restrict__ bxr, const unsigned int* __restrict__ bxa,
    int W, const unsigned char* __restrict__ wxr,
    const unsigned char* __restrict__ wxa, int wx_stride,
    const long long* __restrict__ offsets, const int* __restrict__ ids,
    const unsigned char* __restrict__ vals, const unsigned int* __restrict__ masks,
    const double* __restrict__ weights, int n_masks, long long n_lmers, int S,
    int weighted, int use_bits, double* s0, double* s1, double* s2,
    const unsigned int* __restrict__ bits)
{
    long long it = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= n_items) return;
    long long p = pairs[it / n_masks];  // b * W + i
    int t = (int)(it % n_masks);
    int b = (int)(p / W), i = (int)(p - (long long)b * W);
    long long row = (long long)b * S;
    double wt = weights[t];
    for (int al = 0; al < (pass ? 1 : 2); al++) {
        long long v = (long long)((al ? bxa[p] : bxr[p]) ^ masks[t]);
        if (v >= n_lmers) continue;  // padding window
        double w = wt;
        if (weighted) w *= al ? wxa[(long long)b * wx_stride + i]
                              : wxr[(long long)b * wx_stride + i];
        double* dst = (pass ? s0 : al ? s2 : s1) + row;
        for (long long e = offsets[v]; e < offsets[v + 1]; e++) {
            int s = ids[e];
            if (pass && use_bits && !((bits[(long long)b * ((S + 31) >> 5) + (s >> 5)]
                                       >> (s & 31)) & 1u))
                continue;
            atomicAdd(&dst[s], weighted ? w * vals[e] : w);
        }
    }
}

extern "C" __global__ void lmer_index_impact_mark(
    int S, const double* __restrict__ s1, const double* __restrict__ s2,
    unsigned int* __restrict__ bits)
{
    // A block per variant; each warp's ballot over 32 consecutive SVs is a word
    int b = blockIdx.x, n_words = (S + 31) >> 5;
    long long row = (long long)b * S;
    for (int s0 = 0; s0 < n_words * 32; s0 += blockDim.x) {
        int s = s0 + threadIdx.x;
        bool hit = s < S && (s1[row + s] != 0.0 || s2[row + s] != 0.0);
        unsigned int word = __ballot_sync(0xffffffffu, hit);
        if ((threadIdx.x & 31) == 0 && (s >> 5) < n_words)
            bits[(long long)b * n_words + (s >> 5)] = word;
    }
}

extern "C" __global__ void lmer_index_impact_reduce(
    int S, const double* __restrict__ inv_dr, const double* __restrict__ inv_ds,
    const double* __restrict__ coef, int rbf, double gamma, double floor_,
    double* s0, double* s1, double* s2, double* __restrict__ out)
{
    __shared__ double red[32];
    int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    long long row = (long long)b * S;
    double dr = inv_dr[b], acc = 0.0;
    for (int s = tid; s < S; s += nt) {
        double rd = s1[row + s], ad = s2[row + s];
        if (rd == 0.0 && ad == 0.0) continue;
        s1[row + s] = 0.0;
        s2[row + s] = 0.0;
        double z = dr * inv_ds[s], dk = (ad - rd) * z;
        if (rbf) {
            double k = (rd + s0[row + s]) * z;
            s0[row + s] = 0.0;
            dk = k > 0.0 ? dk * (exp(gamma * (k - 1.0)) - floor_) / k : 0.0;
        }
        acc += coef[s] * dk;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int q = 0; q < (nt + 31) / 32; q++) total += red[q];
        out[b] = total;
    }
}

extern "C" __global__ void lmer_index_vdelta_reduce(
    int S, const double* __restrict__ inv_dr, const double* __restrict__ inv_da,
    const double* __restrict__ inv_ds, const double* __restrict__ coef,
    int rbf, double gamma, double floor_,
    double* s0, double* s1, double* s2, double* __restrict__ out)
{
    __shared__ double red[32];
    int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    long long row = (long long)b * S;
    double dr = inv_dr[b], da = inv_da[b], acc = 0.0;
    for (int s = tid; s < S; s += nt) {
        double same = s0[row + s], rd = s1[row + s], ad = s2[row + s];
        if (same != 0.0) s0[row + s] = 0.0;
        if (rd != 0.0) s1[row + s] = 0.0;
        if (ad != 0.0) s2[row + s] = 0.0;
        double kr = same + rd, ka = same + ad;
        if (kr != 0.0 || ka != 0.0) {
            double ds = inv_ds[s];
            if (rbf) {
                double nr = kr * dr * ds, na = ka * da * ds;
                double fr = nr != 0.0 ? exp(gamma * nr) : 1.0;
                double fa = na != 0.0 ? exp(gamma * na) : 1.0;
                acc += coef[s] * (fa - fr);
            } else {
                acc += coef[s] * ((ad - rd) * da + kr * (da - dr)) * ds;
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int q = 0; q < (nt + 31) / 32; q++) total += red[q];
        out[b] = (rbf ? floor_ : 1.0) * total;
    }
}
"""

_METAL_MUTANTS_HEADER = """
#define SCR_ADD(i, x) atomic_fetch_add_explicit(&scratch[i], x, memory_order_relaxed)
#define SCR(i) atomic_load_explicit(&scratch[i], memory_order_relaxed)
#define BARRIER threadgroup_barrier(mem_flags::mem_device)
"""

_METAL_MUTANTS = (
    """
    long item0 = params[0];
    int L = params[1], B = params[2], l = params[3], S = params[4];
    int n_masks = params[5], n_lmers = params[6], R = params[7];
    int weighted = params[8], rbf = params[9];
    float gamma = fparams[0], floor_ = fparams[1];
    uint tid = thread_position_in_threadgroup.x;
    uint nt = threads_per_threadgroup.x;
    threadgroup float red[4][32];
"""
    + _MUTANTS_BODY.replace("GROUP", "threadgroup_position_in_grid.x")
    .replace("REAL", "float")
    .replace("OFF", "int")
    .replace("TID", "tid")
    .replace("NT", "nt")
    .replace("long long", "long")
    + """
    for (int v = 0; v < 4; v++) {
        float a = simd_sum(acc[v]);
        if (thread_index_in_simdgroup == 0) red[v][simdgroup_index_in_threadgroup] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        float t = 0.0f;
        for (uint g = 0; g < (nt + 31) / 32; g++) t += red[tid][g];
        float val = skip[tid] ? 0.0f : (rbf ? floor_ : 1.0f) * t;
        atomic_store_explicit(&out[tid * LB + it], val, memory_order_relaxed);
    }
"""
)

# Kernel scoring through the index in Metal (LmerIndex.reduce on MLX): the
# fused counterpart of _query_reduce_cpu. A fixed set of threadgroups (_METAL_
# REDUCE_GROUPS) each owns a length-S float32 scratch slice and walks query
# rows: its threads scatter a row's hits into the slice (as _METAL_SRC, the
# pair weight added directly, so no per-level counts), then reduce sum_s coef_s
# f(K[s] inv_dx inv_ds[s]) over it, zeroing it for the next row. No [rows, S]
# block leaves the GPU, and the live scratch (groups x S) stays small enough
# for the caches. The float32 atomics make sums order-dependent at the float32
# level, as in _METAL_MUTANTS.
_METAL_REDUCE = """
    uint g = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    uint W = (uint)params[0], n_masks = (uint)params[1], S = (uint)params[2];
    uint n_lmers = (uint)params[3], B = (uint)params[4], G = (uint)params[5];
    int weighted = params[6], rbf = params[8];
    uint wx_stride = (uint)params[7];
    float gamma = fparams[0], floor_ = fparams[1];
    threadgroup float red[32];
    uint sbase = g * S, n_items = W * n_masks;
    for (uint b = g; b < B; b += G) {
        for (uint it = tid; it < n_items; it += nt) {
            uint i = it / n_masks, t = it - i * n_masks;
            uint v = bx[b * W + i] ^ masks[t];
            if (v >= n_lmers) continue;  // padding window
            float wt = weights[t];
            if (weighted) wt *= (float)wx[b * wx_stride + i];
            for (int e = offsets[v]; e < offsets[v + 1]; e++)
                atomic_fetch_add_explicit(&scratch[sbase + ids[e]],
                    weighted ? wt * (float)vals[e] : wt, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        float dx = inv_dx[b], acc = 0.0f;
        for (uint s = tid; s < S; s += nt) {
            float k = atomic_load_explicit(&scratch[sbase + s], memory_order_relaxed);
            if (k != 0.0f)
                atomic_store_explicit(&scratch[sbase + s], 0.0f, memory_order_relaxed);
            k *= dx * inv_ds[s];
            acc += coef[s] * (rbf ? exp(gamma * k) : k);
        }
        acc = simd_sum(acc);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint q = 0; q < (nt + 31) / 32; q++) total += red[q];
            atomic_store_explicit(&out[b], (rbf ? floor_ : 1.0f) * total,
                                  memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
"""

# Exact kernel variant delta score(alt) - score(ref) in Metal: same diff-window
# 3-buffer scatter as _METAL_IMPACT, reducing coef_s * (f(K_alt) - f(K_ref)).
_METAL_VARIANT_DELTA = """
    uint g = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    uint W = (uint)params[0], n_masks = (uint)params[1], S = (uint)params[2];
    uint n_lmers = (uint)params[3], B = (uint)params[4], G = (uint)params[5];
    int weighted = params[6], rbf = params[8];
    uint wx_stride = (uint)params[7];
    float gamma = fparams[0], floor_ = fparams[1];
    threadgroup float red[32];
    uint sbase = g * 3 * S, n_items = W * n_masks;
    for (uint b = g; b < B; b += G) {
        for (uint it = tid; it < n_items; it += nt) {
            uint i = it / n_masks, t = it - i * n_masks;
            uint r = bxr[b * W + i], a = bxa[b * W + i];
            float ar = weighted ? (float)wxr[b * wx_stride + i] : 1.0f;
            float aa = weighted ? (float)wxa[b * wx_stride + i] : 1.0f;
            bool diff = r != a || ar != aa;
            float wt = weights[t];
            for (uint pass = 0; pass < (diff ? 2u : 1u); pass++) {
                uint v = (pass ? a : r) ^ masks[t];
                if (v >= n_lmers) continue;  // padding window
                float w = wt * (pass ? aa : ar);
                uint base = sbase + (pass ? 2 * S : diff ? S : 0);
                for (int e = offsets[v]; e < offsets[v + 1]; e++)
                    atomic_fetch_add_explicit(&scratch[base + ids[e]],
                        weighted ? w * (float)vals[e] : w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        float dr = inv_dr[b], da = inv_da[b], acc = 0.0f;
        for (uint s = tid; s < S; s += nt) {
            float same = atomic_load_explicit(&scratch[sbase + s],
                                              memory_order_relaxed);
            float rd = atomic_load_explicit(&scratch[sbase + S + s],
                                            memory_order_relaxed);
            float ad = atomic_load_explicit(&scratch[sbase + 2 * S + s],
                                            memory_order_relaxed);
            if (same != 0.0f)
                atomic_store_explicit(&scratch[sbase + s], 0.0f, memory_order_relaxed);
            if (rd != 0.0f)
                atomic_store_explicit(&scratch[sbase + S + s], 0.0f,
                                      memory_order_relaxed);
            if (ad != 0.0f)
                atomic_store_explicit(&scratch[sbase + 2 * S + s], 0.0f,
                                      memory_order_relaxed);
            float kr = same + rd, ka = same + ad;
            if (kr != 0.0f || ka != 0.0f) {
                float ds = inv_ds[s];
                if (rbf) {
                    float nr = kr * dr * ds, na = ka * da * ds;
                    float fr = nr != 0.0f ? exp(gamma * nr) : 1.0f;
                    float fa = na != 0.0f ? exp(gamma * na) : 1.0f;
                    acc += coef[s] * (fa - fr);
                } else {
                    acc += coef[s] * ((ad - rd) * da + kr * (da - dr)) * ds;
                }
            }
        }
        acc = simd_sum(acc);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint q = 0; q < (nt + 31) / 32; q++) total += red[q];
            atomic_store_explicit(&out[b], (rbf ? floor_ : 1.0f) * total,
                                  memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
"""

# Mutation impact (explain.mutation_impact) in Metal, fused as _METAL_REDUCE and
# as the CPU's _query_impact_cpu: each group's scratch holds three length-S sums
# for one variant: ref's windows where the alleles agree, ref's where they
# differ (all of them past an indel), and alt's where they differ. Each window
# is queried once per allele that differs, so a SNP costs little more than one
# query, and K_raw(ref) = the first two, dK = the third minus the second.
# Then sum_s coef_s dK_s z_s, z_s = inv_dr inv_ds[s], with dK scaled by
# (exp(gamma (k - 1)) - exp(-gamma)) / k of the normalized k (0 when k <= 0)
# under RBF.
_METAL_IMPACT = """
    uint g = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x, nt = threads_per_threadgroup.x;
    uint W = (uint)params[0], n_masks = (uint)params[1], S = (uint)params[2];
    uint n_lmers = (uint)params[3], B = (uint)params[4], G = (uint)params[5];
    int weighted = params[6], rbf = params[8];
    uint wx_stride = (uint)params[7];
    float gamma = fparams[0], floor_ = fparams[1];
    threadgroup float red[32];
    uint n_bufs = rbf ? 3u : 2u;
    uint off_rd = rbf ? S : 0u, off_ad = rbf ? 2u * S : S;
    uint sbase = g * n_bufs * S, n_items = W * n_masks;
    for (uint b = g; b < B; b += G) {
        for (uint it = tid; it < n_items; it += nt) {
            uint i = it / n_masks, t = it - i * n_masks;
            uint r = bxr[b * W + i], a = bxa[b * W + i];
            float ar = weighted ? (float)wxr[b * wx_stride + i] : 1.0f;
            float aa = weighted ? (float)wxa[b * wx_stride + i] : 1.0f;
            bool diff = r != a || ar != aa;
            if (!diff && !rbf) continue;
            float wt = weights[t];
            for (uint pass = 0; pass < (diff ? 2u : 1u); pass++) {
                uint v = (pass ? a : r) ^ masks[t];
                if (v >= n_lmers) continue;  // padding window
                float w = wt * (pass ? aa : ar);
                uint base = sbase + (pass ? off_ad : diff ? off_rd : 0u);
                for (int e = offsets[v]; e < offsets[v + 1]; e++)
                    atomic_fetch_add_explicit(&scratch[base + ids[e]],
                        weighted ? w * (float)vals[e] : w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        float dr = inv_dr[b], acc = 0.0f;
        for (uint s = tid; s < S; s += nt) {
            float same = 0.0f;
            if (rbf) {
                same = atomic_load_explicit(&scratch[sbase + s],
                                            memory_order_relaxed);
                if (same != 0.0f)
                    atomic_store_explicit(&scratch[sbase + s], 0.0f,
                                          memory_order_relaxed);
            }
            float rd = atomic_load_explicit(&scratch[sbase + off_rd + s],
                                            memory_order_relaxed);
            float ad = atomic_load_explicit(&scratch[sbase + off_ad + s],
                                            memory_order_relaxed);
            if (rd != 0.0f || ad != 0.0f) {
                atomic_store_explicit(&scratch[sbase + off_rd + s], 0.0f,
                                      memory_order_relaxed);
                atomic_store_explicit(&scratch[sbase + off_ad + s], 0.0f,
                                      memory_order_relaxed);
                float k = same + rd, dk = ad - rd, z = dr * inv_ds[s];
                dk *= z;
                if (rbf) {
                    k *= z;
                    dk = k > 0.0f ? dk * (exp(gamma * (k - 1.0f)) - floor_) / k : 0.0f;
                }
                acc += coef[s] * dk;
            }
        }
        acc = simd_sum(acc);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint q = 0; q < (nt + 31) / 32; q++) total += red[q];
            atomic_store_explicit(&out[b], total, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
"""


@cache
def _cuda_fn(source, name):
    import cupy as cp

    return cp.RawKernel(source, name)


@cache
def _metal_query(weighted: bool):
    """The Metal query kernel (_METAL_SRC, or _METAL_SRC_W with window weights)."""
    import mlx.core as mx

    if weighted:
        return mx.fast.metal_kernel(
            name="gkm_lmer_index_query_w",
            input_names=["bx", "wx", "offsets", "ids", "vals", "masks", "levels"]
            + ["params"],
            output_names=["lo", "hi"],
            source=_METAL_SRC_W,
            atomic_outputs=True,
        )
    return mx.fast.metal_kernel(
        name="gkm_lmer_index_query",
        input_names=["bx", "offsets", "ids", "masks", "levels", "params"],
        output_names=["counts"],
        source=_METAL_SRC,
        atomic_outputs=True,
    )


@cache
def _metal_reduce():
    """The fused Metal query + reduction (_METAL_REDUCE)."""
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_lmer_index_reduce",
        input_names=["bx", "wx", "offsets", "ids", "vals", "masks", "weights"]
        + ["inv_dx", "inv_ds", "coef", "params", "fparams"],
        output_names=["scratch", "out"],
        source=_METAL_REDUCE,
        atomic_outputs=True,
    )


@cache
def _metal_impact():
    """The fused Metal mutation impact (_METAL_IMPACT)."""
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_lmer_index_impact",
        input_names=["bxr", "bxa", "wxr", "wxa", "offsets", "ids", "vals", "masks"]
        + ["weights", "inv_dr", "inv_ds", "coef", "params", "fparams"],
        output_names=["scratch", "out"],
        source=_METAL_IMPACT,
        atomic_outputs=True,
    )


@cache
def _metal_variant_delta():
    """The fused Metal diff-window variant delta (_METAL_VARIANT_DELTA)."""
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_lmer_index_vdelta",
        input_names=["bxr", "bxa", "wxr", "wxa", "offsets", "ids", "vals", "masks"]
        + ["weights", "inv_dr", "inv_da", "inv_ds", "coef", "params", "fparams"],
        output_names=["scratch", "out"],
        source=_METAL_VARIANT_DELTA,
        atomic_outputs=True,
    )


@cache
def _metal_mutants():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_lmer_index_mutants",
        input_names=["old", "nw", "ref", "offsets", "ids", "vals", "masks"]
        + ["weights", "slot_wt", "inv_dx", "inv_dmut", "inv_ds", "coef"]
        + ["params", "fparams"],
        output_names=["scratch", "out"],
        source=_METAL_MUTANTS,
        header=_METAL_MUTANTS_HEADER,
        atomic_outputs=True,
    )
