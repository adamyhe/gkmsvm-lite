"""CUDA and Metal versions of direct.py's loops: brute-force pairs, cross
self-kernels, and mutant self-kernels (one thread block per base, position
and sequence)."""

from __future__ import annotations

from functools import cache

import numpy as np

from gkmsvm.kernels.packed import device_of
from gkmsvm.kernels.primitives import row_stride

# ---------------------------------------------------------------------------
# CuPy CUDA kernels
# ---------------------------------------------------------------------------

_FUSED_PAIRWISE_IDX_CUDA = r"""
extern "C" __global__
void fused_pairwise_idx(
    const unsigned int* __restrict__ bx_packed,
    const unsigned int* __restrict__ by_packed,
    const double* __restrict__ table,
    double* __restrict__ result,
    const long long total_pairs,
    const int S,
    const int Wx,
    const int Wy,
    const int l,
    const int min_matches
) {
    // bx_packed: [B, Wx] uint32 — each element packs l bases (2 bits each).
    // by_packed: [Wy, S] uint32 — adjacent threads read adjacent uint32s
    //   (coalesced 128B transactions, replaces 11 strided byte reads).
    // Match count via XOR + popcount on 2-bit fields.
    extern __shared__ char smem[];
    double* s_table = (double*)smem;
    unsigned int* s_bx = (unsigned int*)((double*)smem + l + 1);

    for (int i = threadIdx.x; i <= l; i += blockDim.x) {
        s_table[i] = table[i];
    }

    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;

    // Cooperatively load query windows into shared memory when all
    // threads in the block share the same query index.
    const long long block_start = (long long)blockDim.x * blockIdx.x;
    const long long b_first = block_start / S;
    const long long b_last = (block_start + blockDim.x - 1) / S;
    if (b_first == b_last) {
        const unsigned int* bx_src = bx_packed + b_first * Wx;
        for (int i = threadIdx.x; i < Wx; i += blockDim.x) {
            s_bx[i] = bx_src[i];
        }
    }
    __syncthreads();

    if (idx >= total_pairs) return;

    const long long b = idx / S;
    const int s = (int)(idx % S);

    const bool use_shared = (b_first == b_last);

    // PAD windows (0xFFFFFFFF, past a shorter sequence's) are skipped
    double acc = 0.0;
    for (int i = 0; i < Wx; i++) {
        unsigned int bx_val = use_shared ? s_bx[i]
                                         : bx_packed[b * Wx + i];
        if (bx_val == 0xFFFFFFFFu) continue;
        for (int j = 0; j < Wy; j++) {
            unsigned int by_val = by_packed[j * S + s];
            if (by_val == 0xFFFFFFFFu) continue;
            unsigned int x = bx_val ^ by_val;
            unsigned int mismatches = ((x >> 1) | x) & 0x55555555u;
            int mismatch_count = __popc(mismatches);
            int matches = l - mismatch_count;
            if (matches >= min_matches) {
                acc += s_table[l - matches];
            }
        }
    }
    result[idx] = acc;
}
"""

# ---------------------------------------------------------------------------
# CUDA and Metal: symmetric block-per-sequence self-diagonal (raw_diag_packed)
# One 256-thread block (8 warps / simdgroups) per sequence: caches fwd, rev,
# optional uint8 window weights, and mismatch table in shared/threadgroup
# memory; checks RC pairing in parallel; visits upper triangle once per block.
# ---------------------------------------------------------------------------

_SELF_DIAG_THREADS = 256
_SELF_DIAG_SMEM_W = 2048  # max W cached in CUDA dynamic shared memory (~18 KB)

_SELF_DIAG_CUDA = r"""
__device__ __forceinline__ unsigned int rc_win(unsigned int w, int l) {
    unsigned int out = 0u;
    for (int k = 0; k < l; k++) {
        out |= (3u - ((w >> (2 * k)) & 3u)) << (2 * (l - 1 - k));
    }
    return out;
}

__device__ __forceinline__ int n_mm(unsigned int a, unsigned int b) {
    unsigned int x = a ^ b;
    return __popc(((x >> 1) | x) & 0x55555555u);
}

extern "C" __global__
void self_diag_packed_cuda(
    const unsigned int* __restrict__ bx,
    const unsigned int* __restrict__ bx_rc,
    const unsigned char* __restrict__ w_arr,
    const double* __restrict__ table,
    double* __restrict__ result,
    const int B,
    const int W,
    const int l,
    const int has_rc,
    const int weighted,
    const int w_stride,
    const int use_smem
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    __shared__ double s_table[17];
    __shared__ double s_red[8];
    __shared__ int s_n;
    __shared__ int s_unpaired;
    extern __shared__ unsigned int smem[];

    if (tid <= l) s_table[tid] = table[tid];
    if (tid == 0) { s_n = W; s_unpaired = 0; }
    __syncthreads();

    const unsigned int* row_f = bx + (long long)b * W;
    const unsigned int* row_rc = has_rc ? (bx_rc + (long long)b * W) : nullptr;
    const unsigned char* row_w = weighted ? (w_arr + (long long)b * w_stride) : nullptr;

    // Find first PAD_WINDOW (contiguous non-PAD prefix)
    int first_pad = W;
    for (int i = tid; i < W; i += nt) {
        if (row_f[i] == 0xFFFFFFFFu) { first_pad = i; break; }
    }
    if (first_pad < W) atomicMin(&s_n, first_pad);
    __syncthreads();
    const int n = s_n;
    if (n == 0) {
        if (tid == 0) result[b] = 0.0;
        return;
    }

    unsigned int* s_fwd = smem;
    unsigned int* s_rev = smem + n;
    unsigned char* s_w = (unsigned char*)(smem + (has_rc ? 2 * n : n));

    int my_unpaired = 0;
    for (int k = tid; k < n; k += nt) {
        unsigned int fk = row_f[k];
        if (use_smem) s_fwd[k] = fk;
        if (weighted && use_smem) s_w[k] = row_w[k];
        if (has_rc) {
            unsigned int rk = row_rc[W - 1 - k];
            if (use_smem) s_rev[k] = rk;
            if (!my_unpaired && rk != rc_win(fk, l)) my_unpaired = 1;
        }
    }
    if (my_unpaired) atomicOr(&s_unpaired, 1);
    __syncthreads();
    const int paired = has_rc ? (s_unpaired == 0) : 1;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = nt >> 5;
    const double t0 = s_table[0];
    double diag = 0.0, off = 0.0;

    for (int i = warp; i < n; i += n_warps) {
        const unsigned int u = use_smem ? s_fwd[i] : row_f[i];
        const double wi = weighted ? (double)(use_smem ? s_w[i] : row_w[i]) : 1.0;

        // Forward block (symmetric): diagonal once, upper triangle doubled
        if (lane == 0) diag += wi * wi * t0;
        double f_off = 0.0;
        for (int j = i + 1 + lane; j < n; j += 32) {
            unsigned int v = use_smem ? s_fwd[j] : row_f[j];
            double wj = weighted ? (double)(use_smem ? s_w[j] : row_w[j]) : 1.0;
            f_off += wj * s_table[n_mm(u, v)];
        }
        off += wi * f_off;

        if (has_rc) {
            if (paired) {
                if (lane == 0) {
                    unsigned int ri = use_smem ? s_rev[i] : row_rc[W - 1 - i];
                    diag += wi * wi * s_table[n_mm(u, ri)];
                }
                double r_off = 0.0;
                for (int j = i + 1 + lane; j < n; j += 32) {
                    unsigned int v = use_smem ? s_rev[j] : row_rc[W - 1 - j];
                    double wj = weighted ? (double)(use_smem ? s_w[j] : row_w[j]) : 1.0;
                    r_off += wj * s_table[n_mm(u, v)];
                }
                off += wi * r_off;
            } else {
                double r_all = 0.0;
                for (int j = lane; j < n; j += 32) {
                    unsigned int v = use_smem ? s_rev[j] : row_rc[W - 1 - j];
                    if (v == 0xFFFFFFFFu) continue;
                    double wj = weighted ? (double)(use_smem ? s_w[j] : row_w[j]) : 1.0;
                    r_all += wj * s_table[n_mm(u, v)];
                }
                diag += wi * r_all;
            }
        }
    }

    double val = diag + 2.0 * off;
    for (int delta = 16; delta > 0; delta >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, delta);
    }
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int q = 0; q < n_warps; q++) total += s_red[q];
        result[b] = total;
    }
}
"""

_METAL_SELF_DIAG_SMEM_W = 512

# params: B, W, l, has_rc, weighted, w_stride
_METAL_SELF_DIAG = """
    uint b = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint nt = threads_per_threadgroup.x;
    uint B = (uint)params[0], W = (uint)params[1], l = (uint)params[2];
    int has_rc = params[3], weighted = params[4];
    uint w_stride = (uint)params[5];
    if (b >= B) return;

    threadgroup float s_table[17];
    threadgroup float s_red[8];
    threadgroup uint s_fwd[512];
    threadgroup uint s_rev[512];
    threadgroup uchar s_w[512];
    threadgroup atomic_uint s_n;
    threadgroup atomic_uint s_unpaired;

    if (tid <= l) s_table[tid] = table[tid];
    if (tid == 0) {
        atomic_store_explicit(&s_n, W, memory_order_relaxed);
        atomic_store_explicit(&s_unpaired, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_off = b * W;
    uint w_off = b * w_stride;
    for (uint i = tid; i < W; i += nt) {
        if (bx[row_off + i] == 0xFFFFFFFFu) {
            atomic_fetch_min_explicit(&s_n, i, memory_order_relaxed);
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = atomic_load_explicit(&s_n, memory_order_relaxed);
    if (n == 0) {
        if (tid == 0) result[b] = 0.0f;
        return;
    }

    bool use_smem = (n <= 512u);
    uint my_unpaired = 0u;
    for (uint k = tid; k < n; k += nt) {
        uint fk = bx[row_off + k];
        if (use_smem) s_fwd[k] = fk;
        if (weighted && use_smem) s_w[k] = w_arr[w_off + k];
        if (has_rc) {
            uint rk = bx_rc[row_off + (W - 1u - k)];
            if (use_smem) s_rev[k] = rk;
            if (!my_unpaired) {
                uint rcf = 0u;
                for (uint d = 0; d < l; d++) {
                    rcf |= (3u - ((fk >> (2u * d)) & 3u)) << (2u * (l - 1u - d));
                }
                if (rk != rcf) my_unpaired = 1u;
            }
        }
    }
    if (my_unpaired) atomic_store_explicit(&s_unpaired, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool paired = !has_rc || (atomic_load_explicit(&s_unpaired, memory_order_relaxed) == 0u);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint n_sg = nt >> 5;
    float t0 = s_table[0];
    float diag = 0.0f, off = 0.0f;

    for (uint i = sg; i < n; i += n_sg) {
        uint u = use_smem ? s_fwd[i] : bx[row_off + i];
        float wi = weighted ? (float)(use_smem ? s_w[i] : w_arr[w_off + i]) : 1.0f;
        if (lane == 0u) diag += wi * wi * t0;
        float f_off = 0.0f;
        for (uint j = i + 1u + lane; j < n; j += 32u) {
            uint v = use_smem ? s_fwd[j] : bx[row_off + j];
            float wj = weighted ? (float)(use_smem ? s_w[j] : w_arr[w_off + j]) : 1.0f;
            uint x = u ^ v;
            f_off += wj * s_table[popcount(((x >> 1u) | x) & 0x55555555u)];
        }
        off += wi * f_off;

        if (has_rc) {
            if (paired) {
                if (lane == 0u) {
                    uint ri = use_smem ? s_rev[i] : bx_rc[row_off + (W - 1u - i)];
                    uint x = u ^ ri;
                    diag += wi * wi * s_table[popcount(((x >> 1u) | x) & 0x55555555u)];
                }
                float r_off = 0.0f;
                for (uint j = i + 1u + lane; j < n; j += 32u) {
                    uint v = use_smem ? s_rev[j] : bx_rc[row_off + (W - 1u - j)];
                    float wj = weighted ? (float)(use_smem ? s_w[j] : w_arr[w_off + j]) : 1.0f;
                    uint x = u ^ v;
                    r_off += wj * s_table[popcount(((x >> 1u) | x) & 0x55555555u)];
                }
                off += wi * r_off;
            } else {
                float r_all = 0.0f;
                for (uint j = lane; j < n; j += 32u) {
                    uint v = use_smem ? s_rev[j] : bx_rc[row_off + (W - 1u - j)];
                    if (v == 0xFFFFFFFFu) continue;
                    float wj = weighted ? (float)(use_smem ? s_w[j] : w_arr[w_off + j]) : 1.0f;
                    uint x = u ^ v;
                    r_all += wj * s_table[popcount(((x >> 1u) | x) & 0x55555555u)];
                }
                diag += wi * r_all;
            }
        }
    }

    float val = simd_sum(diag + 2.0f * off);
    if (lane == 0u) s_red[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint q = 0u; q < n_sg; q++) total += s_red[q];
        result[b] = total;
    }
"""


@cache
def _cuda_kernel(source, name):
    import cupy as cp

    return cp.RawKernel(source, name, options=("--use_fast_math",))


@cache
def _mlx_self_diag_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_self_diag_packed",
        input_names=["bx", "bx_rc", "w_arr", "table", "params"],
        output_names=["result"],
        source=_METAL_SELF_DIAG,
    )


def _self_diag_device(bx, bx_rc, w, table, l):
    """Symmetric block-per-sequence K_raw(x, x) [B] on CUDA (float64) or MLX (float32)."""
    B, W = bx.shape
    has_rc = bx_rc is not None
    weighted = w is not None
    w_stride = 0 if not weighted else row_stride(w, W)
    if device_of(bx) == "cuda":
        import cupy as cp

        bx = cp.ascontiguousarray(bx, dtype=cp.uint32)
        rc = (
            cp.ascontiguousarray(bx_rc, dtype=cp.uint32)
            if has_rc
            else cp.empty(1, dtype=cp.uint32)
        )
        w_d = (
            cp.ascontiguousarray(cp.asarray(w, dtype=cp.uint8))
            if weighted
            else cp.empty(1, dtype=cp.uint8)
        )
        table_d = cp.asarray(table, dtype=cp.float64)
        result = cp.empty(B, dtype=cp.float64)
        if B == 0:
            return result
        use_smem = W <= _SELF_DIAG_SMEM_W
        smem_bytes = (
            W * (4 * (2 if has_rc else 1) + (1 if weighted else 0)) if use_smem else 0
        )
        _cuda_kernel(_SELF_DIAG_CUDA, "self_diag_packed_cuda")(
            (B,),
            (_SELF_DIAG_THREADS,),
            (
                bx,
                rc,
                w_d,
                table_d,
                result,
                np.int32(B),
                np.int32(W),
                np.int32(l),
                np.int32(1 if has_rc else 0),
                np.int32(1 if weighted else 0),
                np.int32(w_stride),
                np.int32(1 if use_smem else 0),
            ),
            shared_mem=smem_bytes,
        )
        return result

    import mlx.core as mx

    if B == 0:
        return mx.zeros((0,), dtype=mx.float32)
    rc_mx = bx_rc if has_rc else mx.zeros((1,), dtype=mx.uint32)
    w_mx = (
        mx.array(np.ascontiguousarray(w, dtype=np.uint8).ravel())
        if weighted
        else mx.zeros((1,), dtype=mx.uint8)
    )
    table_mx = mx.array(np.asarray(table, dtype=np.float32))
    params = mx.array(
        [B, W, l, int(has_rc), int(weighted), w_stride], dtype=mx.int32
    )
    return _mlx_self_diag_kernel()(
        inputs=[bx, rc_mx, w_mx, table_mx, params],
        template=[],
        grid=(B * _SELF_DIAG_THREADS, 1, 1),
        threadgroup=(_SELF_DIAG_THREADS, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# MLX Metal kernels — fused XOR + popcount, one thread per output
# ---------------------------------------------------------------------------

# params: total, S, Wx, Wy, l, min_matches
_METAL_PAIRWISE_SOURCE = """
    uint idx = thread_position_in_grid.x;
    uint total = (uint)params[0];
    uint S = (uint)params[1];
    uint Wx = (uint)params[2];
    uint Wy = (uint)params[3];
    uint l = (uint)params[4];
    uint min_matches = (uint)params[5];

    if (idx >= total) return;

    // DIAG: row b against row b of by (self-kernels), else column c
    uint b = DIAG ? idx : idx / S;
    uint c = DIAG ? idx : idx % S;

    // PAD windows (0xFFFFFFFF, past a shorter sequence's) are skipped
    float acc = 0.0f;
    for (uint i = 0; i < Wx; i++) {
        uint32_t bx_val = bx_packed[b * Wx + i];
        if (bx_val == 0xFFFFFFFFu) continue;
        for (uint j = 0; j < Wy; j++) {
            uint32_t by_val = by_packed[c * Wy + j];
            if (by_val == 0xFFFFFFFFu) continue;
            uint32_t xored = bx_val ^ by_val;
            uint32_t mask = ((xored >> 1) | xored) & 0x55555555u;
            uint mm = popcount(mask);
            uint matches = l - mm;
            if (matches >= min_matches) {
                acc += table[l - matches];
            }
        }
    }
    result[idx] = acc;
"""


@cache
def _mlx_pairwise_kernel(diag: bool):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_fused_cross_diagonal" if diag else "gkm_fused_pairwise",
        input_names=["bx_packed", "by_packed", "table", "params"],
        output_names=["result"],
        source=_METAL_PAIRWISE_SOURCE.replace("DIAG", "true" if diag else "false"),
    )


def _fused_pairwise_packed_mlx(bx_packed, by_packed, table, l, min_matches, diag=False):
    """Fused pairwise [B, S] via Metal kernel, one thread per pair (diag: [B],
    row b against row b of by_packed)."""
    import mlx.core as mx

    B, Wx = bx_packed.shape
    S, Wy = by_packed.shape
    total = B if diag else B * S
    table_mlx = mx.array(np.asarray(table, dtype=np.float32))
    params = mx.array([total, S, Wx, Wy, l, min_matches], dtype=mx.int32)
    block = min(total, 256)
    grid = ((total + block - 1) // block) * block
    result = _mlx_pairwise_kernel(diag)(
        inputs=[bx_packed, by_packed, table_mlx, params],
        template=[],
        grid=(grid, 1, 1),
        threadgroup=(block, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[mx.float32],
    )[0]
    return result if diag else result.reshape(B, S)


# ---------------------------------------------------------------------------
# CUDA and Metal: mutant self-kernels (_mutant_diag_numba on the GPU).
# One thread block per (position, sequence) computes all 4 mutant bases at
# once via symmetry and single-popcount deltas, without building/uploading
# new_f or new_rc. A tiny B-block prep kernel computes per-sequence window
# counts and RC-pairing flags once per batch.
# ---------------------------------------------------------------------------

_MUTANT_DIAG_CUDA = r"""
#define PAD_WINDOW 0xFFFFFFFFu

__device__ __forceinline__ int n_mismatch(unsigned int a, unsigned int b)
{
    unsigned int x = a ^ b;
    return __popc(((x >> 1) | x) & 0x55555555u);
}

__device__ __forceinline__ unsigned int rc_u32(unsigned int w, int l)
{
    unsigned int out = 0u;
    for (int k = 0; k < l; k++) {
        out |= (3u - ((w >> (2 * k)) & 3u)) << (2 * (l - 1 - k));
    }
    return out;
}

extern "C" __global__ void mutant_diag_prep(
    const unsigned int* __restrict__ fwd, const unsigned int* __restrict__ rc,
    int* __restrict__ counts, unsigned char* __restrict__ paired,
    int B, int W, int l, int has_rc)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x, nt = blockDim.x;
    __shared__ int s_n;
    __shared__ int s_unpaired;
    if (tid == 0) { s_n = W; s_unpaired = 0; }
    __syncthreads();
    long long row = (long long)b * W;
    for (int i = tid; i < W; i += nt) {
        if (fwd[row + i] == PAD_WINDOW) {
            atomicMin(&s_n, i);
            break;
        }
    }
    __syncthreads();
    int n = s_n;
    if (has_rc) {
        int bad = 0;
        for (int k = tid; k < n; k += nt) {
            if (rc[row + (W - 1 - k)] != rc_u32(fwd[row + k], l)) {
                bad = 1;
                break;
            }
        }
        if (bad) atomicExch(&s_unpaired, 1);
        __syncthreads();
    }
    if (tid == 0) {
        counts[b] = n;
        paired[b] = (has_rc && s_unpaired) ? 0 : 1;
    }
}

extern "C" __global__ void mutant_diag(
    const unsigned int* __restrict__ fwd, const unsigned int* __restrict__ rc,
    const int* __restrict__ counts, const unsigned char* __restrict__ paired,
    const unsigned char* __restrict__ w, int w_stride, int weighted,
    const double* __restrict__ table, const double* __restrict__ diag,
    double* __restrict__ out, int B, int L, int W, int l, int has_rc)
{
    __shared__ double s_table[17];
    __shared__ double s_up[17];
    __shared__ double s_dn[17];
    __shared__ double red[4][8];

    int tid = threadIdx.x, nt = blockDim.x;
    if (tid <= l) {
        double t = table[tid];
        s_table[tid] = t;
        s_up[tid] = (tid < l) ? (table[tid + 1] - t) : 0.0;
        s_dn[tid] = (tid > 0) ? (table[tid - 1] - t) : 0.0;
    }
    __syncthreads();

    long long item = (long long)blockIdx.x;  // p * B + b
    long long LB = (long long)L * B;
    int b = (int)(item % B), p = (int)(item / B);
    int n = counts[b];
    int a_s = max(0, p - l + 1), a_e = min(p + 1, n);
    if (a_s >= a_e) {
        if (tid < 4) out[tid * LB + item] = diag[b];
        return;
    }

    const unsigned int* f = fwd + (long long)b * W;
    const unsigned int* r_row = rc + (long long)b * W;
    const unsigned char* wb = w + (long long)b * w_stride;
    int m_len = a_e - a_s;
    int n_pairs = m_len * m_len;

    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;

    // Forward block: 2 * (I x ~I)
    for (int i = a_s; i < a_e; i++) {
        unsigned int u = f[i];
        int sh_i = 2 * (p - i);
        unsigned int a = (u >> sh_i) & 3u;
        double d_all = 0.0, d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        for (int j = tid; j < n; j += nt) {
            if (j >= a_s && j < a_e) continue;
            unsigned int cj = f[j];
            double wj = weighted ? (double)wb[j] : 1.0;
            int m = n_mismatch(u, cj);
            unsigned int base = (cj >> sh_i) & 3u;
            if (base == a) {
                d_all += wj * s_up[m];
            } else {
                double val = wj * s_dn[m];
                if (base == 0u) d0 += val;
                else if (base == 1u) d1 += val;
                else if (base == 2u) d2 += val;
                else d3 += val;
            }
        }
        double w2 = 2.0 * (weighted ? (double)wb[i] : 1.0);
        if (a != 0u) t0 += w2 * (d_all + d0);
        if (a != 1u) t1 += w2 * (d_all + d1);
        if (a != 2u) t2 += w2 * (d_all + d2);
        if (a != 3u) t3 += w2 * (d_all + d3);
    }

    // Forward block: 2 * upper_strict(I x I)
    for (int idx = tid; idx < n_pairs; idx += nt) {
        int di = idx / m_len, dj = idx - di * m_len;
        if (di >= dj) continue;
        int i = a_s + di, j = a_s + dj;
        unsigned int u = f[i], uj = f[j];
        int sh_i = 2 * (p - i), sh_j = 2 * (p - j);
        unsigned int cl_i = u & ~(3u << sh_i);
        unsigned int cl_j = uj & ~(3u << sh_j);
        double old_val = s_table[n_mismatch(u, uj)];
        double wij = 2.0 * (weighted ? (double)wb[i] * (double)wb[j] : 1.0);
        t0 += wij * (s_table[n_mismatch(cl_i, cl_j)] - old_val);
        t1 += wij * (s_table[n_mismatch(cl_i | (1u << sh_i), cl_j | (1u << sh_j))] - old_val);
        t2 += wij * (s_table[n_mismatch(cl_i | (2u << sh_i), cl_j | (2u << sh_j))] - old_val);
        t3 += wij * (s_table[n_mismatch(cl_i | (3u << sh_i), cl_j | (3u << sh_j))] - old_val);
    }

    if (has_rc) {
        bool is_paired = paired[b] != 0;
        double rc_mul = is_paired ? 2.0 : 1.0;
        // RC block: (I x ~I), doubled when paired
        for (int i = a_s; i < a_e; i++) {
            unsigned int u = f[i];
            int sh_i = 2 * (p - i);
            unsigned int a = (u >> sh_i) & 3u;
            double d_all = 0.0, d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            for (int k = tid; k < n; k += nt) {
                if (k >= a_s && k < a_e) continue;
                unsigned int rk = r_row[W - 1 - k];
                double wk = weighted ? (double)wb[k] : 1.0;
                int m = n_mismatch(u, rk);
                unsigned int base = (rk >> sh_i) & 3u;
                if (base == a) {
                    d_all += wk * s_up[m];
                } else {
                    double val = wk * s_dn[m];
                    if (base == 0u) d0 += val;
                    else if (base == 1u) d1 += val;
                    else if (base == 2u) d2 += val;
                    else d3 += val;
                }
            }
            double wmul = rc_mul * (weighted ? (double)wb[i] : 1.0);
            if (a != 0u) t0 += wmul * (d_all + d0);
            if (a != 1u) t1 += wmul * (d_all + d1);
            if (a != 2u) t2 += wmul * (d_all + d2);
            if (a != 3u) t3 += wmul * (d_all + d3);
        }

        // RC block: (I x I)
        for (int idx = tid; idx < n_pairs; idx += nt) {
            int di = idx / m_len, dk = idx - di * m_len;
            if (is_paired && di > dk) continue;
            int i = a_s + di, k = a_s + dk;
            unsigned int u = f[i], rk = r_row[W - 1 - k];
            int sh_i = 2 * (p - i), sh_k = 2 * (l - 1 - (p - k));
            unsigned int cl_i = u & ~(3u << sh_i);
            unsigned int cl_k = rk & ~(3u << sh_k);
            double old_val = s_table[n_mismatch(u, rk)];
            double wik = ((is_paired && dk > di) ? 2.0 : 1.0)
                       * (weighted ? (double)wb[i] * (double)wb[k] : 1.0);
            t0 += wik * (s_table[n_mismatch(cl_i, cl_k | (3u << sh_k))] - old_val);
            t1 += wik * (s_table[n_mismatch(cl_i | (1u << sh_i), cl_k | (2u << sh_k))] - old_val);
            t2 += wik * (s_table[n_mismatch(cl_i | (2u << sh_i), cl_k | (1u << sh_k))] - old_val);
            t3 += wik * (s_table[n_mismatch(cl_i | (3u << sh_i), cl_k)] - old_val);
        }

        // Unpaired RC block: (~I x I)
        if (!is_paired) {
            for (int k = a_s; k < a_e; k++) {
                unsigned int rk = r_row[W - 1 - k];
                int sh_k = 2 * (l - 1 - (p - k));
                unsigned int ar = (rk >> sh_k) & 3u;
                double d_all = 0.0, d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                for (int i = tid; i < n; i += nt) {
                    if (i >= a_s && i < a_e) continue;
                    unsigned int fi = f[i];
                    double wi = weighted ? (double)wb[i] : 1.0;
                    int m = n_mismatch(fi, rk);
                    unsigned int bf = (fi >> sh_k) & 3u;
                    if (bf == ar) {
                        d_all += wi * s_up[m];
                    } else {
                        double val = wi * s_dn[m];
                        if (bf == 0u) d0 += val;
                        else if (bf == 1u) d1 += val;
                        else if (bf == 2u) d2 += val;
                        else d3 += val;
                    }
                }
                double wk = weighted ? (double)wb[k] : 1.0;
                if (ar != 3u) t0 += wk * (d_all + d3);
                if (ar != 2u) t1 += wk * (d_all + d2);
                if (ar != 1u) t2 += wk * (d_all + d1);
                if (ar != 0u) t3 += wk * (d_all + d0);
            }
        }
    }

    int lane = tid & 31, warp = tid >> 5, n_warps = nt >> 5;
    double vals[4] = {t0, t1, t2, t3};
    for (int v = 0; v < 4; v++) {
        double a = vals[v];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) red[v][warp] = a;
    }
    __syncthreads();
    if (tid < 4) {
        double s = 0.0;
        for (int q = 0; q < n_warps; q++) s += red[tid][q];
        out[tid * LB + item] = diag[b] + s;
    }
}
"""

_METAL_MUTANT_DIAG_PREP = """
    uint b = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint nt = threads_per_threadgroup.x;
    uint B = (uint)params[0], W = (uint)params[1], l = (uint)params[2];
    int has_rc = params[3];
    if (b >= B) return;
    threadgroup atomic_uint s_n;
    threadgroup atomic_uint s_unpaired;
    if (tid == 0u) {
        atomic_store_explicit(&s_n, W, memory_order_relaxed);
        atomic_store_explicit(&s_unpaired, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = b * W;
    for (uint i = tid; i < W; i += nt) {
        if (fwd[row + i] == 0xFFFFFFFFu) {
            atomic_fetch_min_explicit(&s_n, i, memory_order_relaxed);
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = atomic_load_explicit(&s_n, memory_order_relaxed);
    if (has_rc) {
        uint bad = 0u;
        for (uint k = tid; k < n; k += nt) {
            uint fk = fwd[row + k];
            uint rcf = 0u;
            for (uint d = 0u; d < l; d++) {
                rcf |= (3u - ((fk >> (2u * d)) & 3u)) << (2u * (l - 1u - d));
            }
            if (rc[row + (W - 1u - k)] != rcf) { bad = 1u; break; }
        }
        if (bad) atomic_store_explicit(&s_unpaired, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        counts[b] = (int)n;
        paired[b] = (uchar)((has_rc && atomic_load_explicit(&s_unpaired, memory_order_relaxed)) ? 0 : 1);
    }
"""

_METAL_MUTANT_DIAG = """
    int B = params[0], L = params[1], W = params[2], l = params[3];
    int has_rc = params[4], weighted = params[5], w_stride = params[6];
    uint tid = thread_position_in_threadgroup.x;
    uint nt = threads_per_threadgroup.x;
    threadgroup float s_table[17];
    threadgroup float s_up[17];
    threadgroup float s_dn[17];
    threadgroup float red[4][8];

    if ((int)tid <= l) {
        float t = table[tid];
        s_table[tid] = t;
        s_up[tid] = ((int)tid < l) ? (table[tid + 1] - t) : 0.0f;
        s_dn[tid] = (tid > 0u) ? (table[tid - 1] - t) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long item = (long)threadgroup_position_in_grid.x;
    long LB = (long)L * B;
    int b = (int)(item % B), p = (int)(item / B);
    int n = counts[b];
    int a_s = max(0, p - l + 1), a_e = min(p + 1, n);
    if (a_s >= a_e) {
        if (tid < 4u) out[(long)tid * LB + item] = diag[b];
        return;
    }

    const device uint* f = fwd + (long)b * W;
    const device uint* r_row = rc + (long)b * W;
    const device uchar* wb = w + (long)b * w_stride;
    int m_len = a_e - a_s;
    int n_pairs = m_len * m_len;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    for (int i = a_s; i < a_e; i++) {
        uint u = f[i];
        int sh_i = 2 * (p - i);
        uint a = (u >> sh_i) & 3u;
        float d_all = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int j = (int)tid; j < n; j += (int)nt) {
            if (j >= a_s && j < a_e) continue;
            uint cj = f[j];
            float wj = weighted ? (float)wb[j] : 1.0f;
            int m = n_mismatch(u, cj);
            uint base = (cj >> sh_i) & 3u;
            if (base == a) {
                d_all += wj * s_up[m];
            } else {
                float val = wj * s_dn[m];
                if (base == 0u) d0 += val;
                else if (base == 1u) d1 += val;
                else if (base == 2u) d2 += val;
                else d3 += val;
            }
        }
        float w2 = 2.0f * (weighted ? (float)wb[i] : 1.0f);
        if (a != 0u) t0 += w2 * (d_all + d0);
        if (a != 1u) t1 += w2 * (d_all + d1);
        if (a != 2u) t2 += w2 * (d_all + d2);
        if (a != 3u) t3 += w2 * (d_all + d3);
    }

    for (int idx = (int)tid; idx < n_pairs; idx += (int)nt) {
        int di = idx / m_len, dj = idx - di * m_len;
        if (di >= dj) continue;
        int i = a_s + di, j = a_s + dj;
        uint u = f[i], uj = f[j];
        int sh_i = 2 * (p - i), sh_j = 2 * (p - j);
        uint cl_i = u & ~(3u << sh_i);
        uint cl_j = uj & ~(3u << sh_j);
        float old_val = s_table[n_mismatch(u, uj)];
        float wij = 2.0f * (weighted ? (float)wb[i] * (float)wb[j] : 1.0f);
        t0 += wij * (s_table[n_mismatch(cl_i, cl_j)] - old_val);
        t1 += wij * (s_table[n_mismatch(cl_i | (1u << sh_i), cl_j | (1u << sh_j))] - old_val);
        t2 += wij * (s_table[n_mismatch(cl_i | (2u << sh_i), cl_j | (2u << sh_j))] - old_val);
        t3 += wij * (s_table[n_mismatch(cl_i | (3u << sh_i), cl_j | (3u << sh_j))] - old_val);
    }

    if (has_rc) {
        bool is_paired = paired[b] != 0;
        float rc_mul = is_paired ? 2.0f : 1.0f;
        for (int i = a_s; i < a_e; i++) {
            uint u = f[i];
            int sh_i = 2 * (p - i);
            uint a = (u >> sh_i) & 3u;
            float d_all = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k = (int)tid; k < n; k += (int)nt) {
                if (k >= a_s && k < a_e) continue;
                uint rk = r_row[W - 1 - k];
                float wk = weighted ? (float)wb[k] : 1.0f;
                int m = n_mismatch(u, rk);
                uint base = (rk >> sh_i) & 3u;
                if (base == a) {
                    d_all += wk * s_up[m];
                } else {
                    float val = wk * s_dn[m];
                    if (base == 0u) d0 += val;
                    else if (base == 1u) d1 += val;
                    else if (base == 2u) d2 += val;
                    else d3 += val;
                }
            }
            float wmul = rc_mul * (weighted ? (float)wb[i] : 1.0f);
            if (a != 0u) t0 += wmul * (d_all + d0);
            if (a != 1u) t1 += wmul * (d_all + d1);
            if (a != 2u) t2 += wmul * (d_all + d2);
            if (a != 3u) t3 += wmul * (d_all + d3);
        }

        for (int idx = (int)tid; idx < n_pairs; idx += (int)nt) {
            int di = idx / m_len, dk = idx - di * m_len;
            if (is_paired && di > dk) continue;
            int i = a_s + di, k = a_s + dk;
            uint u = f[i], rk = r_row[W - 1 - k];
            int sh_i = 2 * (p - i), sh_k = 2 * (l - 1 - (p - k));
            uint cl_i = u & ~(3u << sh_i);
            uint cl_k = rk & ~(3u << sh_k);
            float old_val = s_table[n_mismatch(u, rk)];
            float wik = ((is_paired && dk > di) ? 2.0f : 1.0f)
                      * (weighted ? (float)wb[i] * (float)wb[k] : 1.0f);
            t0 += wik * (s_table[n_mismatch(cl_i, cl_k | (3u << sh_k))] - old_val);
            t1 += wik * (s_table[n_mismatch(cl_i | (1u << sh_i), cl_k | (2u << sh_k))] - old_val);
            t2 += wik * (s_table[n_mismatch(cl_i | (2u << sh_i), cl_k | (1u << sh_k))] - old_val);
            t3 += wik * (s_table[n_mismatch(cl_i | (3u << sh_i), cl_k)] - old_val);
        }

        if (!is_paired) {
            for (int k = a_s; k < a_e; k++) {
                uint rk = r_row[W - 1 - k];
                int sh_k = 2 * (l - 1 - (p - k));
                uint ar = (rk >> sh_k) & 3u;
                float d_all = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int i = (int)tid; i < n; i += (int)nt) {
                    if (i >= a_s && i < a_e) continue;
                    uint fi = f[i];
                    float wi = weighted ? (float)wb[i] : 1.0f;
                    int m = n_mismatch(fi, rk);
                    uint bf = (fi >> sh_k) & 3u;
                    if (bf == ar) {
                        d_all += wi * s_up[m];
                    } else {
                        float val = wi * s_dn[m];
                        if (bf == 0u) d0 += val;
                        else if (bf == 1u) d1 += val;
                        else if (bf == 2u) d2 += val;
                        else d3 += val;
                    }
                }
                float wk = weighted ? (float)wb[k] : 1.0f;
                if (ar != 3u) t0 += wk * (d_all + d3);
                if (ar != 2u) t1 += wk * (d_all + d2);
                if (ar != 1u) t2 += wk * (d_all + d1);
                if (ar != 0u) t3 += wk * (d_all + d0);
            }
        }
    }

    float vals[4] = {t0, t1, t2, t3};
    for (int v = 0; v < 4; v++) {
        float a = simd_sum(vals[v]);
        if (thread_index_in_simdgroup == 0) red[v][simdgroup_index_in_threadgroup] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float s = 0.0f;
        for (uint g = 0u; g < (nt + 31u) / 32u; g++) s += red[tid][g];
        out[(long)tid * LB + item] = diag[b] + s;
    }
"""

_METAL_MUTANT_DIAG_HEADER = """
inline int n_mismatch(uint a, uint b) {
    uint x = a ^ b;
    return popcount(((x >> 1) | x) & 0x55555555u);
}
"""

_MUTANT_DIAG_THREADS = 128


@cache
def _cuda_mutant_diag_mod():
    import cupy as cp

    return cp.RawModule(code=_MUTANT_DIAG_CUDA, options=("--use_fast_math",))


@cache
def _metal_mutant_diag_prep():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_mutant_diag_prep",
        input_names=["fwd", "rc", "params"],
        output_names=["counts", "paired"],
        source=_METAL_MUTANT_DIAG_PREP,
    )


@cache
def _metal_mutant_diag():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_mutant_diag",
        input_names=["fwd", "rc", "counts", "paired", "w", "table", "diag", "params"],
        output_names=["out"],
        source=_METAL_MUTANT_DIAG,
        header=_METAL_MUTANT_DIAG_HEADER,
    )


def _mutant_diag_device(bx, bx_rc, diag, w, table, l, L):
    """K_raw(mutant, mutant) [4, L, B] on bx's device (CUDA or MLX); w is [B or 1, W]
    uint8 window weights, or None."""
    dev = device_of(bx)
    B, W = bx.shape
    has_rc = bx_rc is not None
    weighted = w is not None
    w_stride = 0 if not weighted else row_stride(w, W)
    if dev == "cuda":
        import cupy as cp

        if B == 0 or L == 0:
            return cp.empty((4, L, B), dtype=cp.float64)
        fwd = cp.ascontiguousarray(bx, dtype=cp.uint32)
        rc = (
            cp.ascontiguousarray(bx_rc, dtype=cp.uint32)
            if has_rc
            else cp.empty(1, dtype=cp.uint32)
        )
        w_d = (
            cp.ascontiguousarray(cp.asarray(w, dtype=cp.uint8))
            if weighted
            else cp.empty(1, dtype=cp.uint8)
        )
        mod = _cuda_mutant_diag_mod()
        counts = cp.empty(B, dtype=cp.int32)
        paired = cp.empty(B, dtype=cp.uint8)
        mod.get_function("mutant_diag_prep")(
            (B,),
            (_MUTANT_DIAG_THREADS,),
            (
                fwd,
                rc,
                counts,
                paired,
                np.int32(B),
                np.int32(W),
                np.int32(l),
                np.int32(1 if has_rc else 0),
            ),
        )
        out = cp.empty(4 * L * B, dtype=cp.float64)
        mod.get_function("mutant_diag")(
            (L * B,),
            (_MUTANT_DIAG_THREADS,),
            (
                fwd,
                rc,
                counts,
                paired,
                w_d,
                np.int32(w_stride),
                np.int32(1 if weighted else 0),
                cp.asarray(table, dtype=cp.float64),
                cp.asarray(diag, dtype=cp.float64),
                out,
                np.int32(B),
                np.int32(L),
                np.int32(W),
                np.int32(l),
                np.int32(1 if has_rc else 0),
            ),
        )
        return out.reshape(4, L, B)
    import mlx.core as mx

    if B == 0 or L == 0:
        return mx.zeros((4, L, B), dtype=mx.float32)
    fwd = mx.array(bx).astype(mx.uint32)
    rc = mx.array(bx_rc).astype(mx.uint32) if has_rc else mx.zeros((1,), dtype=mx.uint32)
    w_mx = (
        mx.array(np.ascontiguousarray(w, dtype=np.uint8).ravel())
        if weighted
        else mx.zeros((1,), dtype=mx.uint8)
    )
    prep_params = mx.array([B, W, l, int(has_rc)], dtype=mx.int32)
    counts, paired = _metal_mutant_diag_prep()(
        inputs=[fwd, rc, prep_params],
        template=[],
        grid=(B * _MUTANT_DIAG_THREADS, 1, 1),
        threadgroup=(_MUTANT_DIAG_THREADS, 1, 1),
        output_shapes=[(B,), (B,)],
        output_dtypes=[mx.int32, mx.uint8],
    )
    params = mx.array(
        [B, L, W, l, int(has_rc), int(weighted), w_stride], dtype=mx.int32
    )
    out = _metal_mutant_diag()(
        inputs=[
            fwd,
            rc,
            counts,
            paired,
            w_mx,
            mx.array(np.asarray(table, dtype=np.float32)),
            mx.array(diag).astype(mx.float32),
            params,
        ],
        template=[],
        grid=(L * B * _MUTANT_DIAG_THREADS, 1, 1),
        threadgroup=(_MUTANT_DIAG_THREADS, 1, 1),
        output_shapes=[(4 * L * B,)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(4, L, B)


def _fused_pairwise_packed_gpu(bx_packed, by_packed, table, l, min_matches):
    """Fused pairwise CUDA kernel: bx [B, Wx], by [S, Wy] packed uint32.

    The kernel reads columns as [Wy, S] (adjacent threads, adjacent SVs), so
    by is transposed per call.
    """
    import cupy as cp

    bx_packed = cp.ascontiguousarray(bx_packed)
    B, Wx = bx_packed.shape
    S, Wy = by_packed.shape
    by_t = cp.ascontiguousarray(by_packed.T)
    table_gpu = cp.asarray(table, dtype=cp.float64)
    result = cp.empty(B * S, dtype=cp.float64)

    total = B * S
    block = 256
    grid = (total + block - 1) // block
    shared_mem = (l + 1) * 8 + Wx * 4

    _cuda_kernel(_FUSED_PAIRWISE_IDX_CUDA, "fused_pairwise_idx")(
        (grid,),
        (block,),
        (
            bx_packed,
            by_t,
            table_gpu,
            result,
            np.int64(total),
            np.int32(S),
            np.int32(Wx),
            np.int32(Wy),
            np.int32(l),
            np.int32(min_matches),
        ),
        shared_mem=shared_mem,
    )
    return result.reshape(B, S)
