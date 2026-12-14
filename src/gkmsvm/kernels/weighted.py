"""Center-weighted gapped k-mer kernels (LS-GKM -t 4 wgkm, -t 5 wgkmrbf).

The -t 2 kernel with a weight on every window: window i of a sequence with W
windows weighs

    wt_i = min(M, floor(M 2^(-|W/2 - i| / H) + 1))    (W/2 rounded down)

an integer in 1..M, so windows near the sequence center count up to M times
more than those at the ends. A window of the reverse complement carries the
weight of the forward window it came from (RC window j: wt_{W-1-j}). Then

    K_raw(x, y) = sum_{i,j} wt_i(x) wt_j(y) h(m(x_i, y_j))   (+ the RC block)

with h the -t 2 (estimated l-mer, truncated) table. As in LS-GKM
(gkmkernel_new_object in libsvm_gkm.c), weights depend only on a window's
position and the sequence length.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numba import njit, prange

from gkmsvm.kernels.esttrunc import EstTruncGkmKernel
from gkmsvm.kernels.primitives import (
    _counts,
    _packed_mismatches,
    _rc_window,
    _spans,
    row_stride,
)
from gkmsvm.kernels.rbf import RbfKernel


def _window_weights(W: int, M: int, H: float) -> np.ndarray:
    """[W] uint8 window weights, as LS-GKM computes them."""
    center = W // 2
    dist = np.abs(center - np.arange(W))
    wt = np.floor(M * np.exp(-1 * np.log(2) * dist / H) + 1)
    return np.minimum(wt, M).astype(np.uint8)


@njit(parallel=True, cache=True, fastmath=True)
def _brute_weighted_numba(bx, wx, by, wy, table, l, min_matches):
    """[B, S]: sum over window pairs of wx[b, i] wy[s, j] table[m]. wx, wy:
    [B or 1, Wx], [S or 1, Wy] (one row: shared by every row); PAD windows
    are skipped."""
    B = bx.shape[0]
    S = by.shape[0]
    sx, sy = _spans(bx), _spans(by)
    result = np.empty((B, S), dtype=np.float64)
    for idx in prange(B * S):
        b, s = idx // S, idx % S
        wxb = wx[min(np.int64(b), wx.shape[0] - 1)]
        wys = wy[min(np.int64(s), wy.shape[0] - 1)]
        acc = 0.0
        for i in range(sx[b, 0], sx[b, 1]):
            u = bx[b, i]
            row = 0.0
            for j in range(sy[s, 0], sy[s, 1]):
                matches = l - _packed_mismatches(u, by[s, j])
                if matches >= min_matches:
                    row += wys[j] * table[l - matches]
            acc += wxb[i] * row
        result[b, s] = acc
    return result


@njit(inline="always")
def _weighted_block(a, wa, c, wc, symmetric, table):
    """sum over i, j of wa[i] wc[j] table[m(a[i], c[j])]; for a symmetric block
    (wc == wa and g(a[i], c[j]) == g(a[j], c[i])) only pairs j >= i."""
    W = a.shape[0]
    diag = 0.0
    off = 0.0
    for i in range(W):
        u = a[i]
        row = 0.0
        for j in range(i + 1 if symmetric else 0, W):
            row += wc[j] * table[_packed_mismatches(u, c[j])]
        off += wa[i] * row
        if symmetric:
            diag += wa[i] * wc[i] * table[_packed_mismatches(u, c[i])]
    return diag + 2.0 * off if symmetric else off


@njit(parallel=True, cache=True, fastmath=True)
def _self_diagonal_weighted_numba(bx, bx_rc, w, table, l):
    """K_raw(x, x) [B] from packed forward windows and optional RC windows.

    In forward order the RC windows (rev[k] = rc(fwd[k])) carry the forward
    weights, and g(fwd[i], rc(fwd[k])) is symmetric in i, k, so both blocks
    visit each unordered pair once. A row whose RC block isn't the reverse
    complement of its forward one visits every RC pair. w: [B or 1, W]
    forward weights (row_weights); a padded row is its first n windows.
    """
    B, W = bx.shape
    has_rc = bx_rc.shape[1] > 0
    counts = _counts(bx)
    result = np.empty(B, dtype=np.float64)
    for b in prange(B):
        n = counts[b]
        fwd = bx[b, :n]
        wb = w[min(np.int64(b), w.shape[0] - 1), :n]
        acc = _weighted_block(fwd, wb, fwd, wb, True, table)
        if has_rc:
            rev = np.empty(n, dtype=np.uint32)
            paired = True
            for k in range(n):
                rk = bx_rc[b, W - 1 - k]
                rev[k] = rk
                if paired and rk != _rc_window(fwd[k], l):
                    paired = False
            acc += _weighted_block(fwd, wb, rev, wb, paired, table)
        result[b] = acc
    return result


@njit(inline="always")
def _weighted_one_side_delta(u, shift, a, c, wc, a_s, a_e, d_up, d_dn):
    """Weighted single-popcount delta over j outside [a_s, a_e) when u changes at
    shift from base a to v != a. Returns (d_all, d0, d1, d2, d3)."""
    d_all = 0.0
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    n = c.shape[0]
    for j in range(a_s):
        cj = c[j]
        wj = wc[j]
        m = _packed_mismatches(u, cj)
        base = (cj >> shift) & np.uint32(3)
        if base == a:
            d_all += wj * d_up[m]
        elif base == np.uint32(0):
            d0 += wj * d_dn[m]
        elif base == np.uint32(1):
            d1 += wj * d_dn[m]
        elif base == np.uint32(2):
            d2 += wj * d_dn[m]
        else:
            d3 += wj * d_dn[m]
    for j in range(a_e, n):
        cj = c[j]
        wj = wc[j]
        m = _packed_mismatches(u, cj)
        base = (cj >> shift) & np.uint32(3)
        if base == a:
            d_all += wj * d_up[m]
        elif base == np.uint32(0):
            d0 += wj * d_dn[m]
        elif base == np.uint32(1):
            d1 += wj * d_dn[m]
        elif base == np.uint32(2):
            d2 += wj * d_dn[m]
        else:
            d3 += wj * d_dn[m]
    return d_all, d0, d1, d2, d3


@njit(inline="always")
def _weighted_one_side_delta_rev(u, shift, a, rc_row, wb, W, n, a_s, a_e, d_up, d_dn):
    """Weighted single-popcount delta against r[k] = rc_row[W - 1 - k] (weight wb[k])."""
    d_all = 0.0
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    for k in range(a_s):
        rk = rc_row[W - 1 - k]
        wk = wb[k]
        m = _packed_mismatches(u, rk)
        base = (rk >> shift) & np.uint32(3)
        if base == a:
            d_all += wk * d_up[m]
        elif base == np.uint32(0):
            d0 += wk * d_dn[m]
        elif base == np.uint32(1):
            d1 += wk * d_dn[m]
        elif base == np.uint32(2):
            d2 += wk * d_dn[m]
        else:
            d3 += wk * d_dn[m]
    for k in range(a_e, n):
        rk = rc_row[W - 1 - k]
        wk = wb[k]
        m = _packed_mismatches(u, rk)
        base = (rk >> shift) & np.uint32(3)
        if base == a:
            d_all += wk * d_up[m]
        elif base == np.uint32(0):
            d0 += wk * d_dn[m]
        elif base == np.uint32(1):
            d1 += wk * d_dn[m]
        elif base == np.uint32(2):
            d2 += wk * d_dn[m]
        else:
            d3 += wk * d_dn[m]
    return d_all, d0, d1, d2, d3


@njit(parallel=True, cache=True, fastmath=True)
def _mutant_diag_weighted_numba(fwd, rc, diag, w, table, l, L):
    """K_raw(mutant, mutant) [4, L, B] with window weights via symmetry and
    single-popcount deltas. In forward order, RC window r[k] = rc[b, W - 1 - k]
    carries forward weight wb[k], avoiding per-item reversed weight copies."""
    B, W = fwd.shape
    has_rc = rc.shape[1] > 0
    counts = _counts(fwd)
    paired = np.ones(B, dtype=np.bool_)
    if has_rc:
        for b in prange(B):
            n = counts[b]
            ok = True
            for k in range(n):
                if rc[b, W - 1 - k] != _rc_window(fwd[b, k], l):
                    ok = False
                    break
            paired[b] = ok
    d_up = np.zeros(l + 1, dtype=np.float64)
    d_dn = np.zeros(l + 1, dtype=np.float64)
    for m in range(l):
        d_up[m] = table[m + 1] - table[m]
    for m in range(1, l + 1):
        d_dn[m] = table[m - 1] - table[m]
    out = np.empty((4, L, B), dtype=np.float64)
    for item in prange(L * B):
        p, b = item // B, item % B
        n = counts[b]
        a_s, a_e = max(0, p - l + 1), min(p + 1, n)
        if a_s >= a_e:
            db = diag[b]
            out[0, p, b] = db
            out[1, p, b] = db
            out[2, p, b] = db
            out[3, p, b] = db
            continue
        f = fwd[b, :n]
        wb = w[min(np.int64(b), w.shape[0] - 1), :n]
        t0 = 0.0
        t1 = 0.0
        t2 = 0.0
        t3 = 0.0
        for i in range(a_s, a_e):
            u = f[i]
            wi = wb[i]
            sh_i = np.uint32(2 * (p - i))
            a = (u >> sh_i) & np.uint32(3)
            da, d0, d1, d2, d3 = _weighted_one_side_delta(
                u, sh_i, a, f, wb, a_s, a_e, d_up, d_dn
            )
            w2 = 2.0 * wi
            if a != np.uint32(0):
                t0 += w2 * (da + d0)
            if a != np.uint32(1):
                t1 += w2 * (da + d1)
            if a != np.uint32(2):
                t2 += w2 * (da + d2)
            if a != np.uint32(3):
                t3 += w2 * (da + d3)
            cl_i = u & ~(np.uint32(3) << sh_i)
            for j in range(i + 1, a_e):
                uj = f[j]
                sh_j = np.uint32(2 * (p - j))
                cl_j = uj & ~(np.uint32(3) << sh_j)
                old_val = table[_packed_mismatches(u, uj)]
                wij = w2 * wb[j]
                t0 += wij * (table[_packed_mismatches(cl_i, cl_j)] - old_val)
                t1 += wij * (
                    table[
                        _packed_mismatches(
                            cl_i | (np.uint32(1) << sh_i), cl_j | (np.uint32(1) << sh_j)
                        )
                    ]
                    - old_val
                )
                t2 += wij * (
                    table[
                        _packed_mismatches(
                            cl_i | (np.uint32(2) << sh_i), cl_j | (np.uint32(2) << sh_j)
                        )
                    ]
                    - old_val
                )
                t3 += wij * (
                    table[
                        _packed_mismatches(
                            cl_i | (np.uint32(3) << sh_i), cl_j | (np.uint32(3) << sh_j)
                        )
                    ]
                    - old_val
                )
        if has_rc:
            rc_row = rc[b]
            is_paired = paired[b]
            rc_mul = 2.0 if is_paired else 1.0
            for i in range(a_s, a_e):
                u = f[i]
                wi = wb[i]
                sh_i = np.uint32(2 * (p - i))
                a = (u >> sh_i) & np.uint32(3)
                da, d0, d1, d2, d3 = _weighted_one_side_delta_rev(
                    u, sh_i, a, rc_row, wb, W, n, a_s, a_e, d_up, d_dn
                )
                wmul = rc_mul * wi
                if a != np.uint32(0):
                    t0 += wmul * (da + d0)
                if a != np.uint32(1):
                    t1 += wmul * (da + d1)
                if a != np.uint32(2):
                    t2 += wmul * (da + d2)
                if a != np.uint32(3):
                    t3 += wmul * (da + d3)
                cl_i = u & ~(np.uint32(3) << sh_i)
                k_start = i if is_paired else a_s
                for k in range(k_start, a_e):
                    rk = rc_row[W - 1 - k]
                    sh_k = np.uint32(2 * (l - 1 - (p - k)))
                    cl_k = rk & ~(np.uint32(3) << sh_k)
                    old_val = table[_packed_mismatches(u, rk)]
                    wik = (2.0 if (is_paired and k > i) else 1.0) * wi * wb[k]
                    t0 += wik * (
                        table[_packed_mismatches(cl_i, cl_k | (np.uint32(3) << sh_k))]
                        - old_val
                    )
                    t1 += wik * (
                        table[
                            _packed_mismatches(
                                cl_i | (np.uint32(1) << sh_i),
                                cl_k | (np.uint32(2) << sh_k),
                            )
                        ]
                        - old_val
                    )
                    t2 += wik * (
                        table[
                            _packed_mismatches(
                                cl_i | (np.uint32(2) << sh_i),
                                cl_k | (np.uint32(1) << sh_k),
                            )
                        ]
                        - old_val
                    )
                    t3 += wik * (
                        table[_packed_mismatches(cl_i | (np.uint32(3) << sh_i), cl_k)]
                        - old_val
                    )
            if not is_paired:
                for k in range(a_s, a_e):
                    rk = rc_row[W - 1 - k]
                    wk = wb[k]
                    sh_k = np.uint32(2 * (l - 1 - (p - k)))
                    ar = (rk >> sh_k) & np.uint32(3)
                    da, d0, d1, d2, d3 = _weighted_one_side_delta(
                        rk, sh_k, ar, f, wb, a_s, a_e, d_up, d_dn
                    )
                    if ar != np.uint32(3):
                        t0 += wk * (da + d3)
                    if ar != np.uint32(2):
                        t1 += wk * (da + d2)
                    if ar != np.uint32(1):
                        t2 += wk * (da + d1)
                    if ar != np.uint32(0):
                        t3 += wk * (da + d0)
        db = diag[b]
        out[0, p, b] = db + t0
        out[1, p, b] = db + t1
        out[2, p, b] = db + t2
        out[3, p, b] = db + t3
    return out


# ---------------------------------------------------------------------------
# CUDA and Metal: weighted pair loops (brute force below the masked join's
# minimum rows, and self-kernels). Weights are [rows or 1, W] with a row
# stride, 0 when every row shares one row of weights.
# ---------------------------------------------------------------------------

_WEIGHTED_CUDA = r"""
#define PAD_WINDOW 0xFFFFFFFFu  // past a shorter sequence's windows: skipped

__device__ __forceinline__ int n_mismatch(unsigned int a, unsigned int b)
{
    unsigned int x = a ^ b;
    return __popc(((x >> 1) | x) & 0x55555555u);
}

// result[b, s] = sum_i wx[b, i] sum_j wy[s, j] table[m(bx[b, i], by[s, j])];
// by_t is [Wy, S] (adjacent threads read adjacent columns)
extern "C" __global__ void brute_weighted(
    const unsigned int* __restrict__ bx, const double* __restrict__ wx, int wx_stride,
    const unsigned int* __restrict__ by_t, const double* __restrict__ wy, int wy_stride,
    const double* __restrict__ table, double* __restrict__ result,
    long long total, int S, int Wx, int Wy, int l, int min_matches)
{
    __shared__ double s_table[17];
    for (int i = threadIdx.x; i <= l; i += blockDim.x) s_table[i] = table[i];
    __syncthreads();
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    long long b = idx / S;
    int s = (int)(idx % S);
    const double* wxb = wx + b * wx_stride;
    const double* wys = wy + (long long)s * wy_stride;
    double acc = 0.0;
    for (int i = 0; i < Wx; i++) {
        unsigned int u = bx[b * Wx + i];
        if (u == PAD_WINDOW) continue;
        double row = 0.0;
        for (int j = 0; j < Wy; j++) {
            unsigned int v = by_t[(long long)j * S + s];
            if (v == PAD_WINDOW) continue;
            int matches = l - n_mismatch(u, v);
            if (matches >= min_matches) row += wys[j] * s_table[l - matches];
        }
        acc += wxb[i] * row;
    }
    result[idx] = acc;
}

// result[b] = sum_i wx[b, i] sum_j wy[b, j] table[m(bx[b, i], by[b, j])]
extern "C" __global__ void cross_diag_weighted(
    const unsigned int* __restrict__ bx, const double* __restrict__ wx, int wx_stride,
    const unsigned int* __restrict__ by, const double* __restrict__ wy, int wy_stride,
    const double* __restrict__ table, double* __restrict__ result,
    int B, int Wx, int Wy, int l, int min_matches)
{
    __shared__ double s_table[17];
    for (int i = threadIdx.x; i <= l; i += blockDim.x) s_table[i] = table[i];
    __syncthreads();
    int b = blockDim.x * blockIdx.x + threadIdx.x;
    if (b >= B) return;
    const double* wxb = wx + (long long)b * wx_stride;
    const double* wyb = wy + (long long)b * wy_stride;
    double acc = 0.0;
    for (int i = 0; i < Wx; i++) {
        unsigned int u = bx[(long long)b * Wx + i];
        if (u == PAD_WINDOW) continue;
        double row = 0.0;
        for (int j = 0; j < Wy; j++) {
            unsigned int v = by[(long long)b * Wy + j];
            if (v == PAD_WINDOW) continue;
            int matches = l - n_mismatch(u, v);
            if (matches >= min_matches) row += wyb[j] * s_table[l - matches];
        }
        acc += wxb[i] * row;
    }
    result[b] = acc;
}
"""

# Metal: one thread per (row, column) pair, float32 sums (as the unweighted
# Metal brute force); params: total, S, Wx, Wy, l, min_matches, wx_stride,
# wy_stride
_METAL_BRUTE_W = """
    uint idx = thread_position_in_grid.x;
    uint total = (uint)params[0], S = (uint)params[1];
    uint Wx = (uint)params[2], Wy = (uint)params[3];
    uint l = (uint)params[4], min_matches = (uint)params[5];
    uint wxs = (uint)params[6], wys = (uint)params[7];
    if (idx >= total) return;
    // DIAG: row b against row b of by (self-kernels), else column c
    uint b = DIAG ? idx : idx / S, c = DIAG ? idx : idx % S;
    float acc = 0.0f;
    for (uint i = 0; i < Wx; i++) {
        uint32_t u = bx[b * Wx + i];
        if (u == 0xFFFFFFFFu) continue;
        float row = 0.0f;
        for (uint j = 0; j < Wy; j++) {
            uint32_t v = by[c * Wy + j];
            if (v == 0xFFFFFFFFu) continue;
            uint32_t x = u ^ v;
            uint matches = l - popcount(((x >> 1) | x) & 0x55555555u);
            if (matches >= min_matches) row += wy[c * wys + j] * table[l - matches];
        }
        acc += wx[b * wxs + i] * row;
    }
    result[idx] = acc;
"""


@cache
def _cuda_weighted():
    import cupy as cp

    return cp.RawModule(code=_WEIGHTED_CUDA)


@cache
def _metal_weighted(diag: bool):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_brute_weighted" + ("_diag" if diag else ""),
        input_names=["bx", "wx", "by", "wy", "table", "params"],
        output_names=["result"],
        source=_METAL_BRUTE_W.replace("DIAG", "true" if diag else "false"),
    )


def _brute_weighted_gpu(bx, wx, by, wy, table, l, min_matches, diag=False):
    """CUDA [B, S] brute force (diag: [B], row b against row b of by)."""
    import cupy as cp

    bx = cp.ascontiguousarray(bx, dtype=cp.uint32)
    B, Wx = bx.shape
    S, Wy = by.shape
    args_w = (cp.asarray(wx, dtype=cp.float64), np.int32(row_stride(wx, Wx)))
    args_wy = (cp.asarray(wy, dtype=cp.float64), np.int32(row_stride(wy, Wy)))
    table_d = cp.asarray(table, dtype=cp.float64)
    block = 256
    if diag:
        result = cp.empty(B, dtype=cp.float64)
        _cuda_weighted().get_function("cross_diag_weighted")(
            ((B + block - 1) // block,),
            (block,),
            (bx, *args_w, cp.ascontiguousarray(by, dtype=cp.uint32), *args_wy)
            + (table_d, result, np.int32(B), np.int32(Wx), np.int32(Wy))
            + (np.int32(l), np.int32(min_matches)),
        )
        return result
    total = B * S
    result = cp.empty(total, dtype=cp.float64)
    by_t = cp.ascontiguousarray(cp.asarray(by, dtype=cp.uint32).T)
    _cuda_weighted().get_function("brute_weighted")(
        ((total + block - 1) // block,),
        (block,),
        (bx, *args_w, by_t, *args_wy, table_d, result, np.int64(total))
        + (np.int32(S), np.int32(Wx), np.int32(Wy), np.int32(l))
        + (np.int32(min_matches),),
    )
    return result.reshape(B, S)


def _brute_weighted_mlx(bx, wx, by, wy, table, l, min_matches, diag=False):
    """Metal [B, S] brute force in float32 (diag: [B], row b against row b of by)."""
    import mlx.core as mx

    B, Wx = bx.shape
    S, Wy = by.shape
    total = B if diag else B * S
    params = [total, S, Wx, Wy, l, min_matches, row_stride(wx, Wx), row_stride(wy, Wy)]
    block = min(total, 256)
    out = _metal_weighted(diag)(
        inputs=[
            mx.array(np.asarray(bx, dtype=np.uint32)),
            mx.array(np.asarray(wx, dtype=np.float32)),
            mx.array(np.asarray(by, dtype=np.uint32)),
            mx.array(np.asarray(wy, dtype=np.float32)),
            mx.array(np.asarray(table, dtype=np.float32)),
            mx.array(params, dtype=mx.int32),
        ],
        template=[],
        grid=((total + block - 1) // block * block, 1, 1),
        threadgroup=(block, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[mx.float32],
    )[0]
    return out if diag else out.reshape(B, S)


class CenterWeightedGkmKernel(EstTruncGkmKernel):
    """Center-weighted gapped k-mer kernel (LS-GKM -t 4 / wgkm).

    The -t 2 kernel with integer window weights that decay with distance
    from the sequence center: M at the center, halving every H windows,
    at least 1 (see the module docstring).
    """

    def __init__(
        self,
        l: int,
        k: int,
        *,
        d: int = 3,
        M: int = 50,
        H: float = 50.0,
        normalize: bool = True,
        include_rc: bool = True,
    ):
        if not 1 <= M <= 255:
            raise ValueError(
                f"M must be in 1..255 (LS-GKM stores weights as uint8), got {M}"
            )
        if H <= 0:
            raise ValueError(f"H must be positive, got {H}")
        super().__init__(l, k, d=d, normalize=normalize, include_rc=include_rc)
        self.M = int(M)
        self.H = float(H)
        self._weights_cache: dict[int, np.ndarray] = {}

    def window_weights(self, W: int) -> np.ndarray:
        """[W] uint8 weights of a sequence's W windows (forward order)."""
        if W not in self._weights_cache:
            self._weights_cache[W] = _window_weights(W, self.M, self.H)
        return self._weights_cache[W]

    def _brute(self, bx, by, dev, wx=None, wy=None):
        """Weighted pair loop on bx's device."""
        args = (self._mismatch_table, self.l, self._min_matches)
        if dev == "cuda":
            return _brute_weighted_gpu(bx, wx, by, wy, *args)
        if dev == "mlx":
            return _brute_weighted_mlx(bx, wx, by, wy, *args)
        return _brute_weighted_numba(
            np.ascontiguousarray(bx),
            wx.astype(np.float64),
            np.ascontiguousarray(by),
            wy.astype(np.float64),
            *args,
        )

    def _self_diag_cpu(self, fwd, rc, w):
        return _self_diagonal_weighted_numba(
            fwd, rc, w.astype(np.float64), self._mismatch_table, self.l
        )

    def _mutant_diag_cpu(self, args, w, L):
        return _mutant_diag_weighted_numba(
            *args, w.astype(np.float64), self._mismatch_table, self.l, L
        )


class CenterWeightedRbfGkmKernel(RbfKernel):
    """Center-weighted RBF gapped k-mer kernel (LS-GKM -t 5 / wgkmrbf)."""

    def __init__(
        self,
        l: int,
        k: int,
        *,
        d: int = 3,
        M: int = 50,
        H: float = 50.0,
        gamma: float = 1.0,
        normalize: bool = True,
        include_rc: bool = True,
    ):
        super().__init__(
            CenterWeightedGkmKernel(
                l, k, d=d, M=M, H=H, normalize=True, include_rc=include_rc
            ),
            gamma,
        )
        self.d = d
        self.M = M
        self.H = H
