"""Exact l-mer weight table for prediction with non-RBF gkm kernels.

For -t 0, -t 1, -t 2 and -t 4 the decision value is linear in the query's windows
apart from the query's own normalization:

    f(x) = sum_i wt_i w(x_i) / sqrt(K_raw(x, x)) + b
    w(u) = sum_sv c_sv * K_raw(u, sv),   c_sv = alpha_sv / sqrt(K_raw(sv, sv))

(c_sv = alpha_sv without normalization), where u is an l-mer, K_raw(u, sv)
counts the SV's reverse complement when the kernel does, and wt_i is the
query window's weight (1 except for -t 4, kernels/weighted.py). So
prediction costs W table lookups plus the query self-kernel, independent of
the SV count.

The table is built without touching window pairs. Let V[v] = sum of c_sv
(times the window's weight) over every occurrence of l-mer v in an SV (and
its RC). Since the pair weight g(u, v) = table[m(u ^ v)] depends only on the
2-bit Hamming weight m(u ^ v), w(u) = sum_v V[v] g(u ^ v) is a single XOR
convolution over (Z_2)^(2l). With the radix-4 Walsh-Hadamard transform H
(H H = 4^l I), H(g) is radial in the 2-bit Hamming weight and given in closed
form by quaternary Krawtchouk polynomials (O(l^2)), so

    w = H(H(V) * H(g) / 4^l)

costs two in-place WHT passes over V (O(l 4^l), independent of SVs and d),
and applies to every mismatch-table kernel with l <= MAX_TABLE_L (including
-t 0 without d, -t 1, and d > 3).
"""

from __future__ import annotations

from math import comb

import numpy as np
from numba import njit, prange

from gkmsvm.kernels.primitives import _popcount, _rc_window

# 4^12 float64 = 128 MB; larger l falls back to the kernel path
MAX_TABLE_L = 12


@njit(inline="always")
def _wht4_block_inplace(buf, stages):
    """In-place radix-4 WHT over a small 1D contiguous buffer [4^stages]."""
    n = buf.shape[0]
    for st in range(stages):
        sh = 2 * st
        h = 1 << sh
        mask = h - 1
        for j in range(n >> 2):
            i = ((j >> sh) << (sh + 2)) | (j & mask)
            a0, a1, a2, a3 = buf[i], buf[i + h], buf[i + 2 * h], buf[i + 3 * h]
            s01, d01, s23, d23 = a0 + a1, a0 - a1, a2 + a3, a2 - a3
            buf[i] = s01 + s23
            buf[i + h] = d01 + d23
            buf[i + 2 * h] = s01 - s23
            buf[i + 3 * h] = d01 - d23


@njit(parallel=True, cache=True)
def _wht4_low_stages(a, s):
    """In-place radix-4 WHT over low digits 0..s-1 in cache-resident 4^s blocks."""
    blk = 1 << (2 * s)
    n_blk = a.shape[0] >> (2 * s)
    for b in prange(n_blk):
        _wht4_block_inplace(a[b * blk : (b + 1) * blk], s)


@njit(parallel=True, cache=True)
def _wht4_hi_chunk(a, start_st, n_st):
    """In-place radix-4 WHT over digits start_st .. start_st + n_st - 1.

    Gathers 4^n_st strided tiles of 8 consecutive elements (1 cache line) into
    L1, runs n_st stages in L1, and scatters back — cutting DRAM passes n_st-fold.
    """
    n = a.shape[0]
    lo_sh = 2 * start_st
    lo_span = 1 << lo_sh
    m = 1 << (2 * n_st)
    tile = 8 if lo_span >= 8 else lo_span
    n_lo_tiles = lo_span // tile
    n_hi = n >> (2 * (start_st + n_st))
    total_jobs = n_hi * n_lo_tiles
    for job in prange(total_jobs):
        hi_idx = job // n_lo_tiles
        lo_t = job - hi_idx * n_lo_tiles
        base = (hi_idx << (lo_sh + 2 * n_st)) + lo_t * tile
        buf = np.empty((m, tile), dtype=np.float64)
        for r in range(m):
            off = base + (r << lo_sh)
            for t in range(tile):
                buf[r, t] = a[off + t]
        for st in range(n_st):
            sh = 2 * st
            h = 1 << sh
            hmask = h - 1
            for j in range(m >> 2):
                i = ((j >> sh) << (sh + 2)) | (j & hmask)
                i1, i2, i3 = i + h, i + 2 * h, i + 3 * h
                for t in range(tile):
                    a0, a1, a2, a3 = buf[i, t], buf[i1, t], buf[i2, t], buf[i3, t]
                    s01, d01, s23, d23 = a0 + a1, a0 - a1, a2 + a3, a2 - a3
                    buf[i, t] = s01 + s23
                    buf[i1, t] = d01 + d23
                    buf[i2, t] = s01 - s23
                    buf[i3, t] = d01 - d23
        for r in range(m):
            off = base + (r << lo_sh)
            for t in range(tile):
                a[off + t] = buf[r, t]


def _wht4(a, l):
    """In-place unnormalized Walsh-Hadamard transform of a [4^l], cache-blocked."""
    if l <= 0:
        return
    s = min(l, 6)  # 4^6 float64 = 32 KB in L1
    _wht4_low_stages(a, s)
    st = s
    while st < l:
        g = min(3, l - st)  # 4^3 * 8 * 8 B = 4 KB in L1
        _wht4_hi_chunk(a, st, g)
        st += g


@njit(parallel=True, cache=True)
def _wht4_hi_convolve(a, hat, l, s):
    """Fused (H_hi x I) -> (*= hat[r_hi + r_lo]) -> (H_hi x I) on a [4^l].

    With s = 6 (4^s = 4096), processes 8-element low-index cache-line tiles in
    parallel: gathers [4^(l-s), 8] into L1/L2, runs forward H_hi, applies the
    radial Krawtchouk spectrum, runs inverse H_hi, and writes back in 1 DRAM pass.
    """
    hi_st = l - s
    m = 1 << (2 * hi_st)
    lo_sh = 2 * s
    lo_span = 1 << lo_sh
    tile = 8 if lo_span >= 8 else lo_span
    n_tiles = lo_span // tile
    r_hi_arr = np.empty(m, dtype=np.int64)
    for r in range(m):
        u = np.uint32(r)
        r_hi_arr[r] = _popcount(((u >> np.uint32(1)) | u) & np.uint32(0x55555555))
    for lt in prange(n_tiles):
        lo0 = lt * tile
        r_lo = np.empty(tile, dtype=np.int64)
        for t in range(tile):
            u = np.uint32(lo0 + t)
            r_lo[t] = _popcount(((u >> np.uint32(1)) | u) & np.uint32(0x55555555))
        buf = np.empty((m, tile), dtype=np.float64)
        for r in range(m):
            off = (r << lo_sh) + lo0
            for t in range(tile):
                buf[r, t] = a[off + t]
        # Forward H_hi
        for st in range(hi_st):
            sh = 2 * st
            h = 1 << sh
            hmask = h - 1
            for j in range(m >> 2):
                i = ((j >> sh) << (sh + 2)) | (j & hmask)
                i1, i2, i3 = i + h, i + 2 * h, i + 3 * h
                for t in range(tile):
                    a0, a1, a2, a3 = buf[i, t], buf[i1, t], buf[i2, t], buf[i3, t]
                    s01, d01, s23, d23 = a0 + a1, a0 - a1, a2 + a3, a2 - a3
                    buf[i, t] = s01 + s23
                    buf[i1, t] = d01 + d23
                    buf[i2, t] = s01 - s23
                    buf[i3, t] = d01 - d23
        # Radial spectrum multiply
        for r in range(m):
            rh = r_hi_arr[r]
            for t in range(tile):
                buf[r, t] *= hat[rh + r_lo[t]]
        # Inverse H_hi
        for st in range(hi_st):
            sh = 2 * st
            h = 1 << sh
            hmask = h - 1
            for j in range(m >> 2):
                i = ((j >> sh) << (sh + 2)) | (j & hmask)
                i1, i2, i3 = i + h, i + 2 * h, i + 3 * h
                for t in range(tile):
                    a0, a1, a2, a3 = buf[i, t], buf[i1, t], buf[i2, t], buf[i3, t]
                    s01, d01, s23, d23 = a0 + a1, a0 - a1, a2 + a3, a2 - a3
                    buf[i, t] = s01 + s23
                    buf[i1, t] = d01 + d23
                    buf[i2, t] = s01 - s23
                    buf[i3, t] = d01 - d23
        for r in range(m):
            off = (r << lo_sh) + lo0
            for t in range(tile):
                a[off + t] = buf[r, t]


def _krawtchouk_spectrum(table: np.ndarray, l: int) -> np.ndarray:
    """WHT eigenvalues hat_g[r] / 4^l (r = 0..l) of g(z) = table[m(z)].

    For each 2-bit digit, summing the Walsh character chi_y(x) over x in
    {1, 2, 3} gives +3 when y == 0 and -1 when y != 0, so the WHT of
    [m(z) == m] at y depends only on r = m(y) and equals the quaternary
    Krawtchouk polynomial sum_j (-1)^j 3^(m-j) C(r, j) C(l-r, m-j).
    """
    t = np.asarray(table, dtype=np.float64)
    scale = 1.0 / (4**l)
    hat = np.zeros(l + 1, dtype=np.float64)
    for r in range(l + 1):
        acc = 0.0
        for m in range(min(l + 1, len(t))):
            tm = float(t[m])
            if tm == 0.0:
                continue
            km = 0.0
            for j in range(max(0, m - (l - r)), min(m, r) + 1):
                term = comb(r, j) * comb(l - r, m - j) * (3 ** (m - j))
                km += -term if (j & 1) else term
            acc += tm * km
        hat[r] = acc * scale
    return hat


@njit(parallel=True, cache=True)
def _apply_radial_spectrum(fv, hat):
    """In-place multiply fv[z] *= hat[m(z)], where m(z) is the count of
    non-zero 2-bit digits in z."""
    n = fv.shape[0]
    for z in prange(n):
        u = np.uint32(z)
        r = _popcount(((u >> np.uint32(1)) | u) & np.uint32(0x55555555))
        fv[z] *= hat[r]


@njit(parallel=True, cache=True)
def _zero_array(a):
    """Zero a float64 array in parallel (first-touch across threads)."""
    for i in prange(a.shape[0]):
        a[i] = 0.0


@njit(cache=True)
def _accum_unweighted(V, packed, coef, n):
    """Accumulate V[k] += coef[s] for each valid packed window k < n."""
    S, W = packed.shape
    lim = np.uint32(n)
    for s in range(S):
        c = coef[s]
        for i in range(W):
            k = packed[s, i]
            if k < lim:
                V[k] += c


@njit(cache=True)
def _accum_unweighted_rc(V, packed, coef, l, n):
    """Accumulate both forward V[k] and RC V[rc(k)] in one pass (faster than
    scanning all 4^l entries in _fold_rc_V_numba when S * W < 4^l / 2)."""
    S, W = packed.shape
    lim = np.uint32(n)
    for s in range(S):
        c = coef[s]
        for i in range(W):
            k = packed[s, i]
            if k < lim:
                V[k] += c
                V[_rc_window(k, l)] += c


@njit(cache=True)
def _accum_weighted(V, packed, coef, wx, n):
    """Accumulate V[k] += coef[s] * wx[row, i] for each valid packed window k < n."""
    S, W = packed.shape
    lim = np.uint32(n)
    w_multi = wx.shape[0] > 1
    for s in range(S):
        c = coef[s]
        wr = s if w_multi else 0
        for i in range(W):
            k = packed[s, i]
            if k < lim:
                V[k] += c * wx[wr, i]


@njit(cache=True)
def _accum_weighted_rc(V, packed, coef, wx, l, n):
    """Weighted forward + RC accumulation in one pass when S * W < 4^l / 2."""
    S, W = packed.shape
    lim = np.uint32(n)
    w_multi = wx.shape[0] > 1
    for s in range(S):
        c = coef[s]
        wr = s if w_multi else 0
        for i in range(W):
            k = packed[s, i]
            if k < lim:
                val = c * wx[wr, i]
                V[k] += val
                V[_rc_window(k, l)] += val


@njit(parallel=True, cache=True)
def _fold_rc_V_numba(V, l):
    """V[v] <- V[v] + V[rc(v)] in parallel (each pair touched once, race-free)."""
    n = V.shape[0]
    for u in prange(n):
        u32 = np.uint32(u)
        rc_u = _rc_window(u32, l)
        if u32 < rc_u:
            s = V[u] + V[rc_u]
            V[u] = s
            V[rc_u] = s
        elif u32 == rc_u:
            V[u] *= 2.0


def sv_lmer_weights(
    kernel, sv_packed, sv_rc_packed, sv_weights, *, rc_from_fwd: bool = False
) -> np.ndarray:
    """V [4^l] float64: V[v] = sum_sv c_sv (window-weighted occurrences of l-mer v
    in the SV's forward windows and, with sv_rc_packed or rc_from_fwd, its RC ones),
    from packed SV windows on CPU and sv_weights [S] c_sv."""
    l = kernel.l
    n = 4**l
    coef = np.ascontiguousarray(sv_weights, dtype=np.float64)
    # Window weights follow each SV's own windows; an RC window carries the
    # weight of the forward window it came from (row_weights, rc=True). PAD
    # (past a shorter SV's windows) is left out (k >= n).
    V = np.empty(n, dtype=np.float64)
    _zero_array(V)
    if rc_from_fwd and kernel.include_rc:
        packed = np.ascontiguousarray(sv_packed, dtype=np.uint32)
        w = kernel.row_weights(packed, rc=False)
        if packed.size < (n >> 3):
            if w is None:
                _accum_unweighted_rc(V, packed, coef, l, n)
            else:
                _accum_weighted_rc(
                    V, packed, coef, np.ascontiguousarray(w, dtype=np.uint8), l, n
                )
        else:
            if w is None:
                _accum_unweighted(V, packed, coef, n)
            else:
                _accum_weighted(
                    V, packed, coef, np.ascontiguousarray(w, dtype=np.uint8), n
                )
            _fold_rc_V_numba(V, l)
        return V
    blocks = [(sv_packed, False)] + (
        [(sv_rc_packed, True)]
        if (not rc_from_fwd and sv_rc_packed is not None)
        else []
    )
    for packed, rc in blocks:
        packed = np.ascontiguousarray(packed, dtype=np.uint32)
        w = kernel.row_weights(packed, rc=rc)
        if w is None:
            _accum_unweighted(V, packed, coef, n)
        else:
            _accum_weighted(
                V, packed, coef, np.ascontiguousarray(w, dtype=np.uint8), n
            )
    return V


def build_lmer_table(
    kernel, sv_packed, sv_rc_packed, sv_weights, *, rc_from_fwd: bool = False
) -> np.ndarray | None:
    """Table w over all 4^l packed l-mers, or None if the kernel has no table.

    sv_packed, sv_rc_packed: [S, W] uint32 packed SV windows (forward and RC;
        sv_rc_packed is None when the kernel has no RC term).
    sv_weights: [S] c_sv as above.
    """
    l = kernel.l
    table = getattr(kernel, "_mismatch_table", None)
    if l > MAX_TABLE_L or table is None:
        return None
    fv = sv_lmer_weights(
        kernel, sv_packed, sv_rc_packed, sv_weights, rc_from_fwd=rc_from_fwd
    )
    hat = _krawtchouk_spectrum(table, l)
    s = min(l, 6)
    _wht4_low_stages(fv, s)
    if l > s:
        _wht4_hi_convolve(fv, hat, l, s)
    else:
        _apply_radial_spectrum(fv, hat)
    _wht4_low_stages(fv, s)
    return fv
