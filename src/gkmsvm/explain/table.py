"""The explain table (-t 0/1/2): every l-mer's attribution, precomputed with
Walsh-Hadamard transforms, so a sequence costs one lookup per window."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from gkmsvm.backend import get_array_module
from gkmsvm.explain.common import _batches, _explain_V, _inv_dx
from gkmsvm.kernels.primitives import _popcount
from gkmsvm.lmer_table import _krawtchouk_spectrum, _wht4

# ---------------------------------------------------------------------------
# Explain table: every window's attribution, precomputed for non-RBF kernels
# ---------------------------------------------------------------------------
# A pair (query window u, SV l-mer v) adds V[v] times a weight that depends
# only on its mismatch count m and, at each position k, on the 2-bit delta
# d = (u ^ v)_k (the SV's base is u_k ^ d): alpha(m) when d == 0, else kappa(m)
# (or the perturbation deltas). So window u's attribution is
#
#     A[u, d, k] = sum_v V[v] G_kd(u ^ v),   G_kd(z) = [z_k == d] t_d(m(z)),
#
# an XOR convolution over the 4^l l-mers. With the Walsh-Hadamard transform H
# (H H = 4^l I), A[:, d, k] = H(H(V) H(G_kd)) / 4^l. G_kd factors across digit
# k and the remaining l-1 digits, so H(G_kd)[z] / 4^l is closed-form via
# quaternary Krawtchouk polynomials over l-1 digits times the 2-bit Walsh sign
# chi_{z_k}(d) (O(l^2), no 4^l filter arrays or filter WHTs); a table costs
# 1 + 4l transforms. A query window then reads its [4, l] row. Exact up to
# rounding; nothing per SV and no neighbor cutoff, so -t 0 works too. RBF
# models have no table (their SV weights depend on the query).

# 4^12 x 4 x 12 float64 = 6.4 GB
_EXPLAIN_TABLE_MAX_L = 12
# Largest table "auto" builds: [4^11, 4, 11] float64 is 1.5 GB
_EXPLAIN_TABLE_BYTES = 2 * 2**30
# "auto" builds a table once a call's estimated net saving over the l-mer path
# exceeds building it: building costs ~1.2e-8 s per entry of 4^l x l (with the
# closed-form Krawtchouk filter: ~1.48e-8 on a 9800X3D DDR5, ~6.3e-9 est. on an
# M5; l=11 ~680 ms on 9800X3D), against (windows * neighbors) * _EXPLAIN_VISIT_S
# minus the CPU table-lookup + host round-trip floor on CUDA (_EXPLAIN_TABLE_ROW_S).
_EXPLAIN_TABLE_BUILD_S = 1.2e-8
_EXPLAIN_VISIT_S = {"cpu": 1.6e-9, "cuda": 0.25e-9, "mlx": 0.5e-9}
_EXPLAIN_TABLE_ROW_S = {"cpu": 0.0, "cuda": 8e-5, "mlx": 0.0}


@njit(inline="always")
def _wht4_rows_small(blk, stages):
    """In-place radix-4 WHT over rows of blk [4^stages, C] in cache."""
    m, C = blk.shape
    for st in range(stages):
        sh = 2 * st
        h = 1 << sh
        hmask = h - 1
        for j in range(m >> 2):
            i = ((j >> sh) << (sh + 2)) | (j & hmask)
            i1, i2, i3 = i + h, i + 2 * h, i + 3 * h
            for c in range(C):
                a0, a1, a2, a3 = blk[i, c], blk[i1, c], blk[i2, c], blk[i3, c]
                s01, d01, s23, d23 = a0 + a1, a0 - a1, a2 + a3, a2 - a3
                blk[i, c] = s01 + s23
                blk[i1, c] = d01 + d23
                blk[i2, c] = s01 - s23
                blk[i3, c] = d01 - d23


@njit(parallel=True, cache=True)
def _fill_and_wht_low(fv, hat_a, hat_b, l, s_lo, out_2d):
    """Fused _fill_products + low-digit WHT stages 0..s_lo-1 in L2-resident blocks.

    Computes out[z, d, k] = fv[z] * H(G_kd)[z] / 4^l inside a [4^s_lo, 4*l]
    block, runs s_lo radix-4 WHT stages in cache, and writes out_2d once.
    """
    blk_n = 1 << (2 * s_lo)
    n_blk = fv.shape[0] >> (2 * s_lo)
    C = 4 * l
    for b in prange(n_blk):
        z0 = b * blk_n
        blk = np.empty((blk_n, C), dtype=np.float64)
        for dz in range(blk_n):
            z = z0 + dz
            f = fv[z]
            u = np.uint32(z)
            r = _popcount(((u >> np.uint32(1)) | u) & np.uint32(0x55555555))
            for k in range(l):
                zk = (u >> np.uint32(2 * k)) & np.uint32(3)
                if zk == 0:
                    a_val = f * hat_a[r]
                    b_val = f * hat_b[r]
                    blk[dz, k] = a_val
                    blk[dz, l + k] = b_val
                    blk[dz, 2 * l + k] = b_val
                    blk[dz, 3 * l + k] = b_val
                else:
                    a_val = f * hat_a[r - 1]
                    b_val = f * hat_b[r - 1]
                    blk[dz, k] = a_val
                    if zk == 1:
                        blk[dz, l + k] = -b_val
                        blk[dz, 2 * l + k] = b_val
                        blk[dz, 3 * l + k] = -b_val
                    elif zk == 2:
                        blk[dz, l + k] = b_val
                        blk[dz, 2 * l + k] = -b_val
                        blk[dz, 3 * l + k] = -b_val
                    else:
                        blk[dz, l + k] = -b_val
                        blk[dz, 2 * l + k] = -b_val
                        blk[dz, 3 * l + k] = b_val
        _wht4_rows_small(blk, s_lo)
        out_2d[z0 : z0 + blk_n] = blk


@njit(parallel=True, cache=True)
def _wht4_rows_hi_chunk(a, start_st, n_st):
    """Cache-blocked radix-4 WHT over digits start_st .. start_st + n_st - 1
    down the rows of a [4^l, C] (gathers 4^n_st strided rows into L1)."""
    n, C = a.shape
    lo_sh = 2 * start_st
    lo_span = 1 << lo_sh
    m = 1 << (2 * n_st)
    n_hi = n >> (2 * (start_st + n_st))
    total_jobs = n_hi * lo_span
    for job in prange(total_jobs):
        hi_idx = job // lo_span
        lo_idx = job - hi_idx * lo_span
        base = (hi_idx << (lo_sh + 2 * n_st)) + lo_idx
        buf = np.empty((m, C), dtype=np.float64)
        for r in range(m):
            row = a[base + (r << lo_sh)]
            for c in range(C):
                buf[r, c] = row[c]
        _wht4_rows_small(buf, n_st)
        for r in range(m):
            row = a[base + (r << lo_sh)]
            for c in range(C):
                row[c] = buf[r, c]


def _wht4_rows(a, l, start_st=0):
    """_wht4 down the rows of a [4^l, C] from stage start_st..l-1, cache-blocked."""
    st = start_st
    while st < l:
        g = min(3, l - st)  # 4^3 * 44 * 8 B = 22.5 KB in L1
        _wht4_rows_hi_chunk(a, st, g)
        st += g


@njit(parallel=True, cache=True)
def _fill_and_wht_low_imp(fv, hat_a, l, s_lo, out_2d):
    """Fused product fill + low-digit WHT for importance mode (d == 0 only,
    [4^l, l] = 4x smaller than hypothetical)."""
    blk_n = 1 << (2 * s_lo)
    n_blk = fv.shape[0] >> (2 * s_lo)
    for b in prange(n_blk):
        z0 = b * blk_n
        blk = np.empty((blk_n, l), dtype=np.float64)
        for dz in range(blk_n):
            z = z0 + dz
            f = fv[z]
            u = np.uint32(z)
            r = _popcount(((u >> np.uint32(1)) | u) & np.uint32(0x55555555))
            for k in range(l):
                zk = (u >> np.uint32(2 * k)) & np.uint32(3)
                blk[dz, k] = f * (hat_a[r] if zk == 0 else hat_a[r - 1])
        _wht4_rows_small(blk, s_lo)
        out_2d[z0 : z0 + blk_n] = blk


def _build_explain_table_importance(V, table_a, l):
    """A [4^l, l] float64 importance-only table (d == 0 channel of
    _build_explain_table): 4x smaller and ~4x faster to build, fitting l=12
    within _EXPLAIN_TABLE_BYTES."""
    n = 4**l
    fv = V.astype(np.float64)
    _wht4(fv, l)
    hat_a = _krawtchouk_spectrum(table_a[:l], l - 1) * 0.25
    A = np.empty((n, l), dtype=np.float64)
    s_lo = min(l, 5)
    _fill_and_wht_low_imp(fv, hat_a, l, s_lo, A)
    del fv
    _wht4_rows(A, l, start_st=s_lo)
    return A


def _build_explain_table(V, table_a, table_b, l):
    """A [4^l, 4, l] float64 (see above) from V and the tables t_0 = table_a,
    t_1..3 = table_b at mismatch count m."""
    n = 4**l
    fv = V.astype(np.float64)  # copy
    _wht4(fv, l)
    # _krawtchouk_spectrum divides by 4^(l-1); multiply by 1/4 for 1/4^l
    hat_a = _krawtchouk_spectrum(table_a[:l], l - 1) * 0.25
    hat_b = _krawtchouk_spectrum(table_b[1 : l + 1], l - 1) * 0.25
    # Fused product fill + low-digit WHT (s_lo <= 5: 360 KB in L2 at l=11),
    # then 3-stage L1-blocked passes over remaining high digits
    A = np.empty((n, 4, l))
    A_2d = A.reshape(n, 4 * l)
    s_lo = min(l, 5)
    _fill_and_wht_low(fv, hat_a, hat_b, l, s_lo, A_2d)
    del fv
    _wht4_rows(A_2d, l, start_st=s_lo)
    return A


@njit(parallel=True, cache=True, fastmath=True)
def _explain_table_cpu(packed_x, inv_dx, A, l, seqlen, perturbation, wx):
    """[B, 4, seqlen] attributions: each window u adds A[u, d, k] to base u_k ^ d
    at position i + k (perturbation: d == 0 goes to the other three bases),
    times its window weight wx[b, i] (wx [B or 1, W], [1, 0] when unweighted).
    PAD (past a shorter sequence's windows) is no l-mer and adds nothing."""
    B, W = packed_x.shape
    n_lmers = A.shape[0]
    weighted = wx.shape[1] > 0
    out = np.zeros((B, 4, seqlen))
    for b in prange(B):
        acc = out[b]
        wxb = wx[min(np.int64(b), wx.shape[0] - 1)]
        for i in range(W):
            u = packed_x[b, i]
            if np.int64(u) >= n_lmers:
                continue
            a = wxb[i] if weighted else 1.0
            for k in range(l):
                uk = int((u >> np.uint32(2 * k)) & np.uint32(3))
                pos = i + k
                if perturbation:
                    a0 = a * A[u, 0, k]
                    for h in range(4):
                        if h != uk:
                            acc[h, pos] += a0
                else:
                    acc[uk, pos] += a * A[u, 0, k]
                for d in range(1, 4):
                    acc[uk ^ d, pos] += a * A[u, d, k]
        acc *= inv_dx[b]
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _explain_table_cpu_imp(packed_x, inv_dx, A_imp, l, seqlen, wx):
    """[B, 4, seqlen] importance attributions from A_imp [4^l, l] (d == 0 only):
    writes only the reference base u_k at each position."""
    B, W = packed_x.shape
    n_lmers = A_imp.shape[0]
    weighted = wx.shape[1] > 0
    out = np.zeros((B, 4, seqlen))
    for b in prange(B):
        acc = out[b]
        wxb = wx[min(np.int64(b), wx.shape[0] - 1)]
        for i in range(W):
            u = packed_x[b, i]
            if np.int64(u) >= n_lmers:
                continue
            a = wxb[i] if weighted else 1.0
            for k in range(l):
                uk = int((u >> np.uint32(2 * k)) & np.uint32(3))
                acc[uk, i + k] += a * A_imp[u, k]
        acc *= inv_dx[b]
    return out


def _explain_table(
    model,
    n_rows,
    n_windows,
    dmax,
    device,
    table_a,
    table_b,
    perturbation,
    gamma,
    *,
    importance=False,
):
    """The cached explain table for this mode, built if model.use_explain_table
    calls for it, or None."""
    from gkmsvm.kernels.lmer_index import neighbor_count

    use = model.use_explain_table
    base = model.kernel.base
    l = base.l
    if use is False or gamma is not None or l > _EXPLAIN_TABLE_MAX_L:
        return None
    tables = model._explain_tables
    if importance:
        if False in tables:
            return tables[False][:, 0, :]
        key = "importance"
        channels = 1
        build_scale = 0.25
    else:
        key = perturbation
        channels = 4
        build_scale = 1.0
    if key not in tables:
        build_s = build_scale * _EXPLAIN_TABLE_BUILD_S * 4**l * l
        visits = n_windows * neighbor_count(l, max(dmax, 0))
        visit_s = _EXPLAIN_VISIT_S.get(device, _EXPLAIN_VISIT_S["cpu"])
        lookup_s = n_rows * _EXPLAIN_TABLE_ROW_S.get(device, 0.0)
        if use == "auto" and (
            4**l * channels * l * 8 > _EXPLAIN_TABLE_BYTES
            or visits * visit_s - lookup_s < build_s
        ):
            return None
        if importance:
            tables[key] = _build_explain_table_importance(
                _explain_V(model), table_a, l
            )
        else:
            tables[key] = _build_explain_table(
                _explain_V(model), table_a, table_b, l
            )
    return tables[key]


def _explain_with_table(
    model, x, A, perturbation, batch_size, verbose, lengths, *, importance=False
):
    """GkmExplain from the explain table, on CPU; results go back to x's device."""
    from gkmsvm.backend import to_cpu

    base = model.kernel.base
    xp = get_array_module(x)
    x_cpu = to_cpu(x)
    seqlen = x_cpu.shape[-1]
    if importance:
        out = np.concatenate(
            [
                _explain_table_cpu_imp(
                    packed_x,
                    _inv_dx(base, packed_x, packed_x_rc),
                    A,
                    base.l,
                    seqlen,
                    wx,
                )
                for _, packed_x, packed_x_rc, wx in _batches(
                    base, x_cpu, lengths, batch_size, verbose
                )
            ]
        )
    else:
        out = np.concatenate(
            [
                _explain_table_cpu(
                    packed_x,
                    _inv_dx(base, packed_x, packed_x_rc),
                    A,
                    base.l,
                    seqlen,
                    perturbation,
                    wx,
                )
                for _, packed_x, packed_x_rc, wx in _batches(
                    base, x_cpu, lengths, batch_size, verbose
                )
            ]
        )
    return out if xp is np else xp.asarray(out)
