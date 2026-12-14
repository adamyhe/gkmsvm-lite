"""Numba kernels: the per-SV pair loop and the l-mer path (SV l-mer weights V,
or RBF weights over the l-mer index)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from gkmsvm.kernels.packed import PAD_WINDOW
from gkmsvm.kernels.primitives import _packed_mismatches


@njit(cache=True)
def _precompute_mask_mismatches(masks, levels, l):
    """Precompute compact [n_masks, max_m] uint8 mismatch positions and 2-bit
    deltas so CPU explain inner loops avoid bitscanning at runtime."""
    n = masks.shape[0]
    max_m = 0
    for t in range(n):
        if levels[t] > max_m:
            max_m = levels[t]
    cols = max(1, max_m)
    pos = np.zeros((n, cols), dtype=np.uint8)
    delta = np.zeros((n, cols), dtype=np.uint8)
    for t in range(n):
        m = masks[t]
        j = 0
        for k in range(l):
            d_k = (m >> np.uint32(2 * k)) & np.uint32(3)
            if d_k != np.uint32(0):
                pos[t, j] = k
                delta[t, j] = d_k
                j += 1
    return pos, delta


@njit(parallel=True, cache=True, fastmath=True)
def _explain_cpu(
    packed_x,
    packed_y,
    table_a,
    table_b,
    eff_coef,
    l,
    min_matches,
    seqlen,
    perturbation,
    wx,
    wy,
    importance=False,
):
    """[B, 4, seqlen] attributions of packed_x [B, W] against packed_y [S, Wy];
    wx [B or 1, W], wy [S or 1, Wy]: window weights ([1, 0] when unweighted).
    PAD windows (past shorter sequences' windows) are skipped."""
    B, W = packed_x.shape
    S_c, Wy = packed_y.shape
    weighted = wx.shape[1] > 0
    result = np.zeros((B, 4, seqlen), dtype=np.float64)
    for b in prange(B):
        wxb = wx[min(np.int64(b), wx.shape[0] - 1)]
        for s in range(S_c):
            ec = eff_coef[b, s]
            wys = wy[min(np.int64(s), wy.shape[0] - 1)]
            for i in range(W):
                bx_val = packed_x[b, i]
                if bx_val == PAD_WINDOW:
                    continue
                for j in range(Wy):
                    by_val = packed_y[s, j]
                    if by_val == PAD_WINDOW:
                        continue
                    mm = _packed_mismatches(bx_val, by_val)
                    if l - mm < min_matches:
                        continue
                    ew = ec * wxb[i] * wys[j] if weighted else ec
                    av = ew * table_a[mm]
                    if importance:
                        if av == 0.0:
                            continue
                        for k in range(l):
                            bx_k = int((bx_val >> np.uint32(2 * k)) & np.uint32(3))
                            by_k = int((by_val >> np.uint32(2 * k)) & np.uint32(3))
                            if bx_k == by_k:
                                result[b, bx_k, k + i] += av
                        continue
                    bv = ew * table_b[mm]
                    for k in range(l):
                        bx_k = int((bx_val >> np.uint32(2 * k)) & np.uint32(3))
                        by_k = int((by_val >> np.uint32(2 * k)) & np.uint32(3))
                        pos = k + i
                        if not perturbation:
                            result[b, by_k, pos] += av if bx_k == by_k else bv
                        elif bx_k == by_k:
                            for h in range(4):
                                if h != by_k:
                                    result[b, h, pos] += av
                        else:
                            result[b, by_k, pos] += bv
    return result


@njit(inline="always")
def _flush_window_full(acc, i, u, total_av, loc, l, perturbation):
    """Fold one window's L1-resident loc[4, l] + total_av into acc [4, seqlen]."""
    for k in range(l):
        uk = int((u >> np.uint32(2 * k)) & np.uint32(3))
        pos = i + k
        m_av = total_av + loc[0, k]
        if not perturbation:
            acc[uk, pos] += m_av
            acc[uk ^ 1, pos] += loc[1, k]
            acc[uk ^ 2, pos] += loc[2, k]
            acc[uk ^ 3, pos] += loc[3, k]
        else:
            acc[uk ^ 1, pos] += m_av + loc[1, k]
            acc[uk ^ 2, pos] += m_av + loc[2, k]
            acc[uk ^ 3, pos] += m_av + loc[3, k]


@njit(parallel=True, cache=True, fastmath=True)
def _explain_lmer_cpu(
    packed_x,
    inv_dx,
    V,
    masks,
    levels,
    mm_pos,
    mm_del,
    table_a,
    table_b,
    l,
    seqlen,
    perturbation,
    n_split,
    wx,
    importance=False,
):
    """[B, 4, seqlen] attributions from the SVs' l-mer weights V [1 or B, 4^l].

    Each query window maintains an L1-resident per-window accumulator and
    updates only the m <= dmax mismatching positions per neighbor (via
    precomputed mm_pos/mm_del), folding into acc once per window.
    """
    B, W = packed_x.shape
    n_lmers = np.uint32(V.shape[1])
    weighted = wx.shape[1] > 0
    part = np.zeros((B * n_split, 4, seqlen))
    step = (W + n_split - 1) // n_split
    for task in prange(B * n_split):
        b, c = task // n_split, task % n_split
        acc = part[task]
        Vb = V[min(np.int64(b), V.shape[0] - 1)]
        wxb = wx[min(np.int64(b), wx.shape[0] - 1)]
        sub = np.empty(l, dtype=np.float64)
        loc = np.empty((4, l), dtype=np.float64)
        for i in range(c * step, min(W, (c + 1) * step)):
            u = packed_x[b, i]
            if u >= n_lmers:
                continue
            a = wxb[i] if weighted else 1.0
            total_av = 0.0
            if importance:
                for k in range(l):
                    sub[k] = 0.0
                for t in range(masks.shape[0]):
                    vv = Vb[u ^ masks[t]]
                    if vv == 0.0:
                        continue
                    lev = levels[t]
                    av = a * vv * table_a[lev]
                    total_av += av
                    for j in range(lev):
                        sub[mm_pos[t, j]] += av
                for k in range(l):
                    uk = int((u >> np.uint32(2 * k)) & np.uint32(3))
                    acc[uk, i + k] += total_av - sub[k]
            else:
                for d_i in range(4):
                    for k in range(l):
                        loc[d_i, k] = 0.0
                for t in range(masks.shape[0]):
                    vv = Vb[u ^ masks[t]]
                    if vv == 0.0:
                        continue
                    wv = a * vv
                    lev = levels[t]
                    av = wv * table_a[lev]
                    bv = wv * table_b[lev]
                    total_av += av
                    for j in range(lev):
                        pk = mm_pos[t, j]
                        loc[0, pk] -= av
                        loc[mm_del[t, j], pk] += bv
                _flush_window_full(acc, i, u, total_av, loc, l, perturbation)
    out = part.reshape(B, n_split, 4, seqlen).sum(axis=1)
    for b in range(B):
        out[b] *= inv_dx[b]
    return out


@njit(parallel=True, cache=True)
def _dense_V(offsets, ids, vals, wT, out):
    """Each row's V (RBF models): out[b, v] = sum of wT[s, b] over the l-mer
    index's entries s for v, times each entry's window weight in vals (empty
    when unweighted), summed in float64. wT: per-query SV weights [S, B];
    out [B, 4^l] (float64, or float32 for Metal).

    One pass over the index serves every row (the B weights of an entry are
    contiguous), where _explain_index_cpu sums an l-mer's entries again at
    every visit: _explain_lmer picks between them by cost."""
    n_lmers = offsets.shape[0] - 1
    B = wT.shape[1]
    weighted = vals.shape[0] > 0
    block = 4096
    tile_k = 32
    for c in prange((n_lmers + block - 1) // block):
        tile = np.empty((tile_k, B))
        v_start = c * block
        v_end = min(n_lmers, v_start + block)
        for v0 in range(v_start, v_end, tile_k):
            nv = min(tile_k, v_end - v0)
            for dv in range(nv):
                v = v0 + dv
                row = tile[dv]
                for b in range(B):
                    row[b] = 0.0
                for e in range(offsets[v], offsets[v + 1]):
                    ws = wT[ids[e]]
                    if weighted:
                        x = float(vals[e])
                        for b in range(B):
                            row[b] += ws[b] * x
                    else:
                        for b in range(B):
                            row[b] += ws[b]
            # Row-major flush avoids power-of-2 cache-set thrashing on out[b, v]
            for b in range(B):
                for dv in range(nv):
                    out[b, v0 + dv] = tile[dv, b]


@njit(parallel=True, cache=True, fastmath=True)
def _explain_index_cpu(
    packed_x,
    inv_dx,
    offsets,
    ids,
    w,
    masks,
    levels,
    mm_pos,
    mm_del,
    table_a,
    table_b,
    l,
    seqlen,
    perturbation,
    n_split,
    wx,
    vals,
    importance=False,
):
    """As _explain_lmer_cpu with per-query SV weights w [B, S]: V[v] for row b is
    the sum of w[b, s] over the index's entries for v (RBF models), times each
    entry's window weight in vals (empty when unweighted)."""
    B, W = packed_x.shape
    n_lmers = np.uint32(offsets.shape[0] - 1)
    weighted = vals.shape[0] > 0
    part = np.zeros((B * n_split, 4, seqlen))
    step = (W + n_split - 1) // n_split
    for task in prange(B * n_split):
        b, c = task // n_split, task % n_split
        acc = part[task]
        wb = w[b]
        wxb = wx[min(np.int64(b), wx.shape[0] - 1)]
        sub = np.empty(l, dtype=np.float64)
        loc = np.empty((4, l), dtype=np.float64)
        for i in range(c * step, min(W, (c + 1) * step)):
            u = packed_x[b, i]
            if u >= n_lmers:
                continue
            a = wxb[i] if weighted else 1.0
            total_av = 0.0
            if importance:
                for k in range(l):
                    sub[k] = 0.0
                for t in range(masks.shape[0]):
                    v = u ^ masks[t]
                    wv = 0.0
                    if weighted:
                        for e in range(offsets[v], offsets[v + 1]):
                            wv += wb[ids[e]] * vals[e]
                    else:
                        for e in range(offsets[v], offsets[v + 1]):
                            wv += wb[ids[e]]
                    if wv == 0.0:
                        continue
                    lev = levels[t]
                    av = a * wv * table_a[lev]
                    total_av += av
                    for j in range(lev):
                        sub[mm_pos[t, j]] += av
                for k in range(l):
                    uk = int((u >> np.uint32(2 * k)) & np.uint32(3))
                    acc[uk, i + k] += total_av - sub[k]
            else:
                for d_i in range(4):
                    for k in range(l):
                        loc[d_i, k] = 0.0
                for t in range(masks.shape[0]):
                    v = u ^ masks[t]
                    wv = 0.0
                    if weighted:
                        for e in range(offsets[v], offsets[v + 1]):
                            wv += wb[ids[e]] * vals[e]
                    else:
                        for e in range(offsets[v], offsets[v + 1]):
                            wv += wb[ids[e]]
                    if wv == 0.0:
                        continue
                    wv *= a
                    lev = levels[t]
                    av = wv * table_a[lev]
                    bv = wv * table_b[lev]
                    total_av += av
                    for j in range(lev):
                        pk = mm_pos[t, j]
                        loc[0, pk] -= av
                        loc[mm_del[t, j], pk] += bv
                _flush_window_full(acc, i, u, total_av, loc, l, perturbation)
    out = part.reshape(B, n_split, 4, seqlen).sum(axis=1)
    for b in range(B):
        out[b] *= inv_dx[b]
    return out
