"""Numba kernels for the l-mer index (kernels/lmer_index.py): CSR build, query,
and the fused query + reduce, mutation impact and ISM passes."""

from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.extending import intrinsic


@intrinsic
def _i64_as_f64(typingctx, val):
    """Bit-cast int64 to float64 (single instruction, auto-vectorizes in LLVM)."""
    sig = types.float64(types.int64)

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], ir.DoubleType())

    return sig, codegen


@njit(inline="always")
def _fast_exp_f64(x):
    """Branchless IEEE-754 float64 exp(x) for Numba loops (~1e-15 rel err).

    Numba lowers ``np.exp`` inside ``@njit`` to scalar ``libm`` ``exp`` calls
    (preventing SIMD vectorization unless Intel SVML is installed). Cody-Waite
    range reduction plus a degree-12 Horner polynomial and an integer exponent
    bit-cast compiles to pure AVX-512 / AVX2 / NEON instructions with zero
    library calls and exact ``1.0`` at ``x == 0.0``.
    """
    xc = min(max(x, -710.0), 710.0)
    n = np.floor(xc * 1.44269504088896340736 + 0.5)
    r = (xc - n * 0.693147180369123816490) - n * 1.90821492927058770002e-10
    p = 1.0 / 479001600.0
    p = p * r + 1.0 / 39916800.0
    p = p * r + 1.0 / 3628800.0
    p = p * r + 1.0 / 362880.0
    p = p * r + 1.0 / 40320.0
    p = p * r + 1.0 / 5040.0
    p = p * r + 1.0 / 720.0
    p = p * r + 1.0 / 120.0
    p = p * r + 1.0 / 24.0
    p = p * r + 1.0 / 6.0
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    e = min(max(np.int64(n) + np.int64(1023), np.int64(0)), np.int64(2047))
    return p * _i64_as_f64(e << np.int64(52))


@njit(cache=True)
def _build_csr_counts(by, by_rc, n_lmers):
    """Pass 1 of direct CSR build: count occurrences of each l-mer in by and
    optional by_rc without concatenating or copying."""
    S, W = by.shape
    has_rc = by_rc.shape[1] > 0
    counts = np.zeros(n_lmers, dtype=np.int64)
    for s in range(S):
        for i in range(W):
            u = np.int64(by[s, i])
            if u < n_lmers:
                counts[u] += 1
        if has_rc:
            for i in range(W):
                u = np.int64(by_rc[s, i])
                if u < n_lmers:
                    counts[u] += 1
    return counts


@njit(cache=True)
def _build_csr_fill(by, by_rc, wy, wy_rc, offsets, ids, vals, n_lmers):
    """Pass 2 of direct CSR build: fill ids (and optional vals) in ascending
    column order directly from by/by_rc (one pass, zero intermediate key/id
    buffers)."""
    S, W = by.shape
    has_rc = by_rc.shape[1] > 0
    weighted = vals.shape[0] > 0
    wy_multi = wy.shape[0] > 1
    wy_rc_multi = wy_rc.shape[0] > 1
    fill = offsets[:-1].copy()
    for s in range(S):
        ws_idx = np.int64(s) if wy_multi else np.int64(0)
        for i in range(W):
            u = np.int64(by[s, i])
            if u < n_lmers:
                pos = fill[u]
                ids[pos] = s
                if weighted:
                    vals[pos] = wy[ws_idx, i]
                fill[u] = pos + 1
        if has_rc:
            wr_idx = np.int64(s) if wy_rc_multi else np.int64(0)
            for i in range(W):
                u = np.int64(by_rc[s, i])
                if u < n_lmers:
                    pos = fill[u]
                    ids[pos] = s
                    if weighted:
                        vals[pos] = wy_rc[wr_idx, i]
                    fill[u] = pos + 1


@njit(inline="always")
def _add_window(
    acc, w, scale, offsets, ids, vals, masks, weights, n_lmers, lo=0, col_start=0
):
    """acc[s - col_start] += scale * K_raw(window w, s) for columns s >= lo;
    vals: the entries' window weights (empty: all 1). Each l-mer's entries are
    sorted by column, so its scan runs down from the last and stops below lo."""
    weighted = vals.shape[0] > 0
    if np.int64(w) >= n_lmers:  # padding window
        return
    for t in range(masks.shape[0]):
        v = np.int64(w ^ masks[t])
        wt = scale * weights[t]
        for e in range(np.int64(offsets[v + 1]) - 1, np.int64(offsets[v]) - 1, -1):
            s = np.int64(ids[e])
            if s < lo:
                break
            acc[s - col_start] += wt * vals[e] if weighted else wt


@njit(parallel=True, cache=True)
def _query_cpu(
    bx,
    offsets,
    ids,
    vals,
    masks,
    weights,
    n_lmers,
    S,
    n_split,
    wx,
    diag_offset,
    col_start=0,
):
    """Each row's windows in n_split chunks (so few rows still use every
    thread), each accumulating into its own row of partial sums. wx: the
    query windows' weights, [B or 1, W] ([1, 0]: all 1). diag_offset >= 0:
    row b only gets columns >= diag_offset + b; col_start trims columns
    0..col_start-1 from the output."""
    B, W = bx.shape
    n_cols = S - col_start
    part = np.zeros((B * n_split, n_cols), dtype=np.float64)
    step = (W + n_split - 1) // n_split
    for task in prange(B * n_split):
        # Rows interleaved first and last (0, B-1, 1, B-2, ...): the workqueue
        # layer gives each thread one contiguous range of tasks, and rows
        # above a diagonal shrink with b
        j, c = task // n_split, task % n_split
        b = j // 2 if j % 2 == 0 else B - 1 - j // 2
        acc = part[b * n_split + c]
        wb = wx[min(np.int64(b), wx.shape[0] - 1)]
        lo = diag_offset + b if diag_offset >= 0 else 0
        for i in range(c * step, min(W, (c + 1) * step)):
            scale = wb[i] if wb.shape[0] > 0 else 1.0
            _add_window(
                acc,
                bx[b, i],
                scale,
                offsets,
                ids,
                vals,
                masks,
                weights,
                n_lmers,
                lo,
                col_start,
            )
    if n_split == 1:
        return part
    return part.reshape(B, n_split, n_cols).sum(axis=1)


@njit(parallel=True, cache=True, fastmath={"nsz", "arcp", "contract", "reassoc"})
def _query_reduce_cpu(
    bx,
    offsets,
    ids,
    vals,
    masks,
    weights,
    n_lmers,
    wx,
    inv_dx,
    inv_ds,
    coef,
    gamma,
    n_tasks,
):
    """[B]: sum_s coef_s f(K_raw[b, s] * inv_dx[b] * inv_ds[s]), without the [B, S] block.

    f(k) = exp(gamma (k - 1)) when gamma is not NaN (RBF), else k. Each task
    accumulates one row's hits in a length-S buffer that stays in cache and is
    zeroed as it is reduced.
    """
    B, W = bx.shape
    S = inv_ds.shape[0]
    rbf = not np.isnan(gamma)
    floor = np.exp(-gamma) if rbf else 1.0
    out = np.zeros(B)
    for task in prange(n_tasks):
        acc = np.zeros(S)
        for b in range(task, B, n_tasks):
            wb = wx[min(np.int64(b), wx.shape[0] - 1)]
            for i in range(W):
                a = wb[i] if wb.shape[0] > 0 else 1.0
                _add_window(
                    acc, bx[b, i], a, offsets, ids, vals, masks, weights, n_lmers
                )
            scale = inv_dx[b]
            total = 0.0
            if rbf:
                g = gamma * scale
                for j in range(S):
                    total += coef[j] * _fast_exp_f64(g * acc[j] * inv_ds[j])
                    acc[j] = 0.0
                total *= floor
            else:
                for j in range(S):
                    total += coef[j] * acc[j] * inv_ds[j]
                    acc[j] = 0.0
                total *= scale
            out[b] = total
    return out


@njit(parallel=True, cache=True, fastmath={"nsz", "arcp", "contract", "reassoc"})
def _query_impact_cpu(
    bx,
    offsets,
    ids,
    vals,
    masks,
    weights,
    n_lmers,
    wx,
    inv_dr,
    inv_ds,
    coef,
    gamma,
    n_tasks,
):
    """[n] mutation impact (explain.mutation_impact) of rows bx = [ref; alt].

    Each task accumulates K_raw(ref) and K_raw(alt) - K_raw(ref) in two length-S
    buffers; the difference visits only window slots where the alleles differ
    (all of them past an indel), so a SNP costs about one query. With gamma
    (not NaN) each SV's dK scales by (exp(gamma (k - 1)) - exp(-gamma)) / k of
    its normalized k (0 when k <= 0), else by 1.
    """
    W = bx.shape[1]
    n = bx.shape[0] // 2
    S = inv_ds.shape[0]
    rbf = not np.isnan(gamma)
    floor = np.exp(-gamma) if rbf else 0.0
    out = np.zeros(n)
    for task in prange(n_tasks):
        acc = np.zeros(S if rbf else 1)
        delta = np.zeros(S)
        for b in range(task, n, n_tasks):
            wr = wx[min(np.int64(b), wx.shape[0] - 1)]
            wa = wx[min(np.int64(n + b), wx.shape[0] - 1)]
            for i in range(W):
                r = bx[b, i]
                a = bx[n + b, i]
                ar = wr[i] if wr.shape[0] > 0 else 1.0
                aa = wa[i] if wa.shape[0] > 0 else 1.0
                if r != a or ar != aa:
                    if rbf:
                        _add_window_both(
                            acc, delta, r, ar, offsets, ids, vals, masks, weights, n_lmers
                        )
                    else:
                        _add_window(
                            delta, r, -ar, offsets, ids, vals, masks, weights, n_lmers
                        )
                    _add_window(
                        delta, a, aa, offsets, ids, vals, masks, weights, n_lmers
                    )
                elif rbf:
                    _add_window(
                        acc, r, ar, offsets, ids, vals, masks, weights, n_lmers
                    )
            scale = inv_dr[b]
            total = 0.0
            for j in range(S):
                dk = delta[j]
                if dk != 0.0:
                    z = scale * inv_ds[j]
                    dk *= z
                    if rbf:
                        k = acc[j] * z
                        dk = (
                            dk * (_fast_exp_f64(gamma * (k - 1.0)) - floor) / k
                            if k > 0
                            else 0.0
                        )
                    total += coef[j] * dk
                    delta[j] = 0.0
                if rbf:
                    acc[j] = 0.0
            out[b] = total
    return out


@njit(inline="always")
def _add_window_both(acc, delta, w, scale, offsets, ids, vals, masks, weights, n_lmers):
    """acc[s] += scale * K_raw(w, s) and delta[s] -= scale * K_raw(w, s) in one
    CSR scan (for differing reference windows in variant_delta/impact)."""
    weighted = vals.shape[0] > 0
    if np.int64(w) >= n_lmers:
        return
    for t in range(masks.shape[0]):
        v = np.int64(w ^ masks[t])
        wt = scale * weights[t]
        for e in range(offsets[v], offsets[v + 1]):
            s = ids[e]
            val = wt * vals[e] if weighted else wt
            acc[s] += val
            delta[s] -= val


@njit(parallel=True, cache=True, fastmath={"nsz", "arcp", "contract", "reassoc"})
def _query_variant_delta_cpu(
    bx,
    offsets,
    ids,
    vals,
    masks,
    weights,
    n_lmers,
    wx,
    inv_dr,
    inv_da,
    inv_ds,
    coef,
    gamma,
    n_tasks,
):
    """[n] exact kernel variant delta score(alt) - score(ref) of rows
    bx = [ref (n rows); alt (n rows)].

    Shared windows are queried once into acc; differing windows query ref once
    into (acc, -delta) and alt once into +delta. Total window queries per SNP
    drop from 2W to W + l.
    """
    W = bx.shape[1]
    n = bx.shape[0] // 2
    S = inv_ds.shape[0]
    rbf = not np.isnan(gamma)
    floor = np.exp(-gamma) if rbf else 1.0
    out = np.zeros(n)
    for task in prange(n_tasks):
        acc = np.zeros(S)
        delta = np.zeros(S)
        for b in range(task, n, n_tasks):
            dr = inv_dr[b]
            da = inv_da[b]
            wr = wx[min(np.int64(b), wx.shape[0] - 1)]
            wa = wx[min(np.int64(n + b), wx.shape[0] - 1)]
            if dr == da:
                same = True
                for i in range(W):
                    ar = wr[i] if wr.shape[0] > 0 else 1.0
                    aa = wa[i] if wa.shape[0] > 0 else 1.0
                    if bx[b, i] != bx[n + b, i] or ar != aa:
                        same = False
                        break
                if same:
                    continue
            for i in range(W):
                r = bx[b, i]
                a = bx[n + b, i]
                ar = wr[i] if wr.shape[0] > 0 else 1.0
                aa = wa[i] if wa.shape[0] > 0 else 1.0
                if r != a or ar != aa:
                    _add_window_both(
                        acc, delta, r, ar, offsets, ids, vals, masks, weights, n_lmers
                    )
                    _add_window(
                        delta, a, aa, offsets, ids, vals, masks, weights, n_lmers
                    )
                else:
                    _add_window(acc, r, ar, offsets, ids, vals, masks, weights, n_lmers)
            total = 0.0
            if rbf:
                gr = gamma * dr
                ga = gamma * da
                for j in range(S):
                    kr = acc[j]
                    ka = kr + delta[j]
                    ds = inv_ds[j]
                    total += coef[j] * (
                        _fast_exp_f64(ga * ka * ds) - _fast_exp_f64(gr * kr * ds)
                    )
                    acc[j] = 0.0
                    delta[j] = 0.0
                total *= floor
            else:
                dd = da - dr
                for j in range(S):
                    total += coef[j] * (delta[j] * da + acc[j] * dd) * inv_ds[j]
                    acc[j] = 0.0
                    delta[j] = 0.0
            out[b] = total
    return out


@njit(inline="always")
def _add_hits(acc, row, sign, rowwt, offsets, ids, vals, masks, weights, n_lmers):
    """acc[s] += sign * K_raw(row, s) for the packed windows in row; rowwt: their
    window weights (empty: all 1)."""
    for i in range(row.shape[0]):
        scale = sign * rowwt[i] if rowwt.shape[0] > 0 else sign
        _add_window(acc, row[i], scale, offsets, ids, vals, masks, weights, n_lmers)


@njit(parallel=True, cache=True, fastmath={"nsz", "arcp", "contract", "reassoc"})
def _query_mutants_cpu(
    old,
    new,
    ref,
    ref_score,
    offsets,
    ids,
    vals,
    masks,
    weights,
    n_lmers,
    slot_wt,
    inv_dx,
    inv_dmut,
    inv_ds,
    coef,
    gamma,
    n_tasks,
):
    """[4, L, B] ISM deltas: f(mutant) - f(ref), with
    f = sum_s coef_s f(K_raw(mutant, s) inv_dmut inv_ds[s]).

    Processes contiguous position chunks per sequence so d_old slides by at
    most one leaving and one entering window per position (2 CSR scans instead
    of l), while bounding floating-point drift to the chunk length. Non-RBF
    reduces only non-zero delta SVs; RBF precomputes f_ref once per chunk and
    skips SVs where both ref[b, s] and delta[s] are zero.
    """
    L, B, l = old.shape
    W = L - l + 1
    S = inv_ds.shape[0]
    rbf = not np.isnan(gamma)
    floor = np.exp(-gamma) if rbf else 1.0
    out = np.zeros((4, L, B), dtype=np.float64)
    if L == 0 or B == 0:
        return out
    chunk = min(32, max(8, (L * B) // max(1, 2 * n_tasks)))
    n_chunks = (L + chunk - 1) // chunk
    total_chunks = B * n_chunks
    n_workers = min(n_tasks, total_chunks)
    weighted_slot = slot_wt.shape[2] > 0
    for task in prange(n_workers):
        d_old = np.zeros(S, dtype=np.float64)
        tmp = np.empty(S, dtype=np.float64)
        f_ref = np.empty(S if rbf else 1, dtype=np.float64)
        for cid in range(task, total_chunks, n_workers):
            b = cid // n_chunks
            c_idx = cid - b * n_chunks
            p0 = c_idx * chunk
            p1 = min(p0 + chunk, L)
            dx = inv_dx[b]
            w_row = min(np.int64(b), slot_wt.shape[1] - 1)
            raw_ref = 0.0
            if rbf:
                g_ref = gamma * dx
                for j in range(S):
                    f_ref[j] = _fast_exp_f64(g_ref * ref[b, j] * inv_ds[j])
            else:
                for j in range(S):
                    rj = ref[b, j]
                    if rj != 0.0:
                        raw_ref += coef[j] * inv_ds[j] * rj
            d_old[:] = 0.0
            _add_hits(
                d_old,
                old[p0, b],
                -1.0,
                slot_wt[p0, w_row],
                offsets,
                ids,
                vals,
                masks,
                weights,
                n_lmers,
            )
            for p in range(p0, p1):
                rowwt = slot_wt[p, w_row]
                if p > p0:
                    if p - l >= 0:
                        u_leave = old[p - 1, b, 0]
                        if np.int64(u_leave) < n_lmers:
                            sc = slot_wt[p - 1, w_row, 0] if weighted_slot else 1.0
                            _add_window(
                                d_old,
                                u_leave,
                                sc,
                                offsets,
                                ids,
                                vals,
                                masks,
                                weights,
                                n_lmers,
                            )
                    if p < W:
                        slot_in = p if p < l else l - 1
                        u_enter = old[p, b, slot_in]
                        if np.int64(u_enter) < n_lmers:
                            sc = -rowwt[slot_in] if weighted_slot else -1.0
                            _add_window(
                                d_old,
                                u_enter,
                                sc,
                                offsets,
                                ids,
                                vals,
                                masks,
                                weights,
                                n_lmers,
                            )
                for v in range(4):
                    scale = inv_dmut[v, p, b]
                    same_win = new[v, p, b, 0] == old[p, b, 0]
                    if same_win:
                        if scale == dx:
                            continue
                        if rbf:
                            g = gamma * scale
                            total = 0.0
                            for j in range(S):
                                total += coef[j] * (
                                    _fast_exp_f64(g * ref[b, j] * inv_ds[j]) - f_ref[j]
                                )
                            out[v, p, b] = floor * total
                        else:
                            out[v, p, b] = raw_ref * (scale - dx)
                        continue
                    tmp[:] = d_old
                    _add_hits(
                        tmp,
                        new[v, p, b],
                        1.0,
                        rowwt,
                        offsets,
                        ids,
                        vals,
                        masks,
                        weights,
                        n_lmers,
                    )
                    if rbf:
                        g = gamma * scale
                        total = 0.0
                        for j in range(S):
                            kj = ref[b, j] + tmp[j]
                            total += coef[j] * (
                                _fast_exp_f64(g * kj * inv_ds[j]) - f_ref[j]
                            )
                        out[v, p, b] = floor * total
                    else:
                        dk_dot = 0.0
                        for j in range(S):
                            tj = tmp[j]
                            if tj != 0.0:
                                dk_dot += coef[j] * inv_ds[j] * tj
                        out[v, p, b] = scale * dk_dot + raw_ref * (scale - dx)
    return out


@njit(parallel=True, cache=True)
def _combine_metal_counts_cpu(counts, table, out, b0):
    """Combine Metal int32 per-level counts [n_lev, nb, S] into out[b0:b0+nb]."""
    n_lev, nb, S = counts.shape
    for b in prange(nb):
        row = out[b0 + b]
        for m in range(n_lev):
            wt = table[m]
            c_m = counts[m, b]
            for s in range(S):
                row[s] += wt * c_m[s]


@njit(parallel=True, cache=True)
def _combine_metal_counts_w_cpu(lo, hi, table, out, b0):
    """Combine Metal 64-bit split uint32 counts (lo, hi) [n_lev, nb, S] into out."""
    n_lev, nb, S = lo.shape
    for b in prange(nb):
        row = out[b0 + b]
        for m in range(n_lev):
            wt = table[m]
            lo_m = lo[m, b]
            hi_m = hi[m, b]
            for s in range(S):
                val = (np.uint64(hi_m[s]) << np.uint64(32)) | np.uint64(lo_m[s])
                row[s] += wt * np.float64(val)
