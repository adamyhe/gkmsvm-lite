"""The l-mer path: each query window visits its neighbors' summed SV weights V
(or, for RBF, the per-query SV weights summed over the l-mer index), on
CPU, CUDA or Metal."""

from __future__ import annotations

import time

import numpy as np

from gkmsvm.backend import get_array_module
from gkmsvm.explain.common import (
    _batches,
    _explain_V,
    _inv_dx,
    _rbf_weights,
    _rbf_weights_of,
    _sv_weights,
)
from gkmsvm.explain.cpu import (
    _dense_V,
    _explain_index_cpu,
    _explain_lmer_cpu,
    _precompute_mask_mismatches,
)
from gkmsvm.explain.cuda import _dense_V_gpu, _explain_lmer_gpu
from gkmsvm.explain.metal import _explain_lmer_metal
from gkmsvm.kernels.packed import PAD_WINDOW

# Past lmer_index.MAX_NEIGHBORS, the l-mer path is taken when the SVs have at
# least this many windows per neighbor: -t 0 l=11 k=7 without d (143,980 neighbors, 300 bp
# SVs) breaks even near 1,000 SVs on CPU (Apple M4, Xeon) and 2,000 on a Titan
# Xp, and is 3.6-4.7x faster at 10,000 (benchmarks/dev/explain_lmer_gpu.py)
_EXPLAIN_SV_WINDOWS_PER_NEIGHBOR = 6
# Metal (an M4): the per-SV kernel (_explain_sv_metal) keeps up to about 2,900
# such SVs (32 x 300 bp: 0.57 s vs 0.81 s at 2,000 SVs, 2.3 s vs 0.83 s at 8,000)
_EXPLAIN_SV_WINDOWS_PER_NEIGHBOR_METAL = 12

# RBF: building each row's V (_dense_V, one pass over the l-mer index) and
# taking the V path, against summing an l-mer's index entries at every visit.
# Per device (a, b, c, d): the per-row V saves visits * (a + b e) and costs
# rows * 4^l * (c + d e) seconds, e the index entries per l-mer and visits
# the batch's (query window, neighbor) pairs. Least-squares fit (CPU; it
# picks the faster path in all 32 cases) and the threshold separating every
# case (Metal, where the CPU builds V while the GPU runs the previous batch:
# per-row V wins when visits * e > 17 * rows * 4^l) over 500-32,715 SVs of
# the dsQTL -t 3 model, 19-300 bp, both modes; Apple M4, 10 threads
# (benchmarks/dev/explain_dense_v.py). CUDA, where the GPU builds V
# (cuda._dense_V_gpu): the threshold separating all 32 cases on a TITAN Xp,
# per-row V when visits * e > 1.44 * rows * 4^l (any k in 0.90-2.32 does;
# least squares mispicked 4). On an RTX 5080 the best k is 0.33, but 1.44
# costs 1.6% of the total over the 32 cases (0.33 is outside the TITAN Xp's
# range). None would keep a device on the index sums.
_DENSE_V_COST = {
    "cpu": (-0.22e-9, 0.65e-9, 0.66e-9, 0.11e-9),
    "metal": (0.0, 1.0, 17.0, 0.0),
    "cuda": (0.0, 1.0, 1.44, 0.0),
}
# Bytes of per-row V built at once (float64; float32 for Metal)
_DENSE_V_BYTES = 512 * 2**20
# None: by cost; True / False force it (benchmarks, tests)
_DENSE_V = None
# MLX, RBF: the starting ratio of Metal's SV-weight query speed to the CPU's
# (_SplitQuery adapts it per batch); 3.3-4.6x on an M4 against 10 threads
_METAL_QUERY_RATIO = 3.0
# Batches before the first one-row Metal probe once _SplitQuery gives Metal
# no rows; each probe that still waits doubles it, up to _SPLIT_PROBE_MAX
_SPLIT_PROBE = 8
_SPLIT_PROBE_MAX = 128


def _explain_lmer(
    model,
    x,
    lengths,
    table_a,
    table_b,
    dmax,
    perturbation,
    gamma,
    batch_size,
    verbose,
    metal=False,
    *,
    importance=False,
):
    """GkmExplain through the SVs' l-mer weights, or None when it doesn't apply.

    The attribution is linear in the SVs: with normalization each SV window
    v contributes coef_s / sqrt(K(sv, sv) K(x, x)) times a weight that
    depends only on the query window u and v. Summing over SVs first gives
    V[v] = sum_s coef_s / sqrt(K(sv, sv)) * (occurrences of v in sv_s and its
    RC), and a query window then visits only the l-mers within dmax
    mismatches. A call costs nothing per SV; V (4^l float64) is cached.

    RBF models (gamma given) scale each SV by _rbf_scale of its kernel value
    with the query, so V depends on the query: each neighbor sums the
    per-query SV weights over the l-mer index's entries instead (about one
    more index query per call), or, when the visits would read more entries
    than one pass over the index costs (long queries, dense indexes:
    _use_dense_V), each row's V is built in that pass (_dense_V) and the V
    path runs with it (CPU and Metal). CuPy input runs in CUDA (_explain_lmer_cuda),
    NumPy on CPU, or in Metal with metal (MLX input arrives as NumPy).
    """
    import numba

    from gkmsvm.kernels import lmer_index

    base = model.kernel.base
    l = base.l
    if not model.use_lmer_index or l > lmer_index.MAX_L or dmax < 0:
        return None
    n_neighbors = lmer_index.neighbor_count(l, dmax)
    if n_neighbors > lmer_index.MAX_NEIGHBORS:
        # A query window visits n_neighbors l-mers here and every SV window
        # in the per-SV kernel
        packed = model._sv_packed()
        sv_windows = sum(p.size for p in packed if p is not None)
        per_neighbor = (
            _EXPLAIN_SV_WINDOWS_PER_NEIGHBOR_METAL
            if metal
            else _EXPLAIN_SV_WINDOWS_PER_NEIGHBOR
        )
        if n_neighbors * per_neighbor > sv_windows:
            return None
    coef, inv_ds = _sv_weights(model)
    index = V = None
    if gamma is not None:
        index = model._sv_index()  # its arrays live on CPU whatever the model's device
        if index is None:
            return None
    else:
        V = _explain_V(model)
    # Cached so the Metal path's device copies (keyed by the masks) are reused
    key = ("explain_masks", perturbation, importance, dmax)
    if key not in model._sv_cache:
        nonzero = np.maximum(np.abs(table_a), np.abs(table_b))
        m_arr, lv_arr = lmer_index.neighbor_masks(l, nonzero, dmax)
        mm_pos, mm_del = _precompute_mask_mismatches(m_arr, lv_arr, l)
        model._sv_cache[key] = (m_arr, lv_arr, mm_pos, mm_del)
    masks, levels, mm_pos, mm_del = model._sv_cache[key]

    if get_array_module(x) is not np:  # (MLX reaches here as NumPy, metal=True)
        return _explain_lmer_cuda(
            model,
            x,
            lengths,
            V,
            index,
            coef,
            inv_ds,
            masks,
            levels,
            table_a,
            table_b,
            gamma,
            batch_size,
            verbose,
            perturbation,
            importance=importance,
        )
    seqlen = x.shape[-1]
    parts = []
    # Metal: each batch's kernels run while the CPU queries the next batch's SV
    # weights (RBF) and packs it; their partials are folded after that
    pending = []
    split = (
        _SplitQuery(index)
        if metal and index is not None and index.queries_on_device("mlx")
        else None
    )
    for _, packed_x, packed_x_rc, wx in _batches(base, x, lengths, batch_size, verbose):
        inv_dx = _inv_dx(base, packed_x, packed_x_rc)
        B_b, W = packed_x.shape
        n_split = max(1, min(W, -(-numba.get_num_threads() // B_b)))

        def _dispatch(r, Vr, w_sub):
            nonlocal pending
            wr = wx if wx.shape[0] == 1 else wx[r]
            if metal:
                job = _explain_lmer_metal(
                    packed_x[r],
                    inv_dx[r],
                    Vr,
                    index,
                    w_sub,
                    masks,
                    levels,
                    table_a,
                    table_b,
                    l,
                    seqlen,
                    perturbation,
                    wr,
                    model._sv_cache,
                    defer=True,
                    importance=importance,
                )
                parts.extend(f() for f in pending)
                pending = [job]
            elif Vr is not None:
                parts.append(
                    _explain_lmer_cpu(
                        packed_x[r],
                        inv_dx[r],
                        Vr if Vr.ndim == 2 else Vr[None],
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
                        wr,
                        importance,
                    )
                )
            else:
                parts.append(
                    _explain_index_cpu(
                        packed_x,
                        inv_dx,
                        index.offsets,
                        index.ids,
                        np.ascontiguousarray(w_sub),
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
                        index.vals,
                        importance,
                    )
                )

        if index is None:
            _dispatch(slice(None), V, None)
        else:
            if split is not None:
                w = split.weights(packed_x, inv_dx, coef, inv_ds, gamma)
            else:
                w = _rbf_weights(index, packed_x, inv_dx, coef, inv_ds, gamma)
            n_valid = (
                packed_x.size
                if lengths is None
                else int(np.count_nonzero(packed_x != PAD_WINDOW))
            )
            visits = n_valid * len(masks)
            if _use_dense_V(index, visits, B_b, l, "metal" if metal else "cpu"):
                # Stream blocks of at most _DENSE_V_BYTES (float32 for Metal)
                # so peak V memory stays bounded and Metal overlaps block k
                # with block k+1's _dense_V build
                dtype = np.float32 if metal else np.float64
                rows = max(1, _DENSE_V_BYTES // (np.dtype(dtype).itemsize * 4**l))
                wT = np.ascontiguousarray(w.T)
                for r0 in range(0, B_b, rows):
                    r = slice(r0, min(B_b, r0 + rows))
                    Vb = np.empty((r.stop - r0, 4**l), dtype=dtype)
                    _dense_V(index.offsets, index.ids, index.vals, wT[:, r], Vb)
                    _dispatch(r, Vb, None)
            else:
                _dispatch(slice(None), None, w)
    parts.extend(f() for f in pending)
    return np.concatenate(parts)


def _explain_lmer_cuda(
    model,
    x,
    lengths,
    V,
    index,
    coef,
    inv_ds,
    masks,
    levels,
    table_a,
    table_b,
    gamma,
    batch_size,
    verbose,
    perturbation,
    *,
    importance=False,
):
    """_explain_lmer's loop on CUDA (_explain_lmer_gpu); V, the masks and the
    l-mer index's arrays are uploaded once and kept in the model's caches.
    RBF batches build each row's V on the GPU (_dense_V_gpu) when
    _use_dense_V picks it, in blocks of at most _DENSE_V_BYTES."""
    import cupy as cp

    base = model.kernel.base
    l = base.l
    c = model._sv_cache
    if index is None:
        if "explain_V_cuda" not in c:
            c["explain_V_cuda"] = cp.asarray(V)
        V = c["explain_V_cuda"]
        offsets = ids = vals = None
    else:
        offsets, ids, _, _, vals = index._arrays("cuda")
        coef_d = cp.asarray(coef)
        inv_ds_d = cp.asarray(inv_ds)
    mask_key = ("explain_masks_cuda", l, len(masks), perturbation, importance)
    if mask_key not in c:
        c[mask_key] = (cp.asarray(masks), cp.asarray(levels))
    masks, levels = c[mask_key]
    table_a = cp.asarray(table_a, dtype=cp.float64)
    table_b = cp.asarray(table_b, dtype=cp.float64)

    B, seqlen = x.shape[0], x.shape[-1]
    out = cp.empty((B, 4, seqlen), dtype=cp.float64)
    for b0, packed_x, packed_x_rc, wx in _batches(
        base, x, lengths, batch_size, verbose
    ):
        inv_dx = _inv_dx(base, packed_x, packed_x_rc)
        w = None
        if index is not None:
            w = _rbf_weights(index, packed_x, inv_dx, coef_d, inv_ds_d, gamma)
            B_b = len(packed_x)
            n_valid = (
                packed_x.size
                if lengths is None
                else int(cp.count_nonzero(packed_x != PAD_WINDOW))
            )
            visits = n_valid * len(masks)
            if _use_dense_V(index, visits, B_b, l, "cuda"):
                rows = max(1, _DENSE_V_BYTES // (8 * 4**l))
                wT = cp.ascontiguousarray(w.T)
                for r0 in range(0, B_b, rows):
                    r = slice(r0, min(B_b, r0 + rows))
                    out[b0 + r0 : b0 + r.stop] = _explain_lmer_gpu(
                        packed_x[r],
                        inv_dx[r],
                        _dense_V_gpu(offsets, ids, vals, wT[:, r]),
                        None,
                        None,
                        None,
                        masks,
                        levels,
                        table_a,
                        table_b,
                        l,
                        seqlen,
                        perturbation,
                        wx if wx.shape[0] == 1 else wx[r],
                        vals,
                        importance=importance,
                    )
                continue
        out[b0 : b0 + batch_size] = _explain_lmer_gpu(
            packed_x,
            inv_dx,
            V,
            offsets,
            ids,
            w,
            masks,
            levels,
            table_a,
            table_b,
            l,
            seqlen,
            perturbation,
            wx,
            vals,
            importance=importance,
        )
    return out


class _SplitQuery:
    """The SV-weight query of each batch of RBF rows (MLX), split between Metal
    and the CPU: the first rows go to Metal (LmerIndex.pairwise_metal,
    started first, so it runs behind the previous batch's explain kernel) and
    the rest are queried on the CPU meanwhile. Both are exact (float64 on the
    CPU, int32 counts combined in float64). The Metal share follows the
    measured speeds: when the CPU waits for Metal, the GPU's time for its rows
    (including the explain kernel queued ahead of them) sets the ratio;
    when it doesn't, the GPU was faster than assumed and its share grows.

    When the explain kernel keeps the GPU busy (perturbation on short
    queries through the index sums), the share falls to one row, and once
    the CPU still waits for that row Metal gets none: even one Metal row makes the CPU wait for the previous
    batch's kernel before launching the next, leaving the GPU idle while the
    host combines, weighs and uploads (2000 x 51 bp perturbation on an M5,
    dsQTL -t 3: 5.23 s with a one-row floor, 4.94 s with the CPU query
    alone). After _SPLIT_PROBE such batches one row goes to Metal again to
    re-measure, the interval doubling while probes still wait (each costs
    that idle gap once)."""

    def __init__(self, index):
        self.index = index
        self.ratio = _METAL_QUERY_RATIO  # Metal rows per CPU row in equal time
        self.cpu_only = 0  # consecutive batches queried on the CPU alone
        self.probe = _SPLIT_PROBE  # CPU-only batches before the next probe

    def weights(self, packed_x, inv_dx, coef, inv_ds, gamma):
        B = len(packed_x)
        g = min(B, round(B * self.ratio / (1 + self.ratio)))
        if g == 0:
            self.cpu_only += 1
            if self.cpu_only < self.probe:
                k_raw = self.index.pairwise(np.ascontiguousarray(packed_x))
                return _rbf_weights_of(k_raw, inv_dx, coef, inv_ds, gamma)
            g = 1  # probe
        self.ratio_was_zero = self.ratio == 0.0
        self.cpu_only = 0
        finish = self.index.pairwise_metal(packed_x[:g])
        t0 = time.perf_counter()
        k_cpu = self.index.pairwise(np.ascontiguousarray(packed_x[g:])) if g < B else None
        t_cpu = time.perf_counter() - t0
        k_gpu = finish()
        t_wait = time.perf_counter() - t0 - t_cpu
        if g < B:
            cpu_row = t_cpu / (B - g)
            if t_wait > 0.05 * t_cpu:
                self.ratio = cpu_row / ((t_cpu + t_wait) / g)
            else:
                # Metal kept up with its g rows: at least g / (B - g)
                self.ratio = max(self.ratio, g / (B - g)) * 1.25
            self.ratio = min(max(self.ratio, 1e-3), 50.0)
            if g == 1 and t_wait > 0.05 * t_cpu:
                # Waited for a single row: the GPU is busy with explain kernels
                if self.ratio_was_zero:
                    self.probe = min(2 * self.probe, _SPLIT_PROBE_MAX)
                self.ratio = 0.0
            elif self.ratio > 0:
                self.probe = _SPLIT_PROBE
        k_raw = k_gpu if k_cpu is None else np.concatenate([k_gpu, k_cpu])
        return _rbf_weights_of(k_raw, inv_dx, coef, inv_ds, gamma)


def _use_dense_V(index, visits, rows, l, device):
    """Whether an RBF batch builds each row's V (_dense_V) and takes the V path
    rather than summing the index entries at every neighbor visit
    (_DENSE_V_COST[device], device "cpu", "metal" or "cuda"; None: never)."""
    if _DENSE_V is not None:
        return _DENSE_V
    cost = _DENSE_V_COST[device]
    if cost is None:
        return False
    e = len(index.ids) / (len(index.offsets) - 1)
    a, b, c, d = cost
    return visits * (a + b * e) > rows * 4**l * (c + d * e)
