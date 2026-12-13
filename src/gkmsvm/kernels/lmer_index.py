"""Cached l-mer index over a fixed set of sequences (a model's SVs).

The masked join (kernels/masked.py) indexes the column sequences on every
call, which costs as much for 16 queries as for 1,000. When the columns are
fixed, index them once instead: CSR over all 4^l l-mers, row v listing the
column sequence of every window (fwd and RC) equal to v. A query window w
then visits each l-mer within dmax = l - min_matches mismatches (w XOR a
precomputed mask) and adds table[m] to every column in that row. Each
matching window pair is visited once, and a call's cost depends only on the
queries.

Applies to the count-table kernels (-t 0-6; the RBF kernels through their base),
where a neighbor's weight depends on its mismatch count. With window weights
(-t 4/-t 5) every CSR entry also holds its window's weight, and a query
window's hits are scaled by its own. The neighborhood
sum_{m <= dmax} C(l, m) 3^m must be at most MAX_NEIGHBORS (e.g. 4,984 for
l=11 d=3), or DENSE_MAX_NEIGHBORS when the columns are dense enough that
lookups return many hits (see applies()), with l <= MAX_L.
"""

from __future__ import annotations

from functools import cache
from itertools import combinations, product

import numpy as np

from gkmsvm.backend import to_cpu
from gkmsvm.kernels.lmer_index_cpu import (
    _build_csr_counts,
    _build_csr_fill,
    _combine_metal_counts_cpu,
    _combine_metal_counts_w_cpu,
    _query_cpu,
    _query_impact_cpu,
    _query_mutants_cpu,
    _query_reduce_cpu,
    _query_variant_delta_cpu,
)
from gkmsvm.kernels.lmer_index_gpu import (
    _CUDA_SRC,
    _IMPACT_CUDA,
    _MUTANTS_CUDA,
    _REDUCE_CUDA,
    _cuda_fn,
    _metal_impact,
    _metal_mutants,
    _metal_query,
    _metal_reduce,
    _metal_variant_delta,
)
from gkmsvm.kernels.primitives import row_stride

# Neighbors per query window above which the masked join is used instead
MAX_NEIGHBORS = 8192
# Larger neighborhoods (e.g. l=11 d=4, 25,774) when each neighbor
# lookup returns many hits: the index is then bound by the matching window
# pairs, as any exact per-column method is. Measured on 300 bp queries,
# wgkmrbf: tie with the join at 0.6-2 column windows per l-mer (4k-16k SVs),
# 15 vs 4 seq/s at 10 (72k SVs); SMO columns (one query row each, ~0.3 per
# l-mer at N=2,000) were 4-8x slower than the join, so they keep MAX_NEIGHBORS
DENSE_MAX_NEIGHBORS = 32768
DENSE_WINDOWS_PER_LMER = 4
# 4^12 + 1 int64 offsets = 128 MB
MAX_L = 12


def neighbor_count(l: int, dmax: int) -> int:
    from math import comb

    return sum(comb(l, m) * 3**m for m in range(dmax + 1))


@cache
def _neighbor_masks_cached(l: int, active_levels: tuple[int, ...]):
    """Cached XOR masks and mismatch counts for active mismatch levels."""
    masks, levels = [], []
    for m in active_levels:
        for pos in combinations(range(l), m):
            for deltas in product((1, 2, 3), repeat=m):
                x = 0
                for p, dlt in zip(pos, deltas):
                    x |= dlt << (2 * p)
                masks.append(x)
                levels.append(m)
    masks_arr = np.array(masks, dtype=np.uint32)
    levels_arr = np.array(levels, dtype=np.int32)
    order = np.argsort(masks_arr, kind="stable")
    masks_arr = np.ascontiguousarray(masks_arr[order])
    levels_arr = np.ascontiguousarray(levels_arr[order])
    masks_arr.setflags(write=False)
    levels_arr.setflags(write=False)
    return masks_arr, levels_arr


def neighbor_masks(l: int, table: np.ndarray, dmax: int):
    """XOR masks for every l-mer within dmax mismatches, and their mismatch counts.

    Sorted by mask, so a window's neighbors u ^ mask share high bits in runs and
    their offsets lookups stay near each other (1.5x faster queries at 25,774
    neighbors and 72k SVs).
    """
    active = tuple(m for m in range(dmax + 1) if table[m] != 0)
    return _neighbor_masks_cached(l, active)


def _dmax(kernel) -> int | None:
    """Most mismatches with a non-zero pair weight, or None for kernels without an index."""
    if getattr(kernel, "_mismatch_table", None) is not None:
        return kernel.l - kernel._min_matches
    return None


def applies(kernel, n_windows: int | None = None) -> bool:
    """Whether the index can serve this (base) kernel.

    n_windows: windows to be indexed (columns x window count, fwd + RC); with
    at least DENSE_WINDOWS_PER_LMER per l-mer, neighborhoods up to
    DENSE_MAX_NEIGHBORS qualify.
    """
    dmax = _dmax(kernel)
    if dmax is None or kernel.l > MAX_L:
        return False
    count = neighbor_count(kernel.l, dmax)
    dense = n_windows is not None and n_windows >= DENSE_WINDOWS_PER_LMER * 4**kernel.l
    return count <= (DENSE_MAX_NEIGHBORS if dense else MAX_NEIGHBORS)


def index_neighbors(kernel):
    """XOR masks of every l-mer within the kernel's cutoff and their pair
    weights (by mismatch count)."""
    table = np.asarray(kernel._mismatch_table, dtype=np.float64)
    masks, levels = neighbor_masks(kernel.l, table, _dmax(kernel))
    return masks, table[levels]


_MUTANTS_THREADS = 256
# Fused row reduction on CUDA (_REDUCE_CUDA): [rows, S] float64 scratch per chunk
_REDUCE_SCRATCH_BYTES = 128 * 2**20
# Fused mutation impact / variant delta on CUDA (_IMPACT_CUDA): scratch per
# launch, 3 float64 rows of length S per variant (2 without RBF for impact)
_IMPACT_SCRATCH_BYTES = 256 * 2**20
# and (window, neighbor) items per launch, within the grid's 2^31 - 1 blocks
_IMPACT_ITEMS = 2**32
# Metal: 1024 threads per (position, sequence). Each threadgroup's [5, S]
# scratch is device memory its float atomics go through; with 128-thread
# groups, the resident ones' scratch outgrew the caches and the atomics went to
# DRAM (0.5x the CPU at 18 index entries per l-mer, so MLX used to run ISM's
# index pass on CPU above 6). Larger groups keep the same occupancy with fewer
# scratch slices live. RBF ISM, 8 x 300 bp on an M4 against the CPU's 10
# threads: 4.1x at 1.1 entries per l-mer, 3.0x at 4.4, 2.75x at 18 (the
# dsQTL -t 3 model; 128 threads: 3.2x, 1.7x, 0.52x)
_METAL_MUTANTS_THREADS = 1024
# Scratch per launch: [items, 5, S]
_MUTANTS_SCRATCH_BYTES = 256 * 2**20
# Threadgroups (each with its own length-S scratch slice) for _METAL_REDUCE
_METAL_REDUCE_GROUPS = 128
# (window, neighbor) items per _METAL_REDUCE launch, so no launch runs long
_METAL_REDUCE_ITEMS = 2**28

# int32 [levels, rows, S] counts in flight per pairwise_metal wave
_METAL_COUNT_BYTES = 256 * 2**20
# and per launch, so the counts the resident threadgroups add into stay in
# the caches. 128 x 300 bp rows on an M4 (dsQTL -t 3 SV subsets, 4 levels),
# ms per row at 256 KB / 4 MB / 64 MB per launch, CPU's 10 threads: 500 SVs
# 0.19 / 0.20 / 0.19, CPU 0.65; 8,000 SVs 1.00 / 1.18 / 1.33, CPU 3.80;
# 32,715 SVs (a row per launch) 3.64 / 4.02 / 9.08, CPU 11.85. Launches had
# held up to 512 rows of the full model
_METAL_LAUNCH_COUNT_BYTES = 256 * 2**10
# Above this many distinct pair weights, MLX queries on CPU (one int32 [rows, S]
# count block per weight)
_METAL_MAX_LEVELS = 16
# Threadgroups per launch that a few rows are split over (each row gets
# ceil(this / rows) groups), so a lone row (an SMO column) uses the whole GPU
# instead of one core
_METAL_QUERY_MIN_GROUPS = 40
# Threads per query row (_METAL_SRC). 256 x 300 bp queries, l = 10, on an M4
# against the CPU's 10 threads: 3.9x at 1.1 entries per l-mer, 3.2x at 4.4,
# 1.45x at 18 (the dsQTL -t 3 model); a thread per item, in groups of 256, was
# 1.7x, 0.76x and 0.45x
_METAL_QUERY_THREADS = 1024


class LmerIndex:
    """l-mer -> column index for fixed packed columns (fwd + optional RC)."""

    def __init__(self, kernel, by, by_rc=None):
        l = kernel.l
        self.S = by.shape[0]
        self.n_lmers = 4**l
        masks, weights = index_neighbors(kernel)
        keep = weights != 0
        self.masks, self.weights = masks[keep], weights[keep]
        # Metal counts hits per distinct weight (level) and combines them on the CPU
        self.table, self.levels = np.unique(self.weights, return_inverse=True)
        self.levels = self.levels.astype(np.int32)
        by_cpu = np.ascontiguousarray(to_cpu(by), dtype=np.uint32)
        W = by_cpu.shape[1]
        if by_rc is not None:
            by_rc_cpu = np.ascontiguousarray(to_cpu(by_rc), dtype=np.uint32)
        else:
            by_rc_cpu = np.empty((self.S, 0), dtype=np.uint32)
        # Window weights (-t 4/5): each entry's, and the query windows' (row_weights)
        self.row_weights = kernel.row_weights
        weighted = kernel.window_weights(W) is not None
        if weighted:
            wy = np.ascontiguousarray(kernel.row_weights(by_cpu), dtype=np.uint8)
            wy_rc = (
                np.ascontiguousarray(
                    kernel.row_weights(by_rc_cpu, rc=True), dtype=np.uint8
                )
                if by_rc is not None
                else np.empty((1, 0), dtype=np.uint8)
            )
        else:
            wy = wy_rc = np.empty((1, 0), dtype=np.uint8)
        counts = _build_csr_counts(by_cpu, by_rc_cpu, self.n_lmers)
        total = int(counts.sum())
        off_dtype = np.int32 if total < 2**31 else np.int64
        self.offsets = np.zeros(self.n_lmers + 1, dtype=off_dtype)
        np.cumsum(counts, out=self.offsets[1:])
        id_dtype = np.uint16 if self.S <= 65535 else np.int32
        self.ids = np.empty(total, dtype=id_dtype)
        self.vals = np.empty(total if weighted else 0, dtype=np.uint8)
        _build_csr_fill(
            by_cpu, by_rc_cpu, wy, wy_rc, self.offsets, self.ids, self.vals, self.n_lmers
        )
        self._dev = {}

    def _wx(self, bx):
        """Query rows' window weights as float64 [B or 1, W] ([1, 0] when
        unweighted)."""
        wx = self.row_weights(bx)
        return np.zeros((1, 0)) if wx is None else wx.astype(np.float64)

    def mutants_on_device(self, dev: str) -> bool:
        """Whether mutants() runs on dev (CUDA, MLX) rather than on CPU."""
        return dev in ("cuda", "mlx")

    def impact_on_device(self, dev: str) -> bool:
        """Whether impact() runs on dev's rows: CPU, CUDA (_IMPACT_CUDA), and MLX
        in the fused Metal pass (as reduce_on_device)."""
        return dev in ("cpu", "cuda") or self.reduce_on_device(dev)

    def variant_delta_on_device(self, dev: str) -> bool:
        """Whether variant_delta() runs on dev's rows: CPU, CUDA, and MLX."""
        return self.impact_on_device(dev)

    def queries_on_device(self, dev: str) -> bool:
        """Whether pairwise() queries on dev (CUDA, MLX) rather than on CPU: MLX
        queries on CPU above _METAL_MAX_LEVELS distinct weights."""
        if dev == "mlx":
            return len(self.table) <= _METAL_MAX_LEVELS
        return dev == "cuda"

    @property
    def _csr(self):
        """The index arguments of the numba queries (see _add_window)."""
        return (
            self.offsets,
            self.ids,
            self.vals,
            self.masks,
            self.weights,
            self.n_lmers,
        )

    def nbytes(self) -> int:
        return self.offsets.nbytes + self.ids.nbytes + self.vals.nbytes

    def pairwise(self, bx, diag_offset=None, *, trim=False):
        """K_raw [B, S] (or [B, S - diag_offset] when trim=True and diag_offset >= 0)
        of packed query rows bx [B, W] against the columns.

        Rows may contain padding windows (any value >= 4^l), which add nothing.
        CPU/CUDA return float64, MLX float32, on bx's device. diag_offset (CPU,
        CUDA): row b is column diag_offset + b of a self-Gram, and only its
        columns from there on are computed (the rest are 0 unless trim=True).
        """
        from gkmsvm.kernels.packed import device_of

        dev = device_of(bx)
        diag_offset = -1 if diag_offset is None else diag_offset
        col_start = diag_offset if trim and diag_offset >= 0 else 0
        if dev == "cpu":
            import numba

            bx = np.ascontiguousarray(bx)
            n_split = min(bx.shape[1], -(-numba.get_num_threads() // bx.shape[0]))
            return _query_cpu(
                bx,
                *self._csr,
                self.S,
                max(1, n_split),
                self._wx(bx),
                diag_offset,
                col_start,
            )
        if dev == "cuda":
            return self._pairwise_cuda(bx, diag_offset, col_start)
        if diag_offset >= 0:
            raise ValueError("diag_offset is not supported on MLX")
        return self._pairwise_mlx(bx)

    def reduce_on_device(self, dev: str) -> bool:
        """Whether reduce() runs on dev rather than needing CPU rows: CUDA
        (_REDUCE_CUDA), or MLX (the fused Metal pass) when the index fits its
        int32 offsets."""
        if dev == "cuda":
            return True
        return dev == "mlx" and self.offsets[-1] < 2**31

    def reduce(self, bx, inv_dx, inv_ds, coef, gamma=np.nan):
        """sum_s coef_s f(K_raw(row, s) inv_dx[row] inv_ds[s]) [B] for rows bx.

        f is exp(gamma (k - 1)) when gamma is given (RBF), else identity.
        The same as reducing pairwise(bx), without materializing it. CPU rows
        give float64 NumPy, CUDA rows float64 CuPy, MLX rows float32 MLX.
        """
        import numba

        from gkmsvm.kernels.packed import device_of

        dev = device_of(bx)
        if dev == "mlx":
            return self._reduce_mlx(bx, inv_dx, inv_ds, coef, gamma)
        if dev == "cuda":
            return self._reduce_cuda(bx, inv_dx, inv_ds, coef, gamma)
        bx = np.ascontiguousarray(bx)
        return _query_reduce_cpu(
            bx,
            *self._csr,
            self._wx(bx),
            np.ascontiguousarray(inv_dx, dtype=np.float64),
            np.ascontiguousarray(inv_ds, dtype=np.float64),
            np.ascontiguousarray(coef, dtype=np.float64),
            float(gamma),
            max(1, min(bx.shape[0], 4 * numba.get_num_threads())),
        )

    def variant_delta(self, bx, inv_dr, inv_da, inv_ds, coef, gamma=np.nan):
        """Exact kernel delta score(alt) - score(ref) [n] for rows
        bx = [ref (n rows); alt (n rows)], querying shared windows once and
        differing windows per allele. CPU: float64 NumPy, CUDA: float64 CuPy,
        MLX: float32 MLX."""
        import numba

        from gkmsvm.kernels.packed import device_of

        dev = device_of(bx)
        if dev == "mlx":
            return self._variant_delta_mlx(bx, inv_dr, inv_da, inv_ds, coef, gamma)
        if dev == "cuda":
            return self._variant_delta_cuda(bx, inv_dr, inv_da, inv_ds, coef, gamma)
        bx = np.ascontiguousarray(bx)
        return _query_variant_delta_cpu(
            bx,
            *self._csr,
            self._wx(bx),
            np.ascontiguousarray(inv_dr, dtype=np.float64),
            np.ascontiguousarray(inv_da, dtype=np.float64),
            np.ascontiguousarray(inv_ds, dtype=np.float64),
            np.ascontiguousarray(coef, dtype=np.float64),
            float(gamma),
            max(1, min(bx.shape[0] // 2, 4 * numba.get_num_threads())),
        )

    def impact(self, bx, inv_dr, inv_ds, coef, gamma=np.nan):
        """Mutation impact [n] of rows bx = [ref (n rows); alt (n rows)]
        (see _query_impact_cpu); inv_dr: 1 / sqrt(K_raw(ref, ref)) [n]. CPU rows
        give float64 NumPy, CUDA rows float64 CuPy, MLX rows (see
        impact_on_device) float32 MLX."""
        import numba

        from gkmsvm.kernels.packed import device_of

        dev = device_of(bx)
        if dev == "mlx":
            return self._impact_mlx(bx, inv_dr, inv_ds, coef, gamma)
        if dev == "cuda":
            return self._impact_cuda(bx, inv_dr, inv_ds, coef, gamma)
        bx = np.ascontiguousarray(bx)
        return _query_impact_cpu(
            bx,
            *self._csr,
            self._wx(bx),
            np.ascontiguousarray(inv_dr, dtype=np.float64),
            np.ascontiguousarray(inv_ds, dtype=np.float64),
            np.ascontiguousarray(coef, dtype=np.float64),
            float(gamma),
            max(1, min(bx.shape[0] // 2, 4 * numba.get_num_threads())),
        )

    def mutants(
        self,
        old,
        new,
        ref,
        ref_score,
        inv_dx,
        inv_dmut,
        inv_ds,
        coef,
        gamma=np.nan,
        slot_wt=None,
    ):
        """ISM deltas [4, L, B] (see _query_mutants_cpu), without [rows, S] blocks.

        slot_wt [L, 1 or B, l]: with window weights, those of the windows in
        old/new (window sets, not sequences, so their weights can't follow
        from length; ism._slot_weights). ref [B, S] on the device to run on
        (CUDA, MLX: _MUTANTS_BODY; ref_score unused), the rest on CPU.
        """
        import numba

        from gkmsvm.kernels.packed import device_of

        L, B = old.shape[:2]
        if len(self.vals) and slot_wt is None:
            raise ValueError("weighted windows need slot_wt")
        if device_of(ref) != "cpu":
            return self._mutants_gpu(
                old, new, ref, inv_dx, inv_dmut, inv_ds, coef, gamma, slot_wt
            )

        def f64(a):
            return np.ascontiguousarray(a, dtype=np.float64)

        return _query_mutants_cpu(
            np.ascontiguousarray(old),
            np.ascontiguousarray(new),
            f64(ref),
            f64(ref_score),
            *self._csr,
            np.zeros((L, 1, 0)) if slot_wt is None else f64(slot_wt),
            f64(inv_dx),
            f64(inv_dmut),
            f64(inv_ds),
            f64(coef),
            float(gamma),
            max(1, min(L * B, 4 * numba.get_num_threads())),
        )

    def _cuda_types(self):
        return (
            "int" if self.offsets.dtype == np.int32 else "long long",
            "unsigned short" if self.ids.dtype == np.uint16 else "int",
        )

    def _arrays(self, dev):
        if dev not in self._dev:
            if dev == "cuda":
                import cupy as cp

                self._dev[dev] = (
                    cp.asarray(self.offsets),
                    cp.asarray(self.ids),
                    cp.asarray(self.masks),
                    cp.asarray(self.weights),
                    cp.asarray(self.vals) if len(self.vals) else None,
                )
            else:
                import mlx.core as mx

                self._dev[dev] = (
                    mx.array(self.offsets.astype(np.int32, copy=False)),
                    mx.array(self.ids),
                    mx.array(self.masks),
                    mx.array(self.levels),
                    mx.array(self.vals.astype(np.uint32)) if len(self.vals) else None,
                )
        return self._dev[dev]

    def _pairwise_cuda(self, bx, diag_offset=-1, col_start=0):
        import cupy as cp

        offsets, ids, masks, weights, vals = self._arrays("cuda")
        bx = cp.ascontiguousarray(bx, dtype=cp.uint32)
        B, W = bx.shape
        n_cols = self.S - col_start
        if B == 0:
            return cp.empty((0, n_cols), dtype=cp.float64)
        weighted = vals is not None
        wx_stride = 0
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx))
            wx = cp.asarray(wx_np)
            wx_stride = row_stride(wx_np, W)
        else:
            wx = vals = cp.zeros(1, dtype=cp.uint8)
        out = cp.zeros((B, n_cols), dtype=cp.float64)
        n_items = W * len(self.masks)
        block = 256
        query = _cuda_fn(_CUDA_SRC, "lmer_index_query", *self._cuda_types())
        for b0 in range(0, B, 65535):  # grid.y limit
            nb = min(65535, B - b0)
            query(
                ((n_items + block - 1) // block, nb),
                (block,),
                (
                    bx[b0 : b0 + nb],
                    np.int32(W),
                    np.int64(n_items),
                    offsets,
                    ids,
                    masks,
                    weights,
                    np.int32(len(self.masks)),
                    np.int64(self.n_lmers),
                    np.int32(n_cols),
                    out[b0 : b0 + nb],
                    wx[b0:] if wx_stride else wx,
                    np.int32(wx_stride),
                    vals,
                    np.int32(weighted),
                    np.int64(diag_offset + b0 if diag_offset >= 0 else -1),
                    np.int32(col_start),
                ),
            )
        return out

    def _reduce_cuda(self, bx, inv_dx, inv_ds, coef, gamma):
        """reduce() on CUDA (_CUDA_SRC + _REDUCE_CUDA): float64 [B] on the device."""
        import cupy as cp

        offsets, ids, masks, weights, vals = self._arrays("cuda")
        bx = cp.ascontiguousarray(bx, dtype=cp.uint32)
        B, W = bx.shape
        if B == 0:
            return cp.empty(0, dtype=cp.float64)
        S = self.S
        weighted = vals is not None
        wx_stride = 0
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx))
            wx = cp.asarray(wx_np)
            wx_stride = row_stride(wx_np, W)
        else:
            wx = vals = cp.zeros(1, dtype=cp.uint8)
        rbf = not np.isnan(gamma)
        inv_dx_d, inv_ds_d, coef_d = (
            cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
            for a in (inv_dx, inv_ds, coef)
        )
        rows = min(B, 65535, max(1, _REDUCE_SCRATCH_BYTES // (8 * S)))
        buf = cp.zeros((rows, S), dtype=cp.float64)
        out = cp.empty(B, dtype=cp.float64)
        n_items = W * len(self.masks)
        block = 256
        query = _cuda_fn(_CUDA_SRC, "lmer_index_query", *self._cuda_types())
        reduce = _cuda_fn(_REDUCE_CUDA, "lmer_index_reduce_rows")
        for b0 in range(0, B, rows):
            nb = min(rows, B - b0)
            if n_items > 0:
                query(
                    ((n_items + block - 1) // block, nb),
                    (block,),
                    (
                        bx[b0 : b0 + nb],
                        np.int32(W),
                        np.int64(n_items),
                        offsets,
                        ids,
                        masks,
                        weights,
                        np.int32(len(self.masks)),
                        np.int64(self.n_lmers),
                        np.int32(S),
                        buf,
                        wx[b0:] if wx_stride else wx,
                        np.int32(wx_stride),
                        vals,
                        np.int32(weighted),
                        np.int64(-1),
                        np.int32(0),
                    ),
                )
            reduce(
                (nb,),
                (block,),
                (
                    np.int32(S),
                    inv_dx_d[b0 : b0 + nb],
                    inv_ds_d,
                    coef_d,
                    np.int32(rbf),
                    np.float64(gamma if rbf else 0.0),
                    np.float64(np.exp(-gamma) if rbf else 1.0),
                    buf,
                    out[b0 : b0 + nb],
                ),
            )
        return out

    def _impact_cuda(self, bx, inv_dr, inv_ds, coef, gamma):
        """impact() on CUDA (_IMPACT_CUDA): float64 [n] on the device."""
        import cupy as cp

        offsets, ids, masks, weights, vals = self._arrays("cuda")
        bx = cp.ascontiguousarray(bx, dtype=cp.uint32)
        n, W = bx.shape[0] // 2, bx.shape[1]
        if n == 0:
            return cp.empty(0, dtype=cp.float64)
        S = self.S
        weighted = vals is not None
        if vals is None:
            vals = cp.zeros(1, dtype=cp.uint8)
        wx_stride = 0
        wxr = wxa = vals  # (unread without window weights)
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx))
            wx_stride = row_stride(wx_np, W)
            wx = cp.asarray(wx_np)
            wxr, wxa = (wx[:n], wx[n:]) if wx_stride else (wx, wx)
        rbf = not np.isnan(gamma)
        out = cp.empty(n, dtype=cp.float64)
        rows = min(
            n,
            max(1, _IMPACT_SCRATCH_BYTES // ((3 if rbf else 2) * 8 * S)),
            max(1, _IMPACT_ITEMS // (W * len(self.masks))),
        )
        s1, s2 = cp.zeros((rows, S)), cp.zeros((rows, S))
        s0 = cp.zeros((rows, S)) if rbf else s1  # (unread without RBF)
        bits = cp.zeros((rows, (S + 31) // 32) if rbf else 1, dtype=cp.uint32)
        inv_dr, inv_ds, coef = (
            cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
            for a in (inv_dr, inv_ds, coef)
        )
        hits = _cuda_fn(_IMPACT_CUDA, "lmer_index_impact_hits", *self._cuda_types())
        mark = _cuda_fn(_IMPACT_CUDA, "lmer_index_impact_mark")
        reduce = _cuda_fn(_IMPACT_CUDA, "lmer_index_impact_reduce")
        block = 256
        for b0 in range(0, n, rows):
            nb = min(rows, n - b0)
            r, a = bx[b0 : b0 + nb], bx[n + b0 : n + b0 + nb]
            wr = wxr[b0 : b0 + nb] if wx_stride else wxr
            wa = wxa[b0 : b0 + nb] if wx_stride else wxa
            diff = r != a
            if wx_stride:
                diff |= wr != wa
            for p, sel in enumerate((diff, ~diff) if rbf else (diff,)):
                pairs = cp.flatnonzero(sel)
                n_items = len(pairs) * len(self.masks)
                if n_items == 0:
                    continue
                if p == 1:
                    mark((nb,), (block,), (np.int32(S), s1, s2, bits))
                hits(
                    ((n_items + block - 1) // block,),
                    (block,),
                    (
                        pairs,
                        np.int64(n_items),
                        np.int32(p),
                        r,
                        a,
                        np.int32(W),
                        wr,
                        wa,
                        np.int32(wx_stride),
                        offsets,
                        ids,
                        vals,
                        masks,
                        weights,
                        np.int32(len(self.masks)),
                        np.int64(self.n_lmers),
                        np.int32(S),
                        np.int32(weighted),
                        np.int32(1),  # use_bits
                        s0,
                        s1,
                        s2,
                        bits,
                    ),
                )
            reduce(
                (nb,),
                (block,),
                (
                    np.int32(S),
                    inv_dr[b0 : b0 + nb],
                    inv_ds,
                    coef,
                    np.int32(rbf),
                    np.float64(gamma if rbf else 0.0),
                    np.float64(np.exp(-gamma) if rbf else 0.0),
                    s0,
                    s1,
                    s2,
                    out[b0 : b0 + nb],
                ),
            )
        return out

    def _variant_delta_cuda(self, bx, inv_dr, inv_da, inv_ds, coef, gamma):
        """variant_delta() on CUDA (_IMPACT_CUDA): float64 [n] on the device."""
        import cupy as cp

        offsets, ids, masks, weights, vals = self._arrays("cuda")
        bx = cp.ascontiguousarray(bx, dtype=cp.uint32)
        n, W = bx.shape[0] // 2, bx.shape[1]
        if n == 0:
            return cp.empty(0, dtype=cp.float64)
        S = self.S
        weighted = vals is not None
        if vals is None:
            vals = cp.zeros(1, dtype=cp.uint8)
        wx_stride = 0
        wxr = wxa = vals
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx))
            wx_stride = row_stride(wx_np, W)
            wx = cp.asarray(wx_np)
            wxr, wxa = (wx[:n], wx[n:]) if wx_stride else (wx, wx)
        rbf = not np.isnan(gamma)
        out = cp.empty(n, dtype=cp.float64)
        rows = min(
            n,
            max(1, _IMPACT_SCRATCH_BYTES // (3 * 8 * S)),
            max(1, _IMPACT_ITEMS // max(1, W * len(self.masks))),
        )
        s0 = cp.zeros((rows, S), dtype=cp.float64)
        s1 = cp.zeros((rows, S), dtype=cp.float64)
        s2 = cp.zeros((rows, S), dtype=cp.float64)
        bits = cp.zeros(1, dtype=cp.uint32)
        inv_dr, inv_da, inv_ds, coef = (
            cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
            for a in (inv_dr, inv_da, inv_ds, coef)
        )
        hits = _cuda_fn(_IMPACT_CUDA, "lmer_index_impact_hits", *self._cuda_types())
        reduce = _cuda_fn(_IMPACT_CUDA, "lmer_index_vdelta_reduce")
        block = 256
        for b0 in range(0, n, rows):
            nb = min(rows, n - b0)
            r, a = bx[b0 : b0 + nb], bx[n + b0 : n + b0 + nb]
            wr = wxr[b0 : b0 + nb] if wx_stride else wxr
            wa = wxa[b0 : b0 + nb] if wx_stride else wxa
            diff = r != a
            if wx_stride:
                diff |= wr != wa
            for p, sel in enumerate((diff, ~diff)):
                pairs = cp.flatnonzero(sel)
                n_items = len(pairs) * len(self.masks)
                if n_items == 0:
                    continue
                hits(
                    ((n_items + block - 1) // block,),
                    (block,),
                    (
                        pairs,
                        np.int64(n_items),
                        np.int32(p),
                        r,
                        a,
                        np.int32(W),
                        wr,
                        wa,
                        np.int32(wx_stride),
                        offsets,
                        ids,
                        vals,
                        masks,
                        weights,
                        np.int32(len(self.masks)),
                        np.int64(self.n_lmers),
                        np.int32(S),
                        np.int32(weighted),
                        np.int32(0),  # use_bits=0: accumulate all shared hits
                        s0,
                        s1,
                        s2,
                        bits,
                    ),
                )
            reduce(
                (nb,),
                (block,),
                (
                    np.int32(S),
                    inv_dr[b0 : b0 + nb],
                    inv_da[b0 : b0 + nb],
                    inv_ds,
                    coef,
                    np.int32(rbf),
                    np.float64(gamma if rbf else 0.0),
                    np.float64(np.exp(-gamma) if rbf else 1.0),
                    s0,
                    s1,
                    s2,
                    out[b0 : b0 + nb],
                ),
            )
        return out

    def _pairwise_mlx(self, bx):
        """pairwise() in Metal: float32 on the device, combined from exact counts."""
        import mlx.core as mx

        if not self.queries_on_device("mlx"):
            # One int32 [rows, S] block per level; with many levels, query on
            # CPU, which shares memory with the GPU
            out = self.pairwise(np.ascontiguousarray(to_cpu(bx)))
            return mx.array(out.astype(np.float32))
        return mx.array(self.pairwise_metal(bx)().astype(np.float32))

    def pairwise_metal(self, bx):
        """Start pairwise() of rows bx in Metal (queries_on_device("mlx") must
        hold) and return a function that waits for it and gives K_raw [B, S]
        float64 NumPy, combined on the CPU from exact per-level counts, so the
        caller can work on the CPU meanwhile. Launches of at most
        _METAL_LAUNCH_COUNT_BYTES of counts, up to _METAL_COUNT_BYTES in flight."""
        import mlx.core as mx

        if self.offsets[-1] >= 2**31:
            raise ValueError("l-mer index too large for the Metal kernel")
        offsets, ids, masks, levels, vals = self._arrays("mlx")
        bx_np = np.ascontiguousarray(to_cpu(bx), dtype=np.uint32)
        B, W = bx_np.shape
        if B == 0:
            return lambda: np.zeros((0, self.S), dtype=np.float64)
        weighted = vals is not None
        query = _metal_query(weighted)
        if weighted:  # the query windows' weights (row_weights)
            wx_np = np.ascontiguousarray(self.row_weights(bx_np), dtype=np.uint32)
            wx_stride = row_stride(wx_np, W)
        n_lev = len(self.table)
        words = 2 if weighted else 1
        row_bytes = 4 * words * n_lev * self.S
        rows = max(1, _METAL_LAUNCH_COUNT_BYTES // row_bytes)
        wave = max(rows, _METAL_COUNT_BYTES // row_bytes // rows * rows)

        def launch(b0, nb):
            split = max(1, -(-_METAL_QUERY_MIN_GROUPS // nb))
            kw = dict(
                template=[],
                grid=(nb * split * _METAL_QUERY_THREADS, 1, 1),
                threadgroup=(_METAL_QUERY_THREADS, 1, 1),
                init_value=0,
            )
            q = mx.array(bx_np[b0 : b0 + nb].ravel())
            if weighted:
                params = mx.array(
                    [W, len(self.masks), self.S, self.n_lmers, nb, split, wx_stride],
                    dtype=mx.int32,
                )
                wq = wx_np[b0 : b0 + nb] if wx_stride else wx_np
                return query(
                    inputs=[q, mx.array(wq.ravel()), offsets, ids, vals, masks]
                    + [levels, params],
                    output_shapes=[(n_lev * nb * self.S,)] * 2,
                    output_dtypes=[mx.uint32, mx.uint32],
                    **kw,
                )
            params = mx.array(
                [W, len(self.masks), self.S, self.n_lmers, nb, split], dtype=mx.int32
            )
            return query(
                inputs=[q, offsets, ids, masks, levels, params],
                output_shapes=[(n_lev * nb * self.S,)],
                output_dtypes=[mx.int32],
                **kw,
            )

        def start(w0):
            outs = [
                (b0, min(rows, B - b0), launch(b0, min(rows, B - b0)))
                for b0 in range(w0, min(B, w0 + wave), rows)
            ]
            mx.async_eval([a for *_, o in outs for a in o])
            return outs

        first = start(0)

        def finish():
            out = np.zeros((B, self.S), dtype=np.float64)
            table_f64 = np.ascontiguousarray(self.table[:n_lev], dtype=np.float64)
            for w0 in range(0, B, wave):
                outs = first if w0 == 0 else start(w0)
                for b0, nb, o in outs:
                    mx.eval(o)
                    if weighted:
                        lo = np.asarray(o[0]).reshape(n_lev, nb, self.S)
                        hi = np.asarray(o[1]).reshape(n_lev, nb, self.S)
                        _combine_metal_counts_w_cpu(lo, hi, table_f64, out, b0)
                    else:
                        counts = np.asarray(o[0]).reshape(n_lev, nb, self.S)
                        _combine_metal_counts_cpu(counts, table_f64, out, b0)
            return out

        return finish

    def _reduce_mlx(self, bx, inv_dx, inv_ds, coef, gamma):
        """reduce() in Metal (_METAL_REDUCE): float32 [B] on the device."""
        import mlx.core as mx

        if not self.reduce_on_device("mlx"):
            raise ValueError("l-mer index too large for the Metal kernel")
        offsets, ids, masks, _, vals = self._arrays("mlx")
        if "mlx_weights" not in self._dev:
            self._dev["mlx_weights"] = mx.array(self.weights.astype(np.float32))
        bx_np = np.ascontiguousarray(to_cpu(bx), dtype=np.uint32)
        B, W = bx_np.shape
        if B == 0:
            return mx.zeros(0, dtype=mx.float32)
        weighted = vals is not None
        wx_stride = 0
        # (a 1-element MLX input would be a constant, not a device pointer)
        wx_np = np.zeros(2, dtype=np.uint32)
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx_np), dtype=np.uint32)
            wx_stride = row_stride(wx_np, W)
        vals = mx.zeros(2, dtype=mx.uint32) if vals is None else vals
        rbf = not np.isnan(gamma)
        fparams = mx.array(
            [float(gamma) if rbf else 0.0, float(np.exp(-gamma)) if rbf else 1.0],
            dtype=mx.float32,
        )

        def f32(a):
            return mx.array(np.ascontiguousarray(to_cpu(a), dtype=np.float32))

        inv_dx, inv_ds, coef = f32(inv_dx), f32(inv_ds), f32(coef)
        rows = max(1, _METAL_REDUCE_ITEMS // max(1, W * len(self.masks)))
        parts = []
        for b0 in range(0, B, rows):
            nb = min(rows, B - b0)
            G = min(nb, _METAL_REDUCE_GROUPS)
            wq = wx_np[b0 : b0 + nb] if wx_stride else wx_np
            params = [W, len(self.masks), self.S, self.n_lmers, nb, G]
            params += [int(weighted), wx_stride, int(rbf)]
            _, out = _metal_reduce()(
                inputs=[
                    mx.array(bx_np[b0 : b0 + nb].ravel()),
                    mx.array(np.ascontiguousarray(wq).ravel()),
                    offsets,
                    ids,
                    vals,
                    masks,
                    self._dev["mlx_weights"],
                    inv_dx[b0 : b0 + nb],
                    inv_ds,
                    coef,
                    mx.array(params, dtype=mx.int32),
                    fparams,
                ],
                template=[],
                grid=(G * _METAL_QUERY_THREADS, 1, 1),
                threadgroup=(_METAL_QUERY_THREADS, 1, 1),
                output_shapes=[(G * self.S,), (nb,)],
                output_dtypes=[mx.float32, mx.float32],
                init_value=0,
            )
            parts.append(out)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    def _impact_mlx(self, bx, inv_dr, inv_ds, coef, gamma):
        """impact() in Metal (_METAL_IMPACT): float32 [n] on the device."""
        import mlx.core as mx

        if not self.reduce_on_device("mlx"):
            raise ValueError("l-mer index too large for the Metal kernel")
        offsets, ids, masks, _, vals = self._arrays("mlx")
        if "mlx_weights" not in self._dev:
            self._dev["mlx_weights"] = mx.array(self.weights.astype(np.float32))
        bx_np = np.ascontiguousarray(to_cpu(bx), dtype=np.uint32)
        n, W = bx_np.shape[0] // 2, bx_np.shape[1]
        if n == 0:
            return mx.zeros(0, dtype=mx.float32)
        weighted = vals is not None
        wx_stride = 0
        wxr = wxa = np.zeros(2, dtype=np.uint32)  # (see _reduce_mlx)
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx_np), dtype=np.uint32)
            wx_stride = row_stride(wx_np, W)
            wxr, wxa = (wx_np[:n], wx_np[n:]) if wx_stride else (wx_np, wx_np)
        vals = mx.zeros(2, dtype=mx.uint32) if vals is None else vals
        rbf = not np.isnan(gamma)
        fparams = mx.array(
            [float(gamma) if rbf else 0.0, float(np.exp(-gamma)) if rbf else 0.0],
            dtype=mx.float32,
        )

        def f32(a):
            return mx.array(np.ascontiguousarray(to_cpu(a), dtype=np.float32))

        inv_dr, inv_ds, coef = f32(inv_dr), f32(inv_ds), f32(coef)
        rows = max(1, _METAL_REDUCE_ITEMS // max(1, W * len(self.masks)))
        parts = []
        for b0 in range(0, n, rows):
            nb = min(rows, n - b0)
            G = min(nb, _METAL_REDUCE_GROUPS)
            params = [W, len(self.masks), self.S, self.n_lmers, nb, G]
            params += [int(weighted), wx_stride, int(rbf)]

            def rows_of(a, start, stride=W):
                return mx.array(a[start : start + nb].ravel() if stride else a)

            _, out = _metal_impact()(
                inputs=[
                    rows_of(bx_np, b0),
                    rows_of(bx_np, n + b0),
                    rows_of(wxr, b0, wx_stride),
                    rows_of(wxa, b0, wx_stride),
                    offsets,
                    ids,
                    vals,
                    masks,
                    self._dev["mlx_weights"],
                    inv_dr[b0 : b0 + nb],
                    inv_ds,
                    coef,
                    mx.array(params, dtype=mx.int32),
                    fparams,
                ],
                template=[],
                grid=(G * _METAL_QUERY_THREADS, 1, 1),
                threadgroup=(_METAL_QUERY_THREADS, 1, 1),
                output_shapes=[((3 if rbf else 2) * G * self.S,), (nb,)],
                output_dtypes=[mx.float32, mx.float32],
                init_value=0,
            )
            parts.append(out)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    def _variant_delta_mlx(self, bx, inv_dr, inv_da, inv_ds, coef, gamma):
        """variant_delta() in Metal (_METAL_VARIANT_DELTA): float32 [n] on the device."""
        import mlx.core as mx

        if not self.reduce_on_device("mlx"):
            raise ValueError("l-mer index too large for the Metal kernel")
        offsets, ids, masks, _, vals = self._arrays("mlx")
        if "mlx_weights" not in self._dev:
            self._dev["mlx_weights"] = mx.array(self.weights.astype(np.float32))
        bx_np = np.ascontiguousarray(to_cpu(bx), dtype=np.uint32)
        n, W = bx_np.shape[0] // 2, bx_np.shape[1]
        if n == 0:
            return mx.zeros(0, dtype=mx.float32)
        weighted = vals is not None
        wx_stride = 0
        wxr = wxa = np.zeros(2, dtype=np.uint32)
        if weighted:
            wx_np = np.ascontiguousarray(self.row_weights(bx_np), dtype=np.uint32)
            wx_stride = row_stride(wx_np, W)
            wxr, wxa = (wx_np[:n], wx_np[n:]) if wx_stride else (wx_np, wx_np)
        vals = mx.zeros(2, dtype=mx.uint32) if vals is None else vals
        rbf = not np.isnan(gamma)
        fparams = mx.array(
            [float(gamma) if rbf else 0.0, float(np.exp(-gamma)) if rbf else 1.0],
            dtype=mx.float32,
        )

        def f32(a):
            return mx.array(np.ascontiguousarray(to_cpu(a), dtype=np.float32))

        inv_dr, inv_da, inv_ds, coef = f32(inv_dr), f32(inv_da), f32(inv_ds), f32(coef)
        rows = max(1, _METAL_REDUCE_ITEMS // max(1, W * len(self.masks)))
        parts = []
        for b0 in range(0, n, rows):
            nb = min(rows, n - b0)
            G = min(nb, _METAL_REDUCE_GROUPS)
            params = [W, len(self.masks), self.S, self.n_lmers, nb, G]
            params += [int(weighted), wx_stride, int(rbf)]

            def rows_of(a, start, stride=W):
                return mx.array(a[start : start + nb].ravel() if stride else a)

            _, out = _metal_variant_delta()(
                inputs=[
                    rows_of(bx_np, b0),
                    rows_of(bx_np, n + b0),
                    rows_of(wxr, b0, wx_stride),
                    rows_of(wxa, b0, wx_stride),
                    offsets,
                    ids,
                    vals,
                    masks,
                    self._dev["mlx_weights"],
                    inv_dr[b0 : b0 + nb],
                    inv_da[b0 : b0 + nb],
                    inv_ds,
                    coef,
                    mx.array(params, dtype=mx.int32),
                    fparams,
                ],
                template=[],
                grid=(G * _METAL_QUERY_THREADS, 1, 1),
                threadgroup=(_METAL_QUERY_THREADS, 1, 1),
                output_shapes=[(3 * G * self.S,), (nb,)],
                output_dtypes=[mx.float32, mx.float32],
                init_value=0,
            )
            parts.append(out)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    def _mutants_gpu(
        self, old, new, ref, inv_dx, inv_dmut, inv_ds, coef, gamma, slot_wt
    ):
        """mutants() on ref's device (CUDA or MLX): [4, L, B] there."""
        from gkmsvm.kernels.packed import device_of

        L, B, l = old.shape
        S = self.S
        weighted = len(self.vals) > 0
        rbf = not np.isnan(gamma)
        R = 1 if slot_wt is None else slot_wt.shape[1]
        # (a 1-element MLX input would be a constant, not a device pointer)
        slot_wt = np.zeros(2) if slot_wt is None else slot_wt
        n_items = L * B
        per_launch = max(1, _MUTANTS_SCRATCH_BYTES // (4 * S * 8))
        ints = (L, B, l, S, len(self.masks), self.n_lmers, R, int(weighted), int(rbf))
        floats = (float(gamma) if rbf else 0.0, float(np.exp(-gamma)) if rbf else 1.0)
        if device_of(ref) == "cuda":
            import cupy as cp

            offsets, ids, masks, weights, vals = self._arrays("cuda")
            if vals is None:
                vals = cp.zeros(1, dtype=cp.uint8)

            def f64(a):
                return cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))

            old_d = cp.asarray(np.ascontiguousarray(old, dtype=np.uint32))
            new_d = cp.asarray(np.ascontiguousarray(new, dtype=np.uint32))
            ref_d = f64(ref)
            slot_wt_d = f64(slot_wt)
            inv_dx_d = f64(inv_dx)
            inv_dmut_d = f64(inv_dmut)
            inv_ds_d = f64(inv_ds)
            coef_d = f64(coef)
            per_launch = min(
                per_launch, max(1, _IMPACT_ITEMS // max(1, 4 * l * len(self.masks)))
            )
            out = cp.empty(4 * n_items, dtype=cp.float64)
            scratch = cp.zeros(min(per_launch, n_items) * 4 * S, dtype=cp.float64)
            hits = _cuda_fn(_MUTANTS_CUDA, "lmer_index_mutants_hits", *self._cuda_types())
            reduce = _cuda_fn(_MUTANTS_CUDA, "lmer_index_mutants_reduce")
            block = _MUTANTS_THREADS
            for i0 in range(0, n_items, per_launch):
                n = min(per_launch, n_items - i0)
                n_total = n * 4 * l * len(self.masks)
                if n_total > 0:
                    hits(
                        ((n_total + block - 1) // block,),
                        (block,),
                        (
                            old_d,
                            new_d,
                            offsets,
                            ids,
                            vals,
                            masks,
                            weights,
                            slot_wt_d,
                            scratch,
                            np.int64(i0),
                            np.int32(n),
                            np.int32(L),
                            np.int32(B),
                            np.int32(l),
                            np.int32(S),
                            np.int32(len(self.masks)),
                            np.int64(self.n_lmers),
                            np.int32(R),
                            np.int32(weighted),
                        ),
                    )
                reduce(
                    (n,),
                    (block,),
                    (
                        old_d,
                        new_d,
                        ref_d,
                        inv_dx_d,
                        inv_dmut_d,
                        inv_ds_d,
                        coef_d,
                        scratch,
                        out,
                        np.int64(i0),
                        np.int32(L),
                        np.int32(B),
                        np.int32(l),
                        np.int32(S),
                        np.int64(self.n_lmers),
                        np.int32(rbf),
                        np.float64(floats[0]),
                        np.float64(floats[1]),
                    ),
                )
            return out.reshape(4, L, B)
        import mlx.core as mx

        if self.offsets[-1] >= 2**31:
            raise ValueError("l-mer index too large for the Metal kernel")
        offsets, ids, masks, _, vals = self._arrays("mlx")
        if "mlx_weights" not in self._dev:
            self._dev["mlx_weights"] = mx.array(self.weights.astype(np.float32))
        vals = mx.zeros(2, dtype=mx.uint32) if vals is None else vals

        def f32(a):
            return mx.array(np.asarray(to_cpu(a), dtype=np.float32))

        inputs = [
            mx.array(np.ascontiguousarray(old, dtype=np.uint32)),
            mx.array(np.ascontiguousarray(new, dtype=np.uint32)),
            ref.astype(mx.float32),
            offsets,
            ids,
            vals,
            masks,
            self._dev["mlx_weights"],
            f32(slot_wt),
            f32(inv_dx),
            f32(inv_dmut),
            f32(inv_ds),
            f32(coef),
        ]
        max_groups = min(
            _METAL_REDUCE_GROUPS, max(1, _MUTANTS_SCRATCH_BYTES // (4 * S * 4))
        )
        per_chunk = max(1, _METAL_REDUCE_ITEMS // max(1, 4 * l * len(self.masks)))
        parts = []
        for i0 in range(0, n_items, per_chunk):
            n = min(per_chunk, n_items - i0)
            G = min(n, max_groups)
            _, part = _metal_mutants()(
                inputs=inputs
                + [mx.array((i0, n, G) + ints, dtype=mx.int64).astype(mx.int32)]
                + [mx.array(floats, dtype=mx.float32)],
                template=[],
                grid=(G * _METAL_MUTANTS_THREADS, 1, 1),
                threadgroup=(_METAL_MUTANTS_THREADS, 1, 1),
                output_shapes=[(G * 4 * S,), (4 * n,)],
                output_dtypes=[mx.float32, mx.float32],
                init_value=0,
            )
            parts.append(part.reshape(4, n))
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        return out.reshape(4, L, B)
