"""In silico mutagenesis for gapped k-mer SVMs.

Window-delta optimization: when a single base changes, only ~l of the
W = L - l + 1 windows are affected. Instead of recomputing the full kernel,
we compute the delta from the affected windows only. With window weights
(-t 4/-t 5) each affected window keeps the weight of its position in the
sequence (_slot_weights).
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numba import njit, prange

from gkmsvm.backend import float_dtype, get_array_module, is_mlx, to_cpu
from gkmsvm.inputs import _per_position, _progress, _rows, _short_rows, as_batch
from gkmsvm.kernels.packed import PAD_WINDOW, device_of
from gkmsvm.kernels.primitives import _counts, row_stride
from gkmsvm.kernels.rbf import RbfKernel
from gkmsvm.svm import GkmSVM, _normalized_dot


def ism(
    model: GkmSVM,
    x,
    *,
    lengths=None,
    batch_size: int | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Compute score change for every single-base substitution.

    Args:
        model: A GkmSVM model.
        x: [B, 4, L] one-hot encoded reference sequences, or a list of
            [4, L_i] arrays or DNA strings of different lengths.
        lengths: [B] lengths of x's rows when they differ (x padded to the
            longest).
        batch_size: Process inputs in batches of this size.  ``None``
            means process all at once (when ``verbose=False``) or
            one at a time (when ``verbose=True``).
        verbose: Show tqdm progress bar over input batches.

    Returns:
        [B, 4, L] score deltas; 0 past each sequence's length, NaN for
        sequences shorter than l (with a warning).
    """
    x, lengths = as_batch(x, lengths)
    x = model._match_device(x)
    l = model.kernel.base.l
    short = _short_rows(lengths, l, "ISM deltas")
    # Without the table, each (position, sequence) queries the l windows
    # covering the position before and after each substitution
    model._plan_lmer_table(5 * l * x.shape[0] * x.shape[-1], model._device_name())

    def rows(s, e):
        return _ism_packed(model, x[s:e], _rows(lengths, s, e - s))

    bs = batch_size if batch_size is not None else (1 if verbose else None)
    if bs is not None and x.shape[0] > bs:
        xp = get_array_module(x)
        chunks = _progress(range(0, x.shape[0], bs), verbose, "ISM")
        out = xp.concatenate([rows(s, s + bs) for s in chunks], axis=0)
    else:
        out = rows(0, x.shape[0])
    return _per_position(out, lengths, short)


# -----------------------------------------------------------------------
# Packed path: kernel deltas from the windows covering each position
# -----------------------------------------------------------------------


def _ism_packed(model, x, lengths=None):
    """ISM from the base kernel's packed windows (any kernel whose SVs pack).

    Kernels with an l-mer table add table weights over the windows covering
    each position (_ism_table). With the l-mer index, a fused pass per
    (position, sequence) reduces each mutant over the SVs (_ism_index).
    Otherwise per-SV kernel values for each mutant are computed in blocks
    that hold at most ``GkmSVM._MAX_SCORE_BYTES`` of them (_ism_kernel).
    """
    xp = get_array_module(x)
    B, L = x.shape[0], x.shape[-1]
    base = model.kernel.base
    S = model.num_support_vectors
    # A table exists only for non-RBF kernels
    table = model._lmer_table_for(xp)
    # Sequences per block: the mutant windows stay near _BLOCK_BYTES, and the
    # [rows, S] kernel values within _MAX_SCORE_BYTES (the reference rows for
    # the index path, those and a block of positions' mutants otherwise)
    rows = _BLOCK_BYTES // (8 * L * base.l * 4)
    if table is not None:
        fn = _ism_table
        rows = _BLOCK_BYTES // max(1, 32 * L)
    elif model._sv_index() is not None:
        fn = _ism_index
        rows = min(rows, model._MAX_SCORE_BYTES // (8 * S))
    else:
        fn = _ism_kernel
        rows = min(rows, model._MAX_SCORE_BYTES // (6 * L * 8 * S))
    rows = max(1, rows)
    parts = [
        fn(
            model,
            x[s : s + rows],
            table,
            _rows(lengths, s, rows),
        )
        for s in range(0, B, rows)
    ]
    out = parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=0)
    return out.astype(float_dtype(out))


# Mutant windows built per block of sequences
_BLOCK_BYTES = 256 * 2**20


@njit(parallel=True, cache=True)
def _ism_table_cpu(bx, table, w, weighted, diag_ref, mut_diag, normalize, l, L):
    """Fused ISM from the l-mer table directly into [B, 4, L] float64.

    Computes mutated windows in registers from bx without allocating [4, L, B, l]
    window or table arrays, caches per-window weighted table lookups once per
    sequence, and skips the reference base v == a.
    """
    B, W = bx.shape
    counts = _counts(bx)
    out = np.zeros((B, 4, L), dtype=np.float64)
    for b in prange(B):
        n = counts[b]
        if n <= 0:
            continue
        w_row = min(np.int64(b), w.shape[0] - 1) if weighted else np.int64(0)
        ref_win = np.empty(n, dtype=np.float64)
        ref_raw = 0.0
        for i in range(n):
            wi = float(w[w_row, i]) if weighted else 1.0
            val = wi * table[bx[b, i]]
            ref_win[i] = val
            ref_raw += val
        if normalize:
            dref = diag_ref[b]
            inv_ref = 1.0 / np.sqrt(dref if dref > 1e-10 else 1e-10)
            ref_norm = ref_raw * inv_ref
        else:
            dref = 0.0
            ref_norm = 0.0
        for p in range(L):
            a_s = p - l + 1
            if a_s < 0:
                a_s = 0
            a_e = p + 1
            if a_e > n:
                a_e = n
            if a_s >= a_e:
                continue
            d0 = 0.0
            d1 = 0.0
            d2 = 0.0
            d3 = 0.0
            for i in range(a_s, a_e):
                u = bx[b, i]
                sh = np.uint32(2 * (p - i))
                a = (u >> sh) & np.uint32(3)
                cl = u & ~(np.uint32(3) << sh)
                wi = float(w[w_row, i]) if weighted else 1.0
                t_old = ref_win[i]
                if a != np.uint32(0):
                    d0 += wi * table[cl] - t_old
                if a != np.uint32(1):
                    d1 += wi * table[cl | (np.uint32(1) << sh)] - t_old
                if a != np.uint32(2):
                    d2 += wi * table[cl | (np.uint32(2) << sh)] - t_old
                if a != np.uint32(3):
                    d3 += wi * table[cl | (np.uint32(3) << sh)] - t_old
            if normalize:
                for v in range(4):
                    dv = d0 if v == 0 else (d1 if v == 1 else (d2 if v == 2 else d3))
                    dm = mut_diag[v, p, b]
                    if dv == 0.0 and dm == dref:
                        out[b, v, p] = 0.0
                    else:
                        out[b, v, p] = (ref_raw + dv) / np.sqrt(
                            dm if dm > 1e-10 else 1e-10
                        ) - ref_norm
            else:
                out[b, 0, p] = d0
                out[b, 1, p] = d1
                out[b, 2, p] = d2
                out[b, 3, p] = d3
    return out


_ISM_TABLE_CUDA = r"""
#define PAD_WINDOW 0xFFFFFFFFu

extern "C" __global__ void ism_table_cuda(
    const unsigned int* __restrict__ bx, const double* __restrict__ table,
    const unsigned char* __restrict__ w, int w_stride, int weighted,
    const double* __restrict__ ref_raw, const double* __restrict__ diag_ref,
    const double* __restrict__ mut_diag, int normalize,
    double* __restrict__ out, int B, int W, int l, int L)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * L;
    if (idx >= total) return;
    int b = (int)(idx / L), p = (int)(idx - (long long)b * L);
    const unsigned int* row = bx + (long long)b * W;
    const unsigned char* wb = w + (long long)b * w_stride;
    int a_s = max(0, p - l + 1), a_e = min(p + 1, W);
    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
    for (int i = a_s; i < a_e; i++) {
        unsigned int u = row[i];
        if (u == PAD_WINDOW) break;
        int sh = 2 * (p - i);
        unsigned int a = (u >> sh) & 3u;
        unsigned int cl = u & ~(3u << sh);
        double wi = weighted ? (double)wb[i] : 1.0;
        double t_old = wi * table[u];
        if (a != 0u) d0 += wi * table[cl] - t_old;
        if (a != 1u) d1 += wi * table[cl | (1u << sh)] - t_old;
        if (a != 2u) d2 += wi * table[cl | (2u << sh)] - t_old;
        if (a != 3u) d3 += wi * table[cl | (3u << sh)] - t_old;
    }
    long long base_out = (long long)b * 4 * L + p;
    if (!normalize) {
        out[base_out] = d0;
        out[base_out + L] = d1;
        out[base_out + 2 * L] = d2;
        out[base_out + 3 * L] = d3;
    } else {
        double rr = ref_raw[b];
        double dref = diag_ref[b];
        double ref_norm = rr / sqrt(dref > 1e-10 ? dref : 1e-10);
        long long LB = (long long)L * B;
        long long pb = (long long)p * B + b;
        double ds[4] = {d0, d1, d2, d3};
        for (int v = 0; v < 4; v++) {
            double dm = mut_diag[v * LB + pb];
            out[base_out + (long long)v * L] =
                (ds[v] == 0.0 && dm == dref)
                    ? 0.0
                    : (rr + ds[v]) / sqrt(dm > 1e-10 ? dm : 1e-10) - ref_norm;
        }
    }
}
"""

_ISM_TABLE_METAL = """
    uint idx = thread_position_in_grid.x;
    int B = params[0], W = params[1], l = params[2], L = params[3];
    int weighted = params[4], w_stride = params[5], normalize = params[6];
    long total = (long)B * L;
    if ((long)idx >= total) return;
    int b = (int)((long)idx / L), p = (int)((long)idx - (long)b * L);
    const device uint* row = bx + (long)b * W;
    const device uchar* wb = w + (long)b * w_stride;
    int a_s = max(0, p - l + 1), a_e = min(p + 1, W);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = a_s; i < a_e; i++) {
        uint u = row[i];
        if (u == 0xFFFFFFFFu) break;
        int sh = 2 * (p - i);
        uint a = (u >> sh) & 3u;
        uint cl = u & ~(3u << sh);
        float wi = weighted ? (float)wb[i] : 1.0f;
        float t_old = wi * table[u];
        if (a != 0u) d0 += wi * table[cl] - t_old;
        if (a != 1u) d1 += wi * table[cl | (1u << sh)] - t_old;
        if (a != 2u) d2 += wi * table[cl | (2u << sh)] - t_old;
        if (a != 3u) d3 += wi * table[cl | (3u << sh)] - t_old;
    }
    long base_out = (long)b * 4 * L + p;
    if (!normalize) {
        out[base_out] = d0;
        out[base_out + L] = d1;
        out[base_out + 2 * L] = d2;
        out[base_out + 3 * L] = d3;
    } else {
        float rr = ref_raw[b];
        float dref = diag_ref[b];
        float ref_norm = rr / sqrt(max(dref, 1e-10f));
        long LB = (long)L * B;
        long pb = (long)p * B + b;
        float ds[4] = {d0, d1, d2, d3};
        for (int v = 0; v < 4; v++) {
            float dm = mut_diag[(long)v * LB + pb];
            out[base_out + (long)v * L] =
                (ds[v] == 0.0f && dm == dref)
                    ? 0.0f
                    : (rr + ds[v]) / sqrt(max(dm, 1e-10f)) - ref_norm;
        }
    }
"""


@cache
def _cuda_ism_table():
    import cupy as cp

    return cp.RawKernel(_ISM_TABLE_CUDA, "ism_table_cuda")


@cache
def _metal_ism_table():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gkm_ism_table",
        input_names=["bx", "table", "w", "ref_raw", "diag_ref", "mut_diag", "params"],
        output_names=["out"],
        source=_ISM_TABLE_METAL,
    )


def _ism_table(model, x, table, lengths=None):
    """f(mutant) - f(x) from the l-mer table: [B, 4, L]."""
    xp = get_array_module(x)
    base = model.kernel
    B, L = x.shape[0], x.shape[-1]
    l = base.base.l
    bx, bx_rc = base.pack_both(x, lengths)
    W = bx.shape[1]
    if B == 0 or W <= 0:
        return xp.zeros((B, 4, L), dtype=float_dtype(x))
    if base.normalize:
        diag_ref = base.raw_diag_packed(bx, bx_rc)
        mut_diag = base.raw_diag_mutants(bx, bx_rc, None, None, diag_ref, L=L)
    else:
        diag_ref = None
        mut_diag = None
    w = base.base.row_weights(bx)
    weighted = w is not None
    dev = device_of(bx)
    if dev == "cpu":
        w_arr = (
            np.ascontiguousarray(w, dtype=np.uint8)
            if weighted
            else np.empty((1, 0), dtype=np.uint8)
        )
        dr = (
            np.ascontiguousarray(diag_ref, dtype=np.float64)
            if base.normalize
            else np.empty(1, dtype=np.float64)
        )
        md = (
            np.ascontiguousarray(mut_diag, dtype=np.float64)
            if base.normalize
            else np.empty((1, 1, 1), dtype=np.float64)
        )
        return _ism_table_cpu(
            np.ascontiguousarray(bx, dtype=np.uint32),
            np.ascontiguousarray(table, dtype=np.float64),
            w_arr,
            weighted,
            dr,
            md,
            bool(base.normalize),
            l,
            L,
        )
    ref_raw = (
        model._table_raw(bx, table)
        if base.normalize
        else xp.zeros(1, dtype=table.dtype)
    )
    w_stride = 0 if not weighted else row_stride(w, W)
    if dev == "cuda":
        import cupy as cp

        bx_d = cp.ascontiguousarray(bx, dtype=cp.uint32)
        w_d = (
            cp.ascontiguousarray(cp.asarray(w, dtype=cp.uint8))
            if weighted
            else cp.empty(1, dtype=cp.uint8)
        )
        dr_d = (
            cp.ascontiguousarray(diag_ref, dtype=cp.float64)
            if base.normalize
            else cp.empty(1, dtype=cp.float64)
        )
        md_d = (
            cp.ascontiguousarray(mut_diag, dtype=cp.float64)
            if base.normalize
            else cp.empty(1, dtype=cp.float64)
        )
        out = cp.empty(B * 4 * L, dtype=cp.float64)
        block = 256
        grid = (B * L + block - 1) // block
        _cuda_ism_table()(
            (grid,),
            (block,),
            (
                bx_d,
                cp.ascontiguousarray(table, dtype=cp.float64),
                w_d,
                np.int32(w_stride),
                np.int32(1 if weighted else 0),
                cp.ascontiguousarray(ref_raw, dtype=cp.float64),
                dr_d,
                md_d,
                np.int32(1 if base.normalize else 0),
                out,
                np.int32(B),
                np.int32(W),
                np.int32(l),
                np.int32(L),
            ),
        )
        return out.reshape(B, 4, L)
    import mlx.core as mx

    w_mx = (
        mx.array(np.ascontiguousarray(w, dtype=np.uint8).ravel())
        if weighted
        else mx.zeros((1,), dtype=mx.uint8)
    )
    dr_mx = (
        mx.array(diag_ref).astype(mx.float32)
        if base.normalize
        else mx.zeros((1,), dtype=mx.float32)
    )
    md_mx = (
        mx.array(mut_diag).astype(mx.float32)
        if base.normalize
        else mx.zeros((1,), dtype=mx.float32)
    )
    params = mx.array(
        [B, W, l, L, int(weighted), w_stride, int(base.normalize)], dtype=mx.int32
    )
    block = min(B * L, 256)
    grid = ((B * L + block - 1) // block) * block
    out = _metal_ism_table()(
        inputs=[
            bx.astype(mx.uint32),
            table.astype(mx.float32),
            w_mx,
            ref_raw.astype(mx.float32),
            dr_mx,
            md_mx,
            params,
        ],
        template=[],
        grid=(grid, 1, 1),
        threadgroup=(block, 1, 1),
        output_shapes=[(B * 4 * L,)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(B, 4, L)


def _ism_index(model, x, _table=None, lengths=None):
    """f(mutant) - f(x) through the l-mer index: [B, 4, L].

    One fused pass per (position, sequence) adds the changed windows' hits to
    the reference row and reduces over SVs, so no [mutants, S] block exists
    (on CPU a cache-resident length-S buffer, on CUDA/Metal a scratch slice
    per thread block).
    """
    kernel = model.kernel
    base = kernel.base
    index = model._sv_index()
    xp = get_array_module(x)
    bx, bx_rc = base.pack_both(x, lengths)
    old, new, diag_ref, mut_diag = _mutants(base, x, bx, bx_rc)
    inv_dx, inv_ds = model._inv_norms(
        None if diag_ref is None else to_cpu(diag_ref), x.shape[0]
    )
    inv_dmut = (
        np.ones(new.shape[:3])
        if mut_diag is None
        else 1 / np.sqrt(np.clip(to_cpu(mut_diag).astype(np.float64), 1e-20, None))
    )
    gamma = kernel.gamma if isinstance(kernel, RbfKernel) else np.nan
    coef = model.coefficients
    host = xp is np or not index.mutants_on_device(device_of(bx))
    if host:
        bx = np.ascontiguousarray(to_cpu(bx))
        coef = to_cpu(coef)
    ref = index.pairwise(bx)  # [B, S], on the device mutants() runs on
    if host:
        diag_x_arr = (
            to_cpu(diag_ref).astype(np.float64)
            if base.normalize
            else np.ones(1, dtype=np.float64)
        )
        diag_sv_arr = (
            to_cpu(model._sv_diag()).astype(np.float64)
            if base.normalize
            else np.ones(1, dtype=np.float64)
        )
        ref_score = _normalized_dot(
            np.ascontiguousarray(ref, dtype=np.float64),
            diag_x_arr,
            diag_sv_arr,
            bool(base.normalize),
            np.ascontiguousarray(coef, dtype=np.float64),
            float(gamma),
        )
    else:
        ref_score = None
    out = index.mutants(
        old,
        new,
        ref,
        ref_score,
        inv_dx,
        inv_dmut,
        inv_ds,
        coef,
        gamma,
        _slot_weights(base, x.shape[-1], lengths),
    )
    if host and xp is not np:
        out = xp.asarray(out.astype(np.float32 if is_mlx(x) else np.float64))
    return out.transpose(2, 0, 1)


def _ism_kernel(model, x, _table=None, lengths=None):
    """f(mutant) - f(x) from per-SV kernel values: [B, 4, L]."""
    xp = get_array_module(x)
    B, L = x.shape[0], x.shape[-1]
    kernel = model.kernel
    base = kernel.base
    S = model.num_support_vectors
    coefs = model.coefficients
    bx, bx_rc = base.pack_both(x, lengths)
    old, new, diag_ref, mut_diag = _mutants(base, x, bx, bx_rc)
    dev = (lambda a: a) if xp is np else xp.asarray
    ref_raw = model._sv_raw(bx)  # [B, S]
    if base.normalize:
        diag_sv = model._sv_diag()
        ref_k = ref_raw / xp.clip(
            xp.sqrt(diag_ref[:, None] * diag_sv[None, :]), 1e-10, None
        )
    else:
        ref_k = ref_raw
    ref_score = (kernel.finish(ref_k) * coefs).sum(axis=1)  # [B]
    l = base.l
    slot_wt = _slot_weights(base, L, lengths)
    # Weighted windows go in one per row (a lone window weighs window_weights(1)),
    # then sum with their positions' weights
    per_row = 1 if slot_wt is None else l
    # Positions per block: [5, P, B, S] kernel values (per window when
    # weighted) within _MAX_SCORE_BYTES
    P = max(1, model._MAX_SCORE_BYTES // (5 * B * S * 8 * per_row))
    scores = []
    for p0 in range(0, L, P):
        p1 = min(p0 + P, L)
        n = p1 - p0
        if slot_wt is None:
            old_pw = model._sv_raw(dev(old[p0:p1].reshape(n * B, l))).reshape(n, B, S)
            new_pw = model._sv_raw(dev(new[:, p0:p1].reshape(4 * n * B, l))).reshape(
                4, n, B, S
            )
        else:
            wt = slot_wt[p0:p1] / float(base.window_weights(1)[0])  # [n, 1 or B, l]
            wt = dev(wt.astype(np.float32 if is_mlx(x) else np.float64))
            old_pw = (
                model._sv_raw(dev(old[p0:p1].reshape(n * B * l, 1))).reshape(n, B, l, S)
                * wt[..., None]
            ).sum(axis=2)
            new_pw = (
                model._sv_raw(dev(new[:, p0:p1].reshape(4 * n * B * l, 1))).reshape(
                    4, n, B, l, S
                )
                * wt[None, ..., None]
            ).sum(axis=3)
        k_new = ref_raw + (new_pw - old_pw[None])  # [4, n, B, S]
        if base.normalize:
            k_new = k_new / xp.clip(
                xp.sqrt(mut_diag[:, p0:p1, :, None] * diag_sv), 1e-10, None
            )
        scores.append((kernel.finish(k_new) * coefs).sum(axis=3))  # [4, n, B]
    scores = scores[0] if len(scores) == 1 else xp.concatenate(scores, axis=1)
    return (scores - ref_score).transpose(2, 0, 1)


def _mutants(base, x, bx, bx_rc):
    """Packed windows covering each position before and after each substitution,
    and the self-kernels of the reference and of every mutant.

    Returns old [L, B, l], new [4, L, B, l] (uint32, on CPU), K_raw(x, x) [B]
    and K_raw(mutant, mutant) [4, L, B] on x's device (both None without
    normalization).
    """
    L = x.shape[-1]
    l = base.l
    W = L - l + 1
    old, new = _packed_mutations(to_cpu(bx), L, W, l)
    if not base.normalize:
        return old, new, None, None
    diag = base.raw_diag_packed(bx, bx_rc)
    return old, new, diag, base.raw_diag_mutants(bx, bx_rc, new, None, diag, L=L)


def _slot_weights(base, L, lengths=None):
    """[L, R, l] float64 window weights of the windows covering each position,
    as _packed_mutations lays them out (0 for padding), R = 1 when every
    sequence is L long, else one per sequence (from its own length); None
    without window weights."""
    l = base.l
    if base.window_weights(L - l + 1) is None:
        return None
    lengths = np.array([L]) if lengths is None else np.asarray(lengths)
    out = np.zeros((L, len(lengths), l))
    for n in np.unique(lengths):
        W = int(n) - l + 1
        if W < 1:
            continue
        wx = base.window_weights(W)
        rows = lengths == n
        for p in range(int(n)):
            a_s, a_e = max(0, p - l + 1), min(p + 1, W)
            out[p, rows, : a_e - a_s] = wx[a_s:a_e]
    return out


@njit(parallel=True, cache=True)
def _packed_mutations_cpu(bx, L, W, l):
    B = bx.shape[0]
    old = np.full((L, B, l), PAD_WINDOW, dtype=np.uint32)
    new = np.full((4, L, B, l), PAD_WINDOW, dtype=np.uint32)
    for item in prange(L * B):
        p = item // B
        b = item - p * B
        a_s = p - l + 1
        if a_s < 0:
            a_s = 0
        a_e = p + 1
        if a_e > W:
            a_e = W
        for i in range(a_s, a_e):
            slot = i - a_s
            u = bx[b, i]
            old[p, b, slot] = u
            if u != PAD_WINDOW:
                sh = np.uint32(2 * (p - i))
                cl = u & ~(np.uint32(3) << sh)
                new[0, p, b, slot] = cl
                new[1, p, b, slot] = cl | (np.uint32(1) << sh)
                new[2, p, b, slot] = cl | (np.uint32(2) << sh)
                new[3, p, b, slot] = cl | (np.uint32(3) << sh)
    return old, new


def _packed_mutations(bx, L, W, l):
    """Packed windows covering each position, before and after each substitution.

    Returns old [L, B, l] and new [4, L, B, l] uint32: row (p, b) holds the
    up-to-l windows of sequence b that contain position p, padded with
    PAD_WINDOW (identical in old and new, so padding cancels in new - old;
    PAD past a shorter sequence's windows stays PAD).
    """
    return _packed_mutations_cpu(np.ascontiguousarray(bx, dtype=np.uint32), L, W, l)
