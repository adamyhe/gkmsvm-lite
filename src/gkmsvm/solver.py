"""Column-cached SMO solver for gkm-SVM training (C-SVC and epsilon-SVR)."""

from __future__ import annotations

import functools

import numpy as np

from gkmsvm.backend import float_dtype, get_array_module, is_mlx, to_cpu
from gkmsvm.kernels.base import GkmKernel


class KernelColumnCache:
    """Normalized kernel columns K(i, :) for the C SMO solver.

    Packs all training sequences once (through the base kernel for -t 3/-t 5)
    and computes columns on request. The solver keeps the columns in its own
    cache. When the l-mer index applies (kernels/lmer_index.py), it indexes
    all training sequences once, so one column costs one query row; else
    columns go through raw_packed, which needs batches to amortize the
    masked join. lengths: each sequence's length when they differ (X padded).
    """

    def __init__(self, kernel: GkmKernel, X: np.ndarray, lengths=None):
        self._kernel = kernel
        self._xp = get_array_module(X)
        self._N = X.shape[0]
        self._mlx = is_mlx(X)
        base = kernel.base
        self._packed, self._packed_rc = base.pack_both(X, lengths)
        diag = base.raw_diag_packed(self._packed, self._packed_rc).astype(
            float_dtype(X)
        )
        from gkmsvm.kernels import lmer_index

        self._index = (
            lmer_index.LmerIndex(base, self._packed, self._packed_rc)
            if lmer_index.applies(base)
            else None
        )
        self._diag = to_cpu(diag).astype(np.float64)
        self._inv_sqrt_diag = 1.0 / np.sqrt(np.clip(self._diag, 1e-20, None))
        # The diagonal where the columns are normalized (CuPy: on the GPU)
        self._inv_sqrt_diag_xp = (
            self._inv_sqrt_diag
            if self._xp is np or self._mlx
            else self._xp.asarray(self._inv_sqrt_diag)
        )

    def _compute_columns_matrix(self, indices, *, host_f32: bool = False):
        """Normalized [B, N] matrix of columns K(i, :) for `indices` (row b is
        column indices[b]). When host_f32=True, returns a contiguous float32
        NumPy array in a single D2H transfer (for the C SMO float32 cache)."""
        xp = self._xp
        kernel = self._kernel
        base = kernel.base
        idx = np.asarray(indices, dtype=np.int64)
        if self._mlx:
            import mlx.core as mx

            sel = mx.array(idx.astype(np.int32))
        else:
            sel = xp.asarray(idx)
        if self._index is not None:
            raw = self._index.pairwise(self._packed[sel])  # [B, N], K symmetric
            transposed = False
        else:
            rc = None if self._packed_rc is None else self._packed_rc[sel]
            raw = base.raw_packed(self._packed, self._packed[sel], rc)  # [N, B]
            transposed = True
        if self._mlx:
            raw = to_cpu(raw)
            xp = np
            sel_d = idx
        else:
            sel_d = sel
        raw = raw.astype(np.float64, copy=False)
        if base.normalize:
            inv_d = self._inv_sqrt_diag if xp is np else self._inv_sqrt_diag_xp
            if transposed:
                raw *= inv_d[:, None]
                raw *= inv_d[sel_d][None, :]
            else:
                raw *= inv_d[sel_d][:, None]
                raw *= inv_d[None, :]
        if kernel is not base:
            if hasattr(kernel, "gamma") and not is_mlx(raw):
                raw -= 1.0
                raw *= kernel.gamma
                xp.exp(raw, out=raw)
            else:
                raw = kernel.finish(raw)
        if transposed:
            raw = raw.T
        if host_f32:
            if xp is not np:
                raw = xp.ascontiguousarray(raw, dtype=xp.float32)
                return np.ascontiguousarray(to_cpu(raw), dtype=np.float32)
            return np.ascontiguousarray(raw, dtype=np.float32)
        return raw

    def compute_columns(self, indices) -> dict:
        """Normalized columns {i: K(i, :)} for `indices`, in one kernel call (uncached).

        Uses symmetry, K(i, :) = K(:, i): all training sequences against the
        batch and its reverse complements, so a masked-join kernel indexes
        only the small batch side.
        """
        indices = [int(i) for i in indices]
        if not indices:
            return {}
        mat = self._compute_columns_matrix(indices, host_f32=False)
        xp = get_array_module(mat)
        return {i: xp.ascontiguousarray(mat[b]) for b, i in enumerate(indices)}


def smo_solve(
    kernel: GkmKernel,
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 10_000_000,
    cache_size: int | None = None,
    verbose: bool = False,
    lengths=None,
    pos_weight: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Column-cached SMO solver for C-SVM.

    Uses a C implementation of LIBSVM-style serial WSS3 SMO (Fan et al.
    2005) with shrinking.  Kernel columns are computed by
    KernelColumnCache using the fastest available backend (Numba CPU,
    CuPy GPU, or MLX).  Needs the ``_csmo`` C extension and a normalized
    kernel (the solver assumes K(i, i) = 1).

    Args:
        kernel: GkmKernel instance.
        X: [N, 4, L] one-hot encoded training sequences.
        y: [N] labels, +1 or -1.
        C: Regularization parameter.
        tol: KKT violation tolerance for convergence.
        max_iter: Maximum SMO iterations.
        cache_size: Number of kernel columns to cache; None sizes it from
            available RAM (all N columns when they fit in a quarter of it).
        verbose: Print progress.
        lengths: [N] sequence lengths when they differ (X padded to the longest).
        pos_weight: Positives' C is pos_weight * C (LS-GKM ``-w``).

    Returns:
        coefficients: [N] signed dual coefficients (alpha_i * y_i).
        bias: Decision boundary offset (score = K*coef + bias).
    """
    _check_solver(kernel)
    if cache_size is None:
        cache_size = auto_cache_columns(X.shape[0])
    y = np.asarray(to_cpu(y), dtype=np.float64)
    return _smo_csolver(
        kernel,
        X,
        y,
        -np.ones_like(y),
        (C * pos_weight, C),
        tol,
        max_iter,
        cache_size,
        verbose,
        lengths,
    )


def smo_svr_solve(
    kernel: GkmKernel,
    X: np.ndarray,
    z: np.ndarray,
    C: float = 1.0,
    epsilon: float = 0.1,
    tol: float = 1e-3,
    max_iter: int = 10_000_000,
    cache_size: int | None = None,
    verbose: bool = False,
    lengths=None,
) -> tuple[np.ndarray, float]:
    """Column-cached SMO solver for epsilon-SVR, LIBSVM's formulation
    (as lsgkm-svr): 2N dual variables, alpha_i with sign +1 and linear term
    epsilon - z_i, alpha*_i with sign -1 and epsilon + z_i, both over
    sequence i's kernel column, so the cache holds N columns as for C-SVC.

    Args:
        kernel, X, tol, max_iter, cache_size, verbose, lengths: as smo_solve.
        z: [N] regression targets.
        C: Regularization parameter.
        epsilon: Epsilon-tube width.

    Returns:
        coefficients: [N] alpha_i - alpha*_i.
        bias: Offset (prediction = K*coef + bias).
    """
    _check_solver(kernel)
    N = X.shape[0]
    if cache_size is None:
        cache_size = auto_cache_columns(N)
    z = np.asarray(to_cpu(z), dtype=np.float64)
    signs = np.r_[np.ones(N), -np.ones(N)]
    p = np.r_[epsilon - z, epsilon + z]
    coefs, bias = _smo_csolver(
        kernel, X, signs, p, (C, C), tol, max_iter, cache_size, verbose, lengths
    )
    return coefs[:N] + coefs[N:], bias


def _check_solver(kernel):
    if not kernel.normalize:
        raise ValueError("smo_solve needs a normalized kernel")
    if _get_csmo() is None:
        raise RuntimeError(
            "The C SMO extension (gkmsvm._csmo) is not built; reinstall with a C "
            "compiler, or train with solver='libsvm'"
        )


# ---------------------------------------------------------------------------
# C solver with kernel column callback (LIBSVM-style architecture)
# ---------------------------------------------------------------------------


@functools.cache
def _get_csmo():
    """The compiled C SMO solver (loaded once), or None if unavailable."""
    import ctypes

    try:
        import gkmsvm._csmo as _csmo_mod

        return ctypes.CDLL(_csmo_mod.__file__)
    except (ImportError, OSError):
        return None


import ctypes as _ct

_COLUMN_CB = _ct.CFUNCTYPE(
    None, _ct.c_int, _ct.c_int, _ct.POINTER(_ct.c_double), _ct.c_void_p
)


# Most columns computed per kernel-cache miss in the C solver: the requested
# one plus the likeliest next working-set members, which go into free cache
# slots (or slots of unrequested prefetches), never over columns the solver
# asked for. Batches let the masked-join kernel amortize its index. 0 or 1
# disables prefetching.
_SMO_PREFETCH = 256
# Fraction of available RAM for the C solver's column cache when cache_size
# is None
_SMO_CACHE_RAM_FRACTION = 0.25


def auto_cache_columns(N: int) -> int:
    """Column-cache size from available RAM: all N columns if they fit.
    _csmo stores cached columns in float32 (4 bytes per entry, as LIBSVM)."""
    from gkmsvm.train import _available_memory

    cols = int(_available_memory(np) * _SMO_CACHE_RAM_FRACTION // (4 * max(N, 1)))
    return max(min(256, N), min(N, cols))


def _prefetch_candidates(state, y, C, k, fresh):
    """Up to k sequence indices whose columns WSS3 is likely to need next,
    among `fresh` ones ([N]); y, C: each dual variable's sign and upper bound
    ([n]; variable t uses sequence t mod N's column, n = 2N for SVR).

    Working-set pairs come from the ends of -y*G: the largest values in
    I_up and the smallest in I_low. Take half from each. `fresh` excludes
    columns already cached or staged (the likeliest ones usually are).
    """
    n, N = y.shape[0], fresh.shape[0]
    alpha, G = state[:n], state[n : 2 * n]
    score = -y * G
    fresh = np.tile(fresh, n // N)
    up = fresh & (((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0)))
    low = fresh & (((y > 0) & (alpha > 0)) | ((y < 0) & (alpha < C)))
    half = max(1, k // 2)
    out = []
    for mask, sign in ((up, -1.0), (low, 1.0)):
        cand = np.flatnonzero(mask)
        if cand.size == 0:
            continue
        vals = sign * score[cand]
        take = min(half, cand.size)
        top = cand[np.argpartition(vals, take - 1)[:take]]
        out.extend(int(t) % N for t in top)
    return list(dict.fromkeys(out))[:k]


def _smo_csolver(kernel, X, y, p, C, tol, max_iter, cache_size, verbose, lengths=None):
    """WSS3 SMO using the C solver with kernel column callback, over n dual
    variables with signs y and linear term p ([n] host arrays; variable t
    uses sequence t mod N's column, see csmo_solve); C: (C of the +1
    variables, C of the -1 ones). Returns ([n] y_t alpha_t, bias).

    The C solver handles the optimization loop (WSS3, shrinking, gradient
    updates) while kernel columns are computed by our KernelColumnCache
    (Numba CPU, CuPy or Metal).
    """
    lib = _get_csmo()
    N = X.shape[0]

    # Columns live in the C solver's cache; this object only computes them
    cache = KernelColumnCache(kernel, X, lengths)

    y_np = np.ascontiguousarray(y, dtype=np.float64)
    p_np = np.ascontiguousarray(p, dtype=np.float64)
    n = y_np.shape[0]

    C_pos, C_neg = C
    C_of = np.where(y_np > 0, C_pos, C_neg)
    # Written by the C solver: alpha in state[:n], gradient in state[n:2n],
    # 1.0 in state[2n:] for columns in its cache
    state = np.zeros(2 * n + N, dtype=np.float64)
    in_cache = state[2 * n :]
    max_batch = max(1, _SMO_PREFETCH)
    # With the l-mer index a column costs one query row, so prefetch only
    # fills empty slots: replacing unrequested prefetches would just churn
    free_only = cache._index is not None
    lib.csmo_cache_room.restype = _ct.c_int
    lib.csmo_cache_room.argtypes = [_ct.c_void_p]
    has_free_fn = hasattr(lib, "csmo_cache_free_slots")
    if has_free_fn:
        lib.csmo_cache_free_slots.restype = _ct.c_int
        lib.csmo_cache_free_slots.argtypes = [_ct.c_void_p]
    has_f32_fn = hasattr(lib, "csmo_cache_insert_f32")
    if has_f32_fn:
        lib.csmo_cache_insert_f32.restype = _ct.c_int
        lib.csmo_cache_insert_f32.argtypes = [_ct.c_void_p, _ct.c_int, _ct.c_void_p]
    lib.csmo_cache_insert.restype = _ct.c_int
    lib.csmo_cache_insert.argtypes = [_ct.c_void_p, _ct.c_int, _ct.c_void_p]
    capacity = min(cache_size, N)
    # ctypes swallows exceptions raised in the callback and the solver would
    # carry on with an unwritten column, so record them and raise afterwards
    errors: list[BaseException] = []
    stats = {"batches": 0, "prefetched": 0}

    def _columns_batch(idx, c_cache):
        """(indices, [B, N] float32 host array) for idx plus prefetched columns."""
        extra = []
        if max_batch > 1:
            if free_only:
                room = (
                    lib.csmo_cache_free_slots(c_cache)
                    if has_free_fn
                    else min(
                        lib.csmo_cache_room(c_cache),
                        capacity - 1 - int(in_cache.sum()),
                    )
                )
            else:
                room = lib.csmo_cache_room(c_cache)
            if room > 0:
                fresh = in_cache == 0
                fresh[idx] = False
                extra = _prefetch_candidates(
                    state, y_np, C_of, min(max_batch - 1, room), fresh
                )
        batch_idx = [idx, *extra]
        try:
            return batch_idx, cache._compute_columns_matrix(batch_idx, host_f32=True)
        except Exception as exc:  # noqa: BLE001 - fall back to one column
            if not extra:
                raise
            import warnings

            warnings.warn(
                f"SMO column prefetch failed ({exc!r}); computing columns singly",
                RuntimeWarning,
                stacklevel=2,
            )
            return [idx], cache._compute_columns_matrix([idx], host_f32=True)

    def _column_callback(idx, n, out_ptr, c_cache):
        try:
            batch_idx, mat = _columns_batch(idx, c_cache)
            col = np.ascontiguousarray(mat[0], dtype=np.float64)
            if len(batch_idx) > 1:
                stats["batches"] += 1
                if has_f32_fn:
                    for b in range(1, len(batch_idx)):
                        stats["prefetched"] += lib.csmo_cache_insert_f32(
                            c_cache, batch_idx[b], mat[b].ctypes.data
                        )
                else:
                    for b in range(1, len(batch_idx)):
                        cj = np.ascontiguousarray(mat[b], dtype=np.float64)
                        stats["prefetched"] += lib.csmo_cache_insert(
                            c_cache, batch_idx[b], cj.ctypes.data
                        )
        except BaseException as exc:  # noqa: BLE001 - re-raised after the solver returns
            errors.append(exc)
            col = np.full(n, np.nan)
        _ct.memmove(out_ptr, col.ctypes.data, n * 8)

    cb = _COLUMN_CB(_column_callback)

    alpha_out = np.zeros(n, dtype=np.float64)
    rho_out = np.zeros(1, dtype=np.float64)

    lib.csmo_solve.restype = _ct.c_int
    lib.csmo_solve.argtypes = [
        _ct.c_int,
        _ct.c_int,
        _ct.POINTER(_ct.c_double),
        _ct.POINTER(_ct.c_double),
        _ct.c_double,
        _ct.c_double,
        _ct.c_double,
        _ct.c_int,
        _ct.c_int,
        _COLUMN_CB,
        _ct.POINTER(_ct.c_double),
        _ct.POINTER(_ct.c_double),
        _ct.c_int,
        _ct.c_void_p,
    ]

    lib.csmo_solve(
        n,
        N,
        y_np.ctypes.data_as(_ct.POINTER(_ct.c_double)),
        p_np.ctypes.data_as(_ct.POINTER(_ct.c_double)),
        C_pos,
        C_neg,
        tol,
        max_iter,
        min(cache_size, N),
        cb,
        alpha_out.ctypes.data_as(_ct.POINTER(_ct.c_double)),
        rho_out.ctypes.data_as(_ct.POINTER(_ct.c_double)),
        int(verbose),
        state.ctypes.data_as(_ct.c_void_p),
    )
    if errors:
        raise RuntimeError("SMO kernel column computation failed") from errors[0]
    if verbose:
        print(
            f"  Column cache {cache_size} columns; {stats['prefetched']} columns "
            f"prefetched in {stats['batches']} batches"
        )

    return alpha_out, float(rho_out[0])
