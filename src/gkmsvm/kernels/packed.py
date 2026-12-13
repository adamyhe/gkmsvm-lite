"""Kernels whose raw value sums a pair weight over packed l-mer windows.

K_raw(x, y) = sum_{i,j} g(x_i, y_j), with x_i, y_j the length-l windows of x
and y packed 2 bits per base into uint32 (position k in bits 2k, 2k+1). Every
device holds packed windows as [B, W] arrays on that device (MLX arrays are
packed on the CPU). Reverse complements enter as a second column block.

Subclasses provide the brute-force pair loop (`_brute`, `_brute_cross_diag`
or their own `raw_diag_packed`) and the mask plan for the masked join (`_join_plan`, kernels/masked.py).

Sequences of different lengths share one array: pack(x, lengths) writes
PAD_WINDOW past each row's last window (RC rows, being reversed, hold their
pads first). Every kernel skips PAD explicitly; a row's windows and, for
-t 4/5, their weights follow from its count of non-PAD windows
(docs/design/variable-length.md).
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numba import njit, prange

from gkmsvm.backend import float_dtype, get_array_module, is_mlx, to_cpu
from gkmsvm.kernels.base import GkmKernel

# Below this many query or column sequences, the masked join's per-call index
# build costs more than it saves (e.g. single SMO columns)
_MASKED_MIN_ROWS = 16

# Window value standing for "no window": past a shorter sequence's last
# window, and in ISM's window sets. It has bits set above every l-mer (l <=
# 15), so the l-mer index never finds it; every kernel skips it explicitly
# (against itself it would score as a full match, and masked to an l-mer's
# bits it equals the all-T l-mer).
PAD_WINDOW = np.uint32(0xFFFFFFFF)
# Longest l: a uint32 packs 16 bases, and at 16 the all-T l-mer is PAD_WINDOW
# (LS-GKM allows l <= 12)
MAX_L = 15


_PAD = PAD_WINDOW


@njit(inline="always")
def _rc_u32(w, l):
    out = np.uint32(0)
    for k in range(l):
        out |= (np.uint32(3) - ((w >> np.uint32(2 * k)) & np.uint32(3))) << np.uint32(
            2 * (l - 1 - k)
        )
    return out


@njit(parallel=True, cache=True)
def _pack_cpu(codes, l, lengths, has_len):
    """[B, W] uint32 packed windows via O(1)/window rolling shift register."""
    B, L = codes.shape
    W = L - l + 1
    out = np.empty((B, W), dtype=np.uint32)
    shift = np.uint32(2 * (l - 1))
    for b in prange(B):
        n = W
        if has_len:
            n = lengths[b] - l + 1
            if n < 0:
                n = 0
            elif n > W:
                n = W
        if n > 0:
            w = np.uint32(0)
            for k in range(l):
                w |= np.uint32(codes[b, k]) << np.uint32(2 * k)
            out[b, 0] = w
            for i in range(1, n):
                w = (w >> np.uint32(2)) | (np.uint32(codes[b, i + l - 1]) << shift)
                out[b, i] = w
        for i in range(n, W):
            out[b, i] = _PAD
    return out


@njit(parallel=True, cache=True)
def _pack_both_cpu(codes, l, lengths, has_len):
    """([B, W] fwd, [B, W] rc) uint32 packed windows in one rolling pass."""
    B, L = codes.shape
    W = L - l + 1
    fwd = np.empty((B, W), dtype=np.uint32)
    rc = np.empty((B, W), dtype=np.uint32)
    shift = np.uint32(2 * (l - 1))
    mask = np.uint32((1 << (2 * l)) - 1)
    for b in prange(B):
        n = W
        if has_len:
            n = lengths[b] - l + 1
            if n < 0:
                n = 0
            elif n > W:
                n = W
        for j in range(W - n):
            rc[b, j] = _PAD
        if n > 0:
            w = np.uint32(0)
            rw = np.uint32(0)
            for k in range(l):
                c = np.uint32(codes[b, k])
                w |= c << np.uint32(2 * k)
                rw |= (np.uint32(3) - c) << np.uint32(2 * (l - 1 - k))
            fwd[b, 0] = w
            rc[b, W - 1] = rw
            for i in range(1, n):
                c = np.uint32(codes[b, i + l - 1])
                w = (w >> np.uint32(2)) | (c << shift)
                rw = ((rw << np.uint32(2)) & mask) | (np.uint32(3) - c)
                fwd[b, i] = w
                rc[b, W - 1 - i] = rw
        for i in range(n, W):
            fwd[b, i] = _PAD
    return fwd, rc


@njit(parallel=True, cache=True)
def _rc_windows_cpu(packed, l):
    """Reverse-complement packed [B, W] uint32 windows in parallel (zero temps)."""
    B, W = packed.shape
    out = np.empty((B, W), dtype=np.uint32)
    for b in prange(B):
        for i in range(W):
            u = packed[b, i]
            out[b, W - 1 - i] = _PAD if u == _PAD else _rc_u32(u, l)
    return out


_PACK_CUDA_SRC = r"""
extern "C" __global__
void pack_windows_cuda(
    const unsigned char* __restrict__ codes,
    unsigned int* __restrict__ fwd,
    unsigned int* __restrict__ rc,
    const long long* __restrict__ lengths,
    const int B,
    const int L,
    const int W,
    const int l,
    const int do_rc,
    const int has_len
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * W;
    if (idx >= total) return;
    int b = (int)(idx / W);
    int i = (int)(idx - (long long)b * W);
    int n = W;
    if (has_len) {
        long long nn = lengths[b] - l + 1;
        n = nn < 0 ? 0 : (nn > W ? W : (int)nn);
    }
    if (i >= n) {
        fwd[idx] = 0xFFFFFFFFu;
        if (do_rc) rc[(long long)b * W + (W - 1 - i)] = 0xFFFFFFFFu;
        return;
    }
    const unsigned char* row = codes + (long long)b * L + i;
    unsigned int w = 0u, rw = 0u;
    for (int k = 0; k < l; k++) {
        unsigned int c = (unsigned int)row[k];
        w |= c << (2 * k);
        if (do_rc) rw |= (3u - c) << (2 * (l - 1 - k));
    }
    fwd[idx] = w;
    if (do_rc) rc[(long long)b * W + (W - 1 - i)] = rw;
}

extern "C" __global__
void rc_windows_cuda(
    const unsigned int* __restrict__ packed,
    unsigned int* __restrict__ out,
    const int B,
    const int W,
    const int l
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * W;
    if (idx >= total) return;
    int b = (int)(idx / W);
    int i = (int)(idx - (long long)b * W);
    unsigned int u = packed[idx];
    unsigned int res = 0xFFFFFFFFu;
    if (u != 0xFFFFFFFFu) {
        res = 0u;
        for (int k = 0; k < l; k++) {
            res |= (3u - ((u >> (2 * k)) & 3u)) << (2 * (l - 1 - k));
        }
    }
    out[(long long)b * W + (W - 1 - i)] = res;
}
"""


@cache
def _pack_cuda_module():
    import cupy as cp

    return cp.RawModule(code=_PACK_CUDA_SRC)


def _pack_cuda(codes, l, lengths_cpu, do_rc):
    import cupy as cp

    codes = cp.ascontiguousarray(codes, dtype=cp.uint8)
    B, L = codes.shape
    W = L - l + 1
    fwd = cp.empty((B, W), dtype=cp.uint32)
    rc = cp.empty((B, W), dtype=cp.uint32) if do_rc else cp.empty(1, dtype=cp.uint32)
    total = B * W
    if total > 0:
        has_len = lengths_cpu is not None
        lengths_d = (
            cp.asarray(lengths_cpu, dtype=cp.int64)
            if has_len
            else cp.empty(1, dtype=cp.int64)
        )
        block = 256
        grid = (total + block - 1) // block
        _pack_cuda_module().get_function("pack_windows_cuda")(
            (grid,),
            (block,),
            (
                codes,
                fwd,
                rc,
                lengths_d,
                np.int32(B),
                np.int32(L),
                np.int32(W),
                np.int32(l),
                np.int32(1 if do_rc else 0),
                np.int32(1 if has_len else 0),
            ),
        )
    return (fwd, rc) if do_rc else fwd


def _rc_windows(packed, l):
    """Packed windows of the reverse complement: window j is window W-1-j with
    its bases complemented (b ^ 3: A<->T, C<->G) and in reverse order. PAD
    stays PAD, so a padded row's RC holds its pads first."""
    dev = device_of(packed)
    if dev == "cpu":
        return _rc_windows_cpu(np.ascontiguousarray(packed, dtype=np.uint32), l)
    if dev == "mlx":
        import mlx.core as mx

        mx.eval(packed)
        return mx.array(
            _rc_windows_cpu(np.ascontiguousarray(np.asarray(packed), dtype=np.uint32), l)
        )
    import cupy as cp

    packed = cp.ascontiguousarray(packed, dtype=cp.uint32)
    B, W = packed.shape
    out = cp.empty((B, W), dtype=cp.uint32)
    total = B * W
    if total > 0:
        block = 256
        grid = (total + block - 1) // block
        _pack_cuda_module().get_function("rc_windows_cuda")(
            (grid,),
            (block,),
            (packed, out, np.int32(B), np.int32(W), np.int32(l)),
        )
    return out


def is_padded(packed) -> bool:
    """Whether any row of packed windows holds PAD_WINDOW."""
    if packed is None:
        return False
    if is_mlx(packed):
        packed = np.asarray(packed)
    return bool((packed == PAD_WINDOW).any())


def window_counts(packed) -> np.ndarray:
    """[R] int64 number of windows (non-PAD) in each row, on CPU (counted on
    packed's device, so only the counts move)."""
    if is_mlx(packed):
        packed = np.asarray(packed)
    n = (packed != PAD_WINDOW).sum(axis=1)
    return np.asarray(to_cpu(n)).astype(np.int64)


def device_of(x) -> str:
    """'cpu', 'cuda' or 'mlx'."""
    if is_mlx(x):
        return "mlx"
    return "cpu" if get_array_module(x) is np else "cuda"


class PackedGkmKernel(GkmKernel):
    """Base for -t 0/1/2 (DirectGkmKernel) and -t 4 (CenterWeightedGkmKernel)."""

    # Use the masked-join kernel when a plan exists. Set False to force the
    # brute-force loop (e.g. as a test oracle).
    use_masked = True

    def __init__(self, l: int, k: int, **kwargs):
        if l > MAX_L:
            raise ValueError(f"l must be <= {MAX_L}, got {l}")
        super().__init__(l, k, **kwargs)

    def _join_plan(self):
        """Mask plan for kernels/masked.py, or None."""

    def _masked_plan(self):
        """_join_plan() for the pairwise kernel, unless use_masked is off."""
        return self._join_plan() if self.use_masked else None

    def window_weights(self, W: int):
        """[W] uint8 weights of a sequence's W windows (forward order; a reverse
        complement's windows carry them reversed), or None when every window
        counts once. Only -t 4/-t 5 weight windows (kernels/weighted.py)."""

    def row_weights(self, packed, rc: bool = False):
        """Window weights of packed rows: [1, W] uint8 when no row is padded,
        else [R, W] (each row's from its own window count, 0 on PAD); None
        when every window counts once. rc: the rows are RC windows (weights
        reversed, as their windows are)."""
        if packed is None:
            return None
        W = packed.shape[1]
        if self.window_weights(W) is None:
            return None
        counts = window_counts(packed)
        if (counts == W).all():
            w = self.window_weights(W)[None]
        else:
            w = np.zeros((len(counts), W), dtype=np.uint8)
            for n in np.unique(counts[counts > 0]):
                w[counts == n, :n] = self.window_weights(int(n))
        return np.ascontiguousarray(w[:, ::-1]) if rc else w

    def _check_length(self, L: int) -> None:
        if L < self.l:
            raise ValueError(
                f"Sequence length {L} is shorter than window length {self.l}"
            )

    def _validate_lengths(self, lengths, B: int, L: int):
        if lengths is None:
            return None
        lengths = np.asarray(to_cpu(lengths), dtype=np.int64)
        if lengths.shape != (B,) or (lengths > L).any() or (lengths < 0).any():
            raise ValueError(f"lengths must be [{B}] values in 0..{L}")
        return lengths if (lengths < L).any() else None

    def pack(self, x, lengths=None):
        """[B, W] uint32 packed windows of x, on x's device.

        x: [B, L] base codes (codec.to_codes), or a [B, 4, L] one-hot (N, all
        zero, packs as A). lengths [B]: each row's sequence length (x is padded
        to its longest); windows past a row's last are PAD_WINDOW, and a row
        shorter than l has none.
        """
        from gkmsvm.codec import to_codes

        B, L = x.shape[0], x.shape[-1]
        self._check_length(L)
        dev = device_of(x)
        lens = self._validate_lengths(lengths, B, L)
        if dev == "cuda":
            return _pack_cuda(to_codes(x), self.l, lens, do_rc=False)
        if dev == "mlx":
            # Packing runs on the host: read x without a copy (unified memory)
            import mlx.core as mx

            mx.eval(x)
            x = np.asarray(x)
        codes = np.ascontiguousarray(to_codes(x), dtype=np.uint8)
        lens_arr = np.empty(0, dtype=np.int64) if lens is None else lens
        packed = _pack_cpu(codes, self.l, lens_arr, lens is not None)
        if dev == "mlx":
            import mlx.core as mx

            return mx.array(packed)
        return packed

    def pack_both(self, x, lengths=None):
        """(packed x, packed reverse complement of x or None); lengths as in pack.

        The RC windows come from the packed forward ones, so N packs as A on
        the forward strand and T on the reverse one, as in lsgkm (which reads
        N as A before taking the reverse complement). Packing the one-hot RC
        would give A on both strands, and an RC block that isn't the reverse
        complement of the forward one.
        """
        if not self.include_rc:
            return self.pack(x, lengths), None
        from gkmsvm.codec import to_codes

        B, L = x.shape[0], x.shape[-1]
        self._check_length(L)
        dev = device_of(x)
        lens = self._validate_lengths(lengths, B, L)
        if dev == "cuda":
            return _pack_cuda(to_codes(x), self.l, lens, do_rc=True)
        if dev == "mlx":
            import mlx.core as mx

            mx.eval(x)
            x = np.asarray(x)
        codes = np.ascontiguousarray(to_codes(x), dtype=np.uint8)
        lens_arr = np.empty(0, dtype=np.int64) if lens is None else lens
        fwd, rc = _pack_both_cpu(codes, self.l, lens_arr, lens is not None)
        if dev == "mlx":
            import mlx.core as mx

            return mx.array(fwd), mx.array(rc)
        return fwd, rc

    # -- raw kernel from packed windows ------------------------------------

    def raw_packed(self, bx, by, by_rc=None, *, diag_offset=None):
        """K_raw [B, S] between packed rows bx [B, Wx] and columns by [S, Wy].

        by_rc: the columns' reverse complements, added in the same call (one
            masked-join index serves both blocks). When the columns hold more
            windows than the rows, the masked join instead indexes only the
            forward columns and probes with both strands of the rows, since
            K(x, rc(y)) = K(rc(x), y): the index build, which dominates
            scoring against many SVs, halves.
        diag_offset: rows are sequences 0..B-1 and columns sequences
            diag_offset.. of one set (a self-Gram column panel); entries below
            the diagonal may be left 0 (CPU masked join only).

        Rows and columns are whole sequences' windows, in order, PAD past the
        end of shorter ones: window weights (row_weights) follow their
        positions.

        CPU and CUDA return float64; MLX returns float32 on the device.
        """
        dev = device_of(bx)
        plan = self._masked_plan()
        small = min(bx.shape[0], by.shape[0]) < _MASKED_MIN_ROWS
        wx, wy = self.row_weights(bx), self.row_weights(by)
        wy_rc = self.row_weights(by_rc, rc=True)
        if plan is not None and not small:
            if by_rc is not None and by.size > bx.size:
                bx, wx = _with_rc_rows(bx, wx, self.l)
                by_rc = wy_rc = None
            return _masked(bx, by, plan, by_rc, diag_offset, dev, wx, wy, wy_rc)
        if wx is None:
            raw = self._brute(bx, by, dev)
            if by_rc is not None:
                raw = raw + self._brute(bx, by_rc, dev)
            return raw
        raw = self._brute(bx, by, dev, wx, wy)
        if by_rc is not None:
            raw = raw + self._brute(bx, by_rc, dev, wx, wy_rc)
        return raw

    def _brute(self, bx, by, dev):
        """Brute-force pair loop: [B, S] over all window pairs."""
        raise NotImplementedError

    def raw_diag_packed(self, bx, bx_rc=None):
        """K_raw(x, x) [B]: each row's windows against themselves (and its RC)."""
        return self._brute_cross_diag(
            bx, bx if bx_rc is None else _concat_windows(bx, bx_rc), device_of(bx)
        )

    def _brute_cross_diag(self, bx, by, dev):
        """[B]: sum of g over row b of bx against row b of by."""
        raise NotImplementedError

    def raw_diag_mutants(self, bx, bx_rc, new, new_rc, diag):
        """K_raw(mutant, mutant) [4, L, B] for every single-base substitution of bx.

        new [4, L, B, l] (CPU): the forward windows covering position p after
        substituting base v, padded with PAD_WINDOW (ism._packed_mutations).
        new_rc: the same for the RC windows covering L-1-p, indexed by the
        forward base v (None without RC). diag: K_raw(x, x) [B] of the
        reference. The result is on bx's device.
        """
        raise NotImplementedError

    # -- GkmKernel interface --------------------------------------------------

    def _raw_pairwise(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        by, by_rc = self.pack_both(y)
        return self.raw_packed(self.pack(x), by, by_rc).astype(float_dtype(x))

    def _raw_diagonal(
        self, x: np.ndarray, *, chunk_size: int | None = None
    ) -> np.ndarray:
        xp = get_array_module(x)
        B = x.shape[0]
        if chunk_size is not None and chunk_size < B:
            return xp.concatenate(
                [
                    self._raw_diagonal(x[s : s + chunk_size])
                    for s in range(0, B, chunk_size)
                ]
            )
        return self.raw_diag_packed(*self.pack_both(x)).astype(float_dtype(x))


def _masked(bx, by, plan, by_rc, diag_offset, dev, wx=None, wy=None, wy_rc=None):
    """wx, wy, wy_rc: row_weights of the rows, columns and RC columns."""
    if dev == "cpu":
        from gkmsvm.kernels.masked import masked_pairwise

        return masked_pairwise(
            bx, by, plan, by_rc, diag_offset=diag_offset, wx=wx, wy=wy, wy_rc=wy_rc
        )
    if dev == "cuda":
        from gkmsvm.kernels.masked_cuda import masked_pairwise_gpu

        return masked_pairwise_gpu(bx, by, plan, by_rc, wx=wx, wy=wy, wy_rc=wy_rc)
    import mlx.core as mx

    from gkmsvm.kernels.masked_metal import masked_pairwise_mlx

    # Exact integer counts combined in float64; Metal holds float32
    out = masked_pairwise_mlx(bx, by, plan, by_rc, wx=wx, wy=wy, wy_rc=wy_rc)
    return mx.array(out.astype(np.float32))


def _with_rc_rows(bx, wx, l):
    """Rows holding their RC windows and then their own ([B, 2W]), and the
    windows' weights (wx: row_weights of bx, or None; an RC window carries
    its forward window's weight).

    The masked join on CPU visits one run of non-PAD windows per row, so
    padded rows move their non-PAD windows to the front (their order doesn't
    change the sum). MLX rows come back as NumPy, which masked_pairwise_mlx
    takes.
    """
    if is_mlx(bx):
        bx = np.asarray(bx)
    xp = get_array_module(bx)
    both = _concat_windows(_rc_windows(bx, l), bx)
    w = None if wx is None else np.concatenate([wx[:, ::-1], wx], axis=1)
    if is_padded(both):
        order = xp.argsort(both == PAD_WINDOW, axis=1)
        both = xp.ascontiguousarray(xp.take_along_axis(both, order, axis=1))
        if w is not None:
            w = np.broadcast_to(w, both.shape)
            w = np.take_along_axis(w, to_cpu(order), axis=1)
    if w is not None:
        w = np.ascontiguousarray(w)
    return both, w


def _concat_windows(a, b):
    """Concatenate packed window arrays along the window axis."""
    return get_array_module(a).concatenate([a, b], axis=1)
