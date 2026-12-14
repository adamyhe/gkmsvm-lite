"""DeltaSVM: linear scoring model over gapped k-mer weights.

A deltaSVM model assigns a precomputed weight to each k-mer of length k.
Scoring sums the weights of all gapped k-mers (C(l,k) per window, W
windows per sequence). This is a LINEAR approximation of the full kernel
SVM — score(ALT) - score(REF) from deltaSVM is NOT identical to the same
difference computed via full kernel evaluation.
"""

from __future__ import annotations

from functools import cache
from itertools import combinations

import numpy as np
from numba import njit, prange

from gkmsvm.backend import DeviceModel, float_dtype, get_array_module, get_strides, to_cpu
from gkmsvm.inputs import _progress, as_batch


@njit(parallel=True, cache=True)
def _sym_weights_cpu(weights, k):
    """w_sym[idx] = w[idx] + w[rc(idx)] for big-endian k-mer index idx in 0..4^k-1."""
    n = weights.shape[0]
    out = np.empty(n, dtype=np.float64)
    for idx in prange(n):
        rc = np.int64(0)
        for j in range(k):
            rc = (rc << np.int64(2)) | (
                np.int64(3) - ((np.int64(idx) >> np.int64(2 * j)) & np.int64(3))
            )
        out[idx] = weights[idx] + weights[rc]
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _score_contiguous_cpu(x, weights, k, lengths, has_len):
    """O(1)/window rolling 2-bit shift lookup for contiguous k == l DeltaSVM."""
    B, L = x.shape
    scores = np.zeros(B, dtype=np.float64)
    mask = (1 << (2 * k)) - 1
    for b in prange(B):
        Lb = int(lengths[b]) if has_len else L
        W = Lb - k + 1
        if W < 1:
            continue
        idx = 0
        for j in range(k):
            idx = (idx << 2) | int(x[b, j])
        s = weights[idx]
        for p in range(k, Lb):
            idx = ((idx << 2) & mask) | int(x[b, p])
            s += weights[idx]
        scores[b] = s
    return scores


@njit(parallel=True, fastmath=True, cache=True)
def _score_strand_numba(x, combos, powers, weights, l, lengths, has_len):
    """Gapped k-mer weight lookup over [B, L] base codes. No intermediate arrays."""
    B = x.shape[0]
    L = x.shape[-1]
    n_combos = combos.shape[0]
    k = combos.shape[1]
    scores = np.zeros(B, dtype=np.float64)
    for b in prange(B):
        Lb = int(lengths[b]) if has_len else L
        W = Lb - l + 1
        if W < 1:
            continue
        s = 0.0
        for w in range(W):
            for c in range(n_combos):
                idx = 0
                for j in range(k):
                    idx += np.int64(x[b, w + combos[c, j]]) * powers[j]
                s += weights[idx]
        scores[b] = s
    return scores


@njit(parallel=True, fastmath=True, cache=True)
def _score_variants_diff_cpu(ref, alt, weights, combos, powers, l, k):
    """Diff-window score(alt) - score(ref) for equal-length [B, L] base codes."""
    B, L = ref.shape
    W = L - l + 1
    scores = np.zeros(B, dtype=np.float64)
    if W < 1:
        return scores
    contiguous = k == l
    mask = (1 << (2 * k)) - 1
    n_combos = combos.shape[0]
    for b in prange(B):
        p_min = L
        p_max = -1
        for p in range(L):
            if ref[b, p] != alt[b, p]:
                if p < p_min:
                    p_min = p
                p_max = p
        if p_max < 0:
            continue
        w0 = p_min - l + 1
        if w0 < 0:
            w0 = 0
        w1 = p_max + 1
        if w1 > W:
            w1 = W
        s = 0.0
        if contiguous:
            ir = 0
            ia = 0
            for j in range(k):
                ir = (ir << 2) | int(ref[b, w0 + j])
                ia = (ia << 2) | int(alt[b, w0 + j])
            if ir != ia:
                s += weights[ia] - weights[ir]
            for w in range(w0 + 1, w1):
                ir = ((ir << 2) & mask) | int(ref[b, w + k - 1])
                ia = ((ia << 2) & mask) | int(alt[b, w + k - 1])
                if ir != ia:
                    s += weights[ia] - weights[ir]
        else:
            for w in range(w0, w1):
                diff = False
                for j in range(l):
                    if ref[b, w + j] != alt[b, w + j]:
                        diff = True
                        break
                if not diff:
                    continue
                for c in range(n_combos):
                    ir = 0
                    ia = 0
                    for j in range(k):
                        off = w + combos[c, j]
                        pw = powers[j]
                        ir += np.int64(ref[b, off]) * pw
                        ia += np.int64(alt[b, off]) * pw
                    if ir != ia:
                        s += weights[ia] - weights[ir]
        scores[b] = s
    return scores


_DELTASVM_CUDA = r"""
extern "C" __global__ void deltasvm_contig_cuda(
    const unsigned char* __restrict__ x, const double* __restrict__ weights,
    double* __restrict__ out, int B, int L, int k)
{
    __shared__ double red[8];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x, nt = blockDim.x;
    int W = L - k + 1;
    const unsigned char* row = x + (long long)b * L;
    double acc = 0.0;
    for (int w = tid; w < W; w += nt) {
        int idx = 0;
        for (int j = 0; j < k; j++) idx = (idx << 2) | (int)row[w + j];
        acc += weights[idx];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int q = 0; q < (nt >> 5); q++) tot += red[q];
        out[b] = tot;
    }
}

extern "C" __global__ void deltasvm_vdelta_contig_cuda(
    const unsigned char* __restrict__ ref, const unsigned char* __restrict__ alt,
    const double* __restrict__ weights, double* __restrict__ out, int B, int L, int k)
{
    __shared__ double red[8];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x, nt = blockDim.x;
    int W = L - k + 1;
    const unsigned char* rrow = ref + (long long)b * L;
    const unsigned char* arow = alt + (long long)b * L;
    double acc = 0.0;
    for (int w = tid; w < W; w += nt) {
        int ir = 0, ia = 0;
        for (int j = 0; j < k; j++) {
            ir = (ir << 2) | (int)rrow[w + j];
            ia = (ia << 2) | (int)arow[w + j];
        }
        if (ir != ia) acc += weights[ia] - weights[ir];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int q = 0; q < (nt >> 5); q++) tot += red[q];
        out[b] = tot;
    }
}

extern "C" __global__ void deltasvm_gapped_cuda(
    const unsigned char* __restrict__ x,
    const int* __restrict__ combos,
    const double* __restrict__ weights,
    double* __restrict__ out, int B, int L, int l, int k, int n_combos)
{
    __shared__ double red[8];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x, nt = blockDim.x;
    int W = L - l + 1;
    long long total = (long long)W * n_combos;
    const unsigned char* row = x + (long long)b * L;
    double acc = 0.0;
    for (long long idx = tid; idx < total; idx += nt) {
        int w = (int)(idx / n_combos);
        int c = (int)(idx - (long long)w * n_combos);
        const int* comb = combos + c * k;
        int kmer = 0;
        for (int j = 0; j < k; j++) kmer = (kmer << 2) | (int)row[w + comb[j]];
        acc += weights[kmer];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int q = 0; q < (nt >> 5); q++) tot += red[q];
        out[b] = tot;
    }
}
"""


@cache
def _deltasvm_cuda_mod():
    import cupy as cp

    return cp.RawModule(code=_DELTASVM_CUDA)


_BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}


def _kmer_to_index(kmer: str) -> int:
    idx = 0
    for base in kmer:
        idx = idx * 4 + _BASE_MAP[base]
    return idx


def _index_to_kmer(idx: int, k: int) -> str:
    bases = "ACGT"
    chars = []
    for _ in range(k):
        chars.append(bases[idx % 4])
        idx //= 4
    return "".join(reversed(chars))


class DeltaSVM(DeviceModel):
    """Linear gapped k-mer scoring model.

    Stores a weight table of size 4^k and scores sequences by summing
    weights of all gapped k-mers found in sliding windows of length l.

    Score = Σ_{windows} Σ_{C(l,k) combos} weight[kmer_index]
    """

    _DEVICE_ARRAYS = ("weights",)
    _FLOAT_ARRAYS = ("weights",)

    def __init__(
        self,
        weights: np.ndarray,
        l: int,
        k: int,
        *,
        include_rc: bool = True,
        bias: float = 0.0,
        device: str = "cpu",
    ):
        expected = 4**k
        if weights.shape != (expected,):
            raise ValueError(f"weights must be [{expected}], got {list(weights.shape)}")
        if k > l:
            raise ValueError(f"k ({k}) must be <= l ({l})")

        self.weights = weights.astype(float_dtype(weights))  # float32 on MLX
        self.bias = bias
        self.l = l
        self.k = k
        self.include_rc = include_rc

        self._combos = np.array(list(combinations(range(l), k)), dtype=np.int64)
        self._powers = 4 ** np.arange(k - 1, -1, -1, dtype=np.int64)
        self._sym_cache: tuple | None = None

        if device != "cpu":
            self._to_device(device)

    def _effective_weights(self):
        """weights if include_rc=False, else cached w + w[rc] on self's device."""
        if not self.include_rc:
            return self.weights
        dev = self._device_name()
        w_id = id(self.weights)
        if (
            self._sym_cache is not None
            and self._sym_cache[0] == w_id
            and self._sym_cache[1] == dev
        ):
            return self._sym_cache[2]
        sym_cpu = _sym_weights_cpu(
            np.ascontiguousarray(to_cpu(self.weights), dtype=np.float64), self.k
        )
        sym = self._match_device(
            sym_cpu.astype(np.float32 if self._on_mlx else np.float64)
        )
        self._sym_cache = (w_id, dev, sym)
        return sym

    @property
    def num_kmers(self) -> int:
        return int((self.weights != 0).sum())

    def __repr__(self) -> str:
        return (
            f"DeltaSVM(l={self.l}, k={self.k}, include_rc={self.include_rc}, "
            f"num_kmers={self.num_kmers}, device={self._device_name()!r})"
        )

    def __call__(
        self,
        x,
        *,
        lengths=None,
        verbose: bool = False,
    ) -> np.ndarray:
        """Score sequences by summing gapped k-mer weights.

        Args:
            x: [B, 4, L] one-hot encoded DNA sequences, or a list of [4, L_i]
                arrays or DNA strings of different lengths.
            lengths: [B] lengths of x's rows when they differ (x padded to
                the longest).
            verbose: Show tqdm progress bar over batch chunks.

        Returns:
            [B, 1] scores.
        """
        x, lengths = as_batch(x, lengths)
        if lengths is not None:
            if not self._on_gpu and not self._on_mlx:
                return (
                    self._score_strand_cpu(
                        to_cpu(x),
                        self._effective_weights(),
                        lengths=lengths,
                        verbose=verbose,
                    )
                    + self.bias
                )
            # GPU/MLX: score each unique length slice at its own length
            x = to_cpu(x)
            score = np.zeros((x.shape[0], 1))
            for n in np.unique(lengths):
                rows = lengths == n
                score[rows] = to_cpu(self(x[rows, : int(n)]))
            return self._match_device(
                score.astype(np.float32 if self._on_mlx else np.float64)
            )
        x = self._match_device(x)
        w = self._effective_weights()
        return self._score_strand(x, w, verbose=verbose) + self.bias

    _INTERMEDIATE_BUDGET = 256 * 1024 * 1024  # 256 MB

    def _score_strand(
        self,
        x: np.ndarray,
        weights,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """Score one strand (or both strands via RC-symmetrized weights)."""
        xp = get_array_module(x)
        B, L = x.shape
        W = L - self.l + 1
        if W < 1:
            return xp.zeros((B, 1), dtype=float_dtype(weights))

        if not self._on_gpu and not self._on_mlx:
            return self._score_strand_cpu(x, weights, verbose=verbose)
        if self._on_gpu:
            if self.k == self.l:
                return self._score_contig_cuda(x, weights)
            return self._score_gapped_cuda(x, weights)
        return self._score_strand_array(x, weights, verbose=verbose)

    def _score_strand_cpu(
        self,
        x: np.ndarray,
        weights,
        *,
        lengths=None,
        verbose: bool = False,
    ) -> np.ndarray:
        """Numba-accelerated CPU path. No intermediate arrays."""
        B = x.shape[0]
        if B == 0:
            return np.zeros((0, 1), dtype=np.float64)
        x = np.ascontiguousarray(x, dtype=np.uint8)
        weights64 = np.ascontiguousarray(weights, dtype=np.float64)
        has_len = lengths is not None
        len_arr = (
            np.ascontiguousarray(lengths, dtype=np.int64)
            if has_len
            else np.empty(0, dtype=np.int64)
        )
        # One call, or 20 under a progress bar
        bar = verbose and B > 100
        chunk = max(1, B // 20 if bar else B)
        parts = []
        for i in _progress(range(0, B, chunk), bar, "DeltaSVM"):
            sub_len = len_arr[i : i + chunk] if has_len else len_arr
            if self.k == self.l:
                parts.append(
                    _score_contiguous_cpu(
                        x[i : i + chunk], weights64, self.k, sub_len, has_len
                    )
                )
            else:
                parts.append(
                    _score_strand_numba(
                        x[i : i + chunk],
                        self._combos,
                        self._powers,
                        weights64,
                        self.l,
                        sub_len,
                        has_len,
                    )
                )
        scores = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return scores[:, None].astype(float_dtype(weights))

    def _score_contig_cuda(self, x, weights):
        """Zero-intermediate CUDA kernel for k == l DeltaSVM."""
        import cupy as cp

        x_d = cp.ascontiguousarray(x, dtype=cp.uint8)
        B, L = x_d.shape
        out = cp.empty(B, dtype=cp.float64)
        if B > 0:
            _deltasvm_cuda_mod().get_function("deltasvm_contig_cuda")(
                (B,),
                (128,),
                (
                    x_d,
                    cp.ascontiguousarray(weights, dtype=cp.float64),
                    out,
                    np.int32(B),
                    np.int32(L),
                    np.int32(self.k),
                ),
            )
        return out[:, None]

    def _score_gapped_cuda(self, x, weights):
        """Zero-intermediate CUDA kernel for gapped k < l DeltaSVM."""
        import cupy as cp

        x_d = cp.ascontiguousarray(x, dtype=cp.uint8)
        B, L = x_d.shape
        out = cp.empty(B, dtype=cp.float64)
        if B > 0:
            combos_d = cp.ascontiguousarray(cp.asarray(self._combos, dtype=cp.int32))
            _deltasvm_cuda_mod().get_function("deltasvm_gapped_cuda")(
                (B,),
                (256,),
                (
                    x_d,
                    combos_d,
                    cp.ascontiguousarray(weights, dtype=cp.float64),
                    out,
                    np.int32(B),
                    np.int32(L),
                    np.int32(self.l),
                    np.int32(self.k),
                    np.int32(len(self._combos)),
                ),
            )
        return out[:, None]

    def _score_strand_array(
        self,
        x: np.ndarray,
        weights,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """GPU/MLX path using int32 array operations."""
        xp = get_array_module(x)
        B, L = x.shape
        W = L - self.l + 1

        n_combos = len(self._combos)
        est_bytes = B * W * n_combos * self.k * 4
        if est_bytes > self._INTERMEDIATE_BUDGET:
            chunk = max(1, self._INTERMEDIATE_BUDGET // (W * n_combos * self.k * 4))
            chunks = _progress(range(0, B, chunk), verbose, "DeltaSVM")
            parts = [
                self._score_strand_array(x[i : i + chunk], weights) for i in chunks
            ]
            return xp.concatenate(parts)

        sx = get_strides(x)
        base_idx = xp.lib.stride_tricks.as_strided(
            x, shape=(B, W, self.l), strides=(sx[0], sx[1], sx[1])
        ).astype(xp.int32)  # [B, W, l]

        combos = xp.asarray(self._combos, dtype=xp.int32)
        powers = xp.asarray(self._powers, dtype=xp.int32)

        selected = base_idx[:, :, combos]  # [B, W, n_combos, k]
        kmer_idx = (selected * powers).sum(axis=-1)  # [B, W, n_combos]
        scores = weights[kmer_idx].sum(axis=(1, 2))
        return scores[:, None]

    def score_variants(
        self,
        ref: np.ndarray,
        alt: np.ndarray,
        *,
        ref_lengths=None,
        alt_lengths=None,
        verbose: bool = False,
    ) -> np.ndarray:
        """Compute variant effect scores as score(alt) - score(ref).

        Args:
            ref: [B, 4, L] reference sequences (or list of strings/arrays).
            alt: [B, 4, L'] alternate sequences (or list of strings/arrays).
            ref_lengths, alt_lengths: [B] lengths of padded ref/alt arrays
                when sequences differ in length (indels).
            verbose: Show tqdm progress bar.

        Returns:
            [B, 1] score differences.
        """
        ref_c, r_len = as_batch(ref, ref_lengths)
        alt_c, a_len = as_batch(alt, alt_lengths)
        if r_len is None and a_len is None and ref_c.shape == alt_c.shape:
            B, L = ref_c.shape
            w = self._effective_weights()
            if L < self.l or B == 0:
                xp = get_array_module(w)
                return xp.zeros((B, 1), dtype=float_dtype(w))
            if not self._on_gpu and not self._on_mlx:
                out = _score_variants_diff_cpu(
                    np.ascontiguousarray(to_cpu(ref_c), dtype=np.uint8),
                    np.ascontiguousarray(to_cpu(alt_c), dtype=np.uint8),
                    np.ascontiguousarray(w, dtype=np.float64),
                    self._combos,
                    self._powers,
                    self.l,
                    self.k,
                )
                return out[:, None].astype(float_dtype(w))
            if self._on_gpu and self.k == self.l:
                import cupy as cp

                out = cp.empty(B, dtype=cp.float64)
                _deltasvm_cuda_mod().get_function("deltasvm_vdelta_contig_cuda")(
                    (B,),
                    (128,),
                    (
                        cp.ascontiguousarray(self._match_device(ref_c), dtype=cp.uint8),
                        cp.ascontiguousarray(self._match_device(alt_c), dtype=cp.uint8),
                        cp.ascontiguousarray(w, dtype=cp.float64),
                        out,
                        np.int32(B),
                        np.int32(L),
                        np.int32(self.k),
                    ),
                )
                return out[:, None]
        return self(alt_c, lengths=a_len, verbose=verbose) - self(
            ref_c, lengths=r_len, verbose=verbose
        )
