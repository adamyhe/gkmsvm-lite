"""DeltaSVM: linear scoring model over gapped k-mer weights.

A deltaSVM model assigns a precomputed weight to each k-mer of length k.
Scoring sums the weights of all gapped k-mers (C(l,k) per window, W
windows per sequence). This is a LINEAR approximation of the full kernel
SVM — score(ALT) - score(REF) from deltaSVM is NOT identical to the same
difference computed via full kernel evaluation.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numba import njit, prange

from gkmsvm.backend import DeviceModel, float_dtype, get_array_module, get_strides
from gkmsvm.inputs import _progress, as_batch


@njit(parallel=True, fastmath=True, cache=True)
def _score_strand_numba(x, combos, powers, weights, l):
    """Gapped k-mer weight lookup over [B, L] base codes. No intermediate arrays."""
    B = x.shape[0]
    L = x.shape[-1]
    W = L - l + 1
    n_combos = combos.shape[0]
    k = combos.shape[1]
    scores = np.zeros(B, dtype=np.float64)
    if W < 1:
        return scores
    for b in prange(B):
        s = 0.0
        for w in range(W):
            for c in range(n_combos):
                idx = 0
                for j in range(k):
                    idx += np.int64(x[b, w + combos[c, j]]) * powers[j]
                s += weights[idx]
        scores[b] = s
    return scores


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

        if device != "cpu":
            self._to_device(device)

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
        from gkmsvm.backend import to_cpu

        x, lengths = as_batch(x, lengths)
        if lengths is not None:
            # Each length's rows at that length (padding would count as A)
            x = to_cpu(x)
            score = np.zeros((x.shape[0], 1))
            for n in np.unique(lengths):
                rows = lengths == n
                score[rows] = to_cpu(self(x[rows, : int(n)]))
            return self._match_device(
                score.astype(np.float32 if self._on_mlx else np.float64)
            )
        x = self._match_device(x)
        score = self._score_strand(x, verbose=verbose)
        if self.include_rc:
            # (N is A, so T on the reverse strand, as the gkm-SVM kernels read it)
            rc = get_array_module(x).ascontiguousarray(3 - x[:, ::-1])
            score = score + self._score_strand(rc)
        return score + self.bias

    _INTERMEDIATE_BUDGET = 256 * 1024 * 1024  # 256 MB

    def _score_strand(
        self,
        x: np.ndarray,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """Score one strand."""
        xp = get_array_module(x)
        B, L = x.shape
        W = L - self.l + 1
        if W < 1:
            return xp.zeros((B, 1), dtype=float_dtype(x))

        if not self._on_gpu and not self._on_mlx:
            return self._score_strand_cpu(x, verbose=verbose)
        return self._score_strand_array(x, verbose=verbose)

    def _score_strand_cpu(
        self,
        x: np.ndarray,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """Numba-accelerated CPU path. No intermediate arrays."""
        B = x.shape[0]
        x = np.ascontiguousarray(x)
        weights64 = np.asarray(self.weights, dtype=np.float64)
        # One call, or 20 under a progress bar
        bar = verbose and B > 100
        chunk = max(1, B // 20 if bar else B)
        scores = np.concatenate(
            [
                _score_strand_numba(
                    x[i : i + chunk], self._combos, self._powers, weights64, self.l
                )
                for i in _progress(range(0, max(1, B), chunk), bar, "DeltaSVM")
            ]
        )
        return scores[:, None].astype(float_dtype(x))

    def _score_strand_array(
        self,
        x: np.ndarray,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """GPU/MLX path using array operations."""
        xp = get_array_module(x)
        B, L = x.shape
        W = L - self.l + 1

        n_combos = len(self._combos)
        est_bytes = B * W * n_combos * self.k * 4
        if est_bytes > self._INTERMEDIATE_BUDGET:
            chunk = max(1, self._INTERMEDIATE_BUDGET // (W * n_combos * self.k * 4))
            chunks = _progress(range(0, B, chunk), verbose, "DeltaSVM")
            parts = [self._score_strand_array(x[i : i + chunk]) for i in chunks]
            return xp.concatenate(parts)

        sx = get_strides(x)
        base_idx = xp.lib.stride_tricks.as_strided(
            x, shape=(B, W, self.l), strides=(sx[0], sx[1], sx[1])
        ).astype(xp.int64)  # [B, W, l]

        combos = xp.asarray(self._combos)
        powers = xp.asarray(self._powers)
        weights = xp.asarray(self.weights)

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
        return self(alt, lengths=alt_lengths, verbose=verbose) - self(
            ref, lengths=ref_lengths, verbose=verbose
        )
