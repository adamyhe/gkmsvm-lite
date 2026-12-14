"""Negative sequence generation for gkm-SVM training.

Provides:
- :func:`dinuc_shuffle`: fast dinucleotide-preserving sequence shuffling via
  ``dinuc_shuf`` (accepts DNA strings, ``[B, 4, L]`` one-hot arrays, or
  ``[B, L]`` uint8 base codes).
- :func:`generate_gc_matched_negatives`: GC-content-matched non-overlapping
  genomic background windows sampled from a reference genome FASTA
  (analogous to R gkmSVM's ``genNullSeqs``).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from gkmsvm.codec import codes_to_one_hot, decode_codes, encode_codes, to_codes


def _shuffle_codes_uniform(
    codes_2d: np.ndarray, *, n_shuffles: int, rng: np.random.Generator
) -> np.ndarray:
    """Shuffle uniform-length [N, L] uint8 base codes into [N * n_shuffles, L]."""
    from dinuc_shuf import shuffle as _dinuc_shuffle

    # dinuc_shuf expects [N, L, 4] uint8 strict one-hot
    oh = np.ascontiguousarray(
        codes_to_one_hot(codes_2d, dtype=np.uint8).transpose(0, 2, 1)
    )
    parts = [
        np.argmax(_dinuc_shuffle(oh, rng=rng, verify=False), axis=2).astype(np.uint8)
        for _ in range(n_shuffles)
    ]
    return np.concatenate(parts, axis=0)


def dinuc_shuffle_codes(
    codes: np.ndarray,
    lengths: np.ndarray | None = None,
    *,
    n_shuffles: int = 1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Dinucleotide-shuffle [N, L] uint8 base codes, respecting optional unpadded lengths.

    Output ordering is replicate-major: ``out[rep * N + i]`` is shuffle ``rep``
    of input sequence ``i``.
    """
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles}")
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    if lengths is None:
        return _shuffle_codes_uniform(codes, n_shuffles=n_shuffles, rng=rng), None

    lengths = np.asarray(lengths, dtype=np.int64)
    n_seq, l_max = codes.shape
    out = np.zeros((n_seq * n_shuffles, l_max), dtype=np.uint8)
    for length in np.unique(lengths):
        idx = np.flatnonzero(lengths == length)
        if length == 0:
            continue
        shuf = _shuffle_codes_uniform(
            codes[idx, : int(length)], n_shuffles=n_shuffles, rng=rng
        )
        for rep in range(n_shuffles):
            out[rep * n_seq + idx, : int(length)] = shuf[
                rep * len(idx) : (rep + 1) * len(idx)
            ]
    return out, np.tile(lengths, n_shuffles)


def dinuc_shuffle(
    sequences,
    *,
    n_shuffles: int = 1,
    seed: int | None = None,
    allow_other_bases: bool = False,
):
    """Generate dinucleotide-shuffled negative sequences.

    Preserves exact dinucleotide composition of each input sequence using
    ``dinuc_shuf.shuffle``. Accepts:
    - a list/tuple of DNA strings (uniform or variable lengths) -> returns list
      of DNA strings (length ``len(sequences) * n_shuffles``, replicate-major),
    - a ``[B, 4, L]`` one-hot array -> returns ``[B * n_shuffles, 4, L]`` array
      with the same dtype,
    - a ``[B, L]`` integer base-code array -> returns ``[B * n_shuffles, L]``
      uint8 array.

    Any ``N`` bases (read as ``A`` by gkm-SVM kernels) are encoded as ``A``
    before shuffling.
    """
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles}")
    rng = np.random.default_rng(seed)

    if isinstance(sequences, (list, tuple)):
        if not sequences:
            raise ValueError("sequences must be non-empty")
        if isinstance(sequences[0], str):
            encoded = [
                encode_codes(s, allow_n=True, allow_other=allow_other_bases)
                for s in sequences
            ]
            lengths = np.array([len(a) for a in encoded], dtype=np.int64)
            if (lengths == lengths[0]).all():
                shuf = _shuffle_codes_uniform(
                    np.stack(encoded), n_shuffles=n_shuffles, rng=rng
                )
                return [decode_codes(row) for row in shuf]
            # Variable lengths: group by length so dinuc_shuf runs batched
            out: list[str] = [""] * (len(sequences) * n_shuffles)
            n_seq = len(sequences)
            for length in np.unique(lengths):
                idx = np.flatnonzero(lengths == length)
                shuf = _shuffle_codes_uniform(
                    np.stack([encoded[i] for i in idx]),
                    n_shuffles=n_shuffles,
                    rng=rng,
                )
                for rep in range(n_shuffles):
                    for k, orig_i in enumerate(idx):
                        out[rep * n_seq + orig_i] = decode_codes(
                            shuf[rep * len(idx) + k]
                        )
            return out
        raise TypeError(
            "List input to dinuc_shuffle must contain DNA strings; "
            "pass a [B, 4, L] or [B, L] array for array input."
        )

    arr = np.asarray(sequences)
    if arr.ndim == 2:
        return _shuffle_codes_uniform(to_codes(arr), n_shuffles=n_shuffles, rng=rng)
    if arr.ndim == 3 and arr.shape[1] == 4:
        shuf_codes = _shuffle_codes_uniform(
            to_codes(arr), n_shuffles=n_shuffles, rng=rng
        )
        return codes_to_one_hot(shuf_codes, dtype=arr.dtype)
    raise ValueError(
        f"Expected list of DNA strings, [B, 4, L] one-hot, or [B, L] codes; "
        f"got shape {list(arr.shape)}"
    )


def _gc_fraction(seq: str) -> float:
    s = seq.upper()
    acgt = s.count("A") + s.count("C") + s.count("G") + s.count("T")
    if acgt == 0:
        return 0.5
    return (s.count("G") + s.count("C")) / acgt


def _n_fraction(seq: str) -> float:
    if not seq:
        return 1.0
    s = seq.upper()
    acgt = s.count("A") + s.count("C") + s.count("G") + s.count("T")
    return 1.0 - acgt / len(s)


def _merge_intervals(intervals: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge sorted half-open intervals into disjoint (starts, ends) arrays."""
    if not intervals:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    intervals.sort()
    starts = [intervals[0][0]]
    ends = [intervals[0][1]]
    for s, e in intervals[1:]:
        if s <= ends[-1]:
            if e > ends[-1]:
                ends[-1] = e
        else:
            starts.append(s)
            ends.append(e)
    return np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)


def _overlaps(starts: np.ndarray, ends: np.ndarray, s: int, e: int) -> bool:
    """True if [s, e) overlaps any sorted disjoint interval in (starts, ends)."""
    if starts.size == 0:
        return False
    idx = int(np.searchsorted(starts, e, side="left")) - 1
    return idx >= 0 and int(ends[idx]) > s


def generate_gc_matched_negatives(
    pos_loci,
    genome,
    *,
    in_window: int = 300,
    ratio: float = 1.0,
    gc_tol: float = 0.02,
    max_n_frac: float = 0.05,
    exclude_loci=None,
    chroms: list[str] | None = None,
    summit: bool = True,
    seed: int | None = None,
    max_attempts_per_seq: int = 200,
    return_loci: bool = False,
):
    """Sample GC-content-matched non-overlapping genomic negative sequences.

    Analogous to R gkmSVM's ``genNullSeqs``: matches the GC-content
    distribution of ``pos_loci`` (bin width ``gc_tol``) using non-overlapping
    windows drawn from the same chromosomes in ``genome``, excluding positive
    windows and optional ``exclude_loci`` (e.g. ENCODE blacklist regions).

    Args:
        pos_loci: BED/narrowPeak file path or dict/DataFrame with
            ``chrom, start, end`` (and optional ``summit``).
        genome: Reference genome FASTA path or ``pyfaidx.Fasta``.
        in_window: Window length in bp (default 300).
        ratio: Target number of negatives per positive (default 1.0).
        gc_tol: GC-content bin width for matching (default 0.02).
        max_n_frac: Maximum allowed fraction of non-ACGT bases (default 0.05).
        exclude_loci: Optional additional BED/narrowPeak file or loci dict to
            exclude from sampling.
        chroms: Restrict sampling to these chromosomes (default: chromosomes
            present in ``pos_loci`` and ``genome``).
        summit: Center positive windows on summit when present (default True).
        seed: Random seed for reproducibility.
        max_attempts_per_seq: Cap on random candidate draws per target negative.
        return_loci: If True, return ``(neg_seqs, neg_loci_dict)`` where
            ``neg_loci_dict`` has ``chrom, start, end, name`` arrays.

    Returns:
        List of negative DNA strings, or ``(neg_seqs, neg_loci)`` when
        ``return_loci=True``.
    """
    try:
        import pyfaidx
    except ImportError as e:
        raise ImportError(
            "generate_gc_matched_negatives requires pyfaidx. "
            "Install with: uv pip install pyfaidx"
        ) from e

    from gkmsvm.fasta import loci_sequences, read_loci

    if gc_tol <= 0:
        raise ValueError(f"gc_tol must be > 0, got {gc_tol}")
    if ratio <= 0:
        raise ValueError(f"ratio must be > 0, got {ratio}")

    if isinstance(genome, (str, Path)):
        genome = pyfaidx.Fasta(str(genome))
    if isinstance(pos_loci, (str, Path)):
        pos_loci = read_loci(pos_loci)

    pos_seqs, pos_mask = loci_sequences(
        pos_loci, genome, in_window=in_window, chroms=chroms, summit=summit
    )
    if not pos_seqs:
        raise ValueError("No valid positive loci found in genome")

    # Build per-chromosome exclusion intervals (positives + optional blacklist)
    excl_raw: dict[str, list[tuple[int, int]]] = {}
    centers = (
        pos_loci["summit"]
        if summit and "summit" in pos_loci
        else (np.asarray(pos_loci["start"]) + np.asarray(pos_loci["end"])) // 2
    )
    for c, s, e, mid in zip(
        pos_loci["chrom"], pos_loci["start"], pos_loci["end"], centers
    ):
        cs = str(c)
        w_s = min(int(s), int(mid) - in_window // 2)
        w_e = max(int(e), int(mid) - in_window // 2 + in_window)
        excl_raw.setdefault(cs, []).append((max(0, w_s), w_e))

    if exclude_loci is not None:
        if isinstance(exclude_loci, (str, Path)):
            exclude_loci = read_loci(exclude_loci)
        for c, s, e in zip(
            exclude_loci["chrom"], exclude_loci["start"], exclude_loci["end"]
        ):
            excl_raw.setdefault(str(c), []).append((int(s), int(e)))

    excl = {c: _merge_intervals(iv) for c, iv in excl_raw.items()}

    # Candidate chromosomes: those present in kept positives (and in genome)
    kept_chroms = sorted(
        {str(c) for c in np.asarray(pos_loci["chrom"])[pos_mask] if str(c) in genome}
    )
    usable_chroms = [c for c in kept_chroms if len(genome[c]) >= in_window]
    if not usable_chroms:
        raise ValueError("No chromosomes long enough for in_window")
    chrom_lens = np.array([len(genome[c]) - in_window + 1 for c in usable_chroms])
    chrom_probs = chrom_lens / chrom_lens.sum()

    # Target counts per GC bin
    n_bins = max(1, int(np.ceil(1.0 / gc_tol)))
    pos_bins = np.clip(
        [int(_gc_fraction(s) / gc_tol) for s in pos_seqs], 0, n_bins - 1
    )
    bin_counts = np.bincount(pos_bins, minlength=n_bins).astype(np.float64) * ratio
    need = np.floor(bin_counts).astype(np.int64)
    target_total = max(1, int(round(len(pos_seqs) * ratio)))
    rem = target_total - int(need.sum())
    if rem > 0:
        order = np.argsort(-(bin_counts - need))
        need[order[:rem]] += 1
    elif rem < 0:
        order = np.argsort(bin_counts - need)
        for b in order:
            if rem == 0:
                break
            if need[b] > 0:
                need[b] -= 1
                rem += 1

    rng = np.random.default_rng(seed)
    # Fixed window width W => two windows overlap iff |s1 - s2| < W, so at most
    # one accepted start occupies each bucket s // W (O(1) overlap check).
    chosen_buckets: dict[str, dict[int, int]] = {c: {} for c in usable_chroms}
    empty_excl = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    neg_seqs: list[str] = []
    neg_coords: list[tuple[str, int, int, str]] = []
    remaining = int(need.sum())
    max_attempts = max(1000, target_total * max_attempts_per_seq)
    attempts = 0
    batch_draws = min(4096, max(256, target_total * 2))

    while remaining > 0 and attempts < max_attempts:
        draw = min(batch_draws, max_attempts - attempts)
        c_idx = rng.choice(len(usable_chroms), size=draw, p=chrom_probs)
        for ci in c_idx:
            if remaining == 0:
                break
            attempts += 1
            chrom = usable_chroms[int(ci)]
            start = int(rng.integers(0, int(chrom_lens[int(ci)])))
            end = start + in_window
            ex_s, ex_e = excl.get(chrom, empty_excl)
            if _overlaps(ex_s, ex_e, start, end):
                continue
            # Avoid overlapping previously picked negatives in O(1)
            buckets = chosen_buckets[chrom]
            bk = start // in_window
            if bk in buckets:
                continue
            prev_s = buckets.get(bk - 1)
            if prev_s is not None and start - prev_s < in_window:
                continue
            next_s = buckets.get(bk + 1)
            if next_s is not None and next_s - start < in_window:
                continue
            seq = str(genome[chrom][start:end]).upper()
            gc = seq.count("G") + seq.count("C")
            acgt = gc + seq.count("A") + seq.count("T")
            if 1.0 - acgt / len(seq) > max_n_frac:
                continue
            gc_frac = 0.5 if acgt == 0 else gc / acgt
            b = min(n_bins - 1, int(gc_frac / gc_tol))
            if need[b] <= 0:
                continue
            need[b] -= 1
            remaining -= 1
            buckets[bk] = start
            neg_seqs.append(seq)
            neg_coords.append((chrom, start, end, f"{chrom}:{start}-{end}"))

    if remaining > 0:
        warnings.warn(
            f"Generated {len(neg_seqs)} of {target_total} requested GC-matched "
            f"negatives after {attempts:,} attempts (try a larger gc_tol or "
            f"max_n_frac)",
            stacklevel=2,
        )

    if not return_loci:
        return neg_seqs
    cols = list(zip(*neg_coords)) if neg_coords else [()] * 4
    loci_out = {
        "chrom": np.array(cols[0], dtype=str),
        "start": np.array(cols[1], dtype=np.int64),
        "end": np.array(cols[2], dtype=np.int64),
        "name": np.array(cols[3], dtype=str),
    }
    return neg_seqs, loci_out
