"""FASTA and genomic sequence I/O.

For simple FASTA read/write, use read_fasta / write_fasta.
For BED + genome → array extraction, use extract_loci (requires pyfaidx).

extract_loci adapted from tangermeme (Schreiber 2025,
https://doi.org/10.1101/2025.08.08.669296).
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from gkmsvm.codec import encode_codes_batch, encode_one_hot_batch, one_hot_decode


def _open_text_read(path: Path):
    """Open a plain text or gzip-compressed file for reading (auto-detected)."""
    with open(path, "rb") as raw:
        magic = raw.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt")
    return open(path, "r")


def _open_text_write(path: Path):
    """Open a plain text or .gz file for writing."""
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "wt")
    return open(path, "w")


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file (plain text or gzip) and return (name, sequence) pairs."""
    path = Path(path)
    records: list[tuple[str, str]] = []
    current_header: str | None = None
    current_seq: list[str] = []

    with _open_text_read(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    records.append((current_header, "".join(current_seq)))
                current_header = line[1:].strip()
                current_seq = []
            else:
                current_seq.append(line)

    if current_header is not None:
        records.append((current_header, "".join(current_seq)))

    return records


def write_fasta(
    records: list[tuple[str, str]] | np.ndarray,
    path: str | Path,
    line_width: int = 80,
    headers: list[str] | None = None,
) -> None:
    """Write sequences to a FASTA file.

    Accepts either (name, sequence) string pairs or a [B, 4, L] one-hot array.
    """
    path = Path(path)

    if isinstance(records, np.ndarray):
        _write_onehot_fasta(records, path, headers)
        return

    with _open_text_write(path) as f:
        for header, sequence in records:
            f.write(f">{header}\n")
            f.writelines(
                sequence[i : i + line_width] + "\n"
                for i in range(0, len(sequence), line_width)
            )


def _write_onehot_fasta(arr: np.ndarray, path: Path, headers: list[str] | None) -> None:
    """Convert [B, 4, L] one-hot array to FASTA."""
    if arr.ndim != 3 or arr.shape[1] != 4:
        raise ValueError(f"Expected [B, 4, L] array, got shape {list(arr.shape)}")

    B = arr.shape[0]
    if headers is None:
        headers = [f"seq_{i}" for i in range(B)]

    with _open_text_write(path) as f:
        for i in range(B):
            f.write(f">{headers[i]}\n")
            f.write(one_hot_decode(arr[i]) + "\n")


def read_loci(path) -> dict:
    """BED or narrowPeak file (plain text or gzip) as columns
    {chrom, start, end, name, summit} (NumPy arrays): name is column 4, else
    chrom:start-end; summit is start + column 10 for narrowPeak, when it is
    not -1, else the midpoint. Lines starting with #, track or browser are
    skipped."""
    rows = []
    with _open_text_read(Path(path)) as f:
        for line in f:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            rows.append(line.rstrip("\n").split("\t"))
    out = []
    for c in rows:
        chrom, start, end = c[0], int(c[1]), int(c[2])
        name = (
            c[3] if len(c) > 3 and c[3] not in ("", ".") else f"{chrom}:{start}-{end}"
        )
        peak = int(c[9]) if len(c) > 9 else -1
        out.append(
            (chrom, start, end, name, start + peak if peak >= 0 else (start + end) // 2)
        )
    cols = list(zip(*out)) if out else [()] * 5
    return {
        "chrom": np.array(cols[0], dtype=str),
        "start": np.array(cols[1], dtype=np.int64),
        "end": np.array(cols[2], dtype=np.int64),
        "name": np.array(cols[3], dtype=str),
        "summit": np.array(cols[4], dtype=np.int64),
    }


def extract_loci(
    loci,
    sequences,
    *,
    in_window: int = 2114,
    chroms: list[str] | None = None,
    return_mask: bool = False,
    summit: bool = True,
    one_hot: bool = False,
    **kwargs,
) -> tuple:
    """Extract encoded sequences from genomic coordinates.

    Requires pyfaidx. Accepts BED/narrowPeak file paths, read_loci's columns
    or a DataFrame for loci, and FASTA path for sequences.

    Each window is ``in_window`` bp starting at ``center - in_window // 2``,
    where center is the narrowPeak summit (``read_loci``; a DataFrame's
    ``summit`` column) when ``summit`` and one is given, else the midpoint.
    Loci on chromosomes outside ``chroms`` or missing from ``sequences``, and
    loci whose window runs off a chromosome end, are dropped.

    Args:
        loci: BED/narrowPeak file path, or columns chrom, start, end and
            optionally summit (a dict of arrays, as read_loci gives, or a
            DataFrame).
        sequences: Genome FASTA path or pyfaidx.Fasta object.
        in_window: Sequence window size to extract.
        chroms: Restrict to these chromosomes.
        return_mask: Also return a boolean mask over the input loci, True
            for each locus kept. ``loci[mask]`` lines up with the returned
            sequences.
        summit: Center windows on the summit when the loci give one.
        one_hot: If False (default), return compact ``[N, in_window]`` uint8
            base codes (A=0, C=1, G=2, T=3; N/other as A=0). If True, return
            ``[N, 4, in_window]`` int8 one-hot arrays (N/other as all-zero)
            for interop with external packages.

    Returns:
        ``(sequences_array,)``, or ``(sequences_array, mask)`` when
        ``return_mask`` is True.
    """
    seqs, mask = loci_sequences(
        loci, sequences, in_window=in_window, chroms=chroms, summit=summit
    )
    if one_hot:
        if seqs:
            X = encode_one_hot_batch(
                seqs, dtype=np.int8, allow_n=True, allow_other=True
            )[0]
        else:
            X = np.zeros((0, 4, in_window), dtype=np.int8)
    else:
        if seqs:
            X = encode_codes_batch(seqs, allow_other=True)[0]
        else:
            X = np.zeros((0, in_window), dtype=np.uint8)

    return (X, mask) if return_mask else (X,)


def loci_sequences(loci, sequences, *, in_window, chroms=None, summit=True):
    """(DNA strings, mask over the loci) of extract_loci's windows."""
    try:
        import pyfaidx
    except ImportError as e:
        raise ImportError(
            "extract_loci requires pyfaidx. Install with: uv pip install pyfaidx"
        ) from e

    if isinstance(sequences, (str, Path)):
        sequences = pyfaidx.Fasta(str(sequences))

    if isinstance(loci, (str, Path)):
        loci = read_loci(loci)
    centers = (
        loci["summit"]
        if summit and "summit" in loci
        else (np.asarray(loci["start"]) + np.asarray(loci["end"])) // 2
    )

    n_loci = len(loci["chrom"])
    mask = np.zeros(n_loci, dtype=bool)
    chrom_set = set(chroms) if chroms is not None else None
    chrom_lens: dict[str, int] = {}
    by_chrom: dict[str, list[tuple[int, int, int]]] = {}
    half = in_window // 2
    for i, (chrom, mid) in enumerate(zip(loci["chrom"], centers)):
        chrom_s = str(chrom)
        if chrom_set is not None and chrom_s not in chrom_set:
            continue
        clen = chrom_lens.get(chrom_s)
        if clen is None:
            if chrom_s not in sequences:
                continue
            clen = len(sequences[chrom_s])
            chrom_lens[chrom_s] = clen
        start = int(mid) - half
        end = start + in_window
        if start < 0 or end > clen:
            continue
        mask[i] = True
        by_chrom.setdefault(chrom_s, []).append((i, start, end))

    ordered: list[str | None] = [None] * n_loci
    for chrom_s, items in by_chrom.items():
        min_s = min(s for _, s, _ in items)
        max_e = max(e for _, _, e in items)
        if len(items) >= 128 or (max_e - min_s) <= len(items) * 4096:
            # Single contiguous disk read per chromosome for large/clustered batches
            chunk = str(sequences[chrom_s][min_s:max_e])
            for i, s, e in items:
                ordered[i] = chunk[s - min_s : e - min_s]
        else:
            chrom_rec = sequences[chrom_s]
            for i, s, e in items:
                ordered[i] = str(chrom_rec[s:e])
    seqs = [s for s in ordered if s is not None]
    return seqs, mask


def read_variants(path: str | Path) -> dict:
    """Read a VCF (.vcf / .vcf.gz) or TSV (.tsv / .tsv.gz) of variants.

    VCF columns: ``CHROM POS ID REF ALT ...`` (1-based POS; multi-allelic
    comma-separated ALTs are expanded into one row per ALT allele).
    TSV columns: ``chrom pos ref alt [name]`` (1-based pos; optional header).

    Returns a dict of NumPy arrays: ``{chrom, pos, ref, alt, name}``.
    """
    path = Path(path)
    is_vcf = any(
        str(path).lower().endswith(ext) for ext in (".vcf", ".vcf.gz")
    )
    rows: list[tuple[str, int, str, str, str]] = []
    with _open_text_read(path) as f:
        for line_num, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("##"):
                is_vcf = True
                continue
            if line.startswith("#"):
                if line.upper().startswith("#CHROM"):
                    is_vcf = True
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                parts = line.split()
            if is_vcf:
                if len(parts) < 5:
                    raise ValueError(f"Line {line_num}: expected >= 5 VCF columns")
                chrom, pos_s, vid, ref_a, alt_s = parts[:5]
                pos = int(pos_s)
                alts = [a.strip() for a in alt_s.split(",") if a.strip() and a != "."]
                for a_idx, alt_a in enumerate(alts):
                    if vid and vid != ".":
                        name = vid if len(alts) == 1 else f"{vid}_{a_idx + 1}"
                    else:
                        name = f"{chrom}:{pos}:{ref_a}:{alt_a}"
                    rows.append((chrom, pos, ref_a.upper(), alt_a.upper(), name))
            else:
                if len(parts) < 4:
                    raise ValueError(
                        f"Line {line_num}: expected at least 4 TSV columns "
                        "(chrom, pos, ref, alt)"
                    )
                if line_num == 1:
                    try:
                        int(parts[1])
                    except ValueError:
                        continue  # header line
                chrom, pos, ref_a, alt_s = (
                    parts[0],
                    int(parts[1]),
                    parts[2].upper(),
                    parts[3].upper(),
                )
                vid = parts[4] if len(parts) > 4 and parts[4] not in ("", ".") else ""
                alts = [a.strip() for a in alt_s.split(",") if a.strip() and a != "."]
                for a_idx, alt_a in enumerate(alts):
                    if vid:
                        name = vid if len(alts) == 1 else f"{vid}_{a_idx + 1}"
                    else:
                        name = f"{chrom}:{pos}:{ref_a}:{alt_a}"
                    rows.append((chrom, pos, ref_a, alt_a, name))

    cols = list(zip(*rows)) if rows else [()] * 5
    return {
        "chrom": np.array(cols[0], dtype=str),
        "pos": np.array(cols[1], dtype=np.int64),
        "ref": np.array(cols[2], dtype=str),
        "alt": np.array(cols[3], dtype=str),
        "name": np.array(cols[4], dtype=str),
    }


def variant_sequences(
    variants,
    genome,
    *,
    in_window: int = 300,
    chroms: list[str] | None = None,
    check_ref: bool = True,
) -> tuple[list[str], list[str], list[str], np.ndarray]:
    """Extract centered REF and ALT DNA strings for genomic variants.

    For each 1-based variant ``(chrom, pos, ref, alt)``, extracts an
    ``in_window`` bp reference sequence centered on the reference allele and
    replaces ``ref`` with ``alt`` to form the alternate sequence (preserving
    identical flanks; indels therefore produce ``len(alt_seq) = in_window +
    len(alt) - len(ref)``).

    Variants on missing chromosomes, outside ``chroms``, or whose window runs
    off a chromosome end are dropped (marked False in ``mask``).

    Returns:
        ``(ref_seqs, alt_seqs, names, mask)``.
    """
    import warnings

    try:
        import pyfaidx
    except ImportError as e:
        raise ImportError(
            "extract_variants requires pyfaidx. Install with: uv pip install pyfaidx"
        ) from e

    if isinstance(genome, (str, Path)):
        genome = pyfaidx.Fasta(str(genome))
    if isinstance(variants, (str, Path)):
        variants = read_variants(variants)

    n = len(variants["chrom"])
    names_in = (
        variants["name"]
        if "name" in variants
        else [
            f"{c}:{p}:{r}:{a}"
            for c, p, r, a in zip(
                variants["chrom"], variants["pos"], variants["ref"], variants["alt"]
            )
        ]
    )
    mask = np.zeros(n, dtype=bool)
    chrom_set = set(chroms) if chroms is not None else None
    chrom_lens: dict[str, int] = {}
    by_chrom: dict[str, list[tuple[int, int, int, int, int, str, str]]] = {}
    half = in_window // 2
    for i in range(n):
        chrom = str(variants["chrom"][i])
        if chrom_set is not None and chrom not in chrom_set:
            continue
        clen = chrom_lens.get(chrom)
        if clen is None:
            if chrom not in genome:
                continue
            clen = len(genome[chrom])
            chrom_lens[chrom] = clen
        pos = int(variants["pos"][i])
        ref_a = str(variants["ref"][i]).upper()
        alt_a = str(variants["alt"][i]).upper()
        v_start = pos - 1
        v_end = v_start + len(ref_a)
        center = (v_start + v_end) // 2
        w_start = center - half
        w_end = w_start + in_window
        if w_start < 0 or w_end > clen or v_start < w_start or v_end > w_end:
            continue
        mask[i] = True
        by_chrom.setdefault(chrom, []).append(
            (i, w_start, w_end, v_start - w_start, v_end - w_start, ref_a, alt_a)
        )

    ordered_ref: list[str | None] = [None] * n
    ordered_alt: list[str | None] = [None] * n
    mismatches = 0
    for chrom, items in by_chrom.items():
        min_s = min(it[1] for it in items)
        max_e = max(it[2] for it in items)
        if len(items) >= 128 or (max_e - min_s) <= len(items) * 4096:
            chunk = str(genome[chrom][min_s:max_e]).upper()
            for i, w_start, w_end, rel_s, rel_e, ref_a, alt_a in items:
                seq = chunk[w_start - min_s : w_end - min_s]
                if check_ref and seq[rel_s:rel_e] != ref_a:
                    mismatches += 1
                ordered_ref[i] = seq
                ordered_alt[i] = seq[:rel_s] + alt_a + seq[rel_e:]
        else:
            chrom_rec = genome[chrom]
            for i, w_start, w_end, rel_s, rel_e, ref_a, alt_a in items:
                seq = str(chrom_rec[w_start:w_end]).upper()
                if check_ref and seq[rel_s:rel_e] != ref_a:
                    mismatches += 1
                ordered_ref[i] = seq
                ordered_alt[i] = seq[:rel_s] + alt_a + seq[rel_e:]

    valid_idx = np.flatnonzero(mask)
    ref_seqs = [ordered_ref[i] for i in valid_idx.tolist()]
    alt_seqs = [ordered_alt[i] for i in valid_idx.tolist()]
    names = [str(names_in[i]) for i in valid_idx.tolist()]

    if mismatches:
        warnings.warn(
            f"{mismatches} of {int(mask.sum())} variants did not match the "
            "reference genome allele",
            stacklevel=2,
        )
    return ref_seqs, alt_seqs, names, mask


def extract_variants(
    variants,
    genome,
    *,
    in_window: int = 300,
    chroms: list[str] | None = None,
    check_ref: bool = True,
    return_mask: bool = False,
    one_hot: bool = False,
):
    """Extract centered REF and ALT sequences for VCF/TSV variants.

    When all variants are SNPs/MNPs (same length), returns ``[N, in_window]``
    uint8 base codes by default (or ``[N, 4, in_window]`` int8 one-hot arrays
    when ``one_hot=True``); when indels are present, returns lists of DNA
    strings (directly accepted by ``model.score_variants(ref, alt)``).
    """
    ref_seqs, alt_seqs, _, mask = variant_sequences(
        variants, genome, in_window=in_window, chroms=chroms, check_ref=check_ref
    )
    has_indel = any(len(a) != len(r) for r, a in zip(ref_seqs, alt_seqs))
    if has_indel:
        out = (ref_seqs, alt_seqs)
    elif ref_seqs:
        if one_hot:
            ref_arr = encode_one_hot_batch(
                ref_seqs, dtype=np.int8, allow_n=True, allow_other=True
            )[0]
            alt_arr = encode_one_hot_batch(
                alt_seqs, dtype=np.int8, allow_n=True, allow_other=True
            )[0]
        else:
            ref_arr = encode_codes_batch(ref_seqs, allow_other=True)[0]
            alt_arr = encode_codes_batch(alt_seqs, allow_other=True)[0]
        out = (ref_arr, alt_arr)
    elif one_hot:
        empty = np.zeros((0, 4, in_window), dtype=np.int8)
        out = (empty, empty.copy())
    else:
        empty = np.zeros((0, in_window), dtype=np.uint8)
        out = (empty, empty.copy())
    return (*out, mask) if return_mask else out
