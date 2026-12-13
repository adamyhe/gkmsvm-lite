"""Import deltaSVM k-mer weight files.

Format: tab-separated lines of ``<kmer_sequence>\\t<score>``.

deltaSVM is a LINEAR approximation of the full kernel SVM — it precomputes
per-k-mer weights rather than evaluating the full kernel against all support
vectors. score(ALT) - score(REF) from deltaSVM is NOT identical to the
same difference computed via full kernel evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gkmsvm.deltasvm import DeltaSVM
from gkmsvm.importers import _open_auto

_BASE_LUT = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
    "a": 0,
    "c": 1,
    "g": 2,
    "t": 3,
}


def _parse_kmer_index(kmer: str) -> int:
    """Convert an ACGT k-mer string (case-insensitive) to its big-endian index,
    or return -1 if it contains any non-ACGT character."""
    idx = 0
    lut = _BASE_LUT
    for ch in kmer:
        v = lut.get(ch)
        if v is None:
            return -1
        idx = (idx << 2) | v
    return idx


def load_deltasvm_model(
    path: str | Path,
    l: int,
    *,
    include_rc: bool | None = None,
    bias: float = 0.0,
    dtype: np.dtype | type = np.float64,
    device: str = "cpu",
) -> DeltaSVM:
    """Load deltaSVM k-mer weights from a tab-separated file.

    The file format is one k-mer per line: ``<sequence>\\t<weight>`` or
    ``<sequence>\\t<revcomp>\\t<weight>`` (RC-collapsed, as in Lee 2015).

    For 3-column RC-collapsed files, both the forward and RC k-mer are
    populated in the weight table and ``include_rc`` defaults to False
    (RC is already represented). For 2-column files, ``include_rc``
    defaults to True.

    Args:
        path: Path to the deltaSVM weight file (plain text or gzip).
        l: Window length (l-mer size). Must match the model's L parameter.
        include_rc: Whether to score both strands. Defaults to False for
            3-column (RC-collapsed) files, True for 2-column files.
        bias: Optional bias term added to scores.
        dtype: Array dtype for weights.
        device: ``"cpu"`` (default), ``"cuda"``, ``"mlx"``, or ``"auto"``.

    Returns:
        A DeltaSVM instance.
    """
    path = Path(path)
    k = None
    weights: np.ndarray | None = None
    has_rc_column = False
    header_rc_false = False

    with _open_auto(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if line[0] == "#":
                if "include_rc=false" in line.lower():
                    header_rc_false = True
                continue

            parts = line.split("\t")
            if len(parts) == 1:
                parts = line.split()

            n_parts = len(parts)
            if n_parts == 3:
                kmer, revcomp, weight_str = parts
                has_rc_column = True
            elif n_parts == 2:
                kmer, weight_str = parts
                revcomp = None
            else:
                raise ValueError(
                    f"Line {line_num}: expected 2 or 3 columns, got: {line[:80]}"
                )

            idx = _parse_kmer_index(kmer)
            if idx < 0:
                if line_num == 1:
                    try:
                        float(weight_str)
                    except ValueError:
                        continue
                raise ValueError(
                    f"Line {line_num}: invalid bases in k-mer '{kmer.upper()}'"
                )

            klen = len(kmer)
            if k is None:
                k = klen
                if l < k:
                    raise ValueError(f"l ({l}) must be >= k ({k})")
                weights = np.zeros(4**k, dtype=dtype)
            elif klen != k:
                raise ValueError(
                    f"Line {line_num}: k-mer length {klen} != expected {k}"
                )

            w = float(weight_str)
            weights[idx] = w
            if revcomp is not None and len(revcomp) == k:
                rc_idx = _parse_kmer_index(revcomp)
                if rc_idx >= 0:
                    weights[rc_idx] = w

    if k is None or weights is None:
        raise ValueError("Empty weight file")

    if include_rc is None:
        include_rc = not (has_rc_column or header_rc_false)

    return DeltaSVM(weights, l, k, include_rc=include_rc, bias=bias, device=device)
