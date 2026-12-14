"""One-hot encoding, decoding, reverse complement, and validation.

One-hot encoding adapted from tangermeme (Schreiber 2025,
https://doi.org/10.1101/2025.08.08.669296).
"""

from __future__ import annotations

from functools import cache

import numba
import numpy as np

from gkmsvm.backend import get_array_module, is_mlx, to_cpu

BASES = "ACGT"

_OHE_MAPPING = np.full(256, -2, dtype=np.int8)
for _i, _b in enumerate(BASES):
    _OHE_MAPPING[ord(_b)] = _i
    _OHE_MAPPING[ord(_b.lower())] = _i
_OHE_MAPPING[ord("N")] = -1
_OHE_MAPPING[ord("n")] = -1


@numba.njit(cache=True)
def _fast_one_hot(out, seq, mapping, allow_n, allow_other):
    for i in range(len(seq)):
        idx = mapping[seq[i]]
        if idx >= 0:
            out[i, idx] = 1
        elif idx == -1:
            if not allow_n:
                raise ValueError("Invalid base in sequence (pass allow_n=True for N)")
        elif not allow_other:
            raise ValueError(
                "Invalid base in sequence (pass allow_other=True to read "
                "non-ACGTN letters as N)"
            )


def one_hot_encode(
    sequence: str,
    *,
    dtype: np.dtype | type = np.float32,
    allow_n: bool = False,
    allow_other: bool = False,
) -> np.ndarray:
    """Encode a DNA string to a [4, L] one-hot array.

    Channel order: A=0, C=1, G=2, T=3. Case-insensitive.

    Args:
        allow_n: If True, N bases encode as all-zero (no channel set), which
            the kernels score as A on the forward strand, as LS-GKM does.
            Other non-ACGT letters raise unless allow_other.
        allow_other: If True, any other letter (IUPAC codes, gaps, ...) encodes
            as N does, implying allow_n: LS-GKM reads every non-ACGT letter as A.
    """
    L = len(sequence)
    if L == 0:
        raise ValueError("Sequence must be non-empty")

    seq_bytes = np.frombuffer(bytearray(sequence, "ascii"), dtype=np.uint8)
    ohe = np.zeros((L, 4), dtype=np.int8)
    _fast_one_hot(ohe, seq_bytes, _OHE_MAPPING, allow_n or allow_other, allow_other)
    return ohe.T.astype(dtype, copy=False)


# Base codes: A=0, C=1, G=2, T=3; N (and other letters) mark as 4 and 5 here
# and are stored as A, as every kernel reads them (LS-GKM reads non-ACGT as A)
_CODE_MAPPING = np.full(256, 5, dtype=np.uint8)
for _i, _b in enumerate(BASES):
    _CODE_MAPPING[ord(_b)] = _i
    _CODE_MAPPING[ord(_b.lower())] = _i
_CODE_MAPPING[ord("N")] = 4
_CODE_MAPPING[ord("n")] = 4


@numba.njit(cache=True)
def _fast_codes(out, seq, mapping, allow_n, allow_other):
    for i in range(len(seq)):
        c = mapping[seq[i]]
        if c < 4:
            out[i] = c
            continue
        if c == 4:
            if not allow_n:
                raise ValueError("Invalid base in sequence (pass allow_n=True for N)")
        elif not allow_other:
            raise ValueError(
                "Invalid base in sequence (pass allow_other=True to read "
                "non-ACGTN letters as N)"
            )
        out[i] = 0


@numba.njit(parallel=True, cache=True)
def _fast_codes_batch(buf, offsets, out, mapping, allow_n, allow_other):
    """Parallel batch ASCII -> uint8 base codes into [B, L_max] out.

    Returns (err_code, n_other): err_code == 1 (disallowed N), 2 (disallowed
    non-ACGTN); n_other is the count of sequences containing non-ACGTN letters.
    """
    B = offsets.shape[0] - 1
    errs = np.zeros(B, dtype=np.int8)
    other_flags = np.zeros(B, dtype=np.int8)
    for b in numba.prange(B):
        s0 = offsets[b]
        s1 = offsets[b + 1]
        has_other = 0
        err = 0
        for j in range(s1 - s0):
            c = mapping[buf[s0 + j]]
            if c < 4:
                out[b, j] = c
            elif c == 4:
                if not allow_n:
                    err = 1
                    break
                out[b, j] = 0
            else:
                if not allow_other:
                    err = 2
                    break
                has_other = 1
                out[b, j] = 0
        errs[b] = err
        other_flags[b] = has_other
    first_err = 0
    n_other = 0
    for b in range(B):
        if first_err == 0 and errs[b] != 0:
            first_err = int(errs[b])
        n_other += int(other_flags[b])
    return first_err, n_other


def encode_codes_batch(
    sequences: list[str] | tuple[str, ...],
    *,
    allow_n: bool = False,
    allow_other: bool = False,
    return_other_count: bool = False,
):
    """Encode a list/tuple of DNA strings directly into ([B, L_max] uint8, lengths).

    Avoids per-sequence Python/Numba call overhead and intermediate arrays.
    When return_other_count=True, also returns the number of sequences
    containing non-ACGTN letters (counted in the same pass).
    """
    B = len(sequences)
    if B == 0:
        raise ValueError("Sequence list must be non-empty")
    lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=B)
    if (lengths == 0).any():
        raise ValueError("Sequence must be non-empty")
    L_max = int(lengths.max())
    offsets = np.empty(B + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    try:
        raw = "".join(sequences).encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "Invalid base in sequence (pass allow_other=True to read "
            "non-ACGTN letters as N)"
        ) from exc
    buf = np.frombuffer(raw, dtype=np.uint8)
    out = np.zeros((B, L_max), dtype=np.uint8)
    err, n_other = _fast_codes_batch(
        buf, offsets, out, _CODE_MAPPING, allow_n or allow_other, allow_other
    )
    if err == 1:
        raise ValueError("Invalid base in sequence (pass allow_n=True for N)")
    if err == 2:
        raise ValueError(
            "Invalid base in sequence (pass allow_other=True to read "
            "non-ACGTN letters as N)"
        )
    if return_other_count:
        return out, lengths, n_other
    return out, lengths


def encode_codes(
    sequence: str, *, allow_n: bool = False, allow_other: bool = False
) -> np.ndarray:
    """[L] uint8 base codes (A=0, C=1, G=2, T=3) of a DNA string, the form
    every kernel reads. N, and with allow_other any other letter, is stored
    as A: the kernels score it as A on the forward strand, as LS-GKM does.
    allow_n, allow_other as in one_hot_encode."""
    if len(sequence) == 0:
        raise ValueError("Sequence must be non-empty")
    seq_bytes = np.frombuffer(bytearray(sequence, "ascii"), dtype=np.uint8)
    out = np.empty(len(sequence), dtype=np.uint8)
    _fast_codes(out, seq_bytes, _CODE_MAPPING, allow_n or allow_other, allow_other)
    return out


@numba.njit(parallel=True, cache=True)
def _fast_one_hot_batch(buf, offsets, out, mapping, allow_n, allow_other):
    """Parallel batch ASCII -> [B, 4, L_max] int8 one-hot (N / other -> all-zero)."""
    B = offsets.shape[0] - 1
    errs = np.zeros(B, dtype=np.int8)
    for b in numba.prange(B):
        s0 = offsets[b]
        s1 = offsets[b + 1]
        err = 0
        for j in range(s1 - s0):
            idx = mapping[buf[s0 + j]]
            if idx >= 0:
                out[b, idx, j] = 1
            elif idx == -1:
                if not allow_n:
                    err = 1
                    break
            elif not allow_other:
                err = 2
                break
        errs[b] = err
    for b in range(B):
        if errs[b] != 0:
            return int(errs[b])
    return 0


def encode_one_hot_batch(
    sequences: list[str] | tuple[str, ...],
    *,
    dtype: np.dtype | type = np.float32,
    pad_value: float = 0.0,
    allow_n: bool = False,
    allow_other: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel batch ASCII -> ([B, 4, L_max] one-hot, [B] int64 lengths)."""
    B = len(sequences)
    if B == 0:
        raise ValueError("Sequence list must be non-empty")
    lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=B)
    if (lengths == 0).any():
        raise ValueError("Sequence must be non-empty")
    L_max = int(lengths.max())
    offsets = np.empty(B + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    try:
        raw = "".join(sequences).encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "Invalid base in sequence (pass allow_other=True to read "
            "non-ACGTN letters as N)"
        ) from exc
    buf = np.frombuffer(raw, dtype=np.uint8)
    out = np.zeros((B, 4, L_max), dtype=np.int8)
    err = _fast_one_hot_batch(
        buf, offsets, out, _OHE_MAPPING, allow_n or allow_other, allow_other
    )
    if err == 1:
        raise ValueError("Invalid base in sequence (pass allow_n=True for N)")
    if err == 2:
        raise ValueError(
            "Invalid base in sequence (pass allow_other=True to read "
            "non-ACGTN letters as N)"
        )
    if pad_value != 0.0:
        out_f = out.astype(dtype, copy=False)
        for b in range(B):
            if lengths[b] < L_max:
                out_f[b, :, lengths[b] :] = pad_value
        return out_f, lengths
    return out.astype(dtype, copy=False), lengths


@numba.njit(parallel=True, cache=True)
def _ohe_to_codes_cpu(x):
    """Fast [B, 4, L] -> [B, L] uint8 argmax with zero int64 temporary."""
    B, _, L = x.shape
    out = np.empty((B, L), dtype=np.uint8)
    for b in numba.prange(B):
        for i in range(L):
            best_v = x[b, 0, i]
            best_c = np.uint8(0)
            v1 = x[b, 1, i]
            if v1 > best_v:
                best_v = v1
                best_c = np.uint8(1)
            v2 = x[b, 2, i]
            if v2 > best_v:
                best_v = v2
                best_c = np.uint8(2)
            if x[b, 3, i] > best_v:
                best_c = np.uint8(3)
            out[b, i] = best_c
    return out


_OHE_TO_CODES_CUDA = r"""
extern "C" __global__ void ohe_to_codes(
    const VAL_T* __restrict__ x, unsigned char* __restrict__ out, int B, int L)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * L;
    if (idx >= total) return;
    int b = (int)(idx / L);
    int i = (int)(idx - (long long)b * L);
    long long base = (long long)b * 4 * L + i;
    VAL_T best_v = x[base];
    unsigned char best_c = 0;
    VAL_T v1 = x[base + L];
    if (v1 > best_v) { best_v = v1; best_c = 1; }
    VAL_T v2 = x[base + 2LL * L];
    if (v2 > best_v) { best_v = v2; best_c = 2; }
    if (x[base + 3LL * L] > best_v) best_c = 3;
    out[idx] = best_c;
}
"""

_CUDA_VAL_TYPES = {
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int32): "int",
}


@cache
def _ohe_to_codes_cuda_kernel(c_type: str):
    import cupy as cp

    return cp.RawKernel(_OHE_TO_CODES_CUDA.replace("VAL_T", c_type), "ohe_to_codes")


@numba.njit(parallel=True, cache=True)
def _pack_2bit_cpu(codes):
    """Pack [B, L] uint8 base codes (0..3) into [B, ceil(L/4)] uint8 (4 bases/byte)."""
    B, L = codes.shape
    n_bytes = (L + 3) >> 2
    out = np.zeros((B, n_bytes), dtype=np.uint8)
    for b in numba.prange(B):
        for j in range(n_bytes):
            p = j << 2
            byte = np.uint8(codes[b, p] & 3)
            if p + 1 < L:
                byte |= np.uint8((codes[b, p + 1] & 3) << 2)
            if p + 2 < L:
                byte |= np.uint8((codes[b, p + 2] & 3) << 4)
            if p + 3 < L:
                byte |= np.uint8((codes[b, p + 3] & 3) << 6)
            out[b, j] = byte
    return out


@numba.njit(parallel=True, cache=True)
def _unpack_2bit_cpu(packed, L):
    """Unpack [B, ceil(L/4)] uint8 2-bit codes back into [B, L] uint8."""
    B = packed.shape[0]
    out = np.empty((B, L), dtype=np.uint8)
    for b in numba.prange(B):
        for i in range(L):
            out[b, i] = (packed[b, i >> 2] >> np.uint8((i & 3) << 1)) & np.uint8(3)
    return out


def pack_2bit(codes: np.ndarray) -> np.ndarray:
    """Pack [B, L] uint8 base codes (0..3) into [B, ceil(L/4)] uint8 (4 bases/byte)."""
    codes = np.ascontiguousarray(to_cpu(codes), dtype=np.uint8)
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D [B, L] base codes, got shape {list(codes.shape)}")
    return _pack_2bit_cpu(codes)


def unpack_2bit(packed: np.ndarray, length: int) -> np.ndarray:
    """Unpack [B, ceil(length/4)] 2-bit packed bytes into [B, length] uint8 base codes."""
    packed = np.ascontiguousarray(to_cpu(packed), dtype=np.uint8)
    if packed.ndim != 2:
        raise ValueError(f"Expected 2D packed array, got shape {list(packed.shape)}")
    return _unpack_2bit_cpu(packed, int(length))


def to_codes(x):
    """[B, L] uint8 base codes of a [B, 4, L] one-hot batch, on x's device.

    N (an all-zero column) becomes A, as the kernels read it. A [B, L]
    integer array is taken as codes already.
    """
    xp = get_array_module(x)
    if x.ndim == 2:
        if str(x.dtype) == "uint8":
            return x
        if not any(t in str(x.dtype) for t in ("int", "bool")):
            raise ValueError(f"[B, L] base codes must be integers, got {x.dtype}")
        return x.astype(xp.uint8)
    if x.ndim != 3 or x.shape[1] != 4:
        raise ValueError(
            f"expected a [B, 4, L] one-hot array or [B, L] base codes, got "
            f"{list(x.shape)}"
        )
    if xp is np:
        if x.size == 0:
            return np.empty((x.shape[0], x.shape[2]), dtype=np.uint8)
        return _ohe_to_codes_cpu(x)
    if is_mlx(x):
        # Read on the host (unified memory, no copy): every consumer packs the
        # codes there, so an argmax launched on the GPU would only be waited on
        import mlx.core as mx

        mx.eval(x)
        arr = np.asarray(x)
        if arr.size == 0:
            return mx.zeros((arr.shape[0], arr.shape[2]), dtype=mx.uint8)
        return mx.array(_ohe_to_codes_cpu(arr))
    c_type = _CUDA_VAL_TYPES.get(np.dtype(x.dtype))
    if c_type is not None:
        x_c = xp.ascontiguousarray(x)
        B, _, L = x_c.shape
        out = xp.empty((B, L), dtype=xp.uint8)
        total = B * L
        if total > 0:
            block = 256
            grid = (total + block - 1) // block
            _ohe_to_codes_cuda_kernel(c_type)(
                (grid,), (block,), (x_c, out, np.int32(B), np.int32(L))
            )
        return out
    return xp.argmax(x, axis=1).astype(xp.uint8)


def codes_to_one_hot(codes, dtype=np.float32):
    """[B, 4, L] one-hot of [B, L] base codes, on codes' device."""
    xp = get_array_module(codes)
    if is_mlx(codes):  # MLX takes its own dtypes
        dtype = getattr(xp, np.dtype(dtype).name)
    return (codes[:, None, :] == xp.arange(4, dtype=xp.uint8)[None, :, None]).astype(
        dtype
    )


def decode_codes(codes) -> str:
    """DNA string of [L] base codes."""
    return np.frombuffer(b"ACGT", dtype=np.uint8)[to_cpu(codes)].tobytes().decode()


def one_hot_decode(arr: np.ndarray) -> str:
    """Decode a [4, L] one-hot array to a DNA string."""
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError(f"Expected shape [4, L], got {list(arr.shape)}")
    indices = np.argmax(to_cpu(arr), axis=0)
    return "".join(BASES[i] for i in indices)


def reverse_complement(arr: np.ndarray) -> np.ndarray:
    """Reverse complement a one-hot DNA array.

    Works on [4, L] or [B, 4, L]. Flips channel order (A<->T, C<->G)
    and reverses the sequence dimension.
    """
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got {arr.ndim}D")
    if arr.shape[-2] != 4:
        raise ValueError(f"Channel dimension must be 4, got {arr.shape[-2]}")
    xp = get_array_module(arr)
    return xp.ascontiguousarray(xp.flip(xp.flip(arr, axis=-2), axis=-1))


def validate(arr: np.ndarray) -> None:
    """Validate that an array is a proper one-hot DNA encoding.

    Checks shape [..., 4, L], each position sums to 1.0, and each position
    has exactly one nonzero entry. Raises ValueError on failure.
    """
    if arr.shape[-2] != 4:
        raise ValueError(f"Channel dimension must be 4, got {arr.shape[-2]}")
    xp = get_array_module(arr)
    sums = arr.sum(axis=-2)
    if not xp.allclose(sums, xp.ones_like(sums)):
        raise ValueError("Each position must sum to 1.0")
    nonzero_per_pos = (arr != 0).sum(axis=-2)
    if not (nonzero_per_pos == 1).all():
        raise ValueError("Each position must have exactly one nonzero entry")


def encode_batch(
    sequences: list[str],
    *,
    dtype: np.dtype | type = np.float32,
    pad_value: float = 0.0,
    allow_n: bool = False,
    allow_other: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode multiple DNA sequences into a padded batch.

    allow_n, allow_other: as in one_hot_encode.

    Returns:
        arrays: [B, 4, L_max] one-hot array, padded with pad_value.
        mask: [B, L_max] boolean array, True at valid positions.
    """
    batch, lengths = encode_one_hot_batch(
        sequences,
        dtype=dtype,
        pad_value=pad_value,
        allow_n=allow_n,
        allow_other=allow_other,
    )
    L_max = batch.shape[2]
    mask = np.arange(L_max)[None, :] < lengths[:, None]
    return batch, mask


def center_crop(seqs, length: int, names=None):
    """Center-crop sequences to length bp (the window starts at (L - length) // 2).

    seqs: DNA strings, [4, L] arrays, or a [B, 4, L] array. Returns the same
    kind (a list for list input). Sequences shorter than length can't be
    cropped (there are no flanks to extend from): ValueError naming them
    (names, else their indices); extract windows from the genome instead
    (``fasta.extract_loci``) or keep each length (``lengths=``).
    """
    if not isinstance(seqs, (list, tuple)):
        L = seqs.shape[-1]
        if L < length:
            raise ValueError(f"sequences are {L} bp, shorter than length {length}")
        start = (L - length) // 2
        return seqs[..., start : start + length]
    lens = [len(s) if isinstance(s, str) else s.shape[-1] for s in seqs]
    short = [i for i, n in enumerate(lens) if n < length]
    if short:
        label = [str(names[i]) if names is not None else str(i) for i in short[:5]]
        more = f" and {len(short) - 5} more" if len(short) > 5 else ""
        raise ValueError(
            f"{len(short)} sequences are shorter than {length} bp and can't be "
            f"center-cropped: {', '.join(label)}{more}"
        )
    out = []
    for s, n in zip(seqs, lens):
        start = (n - length) // 2
        out.append(
            s[start : start + length]
            if isinstance(s, str)
            else s[..., start : start + length]
        )
    return out
