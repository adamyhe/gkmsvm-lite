"""-t 0 (gkm_cnt): DirectGkmKernel, the base class of the count-table kernels
(esttrunc -t 1/-t 2, weighted -t 4/-t 5), and its numba loops: brute-force
pairs, self-kernels, and the mutant self-kernels ISM needs. The CUDA and Metal
versions are in direct_gpu.py."""

from __future__ import annotations

from math import comb

import numpy as np
from numba import njit, prange

from gkmsvm.kernels.direct_gpu import (
    _fused_pairwise_packed_gpu,
    _fused_pairwise_packed_mlx,
    _mutant_diag_device,
    _self_diag_device,
)
from gkmsvm.kernels.packed import PackedGkmKernel, device_of
from gkmsvm.kernels.primitives import _counts, _packed_mismatches, _rc_window, _spans


@njit(parallel=True, cache=True, fastmath=True)
def _fused_pairwise_packed_numba(bx, by, table, l, min_matches):
    """Fused pairwise using packed uint32 comparison with min-matches skip;
    PAD windows (rows of shorter sequences) are skipped."""
    B = bx.shape[0]
    S = by.shape[0]
    sx, sy = _spans(bx), _spans(by)
    result = np.empty((B, S), dtype=np.float64)
    for idx in prange(B * S):
        b = idx // S
        s = idx % S
        acc = 0.0
        for i in range(sx[b, 0], sx[b, 1]):
            bx_val = bx[b, i]
            for j in range(sy[s, 0], sy[s, 1]):
                matches = l - _packed_mismatches(bx_val, by[s, j])
                if matches >= min_matches:
                    acc += table[l - matches]
        result[b, s] = acc
    return result


@njit(inline="always")
def _g(u, v, table):
    """Pair weight table[mismatch count]. Branch-free: zero past the cutoff."""
    return table[_packed_mismatches(u, v)]


@njit(inline="always")
def _block_sum(a, c, symmetric, table):
    """sum over i, j of g(a[i], c[j]); for a symmetric matrix only pairs j >= i are visited.

    Rows go in blocks of 4 so that each pass over c serves four rows (a loop
    pass, not a pair, is the cost on short rows).
    """
    W = a.shape[0]
    diag = 0.0  # j == i, symmetric only
    off = 0.0  # j > i when symmetric, every j otherwise
    i0 = 0
    while i0 < W:
        n = min(4, W - i0)
        if n == 4 and not symmetric:
            u0, u1, u2, u3 = a[i0], a[i0 + 1], a[i0 + 2], a[i0 + 3]
            for j in range(W):
                v = c[j]
                off += (
                    _g(u0, v, table)
                    + _g(u1, v, table)
                    + _g(u2, v, table)
                    + _g(u3, v, table)
                )
        elif n == 4:
            u0, u1, u2, u3 = a[i0], a[i0 + 1], a[i0 + 2], a[i0 + 3]
            diag += (
                _g(u0, c[i0], table)
                + _g(u1, c[i0 + 1], table)
                + _g(u2, c[i0 + 2], table)
                + _g(u3, c[i0 + 3], table)
            )
            off += (
                _g(u0, c[i0 + 1], table)
                + _g(u0, c[i0 + 2], table)
                + _g(u0, c[i0 + 3], table)
                + _g(u1, c[i0 + 2], table)
                + _g(u1, c[i0 + 3], table)
                + _g(u2, c[i0 + 3], table)
            )
            for j in range(i0 + 4, W):
                v = c[j]
                off += (
                    _g(u0, v, table)
                    + _g(u1, v, table)
                    + _g(u2, v, table)
                    + _g(u3, v, table)
                )
        else:
            for i in range(i0, W):
                for j in range(i if symmetric else 0, W):
                    if symmetric and j == i:
                        diag += _g(a[i], c[j], table)
                    else:
                        off += _g(a[i], c[j], table)
        i0 += n
    return diag + 2.0 * off if symmetric else off


@njit(parallel=True, cache=True, fastmath=True)
def _self_diagonal_packed_numba(bx, bx_rc, table, l):
    """K_raw(x, x) [B] from packed forward windows and optional RC windows.

    Both blocks are symmetric, so each unordered pair is visited once: the
    forward block as (i, j), the RC block as (i, W-1-j), since its column j is
    rc(window W-1-j). A row whose RC block isn't the reverse complement of its
    forward one visits every RC pair. A padded row (a shorter sequence) is
    its first n windows, and its RC block reversed, whose pads come last too.
    """
    B, W = bx.shape
    has_rc = bx_rc.shape[1] > 0
    counts = _counts(bx)
    result = np.empty(B, dtype=np.float64)
    for b in prange(B):
        n = counts[b]
        fwd = bx[b, :n]
        acc = _block_sum(fwd, fwd, True, table)
        if has_rc:
            # RC windows in forward order: rev[k] = rc(fwd[k]) when paired
            rev = np.empty(n, dtype=np.uint32)
            paired = True
            for k in range(n):
                rk = bx_rc[b, W - 1 - k]
                rev[k] = rk
                if paired and rk != _rc_window(fwd[k], l):
                    paired = False
            acc += _block_sum(fwd, rev, paired, table)
        result[b] = acc
    return result


@njit(inline="always")
def _one_side_delta(u, shift, a, c, a_s, a_e, d_up, d_dn):
    """Single-popcount delta over j outside [a_s, a_e) when u changes at shift
    from base a to any base v != a. Returns (d_all, d0, d1, d2, d3)."""
    d_all = 0.0
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    n = c.shape[0]
    for j in range(a_s):
        cj = c[j]
        m = _packed_mismatches(u, cj)
        base = (cj >> shift) & np.uint32(3)
        if base == a:
            d_all += d_up[m]
        elif base == np.uint32(0):
            d0 += d_dn[m]
        elif base == np.uint32(1):
            d1 += d_dn[m]
        elif base == np.uint32(2):
            d2 += d_dn[m]
        else:
            d3 += d_dn[m]
    for j in range(a_e, n):
        cj = c[j]
        m = _packed_mismatches(u, cj)
        base = (cj >> shift) & np.uint32(3)
        if base == a:
            d_all += d_up[m]
        elif base == np.uint32(0):
            d0 += d_dn[m]
        elif base == np.uint32(1):
            d1 += d_dn[m]
        elif base == np.uint32(2):
            d2 += d_dn[m]
        else:
            d3 += d_dn[m]
    return d_all, d0, d1, d2, d3


@njit(inline="always")
def _one_side_delta_rev(u, shift, a, rc_row, W, n, a_s, a_e, d_up, d_dn):
    """Same as _one_side_delta against r[k] = rc_row[W - 1 - k] for k outside [a_s, a_e)."""
    d_all = 0.0
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    for k in range(a_s):
        rk = rc_row[W - 1 - k]
        m = _packed_mismatches(u, rk)
        base = (rk >> shift) & np.uint32(3)
        if base == a:
            d_all += d_up[m]
        elif base == np.uint32(0):
            d0 += d_dn[m]
        elif base == np.uint32(1):
            d1 += d_dn[m]
        elif base == np.uint32(2):
            d2 += d_dn[m]
        else:
            d3 += d_dn[m]
    for k in range(a_e, n):
        rk = rc_row[W - 1 - k]
        m = _packed_mismatches(u, rk)
        base = (rk >> shift) & np.uint32(3)
        if base == a:
            d_all += d_up[m]
        elif base == np.uint32(0):
            d0 += d_dn[m]
        elif base == np.uint32(1):
            d1 += d_dn[m]
        elif base == np.uint32(2):
            d2 += d_dn[m]
        else:
            d3 += d_dn[m]
    return d_all, d0, d1, d2, d3


@njit(parallel=True, cache=True, fastmath=True)
def _mutant_diag_numba(fwd, rc, diag, table, l, L):
    """K_raw(mutant, mutant) [4, L, B] via symmetry and single-popcount deltas.

    For unchanged partner windows, changing base a at slot s to v != a shifts
    the mismatch count by +1 when the partner matched a and by -1 only when v
    equals the partner's base, so all 3 mutant bases share one popcount per
    unordered pair. Paired rows (no N bases) exploit symmetry on the RC block
    too; unpaired rows evaluate both RC off-blocks explicitly.
    """
    B, W = fwd.shape
    has_rc = rc.shape[1] > 0
    counts = _counts(fwd)
    paired = np.ones(B, dtype=np.bool_)
    if has_rc:
        for b in prange(B):
            n = counts[b]
            ok = True
            for k in range(n):
                if rc[b, W - 1 - k] != _rc_window(fwd[b, k], l):
                    ok = False
                    break
            paired[b] = ok
    d_up = np.zeros(l + 1, dtype=np.float64)
    d_dn = np.zeros(l + 1, dtype=np.float64)
    for m in range(l):
        d_up[m] = table[m + 1] - table[m]
    for m in range(1, l + 1):
        d_dn[m] = table[m - 1] - table[m]
    out = np.empty((4, L, B), dtype=np.float64)
    for item in prange(L * B):
        p, b = item // B, item % B
        n = counts[b]
        a_s, a_e = max(0, p - l + 1), min(p + 1, n)
        if a_s >= a_e:
            db = diag[b]
            out[0, p, b] = db
            out[1, p, b] = db
            out[2, p, b] = db
            out[3, p, b] = db
            continue
        f = fwd[b, :n]
        t0 = 0.0
        t1 = 0.0
        t2 = 0.0
        t3 = 0.0
        # Forward block: 2 * (I x ~I) + 2 * upper_strict(I x I)
        for i in range(a_s, a_e):
            u = f[i]
            sh_i = np.uint32(2 * (p - i))
            a = (u >> sh_i) & np.uint32(3)
            da, d0, d1, d2, d3 = _one_side_delta(u, sh_i, a, f, a_s, a_e, d_up, d_dn)
            if a != np.uint32(0):
                t0 += 2.0 * (da + d0)
            if a != np.uint32(1):
                t1 += 2.0 * (da + d1)
            if a != np.uint32(2):
                t2 += 2.0 * (da + d2)
            if a != np.uint32(3):
                t3 += 2.0 * (da + d3)
            cl_i = u & ~(np.uint32(3) << sh_i)
            for j in range(i + 1, a_e):
                uj = f[j]
                sh_j = np.uint32(2 * (p - j))
                cl_j = uj & ~(np.uint32(3) << sh_j)
                old_val = table[_packed_mismatches(u, uj)]
                t0 += 2.0 * (
                    table[_packed_mismatches(cl_i, cl_j)] - old_val
                )
                t1 += 2.0 * (
                    table[
                        _packed_mismatches(
                            cl_i | (np.uint32(1) << sh_i), cl_j | (np.uint32(1) << sh_j)
                        )
                    ]
                    - old_val
                )
                t2 += 2.0 * (
                    table[
                        _packed_mismatches(
                            cl_i | (np.uint32(2) << sh_i), cl_j | (np.uint32(2) << sh_j)
                        )
                    ]
                    - old_val
                )
                t3 += 2.0 * (
                    table[
                        _packed_mismatches(
                            cl_i | (np.uint32(3) << sh_i), cl_j | (np.uint32(3) << sh_j)
                        )
                    ]
                    - old_val
                )
        if has_rc:
            rc_row = rc[b]
            is_paired = paired[b]
            rc_mul = 2.0 if is_paired else 1.0
            for i in range(a_s, a_e):
                u = f[i]
                sh_i = np.uint32(2 * (p - i))
                a = (u >> sh_i) & np.uint32(3)
                da, d0, d1, d2, d3 = _one_side_delta_rev(
                    u, sh_i, a, rc_row, W, n, a_s, a_e, d_up, d_dn
                )
                if a != np.uint32(0):
                    t0 += rc_mul * (da + d0)
                if a != np.uint32(1):
                    t1 += rc_mul * (da + d1)
                if a != np.uint32(2):
                    t2 += rc_mul * (da + d2)
                if a != np.uint32(3):
                    t3 += rc_mul * (da + d3)
                cl_i = u & ~(np.uint32(3) << sh_i)
                k_start = i if is_paired else a_s
                for k in range(k_start, a_e):
                    rk = rc_row[W - 1 - k]
                    sh_k = np.uint32(2 * (l - 1 - (p - k)))
                    cl_k = rk & ~(np.uint32(3) << sh_k)
                    old_val = table[_packed_mismatches(u, rk)]
                    mul = 2.0 if (is_paired and k > i) else 1.0
                    t0 += mul * (
                        table[
                            _packed_mismatches(
                                cl_i, cl_k | (np.uint32(3) << sh_k)
                            )
                        ]
                        - old_val
                    )
                    t1 += mul * (
                        table[
                            _packed_mismatches(
                                cl_i | (np.uint32(1) << sh_i),
                                cl_k | (np.uint32(2) << sh_k),
                            )
                        ]
                        - old_val
                    )
                    t2 += mul * (
                        table[
                            _packed_mismatches(
                                cl_i | (np.uint32(2) << sh_i),
                                cl_k | (np.uint32(1) << sh_k),
                            )
                        ]
                        - old_val
                    )
                    t3 += mul * (
                        table[
                            _packed_mismatches(
                                cl_i | (np.uint32(3) << sh_i), cl_k
                            )
                        ]
                        - old_val
                    )
            if not is_paired:
                for k in range(a_s, a_e):
                    rk = rc_row[W - 1 - k]
                    sh_k = np.uint32(2 * (l - 1 - (p - k)))
                    ar = (rk >> sh_k) & np.uint32(3)
                    da, d0, d1, d2, d3 = _one_side_delta(
                        rk, sh_k, ar, f, a_s, a_e, d_up, d_dn
                    )
                    if ar != np.uint32(3):
                        t0 += da + d3
                    if ar != np.uint32(2):
                        t1 += da + d2
                    if ar != np.uint32(1):
                        t2 += da + d1
                    if ar != np.uint32(0):
                        t3 += da + d0
        db = diag[b]
        out[0, p, b] = db + t0
        out[1, p, b] = db + t1
        out[2, p, b] = db + t2
        out[3, p, b] = db + t3
    return out


# ---------------------------------------------------------------------------
# Kernel class
# ---------------------------------------------------------------------------


class DirectGkmKernel(PackedGkmKernel):
    """Direct gapped k-mer kernel (LS-GKM -t 0 / gkm_cnt).

    For window length l and k informative positions, two windows differing
    in m positions share C(l-m, k) gapped k-mer features. The kernel sums
    these shared features over all pairs of windows from the two sequences.

    d: pairs with more than d mismatches count 0, as in LS-GKM, whose
    search visits only pairs within d mismatches for every kernel type
    (default 3, which drops m = 4 at l = 11, k = 7). None counts every
    pair (the full gapped k-mer count).
    """

    def __init__(
        self,
        l: int,
        k: int,
        *,
        d: int | None = None,
        normalize: bool = True,
        include_rc: bool = True,
    ):
        super().__init__(l, k, normalize=normalize, include_rc=include_rc)
        self.d = d
        self._mismatch_table = np.array(
            [
                comb(l - m, k) if l - m >= k and (d is None or m <= d) else 0
                for m in range(l + 1)
            ],
            dtype=np.float64,
        )
        self._min_matches = self._get_min_matches()

    def _join_plan(self):
        """Mask plan for this kernel's table, or None without a mismatch cutoff."""
        from gkmsvm.kernels.masked import mask_plan

        return mask_plan(tuple(self._mismatch_table), self.l, self._min_matches)

    def _get_min_matches(self) -> int:
        """Minimum match count that yields a non-zero table entry."""
        for m in range(len(self._mismatch_table) - 1, -1, -1):
            if self._mismatch_table[m] != 0.0:
                return self.l - m
        return self.l + 1

    def _brute(self, bx, by, dev):
        args = (self._mismatch_table, self.l, self._min_matches)
        if dev == "cpu":
            return _fused_pairwise_packed_numba(
                np.ascontiguousarray(bx), np.ascontiguousarray(by), *args
            )
        if dev == "cuda":
            return _fused_pairwise_packed_gpu(bx, by, *args)
        return _fused_pairwise_packed_mlx(bx, by, *args)

    def raw_diag_mutants(self, bx, bx_rc, new, new_rc, diag, *, L=None):
        """See PackedGkmKernel.raw_diag_mutants; only pairs touching a changed
        window are visited, with symmetry and single-popcount deltas."""
        if L is None:
            L = new.shape[1] if new is not None else bx.shape[1] + self.l - 1
        w = self.row_weights(bx)
        if device_of(bx) != "cpu":
            return _mutant_diag_device(
                bx, bx_rc, diag, w, self._mismatch_table, self.l, L
            )
        B = bx.shape[0]
        rc = (
            np.zeros((B, 0), np.uint32)
            if bx_rc is None
            else np.ascontiguousarray(bx_rc)
        )
        args = (
            np.ascontiguousarray(bx),
            rc,
            np.asarray(diag, dtype=np.float64),
        )
        return self._mutant_diag_cpu(args, w, L)

    def _mutant_diag_cpu(self, args, w, L):
        """raw_diag_mutants on CPU: args (bx, bx_rc, diag); w the rows' window
        weights (None here)."""
        return _mutant_diag_numba(*args, self._mismatch_table, self.l, L)

    def raw_diag_packed(self, bx, bx_rc=None):
        """K_raw(x, x) [B]: each row's windows against themselves (and its RC)."""
        dev = device_of(bx)
        w = self.row_weights(bx)
        if dev != "cpu":
            return _self_diag_device(bx, bx_rc, w, self._mismatch_table, self.l)
        fwd = np.ascontiguousarray(bx)
        rc = (
            np.empty((fwd.shape[0], 0), dtype=np.uint32)
            if bx_rc is None
            else np.ascontiguousarray(bx_rc)
        )
        return self._self_diag_cpu(fwd, rc, w)

    def _self_diag_cpu(self, fwd, rc, w):
        return _self_diagonal_packed_numba(fwd, rc, self._mismatch_table, self.l)
