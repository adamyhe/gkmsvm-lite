"""Exact l-mer weight table for prediction with non-RBF gkm kernels.

For -t 0, -t 1, -t 2 and -t 4 the decision value is linear in the query's windows
apart from the query's own normalization:

    f(x) = sum_i wt_i w(x_i) / sqrt(K_raw(x, x)) + b
    w(u) = sum_sv c_sv * K_raw(u, sv),   c_sv = alpha_sv / sqrt(K_raw(sv, sv))

(c_sv = alpha_sv without normalization), where u is an l-mer, K_raw(u, sv)
counts the SV's reverse complement when the kernel does, and wt_i is the
query window's weight (1 except for -t 4, kernels/weighted.py). So
prediction costs W table lookups plus the query self-kernel, independent of
the SV count.

The table is built without touching window pairs. Let V[v] = sum of c_sv
(times the window's weight) over every occurrence of l-mer v in an SV (and
its RC). Since the pair weight g(u, v) = table[m(u ^ v)] depends only on the
2-bit Hamming weight m(u ^ v), w(u) = sum_v V[v] g(u ^ v) is a single XOR
convolution over (Z_2)^(2l). With the radix-4 Walsh-Hadamard transform H
(H H = 4^l I), H(g) is radial in the 2-bit Hamming weight and given in closed
form by quaternary Krawtchouk polynomials (O(l^2)), so

    w = H(H(V) * H(g) / 4^l)

costs two in-place WHT passes over V (O(l 4^l), independent of SVs and d),
and applies to every mismatch-table kernel with l <= MAX_TABLE_L (including
-t 0 without d, -t 1, and d > 3).
"""

from __future__ import annotations

from math import comb

import numpy as np
from numba import njit, prange

from gkmsvm.kernels.primitives import _popcount

# 4^12 float64 = 128 MB; larger l falls back to the kernel path
MAX_TABLE_L = 12


@njit(parallel=True, cache=True)
def _wht4(a, l):
    """In-place unnormalized Walsh-Hadamard transform of a [4^l], one radix-4
    pass per 2-bit digit."""
    n = a.shape[0]
    h = 1
    for _ in range(l):
        for j in prange(n // 4):
            i = (j // h) * 4 * h + j % h
            a0, a1, a2, a3 = a[i], a[i + h], a[i + 2 * h], a[i + 3 * h]
            s01, d01, s23, d23 = a0 + a1, a0 - a1, a2 + a3, a2 - a3
            a[i] = s01 + s23
            a[i + h] = d01 + d23
            a[i + 2 * h] = s01 - s23
            a[i + 3 * h] = d01 - d23
        h *= 4


def _krawtchouk_spectrum(table: np.ndarray, l: int) -> np.ndarray:
    """WHT eigenvalues hat_g[r] / 4^l (r = 0..l) of g(z) = table[m(z)].

    For each 2-bit digit, summing the Walsh character chi_y(x) over x in
    {1, 2, 3} gives +3 when y == 0 and -1 when y != 0, so the WHT of
    [m(z) == m] at y depends only on r = m(y) and equals the quaternary
    Krawtchouk polynomial sum_j (-1)^j 3^(m-j) C(r, j) C(l-r, m-j).
    """
    t = np.asarray(table, dtype=np.float64)
    scale = 1.0 / (4**l)
    hat = np.zeros(l + 1, dtype=np.float64)
    for r in range(l + 1):
        acc = 0.0
        for m in range(min(l + 1, len(t))):
            tm = float(t[m])
            if tm == 0.0:
                continue
            km = 0.0
            for j in range(max(0, m - (l - r)), min(m, r) + 1):
                term = comb(r, j) * comb(l - r, m - j) * (3 ** (m - j))
                km += -term if (j & 1) else term
            acc += tm * km
        hat[r] = acc * scale
    return hat


@njit(parallel=True, cache=True)
def _apply_radial_spectrum(fv, hat):
    """In-place multiply fv[z] *= hat[m(z)], where m(z) is the count of
    non-zero 2-bit digits in z."""
    n = fv.shape[0]
    for z in prange(n):
        u = np.uint32(z)
        r = _popcount(((u >> np.uint32(1)) | u) & np.uint32(0x55555555))
        fv[z] *= hat[r]


@njit(parallel=True, cache=True)
def _zero_array(a):
    """Zero a float64 array in parallel (first-touch across threads)."""
    for i in prange(a.shape[0]):
        a[i] = 0.0


@njit(cache=True)
def _accum_unweighted(V, packed, coef, n):
    """Accumulate V[k] += coef[s] for each valid packed window k < n."""
    S, W = packed.shape
    lim = np.uint32(n)
    for s in range(S):
        c = coef[s]
        for i in range(W):
            k = packed[s, i]
            if k < lim:
                V[k] += c


@njit(cache=True)
def _accum_weighted(V, packed, coef, wx, n):
    """Accumulate V[k] += coef[s] * wx[row, i] for each valid packed window k < n."""
    S, W = packed.shape
    lim = np.uint32(n)
    w_multi = wx.shape[0] > 1
    for s in range(S):
        c = coef[s]
        wr = s if w_multi else 0
        for i in range(W):
            k = packed[s, i]
            if k < lim:
                V[k] += c * wx[wr, i]


def sv_lmer_weights(kernel, sv_packed, sv_rc_packed, sv_weights) -> np.ndarray:
    """V [4^l] float64: V[v] = sum_sv c_sv (window-weighted occurrences of l-mer v
    in the SV's forward windows and, with sv_rc_packed, its RC ones), from
    packed SV windows on CPU and sv_weights [S] c_sv."""
    n = 4**kernel.l
    coef = np.ascontiguousarray(sv_weights, dtype=np.float64)
    # Window weights follow each SV's own windows; an RC window carries the
    # weight of the forward window it came from (row_weights, rc=True). PAD
    # (past a shorter SV's windows) is left out (k >= n).
    V = np.empty(n, dtype=np.float64)
    _zero_array(V)
    blocks = [(sv_packed, False)] + (
        [(sv_rc_packed, True)] if sv_rc_packed is not None else []
    )
    for packed, rc in blocks:
        packed = np.ascontiguousarray(packed, dtype=np.uint32)
        w = kernel.row_weights(packed, rc=rc)
        if w is None:
            _accum_unweighted(V, packed, coef, n)
        else:
            _accum_weighted(V, packed, coef, np.ascontiguousarray(w, dtype=np.uint8), n)
    return V


def build_lmer_table(kernel, sv_packed, sv_rc_packed, sv_weights) -> np.ndarray | None:
    """Table w over all 4^l packed l-mers, or None if the kernel has no table.

    sv_packed, sv_rc_packed: [S, W] uint32 packed SV windows (forward and RC;
        sv_rc_packed is None when the kernel has no RC term).
    sv_weights: [S] c_sv as above.
    """
    l = kernel.l
    table = getattr(kernel, "_mismatch_table", None)
    if l > MAX_TABLE_L or table is None:
        return None
    fv = sv_lmer_weights(kernel, sv_packed, sv_rc_packed, sv_weights)
    hat = _krawtchouk_spectrum(table, l)
    _wht4(fv, l)
    _apply_radial_spectrum(fv, hat)
    _wht4(fv, l)
    return fv
