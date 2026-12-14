from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
from numba import njit, prange

from gkmsvm.backend import (
    DeviceModel,
    float_dtype,
    get_array_module,
    is_mlx,
    to_cpu,
)
from gkmsvm.inputs import (
    _allele_arrays,
    _joint_lengths,
    _nan_rows,
    _progress,
    _rows,
    _short_rows,
    _uniform_or_lengths,
    as_batch,
)
from gkmsvm.kernels.direct import DirectGkmKernel
from gkmsvm.kernels.esttrunc import EstTruncGkmKernel
from gkmsvm.kernels.packed import (
    PAD_WINDOW,
    PackedGkmKernel,
    is_padded,
)
from gkmsvm.kernels.primitives import _packed_mismatches, _rc_window
from gkmsvm.kernels.rbf import RbfGkmKernel, RbfKernel
from gkmsvm.kernels.weighted import (
    CenterWeightedGkmKernel,
    CenterWeightedRbfGkmKernel,
)

if TYPE_CHECKING:
    from gkmsvm.deltasvm import DeltaSVM


_PAD = PAD_WINDOW


@njit(parallel=True, cache=True)
def _table_raw_cpu(packed, wx, table):
    """[B] sum of table[packed[b, i]] * wx over non-PAD windows (fused)."""
    B, W = packed.shape
    weighted = wx.shape[0] > 0
    wx_multi = wx.shape[0] > 1
    out = np.empty(B, dtype=np.float64)
    for b in prange(B):
        acc = 0.0
        if weighted:
            wrow = wx[np.int64(b) if wx_multi else np.int64(0)]
            for i in range(W):
                u = packed[b, i]
                if u != _PAD:
                    acc += table[u] * wrow[i]
        else:
            for i in range(W):
                u = packed[b, i]
                if u != _PAD:
                    acc += table[u]
        out[b] = acc
    return out


@njit(parallel=True, cache=True)
def _table_raw_diff_cpu(packed, wx, table):
    """[n] alt minus ref table sum over differing (or differently weighted) windows."""
    n = packed.shape[0] // 2
    W = packed.shape[1]
    weighted = wx.shape[0] > 0
    wx_multi = wx.shape[0] > 1
    out = np.empty(n, dtype=np.float64)
    for b in prange(n):
        acc = 0.0
        if weighted:
            bi = np.int64(b)
            wr = wx[bi if wx_multi else np.int64(0)]
            wa = wx[(np.int64(n) + bi) if wx_multi else np.int64(0)]
            for i in range(W):
                r = packed[b, i]
                a = packed[n + b, i]
                ar = wr[i]
                aa = wa[i]
                if r != a or ar != aa:
                    if a != _PAD:
                        acc += table[a] * aa
                    if r != _PAD:
                        acc -= table[r] * ar
        else:
            for i in range(W):
                r = packed[b, i]
                a = packed[n + b, i]
                if r != a:
                    if a != _PAD:
                        acc += table[a]
                    if r != _PAD:
                        acc -= table[r]
        out[b] = acc
    return out


_SVM_CUDA = r"""
#define PAD_WINDOW 0xFFFFFFFFu

extern "C" __global__ void table_raw_cuda(
    const unsigned int* __restrict__ packed,
    const unsigned char* __restrict__ w, int w_stride, int weighted,
    const double* __restrict__ table,
    double* __restrict__ out, int R, int W)
{
    __shared__ double red[8];
    int b = blockIdx.x;
    if (b >= R) return;
    int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int* row = packed + (long long)b * W;
    const unsigned char* wb = w + (long long)b * w_stride;
    double acc = 0.0;
    if (weighted) {
        for (int i = tid; i < W; i += nt) {
            unsigned int u = row[i];
            if (u != PAD_WINDOW) acc += table[u] * (double)wb[i];
        }
    } else {
        for (int i = tid; i < W; i += nt) {
            unsigned int u = row[i];
            if (u != PAD_WINDOW) acc += table[u];
        }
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

extern "C" __global__ void table_raw_diff_cuda(
    const unsigned int* __restrict__ packed,
    const unsigned char* __restrict__ w, int w_stride, int weighted,
    const double* __restrict__ table,
    double* __restrict__ out, int n, int W)
{
    __shared__ double red[8];
    int b = blockIdx.x;
    if (b >= n) return;
    int tid = threadIdx.x, nt = blockDim.x;
    const unsigned int* rrow = packed + (long long)b * W;
    const unsigned int* arow = packed + (long long)(n + b) * W;
    const unsigned char* rw = w + (long long)b * w_stride;
    const unsigned char* aw = w + (long long)(n + b) * w_stride;
    double acc = 0.0;
    if (weighted) {
        for (int i = tid; i < W; i += nt) {
            unsigned int r = rrow[i], a = arow[i];
            unsigned char wr = rw[i], wa = aw[i];
            if (r != a || wr != wa) {
                if (a != PAD_WINDOW) acc += table[a] * (double)wa;
                if (r != PAD_WINDOW) acc -= table[r] * (double)wr;
            }
        }
    } else {
        for (int i = tid; i < W; i += nt) {
            unsigned int r = rrow[i], a = arow[i];
            if (r != a) {
                if (a != PAD_WINDOW) acc += table[a];
                if (r != PAD_WINDOW) acc -= table[r];
            }
        }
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

extern "C" __global__ void normalized_dot_cuda(
    const double* __restrict__ raw,
    const double* __restrict__ diag_x,
    const double* __restrict__ diag_sv,
    int normalize,
    const double* __restrict__ coef,
    double gamma, int has_rbf,
    double* __restrict__ out, int B, int S)
{
    __shared__ double red[8];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x, nt = blockDim.x;
    const double* row = raw + (long long)b * S;
    double dx = normalize ? diag_x[b] : 1.0;
    double acc = 0.0;
    for (int s = tid; s < S; s += nt) {
        double v = row[s];
        if (normalize) {
            double denom = sqrt(dx * diag_sv[s]);
            if (denom < 1e-10) denom = 1e-10;
            v /= denom;
        }
        if (has_rbf) v = exp(gamma * (v - 1.0));
        acc += v * coef[s];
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
def _cuda_svm_mod():
    import cupy as cp

    return cp.RawModule(code=_SVM_CUDA)


@cache
def _cuda_table_raw():
    return _cuda_svm_mod().get_function("table_raw_cuda")


@cache
def _cuda_table_raw_diff():
    return _cuda_svm_mod().get_function("table_raw_diff_cuda")


@cache
def _cuda_normalized_dot():
    return _cuda_svm_mod().get_function("normalized_dot_cuda")


@njit(parallel=True, cache=True)
def _lmer_self_kernels_numba(l, h, include_rc, scale):
    """K_raw(u, u) for every u in 0..4^l-1 (DeltaSVM index order), zero [4^l, l] temp."""
    n = 1 << (2 * l)
    out = np.empty(n, dtype=np.float64)
    h0 = h[0]
    for u in prange(n):
        val = h0
        if include_rc:
            u32 = np.uint32(u)
            m = _packed_mismatches(u32, _rc_window(u32, l))
            val += h[m]
        out[u] = val * scale
    return out


@njit(cache=True)
def _canonical_lmers_numba(l):
    """All u in 0..4^l-1 with u <= rc(u), as uint32."""
    n = 1 << (2 * l)
    # Palindromes exist iff l is even: 4^(l/2) of them; total canonical = (4^l + pal) / 2
    n_pal = (1 << l) if (l % 2 == 0) else 0
    out = np.empty((n + n_pal) // 2, dtype=np.uint32)
    pos = 0
    for u in range(n):
        u32 = np.uint32(u)
        if u32 <= _rc_window(u32, l):
            out[pos] = u32
            pos += 1
    return out


@njit(parallel=True, cache=True)
def _unpack_lmers_numba(indices, l):
    """Unpack [n] MSB-first uint32 l-mer indices to [n, l] uint8 base codes."""
    n = indices.shape[0]
    out = np.empty((n, l), dtype=np.uint8)
    for i in prange(n):
        u = indices[i]
        for p in range(l):
            out[i, p] = np.uint8((u >> np.uint32(2 * (l - 1 - p))) & np.uint32(3))
    return out


@njit(parallel=True, cache=True)
def _fill_rc_weights_numba(weights, todo, l):
    """Copy weights[u] -> weights[rc(u)] for canonical indices in todo."""
    for i in prange(todo.shape[0]):
        u = todo[i]
        weights[_rc_window(u, l)] = weights[u]


@njit(parallel=True, cache=True)
def _lmer_diag_subset_numba(indices, l, h, include_rc, scale):
    """K_raw(u, u) for a chunk of uint32 l-mer indices."""
    n = indices.shape[0]
    out = np.empty(n, dtype=np.float64)
    h0 = h[0]
    for i in prange(n):
        val = h0
        if include_rc:
            u = indices[i]
            val += h[_packed_mismatches(u, _rc_window(u, l))]
        out[i] = val * scale
    return out


@njit(parallel=True, cache=True)
def _normalized_dot(raw, diag_x, diag_sv, norm, coef, gamma):
    """[B]: sum_s coef_s f(k), k = raw[b, s] / sqrt(diag_x[b] diag_sv[s]) if norm.

    f(k) = exp(gamma (k - 1)) when gamma is not NaN (RBF), else k.
    """
    B, S = raw.shape
    rbf = not np.isnan(gamma)
    out = np.zeros(B)
    for b in prange(B):
        acc = 0.0
        for s in range(S):
            k = raw[b, s]
            if norm:
                k /= max(np.sqrt(diag_x[b] * diag_sv[s]), 1e-10)
            if rbf:
                k = np.exp(gamma * (k - 1.0))
            acc += coef[s] * k
        out[b] = acc
    return out


# Kernel modes:
#   -t 0  gkm_cnt       / direct          Gapped k-mer count (pairs within d mismatches)
#   -t 1  gkm_estfull   / estimated_full  Estimated l-mer kernel, full
#   -t 2  gkm_esttrunc  / estimated       Estimated l-mer kernel, truncated (default)
#   -t 3  gkmrbf        / rbf             RBF on estimated kernel
#   -t 4  wgkm          / weighted        Center-weighted gapped k-mer
#   -t 5  wgkmrbf       / weighted_rbf    Center-weighted RBF
#   -t 6  gkm_cnt_rbf   / direct_rbf      RBF on the gapped k-mer count kernel
#                                         (kundajelab/lsgkm fork)


def _kernel_args(p, d=3, **extra):
    """The keyword arguments every kernel builder shares; d is d's default."""
    return dict(
        l=p["L"],
        k=p["k"],
        d=p.get("d", d),
        normalize=True,
        include_rc=p.get("include_rc", True),
        **extra,
    )


def _gamma(p):
    return {"gamma": p.get("gamma", 1.0)}


def _weights(p):
    return {"M": p.get("M", 50), "H": p.get("H", 50.0)}


KERNEL_BUILDERS = {
    # No d: every pair counts (models saved before d applied to -t 0)
    "gkm_cnt": lambda p: DirectGkmKernel(**_kernel_args(p, d=None)),
    "gkm_esttrunc": lambda p: EstTruncGkmKernel(**_kernel_args(p, truncate=True)),
    "gkm_estfull": lambda p: EstTruncGkmKernel(**_kernel_args(p, truncate=False)),
    "gkmrbf": lambda p: RbfGkmKernel(**_kernel_args(p, **_gamma(p))),
    "wgkm": lambda p: CenterWeightedGkmKernel(**_kernel_args(p, **_weights(p))),
    "wgkmrbf": lambda p: CenterWeightedRbfGkmKernel(
        **_kernel_args(p, **_weights(p), **_gamma(p))
    ),
    "gkm_cnt_rbf": lambda p: RbfKernel(DirectGkmKernel(**_kernel_args(p)), **_gamma(p)),
}

KERNEL_ALIASES: dict[str | int, str] = {
    "direct": "gkm_cnt",
    "estimated": "gkm_esttrunc",
    "estimated_full": "gkm_estfull",
    "rbf": "gkmrbf",
    "weighted": "wgkm",
    "weighted_rbf": "wgkmrbf",
    "direct_rbf": "gkm_cnt_rbf",
    0: "gkm_cnt",
    1: "gkm_estfull",
    2: "gkm_esttrunc",
    3: "gkmrbf",
    4: "wgkm",
    5: "wgkmrbf",
    6: "gkm_cnt_rbf",
}


def resolve_kernel_type(kernel_type: str | int) -> str:
    """Resolve a kernel type alias or ``-t N`` integer to the internal name.

    Accepts: internal names (``gkm_cnt``), aliases (``direct``),
    or LS-GKM ``-t`` integers (``0``, or ``"0"`` as the CLI passes it).
    """
    if isinstance(kernel_type, str) and kernel_type.strip().isdigit():
        kernel_type = int(kernel_type)
    if isinstance(kernel_type, int):
        canonical = KERNEL_ALIASES.get(kernel_type)
        if canonical is None:
            raise ValueError(
                f"Unknown kernel type integer {kernel_type}. "
                f"Valid: 0-6 (LS-GKM -t flag; 6 from the kundajelab fork)"
            )
        return canonical
    if kernel_type in KERNEL_BUILDERS:
        return kernel_type
    canonical = KERNEL_ALIASES.get(kernel_type)
    if canonical is not None:
        return canonical
    supported = ", ".join(f"{a!r}" for a in KERNEL_ALIASES if isinstance(a, str))
    raise NotImplementedError(
        f"Unknown kernel type {kernel_type!r}. "
        f"Aliases: {supported}. "
        f"Internal names: {', '.join(KERNEL_BUILDERS)}"
    )


class GkmSVM(DeviceModel):
    """Gapped k-mer SVM model for sequence classification.

    Stores support sequences, signed dual coefficients, bias, and kernel
    configuration. Produces uncalibrated decision values.

    Score = sum_i(coef_i * K(x, sv_i)) + bias
    """

    _DEVICE_ARRAYS = ("support_sequences", "coefficients")
    _FLOAT_ARRAYS = ("coefficients",)

    def __init__(
        self,
        support_sequences: np.ndarray,
        coefficients: np.ndarray,
        bias: float,
        kernel_type: str | int,
        kernel_params: dict,
        *,
        svm_type: str = "c_svc",
        sv_lengths=None,
        sv_chunk_size: int | None = None,
        device: str = "cpu",
    ):
        from gkmsvm.codec import to_codes

        if support_sequences.ndim == 3 and support_sequences.shape[1] != 4:
            raise ValueError(
                f"support_sequences must be [S, 4, L] one-hot or [S, L] base "
                f"codes, got {list(support_sequences.shape)}"
            )
        # Stored as [S, L] uint8 base codes (A=0, C=1, G=2, T=3), what the
        # kernels read; one-hot SVs are converted (N as A)
        support_sequences = to_codes(support_sequences)
        if coefficients.ndim != 1:
            raise ValueError(
                f"coefficients must be [S], got {list(coefficients.shape)}"
            )
        if support_sequences.shape[0] != coefficients.shape[0]:
            raise ValueError(
                f"Number of support sequences ({support_sequences.shape[0]}) "
                f"must match number of coefficients ({coefficients.shape[0]})"
            )

        self.support_sequences = support_sequences
        # SVs of different lengths: support_sequences is padded to the longest
        # and sv_lengths [S] (host int64) gives each one's; None when uniform
        self.sv_lengths = _uniform_or_lengths(sv_lengths, support_sequences.shape)
        # Coefficients are float64 (float32 on MLX)
        self.coefficients = coefficients.astype(float_dtype(coefficients))
        self.bias = bias
        self.svm_type = svm_type
        self.kernel_type = resolve_kernel_type(kernel_type)
        self._kernel_params = kernel_params
        self.kernel = KERNEL_BUILDERS[self.kernel_type](kernel_params)
        self.sv_chunk_size = sv_chunk_size
        # Packed SV windows, their base-kernel self-kernels and the l-mer
        # index, on the model's device (built lazily, cleared on device moves)
        self._sv_cache: dict = {}
        # Score through the cached l-mer index (kernels/lmer_index.py) when it
        # applies; False forces the masked join / brute-force kernel
        self.use_lmer_index = True
        # Exact l-mer weight table for non-RBF kernels (lmer_table.py):
        # "auto" builds it when a call queries enough windows to pay for
        # building it (_plan_lmer_table) and uses it once built; True/False
        # force it on or off
        self.use_lmer_table: bool | str = "auto"
        self._lmer_table: np.ndarray | bool | None = None
        self._lmer_table_dev = None
        # GkmExplain attributions of every l-mer window for non-RBF kernels
        # (explain.table._build_explain_table), on CPU, one per mode: "auto" builds
        # one when a call explains enough sequences and it fits; True/False
        # force it on or off
        self.use_explain_table: bool | str = "auto"
        self._explain_tables: dict = {}

        if device != "cpu":
            self._to_device(device)

    @property
    def num_support_vectors(self) -> int:
        return self.support_sequences.shape[0]

    @property
    def kernel_params(self) -> dict:
        return dict(self._kernel_params)

    def __repr__(self) -> str:
        p = self._kernel_params
        parts = [f"kernel={self.kernel_type!r}", f"l={p['L']}", f"k={p['k']}"]
        if "d" in p:
            parts.append(f"d={p['d']}")
        if "gamma" in p:
            parts.append(f"gamma={p['gamma']}")
        if self.svm_type != "c_svc":
            parts.append(f"svm_type={self.svm_type!r}")
        parts.append(f"n_sv={self.num_support_vectors}")
        parts.append(f"device={self._device_name()!r}")
        return f"GkmSVM({', '.join(parts)})"

    def clear_caches(self) -> None:
        """Drop the packed SVs, self-kernels, l-mer index, l-mer table and
        explain tables.

        They are rebuilt on the next call. Frees their memory, and lets a
        timing include building them.
        """
        self._sv_cache = {}
        self._lmer_table = None
        self._lmer_table_dev = None
        self._explain_tables = {}

    def _on_device_move(self) -> None:
        """Drop device caches and free the old device's memory pool."""
        self._sv_cache = {}
        self._lmer_table_dev = None
        if self._on_mlx:
            try:
                import mlx.core as mx

                mx.clear_cache()
            except (ImportError, AttributeError):
                pass
        if self._on_gpu:
            try:
                import cupy as cp

                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except (ImportError, AttributeError):
                pass

    def save(self, path: str, *, fmt: str | None = None) -> None:
        """Save model to disk.

        Format is auto-detected from extension unless overridden:
            - ``.npz`` — fast native format
            - ``.txt``, ``.txt.gz`` — LS-GKM text format (interop)

        Args:
            path: Output file path.
            fmt: ``"npz"`` or ``"lsgkm"``. Auto-detected if None.
        """
        from gkmsvm.serialization import save_lsgkm, save_npz

        if fmt is None:
            name = str(path).lower()
            if name.endswith(".npz"):
                fmt = "npz"
            else:
                fmt = "lsgkm"

        if fmt == "npz":
            save_npz(self, path)
        elif fmt == "lsgkm":
            save_lsgkm(self, path)
        else:
            raise ValueError(f"Unknown format {fmt!r}. Use 'npz' or 'lsgkm'.")

    def _sv_packed(self):
        """(fwd, rc or None) packed SV windows (cached)."""
        c = self._sv_cache
        if "packed" not in c:
            c["packed"] = self.kernel.base.pack_both(
                self.support_sequences, self.sv_lengths
            )
        return c["packed"]

    def _inv_norms(self, diag_x, B):
        """1 / sqrt(K(x, x)) [B] and 1 / sqrt(K(sv, sv)) [S] on CPU (ones without
        normalization)."""
        if diag_x is None:
            return np.ones(B), np.ones(self.num_support_vectors)
        return (
            1 / np.sqrt(np.clip(to_cpu(diag_x).astype(np.float64), 1e-20, None)),
            1
            / np.sqrt(np.clip(to_cpu(self._sv_diag()).astype(np.float64), 1e-20, None)),
        )

    def _sv_diag(self) -> np.ndarray:
        """Base-kernel K_raw(sv, sv) on the model's device (cached)."""
        c = self._sv_cache
        if "diag" not in c:
            diag = self.kernel.base.raw_diag_packed(*self._sv_packed())
            c["diag"] = diag.astype(float_dtype(diag))
        return c["diag"]

    def _sv_index(self):
        """Cached l-mer index over the SVs, or None when it doesn't apply or
        ``use_lmer_index`` is off (checked on every call)."""
        if not self.use_lmer_index:
            return None
        c = self._sv_cache
        if "index" not in c:
            from gkmsvm.kernels import lmer_index

            c["index"] = (
                lmer_index.LmerIndex(self.kernel.base, *self._sv_packed())
                if self._index_applies()
                else None
            )
        return c["index"]

    def _index_applies(self) -> bool:
        """Whether the l-mer index can serve this model's SVs (without building it)."""
        from gkmsvm.kernels import lmer_index

        n_windows = sum(p.size for p in self._sv_packed() if p is not None)
        return n_windows > 0 and lmer_index.applies(self.kernel.base, n_windows)

    @staticmethod
    def _fused_reduce(index, x) -> bool:
        """Whether scoring x reduces through the index without a [B, S] block
        (on CPU, CUDA, and MLX in Metal)."""
        if index is None:
            return False
        if is_mlx(x):
            return index.reduce_on_device("mlx")
        if get_array_module(x) is np:
            return True
        return index.reduce_on_device("cuda")

    def _sv_raw(self, bx):
        """Base-kernel K_raw [B, S] of packed query rows bx against the SVs."""
        index = self._sv_index()
        if index is not None:
            return index.pairwise(bx)
        return self.kernel.base.raw_packed(bx, *self._sv_packed())

    def _sv_scores(self, x, lengths=None):
        """sum_s coef_s K(x, sv_s) [B, 1] of one-hot x (on the model's device);
        lengths: each row's length when they differ."""
        kernel = self.kernel
        base = kernel.base
        xp = get_array_module(x)
        bx, bx_rc = base.pack_both(x, lengths)
        diag_x = base.raw_diag_packed(bx, bx_rc) if base.normalize else None
        gamma = kernel.gamma if isinstance(kernel, RbfKernel) else np.nan
        index = self._sv_index()
        if self._fused_reduce(index, x):
            # Fused index query + reduction (numba, or Metal on MLX): no [B, S]
            # block at all
            inv_dx, inv_ds = self._inv_norms(diag_x, x.shape[0])
            return index.reduce(bx, inv_dx, inv_ds, self.coefficients, gamma)[:, None]
        raw = self._sv_raw(bx)
        if xp is np:
            # Normalize, finish and reduce in one parallel pass, no [B, S] temporaries
            norm = diag_x is not None
            out = _normalized_dot(
                np.ascontiguousarray(raw, dtype=np.float64),
                diag_x.astype(np.float64) if norm else np.ones(1),
                self._sv_diag().astype(np.float64) if norm else np.ones(1),
                norm,
                self.coefficients.astype(np.float64),
                float(gamma),
            )
            return out[:, None]
        if not is_mlx(raw):
            import cupy as cp

            B, S = raw.shape
            if B == 0:
                return cp.empty((0, 1), dtype=cp.float64)
            norm = diag_x is not None
            has_rbf = not np.isnan(gamma)
            out = cp.empty(B, dtype=cp.float64)
            _cuda_normalized_dot()(
                (B,),
                (256,),
                (
                    cp.ascontiguousarray(raw, dtype=cp.float64),
                    cp.ascontiguousarray(diag_x, dtype=cp.float64)
                    if norm
                    else cp.ones(1, dtype=cp.float64),
                    cp.ascontiguousarray(self._sv_diag(), dtype=cp.float64)
                    if norm
                    else cp.ones(1, dtype=cp.float64),
                    np.int32(1 if norm else 0),
                    cp.ascontiguousarray(self.coefficients, dtype=cp.float64),
                    np.float64(0.0 if not has_rbf else gamma),
                    np.int32(1 if has_rbf else 0),
                    out,
                    np.int32(B),
                    np.int32(S),
                ),
            )
            return out[:, None]
        k = raw.astype(float_dtype(x))
        if diag_x is not None:
            k = k / xp.clip(
                xp.sqrt(
                    diag_x.astype(float_dtype(x))[:, None] * self._sv_diag()[None, :]
                ),
                1e-10,
                None,
            )
        return (kernel.finish(k) * self.coefficients).sum(axis=1, keepdims=True)

    def __call__(
        self,
        x,
        *,
        lengths=None,
        batch_size: int | None = None,
        verbose: bool = False,
    ) -> np.ndarray:
        """Compute SVM decision values.

        Args:
            x: [B, 4, L] one-hot encoded DNA sequences, or a list of [4, L_i]
                arrays or DNA strings of any lengths.
            lengths: [B] lengths of the rows of a padded x (sequences of
                different lengths, all-zero past each one's end); None when
                every row is L long.
            batch_size: Process inputs in batches of this size.  ``None``
                means process all at once (internally in blocks that cap the
                [batch, S] kernel values at ``_MAX_SCORE_BYTES``).  Raised to
                at least ``_min_batch_size()``.
            verbose: Show a tqdm progress bar over input batches.

        Returns:
            [B, 1] uncalibrated decision values; NaN for sequences shorter
            than the window length l (with a warning), as LS-GKM gives.
        """
        x, lengths = as_batch(x, lengths)
        l = self.kernel.base.l
        short = _short_rows(lengths, l)
        if short is not None and short.all():
            return _nan_rows(np.zeros((x.shape[0], 1)), short)
        self._plan_lmer_table(
            x.shape[0] * max(x.shape[-1] - l + 1, 0), self._device_name()
        )
        batch_size = self._min_batch_size(batch_size)
        if batch_size is not None and x.shape[0] > batch_size:
            chunks = range(0, x.shape[0], batch_size)
            parts = []
            for start in _progress(chunks, verbose, "Scoring"):
                batch = self._match_device(x[start : start + batch_size])
                lb = _rows(lengths, start, batch_size)
                parts.append(to_cpu(self._score_unbatched(batch, lb)))
            return _nan_rows(np.concatenate(parts, axis=0), short)

        return _nan_rows(self._score_unbatched(self._match_device(x), lengths), short)

    # "auto" builds the l-mer table when a call's estimated cost without it
    # exceeds the build's (_plan_lmer_table). Building via zero-copy Numba
    # accumulation + two in-place radix-4 WHTs costs ~1.0e-8 s per l-mer on CPU
    # (~25 ms at l=10, ~32-48 ms at l=11, ~92 ms at l=12 on a 9800X3D; ~1.5-2x
    # on slower CPUs; CUDA and MLX build it on CPU too). Without it, each
    # (query window, neighbor) pair costs ~a + b e seconds through the l-mer
    # index, e the indexed SV windows (fwd + RC) per l-mer. MLX: fit on an M5
    # (1,000 x 300 bp, l=10/11, 50-72k SVs, table-path time subtracted), where
    # 10 CPU threads measured a = 0.25e-9, b = 0.58e-9.
    _LMER_TABLE_BUILD_S = 1.0e-8
    _LMER_QUERY_S = {
        "cpu": (0.135e-9, 0.15e-9),
        "cuda": (0.05e-9, 0.035e-9),
        "mlx": (0.14e-9, 0.17e-9),
    }

    # Without the l-mer table or index, each kernel call pays a fixed per-SV
    # cost (the masked join indexes every SV window: ~6 s for 32k SVs on CPU),
    # so batches fill at least this many bytes of [batch, S] float64
    _MIN_BATCH_BYTES = 256 * 2**20
    # Kernel scoring computes [rows, S] kernel values in blocks of at most this
    _MAX_SCORE_BYTES = 512 * 2**20

    def _min_batch_size(self, batch_size: int | None) -> int | None:
        """batch_size, raised when calls go through the masked join."""
        if batch_size is None:
            return None
        if self._lmer_table_for(np) is not None or self._sv_index() is not None:
            return batch_size
        return max(batch_size, self._MIN_BATCH_BYTES // (8 * self.num_support_vectors))

    def _build_lmer_table(self) -> np.ndarray | None:
        """Exact table w(u) = sum_sv c_sv K_raw(u, sv) over packed l-mers (cached).

        None when the kernel has no table (RBF, or l > lmer_table.MAX_TABLE_L).
        """
        if self._lmer_table is None:
            from gkmsvm.lmer_table import build_lmer_table

            kernel = self.kernel
            if (
                not isinstance(kernel, PackedGkmKernel)
                or getattr(kernel, "_mismatch_table", None) is None
            ):
                self._lmer_table = False
                return None
            # The cached packed SVs (only forward needed: RC is folded in V)
            fwd, _ = self._sv_packed()
            fwd = to_cpu(fwd)
            coef = to_cpu(self.coefficients).astype(np.float64)
            if kernel.normalize:
                diag = to_cpu(self._sv_diag()).astype(np.float64)
                coef = coef / np.sqrt(np.clip(diag, 1e-10, None))
            table = build_lmer_table(kernel, fwd, None, coef, rc_from_fwd=True)
            self._lmer_table = False if table is None else table
        return None if self._lmer_table is False else self._lmer_table

    def _plan_lmer_table(self, n_windows: int, device: str) -> None:
        """Under "auto", build the l-mer table if querying n_windows windows
        without it would cost more than building it (_LMER_TABLE_BUILD_S).

        Called once per scoring, ISM or mutation-impact call with the windows
        it would query through the index, before it splits into batches.
        """
        from gkmsvm.kernels.lmer_index import _dmax, neighbor_count
        from gkmsvm.lmer_table import MAX_TABLE_L

        kernel = self.kernel
        if (
            self.use_lmer_table != "auto"
            or self._lmer_table is not None
            or not isinstance(kernel, PackedGkmKernel)
            or kernel.l > MAX_TABLE_L
            or _dmax(kernel) is None
        ):
            return
        l = kernel.l
        S = self.num_support_vectors
        sv_len = self.support_sequences.shape[-1]
        if self.sv_lengths is not None:
            sv_len = float(np.mean(to_cpu(self.sv_lengths)))
        per_lmer = 2 * S * max(sv_len - l + 1, 0) / 4**l
        a, b = self._LMER_QUERY_S.get(device, self._LMER_QUERY_S["cpu"])
        query_s = n_windows * neighbor_count(l, _dmax(kernel)) * (a + b * per_lmer)
        if query_s >= self._LMER_TABLE_BUILD_S * 4**l:
            self._build_lmer_table()

    def _lmer_table_for(self, xp):
        """The l-mer table on xp's device, or None when it doesn't apply.
        "auto" never builds it here (see _plan_lmer_table)."""
        use = self.use_lmer_table
        if use is False or not isinstance(self.kernel, PackedGkmKernel):
            return None
        if use == "auto" and self._lmer_table is None:
            return None
        table = self._build_lmer_table()
        if table is None:
            return None
        if xp is np:
            return self._lmer_table
        if (
            self._lmer_table_dev is None
            or get_array_module(self._lmer_table_dev) is not xp
        ):
            # (MLX's asarray makes it float32: scores are float32 there)
            self._lmer_table_dev = xp.asarray(self._lmer_table)
        return self._lmer_table_dev

    def _table_raw(self, packed, table):
        """[R] sum of table weights over packed rows' windows, times their
        window weights (PAD adds 0)."""
        xp = get_array_module(packed)
        wx = self.kernel.row_weights(packed)  # 0 on PAD
        if xp is np:
            wx_arr = (
                np.empty((0, 0), dtype=np.uint8)
                if wx is None
                else np.ascontiguousarray(wx, dtype=np.uint8)
            )
            return _table_raw_cpu(
                np.ascontiguousarray(packed, dtype=np.uint32),
                wx_arr,
                np.ascontiguousarray(table, dtype=np.float64),
            )
        if not is_mlx(packed):
            import cupy as cp

            R, W = packed.shape
            if R == 0:
                return cp.empty(0, dtype=cp.float64)
            weighted = wx is not None
            w_d = (
                cp.ascontiguousarray(cp.asarray(wx, dtype=cp.uint8))
                if weighted
                else cp.empty(1, dtype=cp.uint8)
            )
            w_stride = 0 if (not weighted or w_d.shape[0] == 1) else W
            out = cp.empty(R, dtype=cp.float64)
            _cuda_table_raw()(
                (R,),
                (128,),
                (
                    cp.ascontiguousarray(packed, dtype=cp.uint32),
                    w_d,
                    np.int32(w_stride),
                    np.int32(1 if weighted else 0),
                    cp.ascontiguousarray(table, dtype=cp.float64),
                    out,
                    np.int32(R),
                    np.int32(W),
                ),
            )
            return out
        pad = packed == PAD_WINDOW if is_padded(packed) else None
        vals = table[packed] if pad is None else table[xp.where(pad, 0, packed)]
        if wx is not None:
            return (vals * xp.asarray(wx)).sum(axis=1)
        if pad is not None:
            return xp.where(pad, 0.0, vals).sum(axis=1)
        return vals.sum(axis=1)

    def _table_raw_diff(self, packed, table):
        """[n] alt minus ref table sum for [2n, W] packed [ref; alt] rows."""
        xp = get_array_module(packed)
        if xp is np:
            wx = self.kernel.row_weights(packed)
            wx_arr = (
                np.empty((0, 0), dtype=np.uint8)
                if wx is None
                else np.ascontiguousarray(wx, dtype=np.uint8)
            )
            return _table_raw_diff_cpu(
                np.ascontiguousarray(packed, dtype=np.uint32),
                wx_arr,
                np.ascontiguousarray(table, dtype=np.float64),
            )
        n = packed.shape[0] // 2
        if not is_mlx(packed):
            import cupy as cp

            if n == 0:
                return cp.empty(0, dtype=cp.float64)
            W = packed.shape[1]
            wx = self.kernel.row_weights(packed)
            weighted = wx is not None
            w_d = (
                cp.ascontiguousarray(cp.asarray(wx, dtype=cp.uint8))
                if weighted
                else cp.empty(1, dtype=cp.uint8)
            )
            w_stride = 0 if (not weighted or w_d.shape[0] == 1) else W
            out = cp.empty(n, dtype=cp.float64)
            _cuda_table_raw_diff()(
                (n,),
                (128,),
                (
                    cp.ascontiguousarray(packed, dtype=cp.uint32),
                    w_d,
                    np.int32(w_stride),
                    np.int32(1 if weighted else 0),
                    cp.ascontiguousarray(table, dtype=cp.float64),
                    out,
                    np.int32(n),
                    np.int32(W),
                ),
            )
            return out
        raw = self._table_raw(packed, table)
        return raw[n:] - raw[:n]

    def _score_lmer_table(self, x, table, lengths=None):
        """f(x) = sum of table weights over x's windows (times their window
        weights) / sqrt(K(x, x)) + b."""
        xp = get_array_module(x)
        kernel = self.kernel
        packed, packed_rc = kernel.pack_both(x, lengths)
        raw = self._table_raw(packed, table)
        if kernel.normalize:
            diag_x = kernel.raw_diag_packed(packed, packed_rc).astype(raw.dtype)
            raw = raw / xp.sqrt(xp.clip(diag_x, 1e-10, None))
        return raw[:, None] + self.bias

    def _score_unbatched(self, x: np.ndarray, lengths=None) -> np.ndarray:
        """Score one batch on the model's device."""
        xp = get_array_module(x)
        table = self._lmer_table_for(xp)
        if table is not None:
            return self._score_lmer_table(x, table, lengths)
        rows = max(1, self._MAX_SCORE_BYTES // (8 * self.num_support_vectors))
        if self._fused_reduce(self._sv_index(), x):
            rows = x.shape[0]  # nothing [rows, S] to bound
        parts = [
            self._sv_scores(x[s : s + rows], _rows(lengths, s, rows))
            for s in range(0, x.shape[0], rows)
        ]
        scores = parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=0)
        return scores + self.bias

    def score_variants(
        self,
        ref,
        alt,
        *,
        method: str = "kernel",
        ref_lengths=None,
        alt_lengths=None,
        batch_size: int | None = None,
        verbose: bool = False,
    ) -> np.ndarray:
        """Variant effect scores.

        Args:
            ref: [B, 4, L] reference sequences, or a list of [4, L_i] arrays
                or DNA strings of different lengths.
            alt: [B, 4, L'] alternate sequences, as ref (an indel changes
                the length).
            method: Scoring strategy.
                "kernel" — score(alt) - score(ref) via full kernel (default).
                "gkmexplain" — GkmExplain mutation impact score
                    (Shrikumar et al. 2019, lsgkm ``gkmexplain -m 5``).
                    See :func:`gkmsvm.explain.mutation_impact`.
            ref_lengths, alt_lengths: [B] lengths of the rows of padded ref
                and alt arrays when they differ.
            batch_size: Process inputs in batches of this size.  ``None``
                means process all at once.
            verbose: Show tqdm progress bar.

        Returns:
            [B, 1] score differences (NaN when an allele is shorter than l).
        """
        if method == "kernel":
            ref, alt, ref_lengths, alt_lengths = _allele_arrays(
                ref, alt, ref_lengths, alt_lengths
            )
            n, L = ref.shape[0], ref.shape[-1]
            if n == 0:
                return get_array_module(self.coefficients).empty(
                    (0, 1), dtype=float_dtype(self.coefficients)
                )
            base = self.kernel.base
            short = None
            if ref_lengths is not None or alt_lengths is not None:
                both_lengths = _joint_lengths(L, (n, ref_lengths), (n, alt_lengths))
                short = _short_rows(both_lengths, base.l, "variant scores")
                if short is not None:
                    short = short.reshape(2, -1).any(axis=0)
                    if short.all():
                        return _nan_rows(np.zeros((n, 1)), short)
            elif L < base.l:
                short = _short_rows(
                    np.full(n, L, dtype=np.int64), base.l, "variant scores"
                )
                return _nan_rows(np.zeros((n, 1)), short)
            W = max(L - base.l + 1, 0)
            per_variant = (
                W + min(base.l, W)
                if self.use_lmer_index and self._index_applies()
                else 2 * W
            )
            self._plan_lmer_table(n * per_variant, self._device_name())
            # When the l-mer table does not apply (RBF, or small calls) and the
            # l-mer index does, query shared windows once and differing windows
            # per allele (~2x fewer index queries on SNPs).
            dev = self._device_name()
            index = self._sv_index()
            if (
                self._lmer_table_for(np) is None
                and index is not None
                and index.variant_delta_on_device(dev)
            ):
                gamma = (
                    self.kernel.gamma if isinstance(self.kernel, RbfKernel) else np.nan
                )
                bs = n if batch_size is None else batch_size
                starts = _progress(range(0, n, bs), verbose, "Scoring variants")
                parts = []
                for s in starts:
                    r = self._match_device(ref[s : s + bs])
                    a = self._match_device(alt[s : s + bs])
                    xp = get_array_module(r)
                    m = r.shape[0]
                    both = xp.concatenate([r, a])
                    bx, bx_rc = base.pack_both(
                        both,
                        _joint_lengths(
                            L,
                            (m, _rows(ref_lengths, s, bs)),
                            (m, _rows(alt_lengths, s, bs)),
                        ),
                    )
                    diag = (
                        base.raw_diag_packed(bx, bx_rc) if base.normalize else None
                    )
                    inv_dr, inv_ds = self._inv_norms(
                        None if diag is None else to_cpu(diag[:m]), m
                    )
                    inv_da, _ = self._inv_norms(
                        None if diag is None else to_cpu(diag[m:]), m
                    )
                    out = index.variant_delta(
                        bx, inv_dr, inv_da, inv_ds, self.coefficients, gamma
                    )[:, None]
                    parts.append(to_cpu(out) if batch_size is not None and n > bs else out)
                if len(parts) == 1:
                    res = parts[0]
                elif batch_size is not None and n > bs:
                    res = np.concatenate(parts, axis=0)
                else:
                    res = get_array_module(parts[0]).concatenate(parts, axis=0)
                return _nan_rows(res, short)

            # Both alleles in the same calls share the per-call SV cost
            alt, ref = self._match_device(alt), self._match_device(ref)
            scores = self(
                get_array_module(ref).concatenate([alt, ref]),
                lengths=_joint_lengths(
                    L, (n, alt_lengths), (n, ref_lengths)
                ),
                batch_size=batch_size,
                verbose=verbose,
            )
            return scores[:n] - scores[n:]

        if method == "gkmexplain":
            from gkmsvm.explain import mutation_impact

            return mutation_impact(
                self,
                ref,
                alt,
                ref_lengths=ref_lengths,
                alt_lengths=alt_lengths,
                batch_size=batch_size,
                verbose=verbose,
            )

        raise ValueError(f"method must be 'kernel' or 'gkmexplain', got {method!r}")

    # Largest l to_deltasvm() accepts: 4^14 float64 weights = 2 GB
    _MAX_DELTASVM_L = 14

    def _deltasvm_weights_from_table(self, table, query_norm: bool) -> np.ndarray:
        """DeltaSVM weights (first base most significant) from the packed table.

        query_norm divides each weight by the l-mer's own self-kernel,
        h(0) (+ h(m(u, rc u)) with RC), as scoring that l-mer alone would.
        """
        kernel = self.kernel
        l = kernel.l
        # Packed index has position k in digit k (low first); DeltaSVM's has
        # position 0 most significant, so reverse the digit order
        w = table.reshape((4,) * l).transpose(tuple(range(l - 1, -1, -1))).ravel()
        # An l-mer alone is one window, weighted M for -t 4 (which normalization cancels)
        wt = kernel.window_weights(1)
        if wt is not None:
            w = w * float(wt[0])
        if query_norm and kernel.normalize:
            w = w / np.sqrt(np.clip(self._lmer_self_kernels(), 1e-10, None))
        return np.asarray(w, dtype=np.float64)

    def _lmer_self_kernels(self) -> np.ndarray:
        """K_raw(u, u) for every l-mer u, in DeltaSVM index order.

        The identical pair plus, with RC, the pair (u, rc u), which agrees at
        positions p where u_p is the complement of u_{l-1-p}; times the
        window's weight squared (-t 4).
        """
        kernel = self.kernel.base
        l = kernel.l
        h = np.ascontiguousarray(kernel._mismatch_table, dtype=np.float64)
        wt = kernel.window_weights(1)
        scale = 1.0 if wt is None else float(wt[0]) ** 2
        return _lmer_self_kernels_numba(l, h, bool(kernel.include_rc), scale)

    def to_deltasvm(
        self,
        *,
        device: str = "cpu",
        query_norm: bool = False,
        verbose: bool = False,
    ) -> DeltaSVM:
        """Convert to a DeltaSVM linear scoring model: one weight per l-mer.

        Each weight is the model's kernel sum on that l-mer alone. Kernels
        with an exact l-mer table (-t 0/1/2/4, l <= 12) read it off the
        table; others (RBF, larger l) score all 4^l l-mers through the
        kernel, which for an RBF model with many SVs takes minutes.

        Without ``query_norm`` the weights drop the l-mer's own
        normalization 1/sqrt(K(u, u)), so a DeltaSVM score sums
        unnormalized kernel values; for variant effects K(ref, ref) and
        K(alt, alt) nearly cancel (r > 0.999 for l >= 10). RBF kernels are
        defined on the normalized kernel, so they always use ``query_norm``.

        Args:
            device: Device for the returned DeltaSVM model.
            query_norm: Keep the per-l-mer normalization, so each weight
                equals ``gkmpredict`` on that l-mer minus bias (how
                deltaSVM weights are built from lsgkm models).
            verbose: Show progress bar during weight computation.

        Returns:
            DeltaSVM with k=l (one weight per l-mer).
        """
        from gkmsvm.deltasvm import DeltaSVM

        l = self.kernel.l
        if l > self._MAX_DELTASVM_L:
            raise ValueError(
                f"to_deltasvm() requires l <= {self._MAX_DELTASVM_L} "
                f"(4^{l} = {4**l:,} weights would use {4**l * 4 / 1e9:.1f} GB). Got l={l}."
            )
        table = self._build_lmer_table()
        if table is not None:
            weights = self._deltasvm_weights_from_table(table, query_norm)
        else:
            weights = self._deltasvm_weights_from_kernel(query_norm, verbose)
        return DeltaSVM(weights, l, l, include_rc=False, bias=self.bias, device=device)

    # l-mers scored per call in _deltasvm_weights_from_kernel (scoring then
    # works in [rows, S] blocks of _MAX_SCORE_BYTES)
    _DELTASVM_CHUNK = 65536

    def _deltasvm_weights_from_kernel(
        self, query_norm: bool, verbose: bool
    ) -> np.ndarray:
        """DeltaSVM weights by scoring every l-mer (DeltaSVM index order).

        With RC, an l-mer and its reverse complement score the same, so only
        canonical l-mers (index <= RC index) are scored, as lsgkm's deltaSVM
        pipeline does with nrkmers.py.
        """
        base = self.kernel.base
        unnorm = not query_norm and base.normalize and base is self.kernel  # not RBF
        l = self.kernel.l
        todo = (
            _canonical_lmers_numba(l)
            if base.include_rc
            else np.arange(4**l, dtype=np.uint32)
        )
        if unnorm:
            h = np.ascontiguousarray(base._mismatch_table, dtype=np.float64)
            wt = base.window_weights(1)
            diag_scale = 1.0 if wt is None else float(wt[0]) ** 2
        weights = np.empty(4**l, dtype=np.float64)
        starts = range(0, len(todo), self._DELTASVM_CHUNK)
        for start in _progress(starts, verbose, "to_deltasvm"):
            idx = todo[start : start + self._DELTASVM_CHUNK]
            x = self._match_device(_unpack_lmers_numba(idx, l))  # [n, l] codes
            w = to_cpu(self._score_unbatched(x)).ravel().astype(np.float64) - self.bias
            if unnorm:
                diag = _lmer_diag_subset_numba(
                    idx, l, h, bool(base.include_rc), diag_scale
                )
                w *= np.sqrt(np.clip(diag, 1e-10, None))
            weights[idx] = w
        if base.include_rc:
            _fill_rc_weights_numba(weights, todo, l)
        return weights
