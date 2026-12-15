"""Cached l-mer index, and the packed kernel interface for every kernel type."""

import numpy as np
import pytest

from gkmsvm.codec import reverse_complement
from gkmsvm.gram import compute_gram
from gkmsvm.kernels import lmer_index
from gkmsvm.kernels.direct import DirectGkmKernel
from gkmsvm.kernels.esttrunc import EstTruncGkmKernel
from gkmsvm.kernels.packed import PAD_WINDOW
from gkmsvm.kernels.rbf import RbfGkmKernel
from gkmsvm.kernels.weighted import CenterWeightedGkmKernel, CenterWeightedRbfGkmKernel
from gkmsvm.solver import KernelColumnCache
from gkmsvm.svm import GkmSVM


def _onehot(n, length, rng):
    return np.eye(4)[rng.integers(0, 4, (n, length))].transpose(0, 2, 1).copy()


KERNELS = {
    "t0_l8k5": lambda: DirectGkmKernel(8, 5),
    "t1_l9k6": lambda: EstTruncGkmKernel(9, 6, d=3, truncate=False),
    "t2_l9k6d3": lambda: EstTruncGkmKernel(9, 6, d=3),
    "t2_l10k6d2": lambda: EstTruncGkmKernel(10, 6, d=2),
}


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("rc", [True, False])
def test_index_matches_brute(name, rc):
    kernel = KERNELS[name]()
    kernel.use_masked = False
    rng = np.random.default_rng(1)
    X, Y = _onehot(7, 50, rng), _onehot(23, 40, rng)
    X[2, :, 5:35] = Y[4, :, 3:33]  # near-identical stretch
    by = kernel.pack(Y)
    by_rc = kernel.pack(reverse_complement(Y)) if rc else None
    assert lmer_index.applies(kernel)
    index = lmer_index.LmerIndex(kernel, by, by_rc)
    bx = kernel.pack(X)
    np.testing.assert_allclose(
        index.pairwise(bx), kernel.raw_packed(bx, by, by_rc), rtol=1e-12, atol=1e-12
    )


def test_index_skips_padding():
    kernel = EstTruncGkmKernel(9, 6, d=3)
    rng = np.random.default_rng(2)
    Y = _onehot(10, 30, rng)
    index = lmer_index.LmerIndex(kernel, *kernel.pack_both(Y))
    bx = kernel.pack(_onehot(3, 20, rng))
    padded = np.concatenate([bx, np.full((3, 5), PAD_WINDOW, dtype=np.uint32)], axis=1)
    # Padding shifts the per-thread window chunks, so only the summation order differs
    np.testing.assert_allclose(
        index.pairwise(padded), index.pairwise(bx), rtol=1e-12, atol=0
    )


def test_applies():
    assert lmer_index.applies(EstTruncGkmKernel(11, 7, d=3))
    assert not lmer_index.applies(DirectGkmKernel(11, 7))  # 31,714 neighbors per window
    assert not lmer_index.applies(EstTruncGkmKernel(13, 7, d=2))  # l > MAX_L
    assert lmer_index.applies(
        CenterWeightedGkmKernel(8, 5, M=3, H=2.0)
    )  # 1,000 neighbors (d=3)


MODELS = [
    ("gkm_esttrunc", {"L": 8, "k": 5, "d": 3}),
    ("gkmrbf", {"L": 8, "k": 5, "d": 3, "gamma": 2.0}),
    ("wgkm", {"L": 8, "k": 5, "M": 3, "H": 2.0}),
    ("wgkmrbf", {"L": 8, "k": 5, "M": 3, "H": 2.0, "gamma": 2.0}),
]


def _model(kernel_type, params, rng):
    sv = _onehot(30, 40, rng)
    return GkmSVM(sv, rng.normal(size=30), 0.1, kernel_type, params)


@pytest.mark.parametrize("kernel_type,params", MODELS)
def test_model_scores_match_pairwise(kernel_type, params):
    rng = np.random.default_rng(3)
    model = _model(kernel_type, params, rng)
    x = _onehot(20, 40, rng)
    expected = (
        model.kernel.pairwise(x, model.support_sequences) @ model.coefficients
        + model.bias
    )
    np.testing.assert_allclose(model(x).ravel(), expected, rtol=1e-10, atol=1e-12)
    model.use_lmer_index = False  # takes effect without clearing caches
    np.testing.assert_allclose(model(x).ravel(), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kernel_type,params", MODELS)
def test_mutation_impact_index_vs_join(kernel_type, params):
    rng = np.random.default_rng(4)
    model = _model(kernel_type, params, rng)
    ref = _onehot(18, 40, rng)
    alt = ref.copy()
    alt[:, :, 20] = np.eye(4)[(ref[:, :, 20].argmax(1) + 1) % 4]
    got = model.score_variants(ref, alt, method="gkmexplain")
    model.use_lmer_index = False  # takes effect without clearing caches
    np.testing.assert_allclose(
        got, model.score_variants(ref, alt, method="gkmexplain"), rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("kernel_type,params", MODELS)
def test_mutation_impact_cuda_matches_cpu(kernel_type, params, monkeypatch):
    """The fused CUDA pass (_IMPACT_CUDA) over several scratch chunks, which it
    zeroes for the next: SNPs, unchanged rows (no window differs) and a deletion."""
    from gkmsvm.backend import cuda_available
    from gkmsvm.explain import mutation_impact

    if not cuda_available():
        pytest.skip("No CUDA GPU (or CuPy not installed)")
    rng = np.random.default_rng(6)
    model = _model(kernel_type, params, rng)
    model.use_lmer_table = False
    ref = _onehot(37, 40, rng)
    alt = ref.copy()
    pos = rng.integers(0, 40, 37)
    alt[np.arange(37), :, pos] = np.eye(4)[(ref[np.arange(37), :, pos].argmax(1) + 1) % 4]
    alt[5] = ref[5]
    refs, alts = list(ref), list(alt)
    alts[9] = np.concatenate([ref[9][:, :12], ref[9][:, 15:]], axis=1)
    expected = mutation_impact(model, refs, alts)
    gpu = model.cuda()
    assert gpu._sv_index().impact_on_device("cuda")
    # 3 variants per chunk
    monkeypatch.setattr(lmer_index, "_IMPACT_SCRATCH_BYTES", 3 * 3 * 8 * 30)
    got = mutation_impact(gpu, refs, alts)
    assert got[5, 0] == 0
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


KERNEL_OBJS = {
    "t2": lambda: EstTruncGkmKernel(8, 5, d=3),
    "t3": lambda: RbfGkmKernel(8, 5, d=3, gamma=2.0),
    "t4": lambda: CenterWeightedGkmKernel(8, 5, M=3, H=2.0),
    "t5": lambda: CenterWeightedRbfGkmKernel(8, 5, M=3, H=2.0, gamma=2.0),
}


@pytest.mark.parametrize("name", KERNEL_OBJS)
def test_gram_and_columns_match_pairwise(name):
    """Gram panels and SMO columns go through the base kernel's packed path."""
    kernel = KERNEL_OBJS[name]()
    rng = np.random.default_rng(5)
    X = _onehot(40, 30, rng)
    expected = kernel.pairwise(X, X)
    np.testing.assert_allclose(
        compute_gram(kernel, X, chunk_size=16), expected, rtol=1e-10, atol=1e-12
    )
    cache = KernelColumnCache(kernel, X)
    assert cache._index is not None
    for use_index in (True, False):  # one query row each; the masked join
        if not use_index:
            cache._index = None
        for idx in ([3], list(range(5, 30))):
            cols = cache.compute_columns(idx)
            for i in idx:
                np.testing.assert_allclose(cols[i], expected[i], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["t2", "t4"])
def test_pairwise_diag_offset(name):
    """Row b of a self-Gram block from r gets only columns >= r + b."""
    kernel = KERNEL_OBJS[name]().base
    rng = np.random.default_rng(6)
    X = _onehot(30, 40, rng)
    bx, bx_rc = kernel.pack_both(X)
    index = lmer_index.LmerIndex(kernel, bx, bx_rc)
    full = index.pairwise(bx)
    r = 11
    got = index.pairwise(bx[r:20], diag_offset=r)
    upper = np.arange(30)[None, :] >= r + np.arange(9)[:, None]
    np.testing.assert_allclose(got, np.where(upper, full[r:20], 0), rtol=1e-12)


@pytest.mark.parametrize("name", KERNEL_OBJS)
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("cross", [False, True])
def test_gram_index_vs_masked(name, ragged, cross, monkeypatch):
    """compute_gram through the index (upper-triangle row blocks for a
    self-Gram) matches the masked join."""
    kernel = KERNEL_OBJS[name]()
    rng = np.random.default_rng(7)
    X, Y = _onehot(40, 30, rng), _onehot(17, 30, rng)
    lengths = rng.integers(12, 31, 40) if ragged else None
    y_lengths = rng.integers(12, 31, 17) if ragged else None
    args = (kernel, X, Y) if cross else (kernel, X)
    kw = {"lengths": lengths, "y_lengths": y_lengths} if cross else {"lengths": lengths}
    monkeypatch.setattr(GkmSVM, "_MAX_SCORE_BYTES", 8 * 40 * 7)  # 7-row blocks
    got = compute_gram(*args, **kw)
    monkeypatch.setattr(lmer_index, "applies", lambda *a, **k: False)
    expected = compute_gram(*args, **kw)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
    if not cross:
        np.testing.assert_array_equal(got, got.T)


def test_applies_dense_neighborhoods():
    """Large neighborhoods qualify only over columns with >= 4 windows per l-mer."""
    k = EstTruncGkmKernel(11, 7, d=4)  # 31,714 neighbors
    assert not lmer_index.applies(k)
    assert not lmer_index.applies(k, n_windows=3 * 4**11)
    assert lmer_index.applies(k, n_windows=4 * 4**11)


@pytest.mark.parametrize(
    "kernel_type,params",
    [
        ("gkm_cnt", {"L": 7, "k": 4, "d": 2}),
        ("gkm_esttrunc", {"L": 7, "k": 4, "d": 2}),
        ("gkmrbf", {"L": 7, "k": 4, "d": 2, "gamma": 2.0}),
        ("wgkm", {"L": 7, "k": 4, "d": 2, "M": 5, "H": 4.0}),
        ("wgkmrbf", {"L": 7, "k": 4, "d": 2, "M": 5, "H": 4.0, "gamma": 1.5}),
        ("gkm_cnt_rbf", {"L": 7, "k": 4, "d": 2, "gamma": 1.5}),
    ],
)
@pytest.mark.parametrize("include_rc", [True, False])
def test_variant_delta_matches_full_score(kernel_type, params, include_rc):
    """Diff-window score_variants(method='kernel') matches score(alt) - score(ref)
    for SNPs, identical pairs, and indels."""
    rng = np.random.default_rng(11)
    sv = _onehot(30, 35, rng)
    model = GkmSVM(
        sv,
        rng.normal(size=30),
        0.2,
        kernel_type,
        {**params, "include_rc": include_rc},
    )
    model.use_lmer_table = False
    ref = _onehot(10, 40, rng)
    alt = ref.copy()
    # Mix of SNPs, multi-base diffs, and one identical pair (row 0)
    for b in range(1, 10):
        pos = 5 + 3 * b
        alt[b, :, pos] = np.roll(alt[b, :, pos], 1)
    expected = np.asarray(model(alt)) - np.asarray(model(ref))
    got = np.asarray(model.score_variants(ref, alt, method="kernel"))
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-12)
    assert got[0, 0] == 0.0

    # Indels (different lengths)
    ref_list = [ref[i, :, : 30 + i] for i in range(5)]
    alt_list = [alt[i, :, : 28 + 2 * i] for i in range(5)]
    expected_indel = np.asarray(model(alt_list)) - np.asarray(model(ref_list))
    got_indel = np.asarray(model.score_variants(ref_list, alt_list, method="kernel"))
    np.testing.assert_allclose(got_indel, expected_indel, rtol=1e-11, atol=1e-12)


def test_score_variants_empty_and_uniform_short():
    """score_variants(method='kernel') handles empty batches and uniform L < l."""
    rng = np.random.default_rng(13)
    sv = _onehot(12, 20, rng)
    model = GkmSVM(sv, rng.normal(size=12), 0.1, "gkm_esttrunc", {"L": 7, "k": 4, "d": 2})

    for use_table in (False, True):
        model.use_lmer_table = use_table
        model.clear_caches()

        empty = np.zeros((0, 4, 20), dtype=np.float32)
        got_empty = np.asarray(model.score_variants(empty, empty, method="kernel"))
        assert got_empty.shape == (0, 1)

        with pytest.warns(UserWarning, match="shorter than l"):
            got_short = np.asarray(
                model.score_variants(["ACGT", "TGCA"], ["AGGT", "TCCA"], method="kernel")
            )
        assert got_short.shape == (2, 1)
        assert np.isnan(got_short).all()


def test_fast_exp_f64_accuracy_and_bounds():
    """SIMD _fast_exp_f64 matches np.exp to ~1e-15 across normal float64 range
    and handles zero, underflow, and overflow cleanly."""
    from numba import njit

    from gkmsvm.kernels.lmer_index_cpu import _fast_exp_f64

    @njit(fastmath={"nsz", "arcp", "contract", "reassoc"})
    def _eval(xs):
        out = np.empty_like(xs)
        for i in range(xs.shape[0]):
            out[i] = _fast_exp_f64(xs[i])
        return out

    xs = np.concatenate(
        [
            np.linspace(-20.0, 20.0, 2001),
            np.linspace(-708.0, 709.0, 2001),
            np.array([0.0]),
        ]
    )
    got = _eval(xs)
    ref = np.exp(xs)
    # Tight (< 1e-15) across the RBF range [-20, 20]; < 1e-13 across [-708, 709]
    np.testing.assert_allclose(got[:2001], ref[:2001], rtol=2e-15, atol=0.0)
    np.testing.assert_allclose(got[2001:-1], ref[2001:-1], rtol=1e-13, atol=0.0)
    assert got[-1] == 1.0

    # Underflow and overflow bounds
    edge = _eval(np.array([-1e6, -710.0, 710.0, 1e6]))
    assert edge[0] == 0.0 and edge[1] == 0.0
    assert np.isinf(edge[2]) and edge[2] > 0
    assert np.isinf(edge[3]) and edge[3] > 0
