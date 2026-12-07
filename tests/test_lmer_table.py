"""The exact l-mer table path must give the same scores as the kernel path."""

import numpy as np
import pytest

from gkmsvm.codec import codes_to_one_hot
from gkmsvm.svm import GkmSVM


def _onehot(n, length, rng):
    idx = rng.integers(0, 4, size=(n, length))
    x = np.zeros((n, 4, length))
    np.put_along_axis(x, idx[:, None, :], 1.0, axis=1)
    return x


CASES = {
    "t0": ("gkm_cnt", {"L": 7, "k": 4}),
    "t1": ("gkm_estfull", {"L": 8, "k": 5, "d": 3}),
    "t2": ("gkm_esttrunc", {"L": 8, "k": 5, "d": 3}),
    "t2_d2": ("gkm_esttrunc", {"L": 9, "k": 6, "d": 2}),
    "t4": ("wgkm", {"L": 8, "k": 5, "M": 3, "H": 2.0}),
}


def _model(case, include_rc, rng, n_sv=30):
    kernel_type, params = CASES[case]
    sv = _onehot(n_sv, 40, rng)
    coef = rng.normal(size=n_sv)
    return GkmSVM(
        sv,
        coef,
        0.3,
        kernel_type=kernel_type,
        kernel_params={**params, "include_rc": include_rc},
    )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("include_rc", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_table_matches_kernel(case, include_rc, normalize):
    rng = np.random.default_rng(0)
    model = _model(case, include_rc, rng)
    model.kernel.normalize = normalize
    X = _onehot(25, 50, rng)
    # near-identical to an SV
    X[3, :, 5:35] = codes_to_one_hot(model.support_sequences[2:3, 0:30])[0]

    model.use_lmer_table = False
    ref = np.asarray(model(X))
    model.use_lmer_table = True
    got = np.asarray(model(X))
    assert model._lmer_table is not False  # the table path ran
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


def test_auto_builds_when_the_call_pays_for_it(monkeypatch):
    """"auto" builds the table only when a call's queries would cost more
    without it than the build, then reuses it for every call."""
    rng = np.random.default_rng(1)
    model = _model("t2", True, rng, n_sv=20)
    model(_onehot(3, 50, rng))
    assert model._lmer_table is None  # a few queries: cheaper without it
    # As if the build were 1,000x cheaper (or the call 1,000x larger)
    monkeypatch.setattr(GkmSVM, "_LMER_TABLE_BUILD_S", 2e-10)
    x = _onehot(3, 50, rng)
    got = model(x)
    assert isinstance(model._lmer_table, np.ndarray)
    monkeypatch.setattr(GkmSVM, "_LMER_TABLE_BUILD_S", 1.0)
    model(_onehot(1, 50, rng))  # built, so used whatever the call's size
    assert model._lmer_table_for(np) is not None
    model.use_lmer_table = False
    np.testing.assert_allclose(got, model(x), rtol=1e-10, atol=1e-12)


def test_rbf_uses_kernel_path():
    rng = np.random.default_rng(2)
    sv = _onehot(30, 40, rng)
    model = GkmSVM(
        sv,
        rng.normal(size=30),
        0.1,
        kernel_type="gkmrbf",
        kernel_params={"L": 8, "k": 5, "d": 3, "gamma": 2.0},
    )
    model.use_lmer_table = True
    model(_onehot(4, 50, rng))
    assert model._lmer_table is None  # RBF never builds a table


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("include_rc", [True, False])
@pytest.mark.parametrize("query_norm", [False, True])
def test_to_deltasvm_matches_brute(case, include_rc, query_norm):
    rng = np.random.default_rng(3)
    model = _model(case, include_rc, rng)
    X = _onehot(8, 50, rng)
    before = np.asarray(model(X))

    fast = model.to_deltasvm(query_norm=query_norm)
    brute_model = _model(case, include_rc, np.random.default_rng(3))
    brute_model._lmer_table = False  # forces the scoring loop over all l-mers
    brute = brute_model.to_deltasvm(query_norm=query_norm)

    np.testing.assert_allclose(
        np.asarray(fast.weights), np.asarray(brute.weights), rtol=1e-6, atol=1e-7
    )
    # to_deltasvm must not disturb the model's own scoring (the table it built
    # now scores the model, equal to the kernel path up to rounding)
    np.testing.assert_allclose(np.asarray(model(X)), before, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("query_norm", [False, True])
def test_to_deltasvm_rbf_weights_are_lmer_scores(query_norm):
    """RBF is defined on the normalized kernel, so every weight is the model's
    score on that l-mer alone minus bias, whatever query_norm says."""
    rng = np.random.default_rng(4)
    sv = _onehot(30, 40, rng)
    model = GkmSVM(
        sv,
        rng.normal(size=30),
        0.1,
        kernel_type="gkmrbf",
        kernel_params={"L": 6, "k": 4, "d": 2, "gamma": 2.0},
    )
    weights = np.asarray(model.to_deltasvm(query_norm=query_norm).weights)
    idx = rng.choice(4**6, 50, replace=False)
    lmers = np.eye(4)[(idx[:, None] // 4 ** np.arange(5, -1, -1)) % 4].transpose(
        0, 2, 1
    )
    expected = np.asarray(model(np.ascontiguousarray(lmers))).ravel() - model.bias
    np.testing.assert_allclose(weights[idx], expected, rtol=1e-6, atol=1e-7)


def test_clear_caches_rebuilds():
    rng = np.random.default_rng(5)
    model = _model("t2", True, rng)
    X = _onehot(6, 50, rng)
    model.use_lmer_table = False
    kernel_scores = np.asarray(model(X))  # fills _sv_cache
    model.use_lmer_table = True
    table_scores = np.asarray(model(X))  # builds the table
    assert model._lmer_table is not None and model._sv_cache
    model.clear_caches()
    assert model._lmer_table is None and not model._sv_cache
    np.testing.assert_array_equal(np.asarray(model(X)), table_scores)
    model.use_lmer_table = False
    np.testing.assert_array_equal(np.asarray(model(X)), kernel_scores)


def test_wht_table_works_without_join_plan():
    """WHT builds the exact l-mer table even for large d / -t 0 without d,
    where masked._join_plan() returns None."""
    rng = np.random.default_rng(6)
    sv = _onehot(20, 40, rng)
    X = _onehot(15, 50, rng)
    # l=8, k=5, d=8 on gkm_estfull has min_matches=0 (no masked join plan)
    model = GkmSVM(
        sv,
        rng.normal(size=20),
        -0.1,
        "gkm_estfull",
        {"L": 8, "k": 5, "d": 8, "include_rc": True},
    )
    assert model.kernel._join_plan() is None
    model.use_lmer_table = False
    ref = np.asarray(model(X))
    model.use_lmer_table = True
    got = np.asarray(model(X))
    assert isinstance(model._lmer_table, np.ndarray)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)
