"""Tests for model serialization (save/load round-trips)."""

import numpy as np
import pytest

from gkmsvm.importers.lsgkm import load_lsgkm_model
from gkmsvm.serialization import load_model
from gkmsvm.svm import GkmSVM


def _make_model():
    """Create a small GkmSVM model for testing."""
    rng = np.random.default_rng(42)
    S = 5
    L = 20
    svs = []
    for _ in range(S):
        idx = rng.integers(0, 4, size=L)
        x = np.zeros((4, L), dtype=np.float32)
        x[idx, np.arange(L)] = 1.0
        svs.append(x)
    support_sequences = np.stack(svs)
    coefficients = np.array([0.5, -0.3, 0.8, -0.1, 0.2], dtype=np.float32)
    bias = 0.42

    return GkmSVM(
        support_sequences=support_sequences,
        coefficients=coefficients,
        bias=bias,
        kernel_type="gkm_esttrunc",
        kernel_params={"L": 7, "k": 5, "d": 3, "include_rc": True},
    )


def _test_seqs():
    rng = np.random.default_rng(99)
    seqs = []
    for _ in range(3):
        idx = rng.integers(0, 4, size=20)
        x = np.zeros((4, 20), dtype=np.float32)
        x[idx, np.arange(20)] = 1.0
        seqs.append(x)
    return np.stack(seqs)


class TestNpzRoundTrip:
    def test_save_load(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.npz"
        model.save(str(path))

        loaded = load_model(str(path))

        assert loaded.kernel_type == model.kernel_type
        assert loaded.bias == pytest.approx(model.bias)
        assert loaded._kernel_params == model._kernel_params
        np.testing.assert_array_equal(loaded.support_sequences, model.support_sequences)
        np.testing.assert_array_equal(loaded.coefficients, model.coefficients)

    def test_scores_match(self, tmp_path):
        model = _make_model()
        x = _test_seqs()

        scores_before = model(x)

        path = tmp_path / "model.npz"
        model.save(str(path))
        loaded = load_model(str(path))
        scores_after = loaded(x)

        np.testing.assert_allclose(scores_after, scores_before, atol=1e-6)

    def test_format_auto_detect(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.npz"
        model.save(str(path))
        loaded = load_model(str(path))
        assert loaded.kernel_type == model.kernel_type

    def test_2bit_storage_and_legacy_load(self, tmp_path):
        """save_npz stores 2-bit packed SVs (including non-multiple-of-4 L)
        and load_npz still reads legacy uncompressed uint8 npz files."""
        import json

        rng = np.random.default_rng(7)
        sv_codes = rng.integers(0, 4, size=(6, 23), dtype=np.uint8)
        model = GkmSVM(
            support_sequences=sv_codes,
            coefficients=rng.normal(size=6),
            bias=0.1,
            kernel_type="gkm_esttrunc",
            kernel_params={"L": 7, "k": 5, "d": 3, "include_rc": True},
        )
        p2 = tmp_path / "v2.npz"
        model.save(str(p2))
        with np.load(p2, allow_pickle=False) as d:
            assert "support_sequences_2bit" in d.files
            assert d["support_sequences_2bit"].shape == (6, 6)  # ceil(23/4) == 6
        loaded = load_model(str(p2))
        np.testing.assert_array_equal(loaded.support_sequences, sv_codes)

        # Legacy npz with raw uint8 support_sequences
        p_leg = tmp_path / "legacy.npz"
        meta = {
            "bias": float(model.bias),
            "svm_type": "c_svc",
            "kernel_type": model.kernel_type,
            "kernel_params": model._kernel_params,
        }
        np.savez(
            p_leg,
            support_sequences=sv_codes,
            coefficients=model.coefficients,
            metadata=np.void(json.dumps(meta).encode("utf-8")),
        )
        loaded_leg = load_model(str(p_leg))
        np.testing.assert_array_equal(loaded_leg.support_sequences, sv_codes)


class TestLsgkmRoundTrip:
    def test_save_load_txt(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.txt"
        model.save(str(path), fmt="lsgkm")

        loaded = load_lsgkm_model(str(path))

        assert loaded.kernel_type == model.kernel_type
        assert loaded.bias == pytest.approx(model.bias, abs=1e-6)
        assert loaded.num_support_vectors == model.num_support_vectors

    @pytest.mark.parametrize("include_rc", [True, False])
    def test_norc_only_when_rc_off(self, tmp_path, include_rc):
        """kundajelab lsgkm rejects a norc line, so RC-on models (the default) omit it."""
        m = _make_model()
        model = GkmSVM(
            m.support_sequences,
            m.coefficients,
            m.bias,
            m.kernel_type,
            {**m.kernel_params, "include_rc": include_rc},
        )
        path = tmp_path / "model.txt"
        model.save(str(path), fmt="lsgkm")
        header = path.read_text().split("\nSV\n")[0].splitlines()
        assert [h for h in header if h.startswith("norc")] == (
            [] if include_rc else ["norc 1"]
        )
        assert load_lsgkm_model(str(path)).kernel.include_rc == include_rc

    def test_save_load_gz(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.txt.gz"
        model.save(str(path), fmt="lsgkm")

        loaded = load_lsgkm_model(str(path))

        assert loaded.kernel_type == model.kernel_type
        assert loaded.bias == pytest.approx(model.bias, abs=1e-6)

    def test_scores_match(self, tmp_path):
        model = _make_model()
        x = _test_seqs()
        scores_before = model(x)

        path = tmp_path / "model.txt"
        model.save(str(path), fmt="lsgkm")
        loaded = load_lsgkm_model(str(path))
        scores_after = loaded(x)

        np.testing.assert_allclose(scores_after, scores_before, atol=1e-5)

    def test_load_model_auto_detect_txt(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.txt"
        model.save(str(path), fmt="lsgkm")

        loaded = load_model(str(path))
        assert loaded.kernel_type == model.kernel_type

    def test_rho_sign_convention(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.txt"
        model.save(str(path), fmt="lsgkm")

        with open(path) as f:
            for line in f:
                if line.startswith("rho"):
                    rho_val = float(line.split()[1])
                    assert rho_val == pytest.approx(-model.bias)
                    break

    def test_svr_header_and_npz_roundtrip(self, tmp_path):
        """SVR models keep svm_type='epsilon_svr' across .npz and LS-GKM text."""
        base = _make_model()
        svr = GkmSVM(
            base.support_sequences,
            base.coefficients,
            base.bias,
            base.kernel_type,
            base.kernel_params,
            svm_type="epsilon_svr",
        )
        assert "epsilon_svr" in repr(svr)
        x = _test_seqs()
        scores = svr(x)

        npz_path = tmp_path / "svr.npz"
        svr.save(str(npz_path))
        loaded_npz = load_model(str(npz_path))
        assert loaded_npz.svm_type == "epsilon_svr"
        np.testing.assert_allclose(loaded_npz(x), scores, atol=1e-6)

        txt_path = tmp_path / "svr.model.txt"
        svr.save(str(txt_path), fmt="lsgkm")
        header = txt_path.read_text().split("\nSV\n")[0].splitlines()
        assert "svm_type epsilon_svr" in header
        assert not any(h.startswith("label ") for h in header)
        assert not any(h.startswith("nr_sv ") for h in header)

        loaded_txt = load_lsgkm_model(str(txt_path))
        assert loaded_txt.svm_type == "epsilon_svr"
        np.testing.assert_allclose(loaded_txt(x), scores, atol=1e-5)


class TestSaveMethod:
    def test_format_override(self, tmp_path):
        model = _make_model()
        path = tmp_path / "model.bin"
        model.save(str(path), fmt="npz")
        loaded = load_model(str(path) + ".npz")
        assert loaded.kernel_type == model.kernel_type

    def test_invalid_format(self, tmp_path):
        model = _make_model()
        with pytest.raises(ValueError, match="Unknown format"):
            model.save(str(tmp_path / "x"), fmt="pickle")
