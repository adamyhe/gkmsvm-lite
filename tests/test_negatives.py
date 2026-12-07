"""Tests for negative sequence generators (dinucleotide shuffle & GC-matched)."""

from collections import Counter

import numpy as np
import pytest

from gkmsvm.codec import encode_codes, one_hot_encode
from gkmsvm.negatives import dinuc_shuffle, generate_gc_matched_negatives


def _dinuc_counts(seq: str) -> Counter:
    return Counter(seq[i : i + 2] for i in range(len(seq) - 1))


class TestDinucShuffle:
    def test_strings_preserve_dinucleotides_and_deterministic(self):
        rng = np.random.default_rng(0)
        seqs = ["".join(rng.choice(list("ACGT"), 60)) for _ in range(8)]
        shuf1 = dinuc_shuffle(seqs, seed=42)
        shuf2 = dinuc_shuffle(seqs, seed=42)
        assert isinstance(shuf1, list)
        assert shuf1 == shuf2
        assert len(shuf1) == len(seqs)
        for orig, sh in zip(seqs, shuf1):
            assert len(sh) == len(orig)
            assert sh != orig
            assert _dinuc_counts(sh) == _dinuc_counts(orig)

    def test_variable_length_and_n_handling(self):
        seqs = [
            "ACGTACGTNNNTGCATGCAACGT",
            "GGGCCCATATATATACGTACGTACGTACGT",
            "NNNNNNNNNN",
        ]
        shuf = dinuc_shuffle(seqs, seed=7)
        assert [len(s) for s in shuf] == [len(s) for s in seqs]
        for orig, sh in zip(seqs, shuf):
            # N is encoded as A before shuffling (matching gkm-SVM kernels)
            assert _dinuc_counts(sh) == _dinuc_counts(orig.replace("N", "A"))

    def test_n_shuffles_multiple(self):
        seqs = ["ACGTACGTGCATGCATACGTACGT", "TTTTCCCCAAAAGGGGACGTACGT"]
        out = dinuc_shuffle(seqs, n_shuffles=3, seed=11)
        assert len(out) == 6
        for i, s in enumerate(out):
            assert _dinuc_counts(s) == _dinuc_counts(seqs[i % len(seqs)])

    def test_onehot_and_codes_inputs(self):
        seqs = ["ACGTACGTGCATGCATACGTACGT", "TGCATGCATGCAACGTACGTACGT"]
        oh = np.stack([one_hot_encode(s) for s in seqs])
        sh_oh = dinuc_shuffle(oh, n_shuffles=2, seed=5)
        assert isinstance(sh_oh, np.ndarray)
        assert sh_oh.shape == (4, 4, 24)
        assert sh_oh.dtype == oh.dtype
        # Every position is valid one-hot
        np.testing.assert_array_equal(sh_oh.sum(axis=1), 1.0)

        codes = np.stack([encode_codes(s) for s in seqs])
        sh_codes = dinuc_shuffle(codes, seed=5)
        assert isinstance(sh_codes, np.ndarray)
        assert sh_codes.shape == (2, 24)
        assert sh_codes.dtype == codes.dtype


class TestGcMatchedNegatives:
    @pytest.fixture
    def synthetic_genome(self, tmp_path):
        rng = np.random.default_rng(123)
        # Build two chromosomes: alternating AT-rich and GC-rich 200 bp blocks
        # plus an N-masked region at the end of chr1.
        chunks1 = []
        for i in range(40):
            p = [0.15, 0.35, 0.35, 0.15] if i % 2 == 0 else [0.35, 0.15, 0.15, 0.35]
            chunks1.append("".join(rng.choice(list("ACGT"), 200, p=p)))
        chunks1.append("N" * 1000)
        chr1 = "".join(chunks1)
        chr2 = "".join(
            rng.choice(list("ACGT"), 4000, p=[0.25, 0.25, 0.25, 0.25])
        )
        fa = tmp_path / "genome.fa"
        fa.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n")
        return fa

    def test_gc_matching_exclusions_and_return_loci(self, synthetic_genome, tmp_path):
        pos_bed = tmp_path / "pos.bed"
        # 6 positives on chr1 (mix of GC-rich and AT-rich blocks)
        pos_rows = [
            ("chr1", 0, 100),
            ("chr1", 200, 300),
            ("chr1", 400, 500),
            ("chr1", 600, 700),
            ("chr1", 800, 900),
            ("chr1", 1000, 1100),
        ]
        pos_bed.write_text(
            "".join(f"{c}\t{s}\t{e}\tp{i}\n" for i, (c, s, e) in enumerate(pos_rows))
        )
        blacklist = tmp_path / "blacklist.bed"
        blacklist.write_text("chr1\t2000\t4000\n")

        seqs, loci = generate_gc_matched_negatives(
            pos_bed,
            synthetic_genome,
            in_window=100,
            exclude_loci=blacklist,
            gc_tol=0.1,
            max_n_frac=0.05,
            seed=42,
            return_loci=True,
        )
        assert len(seqs) == len(pos_rows)
        assert len(loci["chrom"]) == len(pos_rows)
        assert all(len(s) == 100 for s in seqs)
        assert all(s.count("N") / len(s) <= 0.05 for s in seqs)

        # Verify no overlap with positives, blacklist, or each other
        chosen = list(zip(loci["chrom"], loci["start"], loci["end"]))
        for c, s, e in chosen:
            for pc, ps, pe in pos_rows:
                if c == pc:
                    assert e <= ps or s >= pe
            if c == "chr1":
                assert e <= 2000 or s >= 4000
        for i in range(len(chosen)):
            for j in range(i + 1, len(chosen)):
                c1, s1, e1 = chosen[i]
                c2, s2, e2 = chosen[j]
                if c1 == c2:
                    assert e1 <= s2 or s1 >= e2

        # Mean GC of negatives should be close to mean GC of positives
        import pyfaidx

        fa = pyfaidx.Fasta(str(synthetic_genome), as_raw=True, sequence_always_upper=True)
        pos_gc = [
            (str(fa[c][s:e]).count("G") + str(fa[c][s:e]).count("C")) / (e - s)
            for c, s, e in pos_rows
        ]
        neg_gc = [(s.count("G") + s.count("C")) / len(s) for s in seqs]
        assert abs(np.mean(pos_gc) - np.mean(neg_gc)) < 0.08
