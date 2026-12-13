import pytest

from gkmsvm.fasta import read_fasta, write_fasta


class TestReadFasta:
    def test_basic(self, tmp_path):
        p = tmp_path / "test.fa"
        p.write_text(">seq1\nACGTACGT\n>seq2\nTGCATGCA\n")
        records = read_fasta(p)
        assert len(records) == 2
        assert records[0] == ("seq1", "ACGTACGT")
        assert records[1] == ("seq2", "TGCATGCA")

    def test_multiline_sequence(self, tmp_path):
        p = tmp_path / "multi.fa"
        p.write_text(">seq1\nACGT\nACGT\nACGT\n")
        records = read_fasta(p)
        assert records[0] == ("seq1", "ACGTACGTACGT")

    def test_empty_file(self, tmp_path):
        p = tmp_path / "empty.fa"
        p.write_text("")
        records = read_fasta(p)
        assert records == []

    def test_blank_lines(self, tmp_path):
        p = tmp_path / "blanks.fa"
        p.write_text(">seq1\nACGT\n\n>seq2\nTGCA\n\n")
        records = read_fasta(p)
        assert len(records) == 2

    def test_header_with_description(self, tmp_path):
        p = tmp_path / "desc.fa"
        p.write_text(">seq1 some description here\nACGT\n")
        records = read_fasta(p)
        assert records[0][0] == "seq1 some description here"


class TestWriteFasta:
    def test_roundtrip(self, tmp_path):
        records = [("seq1", "ACGTACGT"), ("seq2", "TGCATGCA")]
        p = tmp_path / "out.fa"
        write_fasta(records, p)
        result = read_fasta(p)
        assert result == records

    def test_line_wrapping(self, tmp_path):
        seq = "A" * 200
        records = [("long", seq)]
        p = tmp_path / "wrap.fa"
        write_fasta(records, p, line_width=80)
        text = p.read_text()
        lines = text.strip().split("\n")
        assert lines[0] == ">long"
        assert len(lines[1]) == 80
        assert len(lines[2]) == 80
        assert len(lines[3]) == 40
        result = read_fasta(p)
        assert result[0][1] == seq

    def test_custom_line_width(self, tmp_path):
        records = [("seq", "ACGTACGTACGT")]
        p = tmp_path / "narrow.fa"
        write_fasta(records, p, line_width=4)
        text = p.read_text()
        lines = text.strip().split("\n")
        assert lines[1:] == ["ACGT", "ACGT", "ACGT"]


class TestExtractLoci:
    @pytest.fixture
    def genome(self, tmp_path):
        p = tmp_path / "genome.fa"
        p.write_text(">chr1\nACGTACGTAC\nGTACGTACGT\n>chr2\nNNACGTNNAC\n")
        return p

    def test_mask_marks_dropped_loci(self, genome):
        pd = pytest.importorskip("pandas")
        from gkmsvm.fasta import extract_loci

        loci = pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1", "chr3", "chr2"],
                "start": [4, 0, 18, 4, 4],
                "end": [6, 2, 20, 6, 6],
            }
        )
        X, mask = extract_loci(loci, genome, in_window=4, return_mask=True)
        # Second and third run off chr1, fourth is not in the genome.
        assert mask.tolist() == [True, False, False, False, True]
        assert X.shape == (2, 4)
        assert X.dtype.name == "uint8"
        assert X[0].tolist() == [3, 0, 1, 2]  # TACG
        assert X[1].tolist() == [1, 2, 3, 0]  # CGTN (N -> A=0)

        # Opt-in one_hot=True preserves [N, 4, L] int8 with N as all-zero
        X_oh, mask_oh = extract_loci(
            loci, genome, in_window=4, return_mask=True, one_hot=True
        )
        assert mask_oh.tolist() == mask.tolist()
        assert X_oh.shape == (2, 4, 4)
        assert X_oh[0].argmax(axis=0).tolist() == [3, 0, 1, 2]
        assert X_oh[1].sum(axis=0).tolist() == [1, 1, 1, 0]  # CGTN

    def test_mask_covers_chroms_filter(self, genome):
        pd = pytest.importorskip("pandas")
        from gkmsvm.fasta import extract_loci

        loci = pd.DataFrame(
            {
                "chrom": ["chr2", "chr1"],
                "start": [4, 4],
                "end": [6, 6],
            }
        )
        X, mask = extract_loci(
            loci, genome, in_window=4, chroms=["chr1"], return_mask=True
        )
        assert mask.tolist() == [False, True]
        assert len(loci[mask]) == len(X) == 1

    def test_default_returns_sequences_only(self, genome):
        pd = pytest.importorskip("pandas")
        from gkmsvm.fasta import extract_loci

        loci = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [2]})
        out = extract_loci(loci, genome, in_window=4)
        assert len(out) == 1
        assert out[0].shape == (0, 4)
        assert out[0].dtype.name == "uint8"
        out_oh = extract_loci(loci, genome, in_window=4, one_hot=True)
        assert out_oh[0].shape == (0, 4, 4)

    def test_narrowpeak_summit_centers_windows(self, genome, tmp_path):
        """narrowPeak column 10 is the summit offset; -1 (and BED) means midpoint."""
        from gkmsvm.fasta import extract_loci, read_loci

        bed = tmp_path / "peaks.narrowPeak"
        bed.write_text(
            "track name=x\n"
            "chr1\t2\t14\tp1\t0\t.\t1\t1\t1\t9\n"  # summit 11
            "chr1\t2\t14\t.\t0\t.\t1\t1\t1\t-1\n"  # midpoint 8
            "chr1\t6\t8\n"  # BED: midpoint 7
        )
        loci = read_loci(bed)
        assert loci["summit"].tolist() == [11, 8, 7]
        assert loci["name"].tolist() == ["p1", "chr1:2-14", "chr1:6-8"]
        X, mask = extract_loci(bed, genome, in_window=4, return_mask=True)
        seq = "ACGTACGTACGTACGTACGT"
        got = ["".join("ACGT"[i] for i in x) for x in X]
        assert got == [seq[9:13], seq[6:10], seq[5:9]]  # center - 4 // 2
        mid = extract_loci(bed, genome, in_window=4, summit=False)[0]
        assert "".join("ACGT"[i] for i in mid[0]) == seq[6:10]

    def test_gzip_fasta_and_loci(self, tmp_path):
        import gzip
        from gkmsvm.fasta import read_loci

        records = [("s1", "ACGTACGT"), ("s2", "TGCATGCA")]
        fa_gz = tmp_path / "seqs.fa.gz"
        write_fasta(records, fa_gz)
        assert fa_gz.read_bytes()[:2] == b"\x1f\x8b"
        assert read_fasta(fa_gz) == records

        bed_gz = tmp_path / "peaks.bed.gz"
        with gzip.open(bed_gz, "wt") as f:
            f.write("chr1\t10\t20\tp1\nchr2\t30\t40\tp2\n")
        loci = read_loci(bed_gz)
        assert loci["chrom"].tolist() == ["chr1", "chr2"]
        assert loci["name"].tolist() == ["p1", "p2"]


class TestVariants:
    @pytest.fixture
    def genome(self, tmp_path):
        p = tmp_path / "genome.fa"
        # 40 bp chr1: 0-based indices 0..39
        # 0: ACGTACGTAC  10: GTACGTACGT  20: TTTTCCCCGG  30: GGAAAATTTT
        p.write_text(">chr1\nACGTACGTACGTACGTACGTTTTTCCCCGGGGAAAATTTT\n")
        return p

    def test_read_vcf_and_gz_multiallelic(self, tmp_path):
        import gzip
        from gkmsvm.fasta import read_variants

        vcf_text = (
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "chr1\t21\trs1\tT\tA,G\t.\tPASS\t.\n"
            "chr1\t25\t.\tC\tCAA\t.\tPASS\t.\n"
        )
        vcf = tmp_path / "vars.vcf"
        vcf.write_text(vcf_text)
        vcf_gz = tmp_path / "vars.vcf.gz"
        with gzip.open(vcf_gz, "wt") as f:
            f.write(vcf_text)

        for path in (vcf, vcf_gz):
            df = read_variants(path)
            assert len(df["chrom"]) == 3
            assert df["chrom"].tolist() == ["chr1", "chr1", "chr1"]
            assert df["pos"].tolist() == [21, 21, 25]
            assert df["ref"].tolist() == ["T", "T", "C"]
            assert df["alt"].tolist() == ["A", "G", "CAA"]
            assert df["name"].tolist() == ["rs1_1", "rs1_2", "chr1:25:C:CAA"]

    def test_read_tsv_variants(self, tmp_path):
        from gkmsvm.fasta import read_variants

        tsv = tmp_path / "vars.tsv"
        tsv.write_text(
            "chrom\tpos\tref\talt\tname\n"
            "chr1\t10\tC\tG\tv1\n"
            "chr1\t15\tAC\tA\tv2\n"
        )
        df = read_variants(tsv)
        assert df["name"].tolist() == ["v1", "v2"]
        assert df["pos"].tolist() == [10, 15]

    def test_variant_sequences_and_extract_variants(self, genome, tmp_path):
        from gkmsvm.fasta import extract_variants, variant_sequences

        # chr1: ACGTACGTAC[10]GTACGTACGT[20]TTTTCCCCGG[30]GGAAAATTTT
        # 1-based pos 21 is 'T' (index 20).
        # in_window=10: center = (20 + 21)//2 = 20 -> w_start = 15, w_end = 25
        # seq[15:25] = 'TACGTTTTTC' (rel_s = 5, rel_e = 6 -> 'T')
        vcf = tmp_path / "vars.vcf"
        vcf.write_text(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "chr1\t21\tsnp1\tT\tG\t.\tPASS\t.\n"
            "chr1\t21\tins1\tT\tTAA\t.\tPASS\t.\n"
            "chr1\t21\tdel1\tTTT\tT\t.\tPASS\t.\n"
            "chr1\t2\tedge\tC\tG\t.\tPASS\t.\n"
            "chr2\t21\tmissing\tT\tG\t.\tPASS\t.\n"
        )
        refs, alts, names, mask = variant_sequences(vcf, genome, in_window=10)
        assert mask.tolist() == [True, True, True, False, False]
        assert names == ["snp1", "ins1", "del1"]
        assert refs[0] == "TACGTTTTTC"
        assert alts[0] == "TACGTGTTTC"
        # Insertion: same flanks around T vs TAA -> len 10 vs 12
        assert refs[1] == "TACGTTTTTC"
        assert alts[1] == "TACGTTAATTTC"
        # Deletion: ref has 3bp TTT, alt has 1bp T -> len 10 vs 8
        assert len(refs[2]) == 10 and len(alts[2]) == 8
        assert refs[2][:4] == alts[2][:4] and refs[2][-3:] == alts[2][-3:]

        # With indels: extract_variants returns (ref_seqs, alt_seqs[, mask])
        er, ea, emask = extract_variants(
            vcf, genome, in_window=10, return_mask=True
        )
        assert er == refs and ea == alts
        assert emask.tolist() == mask.tolist()

        # SNP-only: extract_variants returns [N, in_window] uint8 base codes by default
        snp_vcf = tmp_path / "snps.vcf"
        snp_vcf.write_text(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "chr1\t21\tsnp1\tT\tG\t.\tPASS\t.\n"
        )
        sr, sa = extract_variants(snp_vcf, genome, in_window=10)
        assert sr.shape == (1, 10) and sa.shape == (1, 10)
        assert sr.dtype.name == "uint8" and sa.dtype.name == "uint8"
        # Opt-in one_hot=True returns [N, 4, in_window] int8 one-hot arrays
        sr_oh, sa_oh = extract_variants(snp_vcf, genome, in_window=10, one_hot=True)
        assert sr_oh.shape == (1, 4, 10) and sa_oh.shape == (1, 4, 10)

    def test_ref_mismatch_warns(self, genome, tmp_path):
        from gkmsvm.fasta import variant_sequences

        vcf = tmp_path / "badref.vcf"
        vcf.write_text(
            "#CHROM\tPOS\tID\tREF\tALT\n"
            "chr1\t21\tmis\tA\tG\n"  # genome has T at 1-based pos 21
        )
        with pytest.warns(UserWarning, match="reference genome allele"):
            refs, alts, _, _ = variant_sequences(vcf, genome, in_window=10)
        assert refs[0][5] == "T"
        assert alts[0][5] == "G"
