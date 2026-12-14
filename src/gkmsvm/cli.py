"""Command-line interface for gkmsvm-lite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _add_device_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mlx"],
        help="Compute device (default: auto).",
    )


def _add_threads_arg(parser: argparse.ArgumentParser, *, root: bool = False) -> None:
    parser.add_argument(
        "-T",
        "--threads",
        type=int,
        default=None if root else argparse.SUPPRESS,
        help="Number of CPU threads for Numba kernels (default: all available).",
    )


# Window length for training when --length isn't given: the ENCODE gkm-SVM
# and DART-Eval convention
TRAIN_LENGTH = 300


def _add_input_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input FASTA (BED/narrowPeak with --genome).",
    )


def _add_input_args(
    parser: argparse.ArgumentParser,
    *,
    length_default: str,
    genome: bool = True,
    variable_length: bool = False,
) -> None:
    """Options for reading sequences: --genome, --length, --variable-length,
    --allow-other-bases (see _load_inputs)."""
    if genome:
        parser.add_argument(
            "--genome",
            default=None,
            help="Genome FASTA: read the inputs as BED/narrowPeak files and take "
            "--length bp around each summit (narrowPeak column 10, else the "
            "midpoint). Windows past a chromosome end are dropped.",
        )
    parser.add_argument(
        "--length",
        type=int,
        default=None,
        help="Window length: FASTA records of different lengths (or longer than "
        "this) are center-cropped to it; a shorter record is an error. Default: "
        f"{length_default}.",
    )
    if variable_length:
        parser.add_argument(
            "--variable-length",
            action="store_true",
            help="Use FASTA records at their own lengths, as LS-GKM does "
            "(compatibility), instead of cropping.",
        )
    parser.add_argument(
        "--allow-other-bases",
        action="store_true",
        help="Read letters other than ACGTN (IUPAC codes, ...) as N, scored as A as "
        "LS-GKM does, instead of stopping with an error. N is always allowed.",
    )


def _fail(msg: str):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def _model_length(model) -> int | None:
    """The model's SV length, or None when its SVs differ in length."""
    return None if model.sv_lengths is not None else model.support_sequences.shape[-1]


def _load_inputs(args: argparse.Namespace, path: str, default_length: int | None):
    """(names, X [B, L] base codes, lengths or None, mask over BED lines or None).

    With --genome, path is a BED/narrowPeak file: windows of --length (else
    default_length) around each summit. Otherwise a FASTA: used as is when its
    records share a length (and --length doesn't say otherwise), center-cropped
    to --length (else default_length) when they differ; with
    --variable-length, padded with each record's length.
    """
    from gkmsvm.codec import center_crop, encode_codes_batch
    from gkmsvm.fasta import read_fasta
    from gkmsvm.inputs import _uniform_or_lengths

    if getattr(args, "genome", None):
        from gkmsvm.fasta import loci_sequences, read_loci

        length = args.length or default_length
        if length is None:
            _fail("give --length for windows from --genome")
        loci = read_loci(path)
        seqs, mask = loci_sequences(loci, args.genome, in_window=length)
        # Letters other than ACGT are N, read as A
        X = (
            encode_codes_batch(seqs, allow_other=True)[0]
            if seqs
            else np.zeros((0, length), dtype=np.uint8)
        )
        if (~mask).any():
            print(
                f"Dropped {int((~mask).sum())} of {len(mask)} loci (chromosome missing "
                "from the genome, or window past its end)",
                file=sys.stderr,
            )
        return list(loci["name"][mask]), X, None, mask

    records = read_fasta(path)
    names = [name for name, _ in records]
    seqs = [seq for _, seq in records]

    if getattr(args, "variable_length", False):
        # N (and with --allow-other-bases any letter) reads as A, as in LS-GKM
        X, lengths_arr = encode_codes_batch(
            seqs, allow_n=True, allow_other=args.allow_other_bases
        )
        return names, X, _uniform_or_lengths(lengths_arr, X.shape), None
    lens = {len(s) for s in seqs}
    target = args.length
    if target is None and len(lens) > 1:
        target = default_length
        if target is None:
            _fail(
                f"{path}: records range from {min(lens)} to {max(lens)} bp; give "
                "--length to center-crop them"
            )
    if target is not None and lens != {target}:
        try:
            seqs = center_crop(seqs, target, names)
        except ValueError as e:
            hint = (
                "; extract full windows from the genome with --genome"
                if hasattr(args, "genome")
                else ""
            )
            if hasattr(args, "variable_length"):
                hint += ", or use records at their own lengths with --variable-length"
            _fail(f"{path}: {e}{hint}")
    X = encode_codes_batch(seqs, allow_n=True, allow_other=args.allow_other_bases)[0]
    return names, X, None, None


def _as_list(X, lengths):
    """[L_i] codes of X's rows at their lengths (X itself when uniform)."""
    return X if lengths is None else [x[:n] for x, n in zip(X, lengths)]


def _saved_one_hot(X, lengths):
    """[B, 4, L] float32 one-hot of codes X for output files, 0 past each
    row's length."""
    from gkmsvm.codec import codes_to_one_hot

    one_hot = codes_to_one_hot(X)
    if lengths is not None:
        one_hot *= np.arange(X.shape[-1])[None, None, :] < lengths[:, None, None]
    return one_hot


def _add_kernel_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-t",
        "--kernel-type",
        default="estimated",
        help="Kernel type: 0-6, or name (default: estimated).",
    )
    parser.add_argument("-l", type=int, default=11, help="L-mer length (default: 11).")
    parser.add_argument(
        "-k", type=int, default=7, help="K informative positions (default: 7)."
    )
    parser.add_argument("-d", type=int, default=3, help="Max mismatches (default: 3).")
    parser.add_argument(
        "--no-rc", action="store_true", help="Disable reverse complement."
    )
    parser.add_argument(
        "--gamma", type=float, default=1.0, help="RBF gamma (for -t 3, 5)."
    )
    parser.add_argument(
        "-M",
        type=int,
        default=None,
        help="Center window weight, 1-255 (for -t 4, 5; default: 50).",
    )
    parser.add_argument(
        "-H",
        type=float,
        default=None,
        help="Window weight half-life in bp (for -t 4, 5; default: 50).",
    )


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    """Options train and trainsvr share."""
    parser.add_argument(
        "-o", "--output", required=True, help="Output model (.npz or .model.txt)."
    )
    parser.add_argument(
        "-C", type=float, default=1.0, help="Regularization (default: 1.0)."
    )
    parser.add_argument(
        "--solver",
        default="auto",
        choices=["auto", "libsvm", "smo", "nystrom"],
        help="Solver (default: auto: libsvm if the Gram fits in RAM, else smo).",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=None,
        help="SMO kernel-column cache size (default: sized from available RAM).",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=None,
        help="Number of Nyström landmarks (for --solver nystrom; default min(N, max(2000, 20*sqrt(N)))).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="Stopping tolerance (default: 1e-3).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=10_000_000,
        help="Maximum SMO iterations (default: 10000000).",
    )
    parser.add_argument(
        "--max-gram-gb",
        type=float,
        default=None,
        help="Cap on precomputed Gram size (GB) for --solver auto.",
    )
    parser.add_argument(
        "-x",
        "--cv",
        type=int,
        default=0,
        help="Run K-fold cross-validation (e.g. -x 5, as LS-GKM) and write "
        "out-of-fold predictions TSV to -o instead of fitting a single model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV splits, Nyström landmarks, and shuffling (default: 42).",
    )
    _add_kernel_args(parser)
    _add_device_arg(parser)
    _add_threads_arg(parser)
    _add_input_args(
        parser,
        length_default="300 (when records differ in length)",
        variable_length=True,
    )


def _load_model(path: str, device: str = "cpu"):
    from gkmsvm.serialization import load_model

    return load_model(path, device=device)


def _write_tsv(
    path: str | None,
    columns: tuple[str, ...],
    names,
    values,
    *,
    header: bool = True,
) -> None:
    """Two-column TSV to `path`, or stdout when None."""
    import contextlib

    with contextlib.nullcontext(sys.stdout) if path is None else open(path, "w") as out:
        if header:
            out.write("\t".join(columns) + "\n")
        for name, value in zip(names, values):
            out.write(f"{name}\t{value:.6f}\n")


def _write_cv_tsv(path: str, names, labels, folds, preds) -> None:
    """Write out-of-fold CV predictions TSV."""
    with open(path, "w") as out:
        out.write("name\tlabel\tfold\tscore\n")
        for name, lab, fold, score in zip(names, labels, folds, preds):
            out.write(f"{name}\t{lab:g}\t{int(fold)}\t{score:.6f}\n")


def _save_model(model, path: str) -> None:
    """Save as .npz, or LS-GKM text for any other extension."""
    model.save(path, fmt="npz" if Path(path).suffix == ".npz" else "lsgkm")
    print(
        f"Saved model to {path} "
        f"({model.num_support_vectors} SVs, bias={model.bias:.4f})",
        file=sys.stderr,
    )


def cmd_predict(args: argparse.Namespace) -> None:
    model = _load_model(args.model, device=args.device)
    names, X, lengths, _ = _load_inputs(args, args.input, _model_length(model))

    from gkmsvm.backend import to_cpu

    scores = to_cpu(
        model(X, lengths=lengths, batch_size=args.batch_size, verbose=args.verbose)
    ).ravel()
    _write_tsv(
        args.output, ("name", "score"), names, scores, header=not args.no_header
    )
    if args.output:
        print(f"Wrote {len(scores)} scores to {args.output}", file=sys.stderr)


def _train_kwargs(args: argparse.Namespace) -> dict:
    """The keyword arguments train and trainsvr pass to the trainer."""
    return {
        "kernel_type": args.kernel_type,
        "l": args.l,
        "k": args.k,
        "d": args.d,
        "C": args.C,
        "gamma": args.gamma,
        "M": args.M,
        "H": args.H,
        "include_rc": not args.no_rc,
        "solver": args.solver,
        "n_components": args.n_components,
        "cache_size": args.cache_size,
        "tol": args.tol,
        "max_iter": args.max_iter,
        "max_gram_gb": args.max_gram_gb,
        "device": args.device,
        "allow_other_bases": args.allow_other_bases,
        "random_state": args.seed,
        "verbose": args.verbose,
    }


def cmd_train(args: argparse.Namespace) -> None:
    from gkmsvm.train import cross_val_gkmsvm, train_gkmsvm

    if args.negatives is None and not args.dinuc_shuffle:
        _fail("give -n/--negatives or --dinuc-shuffle")
    if args.negatives is not None and args.dinuc_shuffle:
        _fail("give either -n/--negatives or --dinuc-shuffle, not both")

    length = args.length or TRAIN_LENGTH
    pos_names, pos, pos_len, _ = _load_inputs(args, args.positives, length)
    if args.dinuc_shuffle:
        neg_arg = "dinuc_shuffle"
        neg_names = [f"{nm}_shuf" for nm in pos_names]
    else:
        neg_names, neg, neg_len, _ = _load_inputs(args, args.negatives, length)
        if not args.variable_length and pos.shape[-1] != neg.shape[-1]:
            _fail(
                f"positives are {pos.shape[-1]} bp and negatives {neg.shape[-1]} bp; "
                "give --length to crop both"
            )
        neg_arg = _as_list(neg, neg_len)

    if args.cv and args.cv > 0:
        res = cross_val_gkmsvm(
            _as_list(pos, pos_len),
            neg_arg,
            n_folds=args.cv,
            pos_weight=args.w,
            **_train_kwargs(args),
        )
        _write_cv_tsv(
            args.output,
            pos_names + neg_names,
            res["labels"],
            res["folds"],
            res["predictions"],
        )
        print(
            f"{args.cv}-fold CV complete -> {args.output} "
            f"(AUROC={res['auroc']:.4f}, AUPRC={res['auprc']:.4f})",
            file=sys.stderr,
        )
        return

    model = train_gkmsvm(
        _as_list(pos, pos_len),
        neg_arg,
        pos_weight=args.w,
        **_train_kwargs(args),
    )
    _save_model(model, args.output)


def cmd_trainsvr(args: argparse.Namespace) -> None:
    from gkmsvm.train import cross_val_gkmsvr, train_gkmsvr

    names, X, lengths, mask = _load_inputs(args, args.input, args.length or TRAIN_LENGTH)
    labels = np.loadtxt(Path(args.labels), dtype=np.float64)
    n_in = len(mask) if mask is not None else X.shape[0]
    if labels.shape[0] != n_in:
        _fail(f"{n_in} sequences but {labels.shape[0]} labels")
    if mask is not None:
        labels = labels[mask]  # labels of the loci kept

    if args.cv and args.cv > 0:
        res = cross_val_gkmsvr(
            _as_list(X, lengths),
            labels,
            n_folds=args.cv,
            epsilon=args.epsilon,
            **_train_kwargs(args),
        )
        _write_cv_tsv(
            args.output, names, res["labels"], res["folds"], res["predictions"]
        )
        print(
            f"{args.cv}-fold SVR CV complete -> {args.output} "
            f"(r={res['r']:.4f}, R2={res['r2']:.4f}, RMSE={res['rmse']:.4f})",
            file=sys.stderr,
        )
        return

    model = train_gkmsvr(
        _as_list(X, lengths),
        labels,
        epsilon=args.epsilon,
        **_train_kwargs(args),
    )
    _save_model(model, args.output)


def cmd_ism(args: argparse.Namespace) -> None:
    from gkmsvm.backend import to_cpu
    from gkmsvm.ism import ism

    model = _load_model(args.model, device=args.device)
    names, X, lengths, _ = _load_inputs(args, args.input, _model_length(model))
    names = np.array(names)
    one_hot = _saved_one_hot(X, lengths)

    result = ism(
        model, X, lengths=lengths, batch_size=args.batch_size, verbose=args.verbose
    )
    result = to_cpu(result)

    # With --variable-length, rows are padded past their lengths
    extra = {} if lengths is None else {"lengths": lengths}
    np.savez(args.output, scores=result, one_hot=one_hot, names=names, **extra)
    print(
        f"Wrote ISM scores {result.shape} to {args.output}",
        file=sys.stderr,
    )


def cmd_explain(args: argparse.Namespace) -> None:
    from gkmsvm.backend import to_cpu
    from gkmsvm.explain import gkmexplain

    model = _load_model(args.model, device=args.device)
    _, X, lengths, _ = _load_inputs(args, args.input, _model_length(model))
    one_hot = _saved_one_hot(X, lengths)

    attr = to_cpu(
        gkmexplain(
            model,
            X,
            mode=args.mode,
            lengths=lengths,
            batch_size=args.batch_size,
            verbose=args.verbose,
        )
    )

    # Two files: sequences and attributions, each [B, 4, L] as arr_0.
    # Directly usable with: modisco motifs -s seqs.npz -a attr.npz ...
    # (with --variable-length, rows are zero past their lengths, also saved)
    seq_path = args.sequences_output
    attr_path = args.output

    extra = {} if lengths is None else {"lengths": lengths}
    np.savez(attr_path, attr.astype(np.float32), **extra)
    np.savez(seq_path, one_hot, **extra)

    print(
        f"Wrote {args.mode} attributions {attr.shape} to {attr_path}",
        file=sys.stderr,
    )
    print(
        f"Wrote sequences {one_hot.shape} to {seq_path}",
        file=sys.stderr,
    )
    if lengths is not None:
        print(
            "Records differ in length: rows are zero past their lengths (saved as "
            "'lengths'); TF-MoDISco expects one length (crop with --length)",
            file=sys.stderr,
        )
    if args.mode == "hypothetical":
        print(
            f"Run: modisco motifs -s {seq_path} -a {attr_path} "
            f"-n 2000 -o modisco_results.h5",
            file=sys.stderr,
        )


def cmd_deltasvm(args: argparse.Namespace) -> None:
    from gkmsvm.backend import to_cpu

    if str(args.weights).lower().endswith(".npz"):
        from gkmsvm.serialization import load_deltasvm_npz

        dsvm = load_deltasvm_npz(args.weights, device=args.device)
    else:
        if args.l is None:
            _fail("-l is required for text DeltaSVM weight files")
        from gkmsvm.importers.deltasvm import load_deltasvm_model

        dsvm = load_deltasvm_model(
            args.weights,
            args.l,
            include_rc=not args.no_rc,
            device=args.device,
        )

    names, X, lengths, _ = _load_inputs(args, args.input, None)

    scores = to_cpu(dsvm(X, lengths=lengths, verbose=args.verbose).flatten())
    _write_tsv(
        args.output, ("name", "score"), names, scores, header=not args.no_header
    )


def cmd_to_deltasvm(args: argparse.Namespace) -> None:
    model = _load_model(args.model, device=args.device)
    dsvm = model.to_deltasvm(
        device="cpu", query_norm=args.query_norm, verbose=args.verbose
    )

    output = Path(args.output)
    if str(output).lower().endswith(".npz"):
        from gkmsvm.serialization import save_deltasvm_npz

        save_deltasvm_npz(dsvm, output)
    else:
        _save_deltasvm_weights(dsvm, output)

    print(
        f"Converted to DeltaSVM ({dsvm.num_kmers:,}/{dsvm.weights.shape[0]:,} "
        "non-zero weights) "
        f"→ {output}",
        file=sys.stderr,
    )


def _save_deltasvm_weights(dsvm, path: Path) -> None:
    """Write DeltaSVM weights in kmer<TAB>weight format using a half-kmer lookup table."""
    from gkmsvm.backend import to_cpu
    from gkmsvm.deltasvm import _index_to_kmer

    weights = np.asarray(to_cpu(dsvm.weights), dtype=np.float64)
    k = dsvm.k
    hi_k = k // 2
    lo_k = k - hi_k
    lo_shift = 2 * lo_k
    lo_mask = (1 << lo_shift) - 1
    hi_tab = [_index_to_kmer(i, hi_k) for i in range(4**hi_k)] if hi_k > 0 else [""]
    lo_tab = [_index_to_kmer(i, lo_k) for i in range(4**lo_k)]
    nz = np.flatnonzero(weights)
    chunk = 32768
    with open(path, "w") as f:
        if not dsvm.include_rc:
            f.write("# include_rc=false (RC already in weights)\n")
        for s0 in range(0, len(nz), chunk):
            sub_idx = nz[s0 : s0 + chunk].tolist()
            sub_w = weights[nz[s0 : s0 + chunk]].tolist()
            if hi_k > 0:
                f.write(
                    "".join(
                        f"{hi_tab[idx >> lo_shift]}{lo_tab[idx & lo_mask]}\t{w:.8g}\n"
                        for idx, w in zip(sub_idx, sub_w)
                    )
                )
            else:
                f.write(
                    "".join(
                        f"{lo_tab[idx]}\t{w:.8g}\n" for idx, w in zip(sub_idx, sub_w)
                    )
                )


def cmd_score_variants(args: argparse.Namespace) -> None:
    from gkmsvm.backend import to_cpu

    model = _load_model(args.model, device=args.device)

    use_vcf = args.input is not None
    use_fa = args.ref is not None or args.alt is not None
    if use_vcf and use_fa:
        _fail("give either --ref/--alt FASTAs or -i/--input with --genome, not both")
    if use_vcf:
        if not args.genome:
            _fail("-i/--input variants require --genome")
        from gkmsvm.codec import encode_codes_batch
        from gkmsvm.fasta import variant_sequences
        from gkmsvm.inputs import _uniform_or_lengths

        length = args.length or _model_length(model) or TRAIN_LENGTH
        ref_seqs, alt_seqs, ref_names, mask = variant_sequences(
            args.input, args.genome, in_window=length
        )
        if (~mask).any():
            print(
                f"Dropped {int((~mask).sum())} of {len(mask)} variants (chromosome "
                "missing from genome or window past its end)",
                file=sys.stderr,
            )
        if not ref_seqs:
            _fail("no valid variants left after genome window extraction")
        X_ref, ref_len_arr = encode_codes_batch(ref_seqs, allow_other=True)
        X_alt, alt_len_arr = encode_codes_batch(alt_seqs, allow_other=True)
        ref_len = _uniform_or_lengths(ref_len_arr, X_ref.shape)
        alt_len = _uniform_or_lengths(alt_len_arr, X_alt.shape)
    else:
        if args.ref is None or args.alt is None:
            _fail("give both --ref and --alt, or -i/--input with --genome")
        ref_names, X_ref, ref_len, _ = _load_inputs(
            args, args.ref, _model_length(model)
        )
        _, X_alt, alt_len, _ = _load_inputs(args, args.alt, _model_length(model))
        if X_ref.shape[0] != X_alt.shape[0] or (
            not args.variable_length and X_ref.shape != X_alt.shape
        ):
            _fail(
                f"{X_ref.shape[0]} ref sequences of {X_ref.shape[-1]} bp but "
                f"{X_alt.shape[0]} alt sequences of {X_alt.shape[-1]} bp"
            )

    deltas = to_cpu(
        model.score_variants(
            X_ref,
            X_alt,
            method=args.method,
            ref_lengths=ref_len,
            alt_lengths=alt_len,
            batch_size=args.batch_size,
            verbose=args.verbose,
        )
    ).ravel()
    _write_tsv(
        args.output,
        ("name", "delta"),
        ref_names,
        deltas,
        header=not args.no_header,
    )


def cmd_negatives(args: argparse.Namespace) -> None:
    from gkmsvm.fasta import write_fasta

    if args.method == "gc-matched":
        if not args.genome:
            _fail("--method gc-matched requires --genome")
        from gkmsvm.negatives import generate_gc_matched_negatives

        neg_seqs, neg_loci = generate_gc_matched_negatives(
            args.input,
            args.genome,
            in_window=args.length or TRAIN_LENGTH,
            ratio=args.ratio,
            gc_tol=args.gc_tol,
            max_n_frac=args.max_n_frac,
            exclude_loci=args.exclude,
            seed=args.seed,
            return_loci=True,
        )
        records = list(zip(neg_loci["name"].tolist(), neg_seqs))
        write_fasta(records, args.output)
        if args.output_bed:
            with open(args.output_bed, "w") as f:
                for c, s, e, nm in zip(
                    neg_loci["chrom"],
                    neg_loci["start"],
                    neg_loci["end"],
                    neg_loci["name"],
                ):
                    f.write(f"{c}\t{int(s)}\t{int(e)}\t{nm}\n")
        print(
            f"Generated {len(neg_seqs)} GC-matched negatives -> {args.output}",
            file=sys.stderr,
        )
        return

    from gkmsvm.negatives import dinuc_shuffle

    if args.genome:
        from gkmsvm.fasta import loci_sequences, read_loci

        loci = read_loci(args.input)
        seqs, mask = loci_sequences(
            loci, args.genome, in_window=args.length or TRAIN_LENGTH
        )
        names = list(loci["name"][mask])
    else:
        from gkmsvm.fasta import read_fasta

        recs = read_fasta(args.input)
        names = [nm for nm, _ in recs]
        seqs = [s for _, s in recs]

    shuf = dinuc_shuffle(
        seqs,
        n_shuffles=args.n_shuffles,
        seed=args.seed,
        allow_other_bases=args.allow_other_bases,
    )
    out_names = (
        [f"{nm}_shuf" for nm in names]
        if args.n_shuffles == 1
        else [f"{nm}_shuf{r + 1}" for r in range(args.n_shuffles) for nm in names]
    )
    write_fasta(list(zip(out_names, shuf)), args.output)
    print(
        f"Generated {len(shuf)} dinucleotide-shuffled negatives -> {args.output}",
        file=sys.stderr,
    )


def cmd_import(args: argparse.Namespace) -> None:
    fmt = args.format
    inp = args.input
    output = Path(args.output)

    if fmt == "lsgkm":
        from gkmsvm.importers.lsgkm import load_lsgkm_model

        model = load_lsgkm_model(inp, device="cpu")
    else:
        # classic, r_gkmsvm: gkmsvm_train's files (C++ and R write the same),
        # which don't record the kernel
        from gkmsvm.importers.classic import load_classic_model

        model = load_classic_model(
            inp,
            args.svseq,
            L=args.l,
            k=args.k,
            d=args.d,
            filter_type=args.filter_type,
            include_rc=not args.no_rc,
            device="cpu",
        )

    from gkmsvm.serialization import save_npz

    save_npz(model, output)
    print(
        f"Imported {fmt} model → {output} ({model.num_support_vectors} SVs)",
        file=sys.stderr,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gkmsvm",
        description="Gapped k-mer SVM for DNA sequence analysis.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show progress.",
    )
    _add_threads_arg(parser, root=True)
    sub = parser.add_subparsers(dest="command")

    # ── predict ──────────────────────────────────────────────────────
    p = sub.add_parser("predict", help="Score sequences with a trained model.")
    p.add_argument(
        "-m", "--model", required=True, help="Model file (.npz or .model.txt)."
    )
    _add_input_arg(p)
    p.add_argument("-o", "--output", default=None, help="Output TSV (default: stdout).")
    p.add_argument(
        "--batch-size", type=int, default=None, help="Batch size (default: auto)."
    )
    p.add_argument(
        "--no-header",
        action="store_true",
        help="Omit TSV header line (LS-GKM gkmpredict format).",
    )
    _add_device_arg(p)
    _add_threads_arg(p)
    _add_input_args(p, length_default="the model's SV length", variable_length=True)

    # ── train ────────────────────────────────────────────────────────
    p = sub.add_parser("train", help="Train a gkm-SVM classifier.")
    p.add_argument(
        "-p",
        "--positives",
        required=True,
        help="Positive sequences FASTA (BED/narrowPeak with --genome).",
    )
    p.add_argument(
        "-n",
        "--negatives",
        default=None,
        help="Negative sequences FASTA (BED/narrowPeak with --genome). "
        "Optional if --dinuc-shuffle is given.",
    )
    p.add_argument(
        "--dinuc-shuffle",
        action="store_true",
        help="Generate dinucleotide-shuffled negatives from the positives.",
    )
    p.add_argument(
        "-w",
        type=float,
        default=1.0,
        help="Positives' C is w*C (as LS-GKM -w; default: 1.0).",
    )
    _add_train_args(p)

    # ── trainsvr ─────────────────────────────────────────────────────
    p = sub.add_parser("trainsvr", help="Train a gkm-SVR regressor.")
    p.add_argument(
        "-i",
        "--input",
        required=True,
        help="Sequences FASTA (BED/narrowPeak with --genome).",
    )
    p.add_argument("--labels", required=True, help="Labels file (one value per line).")
    p.add_argument(
        "--epsilon", type=float, default=0.1, help="SVR epsilon (default: 0.1)."
    )
    _add_train_args(p)

    # ── ism ──────────────────────────────────────────────────────────
    p = sub.add_parser("ism", help="In-silico mutagenesis.")
    p.add_argument("-m", "--model", required=True, help="Model file.")
    _add_input_arg(p)
    p.add_argument(
        "-o", "--output", required=True, help="Output .npz file (scores + names)."
    )
    p.add_argument(
        "--batch-size", type=int, default=None, help="Batch size (default: auto)."
    )
    _add_device_arg(p)
    _add_threads_arg(p)
    _add_input_args(
        p,
        length_default="the model's SV length (when records differ in length)",
        variable_length=True,
    )

    # ── explain ──────────────────────────────────────────────────────
    p = sub.add_parser(
        "explain",
        help="GkmExplain attribution scores.",
        epilog="Outputs two npz files for modisco: "
        "modisco motifs -s SEQS -a ATTR -n 2000 -o results.h5",
    )
    p.add_argument("-m", "--model", required=True, help="Model file.")
    _add_input_arg(p)
    p.add_argument(
        "-o",
        "--output",
        required=True,
        help="Attributions .npz file ([B,4,L] as arr_0).",
    )
    p.add_argument(
        "-s",
        "--sequences-output",
        required=True,
        help="Sequences .npz file (one-hot, [B,4,L] as arr_0).",
    )
    p.add_argument(
        "--mode",
        default="hypothetical",
        choices=["importance", "hypothetical", "perturbation"],
        help="Attribution mode (default: hypothetical).",
    )
    p.add_argument(
        "--batch-size", type=int, default=50, help="Batch size (default: 50)."
    )
    _add_device_arg(p)
    _add_threads_arg(p)
    _add_input_args(
        p,
        length_default="the model's SV length (when records differ in length)",
        variable_length=True,
    )

    # ── deltasvm ─────────────────────────────────────────────────────
    p = sub.add_parser("deltasvm", help="Score sequences with deltaSVM weights.")
    p.add_argument(
        "-w", "--weights", required=True, help="DeltaSVM weight file (.txt or .npz)."
    )
    _add_input_arg(p)
    p.add_argument("-o", "--output", default=None, help="Output TSV (default: stdout).")
    p.add_argument(
        "-l",
        type=int,
        default=None,
        help="L-mer window length (required for text weight files; read from .npz).",
    )
    p.add_argument("--no-rc", action="store_true", help="Disable reverse complement.")
    p.add_argument(
        "--no-header",
        action="store_true",
        help="Omit TSV header line.",
    )
    _add_device_arg(p)
    _add_threads_arg(p)
    _add_input_args(
        p,
        length_default="none: records must share a length, or give --length",
        variable_length=True,
    )

    # ── to-deltasvm ──────────────────────────────────────────────────
    p = sub.add_parser(
        "to-deltasvm",
        help="Convert a trained model to DeltaSVM weights.",
    )
    p.add_argument(
        "-m", "--model", required=True, help="Model file (.npz or .model.txt)."
    )
    p.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output DeltaSVM weight file (.txt or .npz).",
    )
    p.add_argument(
        "--query-norm",
        action="store_true",
        help="Keep each l-mer's normalization (weights = gkmpredict on the "
        "l-mer minus bias, as lsgkm deltaSVM weights; implied for RBF).",
    )
    _add_device_arg(p)
    _add_threads_arg(p)

    # ── score-variants ──────────────────────────────────────────────
    p = sub.add_parser(
        "score-variants",
        help="Score variant effects (kernel score delta or GkmExplain mutation impact).",
    )
    p.add_argument("-m", "--model", required=True, help="Model file.")
    p.add_argument("--ref", default=None, help="Reference sequences FASTA.")
    p.add_argument("--alt", default=None, help="Alternate sequences FASTA.")
    p.add_argument(
        "-i",
        "--input",
        default=None,
        help="Variants VCF (.vcf/.vcf.gz) or TSV (chrom pos ref alt [name]), "
        "used with --genome.",
    )
    p.add_argument("-o", "--output", default=None, help="Output TSV (default: stdout).")
    p.add_argument(
        "--method",
        default="kernel",
        choices=["kernel", "gkmexplain"],
        help="kernel: score(alt) - score(ref); gkmexplain: mutation impact "
        "(lsgkm gkmexplain -m 5). Default: kernel.",
    )
    p.add_argument(
        "--batch-size", type=int, default=None, help="Batch size (default: auto)."
    )
    p.add_argument(
        "--no-header",
        action="store_true",
        help="Omit TSV header line.",
    )
    _add_device_arg(p)
    _add_threads_arg(p)
    _add_input_args(
        p,
        length_default="the model's SV length (when records differ in length)",
        genome=True,
        variable_length=True,
    )

    # ── negatives ────────────────────────────────────────────────────
    p = sub.add_parser(
        "negatives",
        help="Generate negative sequences (dinucleotide shuffle or GC-matched genomic).",
    )
    _add_input_arg(p)
    p.add_argument(
        "-o", "--output", required=True, help="Output negative sequences FASTA (.fa/.fa.gz)."
    )
    p.add_argument(
        "--method",
        default="dinuc-shuffle",
        choices=["dinuc-shuffle", "gc-matched"],
        help="Negative generation method (default: dinuc-shuffle).",
    )
    p.add_argument(
        "--genome",
        default=None,
        help="Genome FASTA (required for gc-matched; optional for dinuc-shuffle on BED).",
    )
    p.add_argument(
        "--length",
        type=int,
        default=TRAIN_LENGTH,
        help=f"Window length in bp for BED/gc-matched inputs (default: {TRAIN_LENGTH}).",
    )
    p.add_argument(
        "--n-shuffles",
        type=int,
        default=1,
        help="Number of shuffled copies per sequence (dinuc-shuffle; default: 1).",
    )
    p.add_argument(
        "--ratio",
        type=float,
        default=1.0,
        help="Target negatives per positive (gc-matched; default: 1.0).",
    )
    p.add_argument(
        "--gc-tol",
        type=float,
        default=0.02,
        help="GC-content bin width (gc-matched; default: 0.02).",
    )
    p.add_argument(
        "--max-n-frac",
        type=float,
        default=0.05,
        help="Max non-ACGT fraction per negative window (gc-matched; default: 0.05).",
    )
    p.add_argument(
        "--exclude",
        default=None,
        help="Optional BED file of regions to exclude (e.g. blacklist, gc-matched).",
    )
    p.add_argument(
        "--output-bed",
        default=None,
        help="Optional BED file of sampled negative loci (gc-matched).",
    )
    p.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility."
    )
    p.add_argument(
        "--allow-other-bases",
        action="store_true",
        help="Read non-ACGTN letters as N (dinuc-shuffle).",
    )

    # ── import ───────────────────────────────────────────────────────
    p = sub.add_parser("import", help="Import external model format to .npz.")
    p.add_argument("-i", "--input", required=True, help="Input model file.")
    p.add_argument("-o", "--output", required=True, help="Output .npz file.")
    p.add_argument(
        "-f",
        "--format",
        required=True,
        choices=["lsgkm", "classic", "r_gkmsvm"],
        help="Source format.",
    )
    # gkmsvm_train's PREFIX_svalpha.out + PREFIX_svseq.fa record no kernel
    g = p.add_argument_group(
        "classic/R gkmSVM PREFIX_svalpha.out models (the kernel gkmsvm_kernel used)"
    )
    g.add_argument(
        "--svseq", default=None, help="PREFIX_svseq.fa (default: next to the input)."
    )
    g.add_argument("-l", type=int, default=10, help="Word length (default: 10).")
    g.add_argument(
        "-k", type=int, default=6, help="Informative positions (default: 6)."
    )
    g.add_argument("-d", type=int, default=3, help="Max mismatches (default: 3).")
    g.add_argument(
        "-t",
        "--filter-type",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="gkmsvm_kernel -t (R useTgkm): 0 full, 1 truncated (default), "
        "2 gkm counts.",
    )
    g.add_argument(
        "--no-rc", action="store_true", help="Without reverse complements (-R)."
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if getattr(args, "threads", None) is not None:
        from gkmsvm._threading import set_num_threads

        set_num_threads(args.threads)

    dispatch = {
        "predict": cmd_predict,
        "train": cmd_train,
        "trainsvr": cmd_trainsvr,
        "ism": cmd_ism,
        "explain": cmd_explain,
        "deltasvm": cmd_deltasvm,
        "to-deltasvm": cmd_to_deltasvm,
        "score-variants": cmd_score_variants,
        "negatives": cmd_negatives,
        "import": cmd_import,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
