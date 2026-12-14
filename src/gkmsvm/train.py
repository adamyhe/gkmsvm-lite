"""Training: fit gkm-SVM (classification) and gkm-SVR (regression)."""

from __future__ import annotations

import numpy as np

from gkmsvm.backend import (
    HAS_CUPY,
    HAS_MLX,
    cuda_available,
    get_array_module,
    is_mlx,
    to_cpu,
    to_gpu,
    to_mlx,
)
from gkmsvm.codec import encode_codes_batch, to_codes
from gkmsvm.inputs import _uniform_or_lengths, as_batch
from gkmsvm.svm import KERNEL_BUILDERS, GkmSVM, resolve_kernel_type

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train_gkmsvm(
    pos_seqs,
    neg_seqs,
    *,
    kernel_type: str | int = "estimated",
    l: int = 11,
    k: int = 7,
    d: int = 3,
    C: float = 1.0,
    pos_weight: float = 1.0,
    gamma: float = 1.0,
    M: int | None = None,
    H: float | None = None,
    include_rc: bool = True,
    solver: str = "auto",
    n_components: int | None = None,
    cache_size: int | None = None,
    tol: float = 1e-3,
    max_iter: int = 10_000_000,
    max_gram_gb: float | None = None,
    sv_chunk_size: int | None = None,
    gram_chunk_size: int = 1000,
    device: str = "auto",
    allow_other_bases: bool = False,
    n_shuffles: int = 1,
    random_state: int | None = 42,
    verbose: bool = False,
) -> GkmSVM:
    """Train a gapped k-mer SVM classifier on positive and negative sequences.

    Args:
        pos_seqs: Positive sequences — list of DNA strings or [4, L] arrays,
            or an [N+, 4, L] array. Lengths may differ (LS-GKM trains on raw
            peaks that way); the main pipeline uses fixed windows
            (docs/design/variable-length.md).
        neg_seqs: Negative sequences, as ``pos_seqs``, or ``"dinuc_shuffle"``
            to generate dinucleotide-shuffled negatives from ``pos_seqs``
            (using ``random_state`` as the shuffle seed and ``n_shuffles``
            copies per positive). Dinucleotide-shuffled negatives are suited to
            motif discovery; for genomic peak classification or variant scoring
            consider GC-matched genomic negatives
            (:func:`gkmsvm.generate_gc_matched_negatives`).
        kernel_type: Kernel mode — alias, internal name, or -t integer.
        l: L-mer window length.
        k: Number of informative positions.
        d: Maximum mismatch depth.
        C: SVM regularization parameter.
        pos_weight: The positives' C is pos_weight * C (LS-GKM ``-w``), for
            unbalanced sets.
        gamma: RBF gamma (for -t 3, -t 5).
        M: Weight of the center window, 1-255 (-t 4, -t 5; default 50, as LS-GKM).
        H: Half-life of the window weights in bp (-t 4, -t 5; default 50).
        include_rc: Include reverse complement in kernel.
        solver: ``"auto"`` (``"libsvm"`` when the N x N Gram, with the
            training run's other memory, fits in available RAM and the Gram
            is under ``max_gram_gb``, else ``"smo"``),
            ``"libsvm"`` (precomputed Gram in host RAM, tiles computed on
            ``device``, solved by sklearn's LIBSVM), ``"smo"`` (column-cached
            SMO, O(cache_size x N) memory), or ``"nystrom"`` (Nyström
            low-rank approximation: fewer kernel evaluations, approximate).
        n_components: Number of landmark points for Nyström approximation
            (the model's support vectors are these landmarks). Defaults to
            ``min(N, max(2000, int(sqrt(N) * 20)))``.
        cache_size: Number of kernel columns to cache (SMO only); None sizes
            it from available RAM.
        tol: KKT violation tolerance (SMO only).
        max_iter: Maximum SMO iterations.
        max_gram_gb: Largest Gram matrix (GB) ``solver="auto"`` may allocate.
            On shared compute, set this to your allocation limit. ``None``
            uses automatic memory detection.
        sv_chunk_size: ``sv_chunk_size`` of the returned model (GkmExplain).
        gram_chunk_size: Tile size for Gram matrix computation (libsvm, nystrom).
        device: Where to train: ``"auto"`` (CUDA, else MLX, if available),
            ``"cuda"``, ``"mlx"``, or ``"cpu"``. The returned model is on
            CPU; move it with ``model.cuda()`` or ``model.mlx()``.
        allow_other_bases: Read letters other than ACGTN in DNA strings as N
            (scored as A, as LS-GKM reads them) instead of raising.
        verbose: Show progress.

    Returns:
        A trained GkmSVM model.
    """
    pos = _to_codes(pos_seqs, allow_other_bases)
    neg, _ = _resolve_negatives(
        pos,
        neg_seqs,
        n_shuffles=n_shuffles,
        allow_other_bases=allow_other_bases,
        random_state=random_state,
    )
    X, lengths = _concat([pos, neg])
    _check_lengths(X, lengths, l)
    X = _move_to_device(X, device, verbose)
    y = np.array([1] * pos[0].shape[0] + [-1] * neg[0].shape[0])
    _check_solver(solver)
    if solver == "auto":
        solver = _auto_solver(X.shape[0], max_gram_gb)
    return _fit(
        X,
        y,
        solver,
        C=C,
        kernel_type=kernel_type,
        l=l,
        k=k,
        d=d,
        gamma=gamma,
        M=M,
        H=H,
        include_rc=include_rc,
        n_components=n_components,
        gram_chunk_size=gram_chunk_size,
        sv_chunk_size=sv_chunk_size,
        verbose=verbose,
        smo_args={"cache_size": cache_size, "tol": tol, "max_iter": max_iter},
        lengths=lengths,
        pos_weight=pos_weight,
        random_state=random_state,
    )


def train_gkmsvr(
    sequences,
    labels,
    *,
    kernel_type: str | int = "estimated",
    l: int = 11,
    k: int = 7,
    d: int = 3,
    C: float = 1.0,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    M: int | None = None,
    H: float | None = None,
    include_rc: bool = True,
    solver: str = "auto",
    n_components: int | None = None,
    cache_size: int | None = None,
    tol: float = 1e-3,
    max_iter: int = 10_000_000,
    max_gram_gb: float | None = None,
    sv_chunk_size: int | None = None,
    gram_chunk_size: int = 1000,
    device: str = "auto",
    allow_other_bases: bool = False,
    random_state: int | None = 42,
    verbose: bool = False,
) -> GkmSVM:
    """Train a gapped k-mer SVR (epsilon-SVR) for regression.

    Predicts continuous values from DNA sequences using the gapped
    k-mer kernel, LIBSVM's epsilon-SVR (as lsgkm-svr's gkmtrain -y 3).

    Args:
        sequences: DNA sequences — list of strings or [4, L] arrays (lengths
            may differ, as in train_gkmsvm), or an [N, 4, L] array.
        labels: [N] continuous target values (list or array).
        kernel_type: Kernel mode — alias, internal name, or -t integer.
        l: L-mer window length.
        k: Number of informative positions.
        d: Maximum mismatch depth.
        C: Regularization parameter.
        epsilon: Epsilon-tube width — errors within ±epsilon are ignored.
        gamma: RBF gamma (for -t 3, -t 5).
        M: Weight of the center window, 1-255 (-t 4, -t 5; default 50, as LS-GKM).
        H: Half-life of the window weights in bp (-t 4, -t 5; default 50).
        include_rc: Include reverse complement in kernel.
        solver: As train_gkmsvm: ``"auto"``, ``"libsvm"`` (precomputed Gram +
            sklearn's SVR), ``"smo"`` (column-cached SMO over the 2N dual
            variables, O(cache_size x N) memory), or ``"nystrom"``.
        n_components: Number of landmark points for Nyström approximation
            (as in :func:`train_gkmsvm`).
        cache_size: Number of kernel columns to cache (SMO only); None sizes
            it from available RAM.
        tol: KKT violation tolerance (SMO only).
        max_iter: Maximum SMO iterations.
        max_gram_gb: Largest Gram matrix (GB) ``solver="auto"`` may allocate.
        sv_chunk_size: ``sv_chunk_size`` of the returned model (GkmExplain).
        gram_chunk_size: Tile size for Gram matrix computation.
        device: Where to train: ``"auto"`` (CUDA, else MLX, if available),
            ``"cuda"``, ``"mlx"``, or ``"cpu"``. The returned model is on
            CPU; move it with ``model.cuda()`` or ``model.mlx()``.
        allow_other_bases: Read letters other than ACGTN in DNA strings as N
            (scored as A, as LS-GKM reads them) instead of raising.
        verbose: Show progress.

    Returns:
        A trained GkmSVM model. Scores are predicted continuous values.
    """
    _check_solver(solver)
    X, lengths = _to_codes(sequences, allow_other_bases)
    _check_lengths(X, lengths, l)
    X = _move_to_device(X, device, verbose)
    y = np.asarray(labels, dtype=np.float64)
    if y.shape[0] != X.shape[0]:
        raise ValueError(
            f"Number of labels ({y.shape[0]}) must match "
            f"number of sequences ({X.shape[0]})"
        )
    if solver == "auto":
        solver = _auto_solver(X.shape[0], max_gram_gb)
    return _fit(
        X,
        y,
        solver,
        C=C,
        epsilon=epsilon,
        kernel_type=kernel_type,
        l=l,
        k=k,
        d=d,
        gamma=gamma,
        M=M,
        H=H,
        include_rc=include_rc,
        n_components=n_components,
        gram_chunk_size=gram_chunk_size,
        sv_chunk_size=sv_chunk_size,
        verbose=verbose,
        smo_args={"cache_size": cache_size, "tol": tol, "max_iter": max_iter},
        lengths=lengths,
        random_state=random_state,
    )


def cross_val_gkmsvm(
    pos_seqs,
    neg_seqs,
    *,
    n_folds: int = 5,
    kernel_type: str | int = "estimated",
    l: int = 11,
    k: int = 7,
    d: int = 3,
    C: float = 1.0,
    pos_weight: float = 1.0,
    gamma: float = 1.0,
    M: int | None = None,
    H: float | None = None,
    include_rc: bool = True,
    solver: str = "auto",
    n_components: int | None = None,
    cache_size: int | None = None,
    tol: float = 1e-3,
    max_iter: int = 10_000_000,
    max_gram_gb: float | None = None,
    sv_chunk_size: int | None = None,
    gram_chunk_size: int = 1000,
    device: str = "auto",
    allow_other_bases: bool = False,
    n_shuffles: int = 1,
    random_state: int | None = 42,
    return_models: bool = False,
    verbose: bool = False,
) -> dict:
    """Stratified K-fold cross-validation for gkm-SVM classification (LS-GKM ``-x``).

    ``neg_seqs`` may be ``"dinuc_shuffle"`` to generate ``n_shuffles``
    dinucleotide-shuffled negatives per positive; in that mode each positive and
    its shuffled copy(s) are placed in the same fold to prevent train/validation
    leakage.

    When ``solver`` resolves to ``"libsvm"``, the N x N Gram matrix is computed
    once and sliced per fold, avoiding redundant kernel evaluations across folds.

    Returns:
        Dict with keys ``predictions`` ([N] out-of-fold decision values),
        ``labels`` ([N] +1/-1), ``folds`` ([N] fold index 0..n_folds-1),
        ``auroc``, ``auprc``, ``fold_auroc``, ``fold_auprc``, and (when
        ``return_models=True``) ``models``.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold

    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    pos = _to_codes(pos_seqs, allow_other_bases)
    neg, paired = _resolve_negatives(
        pos,
        neg_seqs,
        n_shuffles=n_shuffles,
        allow_other_bases=allow_other_bases,
        random_state=random_state,
    )
    X_cpu, lengths = _concat([pos, neg])
    _check_lengths(X_cpu, lengths, l)
    n_pos = pos[0].shape[0]
    y = np.array([1] * n_pos + [-1] * neg[0].shape[0])
    N = X_cpu.shape[0]
    _check_solver(solver)
    if solver == "auto":
        solver = _auto_solver(N, max_gram_gb)

    if paired:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        splits = []
        for tr_p, va_p in kf.split(np.zeros(n_pos)):
            tr = np.concatenate(
                [tr_p] + [n_pos + rep * n_pos + tr_p for rep in range(n_shuffles)]
            )
            va = np.concatenate(
                [va_p] + [n_pos + rep * n_pos + va_p for rep in range(n_shuffles)]
            )
            splits.append((tr, va))
    else:
        skf = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=random_state
        )
        splits = list(skf.split(np.zeros(N), y))
    preds = np.empty(N, dtype=np.float64)
    folds = np.empty(N, dtype=np.int64)
    models = []

    if solver == "libsvm":
        from gkmsvm.gram import compute_gram

        kernel, resolved_type, kernel_params = _build_kernel(
            kernel_type, l, k, d, gamma, M, H, include_rc
        )
        X_dev = _move_to_device(X_cpu, device, verbose)
        gram = np.empty((N, N), dtype=np.float64)
        compute_gram(
            kernel,
            X_dev,
            chunk_size=gram_chunk_size,
            verbose=verbose,
            out=gram,
            lengths=lengths,
        )
        for fold_idx, (tr, va) in enumerate(splits):
            clf = _fit_sklearn(
                gram[np.ix_(tr, tr)],
                y[tr],
                C,
                pos_weight=pos_weight,
                tol=tol,
                verbose=verbose,
            )
            sv_tr = tr[clf.support_]
            coefs = clf.dual_coef_[0]
            bias = float(clf.intercept_[0])
            preds[va] = gram[np.ix_(va, sv_tr)] @ coefs + bias
            folds[va] = fold_idx
            if return_models:
                sv_seqs = X_cpu[sv_tr]
                sv_len = None
                if lengths is not None:
                    sv_len = lengths[sv_tr]
                    sv_seqs = sv_seqs[:, : int(sv_len.max())]
                models.append(
                    GkmSVM(
                        support_sequences=sv_seqs,
                        coefficients=np.asarray(coefs, dtype=np.float64),
                        bias=bias,
                        kernel_type=resolved_type,
                        kernel_params=kernel_params,
                        svm_type="c_svc",
                        sv_chunk_size=sv_chunk_size,
                        sv_lengths=sv_len,
                    )
                )
        del gram
    else:
        for fold_idx, (tr, va) in enumerate(splits):
            X_tr = _move_to_device(X_cpu[tr], device, verbose)
            len_tr = None if lengths is None else lengths[tr]
            if len_tr is not None:
                X_tr = X_tr[:, : int(len_tr.max())]
            model = _fit(
                X_tr,
                y[tr],
                solver,
                C=C,
                kernel_type=kernel_type,
                l=l,
                k=k,
                d=d,
                gamma=gamma,
                M=M,
                H=H,
                include_rc=include_rc,
                n_components=n_components,
                gram_chunk_size=gram_chunk_size,
                sv_chunk_size=sv_chunk_size,
                verbose=verbose,
                smo_args={"cache_size": cache_size, "tol": tol, "max_iter": max_iter},
                lengths=len_tr,
                pos_weight=pos_weight,
                random_state=random_state,
            )
            len_va = None if lengths is None else lengths[va]
            if is_mlx(X_tr):
                model.mlx()
            elif get_array_module(X_tr) is not np:
                model.cuda()
            preds[va] = to_cpu(model(X_cpu[va], lengths=len_va)).ravel()
            folds[va] = fold_idx
            if return_models:
                model.cpu()
                models.append(model)

    y_bin = (y > 0).astype(int)
    fold_auroc = [float(roc_auc_score(y_bin[va], preds[va])) for _, va in splits]
    fold_auprc = [
        float(average_precision_score(y_bin[va], preds[va])) for _, va in splits
    ]
    out = {
        "predictions": preds,
        "labels": y,
        "folds": folds,
        "auroc": float(roc_auc_score(y_bin, preds)),
        "auprc": float(average_precision_score(y_bin, preds)),
        "fold_auroc": fold_auroc,
        "fold_auprc": fold_auprc,
    }
    if return_models:
        out["models"] = models
    return out


def cross_val_gkmsvr(
    sequences,
    labels,
    *,
    n_folds: int = 5,
    kernel_type: str | int = "estimated",
    l: int = 11,
    k: int = 7,
    d: int = 3,
    C: float = 1.0,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    M: int | None = None,
    H: float | None = None,
    include_rc: bool = True,
    solver: str = "auto",
    n_components: int | None = None,
    cache_size: int | None = None,
    tol: float = 1e-3,
    max_iter: int = 10_000_000,
    max_gram_gb: float | None = None,
    sv_chunk_size: int | None = None,
    gram_chunk_size: int = 1000,
    device: str = "auto",
    allow_other_bases: bool = False,
    random_state: int | None = 42,
    return_models: bool = False,
    verbose: bool = False,
) -> dict:
    """K-fold cross-validation for gkm-SVR regression.

    When ``solver`` resolves to ``"libsvm"``, the N x N Gram matrix is computed
    once and sliced per fold.

    Returns:
        Dict with keys ``predictions``, ``labels``, ``folds``, ``r`` (Pearson),
        ``r2``, ``rmse``, ``fold_r``, ``fold_rmse``, and (when
        ``return_models=True``) ``models``.
    """
    from sklearn.model_selection import KFold

    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    _check_solver(solver)
    X_cpu, lengths = _to_codes(sequences, allow_other_bases)
    _check_lengths(X_cpu, lengths, l)
    y = np.asarray(labels, dtype=np.float64)
    N = X_cpu.shape[0]
    if y.shape[0] != N:
        raise ValueError(
            f"Number of labels ({y.shape[0]}) must match number of sequences ({N})"
        )
    if solver == "auto":
        solver = _auto_solver(N, max_gram_gb)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    splits = list(kf.split(np.zeros(N)))
    preds = np.empty(N, dtype=np.float64)
    folds = np.empty(N, dtype=np.int64)
    models = []

    if solver == "libsvm":
        from gkmsvm.gram import compute_gram

        kernel, resolved_type, kernel_params = _build_kernel(
            kernel_type, l, k, d, gamma, M, H, include_rc
        )
        X_dev = _move_to_device(X_cpu, device, verbose)
        gram = np.empty((N, N), dtype=np.float64)
        compute_gram(
            kernel,
            X_dev,
            chunk_size=gram_chunk_size,
            verbose=verbose,
            out=gram,
            lengths=lengths,
        )
        for fold_idx, (tr, va) in enumerate(splits):
            clf = _fit_sklearn(
                gram[np.ix_(tr, tr)],
                y[tr],
                C,
                epsilon=epsilon,
                tol=tol,
                verbose=verbose,
            )
            sv_tr = tr[clf.support_]
            coefs = clf.dual_coef_[0]
            bias = float(clf.intercept_[0])
            preds[va] = gram[np.ix_(va, sv_tr)] @ coefs + bias
            folds[va] = fold_idx
            if return_models:
                sv_seqs = X_cpu[sv_tr]
                sv_len = None
                if lengths is not None:
                    sv_len = lengths[sv_tr]
                    sv_seqs = sv_seqs[:, : int(sv_len.max())]
                models.append(
                    GkmSVM(
                        support_sequences=sv_seqs,
                        coefficients=np.asarray(coefs, dtype=np.float64),
                        bias=bias,
                        kernel_type=resolved_type,
                        kernel_params=kernel_params,
                        svm_type="epsilon_svr",
                        sv_chunk_size=sv_chunk_size,
                        sv_lengths=sv_len,
                    )
                )
        del gram
    else:
        for fold_idx, (tr, va) in enumerate(splits):
            X_tr = _move_to_device(X_cpu[tr], device, verbose)
            len_tr = None if lengths is None else lengths[tr]
            if len_tr is not None:
                X_tr = X_tr[:, : int(len_tr.max())]
            model = _fit(
                X_tr,
                y[tr],
                solver,
                C=C,
                epsilon=epsilon,
                kernel_type=kernel_type,
                l=l,
                k=k,
                d=d,
                gamma=gamma,
                M=M,
                H=H,
                include_rc=include_rc,
                n_components=n_components,
                gram_chunk_size=gram_chunk_size,
                sv_chunk_size=sv_chunk_size,
                verbose=verbose,
                smo_args={"cache_size": cache_size, "tol": tol, "max_iter": max_iter},
                lengths=len_tr,
                random_state=random_state,
            )
            len_va = None if lengths is None else lengths[va]
            if is_mlx(X_tr):
                model.mlx()
            elif get_array_module(X_tr) is not np:
                model.cuda()
            preds[va] = to_cpu(model(X_cpu[va], lengths=len_va)).ravel()
            folds[va] = fold_idx
            if return_models:
                model.cpu()
                models.append(model)

    def _pearson(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    def _rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    out = {
        "predictions": preds,
        "labels": y,
        "folds": folds,
        "r": _pearson(y, preds),
        "r2": float(r2),
        "rmse": _rmse(y, preds),
        "fold_r": [_pearson(y[va], preds[va]) for _, va in splits],
        "fold_rmse": [_rmse(y[va], preds[va]) for _, va in splits],
    }
    if return_models:
        out["models"] = models
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_negatives(
    pos: tuple[np.ndarray, np.ndarray | None],
    neg_seqs,
    *,
    n_shuffles: int,
    allow_other_bases: bool,
    random_state: int | None,
) -> tuple[tuple[np.ndarray, np.ndarray | None], bool]:
    """Encode ``neg_seqs`` or generate dinuc-shuffled negatives from ``pos``.

    Returns ``((codes, lengths), paired)`` where ``paired`` is True when
    negatives were generated from ``pos`` via ``neg_seqs="dinuc_shuffle"``.
    """
    if isinstance(neg_seqs, str):
        if neg_seqs == "dinuc_shuffle":
            from gkmsvm.negatives import dinuc_shuffle_codes

            return (
                dinuc_shuffle_codes(
                    pos[0], pos[1], n_shuffles=n_shuffles, seed=random_state
                ),
                True,
            )
        raise ValueError(
            f"Unknown neg_seqs option {neg_seqs!r}; pass negative sequences "
            "or 'dinuc_shuffle'."
        )
    if neg_seqs is None:
        raise TypeError(
            "neg_seqs cannot be None; pass negative sequences or "
            "neg_seqs='dinuc_shuffle'."
        )
    return _to_codes(neg_seqs, allow_other_bases), False


def _check_solver(solver: str) -> None:
    if solver not in ("auto", "libsvm", "nystrom", "smo"):
        raise ValueError(
            f"Unknown solver {solver!r}. Use 'auto', 'libsvm', 'nystrom', or 'smo'."
        )


def _auto_solver(N: int, max_gram_gb: float | None) -> str:
    """ "libsvm" when the N x N Gram fits in RAM and under max_gram_gb, else "smo"."""
    gram_gb = N * N * 8 / 1024**3
    capped = max_gram_gb is not None and gram_gb > max_gram_gb
    if not capped and _gram_fits_on_cpu(N):
        return "libsvm"
    import warnings

    warnings.warn(
        f"Gram matrix ({gram_gb:.1f} GB) does not fit in memory — falling back to "
        f"column-cached SMO, which is slower than a precomputed Gram. Consider "
        f"downsampling or solver='nystrom' for faster, O(N*m)-memory approximate training.",
        stacklevel=3,
    )
    return "smo"


def _move_to_device(X: np.ndarray, device: str, verbose: bool) -> np.ndarray:
    """Move training data to the requested accelerator.

    For MLX, conservative memory policy: auto-detection only engages when
    training data fits within 25% of available system RAM, to avoid pressure
    on unified memory (macOS users are typically running other applications).
    """
    if device == "auto":
        if cuda_available():
            device = "cuda"
        elif not HAS_MLX:
            return X
        else:
            data_bytes = X.nbytes
            available = _available_memory(np)
            if data_bytes > available * 0.25:
                if verbose:
                    data_mb = data_bytes / 1024**2
                    avail_mb = available / 1024**2
                    print(
                        f"Training data ({data_mb:.0f} MB) exceeds 25% of "
                        f"available memory ({avail_mb:.0f} MB) — staying on CPU"
                    )
                return X
            device = "mlx"
    if device == "cpu":
        return X
    if device in ("cuda", "gpu"):
        if not HAS_CUPY:
            raise RuntimeError(
                'CuPy is not installed. Install with: uv pip install "gkmsvm-lite[gpu]"'
            )
        if verbose:
            print("Moving training data to CUDA GPU")
        return to_gpu(X)
    if device == "mlx":
        if not HAS_MLX:
            raise RuntimeError(
                'MLX is not installed. Install with: uv pip install "gkmsvm-lite[mlx]"'
            )
        if verbose:
            print("Moving training data to MLX")
        return to_mlx(X)
    raise ValueError(f"Unknown device {device!r}. Use 'auto', 'cpu', 'cuda', or 'mlx'.")


def _build_kernel(kernel_type, l, k, d, gamma, M, H, include_rc):
    """Resolve kernel type, build params dict, instantiate kernel."""
    kernel_type = resolve_kernel_type(kernel_type)
    kernel_params = {"L": l, "k": k, "d": d, "include_rc": include_rc}
    if kernel_type in ("gkmrbf", "wgkmrbf", "gkm_cnt_rbf"):
        kernel_params["gamma"] = gamma
    if kernel_type in ("wgkm", "wgkmrbf"):
        kernel_params["M"] = 50 if M is None else M  # LS-GKM defaults
        kernel_params["H"] = 50.0 if H is None else H
    kernel = KERNEL_BUILDERS[kernel_type](kernel_params)
    return kernel, kernel_type, kernel_params


def _fit(
    X,
    y,
    solver,
    *,
    C,
    kernel_type,
    l,
    k,
    d,
    gamma,
    M,
    H,
    include_rc,
    n_components,
    gram_chunk_size,
    sv_chunk_size,
    verbose,
    epsilon=None,
    smo_args=None,
    lengths=None,
    pos_weight=1.0,
    random_state=42,
) -> GkmSVM:
    """Train with `solver` ("libsvm", "nystrom" or "smo") and build the model.
    lengths: [N] sequence lengths when they differ (X padded to the longest)."""
    kernel, kernel_type, kernel_params = _build_kernel(
        kernel_type,
        l,
        k,
        d,
        gamma,
        M,
        H,
        include_rc,
    )
    if solver == "smo":
        from gkmsvm.solver import smo_solve, smo_svr_solve

        if verbose:
            print(
                f"Training with SMO solver (N={X.shape[0]}, "
                f"cache={smo_args['cache_size']})..."
            )
        if epsilon is not None:
            coefs, bias = smo_svr_solve(
                kernel,
                X,
                y,
                C=C,
                epsilon=epsilon,
                verbose=verbose,
                lengths=lengths,
                **smo_args,
            )
        else:
            coefs, bias = smo_solve(
                kernel,
                X,
                y,
                C=C,
                verbose=verbose,
                lengths=lengths,
                pos_weight=pos_weight,
                **smo_args,
            )
        sv_idx = np.flatnonzero(np.abs(coefs) > 1e-10)
        coefs = coefs[sv_idx]
    elif solver == "nystrom":
        sv_idx, coefs, bias = _fit_nystrom(
            kernel,
            X,
            y,
            C=C,
            epsilon=epsilon,
            pos_weight=pos_weight,
            n_components=n_components,
            chunk_size=gram_chunk_size,
            tol=smo_args["tol"] if smo_args else 1e-3,
            max_iter=smo_args["max_iter"] if smo_args else 20_000,
            random_state=random_state,
            verbose=verbose,
            lengths=lengths,
        )
    else:
        from gkmsvm.gram import compute_gram

        N = X.shape[0]
        gram = np.empty((N, N), dtype=np.float64)  # host RAM; tiles on X's device
        if verbose:
            print(f"Computing {N}x{N} Gram matrix ({N * N:,} kernel evaluations)...")
        compute_gram(
            kernel,
            X,
            chunk_size=gram_chunk_size,
            verbose=verbose,
            out=gram,
            lengths=lengths,
        )
        clf = _fit_sklearn(
            gram,
            y,
            C,
            epsilon=epsilon,
            verbose=verbose,
            pos_weight=pos_weight,
            tol=smo_args["tol"] if smo_args else 1e-3,
        )
        del gram
        sv_idx, coefs, bias = clf.support_, clf.dual_coef_[0], float(clf.intercept_[0])

    sv_seqs = to_cpu(X)[sv_idx]
    sv_lengths = None
    if lengths is not None:
        sv_lengths = lengths[sv_idx]
        sv_seqs = sv_seqs[:, : int(sv_lengths.max())]
    coefs = np.asarray(coefs, dtype=np.float64)
    if verbose:
        print(
            f"Training complete: {len(sv_idx)} support vectors "
            f"({int((coefs > 0).sum())} positive coefficients)"
        )
    return GkmSVM(
        support_sequences=sv_seqs,
        coefficients=coefs,
        bias=bias,
        kernel_type=kernel_type,
        kernel_params=kernel_params,
        svm_type="epsilon_svr" if epsilon is not None else "c_svc",
        sv_chunk_size=sv_chunk_size,
        sv_lengths=sv_lengths,
    )


def _fit_sklearn(
    gram, y, C, *, epsilon=None, verbose=False, pos_weight=1.0, tol=1e-3
):
    """Fit SVC or SVR with a precomputed kernel matrix; SVC's positives get C
    pos_weight * C."""
    from sklearn.svm import SVC, SVR

    if epsilon is not None:
        clf = SVR(C=C, epsilon=epsilon, tol=tol, kernel="precomputed")
    else:
        weights = None if pos_weight == 1.0 else {1: pos_weight}
        clf = SVC(C=C, tol=tol, kernel="precomputed", class_weight=weights)
    if verbose:
        print(f"Fitting {type(clf).__name__} with sklearn...")
    clf.fit(gram, y)
    return clf


def _fit_nystrom(
    kernel,
    X,
    y,
    *,
    C: float,
    epsilon: float | None,
    pos_weight: float,
    n_components: int | None,
    chunk_size: int,
    tol: float,
    max_iter: int,
    random_state: int | None,
    verbose: bool,
    lengths=None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """O(N * m) memory Nyström SVM/SVR over m landmark sequences.

    Computes K_mm (m x m) and K_nm (N x m), maps samples into the r-dimensional
    Nyström feature space Z = K_nm @ M (M = U_r Lambda_r^{-1/2}), and fits a
    linear SVM/SVR directly on Z (no N x N matrix). Mapping the linear weights
    back via c = M @ w gives a compact model with at most m support vectors
    (the landmarks) whose exact-kernel score sum_j c_j K(x, L_j) + b equals
    z(x)^T w + b identically.
    """
    from sklearn.svm import LinearSVC, LinearSVR

    from gkmsvm.gram import compute_gram

    N = X.shape[0]
    if n_components is None:
        # The model's SVs are the m landmarks, so it needs more of them than a
        # Nyström Gram fed to an exact-kernel model would: held-out AUROC
        # (GM12878, -t 2 l=10) matches the old dense-Gram path's default at
        # 2,000 / 4,000 landmarks for N = 8k / 20-40k
        n_components = min(N, max(2000, int(np.sqrt(N) * 20)))
    m = min(n_components, N)
    if verbose:
        print(f"Nyström approximation: {m} landmarks from {N} samples")

    rng = np.random.RandomState(random_state)
    landmark_idx = np.sort(rng.choice(N, size=m, replace=False))
    X_cpu = to_cpu(X)
    if is_mlx(X):
        X_landmarks = to_mlx(X_cpu[landmark_idx])
    elif get_array_module(X) is not np:
        X_landmarks = to_gpu(X_cpu[landmark_idx])
    else:
        X_landmarks = X_cpu[landmark_idx]

    lm_lengths = None if lengths is None else lengths[landmark_idx]
    K_nm = np.empty((N, m), dtype=np.float64)
    compute_gram(
        kernel,
        X,
        X_landmarks,
        chunk_size=chunk_size,
        verbose=verbose,
        out=K_nm,
        lengths=lengths,
        y_lengths=lm_lengths,
    )
    # K_mm is already the landmark submatrix of K_nm (no second Gram build)
    sub = K_nm[landmark_idx]
    K_mm = 0.5 * (sub + sub.T)
    del sub

    # Prefer Cholesky + in-place right-side triangular solve Z L^T = K_nm
    # (3x faster than eigh and overwrites K_nm in-place with zero extra N x m
    # allocation); fall back to eigh for indefinite or ill-conditioned K_mm.
    from scipy.linalg import LinAlgError, cholesky, solve_triangular

    L = None
    try:
        L_cand = cholesky(K_mm, lower=True, overwrite_a=False, check_finite=False)
        diag_sq = np.diag(L_cand) ** 2
        if diag_sq.min() > max(1e-10, float(K_mm.diagonal().max()) * 1e-8):
            L = L_cand
    except LinAlgError:
        pass

    if L is not None:
        del K_mm
        if verbose:
            print(f"Effective rank: {m}/{m} (Cholesky)")
        # K_nm is C-contiguous (N, m), so K_nm.T is Fortran-contiguous (m, N):
        # solve_triangular overwrites K_nm in place with Z = K_nm @ L^{-T}
        solve_triangular(
            L, K_nm.T, lower=True, overwrite_b=True, check_finite=False
        )
        features = K_nm
        M = None
    else:
        eigenvalues, U = np.linalg.eigh(K_mm)
        del K_mm
        valid = eigenvalues > max(1e-10, eigenvalues.max() * 1e-8)
        r = int(valid.sum())
        if verbose:
            print(f"Effective rank: {r}/{m} (eigh)")
        M = U[:, valid] / np.sqrt(eigenvalues[valid])[None, :]
        del U
        # Overwrite K_nm[:, :r] in row chunks to avoid a second N x m buffer
        row_chunk = max(1, 64_000_000 // max(1, 8 * m))
        for s in range(0, N, row_chunk):
            e = min(s + row_chunk, N)
            K_nm[s:e, :r] = K_nm[s:e] @ M
        features = K_nm if r == m else np.ascontiguousarray(K_nm[:, :r])

    lin_max_iter = min(max_iter, 50_000)
    if epsilon is not None:
        clf = LinearSVR(
            C=C,
            epsilon=epsilon,
            loss="squared_epsilon_insensitive",
            dual=False,
            intercept_scaling=5.0,
            tol=min(tol, 1e-4),
            max_iter=lin_max_iter,
            random_state=random_state,
        )
        clf.fit(features, y)
        w = clf.coef_.ravel()
    else:
        weights = None if pos_weight == 1.0 else {1: pos_weight}
        clf = LinearSVC(
            C=C,
            loss="squared_hinge",
            dual=False,
            intercept_scaling=5.0,
            class_weight=weights,
            tol=min(tol, 1e-4),
            max_iter=lin_max_iter,
            random_state=random_state,
        )
        clf.fit(features, y)
        w = clf.coef_[0]
    bias = float(clf.intercept_[0])
    del features, K_nm

    # Project linear weights back onto the m landmark sequences
    if L is not None:
        c = solve_triangular(L.T, w, lower=False, check_finite=False)
    else:
        c = M @ w
    keep = np.abs(c) > 1e-12
    if not keep.any():
        keep[0] = True
    return landmark_idx[keep], c[keep], bias


def _available_memory(xp) -> int:
    """Available memory in bytes on the device backing *xp*."""
    if xp is not np:
        try:
            import cupy as cp

            free, _ = cp.cuda.Device().mem_info
            return free
        except Exception:
            pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    cgroup = _cgroup_available_memory()
                    return available if cgroup is None else min(available, cgroup)
    except (FileNotFoundError, OSError):
        pass
    darwin = _darwin_available_memory()
    if darwin is not None:
        return darwin
    try:
        import os

        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return pages * page_size
    except (AttributeError, ValueError, OSError):
        pass
    return 8 * 1024**3


def _darwin_available_memory() -> int | None:
    """macOS: free plus inactive pages from ``host_statistics64`` (psutil's
    ``available``: inactive pages are reclaimable without swapping), in bytes.
    macOS has no ``SC_AVPHYS_PAGES``, so without this every Mac would read
    as 8 GB. None elsewhere or if the call fails."""
    import sys

    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.mach_host_self.restype = ctypes.c_uint
        page_size = ctypes.c_size_t()
        if libc.host_page_size(libc.mach_host_self(), ctypes.byref(page_size)) != 0:
            return None
        # vm_statistics64: free_count, active_count, inactive_count are its first
        # three natural_t (uint32) fields; HOST_VM_INFO64 = 4, count 38 natural_t
        stats = (ctypes.c_uint32 * 64)()
        count = ctypes.c_uint32(38)
        if libc.host_statistics64(libc.mach_host_self(), 4, stats, ctypes.byref(count)):
            return None
        free, inactive = stats[0], stats[2]
        return (free + inactive) * page_size.value or None
    except (OSError, AttributeError, ValueError):
        return None


def _cgroup_available_memory(
    proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup"
) -> int | None:
    """Memory left under this process's cgroup limits (a Slurm job's --mem, a
    container's limit), or None without one. MemAvailable counts the whole
    machine, so on a shared node it can be far above what the job may use.
    The limit can sit on an ancestor (Slurm limits the job's cgroup while
    the process runs in an unlimited step/task cgroup below it), so every
    level up to the root counts and the tightest wins. Inactive page cache
    is reclaimable, so it counts as free."""
    from pathlib import Path

    try:
        entries = [line.split(":", 2) for line in Path(proc_cgroup).read_text().splitlines()]
    except OSError:
        return None
    for entry in entries:
        if len(entry) != 3:
            continue
        _, controllers, path = entry
        if controllers == "":  # v2
            base = Path(root)
            files = ("memory.max", "memory.current", "inactive_file")
        elif "memory" in controllers.split(","):  # v1
            base = Path(root) / "memory"
            files = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
        else:
            continue
        rel = Path(path.strip("/"))
        best = None
        for level in (rel, *rel.parents):
            d = base / level
            try:
                limit = (d / files[0]).read_text().strip()
                usage = int((d / files[1]).read_text())
                stat = dict(
                    line.split()[:2] for line in (d / "memory.stat").read_text().splitlines()
                )
            except (OSError, ValueError):
                continue
            # v1 reports "no limit" as a huge number
            if limit == "max" or int(limit) >= 1 << 60:
                continue
            free = max(int(limit) - usage + int(stat.get(files[2], 0)), 0)
            best = free if best is None else min(best, free)
        if best is not None:
            return best
    return None


# A precomputed-Gram run's peak memory beyond the N x N float64 Gram: 0.9-2.0 GB
# measured from N = 10k to 44k (CPU, CUDA host and MLX; benchmarks/ S3), plus
# about a tenth of the Gram at the largest N
_GRAM_RUN_OVERHEAD = 2 * 1024**3
_GRAM_RUN_FACTOR = 1.1
# Of available memory, what a training run may plan to take
_GRAM_RAM_FRACTION = 0.9


def _gram_fits_on_cpu(N: int) -> bool:
    """Whether a precomputed-Gram run fits in available RAM: an N x N float64
    Gram (always in host memory, whatever the training device) plus the run's
    other memory (_GRAM_RUN_FACTOR, _GRAM_RUN_OVERHEAD), in _GRAM_RAM_FRACTION
    of what is available."""
    need = N * N * 8 * _GRAM_RUN_FACTOR + _GRAM_RUN_OVERHEAD
    return need < _available_memory(np) * _GRAM_RAM_FRACTION


def _to_codes(seqs, allow_other: bool = False):
    """(X [N, L] base codes, lengths [N] or None) from a [N, 4, L] one-hot or
    [N, L] codes array, or a list of DNA strings or arrays: DNA strings may
    hold N, and with allow_other any letter, read as A (as in LS-GKM); lists
    of different lengths are padded to the longest (inputs.as_batch)."""
    if isinstance(seqs, np.ndarray) and seqs.ndim in (2, 3):
        return to_codes(seqs), None
    if isinstance(seqs, (list, tuple)):
        if len(seqs) == 0:
            raise ValueError("Sequence list must be non-empty")
        if isinstance(seqs[0], str):
            X, lens = encode_codes_batch(seqs, allow_n=True, allow_other=allow_other)
            return X, _uniform_or_lengths(lens, X.shape)
        if isinstance(seqs[0], np.ndarray):
            return as_batch(list(seqs))
    raise TypeError(
        f"Expected list of DNA strings, list of arrays, or [N, 4, L] array, "
        f"got {type(seqs)}"
    )


def _concat(parts):
    """(X, lengths or None): (X, lengths) parts in one batch, padded to the longest."""
    L = max(X.shape[-1] for X, _ in parts)
    lengths = np.concatenate(
        [np.full(X.shape[0], X.shape[-1]) if n is None else n for X, n in parts]
    ).astype(np.int64)
    X = np.concatenate([np.pad(X, ((0, 0), (0, L - X.shape[-1]))) for X, _ in parts])
    return X, None if (lengths == L).all() else lengths


def _check_lengths(X, lengths, l):
    """Training sequences need at least one l-mer each (gkmtrain silently
    builds a broken model from one without)."""
    shortest = X.shape[-1] if lengths is None else int(lengths.min())
    if shortest < l:
        raise ValueError(
            f"training sequences must be at least l = {l} bp long; the shortest "
            f"is {shortest}"
        )
