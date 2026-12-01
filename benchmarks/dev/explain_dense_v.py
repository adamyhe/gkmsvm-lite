"""RBF GkmExplain's l-mer path: per-row V against index sums per visit.

For RBF models the l-mer path either sums each neighbor's index entries
(per-query SV weights) at every visit, or builds each row's V once
(`explain.cpu._dense_V`, one pass over the index) and takes the non-RBF V
path (on CUDA, `explain.cuda._dense_V_gpu` builds it on the GPU).
`explain.lmer._use_dense_V` picks by cost (`_DENSE_V_COST`); this times both
ways (and the auto pick) on random subsets of the GkmExplain paper's dsQTL
-t 3 model's SVs (l=10, d=3; 32,715 SVs, ~18 entries per l-mer) at several
query lengths, on CPU, MLX and CUDA, and checks they agree.

At the end it refits `_DENSE_V_COST` from these cases, as the shipped
constants were fit (CPU and Metal: Apple M4, 10 threads; CUDA: TITAN Xp):
per device the per-row V saves visits * (a + b e) and costs
rows * 4^l * (c + d e), e the index entries per l-mer. CPU: least squares of
t_index - t_dense on those four terms. Metal: the threshold k in
visits * e > k * rows * 4^l with the fewest mispicks. CUDA: both (the
threshold shipped). It prints how many cases the
shipped and refit constants mispick (a gap within 10% is a tie), and --output
writes every case as TSV.

Usage (from the repo root; MLX columns need Apple Silicon, CUDA ones CuPy and
an NVIDIA GPU):
  python benchmarks/dev/explain_dense_v.py --output dense_v.tsv
  python benchmarks/dev/explain_dense_v.py --sv-sizes 2000,all --lengths 19,300 --devices cpu
  python benchmarks/dev/explain_dense_v.py --devices cpu,cuda --threads 16 --output dense_v_cuda.tsv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dsqtl_auprc as bench  # noqa: E402
from _common import read_seqs, set_cpu_threads, write_header  # noqa: E402

TAG = "t3_l10_k6_d3_c10_g2_t16"
TIE = 0.1
COLUMNS = ["svs", "entries_per_lmer", "device", "mode", "length", "rows", "visits",
           "v_rows", "t_index", "t_dense", "t_auto", "auto_dense", "max_rel_diff"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sv-sizes", default="500,2000,8000,all",
                    help="Comma-separated SV subset sizes ('all' = the whole model)")
    ap.add_argument("--lengths", default="19,51,101,300", help="Query lengths (bp)")
    ap.add_argument("--rows", type=int, default=64, help="Queries per call")
    ap.add_argument("--modes", default="hypothetical,perturbation")
    ap.add_argument("--devices", default="cpu,mlx", help="Comma-separated: cpu, mlx, cuda")
    ap.add_argument("--threads", type=int, default=10, help="CPU threads")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--output", help="Write every case as TSV")
    args = ap.parse_args()

    from gkmsvm import one_hot_encode
    from gkmsvm.explain import gkmexplain
    from gkmsvm.explain import lmer
    from gkmsvm.svm import GkmSVM

    set_cpu_threads(args.threads)
    bench.download_sequence_sets()
    full = bench._load_paper_model(TAG, 1)
    l = full.kernel.base.l
    dhs = [s for s in read_seqs(bench.SEQ_DIR / "gm12878_shared.fa") if len(s) >= 300]
    lengths = [int(n) for n in args.lengths.split(",")]
    X = {n: np.stack([one_hot_encode(s[150 - n // 2:][:n]) for s in dhs[: args.rows]])
         for n in lengths}

    def timed(model, x, mode, dense, dev):
        lmer._DENSE_V = dense
        if dev == "cuda":
            import cupy as cp

            x = cp.asarray(x)
            sync = cp.cuda.Device().synchronize
        else:
            sync = lambda: None  # noqa: E731
        out = gkmexplain(model, x, mode=mode, batch_size=50)  # compiles, caches
        sync()
        ts = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            gkmexplain(model, x, mode=mode, batch_size=50)
            sync()
            ts.append(time.perf_counter() - t)
        out = out.get() if hasattr(out, "get") else out  # CuPy to NumPy
        return min(ts), np.asarray(out, dtype=np.float64)

    # Every batch's (visits, rows) and the pick _use_dense_V makes for it
    calls = []
    use = lmer._use_dense_V

    def spy(index, visits, rows, l_, device):
        calls.append((visits, rows, use(index, visits, rows, l_, device)))
        return calls[-1][2]

    lmer._use_dense_V = spy

    rng = np.random.default_rng(0)
    S_full = full.num_support_vectors
    sizes = [S_full if s == "all" else min(int(s), S_full) for s in args.sv_sizes.split(",")]
    cases = []
    for S in sizes:
        idx = np.arange(S_full) if S == S_full else np.sort(rng.choice(S_full, S, replace=False))
        index = None
        for dev in args.devices.split(","):
            model = GkmSVM(
                full.support_sequences[idx],
                np.asarray(full.coefficients)[idx],
                full.bias,
                full.kernel_type,
                full._kernel_params,
                sv_lengths=None if full.sv_lengths is None else full.sv_lengths[idx],
            )
            if dev == "mlx":
                model.mlx()
            elif dev == "cuda":
                model.cuda()
            if index is None:
                index = model._sv_index()
                e = index.ids.size / (len(index.offsets) - 1)
                print(f"\n## {S:,} SVs: {e:.2f} index entries per l-mer", flush=True)
            for mode in args.modes.split(","):
                for n in lengths:
                    t_idx, o_idx = timed(model, X[n], mode, False, dev)
                    t_den, o_den = timed(model, X[n], mode, True, dev)
                    calls.clear()
                    t_auto, _ = timed(model, X[n], mode, None, dev)
                    batches = calls[: len(calls) // (args.repeats + 1)]  # one call's
                    visits = sum(c[0] for c in batches)
                    rows = sum(c[1] for c in batches)
                    auto_dense = batches[0][2]
                    rel = np.abs(o_den - o_idx).max() / max(np.abs(o_idx).max(), 1e-30)
                    ok = auto_dense == (t_den < t_idx) or abs(t_idx / t_den - 1) < TIE
                    print(f"  {dev:3s} {mode:12s} {n:4d} bp  index {t_idx * 1e3:8.1f} ms  "
                          f"dense {t_den * 1e3:8.1f} ms  ({t_idx / t_den:5.2f}x)  "
                          f"auto {t_auto * 1e3:8.1f} ms [{'dense' if auto_dense else 'index'}"
                          f"{'' if ok else ' <-- slower'}]  max rel diff {rel:.1e}", flush=True)
                    cases.append(dict(svs=S, entries_per_lmer=e, device=dev, mode=mode,
                                      length=n, rows=rows, visits=visits,
                                      v_rows=rows * 4**l, t_index=t_idx, t_dense=t_den,
                                      t_auto=t_auto, auto_dense=auto_dense,
                                      max_rel_diff=rel))
    lmer._DENSE_V = None
    lmer._use_dense_V = use

    if args.output:
        with open(args.output, "w") as f:
            write_header(f, "RBF GkmExplain: per-row V vs index sums (dsQTL -t 3)",
                         None, threads=args.threads)
            f.write("\t".join(COLUMNS) + "\n")
            for c in cases:
                f.write("\t".join(f"{c[k]:.6g}" if isinstance(c[k], float) else str(c[k])
                                  for k in COLUMNS) + "\n")
        print(f"Saved {args.output}")
    for dev in sorted({c["device"] for c in cases}):
        refit([c for c in cases if c["device"] == dev], "metal" if dev == "mlx" else dev,
              lmer._DENSE_V_COST)


# A rule that never builds per-row V (_DENSE_V_COST None)
_NEVER = (0.0, 0.0, 1.0, 0.0)


def _misses(cases, coef):
    a, b, c, d = _NEVER if coef is None else coef
    bad = 0
    for x in cases:
        dense = x["visits"] * (a + b * x["entries_per_lmer"]) > \
            x["v_rows"] * (c + d * x["entries_per_lmer"])
        tie = abs(x["t_index"] / x["t_dense"] - 1) < TIE
        bad += dense != (x["t_dense"] < x["t_index"]) and not tie
    return bad


def _fit_lstsq(cases):
    """Least squares of t_index - t_dense on the four cost terms."""
    A = np.array([[x["visits"], x["visits"] * x["entries_per_lmer"],
                   -x["v_rows"], -x["v_rows"] * x["entries_per_lmer"]] for x in cases])
    y = np.array([x["t_index"] - x["t_dense"] for x in cases])
    coef = tuple(float(v) for v in np.linalg.lstsq(A, y, rcond=None)[0])
    return coef, ", ".join(f"{v:.2g}" for v in coef)


def _fit_threshold(cases):
    """Threshold on visits * e / (rows * 4^l): the fewest mispicks, at the
    geometric midpoint of the widest gap among the best."""
    ratio = np.array([x["visits"] * x["entries_per_lmer"] / x["v_rows"] for x in cases])
    s = np.sort(ratio)
    cand = np.sqrt(s[:-1] * s[1:]) if len(s) > 1 else s
    cand = np.concatenate([[s[0] / 2], cand, [s[-1] * 2]])
    scores = [_misses(cases, (0.0, 1.0, k, 0.0)) for k in cand]
    best = [k for k, m in zip(cand, scores) if m == min(scores)]
    k = float(np.sqrt(best[0] * best[-1]))
    return (0.0, 1.0, k, 0.0), f"0.0, 1.0, {k:.3g}, 0.0  (best range {best[0]:.3g}-{best[-1]:.3g})"


def refit(cases, key, shipped):
    fits = {"cpu": [_fit_lstsq], "metal": [_fit_threshold]}.get(
        key, [_fit_lstsq, _fit_threshold])
    print(f"\n{key}: shipped {shipped[key]} mispicks {_misses(cases, shipped[key])} "
          f"of {len(cases)}")
    for fit in fits:
        coef, shown = fit(cases)
        print(f"  refit ({shown}) mispicks {_misses(cases, coef)}")


if __name__ == "__main__":
    main()
