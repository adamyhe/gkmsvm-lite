# Performance

## Which path a call takes

Every kernel works on windows packed 2 bits per base into uint32 via single-pass rolling shift-register kernels (`PackedGkmKernel.pack` / `pack_both`, CPU Numba and single-launch CUDA `RawModule`); RBF kernels (`-t 3`, `-t 5`) go through their base kernel and apply `exp(γ(K - 1))` at the end.

| Work | Path | Cost |
|---|---|---|
| Scoring `-t 0/1/2/4` (l <= 12, calls large enough to pay for the build) | Exact l-mer weight table via cache-blocked radix-4 Walsh-Hadamard transform (`lmer_table.py`, ~16 ms at l=11 for 5k SVs on 9800X3D): one lookup per window | Independent of the number of SVs once built |
| Scoring, ISM, mutation impact `-t 1-5` (d-cutoff, neighborhood <= 8,192 l-mers, or <= 32,768 for large SV sets) | Cached l-mer index over the SVs (`kernels/lmer_index.py`, direct 2-pass CSR builder with compact `int32` offsets + `uint16` ids for `S <= 65,535`): each query window visits its d-mismatch neighborhood (CPU, CUDA, Metal) | Proportional to the matching (window, SV) pairs; nothing per SV |
| Gram tiles and SMO columns `-t 1-5` (neighborhood <= 8,192) | l-mer index over the training set (Gram: not on MLX); a self-Gram row block computes and allocates only its columns from the diagonal on (`trim=True`) | One query row per SMO column |
| Other scoring, Gram tiles, SMO columns (`-t 0`, MLX Grams) | Masked join (`kernels/masked.py`) when both sides have 16+ sequences, else brute force (XOR + popcount over all window pairs); CUDA uses a single `[M, K+2]` CSR offset buffer capped at 256 MiB | Masked join indexes one side per call (the forward columns only, probed with both strands of the rows, when the columns are larger) |
| GkmExplain attribution `-t 0/1/2/4`, many sequences | Explain table (`explain.table._build_explain_table`, cache-blocked radix-4 WHT): `[4^l, l]` for `"importance"` (352 MiB at l=11, 1.5 GiB at l=12 — fits in 2 GiB) or `[4^l, 4, l]` for `"hypothetical"`/`"perturbation"` (~190 ms at l=11 on 9800X3D); W row lookups per sequence on CPU | 0.035 ms per 300 bp sequence on an M4 |
| GkmExplain attribution (l <= 12, d-cutoff neighborhood <= 8,192) | SVs' l-mer weights V (4^l, cached; RBF: summed over the index entries per query, or, for long queries on dense indexes, each row's V built in one L1-tiled pass over the index): native `"importance"` and sparse-mismatch CPU/CUDA/Metal kernels | Nothing per SV; 3.5 ms per 300 bp sequence for ENCFF579AOX (72,145 SVs) on an M4 CPU (0.9 ms in Metal), against 1.7 s for the pair loop |
| Other GkmExplain attribution | Fused packed kernel (CPU, CUDA, Metal), reducing over SVs in the inner loop | All window pairs within the mismatch cutoff |

The model caches packed SV windows, their self-kernels (via unified 256-thread block-per-sequence symmetric kernels on CUDA/Metal), the l-mer table and the l-mer index per device (`GkmSVM._sv_cache`); the first call pays for building them (~40 MB for the compact `int32`/`uint16` l-mer index over 32,715 SVs at l=10).

CPU kernels are Numba `@njit(parallel=True)`; the threading layer is pinned to `workqueue` on import. On CPU, kernel scoring through the l-mer index fuses the query with the reduction over SVs (`LmerIndex.reduce`): each row's kernel values accumulate in a cache-resident buffer and are normalized, passed through the RBF and summed at once, so no [rows, S] array exists. Other paths reduce the raw block in one parallel pass (`svm._normalized_dot`, and `explain._impact_cpu` for mutation impact). `to_deltasvm` on an RBF model scores only the canonical half of the l-mers (an l-mer and its reverse complement score the same with RC on). CUDA kernels are CuPy RawKernels; Metal kernels use `mx.fast.metal_kernel`. The CUDA index query accumulates float64 with `atomicAdd`. Metal has no float64: where a [rows, S] block is needed (training columns, `pairwise()`), it counts hits per mismatch level in int32 and combines levels in float64 on the CPU (exact; results are returned as float32). Kernel scoring and mutation impact on MLX skip the block instead: persistent threadgroups each scatter one row's (or variant's) hits as float32 into a length-S scratch and reduce over the SVs on the GPU (`_METAL_REDUCE`, `_METAL_IMPACT`), the same fused pass as the CPU's. The Metal query gives each query row one 1,024-thread group, and ISM one per (position, sequence): with smaller groups, many more were resident at once, adding into the same counters or holding scratch that outgrew the caches, and both lost to the CPU on dense indexes. On an M4 against the CPU's 10 threads, with dsQTL `-t 3` SV subsets (1.1 to 18 index entries per l-mer), RBF prediction is 4.3× to 1.4× the CPU and ISM 5.4× to 2.6×. On an M5 with the full dsQTL `-t 3` model (18 entries per l-mer), against 10 CPU threads, fused scoring is about 3× the CPU (`to_deltasvm` 5.4 s vs 16.3 s) and mutation impact 2.4× (28,309 SNPs, 21 s vs 52 s). Across index densities (random subsets of that model's SVs, 1.3 to 18.7 entries per non-empty l-mer; `benchmarks/dev/mlx_index_density.py`), every Metal index path stays ahead of the M5's 10 CPU threads: prediction 2.3-3.3×, mutation impact 2.3-4.4×, ISM 1.8-4.0×, hypothetical GkmExplain 1.3-2.1× (before the split query and per-row V below). The RBF GkmExplain l-mer path queries each batch's per-SV weights while the GPU explains the previous batch (`mx.async_eval`), so the two overlap. When a batch's neighbor visits would read more index entries than one pass over the index costs (long queries, dense indexes; `explain.lmer._use_dense_V`, fit with `benchmarks/dev/explain_dense_v.py`), the CPU builds each row's l-mer weights V in that pass and the CPU or Metal V path runs with them, rather than summing an l-mer's entries at every visit. On the dsQTL `-t 3` model, 64 × 300 bp on an M4, CPU hypothetical is 1.2-1.4× faster and perturbation 2.4-3.1×; MLX 1.1-1.3× and 2.1-2.5×. On MLX each batch's SV-weight query is split between Metal and the CPU (`explain.lmer._SplitQuery`): Metal's share starts first, the CPU queries the rest meanwhile, and the share follows the speeds measured on the previous batch. Both halves are exact. With that, 200 × 300 bp take 1.43 s hypothetical and 1.75 s perturbation on an M4 (CPU: 3.15 s and 6.16 s). The Metal index query launches at most 256 KB of per-level counters at a time (`_METAL_LAUNCH_COUNT_BYTES`), so the counters stay in the caches; on the dsQTL model's 32,715 SVs that is 3.6 ms per 300 bp row against 9.1 ms in larger launches. On MLX, base codes are taken on the host (`codec.to_codes`; unified memory, no copy), since windows are packed there: an argmax on the GPU would only be waited on. On CUDA the cost is the scattered atomics themselves (about 7×10¹⁰ for `to_deltasvm` on the model below), and int32 counting measured no faster.

## Measurements

Variant scoring on the GkmExplain paper's `-t 3` dsQTL model (gkmrbf l=10 k=6 d=3, 32,715 SVs, negset 1) for the 28,309 dsQTL test variants (51 bp windows): panel 1C, `benchmarks/results/timing_variants.tsv`, on Sherlock (CPU: a whole AMD EPYC 9384X node, 16 threads unless noted; GPU: an NVIDIA L40S). gkmsvm-lite compute time, excluding model loading and JIT; LS-GKM and mLS-GKM whole-process wall time.

| Method | gkmsvm-lite CPU | gkmsvm-lite CPU, 1 thread | gkmsvm-lite L40S | LS-GKM | mLS-GKM |
|---|---|---|---|---|---|
| Kernel delta (ISM), `score_variants(method="kernel")` | 40.2 s | 475 s | 5.95 s | 445 s (1 thread: 1230 s) | 115 s |
| Mutation impact, `method="gkmexplain"` | 27.6 s | 332 s | 5.42 s | 1540 s (1 thread) | 176 s |
| deltaSVM table, `to_deltasvm(query_norm=True)` | 20.0 s | 273 s | 5.84 s | 460 s (1 thread) | 45.3 s |

gkmsvm-lite's deltaSVM table scores all 4^10 10-mers; LS-GKM and mLS-GKM score the 524,800 canonical ones (`nrkmers.py`). Results agree with LS-GKM's to 1e-5 (ISM), 5e-6 (mutation impact) and 5e-6 (deltaSVM weights). `results/a100/` and `results/p100/` hold the GPU parts on an A100 and a P100.

Earlier measurement, on a server with an NVIDIA Titan Xp (`benchmarks/timing_variants.py --no-lsgkm`, compute time). "Before" is the code before the l-mer index (`cba8064`), "after" the code at `40c7c5f`:

| Method | Device | Before | After | Peak RSS before → after |
|---|---|---|---|---|
| Kernel delta, `score_variants(method="kernel")` | CPU | 1137 s | 155 s | 2916 → 1537 MB |
| | CUDA | 86.9 s | 20.2 s | 1557 → 1557 MB (GPU pool 2139 → 786 MB) |
| Mutation impact, `method="gkmexplain"` | CPU | 570 s | 168 s | 5190 → 1537 MB |
| | CUDA | 43.0 s | 19.2 s | 1558 → 1557 MB (GPU pool 5388 → 786 MB) |
| `to_deltasvm(query_norm=True)`, all 4^10 10-mers | CPU | ~1 h (est.) | 113 s | → 1631 MB |
| | CUDA | | 43.7 s | → 1557 MB |

There, the two variant methods cost the same: both were one index query on [ref; alt] against the SVs, followed by a different reduction. Both RBF mutation impact (`LmerIndex.impact`) and exact kernel delta (`LmerIndex.variant_delta`, across CPU, CUDA, and Metal) now run a single diff-window pass per variant where shared windows are queried once (or skipped entirely for non-RBF mutation impact on CPU/Metal) and differing windows per allele (~2× faster on 300 bp SNPs), while CUDA index scoring (`LmerIndex.reduce`) and two-pass 4-slot CUDA ISM (`lmer_index_mutants_hits`/`reduce`) fuse reductions in-place over L2-sized scratch, and ISM mutant self-kernels (`raw_diag_mutants`) compute all 3 alternate bases per popcount across CPU, CUDA, and Metal. `to_deltasvm` on an RBF model is a one-time conversion, because every one of the 1M l-mers still produces a full row of 32,715 kernel values; afterwards a `DeltaSVM` scores sequences and variants with cached RC-symmetrized weights via rolling-shift CPU or zero-intermediate CUDA kernels (28,309 variants in milliseconds).

Training the `-t 2` l=10 k=6 d=3 model on GM12878 DHSs (300 bp) with a 2,048-column SMO cache on the L40S: panel S3, `benchmarks/results/training_memory.tsv` (training time; peak host RSS of the process):

| N | libsvm (precomputed Gram) | SMO | Nyström | SMO peak vs libsvm |
|---|---|---|---|---|
| 1,000 | 0.12 s | 0.13 s | 0.34 s | 440 vs 512 MB |
| 2,000 | 0.31 s | 0.30 s | 0.45 s | 446 vs 582 MB |
| 5,000 | 1.34 s | 2.47 s | 1.03 s | 472 vs 1082 MB |
| 10,000 | 4.12 s | 11.0 s | 2.62 s | 600 vs 1849 MB |
| 20,000 | 13.2 s | 37.0 s | 8.09 s | 823 vs 3845 MB |
| 30,000 | 25.9 s | 77.0 s | 16.6 s | 1065 vs 7747 MB |
| 43,768 | 48.4 s | 150 s | 34.6 s | 1324 vs 15519 MB |

SMO and libsvm give the same models to the solvers' tolerance (SV counts within 5 of each other, held-out scores r >= 0.99999 against the exact model). With a cache smaller than N, SMO recomputes evicted columns, so it trades time for O(cache × N) memory; the C SMO extension stores cached columns in float32 (2× column capacity per RAM budget), uses division-free WSS3 with sorted active-set shrinking and fused SVR gradient updates, and transfers batched GPU columns in a single contiguous float32 D2H copy. Note: the Nyström column in the table above reflects the earlier N × N approximate-Gram implementation; `solver="nystrom"` now computes `K_nm` once, forms the feature map via Cholesky + in-place `solve_triangular` (with `eigh` fallback), and solves linear SVM/SVR directly on the N × m Nyström features (O(N × m) memory, returning <= m landmark SVs).

On an Apple M4 (CPU), `-t 3` SMO at N=1,000 takes 1.2 s and `-t 5` SMO at N=600 takes 1.4 s; both previously computed one column at a time through the one-hot path (80 s and 2.7 h). Biases and SV counts match the earlier code.

Comparisons with LS-GKM are the paper figures in `benchmarks/` (`make -C benchmarks fig1b fig1c s2 s3`); see [benchmarks/README.md](../benchmarks/README.md).

## Memory

- Kernel scoring holds [rows, S] kernel values in blocks of at most `GkmSVM._MAX_SCORE_BYTES` (512 MB), whatever `batch_size` says. `batch_size` bounds the inputs moved to the device at once. The cached `LmerIndex` uses compact `int32` CSR offsets (when total windows < 2^31) and `uint16` SV ids (when `S <= 65,535`), halving its footprint on both host and GPU.
- Without the l-mer table or index, every masked-join call indexes all SV windows, so `batch_size` is raised until a call fills ~256 MB of [batch, S] (`GkmSVM._min_batch_size`). On CUDA, masked-join CSR offsets share a single `[M, K+2]` buffer chunked at 256 MiB to avoid OOM at large l.
- GkmExplain processes inputs in batches (default 50); its per-SV kernels take SVs in chunks of `model.sv_chunk_size` (default 2,000). The explain table in host memory is `[4^l, l]` float64 for `"importance"` (352 MiB at l=11, 1.5 GiB at l=12 — fitting inside `_EXPLAIN_TABLE_BYTES` = 2 GiB) or `[4^l, 4, l]` float64 for `"hypothetical"`/`"perturbation"` (1.4 GiB at l=11), built under `use_explain_table="auto"` only when it fits 2 GiB; the l-mer path's V is 4^l float64.
- Training with `solver="libsvm"` holds the N × N float64 Gram in host RAM; `solver="auto"` switches to SMO unless 1.1 × the N × N float64 Gram plus 2 GiB (the run's other memory) fits in 90% of available RAM, and the Gram is under `max_gram_gb`. On MLX, `compute_gram` clears MLX's buffer cache after each column panel (each is taller than the last, so the cache would otherwise keep O(N²) beside the Gram). Available RAM is capped at the process's cgroup limit (a Slurm job's `--mem`).
- Sequence ingestion and model storage: `extract_loci()` and `extract_variants()` return `[N, L]` uint8 base codes by default (4× smaller than one-hot), `codec.to_codes()` converts external one-hot inputs with parallel Numba/CUDA kernels without allocating an int64 `argmax` temporary, and `save_npz()` stores support vector sequences 2-bit packed (4 bases/byte, ~3.7× smaller `.npz` files).

## Reproducing

```bash
python benchmarks/timing_variants.py --device cuda --no-lsgkm --n-variants 500
python benchmarks/training_memory.py --device cuda --no-lsgkm --sizes 1000,2000,5000,10000
make -C benchmarks s2      # throughput vs number of SVs, benchmarks/results/throughput.tsv
```
