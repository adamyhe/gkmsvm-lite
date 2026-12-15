# Changelog

All notable changes to gkmsvm-lite are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.4.0] - 2026-12-15

### Breaking changes

- Dropped Python 3.10 support (`requires-python = ">=3.11"`, matching Python 3.10's October 2026 EOL); CI and wheel builds now cover Python 3.11–3.14.
- `extract_loci()` and `extract_variants()` now default to `one_hot=False`, returning `[N, L]` `uint8` base codes (`A=0, C=1, G=2, T=3`) instead of `[N, 4, L]` `int8` one-hot arrays (4× less memory and direct ingestion into all scoring, training, and attribution APIs). Pass `one_hot=True` for `[N, 4, L]` `int8` one-hot arrays when interoperating with external packages (e.g., `tangermeme`).
- `save_npz()` now stores support vector sequences 2-bit packed (`support_sequences_2bit`, 4 bases per byte, `"sv_encoding": "2bit"` in metadata), shrinking 50k-SV × 300 bp `.npz` model files from 14.69 to 3.96 MiB (3.7× smaller; unpacks in ~1.0 ms). `load_npz()` remains backward-compatible with older uncompressed `.npz` files, though files saved by this version cannot be read by older releases.

### Changed

- **Packed window encoding & self-kernels** (`kernels/packed.py`, `direct.py`, `direct_gpu.py`, `weighted.py`):
  - Single-pass rolling shift-register window packing and RC on CPU (Numba; `pack_both` 1.25× faster on 9800X3D) and single-launch CUDA `RawModule` eliminating $O(l)$ launches and the `pad.any()` D2H sync (`pack_both` CUDA 14.9× faster, 1.04 to 0.07 ms on RTX 5080).
  - Unified 256-thread block-per-sequence symmetric self-diagonal kernels on CUDA and Metal (`raw_diag_packed` CUDA: 40.3× faster for `-t 2`, 14.11 to 0.35 ms; 21.8× faster for `-t 4`, 13.11 to 0.60 ms) and removed `[B, 2W]` window concatenation allocations across CPU, CUDA, and Metal.
- **l-mer weight table & `to_deltasvm`** (`lmer_table.py`, `svm.py`):
  - Cache-blocked radix-4 WHT with commuted high-digit convolution and single-strand `rc_from_fwd=True` folding (skipping `sv_rc_packed` D→H copies): `build_lmer_table` at $l=11$ (5k SVs) 1.96× faster (32.1 to 16.4 ms on 9800X3D).
  - Fused parallel CPU `_table_raw` (20.7× faster at 20k × 300 bp), fused CUDA `_table_raw_cuda` (1.9–4.6× faster warm, eliminating `[R, W]` intermediates and CuPy's 1.47 s `sum(axis=1)` cold-start penalty), diff-only CUDA `_table_raw_diff_cuda` (3.0× faster on 300 bp SNPs), fused CUDA `_normalized_dot_cuda` (1.8× faster on 512 × 20k RBF, zero `[B, S]` temporaries), and bitwise parallel Numba `_lmer_self_kernels` for `to_deltasvm` (85× faster and 24× less RAM at $l=11$, avoiding OOM at $l \ge 13$) with canonical `uint32` chunked RBF `to_deltasvm`.
- **l-mer index, Gram, and mutation impact** (`kernels/lmer_index*.py`, `gram.py`, `explain/impact.py`):
  - Direct 2-pass Numba CSR builder (1.22× faster, zero temporary key/id copies), cached `neighbor_masks`, and compact `int32` offsets (`total < 2^31`) + `uint16` SV ids (`S <= 65,535`) with typed CUDA kernels (2.0× smaller CSR footprint: 43.1 to 21.5 MiB).
  - `LmerIndex.pairwise(..., diag_offset=r, trim=True)` allocates `[B, S - r]` directly in `compute_gram`, alongside precomputed 1D `inv_x`/`inv_y`, `copy=False`, in-place normalization/RBF finish, and `np.empty` output (self-Gram 1k × 300 bp CUDA 1.33× faster, 87.0 to 65.6 ms).
  - `LmerIndex.impact` / `mutation_impact`: non-RBF skips shared windows on CPU and Metal (12.6× faster on 300 bp SNPs), RBF CPU uses `_add_window_both` for differing ref windows (1.25× faster on 19 bp SNPs), `impact.py` skips alt RC packing, uses diff-only CPU/CUDA table lookups and a fused CUDA `impact_kernel_cuda` fallback (1.7× faster, zero `[n, S]` temporaries), `_METAL_REDUCE` skips `exp(0.0)` for unhit SVs, and CPU l-mer index RBF reductions (`_query_reduce_cpu`, `_query_impact_cpu`, `_query_variant_delta_cpu`, `_query_mutants_cpu`) replace scalar libm `exp` with branchless SIMD `_fast_exp_f64` (plus branchless non-RBF mutant dot products).
- **In-silico mutagenesis** (`ism.py`, `kernels/direct.py`, `weighted.py`, `direct_gpu.py`, `lmer_index*.py`):
  - Symmetric single-popcount 3-base-at-once `raw_diag_mutants` across CPU, CUDA, and Metal (zero `new_f`/`new_rc` host-to-device uploads, exact `N`-base handling).
  - Fused zero-temp `_ism_table` (CPU 2.24× faster, 26.3 to 11.7 ms; CUDA 25.5× faster, 20.1 to 0.79 ms).
  - Sliding-window `d_old` with adaptive chunking in `_query_mutants_cpu` (1.13× faster), 4-slot `[n, 4, S]` CUDA scratch in `_MUTANTS_CUDA` (4.64× faster, 21.7 to 4.68 ms), and persistent-threadgroup `_METAL_MUTANTS`.
- **GkmExplain** (`explain/`):
  - Native `mode="importance"` across the explain table (`[4^l, l]` — 4× smaller, fitting $l=12$ inside the 2 GiB auto limit; build + 8 seqs 9.91× faster, 674.9 to 68.1 ms; reuses a cached `"hypothetical"` table when present), CPU (1.52× faster), CUDA (6.75× faster, 10.86 to 1.61 ms), and Metal (4× smaller partial buffer).
  - Fused `_fill_and_wht_low` + L1-blocked `_wht4_rows_hi_chunk` in `_build_explain_table` (3.56× faster at $l=11$: 673.1 to 189.0 ms).
  - L1-resident sparse-mismatch accumulation with precomputed `(mm_pos, mm_del)` tables on CPU (5k SVs, 8 × 300 bp: hypothetical 1.20×, importance 1.52×, perturbation 1.36× faster).
  - L1-tiled row-major flush in `_dense_V` (1.77× faster), streamed `Vb` blocks enforcing `_DENSE_V_BYTES`, skipped `count_nonzero` syncs when `lengths is None`, and cached CUDA `(masks, levels)`.
- **DeltaSVM** (`deltasvm.py`, `importers/deltasvm.py`, `cli.py`):
  - Cached RC-symmetrized weights (`w + w[rc]`), $O(1)$/window rolling-shift CPU kernel and zero-intermediate CUDA kernels for both $k = l$ (CUDA score 4.10× faster, 0.86 to 0.21 ms; CUDA 2k SNPs 16.9× faster, 1.52 to 0.09 ms) and gapped $k < l$ (`deltasvm_gapped_cuda`, 28.1× faster at 500 × 300 bp $l=11, k=7$, eliminating `[B, W, C(l,k), k]` temporaries), `int32` MLX indexing for $k < l$, and diff-window CPU `score_variants`.
  - Direct array fill in `load_deltasvm_model` (eliminates the 4.2M-entry Python dict, saving ~650 MB–1.2 GB RAM at $k=11$) and half-kmer-table chunked `_save_deltasvm_weights` (4.48× faster).
- **Training, C SMO, masked join, and negatives** (`_csmo.c`, `solver.py`, `train.py`, `kernels/masked_*.py`, `negatives.py`):
  - C SMO: division-free WSS3 (`b*b > best_gain*a`), maintained `flags` and `neg_yG`, fused SVR $2N$ gradient loop into $N$ column loads, sorted `active_idx` during shrinking, $O(1)$ `csmo_cache_free_slots` + `csmo_cache_insert_f32` (`memcpy`), and precomputed `inv_sqrt_diag` with a single contiguous `[B, N]` `float32` D2H transfer (CUDA 1500 × 150 bp: C-SVC 2.46× faster, 106.8 to 43.5 ms; SVR 3.25× faster, 134.6 to 41.4 ms).
  - Nyström & CV: single `K_nm` computation (extracting `K_mm` from `K_nm`), Cholesky + in-place `solve_triangular` (with row-chunked `eigh` fallback), and CV validation fold scoring on the training device.
  - Masked join: single-buffer `[M, K+2]` in-place CSR offsets in `masked_cuda.py` (3× less offset VRAM + 256 MiB chunk cap preventing OOM at $l \ge 13$) and zero-roundtrip MLX inputs with per-level eval in `masked_metal.py`.
  - `generate_gc_matched_negatives`: $O(1)$ spatial buckets and single-pass GC/N counting (~17× faster per draw, bit-identical).
- **Sequence encoding & I/O** (`codec.py`, `inputs.py`, `fasta.py`, `importers/__init__.py`, `cli.py`, `train.py`):
  - Parallel `encode_codes_batch` and `encode_one_hot_batch` across `as_batch` (8.0× faster at 20k × 300 bp), `build_model` (32.7× faster at 20k SVs), `extract_loci`, `extract_variants`, `cli._load_sequences`, and `train._to_codes`; per-chromosome bulk reads in `loci_sequences` and `variant_sequences`.
  - Replaced `argmax().astype(uint8)` in `codec.to_codes()` with parallel Numba CPU and CUDA kernels (9.8× faster CPU OHE ingestion at 2k × 300 bp with zero `int64` temporary; `DeltaSVM` CPU on OHE drops from 11.0 to 2.0 ms).
  - `gkmsvm predict --batch-size` now defaults to `auto` (`None`), matching `GkmSVM.__call__`.
- **Examples & benchmarks** (`examples/`, `benchmarks/`):
  - Switched attribution plots in `gkmexplain_encode.ipynb` and `gkmexplain_replication.ipynb` from bar plots and heatmaps to zoomed `logomaker` sequence logos, switched all example notebooks and `run_dsqtl_cli.py` to canonical `uint8` base codes (converting to one-hot only at plotting/TF-MoDISco edges), hardened memory cleanup before TF-MoDISco, and refreshed saved timings with auto-scaled `µs`/`ms`/`s` units and cold-vs-warm comparisons.
  - Refreshed Sherlock (EPYC 9384X, L40S, A100, P100) and Apple M5 benchmark results and regenerated all application-note figures (with whole-node GPU job packing in `benchmarks/sherlock/`).

### Fixed

- MLX Metal ISM and `mutant_diag` kernels (`ism.py`, `kernels/direct_gpu.py`) now deduce buffer address spaces with `auto`, fixing Metal shader compilation failures.

## [0.3.1] - 2026-12-12

### Changed

- Slimmed `[gpu]` optional dependencies from `cupy-cuda12x[ctk]>=12.0` to `cupy-cuda12x>=14.0` plus `cuda-toolkit[cudart,nvrtc]==12.*`, dropping six unused CUDA libraries (`cublas`, `cufft`, `curand`, `cusolver`, `cusparse`, `nvjitlink`) for ~1.6 GB smaller downloads and ~2.4 GB less disk usage.
- Slimmed `[examples]` optional dependencies (`jupyterlab` instead of the `jupyter` metapackage, removing redundant transitive entries) and moved benchmark-only dependencies (`openpyxl`, `figwig`, `nbconvert`, `ipykernel`) to a `benchmarks` dependency group.

## [0.3.0] - 2026-12-10

### Added

- K-fold cross-validation (`cross_val_gkmsvm`, `cross_val_gkmsvr`, CLI `train -x` / `trainsvr -x`): stratified K-fold for classification and K-fold for SVR, computing the $N \times N$ Gram matrix once and slicing per fold for `solver="libsvm"`, and placing each positive together with its shuffled negatives when `neg_seqs="dinuc_shuffle"`.
- Direct VCF/TSV variant extraction and scoring (`read_variants`, `extract_variants`, CLI `score-variants -i <vcf/tsv> --genome`), expanding multi-allelic VCF rows and handling SNPs and indels in centered windows.
- Negative sequence generation (`dinuc_shuffle` via `dinuc-shuf`, `generate_gc_matched_negatives`, CLI `gkmsvm negatives`, and `neg_seqs="dinuc_shuffle"` / `train --dinuc-shuffle`).
- Transparent gzip support for FASTA/BED/narrowPeak/VCF/TSV I/O (detected by magic bytes on read, `.gz` extension on write).
- CLI and API parity: `set_num_threads` / `-T`/`--threads`, `--no-header` (`predict`, `deltasvm`, `score-variants`), `--mode` (`explain`), `--batch-size` (`ism`, `explain`, `score-variants`), `.npz` support in `to-deltasvm` / `deltasvm`, `--n-components`/`--tol`/`--max-iter`/`--max-gram-gb`/`--seed` on `train`/`trainsvr`, and Linux `aarch64` wheel builds.
- Benchmarks: refreshed Sherlock (EPYC 9384X, L40S, A100, P100) and Apple M5 benchmark results and regenerated application-note figures (including unified Fig. S3 GM12878 + CTCF scaling and Sherlock `--set`/`--gpu-only` support).

### Changed

- l-mer weight table (`lmer_table.py`): replaced mask marginals and `np.bincount` with zero-copy Numba SV accumulation (`sv_lmer_weights`) plus two in-place radix-4 Walsh–Hadamard passes and closed-form quaternary Krawtchouk eigenvalues. Applies to every mismatch-table non-RBF kernel with $l \le 12$ (including `-t 0` without `d` and `-t 1`), eliminates ~500 MB–1 GB of temporary allocations on large models, and speeds up builds 6–41× on a 9800X3D (16 threads, ENCFF579AOX SVs: $l=10$ 160 to 25 ms, $l=11$ 72k SVs 917 to 48 ms, $l=12$ 3,786 to 92 ms). Updated `_LMER_TABLE_BUILD_S` to `1.0e-8` s/l-mer. The build reuses the model's cached packed SVs instead of packing them again (that repacking had been most of the build: M5, 10 threads, ENCFF579AOX 292 to 60 ms, dsQTL `-t 2` 75 to 13 ms). `_LMER_QUERY_S["mlx"]` is fit on an M5 (MLX had used the CPU's values; nearly the same).
- CUDA l-mer index paths (`kernels/lmer_index_gpu.py`):
  - Fused row reduction (`_REDUCE_CUDA`) eliminates `[B, S]` intermediates on CUDA scoring: dsQTL `-t 3` (32.7k SVs) `to_deltasvm` 6.02 to 2.67 s (2.26×) on an RTX 5080 with CuPy pool 4.38 GB to 393 MB (11.1× less VRAM); 2,000 × 300 bp scoring pool 2.34 GB to 393 MB.
  - Two-pass L2-friendly CUDA ISM (`lmer_index_mutants_hits` + `lmer_index_mutants_reduce`, 256 threads) keeps resident blocks' `[5, S]` scratch in L2 and zeroes in-place: 5.4–5.7× faster on an RTX 5080 (dsQTL `-t 3` 128 × 300 bp: 17.72 to 3.18 s; ENCFF579AOX `-t 2` no-table: 18.10 to 3.20 s).
- Exact kernel variant scoring (`score_variants(method="kernel")`): queries shared windows once and differing windows per allele (`LmerIndex.variant_delta` across CPU, CUDA, and Metal), ~2.0–2.3× faster on 300 bp SNPs (RTX 5080 `-t 3` 4,000 × 300 bp: 5.15 to 2.21 s; 28,309 × 19 bp dsQTL SNPs: 1.67 to 1.19 s; 9800X3D 16T 4,000 × 300 bp: 29.47 to 13.93 s).
- C SMO (`_csmo.c`): stores cached kernel columns in float32 (2× column capacity per RAM budget, 39% lower peak RSS at $N=20\text{k}$ `cache=auto`), uses packed active-set shrinking with eager SIMD-friendly `G` updates (zero extra kernel column misses on unshrink, 1.04–1.21× faster on CPU and 1.02–1.07× on CUDA with $r = 1.000000$ vs exact `libsvm`), compiles with `-O3`, and adds MSVC compatibility.
- Nyström training (`solver="nystrom"`): replaced the dense $N \times N$ approximate Gram with primal linear SVM/SVR (`LinearSVC(loss="squared_hinge", dual=False)` / `LinearSVR(loss="squared_epsilon_insensitive", dual=False)`) directly on the $N \times m$ Nyström features, projecting weights onto $\le m$ landmark SVs. Since the model's SVs are now the landmarks, the default `n_components` rose from $\min(N, \max(1000, 10\sqrt{N}))$ to $\min(N, \max(2000, 20\sqrt{N}))$: at the old default, held-out AUROC fell 1-3 points below the dense-Gram path at $N$ = 8k-20k (GM12878 300 bp, `-t 2` $l=10$, M5); at the new one it matches or beats it ($N=40\text{k}$, 4,000 landmarks: MLX AUROC 0.934 vs 0.922, 48 vs 103 s; RTX 5080 AUROC 0.932 vs 0.925, $r_{\text{exact}}$ 0.963 vs 0.934, 22.2 vs 25.4 s, peak RSS 4.56 vs 13.9 GB).
- GkmExplain explain table (`explain/table.py`, `explain/core.py`): replaced the 4 filter WHTs and 128 MB `fg` array in `_build_explain_table` with closed-form quaternary Krawtchouk eigenvalues over the $l - 1$ other digits (machine-epsilon `1e-16` identical; 9800X3D 16T $l=10$ 222 to 141 ms, $l=11$ 987 to 717 ms), switched `"auto"` to a visit-based cost rule (`_EXPLAIN_TABLE_BUILD_S = 1.2e-8`, `_EXPLAIN_VISIT_S`, plus a CUDA per-row CPU-lookup floor `_EXPLAIN_TABLE_ROW_S["cuda"] = 8e-5` so short GPU queries don't trigger a slower CPU table; max switch regret 1.01–1.61× on 9800X3D CPU and 1.00–1.82× on RTX 5080 across 32 cases, 2.0–3.0× faster on perturbation mode), and shared `_explain_tables` on MLX models so cached tables survive device moves.
- RBF GkmExplain (`-t 3`, `-t 5`, `-t 6`) on CPU and MLX: for long queries on dense l-mer indexes, each batch builds every row's l-mer weights in one pass over the index and takes the non-RBF l-mer path, instead of summing an l-mer's index entries at every neighbor visit. A fitted cost rule picks between the two per batch; short queries keep the old path. The dsQTL `-t 3` model, 64 × 300 bp on an M4: CPU hypothetical 1.2-1.4×, perturbation 2.4-3.1×; MLX 1.1-1.3× and 2.1-2.5×. Results agree with the old path to 2e-13 on CPU and 2e-7 on MLX.
- CUDA: RBF GkmExplain builds the per-row l-mer weights above on the GPU, picked by its own fitted rule. The dsQTL `-t 3` model, 64 × 300 bp on a TITAN Xp: hypothetical 317 to 212 ms, perturbation 846 to 347 ms (over 19-300 bp queries: hypothetical 1.19-1.49× from 51 bp, perturbation 1.40-2.81×; short queries and small models keep the old path); on an RTX 5080, hypothetical 105 to 91 ms, perturbation 245 to 149 ms. Results agree with the old path to 4e-15.
- MLX: the Metal l-mer index query (`pairwise()`: RBF GkmExplain's SV weights, SMO's first cache fill) launches at most 256 KB of counters at a time, so they stay in the caches: on the dsQTL `-t 3` model, 3.6 ms per 300 bp row against 9.1 ms (CPU, 10 threads: 11.9 ms).
- MLX: RBF GkmExplain splits each batch's SV-weight query between Metal and the CPU, rebalanced per batch from the measured speeds, so the GPU no longer waits on the CPU's query. With the per-row V above, the dsQTL `-t 3` model, 200 × 300 bp on an M4: hypothetical 2.69 to 1.43 s, perturbation 7.27 to 1.75 s (CPU, 10 threads: 3.15 and 6.16 s).

### Fixed

- `save_lsgkm` / `save_npz` preserve `svm_type` (`epsilon_svr` omits `label`/`nr_sv` lines in LS-GKM format as required by `gkmpredict`), and `load_deltasvm_model` defaults to float64 with improved header detection.
- `load_classic_model` discovers gzipped `*_svseq.fa.gz` alongside `*_svalpha.out.gz`.

## [0.2.2] - 2026-11-16

### Changed

- CUDA: mutation impact (GkmExplain `-m 5`, `score_variants(method="gkmexplain")`) runs a fused pass through the l-mer index, which no longer builds K for ref and alt in full. Each chunk of variants scatters only the windows where the alleles differ into float64 scratch, and a block per variant reduces it. RTX 3080: 300 bp SNPs × 4,000, `-t 3` 4.51 to 2.36 s, `-t 2` without the l-mer table 3.10 to 0.23 s; dsQTL `-t 3`, 28,309 SNPs, 2.41 to 2.20 s. The full dsQTL set no longer runs out of GPU memory at the default `batch_size`.
- `use_lmer_table="auto"` builds the l-mer table when a scoring, ISM or mutation-impact call would cost more through the l-mer index than the build (~2e-7 s per l-mer), and reuses a table once built, including the one `to_deltasvm` builds. It replaces a fixed cutoff of 500 SVs, which skipped the table for small models however many sequences they scored (up to 20x slower), and built it for large models scoring a handful of sequences. Scores after `to_deltasvm` can differ from before at the 1e-16 level.
- Internal module layout, no change to the public API or results: `explain.py` is now the `gkmsvm.explain` package (`core`, `table`, `lmer`, `cpu`, `cuda`, `metal`, `weights`, `impact`, `common`); the l-mer index, masked-join and direct kernels each have their CPU, CUDA and Metal code in separate modules (`lmer_index_cpu`, `lmer_index_gpu`, `masked_cuda`, `masked_metal`, `direct_gpu`, `primitives`); and `svm.py`'s input helpers (`as_batch`, allele pairs, NaN/zero masking) moved to `gkmsvm/inputs.py`. Code that imported private helpers from `gkmsvm.svm` or the old `explain`/`lmer_index`/`masked`/`direct` modules needs the new paths.

## [0.2.1] - 2026-11-08

### Changed

- MLX: RBF ISM and l-mer index queries run in Metal at every index density, 1.4-5x the CPU (10 threads, M4) on the dsQTL `-t 3` model and its SV subsets; on dense indexes they used to fall back to the CPU, where Metal had been slower. ISM's thread blocks and each query row's threadgroup are now 1,024 threads (they were 128 and a thread per item in groups of 256), which keeps their atomics out of DRAM and off one another. End to end on MLX: RBF prediction 1.4-4.3x the CPU (was 0.86-1.14x), ISM 2.6-5.4x (was 1.0-3.2x).
- MLX: index scoring (deltaSVM tables, prediction, variant and ISM scoring through the SV index) runs a fused Metal query + reduce: persistent threadgroups scatter each row's hits into a per-group scratch of length S and reduce coef · f(K) on the GPU, so the [B, S] block and the host combine are gone. A 65,536 l-mer deltaSVM chunk on the dsQTL `-t 3` model: 21.4 s to 0.68 s (CPU, 10 threads: 2.46 s).
- MLX: query launches with fewer than 40 rows split each row across several threadgroups, so single SMO columns use the whole GPU: 6.3 to 1.2 ms per column; SMO at N = 10k with a 2,048-column cache 121 to 34 s.
- MLX: mutation impact (GkmExplain `-m 5`, `score_variants(method="gkmexplain")`) runs a fused Metal pass at every index density: 28,309 dsQTL SNPs in 21 s on an M5 (10 CPU threads: 52 s), about 2e-5 relative to the CPU.
- MLX: RBF GkmExplain (hypothetical, perturbation) overlaps each batch's Metal kernel with the next batch's CPU query of its SV weights: dsQTL `-t 3` model, 500 × 300 bp on an M5, hypothetical 8.8 to 5.6 s (10 CPU threads: 9.1 s), perturbation 1.6× the CPU.
- MLX: base codes of a one-hot input are taken on the host (unified memory, no copy) rather than by an argmax on the GPU that packing then waited on. Small `-t 2` calls now match the CPU: predict 2,000 × 300 bp 48.6 to 35.8 ms (CPU 32.0), 2,000 variants 8.7 to 4.6 ms (CPU 4.6).
- `solver="auto"` takes the precomputed Gram only when 1.1 × the Gram plus 2 GiB fits in 90% of available RAM (was: the Gram in 75%). Runs measure the Gram plus 0.9-2.0 GB, so on a 16 GB Mac the old rule let through runs that would swap.

### Fixed

- MLX precomputed Gram: MLX's buffer cache is cleared after each column panel. The panels grow, so the cache kept one buffer of every size, O(N²) beside the Gram: peak memory at N = 20k (M5) 11.1 to 5.0 GB.
- macOS: available memory is read from the VM statistics (free + inactive pages). macOS has no `SC_AVPHYS_PAGES`, so every Mac used to read as 8 GB, which set `solver="auto"`'s precomputed-Gram limit (N of about 28k whatever the RAM) and the SMO cache size.

### Added

- Benchmarks: Fig. S4B–F, GkmExplain (hypothetical, perturbation) and full ISM throughput on 300 bp sequences against LS-GKM, with float64-reference and summation-to-delta checks per run (`benchmarks/explain_throughput.py`, `make s4-explain`).
- Benchmarks: `--device mlx` for the timing panels and S4, and `make apple` (CPU, MLX and LS-GKM on one Mac, into `results/apple/`); `dev/gram_index_vs_masked.py --device mlx`.
- Benchmarks: Fig. S7, gkmsvm-lite on Apple Silicon (`make apple`, `results/apple/`), and `dev/mlx_index_density.py`, the Metal paths against the CPU by index density.

## [0.2.0.post1] - 2026-11-01

### Changed

- `_csmo.c` no longer carries a BSD-2-Clause label; like the rest of the package it is MIT (`LICENSE`). No code changes.

## [0.2.0] - 2026-10-30

### Breaking changes

Scores and outputs for the same inputs:

- `-t 3` (gkmrbf) is now LS-GKM's definition, `exp(gamma * (K_norm - 1))` on the normalized base kernel; 0.1.0 applied the RBF to the unnormalized kernel distance, so `-t 3` scores and trained models change.
- `-t 4` / `-t 5` (wgkm / wgkmrbf) are now LS-GKM's window-weighted kernel (the `-t 2` kernel with an integer weight per l-mer window by its distance from the sequence center); 0.1.0 weighted positions inside each l-mer, a different kernel that was 0.16-0.24 off `gkmpredict`. They now also take `d`.
- `d` now applies to `-t 0` (gkm_cnt), as in LS-GKM: pairs with more than `d` mismatches are not counted. Imported LS-GKM `-t 0` models were scored with the wrong kernel (up to 44% of score - bias); `-t 0` models saved by 0.1.0 (no `d` in their parameters) keep counting every pair.
- N is read as A on the forward strand and T on the reverse strand, as in LS-GKM, for every kernel type and in deltaSVM scoring; this changes scores of sequences (and SVs) containing N.
- GkmExplain importance mode now assigns N positions' importance to A (as lsgkm does) instead of zeroing them, so attributions sum to score - bias for sequences with N.
- Scores, ISM, attributions, Gram matrices, coefficients and deltaSVM weights are float64 on CPU and CUDA whatever the input dtype (float32 on MLX). In 0.1.0 precision followed the input or the SVs, so default-loaded models and CUDA scoring computed in float32.
- `score_variants(method="gkmexplain")` now returns the GkmExplain mutation impact score (lsgkm `gkmexplain -m 5`) instead of reading hypothetical attributions at the variant positions.
- `gkmexplain()` on an MLX model returns a NumPy float64 array, not an MLX array.
- `GkmSVM.support_sequences` is now `[S, L]` uint8 base codes (A=0/C=1/G=2/T=3), not `[S, 4, L]` one-hot. One-hot SVs passed to the constructor (e.g. from 0.1.0 npz files) are converted; npz files saved by 0.2.0 store codes and cannot be read by 0.1.0.
- `extract_loci` returns int8 one-hot arrays (was float32) and centers windows on the narrowPeak/DataFrame `summit` when present (`summit=False` restores the midpoint).

Removed or renamed API:

- The importers' `dtype` argument is removed (`load_lsgkm_model`, `load_classic_model`, `load_r_gkmsvm_model`).
- The classic and R gkmSVM importers read only the files `gkmsvm_train` actually writes (`PREFIX_svalpha.out` + `PREFIX_svseq.fa`); the LIBSVM-style-header and single `.gkmmodel` formats are dropped. The kernel is now given as arguments (`load_classic_model(alpha_path, svseq_path, L=10, k=6, d=3, filter_type=1)`, R names `L, K, maxnmm, useTgkm, addRC` for `load_r_gkmsvm_model`) and the bias is 0.
- `sv_chunk_size` is removed from `ism()` and `gkmexplain()`; use `batch_size` (inputs) and `model.sv_chunk_size`.
- The pure-Python SMO fallback is removed: without the compiled `_csmo` extension, `solver="smo"` raises.
- `train_gkmsvr` rejects unknown solver names (choices: `auto`, `libsvm`, `smo`, `nystrom`).
- `-t 4` / `-t 5` require `1 <= M <= 255` (LS-GKM stores weights as uint8).

### Added

- Masked-join gkm kernel (CPU, CUDA, Metal) for every kernel type, used for Gram matrices, SMO columns and scoring.
- Exact 4^l l-mer weight table for prediction with `-t 0/1/2/4` (l <= 12), controlled by `model.use_lmer_table`.
- Cached l-mer index for scoring, Gram matrices and SMO columns when the mismatch neighborhood is small (`model.use_lmer_index`), on CPU, CUDA and Metal.
- `mutation_impact(model, ref, alt)`: lsgkm's `gkmexplain -m 5` variant score (exported from `gkmsvm`).
- GkmExplain for every kernel type (`-t 0` to `-t 6`), a `"perturbation"` mode (lsgkm mode 4), and string mode names (`"importance"`, `"hypothetical"`, `"perturbation"`; integers still accepted).
- GkmExplain fast paths: SV l-mer weights, a precomputed explain table for `-t 0/1/2` (`model.use_explain_table`), and CUDA and Metal kernels.
- ISM works for every kernel type, with l-mer table and fused l-mer index paths on CPU, CUDA and Metal and bounded memory.
- `-t 6` (gkm_cnt_rbf / direct_rbf): RBF on the gapped k-mer count kernel, from the kundajelab lsgkm fork.
- Column-cached SMO for epsilon-SVR: `train_gkmsvr(solver="smo")` and `gkmsvm trainsvr --solver smo --cache-size`; `train_gkmsvr` also takes `nystrom`, `cache_size`, `tol`, `max_iter` and `max_gram_gb`.
- `pos_weight` in `train_gkmsvm` and `gkmsvm train -w` (LS-GKM's `-w`).
- Sequences of different lengths: scoring, training, ISM, GkmExplain, mutation impact and DeltaSVM accept mixed-length lists or `lengths=`; models keep `sv_lengths` through importers, npz and LS-GKM files.
- Inputs can be `[B, 4, L]` one-hot arrays, DNA strings, or `[B, L]` uint8 base codes.
- N accepted in string inputs (CLI and training); `allow_other` / `allow_other_bases` / `--allow-other-bases` read other non-ACGT letters as N, as LS-GKM does.
- CLI: `--genome` reads BED/narrowPeak summit windows from a genome FASTA, `--length` center-crops FASTA records, `--variable-length` keeps records at their own lengths; `train --solver nystrom`, `to-deltasvm --query-norm --device`, `score-variants --method`; `-t` accepts `0`-`6`.
- `extract_loci(return_mask=True)` returns a mask of the kept loci; `read_loci` reads BED/narrowPeak files without pandas.
- `to_deltasvm(query_norm=True)` builds weights equal to `gkmpredict` on each l-mer, as lsgkm deltaSVM pipelines do.
- `save_deltasvm_npz` / `load_deltasvm_npz` (and `load_model` detects DeltaSVM npz files).
- `batch_size` on `model()` and `ism()` (and `None` default on `score_variants()`); `GkmSVM.clear_caches()`.
- Oracle tests against LS-GKM (`gkmpredict`, `gkmtrain`, `gkmexplain` modes 0/1/4/5), lsgkm-svr, and the classic and R gkmSVM tools.
- Application-note benchmark pipeline (`benchmarks/`, one make target per figure panel), including a Stanford Sherlock submission pipeline for fixed CPU and GPU hardware.

### Changed

- Training is much faster: N=10k `-t 2` l=11 k=7 d=3 on a 16-thread Xeon, CPU 1711 s -> 55 s (LS-GKM 517 s), GPU 33 s -> 9 s; `-t 2` SMO with a 2048-column cache at N=5000, 283 s -> 5.7 s.
- Prediction against 8.5k SVs: 128 s -> 0.10 s on CPU and 0.02 s on GPU (LS-GKM 64 s).
- ISM: 1.5 s -> 4 ms per 300 bp sequence on a 72k-SV model (M4); no longer holds every mutant's per-SV values in memory.
- GkmExplain: 1.7 s -> 3.5 ms per 300 bp sequence on a 72k-SV model through the l-mer path, ~0.035 ms with the explain table.
- Mutation impact through the l-mer table: 500 dsQTL variants 7.0 s -> 0.01 s on CPU.
- RBF `to_deltasvm` on a 32,715-SV `-t 3` model: 318 s -> 88 s at 1 thread.
- Kernel scoring raises small batch sizes so each masked-join call amortizes its SV index.
- SMO `cache_size` defaults to sizing from available RAM (was 2048 in the API, 256 in the CLI); `solver="auto"` and the SMO cache respect a Slurm job's cgroup memory limit.
- `-t 4` / `-t 5` `M` and `H` default to LS-GKM's 50 and 50 (were required).
- `device="auto"` uses CUDA only when CuPy finds a GPU.
- `save_lsgkm` writes `norc` only when RC is off, so kundajelab lsgkm builds can read the files.
- Development, CI and benchmark installs use uv (`uv pip install -e . --group dev`).

### Fixed

- `ism()` crashed for `-t 3/4/5`.
- `gkmsvm trainsvr` crashed by passing `cache_size` to `train_gkmsvr`.
- `-t 4` SMO columns allocated tens of GB at once.
- `to_deltasvm(query_norm=False)` gave wrong weights for RBF models, and `to_deltasvm` no longer mutates the model or exhausts GPU memory.
- Classic and R gkmSVM importers failed on real `gkmsvm_train` output.
- The CLI's `-t 0`-`-t 5` strings were not resolved as kernel types.
- SV-chunked scoring of MLX models tried to import CuPy.
- MLX GkmExplain cache grew on every call; `one_hot_decode` failed on MLX arrays.
- The C SMO extension failed to load on newer macOS (duplicate `-rpath`) and training silently fell back.
- `device="auto"` failed with a CUDA driver error where CuPy is installed but no GPU is available.
- Python 3.14 compatibility in the dsQTL example's archive extraction.

## [0.1.0] - 2026-10-03

First release.

[Unreleased]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.2.0.post1...v0.2.1
[0.2.0.post1]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.2.0...v0.2.0.post1
[0.2.0]: https://github.com/adamyhe/gkmsvm-lite/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/adamyhe/gkmsvm-lite/releases/tag/v0.1.0
