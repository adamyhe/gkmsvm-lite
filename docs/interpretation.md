# Interpretation and attribution

## Why gradient methods don't work

gkm-SVMs compute kernel values through discrete k-mer counting and mismatch table lookups. There is no meaningful gradient through these operations. **Gradient-based attribution methods are not compatible with gkm-SVMs.** This includes DeepLIFT, DeepSHAP, Integrated Gradients, Saliency, GradCAM, and gradient-based methods in captum. Ledidi (gradient-based sequence design) is also incompatible.

**Perturbation-based methods do work** — they only need to evaluate the model, not differentiate through it. This includes KernelSHAP, Occlusion, Shapley Value Sampling, and Feature Ablation (all available in captum). However, these require many kernel evaluations per sequence and are much slower than GkmExplain or ISM. GkmExplain has theoretical connections to Integrated Gradients and is the recommended attribution method for gkm-SVMs: it handles epistatic motif logic (OR/redundancy) that saturates ISM.

## GkmExplain

GkmExplain analytically decomposes the SVM decision function into per-base importance scores. It provides theoretically grounded attributions with connections to Integrated Gradients. It works for every kernel type: a count-table base kernel (`-t 0/1/2/4`), or the RBF on top of one (`-t 3`/`-t 5`/`-t 6`). For RBF models, as in lsgkm, each SV's contributions are scaled by (exp(γ(K−1)) − exp(−γ))/K of its kernel value K with the sequence, so importance scores sum to score − bias − exp(−γ)·Σcoef. For weighted models (`-t 4/5`) each window pair's contributions carry the product of the two windows' weights, as in the kernel, so the same sums hold. This is what lsgkm's gkmexplain (kundajelab fork) does; the tests compare every mode with its output for `-t 0` to `-t 6`, including sequences of different lengths.

```python
from gkmsvm import gkmexplain

# Importance scores — non-zero only at reference bases
attr = gkmexplain(model, x, mode="importance")  # [B, 4, L]

# Hypothetical importance — all 4 bases at each position
hyp = gkmexplain(model, x, mode="hypothetical")  # [B, 4, L]

# Perturbation effect — discrete kernel Δ per single-base mutation
pert = gkmexplain(model, x, mode="perturbation")  # [B, 4, L]
```

`x` can also be a list of DNA strings (or one-hot arrays) of different lengths, or a padded array with `lengths=`; the result is then `[B, 4, L_max]`, zero past each sequence's length, NaN for sequences shorter than l. `ism()` takes the same inputs.

### Modes

**Importance** (`mode="importance"`, legacy `mode=0`) attributes the kernel value to the positions that actually match between the query and each support vector. Only the reference base at each position gets a non-zero score (an N's goes to A, which N is read as, as in lsgkm). Satisfies the completeness axiom: attributions sum to `score - bias`. Use for understanding what drives the current prediction.

**Hypothetical** (`mode="hypothetical"`, legacy `mode=1`) computes what the importance would be if each base were present at each position. All four channels can be non-zero. Corresponds to lsgkm C mode 1 (`perturbation_eff=0`). Use for:
- Motif discovery with TF-MoDISco (hypothetical contribution input)
- Generating sequence logos

Importance is mathematically identical to `hypothetical * one_hot_input`, with N counted as A. Internally, `mode="importance"` uses dedicated native paths across the explain table (`[4^l, l]`, 4× smaller so `l=12` fits in the 2 GiB auto limit; reuses a cached `"hypothetical"` table when already present), CPU, CUDA, and Metal.

**Perturbation** (`mode="perturbation"`, legacy `mode=2`) computes the discrete kernel-value change from each possible single-base mutation. At each position, the reference base channel is zero; alternate base channels contain the predicted score change from that mutation. Corresponds to lsgkm C mode 4 (`perturbation_eff=1` over every window pair with up to d+1 mismatches, which are all the pairs a substitution changes; mode 3 leaves out the d+1 pairs). Uses `gamma[m] = mismatch_table[m+1] - mismatch_table[m]` for match-to-mismatch and `kappa[m] = mismatch_table[m-1] - mismatch_table[m]` for mismatch-to-match. Each SV's kernel change is divided by the reference sequence's norm (not the mutant's), and for `-t 3`/`-t 5` the RBF is applied by lsgkm's proportional redistribution, as in the other modes, so this approximates the score change of each mutation rather than equaling it (use `ism()` for exact score changes). Use for per-position mutation maps.

**Mutation impact score** (`mutation_impact(model, ref, alt)`, or `model.score_variants(ref, alt, method="gkmexplain")`) is the variant effect score used in the GkmExplain paper's dsQTL evaluation (lsgkm `gkmexplain -m 5`). Per support vector, the base-kernel change is normalized by the *reference* sequence's norm; for RBF kernels the kernel value above its floor, `exp(γ(K-1)) - exp(-γ)`, is distributed in proportion to `ΔK / K`. It is a linearization, so it differs slightly from the kernel delta `score(alt) - score(ref)`. It works for every kernel type; without RBF it is linear in the SVs and reads the exact l-mer table when the model uses one (`-t 0/1/2/4`), and RBF models go through the cached l-mer index, visiting only the windows where the alleles differ. Verified against lsgkm `gkmexplain -m 5` output. With the paper's models it reproduces the paper's dsQTL AUPRCs exactly ([validation](validation.md#dsqtl-variant-effect-prediction)).

### Practical usage

```python
import numpy as np
from gkmsvm import load_model, one_hot_encode, gkmexplain

model = load_model("model.npz")
x = one_hot_encode("ACGTACGTACGTACGTACGT")[None, ...]

# Get importance scores
attr = gkmexplain(model, x, mode="importance")  # [1, 4, 20]

# Find most important positions
importance = attr[0].sum(axis=0)  # [20] — sum over bases
top_positions = np.argsort(-np.abs(importance))[:5]
print(f"Top 5 positions: {top_positions}")

# Get hypothetical scores for motif discovery
hyp = gkmexplain(model, x, mode="hypothetical")  # [1, 4, 20]

# Variant effect prediction
pert = gkmexplain(model, x, mode="perturbation")  # [1, 4, 20]
```

### Batching and memory

GkmExplain processes input sequences in batches (default 50); the per-SV kernel below also works through support vectors in chunks (default 2000 SVs, tunable via `model.sv_chunk_size`). For large inputs, `batch_size` controls memory and enables progress bars:

```python
attr = gkmexplain(model, x, mode="importance", batch_size=20, verbose=True)
```

The attribution is linear in the SVs (for RBF models, given each SV's kernel value with the query), so most models never loop over SVs:

- **Explain table** (non-RBF, l <= 12): every l-mer's attribution, precomputed once per mode with cache-blocked Walsh-Hadamard transforms (`[4^l, l]` for `"importance"`, 352 MiB at l = 11 and 1.5 GiB at l = 12; `[4^l, 4, l]` for `"hypothetical"`/`"perturbation"`, 1.4 GiB at l = 11) and kept in host memory across device moves; a query window then reads one row. `model.use_explain_table` (`"auto"`: built when a call's sequences would take longer than building it and it fits in 2 GiB, or reused once built; True/False force it). Lookups run on CPU.
- **l-mer path** (small mismatch neighborhoods, or many SV windows per neighbor): the SVs' coefficients are summed per l-mer once, and each query window visits only the l-mers within the mismatch cutoff, so a call costs nothing per SV; RBF models sum the query-dependent SV weights over the cached l-mer index instead. Runs on CPU, in CUDA, and in Metal.
- **Per-SV kernel** (otherwise; `model.use_explain_table = False` and `model.use_lmer_index = False` force it): compares packed uint32 windows (XOR + popcount), skipping window pairs beyond the mismatch cutoff (~99.9% for l=11 k=7 d=3), and decomposes only the contributing pairs per position, multiplying by the normalized coefficient and reducing over SVs in its inner loop, so there is no per-SV intermediate. On CPU a Numba kernel parallelizes over the batch; on NVIDIA GPUs a CuPy kernel runs one thread per (sequence, SV) pair and accumulates with float64 `atomicAdd` (compute capability >= 6.0).

Every path accumulates in float64. On Apple Silicon the l-mer path and the per-SV kernel run in Metal and write float32 partial sums per window, which are folded in float64 on CPU (Metal has no float64), and the result is a NumPy float64 array. Timings are in [performance](performance.md).

## In-silico mutagenesis (ISM)

ISM exhaustively scores all possible single-base mutations and reports the score change relative to the reference. It is evaluation-based (no gradients needed) and gives exact delta scores.

```python
from gkmsvm import ism

# Score all single-base mutations
deltas = ism(model, x)  # [B, 4, L] — delta scores

# Reference base positions are always 0.0
# Other bases show the score change if that mutation were made
```

### Window-delta optimization

ISM in gkmsvm-lite uses a window-delta optimization: when a single base changes, only ~l of the W = L - l + 1 kernel windows are affected. Only these windows are recomputed rather than the full kernel, making ISM ~(W/l)x faster than naive re-scoring.

ISM works for every kernel type and on all backends (CPU, NVIDIA GPU, and Apple Silicon MLX). The affected windows are packed (padded with a window value that cancels in the difference) and scored through the same structures as `model()`: models with the exact l-mer table (`-t 0/1/2/4`) add table weights, so ISM costs a few lookups per mutation (about 4 ms per 300 bp sequence for the 72,145-SV ENCFF579AOX model on an M4); others score the changed windows against the SVs through the cached l-mer index or the masked join, about 0.5 s per 300 bp sequence for a 32,715-SV `-t 3` model. For weighted models (`-t 4/5`) each changed window keeps the weight of its position in the sequence (0.05 s per 300 bp sequence for 1,000 SVs through the l-mer index on an M4, against 1.3 s for scoring every mutant).

### When to use what

| | GkmExplain | ISM | KernelSHAP |
|---|---|---|---|
| Speed | One table row or l-mer neighborhood per window (else window pairs within the cutoff) | Affected windows only, via the l-mer index where it applies | Orders of magnitude slower |
| Output | Analytical decomposition | Exact score deltas | Shapley values |
| Interpretation | What contributes to the kernel | What happens if you mutate | Feature importance with interactions |
| Epistatic logic | Handles OR/redundant motifs correctly | Saturates (misses redundant motifs) | Handles interactions |
| Hypothetical | What each base would contribute | N/A (inherently hypothetical) | N/A |
| Perturbation | Discrete kernel Δ per mutation | N/A | N/A |
| Use case | Recommended default | Exact mutation effects | When Shapley guarantees are needed |

GkmExplain is more informative than ISM. ISM suffers from **saturation effects**: when multiple motifs can independently drive the score (OR logic), mutating one motif has no effect if the other is intact, so ISM reports both as unimportant. GkmExplain analytically decomposes the kernel and correctly attributes importance to all contributing motifs regardless of redundancy. Hypothetical importance scores enable motif discovery with TF-MoDISco and are not available from ISM.

For variant effect prediction, use `model.score_variants(method="gkmexplain")` (the paper's mutation impact score) or `method="kernel"` for the exact score change. KernelSHAP provides formal Shapley value guarantees but is impractical for routine use due to the cost of repeated kernel evaluations.

## Paired REF/ALT scoring

For specific variants (not exhaustive mutagenesis), score REF and ALT sequences directly:

```python
from gkmsvm import one_hot_encode

ref = one_hot_encode("ACGTACGTACGTACGT")
alt = one_hot_encode("ACGTACGAACGTACGT")  # T→A at position 8

delta = model.score_variants(ref[None], alt[None]).item()  # score(alt) - score(ref)
```

This gives the exact score change for a specific variant; pass [N, 4, L] arrays to score many at once. Indels work too: pass lists of ref and alt sequences of different lengths, or padded arrays with `ref_lengths=` / `alt_lengths=`.

Note: `score(ALT) - score(REF)` from the full SVM is **not** identical to deltaSVM's k-mer weight approximation. DeltaSVM is a linear approximation that is faster but less accurate.

## Sequence design

For sequence design tasks (finding sequences that maximize or minimize the SVM score), use black-box optimization methods like simulated annealing. These work because they only require score evaluation, not gradients. This replaces the role that gradient-based tools like ledidi play for neural network models.

## Progress bars

All methods support `verbose=True` for tqdm progress bars on large inputs:

```python
scores = model(x, verbose=True)
deltas = ism(model, x, verbose=True)
attr = gkmexplain(model, x, mode="importance", verbose=True)
```
