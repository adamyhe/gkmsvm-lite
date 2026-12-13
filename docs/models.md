# Loading and training models

## Loading existing models

gkmsvm-lite can load models from all major gkm-SVM implementations. Every loader returns a `GkmSVM` instance with the same scoring interface.

### LS-GKM (Dongwon-Lee/lsgkm, kundajelab/lsgkm)

The most common format. LS-GKM models are plain text (or gzipped) files with key-value headers followed by an `SV` marker and support vector lines.

```python
from gkmsvm import load_lsgkm_model

# Plain text or gzip — auto-detected
model = load_lsgkm_model("model.txt")
model = load_lsgkm_model("model.txt.gz")

# Straight onto a GPU
model = load_lsgkm_model("model.txt.gz", device="cuda")
```

Models trained with kundajelab/lsgkm (which adds GkmExplain) and kundajelab/lsgkm-svr (which adds SVR) use the same format and load with this function.

Bias convention: `bias = -rho` (LIBSVM convention).

Support vectors are stored as `[S, L]` uint8 base codes (`model.support_sequences`; A=0, C=1, G=2, T=3). LS-GKM reads every non-ACGT letter as A before taking the reverse complement, so an N in an SV is A on the forward strand and T on the reverse one, as the coefficients were fit; letters other than ACGTN load the same way, with a warning. Models whose SVs differ in length (LS-GKM trained on raw peaks) keep each one's length in `model.sv_lengths`.

### Classic gkmSVM (C++) and R gkmSVM

`gkmsvm_train`, in the C++ tool (Ghandi et al. 2014) and in the R package (Ghandi et al. 2016, which shares its code and trains with kernlab), writes a model as two files: `PREFIX_svalpha.out` (`SV id <TAB> signed alpha`) and `PREFIX_svseq.fa`. They record no bias and no kernel: `gkmsvm_classify` scores `sum_i alpha_i K(x, sv_i)` with the kernel given on its command line. So pass the parameters given to `gkmsvm_kernel` (defaults are the tools': l=10, k=6, d=3, truncated filter, reverse complements):

```python
from gkmsvm import load_classic_model, load_r_gkmsvm_model

model = load_classic_model("mymodel_svalpha.out")  # finds mymodel_svseq.fa
model = load_classic_model("a_svalpha.out", "a_svseq.fa", L=11, k=7, d=3, filter_type=2)
model = load_r_gkmsvm_model("mymodel_svalpha.out", L=10, K=6, maxnmm=3, useTgkm=1)
```

`filter_type` is `gkmsvm_kernel -t` (R `useTgkm`): 0 full filter (`gkm_estfull`), 1 truncated (`gkm_esttrunc`), 2 gkm counts (`gkm_cnt`); wildcard and mismatch kernels (3, 4) aren't supported. CLI: `gkmsvm import -f classic -i mymodel_svalpha.out -o model.npz -l 10 -k 6 -d 3 -t 1`.

Scores equal `sum_i alpha_i K(x, sv_i)` with the kernel of the tools' `gkmsvm_kernel` (`tests/test_importers/test_gkmsvm_tools.py`), the kernel the alphas were fit with. `gkmsvm_classify`'s own output differs from that by up to about 2%: its tree and simple algorithms normalize differently from `gkmsvm_kernel`. Both tools read FASTA by dropping every letter other than ACGT, so SVs load that way (an N stretch is removed, not read as A); for `gkmsvm_classify`'s treatment of queries, drop those letters from them too.

### DeltaSVM weights

DeltaSVM models are k-mer weight files, not full SVMs. They provide fast linear approximations for variant effect scoring.

```python
from gkmsvm import load_deltasvm_model
from gkmsvm import DeltaSVM

# Load from k-mer weight file (l: the window length the weights were built for)
model = load_deltasvm_model("weights.txt", l=11)

# Score sequences
scores = model(x)  # [B, 1]

# Score variants
delta = model.score_variants(ref_seqs, alt_seqs)
```

DeltaSVM scoring is much faster than full SVM scoring since it uses a linear k-mer lookup instead of kernel evaluation against all support vectors. However, it is an approximation — `score(ALT) - score(REF)` from a full SVM differs from deltaSVM's linear estimate.

### Native format (npz)

Models trained or saved with gkmsvm-lite use a NumPy `.npz` format. Support vector sequences are stored 2-bit packed (4 bases per byte, ~3.7× smaller on disk than uncompressed codes; `load_model()` / `load_npz()` transparently reads both 2-bit and older uncompressed `.npz` files). The unified `load_model()` function auto-detects npz vs LS-GKM text format.

```python
from gkmsvm import load_model

# Auto-detects format
model = load_model("model.npz")  # native npz
model = load_model("model.txt.gz")  # LS-GKM text
```

### Saving models

Any `GkmSVM` model can be saved in either format:

```python
# Native npz (recommended — preserves full precision)
model.save("model.npz")

# LS-GKM text (interoperable with gkmpredict)
model.save("model.txt")
model.save("model.txt.gz")  # gzipped

# Explicit format override
model.save("model.bin", fmt="npz")
```

## Training new models

### Classification (C-SVC)

Train a binary classifier on positive and negative DNA sequences:

```python
from gkmsvm import train_gkmsvm

model = train_gkmsvm(
    pos_seqs=["ACGTACGT...", ...],  # positive sequences (strings or arrays)
    neg_seqs=["TGCATGCA...", ...],  # negative sequences, or "dinuc_shuffle"
    kernel_type="estimated",  # -t 2 (default), or "direct", "rbf", etc.
    l=11,
    k=7,
    d=3,  # kernel parameters
    C=1.0,  # regularization
    pos_weight=1.0,  # positives' C is pos_weight * C (LS-GKM -w)
)

# Score new sequences
scores = model(x)  # positive = predicted positive class
```

For motif discovery without an explicit negative set, pass `neg_seqs="dinuc_shuffle"` (optionally with `n_shuffles=1`, seeded by `random_state`) to generate dinucleotide-shuffled negatives on the fly. For genomic peak classification or variant scoring, GC-matched genomic negatives (`generate_gc_matched_negatives`) are usually stronger:

```python
from gkmsvm import dinuc_shuffle, generate_gc_matched_negatives

neg_shuf = dinuc_shuffle(pos_seqs, seed=42)
neg_gc = generate_gc_matched_negatives(
    "peaks.bed", "hg38.fa", in_window=300, exclude_loci="blacklist.bed", seed=42
)
```

### Cross-validation

K-fold cross-validation is available for both classification and regression (`cross_val_gkmsvm`, `cross_val_gkmsvr`). When `solver` resolves to `"libsvm"`, the N × N Gram matrix is computed once and sliced per fold. With `neg_seqs="dinuc_shuffle"`, each positive and its shuffled copy(s) are assigned to the same fold to prevent train/validation leakage.

```python
from gkmsvm import cross_val_gkmsvm, cross_val_gkmsvr

cv = cross_val_gkmsvm(pos_seqs, neg_seqs, n_folds=5, l=11, k=7, d=3)
print(cv["auroc"], cv["auprc"])

cv_svr = cross_val_gkmsvr(sequences, labels, n_folds=5, l=11, k=7, d=3, epsilon=0.1)
print(cv_svr["r"], cv_svr["rmse"])
```

Input sequences can be DNA strings, pre-encoded `[N, 4, L]` one-hot arrays, or `[N, L]` uint8 base codes. Strings may contain N (scored as A on the forward strand, as LS-GKM does); other letters raise unless `allow_other_bases=True`, which reads them as N. Lists may mix lengths (LS-GKM trains on raw peaks that way) and the model keeps `sv_lengths`; a sequence shorter than `l` is an error. The ENCODE-style pipeline uses fixed windows instead (CLI `--genome`/`--length`, [CLI inputs](cli.md#inputs)).

### Regression (epsilon-SVR)

Train a regression model on sequences with continuous labels (e.g., chromatin accessibility, gene expression):

```python
from gkmsvm import train_gkmsvr

model = train_gkmsvr(
    sequences=["ACGTACGT...", ...],  # DNA sequences
    labels=[0.5, 1.2, -0.3, ...],  # continuous target values
    kernel_type="estimated",
    l=11,
    k=7,
    d=3,
    C=1.0,
    epsilon=0.1,  # tube width — errors within ±epsilon are ignored
)

# Predict continuous values
predictions = model(x)  # [B, 1]
```

### Solver selection

Training needs kernel values between pairs of training sequences.

- **Precomputed Gram + sklearn** (`solver="libsvm"`): computes the full N x N kernel matrix in host RAM (tiles on the training device) and passes it to scikit-learn's LIBSVM-backed `SVC(kernel="precomputed")`. Fast, but O(N^2) memory: ~800 MB at N=10K.
- **Column-cached SMO** (`solver="smo"`): division-free WSS3 working set selection with sorted active-set shrinking (eager SIMD-friendly gradient updates), fused SVR gradient loops, and a float32 LRU cache of kernel columns in a C extension; memory is O(cache_size x N) (4 bytes/entry). When the l-mer index applies (a small mismatch neighborhood, e.g. d <= 3 with l <= 12, any kernel type) a column is one query of an l-mer index over the training set; otherwise columns are computed in batches through the masked join. With a cache smaller than N, evicted columns are recomputed, so it is slower than libsvm when the Gram fits.
- **Nyström approximation** (`solver="nystrom"`): computes kernel values against `n_components` landmarks only (`K_nm`, O(N m) memory and time), solves a linear SVM/SVR directly in the m-dimensional Nyström feature space (no N x N Gram), and projects weights back onto the <= m landmark support vectors. Saves both time and memory at large N; the solution is approximate. The model's support vectors are the landmarks, so accuracy depends on m more than when an approximate Gram trained an exact-kernel model: the default, min(N, max(2000, 20√N)), matched or beat that older path's held-out AUROC on GM12878 300 bp (`-t 2`, l=10) at N = 8k-40k (N=40k: 4,000 landmarks, AUROC 0.934 vs 0.922, in half the time).
- **Auto** (`solver="auto"`, default): libsvm when the Gram and the run's other memory fit in available RAM (1.1 × N²×8 bytes + 2 GiB in 90% of it; and the Gram is under `max_gram_gb`), else SMO with a warning.

```python
model = train_gkmsvm(pos, neg, solver="libsvm")  # needs N^2 memory
model = train_gkmsvm(pos, neg, solver="smo", cache_size=2048)  # O(cache_size x N)
model = train_gkmsvm(pos, neg, solver="nystrom", n_components=500)  # approximate

# SVR takes the same solvers (smo: LIBSVM's epsilon-SVR dual, as lsgkm-svr)
model = train_gkmsvr(seqs, labels, solver="smo")
```

Training works on all backends (CPU, NVIDIA GPU, Apple Silicon MLX). `device="auto"` (the default) uses CUDA only when CuPy finds a usable GPU, else MLX if installed, else CPU. The returned model is on CPU; use `model.cuda()` or `model.mlx()` to move it for inference. Timings are in [performance](performance.md#measurements).

### Kernel types

All seven kernel types are supported for both training and inference:

| Flag | Alias | Use case |
|---|---|---|
| `-t 0` | `direct` | Gapped k-mer counting over window pairs within `d` mismatches, as in LS-GKM. Best for short sequences or small k. |
| `-t 2` | `estimated` | Default. Truncated estimated kernel, fastest for large l. |
| `-t 1` | `estimated_full` | Like estimated but without truncation. |
| `-t 3` | `rbf` | RBF transform on estimated kernel. Better for some tasks. |
| `-t 4` | `weighted` | `-t 2` with l-mers near the sequence center weighted up to `M` times more (`M`, `H`; LS-GKM defaults 50, 50). |
| `-t 5` | `weighted_rbf` | Center-weighted + RBF (`M`, `H`, `gamma`). |
| `-t 6` | `direct_rbf` | RBF on the gapped k-mer count kernel (`gamma`; `gkm_cnt_rbf`, in the kundajelab lsgkm fork only). |

`d` caps the mismatches of the window pairs every kernel type counts, `-t 0` included, as LS-GKM's search does (gkmsvm-lite 0.1.0 counted every `-t 0` pair, so its `-t 0` scores differ). A `-t 0` model whose parameters hold no `d` still counts every pair.

```python
# Weighted kernel example
model = train_gkmsvm(
    pos,
    neg,
    kernel_type="weighted",
    l=11,
    k=7,
    d=3,
    M=50,  # weight of the center window (1-255)
    H=50.0,  # half-life of the weights, in bp from the center
)
```

### Training workflow example

A typical workflow for training on ATAC-seq peaks:

```python
from gkmsvm import train_gkmsvm, read_fasta, one_hot_encode, ism, gkmexplain

# Load sequences
pos_records = read_fasta("positive_peaks.fa")
neg_records = read_fasta("negative_peaks.fa")
pos_seqs = [seq for _, seq in pos_records]
neg_seqs = [seq for _, seq in neg_records]

# Train
model = train_gkmsvm(pos_seqs, neg_seqs, l=11, k=7, d=3, C=1.0)

# Save
model.save("my_model.npz")

# Score new sequences
test_records = read_fasta("test.fa")
test_seqs = [one_hot_encode(seq, allow_n=True) for _, seq in test_records]
import numpy as np

x = np.stack(test_seqs)
scores = model(x)

# Interpret
attr = gkmexplain(model, x, mode="importance")
```
