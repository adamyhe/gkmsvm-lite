# gkmsvm-lite

[![PyPI](https://img.shields.io/pypi/v/gkmsvm-lite)](https://pypi.org/project/gkmsvm-lite/)
[![CI](https://github.com/adamyhe/gkmsvm-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/adamyhe/gkmsvm-lite/actions/workflows/ci.yml)
[![Downloads](https://static.pepy.tech/badge/gkmsvm-lite)](https://pepy.tech/projects/gkmsvm-lite)

A Python implementation of gapped k-mer SVMs (gkm-SVMs) for DNA sequence analysis. Supports classification (C-SVC) and regression (epsilon-SVR), every LS-GKM kernel type (`-t 0` to `-t 6`), GPU acceleration via CuPy (NVIDIA) and MLX (Apple Silicon), and compatibility with models from LS-GKM, classic gkmSVM, and the R gkmSVM package.

## Install

```bash
uv pip install gkmsvm-lite              # CPU (NumPy + Numba)
uv pip install "gkmsvm-lite[gpu]"       # NVIDIA GPU (+ CuPy)
uv pip install "gkmsvm-lite[mlx]"       # Apple Silicon GPU (+ MLX)
```

With pip, drop the `uv` (`pip install "gkmsvm-lite[gpu]"`). In a uv project, instead use `uv add "gkmsvm-lite[gpu]"`

For development installation from source, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick start

```python
from gkmsvm import load_lsgkm_model, one_hot_encode, ism, gkmexplain

# Load an existing model
model = load_lsgkm_model("model.txt.gz")

# Score a sequence
x = one_hot_encode("ACGTACGTACGTACGT")[None, ...]  # [1, 4, 16]
score = model(x)  # [1, 1], float64 (float32 on MLX)
scores = model(["ACGTACGTACGTACGT", "ACGTNACGTACGTACGTAC"])  # DNA strings work too

# Variant effect prediction
ref = one_hot_encode("ACGTACGTACGTACGT")[None, ...]
alt = one_hot_encode("ACGTACGAACGTACGT")[None, ...]
delta = model.score_variants(ref, alt)  # score(alt) - score(ref)
impact = model.score_variants(ref, alt, method="gkmexplain")  # lsgkm gkmexplain -m 5

# Attribution
hyp = gkmexplain(model, x, mode="hypothetical")  # [1, 4, 16], any kernel
attr = gkmexplain(model, x, mode="importance")  # hypothetical × input
deltas = ism(model, x)  # [1, 4, 16] mutation deltas, any kernel

# GPU acceleration
model.cuda()  # NVIDIA
model.mlx()  # Apple Silicon
```

Speed and memory against LS-GKM are in [docs/performance.md](docs/performance.md).

## Command-line interface

```bash
gkmsvm predict -m model.npz -i sequences.fa -o scores.tsv --device cuda
gkmsvm train -p positive.fa -n negative.fa -o model.npz -l 11 -k 7 -d 3
gkmsvm train -p positive.fa --dinuc-shuffle -x 5 -o cv.tsv   # 5-fold CV with shuffled negatives
gkmsvm negatives -i peaks.bed --genome hg38.fa --method gc-matched -o neg.fa
gkmsvm explain -m model.npz -i sequences.fa -o attr.npz -s seqs.npz
gkmsvm ism -m model.npz -i sequences.fa -o ism.npz
gkmsvm score-variants -m model.npz -i variants.vcf.gz --genome hg38.fa -o deltas.tsv
gkmsvm to-deltasvm -m model.npz -o weights.npz
gkmsvm import -i model.txt.gz -f lsgkm -o model.npz
```

See [docs/cli.md](docs/cli.md) for full usage.

## Train a model

```python
from gkmsvm import train_gkmsvm, train_gkmsvr, cross_val_gkmsvm

# Classification (explicit negatives, or "dinuc_shuffle" for dinucleotide-shuffled negatives)
model = train_gkmsvm(pos_seqs, neg_seqs, l=11, k=7, d=3, C=1.0)
cv = cross_val_gkmsvm(pos_seqs, neg_seqs, n_folds=5, l=11, k=7, d=3)

# Regression (e.g., chromatin accessibility)
model = train_gkmsvr(sequences, labels, l=11, k=7, d=3, epsilon=0.1)

model.save("my_model.npz")
```

## Load models from any gkm-SVM package

```python
from gkmsvm import (
    load_lsgkm_model,  # LS-GKM / kundajelab/lsgkm
    load_classic_model,  # C++ gkmSVM (_svalpha.out + _svseq.fa)
    load_r_gkmsvm_model,  # R gkmSVM (the same files)
    load_deltasvm_model,  # DeltaSVM k-mer weights
    load_model,  # auto-detect npz or LS-GKM text
)
```

See [docs/models.md](docs/models.md) for format details, training options, and examples.

## Kernel types

All LS-GKM kernel types are supported:

| `-t` | Name         | Description                                |
| ---- | ------------ | ------------------------------------------ |
| 0    | gkm_cnt      | Direct gapped k-mer count                  |
| 1    | gkm_estfull  | Estimated full l-mer                       |
| 2    | gkm_esttrunc | Estimated truncated l-mer (LS-GKM default) |
| 3    | gkmrbf       | RBF-transformed estimated                  |
| 4    | wgkm         | Center-weighted gapped k-mer               |
| 5    | wgkmrbf      | Center-weighted RBF                        |
| 6    | gkm_cnt_rbf  | RBF on gkm_cnt (kundajelab lsgkm fork)     |

## Documentation

| Guide                                          | Contents                                                                     |
| ---------------------------------------------- | ---------------------------------------------------------------------------- |
| [CLI reference](docs/cli.md)                   | All `gkmsvm` subcommands, flags, and usage examples                          |
| [Loading and training models](docs/models.md)  | Importing from all formats, training SVC/SVR, solver selection, kernel types |
| [Scoring and variant effects](docs/scoring.md) | Inference, batch scoring, VEP, GPU acceleration, memory management           |
| [Interpretation](docs/interpretation.md)       | GkmExplain, ISM, when to use each, why gradients don't work                  |
| [Performance](docs/performance.md)             | Benchmarks, optimization details, tuning guidance                            |
| [Validation](docs/validation.md)               | Oracle tests against LS-GKM, GkmExplain paper dsQTL reproduction             |
| [Design decisions](docs/design.md)             | Architecture, kernel math, format specifications                             |
| [Roadmap](docs/roadmap.md)                     | Completed features and what's next                                           |

## Examples

| Notebook | Contents | |
| -------- | -------- | - |
| [deltasvm_dsqtl.ipynb](examples/deltasvm_dsqtl.ipynb) | Train gkm-SVMs on GM12878 DNase peaks, build deltaSVM weights, and score dsQTLs (Lee et al. 2015) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/gkmsvm-lite/blob/main/examples/deltasvm_dsqtl.ipynb) |
| [gkmexplain_encode.ipynb](examples/gkmexplain_encode.ipynb) | GkmExplain and ISM on a 72k-SV ENCODE ATAC-seq model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/gkmsvm-lite/blob/main/examples/gkmexplain_encode.ipynb) |
| [gkmexplain_replication.ipynb](examples/gkmexplain_replication.ipynb) | Reproduce the GkmExplain paper's Nanog analyses, through TF-MoDISco | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/gkmsvm-lite/blob/main/examples/gkmexplain_replication.ipynb) |

In Colab, the notebooks' first code cell clones this repository and installs gkmsvm-lite from it. Choose a GPU runtime for CUDA acceleration.

## Citation

If you use gkmsvm-lite, please cite the relevant methods papers:

> Ghandi M, Lee D, Mohammad-Noori M, Beer MA. Enhanced regulatory sequence prediction using gapped k-mer features. *PLoS Comput Biol* 10(7):e1003711 (2014).

> Ghandi M, Mohammad-Noori M, Ghareghani N, Lee D, Garraway L, Beer MA. gkmSVM: an R package for gapped-kmer SVM. *Bioinformatics* 32(14):2205-2207 (2016).

> Lee D. LS-GKM: a new gkm-SVM for large-scale datasets. *Bioinformatics* 32(14):2196-2198 (2016).

If you use GkmExplain:

> Shrikumar A, Prakash E, Kundaje A. GkmExplain: fast and accurate interpretation of nonlinear gapped k-mer SVMs. *Bioinformatics* 35(14):i173-i182 (2019).

If you use DeltaSVM:

> Lee D, Gorkin DU, Baker M, Strober BJ, Asoni AL, McCallion AS, Beer MA. A method to predict the impact of regulatory variants from DNA sequence. *Nat Genet* 47(8):955-961 (2015).

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## License

MIT. LS-GKM C (Dongwon-Lee/lsgkm) is GPL v3 — gkmsvm-lite is a clean-room reimplementation.
