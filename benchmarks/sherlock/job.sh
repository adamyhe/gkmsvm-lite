#!/usr/bin/env bash
# One Sherlock benchmark job, submitted by submit.sh (which sets the hardware):
#   job.sh setup [s3b]          envs, install, tests, data downloads
#   job.sh cpu|gpu <targets>    timing parts, on the fixed CPU or GPU hardware
#   job.sh copy                 primary run's CPU parts into results/$SET (--gpu-only)
#   job.sh merge <panels>       merge each panel's CPU and GPU parts
#   job.sh other <targets>      panels that time nothing (agreement, AUPRC, ...)
# Results go to $BENCH_REPO/benchmarks/results/, on the filesystem the checkout is on.
set -euo pipefail
: "${BENCH_REPO:?set by submit.sh}"
HW=$1
shift

if [[ $HW == copy ]]; then
    # Secondary GPU set (submit.sh --gpu-only --set): the primary run's CPU parts,
    # CPU score arrays and CPU-only tables into results/$SET, so its merges
    # combine them with this set's GPU parts. Only CPU arrays (reference_*,
    # *_cpu.npy, scores_lsgkm*), so this set's CUDA arrays are never overwritten;
    # cp -p keeps mtimes, so make sees the parts as current.
    : "${SET:?copy needs SET}"
    SRC="$BENCH_REPO/benchmarks/results${QUICK:+/quick}"
    DST="$SRC/$SET"
    mkdir -p "$DST/parts"
    cp -p "$SRC"/parts/*.cpu.tsv "$DST/parts/"
    for d in "$SRC"/parts/*.arrays; do
        [[ -d $d ]] || continue
        mkdir -p "$DST/parts/$(basename "$d")"
        find "$d" -maxdepth 1 -type f \( -name 'reference_*' -o -name '*_cpu.npy' \
            -o -name 'scores_lsgkm*' \) -exec cp -p {} "$DST/parts/$(basename "$d")/" \;
    done
    for f in timing_train_T1.tsv training_memory_cpu.tsv; do
        [[ -e $SRC/$f ]] && cp -p "$SRC/$f" "$DST/"
    done
    ls -la "$DST" "$DST/parts"
    exit 0
fi
# shellcheck source=env.sh
source "$BENCH_REPO/benchmarks/sherlock/env.sh"
export BENCH_HW=$HW
# conda's activation scripts read unset variables
activate() { set +u; conda activate "$1"; set -u; }

# Node-local temporary files and JIT caches: timed runs do no shared-filesystem
# I/O, and each job compiles its kernels in its own untimed warm-up rather than
# loading whatever another node or an older commit left in a shared cache
LOCAL="${L_SCRATCH_JOB:-${L_SCRATCH:-/tmp}/$SLURM_JOB_ID}"
export TMPDIR="$LOCAL/tmp" NUMBA_CACHE_DIR="$LOCAL/numba" CUPY_CACHE_DIR="$LOCAL/cupy"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$CUPY_CACHE_DIR"

# Result headers record the hardware request (Slurm exports no variable for it)
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    JOBINFO=$(scontrol show job "$SLURM_JOB_ID")
    BENCH_CONSTRAINT=$(grep -oP '\bFeatures=\K\S+' <<<"$JOBINFO" | grep -v '^(null)$' || true)
    # A whole node: --exclusive (OverSubscribe=NO), or every CPU of the node,
    # which submit.sh requests where --exclusive is ignored
    BENCH_EXCLUSIVE=0
    if grep -q 'OverSubscribe=NO' <<<"$JOBINFO"; then
        BENCH_EXCLUSIVE=1
    elif [[ $(grep -oP '\bNumCPUs=\K[0-9]+' <<<"$JOBINFO") == \
            "$(scontrol show node "${SLURMD_NODENAME:-$(hostname -s)}" | grep -oP '\bCPUTot=\K[0-9]+')" ]]; then
        BENCH_EXCLUSIVE=1
    fi
    export BENCH_CONSTRAINT BENCH_EXCLUSIVE
fi
echo ">>> $(hostname) job ${SLURM_JOB_ID:-?} ($HW): $*"
echo ">>> partition ${SLURM_JOB_PARTITION:-?}, constraint '${BENCH_CONSTRAINT:-}'," \
    "exclusive ${BENCH_EXCLUSIVE:-0}, $(nproc) CPUs"
lscpu | grep -E "^(Model name|Socket|Core|Thread|CPU MHz|CPU max MHz)" || true
if [[ $HW == gpu ]]; then
    nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm \
        --format=csv,noheader
fi
date

if [[ $HW == setup ]]; then
    # Envs (created in $CONDA_ENVS_PATH if missing), then this checkout into the
    # gkmsvm-lite env, editable, with uv
    if ! conda env list | grep -q "/$LSGKM_ENV\$"; then
        conda create -y -n "$LSGKM_ENV" -c bioconda -c conda-forge ls-gkm
    fi
    if ! conda env list | grep -q "/$LITE_ENV\$"; then
        conda create -y -n "$LITE_ENV" -c conda-forge python=3.11 uv
    fi
    activate "$LITE_ENV"
    command -v uv >/dev/null || conda install -y -n "$LITE_ENV" -c conda-forge uv
    uv pip install --python "$(command -v python)" -e "$BENCH_REPO[gpu]" --group "$BENCH_REPO/pyproject.toml:benchmarks" pytest
    # setup.py skips the SMO C extension when it fails to compile; fail here instead
    python -c "import gkmsvm._csmo"
    python -c "import gkmsvm, os; print('gkmsvm from', os.path.dirname(gkmsvm.__file__))"
    pytest -q -x -p no:cacheprovider "$BENCH_REPO/tests"
    cd "$BENCH_REPO/benchmarks"
    make data
    # S3B's data (downloads hg19) only when asked for
    if [[ ${1:-} == s3b ]]; then make data/ctcf/train_pos.fa; fi
    exit 0
fi

activate "$LITE_ENV"
# The env's editable install must be this checkout (setup makes it so)
python - "$BENCH_REPO" <<'EOF'
import os, sys
import gkmsvm, gkmsvm._csmo
here = os.path.realpath(os.path.dirname(gkmsvm.__file__))
want = os.path.realpath(os.path.join(sys.argv[1], "src", "gkmsvm"))
sys.exit(None if here == want else f"gkmsvm imports from {here}, not {want}: run setup")
EOF
cd "$BENCH_REPO/benchmarks"
DEVICE=cpu
[[ $HW == gpu || $HW == other ]] && DEVICE=cuda
MAKE_VARS=(SPLIT=1 DEVICE="$DEVICE" THREADS="${THREADS:-16}" LSGKM_ENV="$LSGKM_ENV")
[[ -d $LSGKM_BIN ]] && MAKE_VARS+=(LSGKM_BIN="$LSGKM_BIN")
[[ -d $MLSGKM_BIN ]] && MAKE_VARS+=(MLSGKM_BIN="$MLSGKM_BIN")
[[ -n ${SET:-} ]] && MAKE_VARS+=(SET="$SET")
[[ -n ${QUICK:-} ]] && MAKE_VARS+=(QUICK=1)
# A job's targets (several timing parts, or the panels that time nothing) are
# independent: one failing doesn't stop the rest
MAKE_VARS+=(-k)
echo ">>> make $* ${MAKE_VARS[*]}"
make "$@" "${MAKE_VARS[@]}"
date
