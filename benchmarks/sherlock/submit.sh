#!/usr/bin/env bash
# Submit the application-note benchmarks to Sherlock's scheduler, then exit.
#
# Timing panels are split into a CPU part (LS-GKM, mLS-GKM, gkmsvm-lite CPU)
# and a GPU part (gkmsvm-lite CUDA), each on one fixed hardware type, so times
# compare across panels and reruns. Each timing job holds a whole node (every
# CPU, --mem=0), so no other job shares its cores, caches or memory bandwidth,
# and packs several parts, so it waits for an empty node once:
#   CPU parts  two jobs (CPU_BINS, balanced by v0.3.0rc1's times), on CPU_CONSTRAINT
#   GPU parts  one job running every panel's GPU part, one GPU of the --gpu type
#   merge      per panel, once its CPU and GPU jobs end (a missing part fails it,
#              as merges never make parts): results/<file>.tsv
# --exclusive works only in the group's partition (normal, owners and gpu ignore
# it, and so does a job listing any of them), so whole nodes are requested as
# all their CPUs. owners jobs can be preempted: they requeue, and make reruns
# only the parts not yet written.
# Panels that time nothing (fig1a fig1d s1 s4-completeness s5) run as one small
# job, "other": any GPU with 16 GB+, 4 CPUs, 32 GB (v0.3.0rc1: 48 min, ~1 core,
# 19 GB peak).
# A setup job (envs, install, tests, downloads) runs first, on any CPU node
# (akundaje, normal or owners; it is idempotent, so a preempted one requeues).
#
#   bash benchmarks/sherlock/submit.sh                    # fig1b fig1c s2 s3 s4-explain
#   bash benchmarks/sherlock/submit.sh --quick            # small settings, results/quick/
#   bash benchmarks/sherlock/submit.sh --gpu a100 --set a100 --gpu-only --no-setup \
#       --setup-job 120 --cpu-jobs 123:124 fig1b fig1c s2 s3 s3b s4-explain
#   bash benchmarks/sherlock/submit.sh --no-setup --dry-run fig1c
#
# Panels: fig1b fig1c s2 s3 s4-explain s3b (LS-GKM up to a day per fit; not by default),
# other. --gpu-only --set: the primary run's CPU parts are copied into
# results/<set>/ by a job after --cpu-jobs (the primary run's CPU job ids) end,
# or at submit time without --cpu-jobs (they must exist by then). --setup-job: with
# --no-setup, wait for a setup job submitted earlier (its install is what runs).
# Overrides (environment): PARTITION, CPU_PARTITION, CPU_CONSTRAINT,
# GPU_PARTITION, GPU_CONSTRAINT, GPU_NODE_CPUS, GPU_TIME, CPU_TIME, THREADS,
# OTHER_TARGETS, SET.
set -euo pipefail
BENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export BENCH_REPO

GPU=l40s SETUP=1 DRY=0 QUICK= SET=${SET:-} GPU_ONLY=0 CPU_JOBS= SETUP_JOB=
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPU=$2; shift 2 ;;
        --set) SET=$2; shift 2 ;;
        --gpu-only) GPU_ONLY=1; shift ;;
        --cpu-jobs) CPU_JOBS=$2; shift 2 ;;
        --setup-job) SETUP_JOB=$2; shift 2 ;;
        --no-setup) SETUP=0; shift ;;
        --quick) QUICK=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        -*) echo "Unknown option: $1"; exit 1 ;;
        *) break ;;
    esac
done
PANELS=("$@")
[[ ${#PANELS[@]} -eq 0 ]] && PANELS=(fig1b fig1c s2 s3 s4-explain)
export QUICK SET

# ── Hardware ───────────────────────────────────────────────────────
# The group's partition, akundaje (jobs up to 7 days), plus owners (preemptible,
# 2 days) and, for CPU jobs, normal (2 days): the CPU type has 2 nodes in
# akundaje, 2 in normal and 30 in owners. CPU: AMD EPYC 9384X (64 cores, 384 GB).
PARTITION=${PARTITION:-akundaje}
CPU_PARTITION=${CPU_PARTITION:-$PARTITION,normal,owners}
CPU_CONSTRAINT=${CPU_CONSTRAINT:-CPU_SKU:9384X}
CPU_NODE_CPUS=${CPU_NODE_CPUS:-64}
# GPU: the GPU and the host CPU, which runs the GPU part's host-side work; GN:
# that node type's CPUs (0: share the node; the public gpu partition).
# GT: the GPU job's time limit, about 4x the v0.3.0rc1 run's GPU parts
# (fig1b fig1c s2 s3 s4-explain s3b: L40S 1.5 h, A100 1.6 h, P100 3.3 h)
case $GPU in
    l40s) GP=$PARTITION,owners GN=32 GT=06:00:00 GC="GPU_SKU:L40S&CPU_SKU:6426Y" ;;
    # owners' A100 80 GB nodes also have EPYC 7543 hosts (64 CPUs, 4 GPUs)
    a100) GP=$PARTITION,owners GN=128 GT=06:00:00 GC="GPU_SKU:A100_SXM4&GPU_MEM:80GB&CPU_SKU:7763" ;;
    h100) GP=gpu GN=0 GT=06:00:00 GC="GPU_SKU:H100_SXM5&CPU_SKU:8462Y+" ;; # public gpu: 48 h at most
    p100) GP=$PARTITION,owners GN=20 GT=12:00:00 GC="GPU_SKU:P100_PCIE&CPU_SKU:E5-2640v4" ;; # CC 6.0, the oldest supported
    *) echo "Unknown --gpu $GPU (l40s, a100, h100, p100)"; exit 1 ;;
esac
GPU_PARTITION=${GPU_PARTITION:-$GP}
GPU_CONSTRAINT=${GPU_CONSTRAINT:-$GC}
GPU_NODE_CPUS=${GPU_NODE_CPUS:-$GN}
GPU_TIME=${GPU_TIME:-$GT}
# THREADS: LS-GKM -T (1, 4 or 16) and gkmsvm-lite's CPU threads, everywhere
export THREADS=${THREADS:-16}

# CPU parts (v0.3.0rc1, 9384X): fig1b 24 min, fig1b-t1 2.8 h, fig1c 3.1 h, s2 15 min,
# s3 50 min, s3-lite 8 min, s4-explain 2.8 h, s3b 6 h. Two jobs of ~7.5 h and ~9 h,
# with a 2-day limit (normal's and owners' maximum).
CPU_BINS=("fig1c-cpu s4-explain-cpu s3-cpu s2-cpu fig1b-cpu"
    "s3b-cpu fig1b-cpu-t1 s3-cpu-lite")
CPU_TIME=${CPU_TIME:-2-00:00:00}
# GPU job host memory where the node is shared (S3/S3B hold the N x N Gram in
# host RAM); "other": any GPU with 16 GB+, few CPUs and threads
GPU_MEM=200G
OTHER_OPTS=(--partition="$PARTITION,gpu,owners" --requeue --gpus=1 --cpus-per-task=4
    --mem=32G --export=ALL,THREADS=4
    --constraint="GPU_MEM:16GB|GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB|GPU_MEM:141GB")
OTHER_TIME=03:00:00
# Each panel's jobs: CPU parts, GPU parts, and the targets the merge makes
declare -A CPU_UNITS=(
    [fig1b]="fig1b-cpu fig1b-cpu-t1" [fig1c]=fig1c-cpu [s2]=s2-cpu
    [s3]="s3-cpu s3-cpu-lite" [s3b]=s3b-cpu [s4-explain]=s4-explain-cpu
)
declare -A GPU_UNITS=(
    [fig1b]=fig1b-gpu [fig1c]=fig1c-gpu [s2]=s2-gpu [s3]=s3-gpu [s3b]=s3b-gpu
    [s4-explain]=s4-explain-gpu
)
OTHER_TARGETS=${OTHER_TARGETS:-fig1a fig1d s1 s4-completeness s5}
# S5 needs DART-Eval's data, downloaded from Synapse with your account
# (dart_download.py); without it, leave S5 out rather than fail in the job
DART_DIR=${DART_WORK_DIR:-$BENCH_REPO/benchmarks/data/dart-eval}
if [[ " $OTHER_TARGETS " == *" s5 "* && ! -d $DART_DIR ]]; then
    OTHER_TARGETS=${OTHER_TARGETS/s5/}
    echo "NOTE: no DART-Eval data in $DART_DIR (dart_download.py): 'other' skips s5"
fi

LOG_DIR="$BENCH_REPO/benchmarks/results/logs"
mkdir -p "$LOG_DIR"
JOB="$BENCH_REPO/benchmarks/sherlock/job.sh"
TAG="gkm${QUICK:+q}${SET:+-$SET}"
# Quick runs are small: short limits
[[ -n $QUICK ]] && CPU_TIME=04:00:00 GPU_TIME=04:00:00

submit() { # name, sbatch options..., -- job.sh arguments
    local name=$1 opts=() id
    shift
    while [[ $1 != -- ]]; do opts+=("$1"); shift; done
    shift
    local cmd=(sbatch --parsable --job-name="$TAG-$name" --output="$LOG_DIR/%x-%j.out"
        --kill-on-invalid-dep=yes "${opts[@]}" "$JOB" "$@")
    if [[ $DRY -eq 1 ]]; then
        echo "${cmd[*]}" >&2
        echo "DRY-$name"
    else
        id=$("${cmd[@]}")
        echo "$name: $id ($*)" >&2
        echo "$id"
    fi
}
cpu_opts() { # whole node
    echo --partition="$CPU_PARTITION" --constraint="$CPU_CONSTRAINT" --requeue \
        --cpus-per-task="$CPU_NODE_CPUS" --mem=0 --time="$CPU_TIME"
}
gpu_opts() { # whole node, unless GPU_NODE_CPUS is 0
    local o="--partition=$GPU_PARTITION --constraint=$GPU_CONSTRAINT --gpus=1 --time=$GPU_TIME"
    if [[ $GPU_NODE_CPUS -gt 0 ]]; then
        echo "$o --requeue --cpus-per-task=$GPU_NODE_CPUS --mem=0"
    else
        echo "$o --cpus-per-task=$THREADS --mem=$GPU_MEM"
    fi
}

echo "Repo $BENCH_REPO @ $(cd "$BENCH_REPO" && git rev-parse --short HEAD)"
# Outputs (results/, figures/) don't count, as in _common._git_commit
if [[ -n "$(cd "$BENCH_REPO" && git status --porcelain --untracked-files=no \
        | grep -vE '^.. "?benchmarks/(results|figures)/')" ]]; then
    echo "WARNING: uncommitted changes; results will be tagged <commit>-dirty"
fi
echo "CPU: $CPU_PARTITION [$CPU_CONSTRAINT], $CPU_NODE_CPUS CPUs (whole node);" \
    "GPU ($GPU): $GPU_PARTITION [$GPU_CONSTRAINT]," \
    "$([[ $GPU_NODE_CPUS -gt 0 ]] && echo "$GPU_NODE_CPUS CPUs (whole node)" || echo "$THREADS CPUs, shared node");" \
    "$THREADS threads;${SET:+ SET=$SET;}" \
    "$([[ $GPU_ONLY -eq 1 ]] && echo "GPU-only; ")panels: ${PANELS[*]}"

# A secondary SET's GPU parts (e.g. --gpu a100 --set a100 --gpu-only) merge with
# the primary run's CPU parts, copied into results/<set>/ (job.sh copy): by a job
# once --cpu-jobs succeed, or now when there are no --cpu-jobs
copy_dep=
if [[ $GPU_ONLY -eq 1 && -n $SET ]]; then
    if [[ -n $CPU_JOBS ]]; then
        copy_dep=$(submit copy --partition="$PARTITION" --cpus-per-task=1 --mem=4G \
            --time=00:30:00 --dependency="afterany:$CPU_JOBS" -- copy)
    elif [[ $DRY -eq 1 ]]; then
        echo "[dry-run] job.sh copy: primary CPU parts into results/$SET" >&2
    else
        bash "$JOB" copy
    fi
fi

setup_dep=()
if [[ $SETUP -eq 1 ]]; then
    want_ctcf=
    [[ " ${PANELS[*]} " == *" s3b "* ]] && want_ctcf=s3b
    id=$(submit setup --partition="$PARTITION,normal,owners" --requeue --cpus-per-task=8 --mem=32G \
        --time=06:00:00 -- setup $want_ctcf)
    setup_dep=(--dependency=afterok:$id)
elif [[ -n $SETUP_JOB ]]; then
    setup_dep=(--dependency=afterok:$SETUP_JOB)
fi

gpu_units=()
for p in "${PANELS[@]}"; do
    [[ $p == other ]] && continue
    [[ -n ${CPU_UNITS[$p]:-} ]] || { echo "Unknown panel: $p"; exit 1; }
    # shellcheck disable=SC2206
    gpu_units+=(${GPU_UNITS[$p]})
done
gpu_job=
if [[ ${#gpu_units[@]} -gt 0 ]]; then
    # shellcheck disable=SC2046
    gpu_job=$(submit gpu $(gpu_opts) ${setup_dep[@]+"${setup_dep[@]}"} -- gpu "${gpu_units[@]}")
fi
# CPU jobs: each bin's parts of the requested panels
declare -A cpu_job=()
if [[ $GPU_ONLY -eq 0 ]]; then
    want=" "
    for p in "${PANELS[@]}"; do [[ $p != other ]] && want+="${CPU_UNITS[$p]} "; done
    n=0
    for bin in "${CPU_BINS[@]}"; do
        n=$((n + 1)) units=()
        for u in $bin; do [[ $want == *" $u "* ]] && units+=("$u"); done
        [[ ${#units[@]} -eq 0 ]] && continue
        # shellcheck disable=SC2046
        id=$(submit "cpu$n" $(cpu_opts) ${setup_dep[@]+"${setup_dep[@]}"} -- cpu "${units[@]}")
        for u in "${units[@]}"; do cpu_job[$u]=$id; done
    done
fi
for p in "${PANELS[@]}"; do
    if [[ $p == other ]]; then
        submit other "${OTHER_OPTS[@]}" --time="$OTHER_TIME" \
            ${setup_dep[@]+"${setup_dep[@]}"} -- other $OTHER_TARGETS >/dev/null
        continue
    fi
    # afterany: CPU and GPU jobs run make -k, so one failed part leaves the
    # others; a panel missing a part fails its merge
    deps=()
    [[ -n $gpu_job ]] && deps+=("$gpu_job")
    if [[ $GPU_ONLY -eq 0 ]]; then
        for u in ${CPU_UNITS[$p]}; do
            [[ " ${deps[*]} " == *" ${cpu_job[$u]} "* ]] || deps+=("${cpu_job[$u]}")
        done
    fi
    dep="afterany:$(IFS=:; echo "${deps[*]}")"
    [[ -n $copy_dep ]] && dep+=",afterok:$copy_dep"
    submit "$p-merge" --partition="$PARTITION" --cpus-per-task=1 --mem=8G \
        --time=00:30:00 --dependency="$dep" -- merge "$p" >/dev/null
done
echo "Logs: $LOG_DIR. Check with: squeue --me"
