#!/bin/bash
# =============================================================================
# submit_training.sh
# =============================================================================
# Submits the rest of the pipeline as a dependency chain and returns at once:
#
#   06_baseline  ->  07_train direct      ->  08_evaluate direct
#                \_  07_train autoregr.   ->  08_evaluate autoregr.
#
# The two trainings are independent, so they queue in parallel. Each evaluation
# waits only on its own training.
#
#   bash .../submit_training.sh --gpu-partition <real> --gpu-gres <real>
#   bash .../submit_training.sh --dry-run            # print, submit nothing
#   bash .../submit_training.sh --arch direct        # one architecture only
#   bash .../submit_training.sh --eval-only          # score existing checkpoints
#
# WHY THERE IS NO POLLING LOOP HERE
# =================================
# An earlier version blocked between steps by polling squeue, and it had a bug
# that stopped the chain after the first job every time:
#
#     while [ "$pending" -eq 1 ]; do
#         pending=0
#         ...
#         [ "$pending" -eq 1 ] && sleep 60     <- returns 1 when nothing pends
#     done
#
# A while loop returns the status of the last command run in its body, so once
# nothing was pending the loop returned 1, the function returned 1, and `set -e`
# killed the script. It looked intermittent only because --dry-run returned
# early with status 0 and so always worked.
#
# Polling was never needed. submit_rasterize.sh has to block because its array
# size is only known once a previous step writes the list file; here every job
# count is known up front, so SLURM's own --dependency=afterok does the
# sequencing. That deletes the loop, the sacct state checks, and the need to
# keep a tmux session alive for 22 hours.
#
# afterok also enforces what the old check_strict hand-rolled: if a training job
# fails, its evaluation never runs. SLURM leaves it pending with reason
# DependencyNeverSatisfied, so check for that rather than assuming it is queued.
#
# =============================================================================
# >>> THE GPU PARTITION AND GRES ARE GUESSES <<<
# =============================================================================
#   sinfo -o "%20P %10G %8D %10m %10c %12l" | grep -i gpu
#
# then pass --gpu-partition and --gpu-gres, which override the #SBATCH lines in
# the job files. A 16 GB card suffices for either model (outline 9.3).
# =============================================================================
set -e

WORK_DIR=/scratch/sl323/dl_surrogate
SCRIPTS=/projects/mk182/sl323/dl_surrogate/slurm
CKPT_DIR="$WORK_DIR/checkpoints"
RESULTS="$WORK_DIR/results"

SAMPLES="$WORK_DIR/samples.csv"
PROBLEM="$WORK_DIR/problem.json"
NORM_STATS="$WORK_DIR/norm_stats.json"
TENSOR_DIR="$WORK_DIR/tensors"
MEAN_FIELD="$WORK_DIR/mean_field.npy"
BASELINE_JSON="$WORK_DIR/baseline_stats.json"

GPU_PARTITION="commons"
GPU_GRES="gpu:lovelace:1"
ARCHS="direct autoregressive"
DO_BASELINE=0
DO_TRAIN=1
DRY_RUN=0
EPOCHS=""

while [ $# -gt 0 ]; do
    case "$1" in
        --gpu-partition) GPU_PARTITION="$2"; shift 2 ;;
        --gpu-gres)      GPU_GRES="$2"; shift 2 ;;
        --arch)          ARCHS="$2"; shift 2 ;;
        --epochs)        EPOCHS="$2"; shift 2 ;;
        --skip-baseline) DO_BASELINE=0; shift ;;
        --eval-only)     DO_BASELINE=0; DO_TRAIN=0; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

for a in $ARCHS; do
    case "$a" in
        direct|autoregressive) ;;
        *) echo "ERROR: --arch must be 'direct', 'autoregressive', or both" >&2
           exit 1 ;;
    esac
done

[ -d "$WORK_DIR" ] || { echo "ERROR: WORK_DIR missing: $WORK_DIR" >&2; exit 1; }
cd "$WORK_DIR"
mkdir -p logs "$CKPT_DIR" "$RESULTS"

echo "working directory: $PWD"
echo "architectures:     $ARCHS"
echo "gpu partition:     $GPU_PARTITION    gres: $GPU_GRES"
[ -n "${DL_CONDA_ENV:-}" ] && echo "conda env:         $DL_CONDA_ENV"
[ "$DRY_RUN" -eq 1 ] && echo "DRY RUN -- nothing will be submitted"
echo

if [ "$GPU_PARTITION" = "gpu" ] && [ "$GPU_GRES" = "gpu:1" ]; then
    echo "NOTE: using the placeholder GPU request. If the jobs fail to start or"
    echo "      land without a GPU, run:"
    echo "        sinfo -o \"%20P %10G %8D %10m %10c %12l\" | grep -i gpu"
    echo "      and pass --gpu-partition / --gpu-gres."
    echo
fi

# ---- inputs must exist before anything is queued --------------------------
echo "=== checking inputs ==="
missing=0
for f in "$SAMPLES" "$PROBLEM" "$NORM_STATS"; do
    if [ -f "$f" ]; then echo "  ok      $f"
    else echo "  MISSING $f"; missing=1; fi
done
if [ -d "$TENSOR_DIR" ]; then
    n=$(find "$TENSOR_DIR" -maxdepth 1 -name 'run_*.npy' | wc -l)
    echo "  ok      $TENSOR_DIR  ($n tensors)"
    [ "$n" -lt 1 ] && { echo "  ERROR: no tensors"; missing=1; }
else
    echo "  MISSING $TENSOR_DIR"; missing=1
fi
if [ "$DO_BASELINE" -eq 0 ]; then
    for f in "$MEAN_FIELD" "$BASELINE_JSON"; do
        if [ -f "$f" ]; then echo "  ok      $f"
        else echo "  MISSING $f (needed when the baseline step is skipped)"; missing=1; fi
    done
fi
if [ "$DO_TRAIN" -eq 0 ]; then
    for a in $ARCHS; do
        f="$CKPT_DIR/${a}_best.pt"
        if [ -f "$f" ]; then echo "  ok      $f"
        else echo "  MISSING $f (needed with --eval-only)"; missing=1; fi
    done
fi
[ "$missing" -eq 0 ] || { echo "Aborting: run submit_rasterize.sh first." >&2; exit 1; }
echo

submit() {
    local script=$1; shift
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "  [dry-run] sbatch $* $(basename "$script")" >&2
        echo "DRY$RANDOM"
        return 0
    fi
    sbatch --parsable "$@" "$script"
}

GPU_ARGS=(--partition="$GPU_PARTITION" --gres="$GPU_GRES")
ENV_EXPORT="ALL"
[ -n "${DL_CONDA_ENV:-}" ] && ENV_EXPORT="ALL,DL_CONDA_ENV=${DL_CONDA_ENV}"

# ---- 06 baseline (CPU) ----------------------------------------------------
BASE_DEP=()
if [ "$DO_BASELINE" -eq 1 ]; then
    JB=$(submit "$SCRIPTS/06_baseline.slurm" --export="$ENV_EXPORT")
    echo "06_baseline                 job $JB"
    BASE_DEP=(--dependency=afterok:"$JB")
fi

# ---- 07 training (GPU), both architectures in parallel --------------------
declare -A TRAIN_JOB
if [ "$DO_TRAIN" -eq 1 ]; then
    for a in $ARCHS; do
        exp="${ENV_EXPORT},ARCH=${a}"
        [ -n "$EPOCHS" ] && exp="${exp},EPOCHS=${EPOCHS}"
        j=$(submit "$SCRIPTS/07_train.slurm" "${GPU_ARGS[@]}" \
            "${BASE_DEP[@]}" --export="$exp")
        TRAIN_JOB[$a]=$j
        echo "07_train $a$(printf '%*s' $((18 - ${#a})) '')job $j"
    done
fi

# ---- 08 evaluation (GPU), each after its own training --------------------
declare -A EVAL_JOB
for a in $ARCHS; do
    dep=()
    if [ "$DO_TRAIN" -eq 1 ]; then
        dep=(--dependency=afterok:"${TRAIN_JOB[$a]}")
    elif [ "$DO_BASELINE" -eq 1 ]; then
        dep=("${BASE_DEP[@]}")
    fi
    j=$(submit "$SCRIPTS/08_evaluate.slurm" "${GPU_ARGS[@]}" "${dep[@]}" \
        --export="${ENV_EXPORT},ARCH=${a}")
    EVAL_JOB[$a]=$j
    echo "08_evaluate $a$(printf '%*s' $((15 - ${#a})) '')job $j"
done

if [ "$DRY_RUN" -eq 1 ]; then
    echo
    echo "Dry run complete. Nothing was submitted."
    exit 0
fi

echo
echo "All jobs queued. This script does not wait -- SLURM runs the chain."
echo
echo "  watch:    squeue -u \$USER"
echo "  a job stuck on 'DependencyNeverSatisfied' means the step before it"
echo "  failed; read that step's log in $PWD/logs and scancel the stragglers."
echo
echo "WHEN THE EVALUATIONS FINISH, read the oracle passes FIRST. Both must show"
echo "relative L2 and d_surrogate/d_ABM of exactly 0:"
for a in $ARCHS; do echo "    $RESULTS/${a}_oracle.json"; done
echo "A non-zero oracle means the harness is misaligning predictions with"
echo "targets, and every number in the real pass is meaningless."
echo
echo "THEN the results:"
for a in $ARCHS; do echo "    $RESULTS/${a}_metrics.json"; done
echo
echo "Read them against outline Section 14:"
echo "  - d_surrogate/d_ABM below 1 means the network is closer than a rerun of"
echo "    the simulator; the floor is about 0.7, not 0"
echo "  - compare each model's relative L2 against the baseline column. A model"
echo "    that does not beat the parameter-blind mean field has not learned to"
echo "    use the parameters at all, which is a training failure rather than a"
echo "    limit of the formulation"
echo "  - variance ratio below 1 is over-smoothing, which mean-squared error"
echo "    rewards and relative L2 alone will not reveal"
echo "  - for any channel empty in the test data, relative L2 reads 'no signal'"
echo "    and metric 9 reports invented cells per frame instead; zero is correct"
echo
echo "Two metrics will NOT be filled in:"
echo "  - metric 8, error beyond t = T, needs runs continued past day 10. None"
echo "    exist, so extrapolation is unmeasured and must not be claimed."
echo "  - metric 6's speedup needs physicell_wallclock_seconds.txt under"
echo "    $WORK_DIR/runs."
echo
echo "Check the first epoch's reported minutes before trusting the --time and"
echo "--train-batches values; both are arithmetic, not measurement:"
for a in $ARCHS; do echo "    $PWD/logs/07_train_${TRAIN_JOB[$a]:-<jobid>}.out"; done
