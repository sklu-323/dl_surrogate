#!/bin/bash
# =============================================================================
# submit_rasterize.sh
# =============================================================================
# Submits the deep learning data-preparation steps as a chain:
#   build rasterize_list.txt -> 04_rasterize_array -> 05_normalization_stats
#
# Picks up where submit_pipeline.sh stops. That script ends with
# run_inventory.csv; this one reads it and produces the tensors and the frozen
# normalization scales that every model, loss and metric downstream consumes.
#
# Run directly on a login node (this is NOT itself an sbatch script):
#   bash /projects/mk182/sl323/dl_surrogate/slurm/submit_rasterize.sh
#   bash .../submit_rasterize.sh --overwrite        # re-rasterize existing runs
#
# Like submit_pipeline.sh it blocks between steps by polling rather than using
# SLURM --dependency, because the array size is only known once the list file
# is written. Keep the session alive with tmux/screen.
#
# DIFFERENCE FROM submit_pipeline.sh: BOTH STEPS ARE STRICT
# ---------------------------------------------------------
# submit_pipeline.sh has to be tolerant of its simulation array, because a
# boundary crash is an expected simulation death and the array cannot
# distinguish it from a real problem.
#
# 04_rasterize_array.slurm does that triage itself. A run that wrote no paired
# snapshots exits 2 inside the task and is converted to exit 0 there. So by the
# time a task reports FAILED to the scheduler, it is a genuine pipeline error:
# a failed mesh-ordering assertion, a cells.mat with missing rows, non-finite
# values after the float16 cast, an OOM, or a timeout. None of those should be
# carried into training.
#
# That is why this driver aborts on any failure, and why letting it be tolerant
# would be a mistake -- 05 would silently compute normalization scales over a
# partial tensor set, and every downstream number would be quietly wrong.
# =============================================================================
set -e

WORK_DIR=/scratch/sl323/dl_surrogate
SCRIPTS=/projects/mk182/sl323/dl_surrogate/slurm
DESIGN_DIR=/scratch/sl323/dl_surrogate
TENSOR_DIR=/scratch/sl323/dl_surrogate/tensors

INVENTORY="$DESIGN_DIR/run_inventory.csv"
RASTERIZE_LIST="$DESIGN_DIR/rasterize_list.txt"
SAMPLES="$DESIGN_DIR/samples.csv"
NORM_STATS="$DESIGN_DIR/norm_stats.json"

RASTERIZE_EXTRA_ARGS=""
for arg in "$@"; do
    case "$arg" in
        --overwrite) RASTERIZE_EXTRA_ARGS="--overwrite" ;;
        *) echo "Unknown option: $arg" >&2; exit 1 ;;
    esac
done

if [ ! -d "$WORK_DIR" ]; then
    echo "ERROR: WORK_DIR does not exist: $WORK_DIR" >&2
    exit 1
fi
cd "$WORK_DIR"

# Must exist BEFORE sbatch: SLURM opens --output when the job starts and fails
# the job if its directory is missing.
mkdir -p logs "$TENSOR_DIR"

echo "working directory: $PWD"
echo "job logs:          $PWD/logs"
echo "tensors:           $TENSOR_DIR"
[ -n "$RASTERIZE_EXTRA_ARGS" ] && echo "rasterizer args:   $RASTERIZE_EXTRA_ARGS"
echo

# ---- helpers, same shape as submit_pipeline.sh ----------------------------
submit() {
    local script=$1
    shift
    sbatch --parsable "$@" "$script"
}

poll_until_done() {
    local jobid=$1 label=$2
    echo "Waiting for $label (job $jobid)..."
    while [ -n "$(squeue -h -j "$jobid" 2>/dev/null)" ]; do
        sleep 30
    done
}

bad_task_count() {
    sacct -j "$1" --format=State --noheader 2>/dev/null \
        | grep -cE "FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL" || true
}

wait_strict() {
    local jobid=$1 label=$2
    poll_until_done "$jobid" "$label"
    local bad
    bad=$(bad_task_count "$jobid")
    if [ "$bad" -gt 0 ]; then
        echo "ERROR: $label (job $jobid) had $bad non-successful task(s)." >&2
        sacct -j "$jobid" --format=JobID,State,ExitCode --noheader >&2 || true
        echo "See the header of this script: a FAILED rasterize task is a" >&2
        echo "pipeline error, not an expected simulation death. Aborting before" >&2
        echo "normalization scales get computed over a partial tensor set." >&2
        exit 1
    fi
    echo "$label (job $jobid) finished cleanly."
}

# ---- Step 1/3: build the list ---------------------------------------------
# Parsed with python's csv module rather than awk -F, because probe_error in
# run_inventory.csv can contain a comma (it holds exception text), which would
# shift every column after it.
echo "=== Step 1/3: build rasterize_list.txt from run_inventory.csv ==="
if [ ! -f "$INVENTORY" ]; then
    echo "ERROR: $INVENTORY not found. Run submit_pipeline.sh first." >&2
    exit 1
fi

PYTHON_LOCAL="${PYTHON_LOCAL:-python3}"
command -v "$PYTHON_LOCAL" >/dev/null 2>&1 || \
    PYTHON_LOCAL=/projects/mk182/sl323/conda_envs/cma-es/bin/python

"$PYTHON_LOCAL" - "$INVENTORY" "$RASTERIZE_LIST" <<'PYEOF'
import csv, sys
inv_path, out_path = sys.argv[1], sys.argv[2]
with open(inv_path, newline="") as fh:
    rows = list(csv.DictReader(fh))
if not rows:
    sys.exit("ERROR run_inventory.csv has no rows")
for col in ("run_id", "run_dir", "design_id", "n_usable_frames"):
    if col not in rows[0]:
        sys.exit(f"ERROR run_inventory.csv has no '{col}' column")

design_ids = sorted({r["design_id"] for r in rows if r["design_id"]})
if len(design_ids) != 1:
    sys.exit(f"ERROR inventory mixes design_ids {design_ids}; regenerate it")

kept, skipped = [], []
for r in rows:
    try:
        n = int(float(r["n_usable_frames"] or 0))
    except ValueError:
        n = 0
    (kept if n >= 1 else skipped).append(r)

with open(out_path, "w") as fh:
    for r in kept:
        fh.write(f"{r['run_id']} {r['run_dir']} {r['design_id']}\n")

print(f"  design_id:        {design_ids[0]}")
print(f"  runs in inventory: {len(rows)}")
print(f"  to rasterize:      {len(kept)}")
print(f"  skipped (0 usable frames): {len(skipped)}"
      + (f" -> {', '.join(r['run_id'] for r in skipped[:8])}"
         + (" ..." if len(skipped) > 8 else "") if skipped else ""))
PYEOF

N_RASTER=$(wc -l < "$RASTERIZE_LIST")
if [ "$N_RASTER" -lt 1 ]; then
    echo "ERROR: $RASTERIZE_LIST is empty -- no run has a usable frame." >&2
    exit 1
fi

# ---- Step 2/3: rasterize array --------------------------------------------
echo
echo "=== Step 2/3: rasterize array ($N_RASTER runs) ==="
JOB1=$(submit "$SCRIPTS/04_rasterize_array.slurm" \
        --array=1-${N_RASTER}%64 \
        --export=ALL,RASTERIZE_EXTRA_ARGS="$RASTERIZE_EXTRA_ARGS")
wait_strict "$JOB1" "04_rasterize_array"

N_TENSORS=$(find "$TENSOR_DIR" -maxdepth 1 -name 'run_*.npy' | wc -l)
echo "  tensors on disk: $N_TENSORS / $N_RASTER"
if [ "$N_TENSORS" -lt "$N_RASTER" ]; then
    echo "  NOTE: fewer tensors than list entries. Expected only if some runs"
    echo "        exited 2 (no paired snapshots). Check logs/dl_raster_*.out."
fi

# ---- Step 3/3: normalization stats ----------------------------------------
echo
echo "=== Step 3/3: normalization statistics ==="
if [ ! -f "$SAMPLES" ]; then
    echo "ERROR: $SAMPLES not found -- 05 needs the split column from it." >&2
    exit 1
fi
JOB2=$(submit "$SCRIPTS/05_normalization_stats.slurm")
wait_strict "$JOB2" "05_normalization_stats"

echo
echo "Data preparation complete."
echo "Read $NORM_STATS -- in particular:"
echo "  - n_runs_used vs n_runs_missing_tensor (scales from a handful of runs"
echo "    are not the ones to train with)"
echo "  - empty_channels (their pooled relative-L2 denominator will be zero on"
echo "    the test split; report 'no signal', not a number)"
echo "  - the per-channel scale column, which must be identical for both"
echo "    architectures or the comparison is void"
echo
echo "Then check per-run timings, which the pilot never recorded:"
echo "  cat $DESIGN_DIR/runs/run_*/rasterize_wallclock_seconds.txt | sort -n | tail -5"
