#!/bin/bash
# =============================================================================
# submit_pipeline.sh
# =============================================================================
# Submits the sweep as a chain of SLURM jobs:
#   01_generate_design -> 02_make_run_configs -> run_physicell_array
#     -> 03_inventory_runs
#
# Run directly on a login node (this is NOT itself an sbatch script):
#   bash /projects/mk182/sl323/dl_surrogate/slurm/submit_pipeline.sh
#
# It blocks between steps (polling squeue/sacct) rather than using SLURM
# --dependency chains, because the array size for step 3 is only known once
# step 2 has written run_list.txt. The script itself just polls, so it is fine
# on a login node -- keep the session alive with tmux/screen.
#
# DIFFERENCE FROM THE MORRIS PIPELINE'S VERSION
# ---------------------------------------------
# Step 3 (the simulation array) does NOT abort the chain when tasks fail.
# Simulations are expected to die when cells reach the domain boundary, and
# partial output is still valid training data. The step reports the failure
# count and continues; 03_inventory_runs.py is the authority on what data
# exists. Steps 1, 2 and 4 DO abort on failure, because a broken design or a
# broken config generation invalidates everything downstream.
#
# The abort checks are best-effort sacct parses (output varies by SLURM
# version) -- treat them as sanity checks, not guarantees. logs/ is the
# authoritative record.
# =============================================================================
set -e

WORK_DIR=/scratch/sl323/dl_surrogate
SCRIPTS=/projects/mk182/sl323/dl_surrogate/slurm
DESIGN_DIR=/scratch/sl323/dl_surrogate

if [ ! -d "$WORK_DIR" ]; then
    echo "ERROR: WORK_DIR does not exist: $WORK_DIR" >&2
    exit 1
fi
cd "$WORK_DIR"

# Must exist BEFORE sbatch: SLURM opens the --output file when the job starts,
# and fails the job if its directory is missing. The `mkdir -p logs` inside the
# individual step scripts runs on the compute node after that point, so it
# cannot create its own log directory in time.
mkdir -p logs

echo "working directory: $PWD"
echo "job logs:          $PWD/logs"
echo

submit() {
    local script=$1
    shift
    sbatch --parsable "$@" "$script"
}

poll_until_done() {
    local jobid=$1
    local label=$2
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
    # abort the chain if any task failed
    local jobid=$1 label=$2
    poll_until_done "$jobid" "$label"
    local bad
    bad=$(bad_task_count "$jobid")
    if [ "$bad" -gt 0 ]; then
        echo "ERROR: $label (job $jobid) had $bad non-successful task(s)." >&2
        sacct -j "$jobid" --format=JobID,State,ExitCode --noheader >&2 || true
        echo "Check logs/ before trusting downstream steps. Aborting." >&2
        exit 1
    fi
    echo "$label (job $jobid) finished cleanly."
}

wait_tolerant() {
    # report failures but keep going -- see header
    local jobid=$1 label=$2
    poll_until_done "$jobid" "$label"
    local bad
    bad=$(bad_task_count "$jobid")
    if [ "$bad" -gt 0 ]; then
        echo "NOTE: $label (job $jobid) had $bad task(s) reported non-successful by"
        echo "      sacct. This is expected for the simulation array -- boundary"
        echo "      crashes and timeouts leave usable partial output. Continuing."
    else
        echo "$label (job $jobid) finished with no scheduler-level failures."
    fi
}

echo "=== Step 1/4: generate design ==="
JOB1=$(submit "$SCRIPTS/01_generate_design.slurm")
wait_strict "$JOB1" "01_generate_design"

echo "=== Step 2/4: build per-run configs ==="
JOB2=$(submit "$SCRIPTS/02_make_run_configs.slurm")
wait_strict "$JOB2" "02_make_run_configs"

RUN_LIST="$DESIGN_DIR/run_list.txt"
if [ ! -f "$RUN_LIST" ]; then
    echo "ERROR: $RUN_LIST not found after step 2." >&2
    exit 1
fi
N_RUNS=$(wc -l < "$RUN_LIST")
if [ "$N_RUNS" -lt 1 ]; then
    echo "ERROR: $RUN_LIST is empty -- nothing to submit." >&2
    exit 1
fi
echo "Detected $N_RUNS runs."

echo "=== Step 3/4: PhysiCell simulation array ($N_RUNS runs) ==="
JOB3=$(submit "$SCRIPTS/run_physicell_array.slurm" --array=1-${N_RUNS}%64)
wait_tolerant "$JOB3" "run_physicell_array"

echo "=== Step 4/4: inventory ==="
JOB4=$(submit "$SCRIPTS/03_inventory_runs.slurm")
wait_strict "$JOB4" "03_inventory_runs"

echo
echo "Sweep complete. Read $DESIGN_DIR/run_inventory.csv -- in particular:"
echo "  - the status breakdown (complete / truncated / empty)"
echo "  - total usable frames"
echo "  - the microenvironment_missing warning, if any"
echo "  - the boundary-proximity list"
