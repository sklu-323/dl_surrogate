#!/bin/bash
# =============================================================================
# 04_rasterize_array.slurm
# =============================================================================
# One rasterization per line of rasterize_list.txt, as a SLURM job array. Turns
# a run's .mat snapshots into a single (T, 10, 40, 40, 40) float16 .npy plus a
# JSON audit record. This is the boundary between the simulation pipeline and
# the deep learning pipeline; nothing downstream touches .mat.
#
# Shaped like run_physicell_array.slurm, with three differences:
#
#   1. EXIT CODES ARE TRIAGED, not blanket-swallowed. run_physicell_array
#      always exits 0 because a boundary crash is an expected simulation death.
#      Here the two cases are different and must not be conflated:
#
#         rc 2  "no paired snapshots" -- an expected consequence of a run that
#               died before writing anything. Swallowed to exit 0, because
#               05_normalization_stats.py already counts missing tensors.
#         rc 3  non-finite values after the float16 cast -- data corruption.
#         other python traceback, including the x-fastest mesh-ordering
#               assertion in 04_rasterize.py. A silent transpose there would
#               corrupt every substrate field invisibly.
#
#      2 becomes exit 0. Everything else propagates, so the chain stops.
#
#   2. --cpus-per-task=2. The work is numpy on 40^3 arrays plus scipy.io.loadmat
#      on up to ~135 MB cells.mat files. It is I/O bound rather than compute
#      bound, so more cores buy little; 2 lets numpy thread the separable blur
#      without competing with itself.
#
#   3. --time is a guess. 0.07 s/frame was measured on an 18,419-cell snapshot,
#      so ~6 s for 81 frames. But cell count varies 33x across the sweep
#      (3,439 to 114,471 in the Nov 27 corners), and both the deposit cost and
#      the .mat file size scale with it. One hour is generous for the worst
#      corner; tighten it once the first array reports real numbers in
#      rasterize_wallclock_seconds.txt.
#
# BEFORE SUBMITTING:
#   1. Run 03_inventory_runs.py so run_inventory.csv exists. submit_rasterize.sh
#      builds rasterize_list.txt from it and skips runs with zero usable frames.
#   2. Update --array=1-N to match `wc -l < rasterize_list.txt`, or pass
#      --array on the sbatch command line, which is what submit_rasterize.sh
#      does.
# =============================================================================

#SBATCH --job-name=dl_04_rasterize
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --output=logs/dl_raster_%A_%a.out
#SBATCH --error=logs/dl_raster_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=1-589%64          # <-- UPDATE to actual line count
#SBATCH --export=ALL

module purge
module load Miniforge3
source activate /projects/mk182/sl323/conda_envs/cma-es
export MPLBACKEND=Agg

PYTHON_EXE="/projects/mk182/sl323/conda_envs/cma-es/bin/python"

# ---- adjust these for your run -------------------------------------------
RASTERIZE_LIST="/scratch/sl323/dl_surrogate/rasterize_list.txt"  # run_id run_dir design_id
TENSOR_DIR="/scratch/sl323/dl_surrogate/tensors"
SCRIPT="/projects/mk182/sl323/dl_surrogate/scripts/04_rasterize.py"
GRID=40                           # baseline XML voxels per side
DX=20.0                           # baseline XML <dx>
SIGMA_VOXELS=1.5                  # fixed design choice, NOT swept
DTYPE=float16
EXTRA_ARGS="${RASTERIZE_EXTRA_ARGS:-}"   # e.g. --overwrite, passed through
# ----------------------------------------------------------------------------

mkdir -p logs "$TENSOR_DIR"

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RASTERIZE_LIST")
if [ -z "$LINE" ]; then
    echo "No line ${SLURM_ARRAY_TASK_ID} in ${RASTERIZE_LIST} -- array size mismatch?" >&2
    exit 1
fi

read -r RUN_ID RUN_DIR EXPECTED_DESIGN_ID <<< "$LINE"

# =============================================================================
# STALE-DESIGN GUARD -- same reasoning as run_physicell_array.slurm
# =============================================================================
# run_ids are positional, so a regenerated design reuses the same paths. A
# rasterize array queued against one design must not read run directories that
# have since been rewritten for another, or the tensors would silently mix two
# parameter sets. Non-zero exit: this is a pipeline error, not an expected
# simulation death.
# =============================================================================
ON_DISK_DESIGN_ID=""
if [ -f "${RUN_DIR}/design_id.txt" ]; then
    ON_DISK_DESIGN_ID=$(tr -d '[:space:]' < "${RUN_DIR}/design_id.txt")
fi

if [ -z "$EXPECTED_DESIGN_ID" ]; then
    echo "WARNING: rasterize_list.txt has no design_id column -- skipping the" >&2
    echo "         stale-design guard." >&2
elif [ "$ON_DISK_DESIGN_ID" != "$EXPECTED_DESIGN_ID" ]; then
    echo "STALE DESIGN -- REFUSING TO RASTERIZE" >&2
    echo "  run_id:             ${RUN_ID}" >&2
    echo "  list design_id:     ${EXPECTED_DESIGN_ID}" >&2
    echo "  on-disk design_id:  ${ON_DISK_DESIGN_ID:-<missing>}" >&2
    exit 1
fi

echo "Task ${SLURM_ARRAY_TASK_ID}: ${RUN_ID}"
echo "  run dir:    ${RUN_DIR}"
echo "  tensor dir: ${TENSOR_DIR}"
echo "  design_id:  ${EXPECTED_DESIGN_ID}"
echo "  started:    $(date -Is)"

START=$(date +%s)
set +e
"$PYTHON_EXE" "$SCRIPT" \
    --run-dir "$RUN_DIR" \
    --out-dir "$TENSOR_DIR" \
    --grid "$GRID" \
    --dx "$DX" \
    --sigma-voxels "$SIGMA_VOXELS" \
    --dtype "$DTYPE" \
    $EXTRA_ARGS
RC=$?
set -e
END=$(date +%s)
ELAPSED=$((END - START))

echo "$ELAPSED" > "${RUN_DIR}/rasterize_wallclock_seconds.txt"
echo "$RC" > "${RUN_DIR}/rasterize_exit_code.txt"

echo "  finished:   $(date -Is)"
echo "  wall-clock: ${ELAPSED}s"
echo "  exit code:  ${RC}"

# ---- exit-code triage: see note 1 in the header ---------------------------
if [ "$RC" -eq 0 ]; then
    exit 0
elif [ "$RC" -eq 2 ]; then
    echo "  NO PAIRED SNAPSHOTS -- this run wrote nothing usable. Expected for a"
    echo "  run that died early. Reporting success so the array does not abort;"
    echo "  05_normalization_stats.py counts it under n_runs_missing_tensor."
    exit 0
else
    echo "  RASTERIZATION FAILED (rc=${RC}) -- this is a pipeline error, not an" >&2
    echo "  expected simulation death. Likely causes: the x-fastest mesh-ordering" >&2
    echo "  assertion failed, cells.mat has fewer than 158 rows, or non-finite" >&2
    echo "  values survived the float16 cast. Do NOT train on a partial tensor" >&2
    echo "  set until this is understood." >&2
    exit "$RC"
fi
