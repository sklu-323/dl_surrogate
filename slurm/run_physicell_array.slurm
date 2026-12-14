#!/bin/bash
# =============================================================================
# run_physicell_array.slurm
# =============================================================================
# One PhysiCell simulation per line of design/run_list.txt, as a SLURM job
# array. Same shape as the Morris pipeline's version, with three deliberate
# differences:
#
#   1. --cpus-per-task=1, not 32. The baseline XML sets omp_num_threads=1, so
#      throughput comes from running many simulations side by side rather than
#      threading one. It also makes each run reproducible given its seed --
#      at 32 threads the RNG is consumed in nondeterministic order, which
#      would make the fixed-seed replicate set meaningless.
#
#   2. THIS SCRIPT ALWAYS EXITS 0, even when PhysiCell dies. Simulations are
#      known to crash when cells reach the domain boundary, and for a surrogate
#      every frame written before the crash is still valid training data. A
#      non-zero exit here would mark the array task FAILED and (in the Morris
#      pipeline's logic) abort the whole chain over an expected event. The real
#      exit code is recorded per-run in physicell_exit_code.txt and surfaced in
#      the log; 03_inventory_runs.py is the authority on what data exists.
#
#   3. --time is a guard against hangs, not a budget. Set it to roughly 6x the
#      per-run wall-clock measured in the pilot. Too generous and a hung run
#      burns a node for hours; too tight and good runs get truncated by the
#      scheduler rather than by the model.
#
# BEFORE SUBMITTING:
#   1. Run 01_generate_design.py then 02_make_run_configs.py so run_list.txt
#      and the per-run runs/run_XXXXX/{config,output}/ directories exist.
#   2. Update --array=1-N to match `wc -l < design/run_list.txt`. SLURM can't
#      read the array size from a variable in an #SBATCH header, so it has to
#      be a literal -- or pass --array on the sbatch command line, which is
#      what submit_pipeline.sh does.
#   3. Confirm EXECUTABLE points at a binary built from the PATCHED sources
#      (patched shuffle(), set_save_biofvm_*_as_matlab(true), and the
#      config-archive reorder in main.cpp).
#
# Note on exit codes: a PhysiCell crash exits 0 here on purpose (see note 2),
# but a STALE DESIGN exits 1 -- that one is a pipeline error, not an expected
# simulation death, and should not be hidden.
#
# THROTTLING: "%64" caps concurrently running tasks. These are single-core
# jobs, so a higher cap than the Morris pipeline's %20 is reasonable -- adjust
# to your cluster's etiquette and your queue priority.
# =============================================================================

#SBATCH --job-name=dl_physicell
#SBATCH --account=commons
#SBATCH --partition=long
#SBATCH --output=logs/dl_sim_%A_%a.out
#SBATCH --error=logs/dl_sim_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=3G
#SBATCH --time=06:00:00
# #SBATCH --array=1-589%64          # <-- UPDATE to actual run count CURRENT COMMENTED OUT
#SBATCH --export=ALL

module purge
module load GCCcore/13.2.0

# ---- adjust these for your run -------------------------------------------
EXECUTABLE="/projects/mk182/sl323/hypoxia_macro/repolarization_treatment/cancer_immune_3D"
RUN_LIST="/scratch/sl323/dl_surrogate/run_list.txt"   # run_id output_dir settings_xml
# ----------------------------------------------------------------------------

mkdir -p logs

export OMP_NUM_THREADS=8

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RUN_LIST")
if [ -z "$LINE" ]; then
    echo "No line ${SLURM_ARRAY_TASK_ID} in ${RUN_LIST} -- array size mismatch?" >&2
    exit 1
fi

read -r RUN_ID OUTPUT_DIR CONFIG_PATH EXPECTED_DESIGN_ID <<< "$LINE"
RUN_DIR=$(dirname "$OUTPUT_DIR")

# =============================================================================
# STALE-DESIGN GUARD
# =============================================================================
# run_ids are positional, so two different designs generate run_00000..run_NNNNN
# at the SAME paths. If 02_make_run_configs.py is re-run for a new design while
# jobs from an older one are still queued, those jobs would wake up, read a
# config generated for a different design, and write into the same output
# directory. HPC queue times vary enough that this window is real.
#
# 02 writes its design_id into each run directory and into run_list.txt. If
# they disagree, this job belongs to a design that has been overwritten: refuse
# to run, drop a marker the inventory can count, and exit NON-ZERO. This is the
# one failure that is a pipeline error rather than an expected simulation death,
# so unlike a PhysiCell crash it is not swallowed into exit 0.
# =============================================================================
ON_DISK_DESIGN_ID=""
if [ -f "${RUN_DIR}/design_id.txt" ]; then
    ON_DISK_DESIGN_ID=$(tr -d '[:space:]' < "${RUN_DIR}/design_id.txt")
fi

if [ -z "$EXPECTED_DESIGN_ID" ]; then
    echo "WARNING: run_list.txt has no design_id column -- it was written by an" >&2
    echo "         older 02_make_run_configs.py. Skipping the stale-design guard." >&2
elif [ "$ON_DISK_DESIGN_ID" != "$EXPECTED_DESIGN_ID" ]; then
    echo "STALE DESIGN -- REFUSING TO RUN" >&2
    echo "  run_id:              ${RUN_ID}" >&2
    echo "  run_list design_id:  ${EXPECTED_DESIGN_ID}" >&2
    echo "  on-disk design_id:   ${ON_DISK_DESIGN_ID:-<missing>}" >&2
    echo "  This run directory was regenerated for a different design after this" >&2
    echo "  job was queued. Running would mix two parameter sets in one output" >&2
    echo "  directory. Re-submit against the current run_list.txt." >&2
    echo "STALE_DESIGN expected=${EXPECTED_DESIGN_ID} on_disk=${ON_DISK_DESIGN_ID}" \
        > "${RUN_DIR}/STALE_DESIGN"
    exit 1
fi

echo "Task ${SLURM_ARRAY_TASK_ID}: ${RUN_ID}"
echo "  output dir:  ${OUTPUT_DIR}"
echo "  config path: ${CONFIG_PATH}"
echo "  design_id:   ${EXPECTED_DESIGN_ID}"
echo "  started:     $(date -Is)"

START=$(date +%s)
"$EXECUTABLE" "$OUTPUT_DIR" "$CONFIG_PATH"
RC=$?
END=$(date +%s)
ELAPSED=$((END - START))

echo "$RC" > "${RUN_DIR}/physicell_exit_code.txt"
echo "$ELAPSED" > "${RUN_DIR}/physicell_wallclock_seconds.txt"

echo "  finished:    $(date -Is)"
echo "  wall-clock:  ${ELAPSED}s"
if [ "$RC" -ne 0 ]; then
    echo "  PHYSICELL EXITED NON-ZERO (rc=${RC}) -- partial output is retained on"
    echo "  purpose; 03_inventory_runs.py will record how far this run got."
else
    echo "  exit code:   0"
fi

# Always succeed: see note 2 in the header.
exit 0
