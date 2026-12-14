#!/bin/bash
# =============================================================================
# 09_poster_figures.slurm
# =============================================================================
# Regenerates the plotted poster figures from whatever the pipeline has written
# so far. Not part of the training chain -- run it whenever the inputs change.
#
#   sbatch 09_poster_figures.slurm
#
# WHICH FIGURES, AND WHAT EACH NEEDS
# ----------------------------------
#   fig_design.png    run_inventory.csv  +  parameters.yaml
#   fig_results.png   A  samples.csv + run_inventory.csv
#                     B  norm_stats.json
#                     C  04_rasterize.py, measured at run time
#                     D  results/*_metrics.json, else checkpoints/*_log.json
#
# A figure whose inputs are missing is skipped with a printed reason rather
# than failing, so this is safe to run before training finishes. Panel D states
# on the figure itself whether it came from the test set or from training logs,
# so the poster cannot imply a test number that does not exist yet.
#
# NO GPU AND NO PYTORCH. This is matplotlib, pandas and numpy, plus scipy by way
# of importing 04_rasterize.py. The cma-es env has all of them, so it is the
# default here rather than the training env.
#
# PhysiCell renders are NOT produced here. Those panels are exported from
# PhysiCell directly and dropped into the two marked slots on the poster.
#
# --mem and --time are generous for what this does: the heaviest step is a
# 40^3 convolution and reading two CSVs.
# =============================================================================

#SBATCH --job-name=poster_figs
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --output=logs/09_poster_figures_%j.out
#SBATCH --error=logs/09_poster_figures_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --export=ALL

module purge
module load Miniforge3
CONDA_ENV="${DL_CONDA_ENV:-/projects/mk182/sl323/conda_envs/cma-es}"
source activate "$CONDA_ENV"
export MPLBACKEND=Agg
PYTHON_EXE="${CONDA_ENV}/bin/python"

# ---- adjust these for your run -------------------------------------------
CODE=/projects/mk182/sl323/dl_surrogate
SCRIPTS="$CODE/scripts"
WORK=/scratch/sl323/dl_surrogate
OUT="$WORK/poster_figures"
PARAMS="$CODE/config/parameters.yaml"
# ----------------------------------------------------------------------------

mkdir -p logs "$OUT"
set -e
echo "env:   $CONDA_ENV"
echo "work:  $WORK"
echo "out:   $OUT"
echo

"$PYTHON_EXE" "$SCRIPTS/make_poster_figures.py" \
    --work       "$WORK" \
    --scripts    "$SCRIPTS" \
    --parameters "$PARAMS" \
    --out-dir    "$OUT"

echo
echo "Copy them down with:"
echo "  scp '<netid>@nots.rice.edu:${OUT}/*.png' ."
echo "then re-run  node build_poster.js  to rebuild the poster."
