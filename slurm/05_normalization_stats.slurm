#!/bin/bash
# =============================================================================
# 05_normalization_stats.slurm
# =============================================================================
# Computes one scale per channel from the TRAINING runs only and freezes it to
# norm_stats.json. Single job, not an array -- the whole point is a statistic
# pooled across runs, so it cannot be parallelized per run without a reduce
# step that is not worth writing for a few minutes of I/O.
#
# WHY THIS STEP EXISTS AT ALL
# ---------------------------
# Measured channel peaks after rasterization span pro_tumoral at 1573 down to
# macro_m2_weighted at 0.0006 -- a 2.6-million-fold range, 7e12 once squared.
# Trained unnormalized, the loss is ~85% oxygen and ~15% pro_tumoral, and all
# seven agent channels together receive about 0.004% of the gradient. The
# scales are therefore load-bearing, not cosmetic.
#
# They must also be IDENTICAL across the two architectures, or the comparison
# the whole project rests on is void. Freezing them in one file, stamped with
# the design_id, is what makes that auditable rather than assumed.
#
# RESOURCES
# ---------
# The script memory-maps each tensor and reads every frame once: it subsamples
# voxels for the percentile but accumulates sum-of-squares over all of them, so
# the full 40^3 has to be touched. At ~104 MB per run and ~400 training runs
# that is ~42 GB of sequential reads, which is I/O bound and a few minutes on
# /scratch. Memory stays flat because only one frame is resident at a time;
# 8G is generous and matches the other steps.
#
# BEFORE SUBMITTING:
#   Tensors must exist for the training runs. Missing ones are counted and
#   reported as n_runs_missing_tensor rather than failing, but a normalization
#   computed over a handful of runs is not the one to train with -- check that
#   number in the log before moving on.
# =============================================================================

#SBATCH --job-name=dl_05_normstats
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --output=logs/05_normstats_%j.out
#SBATCH --error=logs/05_normstats_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --export=ALL

module purge
module load Miniforge3
source activate /projects/mk182/sl323/conda_envs/cma-es
export MPLBACKEND=Agg

PYTHON_EXE="/projects/mk182/sl323/conda_envs/cma-es/bin/python"

# ---- adjust these for your run -------------------------------------------
SAMPLES="/scratch/sl323/dl_surrogate/samples.csv"
TENSOR_DIR="/scratch/sl323/dl_surrogate/tensors"
OUT_JSON="/scratch/sl323/dl_surrogate/norm_stats.json"
PERCENTILE=99.9                   # robust alternative to max; see the script
SUBSAMPLE_VOXELS=4000             # 6.25% of 64000 per frame per channel
SUBSAMPLE_SEED=0                  # fixed so the scales are reproducible
SCALE_CHOICE=std                  # std | p99.9 | max | rms -- std is the one to use
SPLITS=train                      # training runs ONLY -- do not widen this
# ----------------------------------------------------------------------------

mkdir -p logs

"$PYTHON_EXE" /projects/mk182/sl323/dl_surrogate/scripts/05_normalization_stats.py \
    --samples "$SAMPLES" \
    --tensor-dir "$TENSOR_DIR" \
    --out "$OUT_JSON" \
    --percentile "$PERCENTILE" \
    --subsample-voxels "$SUBSAMPLE_VOXELS" \
    --subsample-seed "$SUBSAMPLE_SEED" \
    --scale-choice "$SCALE_CHOICE" \
    --splits "$SPLITS"
