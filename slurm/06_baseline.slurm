#!/bin/bash
# =============================================================================
# 06_baseline.slurm
# =============================================================================
# The parameter-blind mean field (outline Section 10) and, in the same pass,
# the simulator's per-channel spatial variance that metric 3 needs.
#
# NO GPU, AND LITTLE MEMORY. This step streams: it memory-maps each tensor and
# accumulates, so the resident set is the 207 MB accumulator rather than the
# 42 GB of data. --mem=16G is generous. Training is the step that needs RAM.
#
# --time is a guess: 42 GB of sequential reads from /scratch, plus a float64
# accumulate and a per-frame variance over 64,000 voxels. One hour should be
# ample; tighten from sacct.
# =============================================================================

#SBATCH --job-name=dl_06_baseline
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --output=logs/06_baseline_%j.out
#SBATCH --error=logs/06_baseline_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --export=ALL

module purge
module load Miniforge3
CONDA_ENV="${DL_CONDA_ENV:-/projects/mk182/sl323/conda_envs/nns}"
source activate "$CONDA_ENV"
export MPLBACKEND=Agg
PYTHON_EXE="${CONDA_ENV}/bin/python"

# ---- adjust these for your run -------------------------------------------
SCRIPTS=/projects/mk182/sl323/dl_surrogate/scripts
WORK=/scratch/sl323/dl_surrogate
# ----------------------------------------------------------------------------

mkdir -p logs
set -e
echo "env: $CONDA_ENV"

"$PYTHON_EXE" "$SCRIPTS/06_baseline_mean_field.py" \
    --samples   "$WORK/samples.csv" \
    --tensor-dir "$WORK/tensors" \
    --out-npy   "$WORK/mean_field.npy" \
    --out-json  "$WORK/baseline_stats.json" \
    --splits    train
