#!/bin/bash
# =============================================================================
# 02_make_run_configs.slurm
# =============================================================================
# Copies the baseline config/ directory and writes a per-run settings XML for
# every sampled run. Mostly file I/O (one shutil.copytree per run) -- scale
# --time up if the baseline config directory is large or there are many runs.
# =============================================================================

#SBATCH --job-name=dl_02_configs
#SBATCH --account=commons
#SBATCH --partition=scavenge
#SBATCH --output=logs/02_configs_%j.out
#SBATCH --error=logs/02_configs_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --export=ALL

module purge
module load Miniforge3
source activate /projects/mk182/sl323/conda_envs/cma-es

PYTHON_EXE="/projects/mk182/sl323/conda_envs/cma-es/bin/python"

# ---- adjust these for your run -------------------------------------------
SAMPLES="/scratch/sl323/dl_surrogate/samples.csv"
BASELINE_CONFIG_DIR="/projects/mk182/sl323/dl_surrogate/config"
BASELINE_SETTINGS_FILE="PhysiCell_settings.xml"
RUNS_ROOT="/scratch/sl323/dl_surrogate/runs"
# ----------------------------------------------------------------------------

mkdir -p logs

"$PYTHON_EXE" /projects/mk182/sl323/dl_surrogate/scripts/02_make_run_configs.py \
    --samples "$SAMPLES" \
    --baseline-config-dir "$BASELINE_CONFIG_DIR" \
    --baseline-settings-file "$BASELINE_SETTINGS_FILE" \
    --runs-root "$RUNS_ROOT"
