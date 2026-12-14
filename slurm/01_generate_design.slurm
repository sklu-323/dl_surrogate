#!/bin/bash
# =============================================================================
# 01_generate_design.slurm
# =============================================================================
# Builds the run design (Latin hypercube + replicate set, or the corner pilot).
# Lightweight -- a design table, no simulation.
#
# CHECK BEFORE RUNNING: this env needs PyYAML and SALib on top of
# numpy/pandas/scipy/matplotlib. If `python -c "import yaml, SALib"` fails:
#   pip install pyyaml SALib
# =============================================================================

#SBATCH --job-name=dl_01_design
#SBATCH --account=commons
#SBATCH --partition=scavenge
#SBATCH --output=logs/01_design_%j.out
#SBATCH --error=logs/01_design_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --export=ALL

module purge
module load Miniforge3
source activate /projects/mk182/sl323/conda_envs/cma-es
export MPLBACKEND=Agg

PYTHON_EXE="/projects/mk182/sl323/conda_envs/cma-es/bin/python"

# ---- adjust these for your run -------------------------------------------
PARAMS_YAML="/projects/mk182/sl323/dl_surrogate/config/parameters.yaml"
# MODE="corners"                 # "corners" for the pilot, "lhs" for production
MODE="lhs"
N_SWEEP=500
REPLICATE_POINTS=20
REPLICATES_PER_POINT=3
OUT_DIR="/scratch/sl323/dl_surrogate"
# ----------------------------------------------------------------------------

mkdir -p logs "$OUT_DIR"

"$PYTHON_EXE" /projects/mk182/sl323/dl_surrogate/scripts/01_generate_design.py \
    --params-yaml "$PARAMS_YAML" \
    --mode "$MODE" \
    --out-dir "$OUT_DIR" \
    --n-sweep "$N_SWEEP" \
    --replicate-points "$REPLICATE_POINTS" \
    --replicates-per-point "$REPLICATES_PER_POINT" \

