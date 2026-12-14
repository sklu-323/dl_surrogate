#!/bin/bash
# =============================================================================
# 08_evaluate.slurm
# =============================================================================
# Scores ONE checkpoint plus the parameter-blind baseline. Submitted twice by
# submit_training.sh:
#   sbatch --export=ALL,ARCH=direct 08_evaluate.slurm
#
# GPU REQUEST IS THE SAME GUESS AS 07_train.slurm -- see that file's CONFIGURE
# block. Evaluation is inference only, so it needs far less GPU memory, but it
# does need a GPU to be worth timing: metric 6 reports surrogate seconds per
# run, and a CPU figure would understate the speedup by a large factor.
#
# RUNS ONCE WITH --oracle FIRST. The oracle pass substitutes ground truth for
# the model's predictions, so relative L2 and d_surrogate/d_ABM must both come
# back as exactly 0. If they do not, the harness is misaligning predictions
# with targets and every number from the real pass is meaningless. It costs one
# pass over the test split and is the only check that catches an off-by-one in
# the snapshot alignment, which would otherwise produce plausible numbers.
#
# --mem=24G: the test split is 50 runs plus 80 replicate runs, about 13.5 GB as
# float16, plus the 207 MB mean field. --time=02:00:00 is a guess.
# =============================================================================

#SBATCH --job-name=dl_08_eval
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --gres=gpu:1
#SBATCH --output=logs/08_eval_%j.out
#SBATCH --error=logs/08_eval_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --export=ALL

module purge

# =============================================================================
# THE CLUSTER'S OWN CUDA BUILD OF PYTORCH, LOADED AS A MODULE
# =============================================================================
# This is the supported path on this system, and it REPLACES a conda env rather
# than supplementing one: the module puts its own Python and site-packages on
# PATH, so activating a conda env on top would shadow it and silently restore a
# CPU-only torch -- the exact failure that burned 22 GPU-hours.
#
# SciPy-bundle supplies numpy and pandas, which dataset.py needs and the
# PyTorch module does not carry on its own.
#
# The version strings below come from the example the HPC group publishes.
# Confirm them on this cluster with:
#     ml spider PyTorch
#     ml spider SciPy-bundle
# and override without editing this file:
#     sbatch --export=ALL,TORCH_MODULES="foss/2024a PyTorch/... SciPy-bundle/..." ...
#
# Setting DL_CONDA_ENV instead falls back to a conda env, for the case where a
# package the modules lack is needed.
# =============================================================================
if [ -n "${DL_CONDA_ENV:-}" ]; then
    module load Miniforge3
    source activate "$DL_CONDA_ENV"
    PYTHON_EXE="${DL_CONDA_ENV}/bin/python"
else
    # unquoted on purpose: this is a list of module names, not one name
    module load ${TORCH_MODULES:-foss/2024a PyTorch/2.9.1-CUDA-12.6.0 torchvision/0.21.0-CUDA-12.6.0}
    PYTHON_EXE=python
fi
export MPLBACKEND=Agg

# Ten seconds here beats discovering a missing package after the 42 GB load.
"$PYTHON_EXE" - <<'PYCHECK' || exit 1
import sys
missing = []
for m in ("torch", "numpy", "pandas"):
    try:
        __import__(m)
    except ImportError:
        missing.append(m)
if missing:
    sys.exit("MISSING: " + ", ".join(missing) +
             "\n  find what provides them:  ml spider SciPy-bundle"
             "\n  then set TORCH_MODULES, or edit the module load line here")
import torch
print(f"torch {torch.__version__}   built for CUDA {torch.version.cuda}   "
      f"cuda available {torch.cuda.is_available()}")
PYCHECK

# ---- adjust these for your run -------------------------------------------
SCRIPTS=/projects/mk182/sl323/dl_surrogate/scripts
WORK=/scratch/sl323/dl_surrogate
CKPT_DIR="$WORK/checkpoints"
RESULTS="$WORK/results"
ARCH="${ARCH:?set ARCH=direct or ARCH=autoregressive via --export}"
CKPT="${CKPT:-$CKPT_DIR/${ARCH}_best.pt}"
PHYSICELL_RUNS="${PHYSICELL_RUNS:-$WORK/runs}"
# ----------------------------------------------------------------------------

mkdir -p logs "$RESULTS"
set -e
[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT" >&2; exit 1; }
echo "env: $CONDA_ENV"
echo "ckpt: $CKPT"
nvidia-smi --query-gpu=name --format=csv,noheader || echo "WARNING: no GPU visible"
echo

COMMON=(--samples "$WORK/samples.csv"
        --tensor-dir "$WORK/tensors"
        --problem "$WORK/problem.json"
        --norm-stats "$WORK/norm_stats.json"
        --baseline-npy "$WORK/mean_field.npy"
        --baseline-json "$WORK/baseline_stats.json")

echo "=== 1/2 oracle pass: validates the scoring harness ==="
"$PYTHON_EXE" "$SCRIPTS/08_evaluate.py" \
    --checkpoint "$CKPT" "${COMMON[@]}" \
    --out "$RESULTS/${ARCH}_oracle.json" --oracle

echo
echo "=== 2/2 real pass ==="
"$PYTHON_EXE" "$SCRIPTS/08_evaluate.py" \
    --checkpoint "$CKPT" "${COMMON[@]}" \
    --physicell-runs-dir "$PHYSICELL_RUNS" \
    --out "$RESULTS/${ARCH}_metrics.json"
