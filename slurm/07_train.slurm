#!/bin/bash
# =============================================================================
# 07_train.slurm
# =============================================================================
# Trains ONE architecture. Submitted twice by submit_training.sh, selected with
#   sbatch --export=ALL,ARCH=direct          07_train.slurm
#   sbatch --export=ALL,ARCH=autoregressive  07_train.slurm
#
# =============================================================================
# >>> CONFIGURE BEFORE FIRST USE: THE GPU REQUEST IS A GUESS <<<
# =============================================================================
# I do not know this cluster's GPU partitions, so --partition and --gres below
# are placeholders and are the most likely reason a first submission fails.
# Find the real values on a login node:
#
#   sinfo -o "%20P %10G %8D %10m %10c %12l" | grep -i gpu
#   scontrol show partition <name> | grep -i -E 'MaxTime|TRES'
#
# Then set GPU_PARTITION and GPU_GRES below. A 16 GB card is enough for either
# model (outline Section 9.3): the direct model at batch 8 needs roughly 2.9 GB
# of activations, and the autoregressive model at batch 4 with k=3 unrolling
# roughly 4.3 GB, both measured at 144.5 MB of activations per sample.
#
# =============================================================================
# >>> AND --time IS THE OTHER GUESS, WITH ARITHMETIC BEHIND IT <<<
# =============================================================================
# Per-step cost was never measured on a real GPU, only the activation
# footprint. Taking 0.15 s per direct step as a plausible figure:
#
#   direct          400 runs x 80 frames   = 32,000 samples
#                   batch 8                = 4,000 steps/epoch
#                   x 0.15 s               = 10 min/epoch -> 40 epochs ~ 7 h
#
#   autoregressive  400 runs x 78 windows  = 31,200 windows
#                   batch 4                = 7,800 steps/epoch
#                   x ~0.45 s (3 forwards
#                   and backwards)         = 58 min/epoch -> 40 epochs ~ 39 h
#
# 39 h will exceed most partition limits, so the autoregressive job caps steps
# per epoch with --train-batches instead of running the full set. 2,000 batches
# is a quarter of an epoch, which makes epochs uniform and checkpoints frequent;
# the model still sees every window, just over more epochs. CHECK THIS AGAINST
# A REAL per-step time from the first log before committing to a long run --
# the first epoch's reported minutes tell you immediately.
#
# --max-hours stops cleanly inside the SLURM limit, so a timeout cannot throw
# away a checkpoint. It is set below --time with headroom for the RAM load.
# =============================================================================

#SBATCH --job-name=dl_07_train
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --gres=gpu:lovelace:1
#SBATCH --output=logs/07_train_%j.out
#SBATCH --error=logs/07_train_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --export=ALL

# Every #SBATCH line must sit ABOVE the first shell command. sbatch stops
# reading directives at the first non-comment line, so a --partition or --gres
# placed further down is silently ignored and the job lands on the default
# partition with no GPU. Override from the command line instead, which takes
# precedence over the file:
#   sbatch --partition=<real> --gres=<real> --export=ALL,ARCH=direct 07_train.slurm
# submit_training.sh does exactly that.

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
ARCH="${ARCH:?set ARCH=direct or ARCH=autoregressive via --export}"
EPOCHS="${EPOCHS:-40}"
MAX_HOURS="${MAX_HOURS:-22}"
SEED="${SEED:-0}"
K="${K:-3}"
# cap steps per epoch for the autoregressive model only; see the block above
if [ "$ARCH" = "autoregressive" ]; then
    TRAIN_BATCHES="${TRAIN_BATCHES:-2000}"
else
    TRAIN_BATCHES="${TRAIN_BATCHES:-0}"
fi
# ----------------------------------------------------------------------------

mkdir -p logs "$CKPT_DIR"
set -e

echo "env:   $CONDA_ENV"
echo "arch:  $ARCH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || \
    echo "WARNING: nvidia-smi failed -- this job may have no GPU. Check --gres."
echo

EXTRA=""
[ "$TRAIN_BATCHES" != "0" ] && EXTRA="--train-batches $TRAIN_BATCHES"

"$PYTHON_EXE" "$SCRIPTS/07_train.py" \
    --arch        "$ARCH" \
    --samples     "$WORK/samples.csv" \
    --tensor-dir  "$WORK/tensors" \
    --problem     "$WORK/problem.json" \
    --norm-stats  "$WORK/norm_stats.json" \
    --out-dir     "$CKPT_DIR" \
    --k           "$K" \
    --epochs      "$EPOCHS" \
    --seed        "$SEED" \
    --max-hours   "$MAX_HOURS" \
    $EXTRA
