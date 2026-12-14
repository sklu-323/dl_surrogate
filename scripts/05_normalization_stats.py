#!/usr/bin/env python3
"""
05_normalization_stats.py
-------------------------
Computes ONE scale per channel from the TRAINING runs only and freezes it to
norm_stats.json. Every model, loss and metric downstream reads that file.

WHY THIS IS A SEPARATE, FROZEN ARTIFACT
=======================================
Measured channel peaks per voxel on run_00005 after rasterization:

    pro_tumoral        1573.0        cancer_live          4.0039
    oxygen              160.0        macro_m1_weighted    0.1854
    ecm                   1.0        cancer_apoptotic     0.0463
                                     macro_m0             0.0264
                                     macro_m2_weighted    0.0006

That is a 2.6-million-fold spread, 7e12 once squared. An unnormalized MSE
would be essentially 100% pro-tumoral. So the scales are not cosmetic, and
because they rescale the loss they must be identical across the two
architectures or the comparison is void. Freezing them in a file, stamped
with the design_id, is what makes that auditable.

TRAINING RUNS ONLY
==================
Statistics computed over val or test runs leak those runs' distribution into
training. The split is already fixed at the run level in samples.csv, so this
script filters on it and refuses to run if the split column is missing.

GLOBAL PER CHANNEL, NOT PER SAMPLE
==================================
Dividing each run's macro_m0 channel by its own maximum would erase the fact
that one run holds 21,775 M0 cells and another holds 5. That difference IS the
parameter dependence the surrogate exists to predict. One scale per channel,
shared by every run, keeps channels comparable in the loss without flattening
the variation across the sweep.

WHICH STATISTIC: STANDARD DEVIATION
===================================
Four are computed and written; `scale_choice` selects which one the loaders
use, and the default is std.

    std     sqrt(E[x^2] - E[x]^2) over all voxels. THE ONE TO USE.
    p99.9   from a fixed random voxel subsample
    max     exact, but one outlier run sets the scale for all 580
    rms     sqrt(mean(x^2)) over all voxels

std asks how much a channel VARIES, which is exactly what there is to predict.
The others ask how LARGE it gets, which is a different question and a worse
one: a channel that always sits near its peak barely varies and is easy, but
p99.9 hands it the same weight as a channel that swings wildly.

std also makes the ten channels comparable without ever comparing their units.
Dividing by std turns every residual into "how many standard deviations off",
so cells per voxel and substrate concentrations land on a common footing with
no constant to choose and no per-unit special case. Asking instead what a
"1-unit error" costs across channels in different units is not a meaningful
comparison, which is why no such rule appears here.

One consequence to be aware of rather than surprised by: these fields are
mostly empty voxels, so a channel that is rarely nonzero has a smaller std and
therefore more weight. For a design where the macrophage channels are orders of
magnitude less abundant than cancer_live, that is usually the wanted direction,
but it is a real effect and the printed std column is there to make it visible.

CHANNELS THAT DO NOT VARY
=========================
A channel that is constant across every training run -- zero everywhere being
the usual case -- has std 0, and no scale is identifiable from the training
data. It gets scale 1.0, is listed under `empty_channels`, and is reported
loudly. This is not an error and not a problem: there is nothing to predict, a
model that reproduces the constant is correct, and the loss contribution goes
to zero whatever scale was picked.

WHAT THIS CANNOT FIX
====================
If a channel is constant in training but VARIES in validation or test, no
choice of statistic here helps, because computing a scale needs training data
and there is none. That is a property of the split, not of the normalization.
Either the behaviour occurs in the design and the split failed to put any of
it in training, or it genuinely does not occur in the sampled regime. Diagnose
which; do not paper over it with a scale.

Such a channel also has a zero pooled relative-L2 denominator on the test
split, where the honest report is "no signal" rather than a number. 08_evaluate
reports it instead as invented cell counts: how many cells the model produced
where the truth was zero.

Example:
    python 05_normalization_stats.py \
        --samples ../design/samples.csv \
        --tensor-dir /scratch/sl323/dl_surrogate/tensors \
        --out ../design/norm_stats.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

CHANNELS = [
    "cancer_live", "cancer_apoptotic", "cancer_necrotic",
    "macro_m0", "macro_m1_weighted", "macro_m2_weighted", "macro_tam_weighted",
    "oxygen", "pro_tumoral", "ecm",
]
N_CHANNELS = len(CHANNELS)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="../design/samples.csv")
    ap.add_argument("--tensor-dir", required=True)
    ap.add_argument("--out", default="../design/norm_stats.json")
    ap.add_argument("--percentile", type=float, default=99.9)
    ap.add_argument("--subsample-voxels", type=int, default=4000,
                    help="Voxels sampled per frame per channel for the percentile. "
                         "4000 of 64000 is 6.25%%; over 400 runs x 81 frames that "
                         "is ~1.3e8 values per channel, ample for a p99.9.")
    ap.add_argument("--subsample-seed", type=int, default=0)
    ap.add_argument("--scale-choice", default="std",
                    choices=["std", "p99.9", "max", "rms"],
                    help="std is the default and the one to use. It asks how much "
                         "a channel VARIES, which is what there is to predict, and "
                         "it is unit-free so cells/voxel and concentrations land on "
                         "a common footing. p99.9 asks how LARGE a channel gets, "
                         "which overweights channels that barely vary.")
    ap.add_argument("--splits", default="train",
                    help="Comma-separated splits to include. Leave as 'train'.")
    args = ap.parse_args()

    df = pd.read_csv(args.samples)
    if "split" not in df.columns:
        print("ERROR samples.csv has no 'split' column; regenerate the design",
              file=sys.stderr)
        return 2

    wanted = {s.strip() for s in args.splits.split(",") if s.strip()}
    sel = df[df["split"].isin(wanted)]
    if sel.empty:
        print(f"ERROR no runs with split in {wanted}", file=sys.stderr)
        return 2

    design_ids = sorted(set(df["design_id"])) if "design_id" in df.columns else []
    if len(design_ids) > 1:
        print(f"ERROR samples.csv mixes design_ids {design_ids}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.subsample_seed)
    samples = [[] for _ in range(N_CHANNELS)]        # subsampled -> percentile
    run_max = np.zeros(N_CHANNELS)                   # exact, all voxels
    sumsq = np.zeros(N_CHANNELS, dtype=np.float64)   # exact, all voxels -> rms, std
    total = np.zeros(N_CHANNELS, dtype=np.float64)   # exact, all voxels -> mean
    count = np.zeros(N_CHANNELS, dtype=np.float64)
    n_used = n_missing = n_frames = 0

    for run_id in sel["run_id"]:
        path = os.path.join(args.tensor_dir, f"{run_id}.npy")
        if not os.path.exists(path):
            n_missing += 1
            continue
        arr = np.load(path, mmap_mode="r")   # mmap: one frame resident at a time
        if arr.shape[1] != N_CHANNELS:
            print(f"ERROR {run_id}: {arr.shape[1]} channels, expected {N_CHANNELS}",
                  file=sys.stderr)
            return 3
        T = arr.shape[0]
        for f in range(T):
            frame = np.asarray(arr[f], dtype=np.float32).reshape(N_CHANNELS, -1)
            # one voxel subsample per frame, reused for every channel
            idx = rng.choice(frame.shape[1], size=min(args.subsample_voxels,
                                                      frame.shape[1]), replace=False)
            for c in range(N_CHANNELS):
                row = frame[c]
                samples[c].append(row[idx])   # percentile uses the subsample
                m = float(row.max())          # max and rms use every voxel
                if m > run_max[c]:
                    run_max[c] = m
                sumsq[c] += float(np.dot(row, row))
                total[c] += float(row.sum())
                count[c] += row.size
        n_used += 1
        n_frames += T
        if n_used % 25 == 0:
            print(f"  {n_used} runs, {n_frames} frames")

    if n_used == 0:
        print("ERROR no tensors found", file=sys.stderr)
        return 2

    # one scale per channel, pooled across every training run
    stats, empty = {}, []
    for c, ch in enumerate(CHANNELS):
        pooled = np.concatenate(samples[c]) if samples[c] else np.zeros(1, np.float32)
        p = float(np.percentile(pooled, args.percentile))
        n = max(count[c], 1.0)
        rms = float(np.sqrt(sumsq[c] / n))
        mean = float(total[c] / n)
        # E[x^2] - E[x]^2 can go slightly negative on rounding alone; these
        # fields are sparse so the two terms are far apart and it should not,
        # but clamp rather than hand a negative number to sqrt
        var = sumsq[c] / n - mean * mean
        if var < -1e-6 * max(rms * rms, 1.0):
            print(f"WARNING {ch}: variance came out {var:.3e}, which means the "
                  f"sum-of-squares accumulation lost precision", file=sys.stderr)
        std = float(np.sqrt(max(var, 0.0)))
        mx = float(run_max[c])
        chosen = {"std": std, "p99.9": p, "max": mx, "rms": rms}[args.scale_choice]
        if chosen <= 0.0:
            # fall back through the other statistics before giving up
            for alt in (std, p, rms, mx):
                if alt > 0.0:
                    chosen = alt
                    break
        if chosen <= 0.0:
            # the channel does not vary anywhere in training, so there is
            # nothing to predict and no scale is identifiable. 1.0 keeps the
            # division well defined; the model learns to reproduce the constant
            # and the loss contribution goes to zero either way.
            chosen = 1.0
            empty.append(ch)
        stats[ch] = {
            "scale": chosen,
            "percentile": p, "max": mx, "rms": rms, "std": std, "mean": mean,
            "frac_nonzero": float((pooled > 0).mean()),
            "mean_subsample": float(pooled.mean()),
        }

    out = {
        "design_id": design_ids[0] if design_ids else None,
        "channels": CHANNELS,
        "splits_used": sorted(wanted),
        "n_runs_used": n_used,
        "n_runs_missing_tensor": n_missing,
        "n_frames": n_frames,
        "percentile": args.percentile,
        "subsample_voxels_per_frame": args.subsample_voxels,
        "subsample_seed": args.subsample_seed,
        "scale_choice": args.scale_choice,
        "empty_channels": empty,
        "stats": stats,
        "usage": "normalized = raw / stats[channel]['scale']; invert by multiplying",
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n{n_used} runs / {n_frames} frames"
          + (f"  ({n_missing} runs had no tensor)" if n_missing else ""))
    print(f"\n{'channel':<20}{'scale':>12}{'std':>12}{'p' + str(args.percentile):>12}"
          f"{'max':>12}{'rms':>12}{'nonzero':>10}{'loss share':>12}")
    # relative MSE contribution if trained UNNORMALIZED, using rms^2 as a proxy
    w = np.array([stats[c]["rms"] ** 2 for c in CHANNELS])
    share = w / w.sum() if w.sum() > 0 else w
    for c, ch in enumerate(CHANNELS):
        s = stats[ch]
        print(f"{ch:<20}{s['scale']:>12.5g}{s['std']:>12.5g}{s['percentile']:>12.5g}"
              f"{s['max']:>12.5g}{s['rms']:>12.5g}{s['frac_nonzero']:>9.1%}"
              f"{share[c]:>11.4%}")
    if empty:
        print(f"\nEMPTY IN TRAINING (scale forced to 1.0): {empty}")
        print("  Pooled relative L2 for these will have a zero denominator on "
              "the test split; report 'no signal', not a number.")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
