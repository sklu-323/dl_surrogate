#!/usr/bin/env python3
"""
06_baseline_mean_field.py
-------------------------
The project's single baseline (outline Section 10): the parameter-blind mean
field. For each snapshot index, average the fields over all TRAINING runs and
throw the parameters away.

    samples.csv + tensors/*.npy  ->  mean_field.npy   (T, 10, 40, 40, 40)
                                     baseline_stats.json

WHAT IT IS FOR
==============
A network that cannot beat this has not learned to use the parameters at all.
It costs nothing to produce -- a mean over the training tensors, no training --
and it is scoreable identically for both formulations, since the direct model
is queried at a time and the autoregressive model rolled forward to the same
time, and both are then compared against the same parameter-blind prediction.

RAW UNITS, NOT NORMALIZED
=========================
The mean is taken in physical units, not in normalized space, and 08_evaluate
un-normalizes network predictions before scoring. Relative L2 and
d_surrogate/d_ABM are both invariant to a per-channel constant, so for those it
makes no difference; cell counts and spatial variances are not, and reporting
those in cells and mmHg rather than in multiples of a p99.9 is worth the one
extra un-normalization. This step therefore does not read norm_stats.json at
all, which also keeps the baseline independent of a normalization choice.

THE SIMULATOR'S SPATIAL VARIANCE COMES FREE
===========================================
Metric 3 in Section 11 compares each model's per-channel variance against the
simulator's, to separate over-smoothing from accuracy -- a blurred prediction
scores well on any mean-squared measure. That requires the simulator's own
per-channel spatial variance, which is one more accumulator in a pass that is
already reading 42 GB. Computing it here avoids a second pass over the data.

Reported per (snapshot, channel) as the mean over training runs of the
variance across the 64,000 voxels of that frame.

RAGGED RUNS
===========
Runs do not all reach snapshot 80; a high-proliferation run that hit the domain
wall stops earlier. The mean at each snapshot is therefore over however many
runs reached it, and `n_runs_per_snapshot` records that count so a thinly
supported late snapshot is visible rather than silently averaged over three
runs. A snapshot reached by no run at all is an error, not a zero.

STREAMED, NOT LOADED
====================
Unlike training, this step memory-maps and accumulates, because the
accumulators are 207 MB while the data is 42 GB. --mem can be small here.

Self-test (no cluster, no real data):
    python 06_baseline_mean_field.py --self-test
"""

import argparse
import json
import os
import sys
import time

import numpy as np

CHANNELS = [
    "cancer_live", "cancer_apoptotic", "cancer_necrotic",
    "macro_m0", "macro_m1_weighted", "macro_m2_weighted", "macro_tam_weighted",
    "oxygen", "pro_tumoral", "ecm",
]
N_CHANNELS = len(CHANNELS)


def accumulate(samples_csv, tensor_dir, splits=("train",), snap_max=None,
               verbose=True):
    """Returns (mean_field, counts, sim_spatial_var, meta)."""
    import pandas as pd

    df = pd.read_csv(samples_csv)
    if "split" not in df.columns:
        raise ValueError("samples.csv has no 'split' column")
    design_ids = sorted(set(df["design_id"].dropna())) if "design_id" in df else []
    if len(design_ids) > 1:
        raise ValueError(f"samples.csv mixes design_ids {design_ids}")

    sel = df[df["split"].isin(set(splits))]
    if sel.empty:
        raise ValueError(f"no runs with split in {set(splits)}")

    # first pass over JSONs only: find the grid and the highest snapshot index
    grid, observed_max, present = None, -1, []
    for run_id in sel["run_id"]:
        jsn = os.path.join(tensor_dir, f"{run_id}.json")
        npy = os.path.join(tensor_dir, f"{run_id}.npy")
        if not (os.path.exists(jsn) and os.path.exists(npy)):
            continue
        with open(jsn) as fh:
            meta = json.load(fh)
        if meta["channels"] != CHANNELS:
            raise ValueError(f"{run_id}: channel order differs from this script")
        g = int(meta["grid"]) if "grid" in meta else int(meta["shape"][2])
        if grid is None:
            grid = g
        elif g != grid:
            raise ValueError(f"{run_id}: grid {g} != {grid}")
        observed_max = max(observed_max, max(meta["snapshot_indices"]))
        present.append((run_id, npy, np.asarray(meta["snapshot_indices"], dtype=int)))

    if not present:
        raise ValueError("no tensors found for the requested splits")
    T = (int(snap_max) if snap_max is not None else observed_max) + 1
    if observed_max >= T:
        raise ValueError(f"snapshot index {observed_max} exceeds snap_max {T-1}")

    # float64 accumulators: 400 runs of float16 summed in float32 would lose bits
    acc = np.zeros((T, N_CHANNELS, grid, grid, grid), dtype=np.float64)
    counts = np.zeros(T, dtype=np.int64)
    var_acc = np.zeros((T, N_CHANNELS), dtype=np.float64)

    t0 = time.time()
    for i, (run_id, npy, snaps) in enumerate(present):
        arr = np.load(npy, mmap_mode="r")
        if arr.shape[0] != snaps.size:
            raise ValueError(f"{run_id}: {arr.shape[0]} frames, {snaps.size} indices")
        for f, s in enumerate(snaps):
            frame = np.asarray(arr[f], dtype=np.float64)     # (C, g, g, g)
            acc[s] += frame
            counts[s] += 1
            var_acc[s] += frame.reshape(N_CHANNELS, -1).var(axis=1)
        if verbose and (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(present)} runs, {time.time()-t0:.0f}s")

    empty = np.flatnonzero(counts == 0)
    if empty.size:
        raise ValueError(f"snapshots reached by no training run: {empty.tolist()}; "
                         f"the mean field is undefined there")

    mean_field = (acc / counts.reshape(-1, 1, 1, 1, 1)).astype(np.float32)
    sim_spatial_var = (var_acc / counts.reshape(-1, 1)).astype(np.float32)
    meta = {
        "design_id": design_ids[0] if design_ids else None,
        "channels": CHANNELS,
        "splits_used": sorted(set(splits)),
        "n_runs_used": len(present),
        "n_runs_requested": int(len(sel)),
        "n_runs_missing_tensor": int(len(sel) - len(present)),
        "grid": int(grid),
        "n_snapshots": int(T),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return mean_field, counts, sim_spatial_var, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--samples"); ap.add_argument("--tensor-dir")
    ap.add_argument("--out-npy"); ap.add_argument("--out-json")
    ap.add_argument("--splits", default="train",
                    help="Leave as 'train'. The baseline must not see val or test.")
    ap.add_argument("--snap-max", type=int, default=None)
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    if not all([args.samples, args.tensor_dir, args.out_npy, args.out_json]):
        ap.error("need --samples --tensor-dir --out-npy --out-json, or --self-test")

    mean_field, counts, var, meta = accumulate(
        args.samples, args.tensor_dir,
        splits=tuple(s.strip() for s in args.splits.split(",")),
        snap_max=args.snap_max)

    np.save(args.out_npy, mean_field)
    meta["n_runs_per_snapshot"] = counts.tolist()
    meta["sim_spatial_var"] = var.tolist()
    meta["mean_field_path"] = os.path.abspath(args.out_npy)
    meta["units"] = "raw (NOT normalized); 08_evaluate un-normalizes predictions"
    with open(args.out_json, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\n{meta['n_runs_used']} runs -> mean field {mean_field.shape} float32 "
          f"({mean_field.nbytes/1e6:.0f} MB) in {meta['elapsed_sec']}s")
    if meta["n_runs_missing_tensor"]:
        print(f"  {meta['n_runs_missing_tensor']} requested run(s) had no tensor")
    print(f"  runs per snapshot: first {counts[0]}  last {counts[-1]}  "
          f"min {counts.min()} at snapshot {int(counts.argmin())}")
    if counts.min() < 0.5 * counts.max():
        print(f"  NOTE: the thinnest snapshot has {counts.min()} runs against "
              f"{counts.max()} at the fullest. Late snapshots are supported by "
              f"the runs that survived, which are the slower-growing ones.")
    print(f"\n{'channel':<22}{'mean at t=0':>14}{'mean at t=last':>16}"
          f"{'sim spatial var':>18}")
    for c, ch in enumerate(CHANNELS):
        print(f"{ch:<22}{mean_field[0, c].mean():>14.4g}"
              f"{mean_field[-1, c].mean():>16.4g}{var[-1, c]:>18.4g}")
    print(f"\nwrote {args.out_npy}\nwrote {args.out_json}")
    return 0


def _self_test():
    import tempfile, shutil
    import pandas as pd
    tmp = tempfile.mkdtemp()
    try:
        g = 4
        tdir = os.path.join(tmp, "tensors"); os.makedirs(tdir)
        # run_A full 0..4; run_B short 0..2; run_C is val and must be ignored.
        # frame value = snapshot index, so the mean at snapshot s is exactly s
        # wherever both runs reach it.
        layout = {"run_A": [0, 1, 2, 3, 4], "run_B": [0, 1, 2], "run_C": [0, 1, 2, 3, 4]}
        for rid, snaps in layout.items():
            arr = np.zeros((len(snaps), N_CHANNELS, g, g, g), dtype=np.float16)
            for f, s in enumerate(snaps):
                arr[f] = float(s) if rid != "run_C" else 999.0
            np.save(os.path.join(tdir, f"{rid}.npy"), arr)
            with open(os.path.join(tdir, f"{rid}.json"), "w") as fh:
                json.dump({"run_id": rid, "channels": CHANNELS, "grid": g,
                           "shape": [len(snaps), N_CHANNELS, g, g, g],
                           "snapshot_indices": snaps}, fh)
        pd.DataFrame([
            {"run_id": "run_A", "design_id": "T", "split": "train"},
            {"run_id": "run_B", "design_id": "T", "split": "train"},
            {"run_id": "run_C", "design_id": "T", "split": "val"},
        ]).to_csv(os.path.join(tmp, "samples.csv"), index=False)

        mf, counts, var, meta = accumulate(os.path.join(tmp, "samples.csv"), tdir,
                                           splits=("train",), verbose=False)
        ok = []

        def check(name, cond, detail=""):
            ok.append(bool(cond))
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

        check("val run excluded", meta["n_runs_used"] == 2, f"used {meta['n_runs_used']}")
        check("shape is (T, C, g, g, g)", mf.shape == (5, N_CHANNELS, g, g, g),
              str(mf.shape))
        check("counts reflect ragged runs", counts.tolist() == [2, 2, 2, 1, 1],
              str(counts.tolist()))
        # both runs hold the snapshot value, so the mean is the snapshot index
        check("mean at a shared snapshot is correct",
              abs(float(mf[2].mean()) - 2.0) < 1e-4, f"{float(mf[2].mean()):.4f}")
        check("mean at a snapshot only run_A reached is correct",
              abs(float(mf[4].mean()) - 4.0) < 1e-4, f"{float(mf[4].mean()):.4f}")
        check("val run's value 999 never appears", float(mf.max()) < 100,
              f"max {float(mf.max()):.1f}")
        # a constant frame has zero spatial variance
        check("spatial variance of a constant field is zero",
              float(np.abs(var).max()) < 1e-6, f"max {float(np.abs(var).max()):.2e}")

        # now a frame with real spatial structure
        arr = np.zeros((1, N_CHANNELS, g, g, g), dtype=np.float16)
        arr[0, 0] = np.arange(g ** 3, dtype=np.float16).reshape(g, g, g)
        np.save(os.path.join(tdir, "run_D.npy"), arr)
        with open(os.path.join(tdir, "run_D.json"), "w") as fh:
            json.dump({"run_id": "run_D", "channels": CHANNELS, "grid": g,
                       "shape": [1, N_CHANNELS, g, g, g], "snapshot_indices": [0]}, fh)
        pd.DataFrame([{"run_id": "run_D", "design_id": "T", "split": "train"}]).to_csv(
            os.path.join(tmp, "s2.csv"), index=False)
        _, _, var2, _ = accumulate(os.path.join(tmp, "s2.csv"), tdir,
                                   splits=("train",), verbose=False)
        expect = np.arange(g ** 3, dtype=np.float64).var()
        check("spatial variance matches numpy on a structured field",
              abs(float(var2[0, 0]) - expect) < 1e-2,
              f"{float(var2[0,0]):.2f} vs {expect:.2f}")

        # a gap that no run covers must be refused, not filled with zeros
        arr = np.zeros((2, N_CHANNELS, g, g, g), dtype=np.float16)
        np.save(os.path.join(tdir, "run_E.npy"), arr)
        with open(os.path.join(tdir, "run_E.json"), "w") as fh:
            json.dump({"run_id": "run_E", "channels": CHANNELS, "grid": g,
                       "shape": [2, N_CHANNELS, g, g, g], "snapshot_indices": [0, 5]}, fh)
        pd.DataFrame([{"run_id": "run_E", "design_id": "T", "split": "train"}]).to_csv(
            os.path.join(tmp, "s3.csv"), index=False)
        try:
            accumulate(os.path.join(tmp, "s3.csv"), tdir, splits=("train",), verbose=False)
            check("an unreached snapshot is refused", False, "no error raised")
        except ValueError as e:
            check("an unreached snapshot is refused", "no training run" in str(e))

        print(f"\n{sum(ok)}/{len(ok)} checks passed")
        return 0 if all(ok) else 1
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
