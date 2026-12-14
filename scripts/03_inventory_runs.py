#!/usr/bin/env python3
"""
03_inventory_runs.py
--------------------
Takes stock of what the sweep actually produced. Writes run_inventory.csv:
one row per run, recording how far it got and whether its frames are usable.

THIS SCRIPT NEVER DROPS A RUN. That is the central difference from the Morris
pipelines' feature-extraction step, and it is deliberate.

  Morris needed COMPLETE (k+1)-point trajectories, so a run that died early
  had to be discarded -- scoring it on whatever snapshot it reached would
  look exactly like "much less growth", a spurious parameter effect.

  A neural surrogate has no such requirement. Training pairs are frames, and
  every frame a run produced before dying is a perfectly valid frame: the
  state at t=5400 min under those parameters is correct regardless of whether
  the run went on to reach t=14400. A run that crashes at day 6 yields 48
  usable frames instead of 80 -- a partial loss, not a total one.

  So: partial runs are KEPT, with their actual horizon recorded. Only the
  analyses that genuinely need a full horizon (the extrapolation test, and
  any fixed-horizon comparison at t = max_time) filter on
  reached_expected_final; everything else uses whatever frames exist.

This matters here because simulations are known to die when cells reach the
domain boundary, for reasons not yet diagnosed. Rather than trying to
guarantee that never happens, the pipeline is built to survive it.

WHAT COUNTS AS A USABLE FRAME
=============================
Both files must exist for the same snapshot index:
    output########_cells.mat              -> the 7 agent-derived channels
    output########_microenvironment0.mat  -> oxygen, pro_tumoral, ecm
A snapshot with only one of the two is counted and flagged but not usable. If
microenvironment files are missing across the board, the two
set_save_biofvm_*_as_matlab(true) calls in main.cpp did not take effect --
check that patch before blaming the runs.

OPTIONAL LAST-SNAPSHOT PROBE (--probe-last-snapshot, on by default)
===================================================================
Reads only the final usable cells.mat per run and records cell counts plus the
maximum cell radius from the origin. That last number is the boundary-wall
check the pilot needs: if max_cell_radius_um approaches the domain half-width,
the tumor reached the Dirichlet boundary and that run's oxygen structure is
suspect even for the frames that exist.

Cell data row layout (same convention as the Morris pipeline's extractor):
    row 0   : cell ID
    row 1-3 : x, y, z (microns)
    row 5   : cell_type   -- 0 = cancer cell, 1 = m0, 2 = activated macrophage
    row 6   : status flag -- 5.0 == alive

Example:
    python 03_inventory_runs.py \
        --manifest ../design/run_manifest.csv \
        --out-csv ../design/run_inventory.csv \
        --expected-final-time-min 14400 \
        --time-per-step 180 \
        --domain-half-width 400
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

CANCER_TYPE = 0
M0_TYPE = 1
MACRO_TYPE = 2
ALIVE_STATUS = 5.0

CELLS_RE = re.compile(r"output(\d+)_cells\.mat$")
MICROENV_RE = re.compile(r"output(\d+)_microenvironment0\.mat$")


def snapshot_indices(output_dir, pattern, regex):
    idx = []
    for path in glob.glob(os.path.join(output_dir, pattern)):
        m = regex.search(os.path.basename(path))
        if m:
            idx.append(int(m.group(1)))
    return sorted(idx)


def probe_snapshot(mat_path):
    """Cell counts and extent from one _cells.mat. Returns NaNs on any failure."""
    blank = {
        "n_cells_total": np.nan, "n_cancer_alive": np.nan, "n_cancer_dead": np.nan,
        "n_m0": np.nan, "n_macro_activated": np.nan,
        "max_cell_radius_um": np.nan, "probe_error": "",
    }
    try:
        import scipy.io
        mat = scipy.io.loadmat(mat_path)
        if "cells" not in mat:
            blank["probe_error"] = "no 'cells' key"
            return blank
        cd = mat["cells"]
        if cd.shape[0] < 7:
            blank["probe_error"] = f"only {cd.shape[0]} rows"
            return blank
        xyz = np.column_stack([cd[1, :], cd[2, :], cd[3, :]])
        ctype = cd[5, :]
        status = cd[6, :]
        radius = np.linalg.norm(xyz, axis=1)

        cancer = ctype == CANCER_TYPE
        alive = status == ALIVE_STATUS
        return {
            "n_cells_total": int(ctype.size),
            "n_cancer_alive": int((cancer & alive).sum()),
            "n_cancer_dead": int((cancer & ~alive).sum()),
            "n_m0": int((ctype == M0_TYPE).sum()),
            "n_macro_activated": int((ctype == MACRO_TYPE).sum()),
            "max_cell_radius_um": float(radius.max()) if radius.size else np.nan,
            "probe_error": "",
        }
    except Exception as e:  # a malformed/truncated .mat must not kill the inventory
        blank["probe_error"] = f"{type(e).__name__}: {e}"
        return blank


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="../design/run_manifest.csv")
    ap.add_argument("--out-csv", default="../design/run_inventory.csv")
    ap.add_argument("--expected-final-time-min", type=float, default=14400.0,
                    help="The baseline XML's <max_time>. Used only to label a run "
                         "complete vs truncated -- NOT to drop anything.")
    ap.add_argument("--time-per-step", type=float, default=180.0,
                    help="The baseline XML's <full_data><interval>, i.e. minutes per "
                         "snapshot index.")
    ap.add_argument("--domain-half-width", type=float, default=400.0,
                    help="Domain half-width in um, for the boundary-proximity check.")
    ap.add_argument("--min-frames", type=int, default=8,
                    help="Runs with fewer usable frames than this are flagged "
                         "usable=False. They are still recorded, never deleted.")
    ap.add_argument("--probe-last-snapshot", dest="probe", action="store_true", default=True)
    ap.add_argument("--no-probe-last-snapshot", dest="probe", action="store_false")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    expected_idx = int(round(args.expected_final_time_min / args.time_per_step))
    # PhysiCell saves index 0 at t=0, so a COMPLETE run holds indices
    # 0..expected_idx inclusive = expected_idx + 1 snapshots. Getting this
    # wrong by one makes every complete run look truncated.
    n_expected_frames = expected_idx + 1
    print(f"Complete run = snapshot indices 0..{expected_idx} inclusive "
          f"({n_expected_frames} frames; index {expected_idx} is "
          f"t={expected_idx * args.time_per_step:g} min).\n")

    rows = []
    for _, r in manifest.iterrows():
        out_dir = r["output_dir"]
        cells_idx = snapshot_indices(out_dir, "output*_cells.mat", CELLS_RE)
        me_idx = snapshot_indices(out_dir, "output*_microenvironment0.mat", MICROENV_RE)
        paired = sorted(set(cells_idx) & set(me_idx))

        rec = {
            "run_id": r["run_id"],
            "design_point": r.get("design_point"),
            "replicate_id": r.get("replicate_id"),
            "split": r.get("split"),
            "is_replicate_point": r.get("is_replicate_point"),
            "seed": r.get("seed"),
            "output_dir": out_dir,
            "n_cells_mat": len(cells_idx),
            "n_microenv_mat": len(me_idx),
            "n_usable_frames": len(paired),
            "first_usable_index": paired[0] if paired else -1,
            "last_usable_index": paired[-1] if paired else -1,
            "last_usable_time_min": paired[-1] * args.time_per_step if paired else np.nan,
            "expected_final_index": expected_idx,
            "n_expected_frames": n_expected_frames,
            "reached_expected_final": bool(paired and paired[-1] >= expected_idx),
            "has_final_snapshot": os.path.exists(os.path.join(out_dir, "final_cells.mat")),
            "microenv_missing": len(cells_idx) > 0 and len(me_idx) == 0,
            "stale_design": os.path.exists(
                os.path.join(os.path.dirname(out_dir.rstrip("/")), "STALE_DESIGN")),
        }

        if not cells_idx:
            rec["status"] = "empty"
        elif rec["reached_expected_final"]:
            rec["status"] = "complete"
        else:
            rec["status"] = "truncated"

        rec["usable"] = rec["n_usable_frames"] >= args.min_frames

        if args.probe and paired:
            last_path = os.path.join(out_dir, f"output{paired[-1]:08d}_cells.mat")
            rec.update(probe_snapshot(last_path))
            if np.isfinite(rec.get("max_cell_radius_um", np.nan)):
                rec["frac_of_domain_half_width"] = (
                    rec["max_cell_radius_um"] / args.domain_half_width)
            else:
                rec["frac_of_domain_half_width"] = np.nan

        rows.append(rec)

    inv = pd.DataFrame(rows)
    params = [c for c in manifest.columns if c not in inv.columns]
    inv = inv.merge(manifest[["run_id"] + params], on="run_id", how="left")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or ".", exist_ok=True)
    inv.to_csv(args.out_csv, index=False)

    # ---------------- summary ----------------
    n = len(inv)
    print("Status:")
    for status, cnt in inv["status"].value_counts().items():
        print(f"  {status:10s} {cnt:5d}  ({100.0 * cnt / n:.1f}%)")
    print(f"\nUsable (>= {args.min_frames} paired frames): "
          f"{int(inv['usable'].sum())}/{n}")
    ideal = n * n_expected_frames
    got = int(inv["n_usable_frames"].sum())
    print(f"Total usable frames: {got:,} of {ideal:,} if every run had completed "
          f"({100.0 * got / ideal:.1f}%)")

    if inv["stale_design"].any():
        n_stale = int(inv["stale_design"].sum())
        print(f"\n*** {n_stale} run(s) refused to start: STALE DESIGN. ***")
        print("    Their run directories were regenerated for a different design "
              "after the jobs")
        print("    were queued. No data was written and none was corrupted -- "
              "re-submit those")
        print("    runs against the current run_list.txt.")

    if inv["microenv_missing"].any():
        print(f"\n*** {int(inv['microenv_missing'].sum())} run(s) have cells.mat but NO "
              f"microenvironment0.mat. ***\n    The oxygen / pro_tumoral / ecm channels "
              f"cannot be built from these. Check that main.cpp's\n    "
              f"set_save_biofvm_mesh_as_matlab(true) / set_save_biofvm_data_as_matlab(true) "
              f"patch is in the\n    binary that actually ran.")

    trunc = inv[inv["status"] == "truncated"]
    if len(trunc):
        print(f"\nTruncated runs: {len(trunc)} -- usable frames reached, "
              f"out of {n_expected_frames} expected:")
        q = trunc["n_usable_frames"].quantile([0, .25, .5, .75, 1.0])
        for k, v in q.items():
            print(f"  p{int(k * 100):3d}: {v:.0f} frames "
                  f"({100.0 * v / n_expected_frames:.0f}% of horizon)")
        caught = int(trunc["has_final_snapshot"].sum())
        print(f"  of these, {caught} wrote final_cells.mat (C++ exception caught in "
              f"main.cpp's try/catch)")
        print(f"            {len(trunc) - caught} did not (process killed, segfault, "
              f"or SLURM timeout)")

    if "frac_of_domain_half_width" in inv.columns:
        near = inv[inv["frac_of_domain_half_width"] > 0.9]
        print(f"\nBoundary proximity: {len(near)} run(s) with a cell past 90% of the "
              f"domain half-width.")
        if len(near):
            print("  These reached the Dirichlet boundary; their oxygen structure is "
                  "suspect even for\n  the frames that exist. Consider shrinking the "
                  "proliferation upper bound or widening\n  the domain.")
            cols = [c for c in ("run_id", "status", "n_usable_frames",
                                "max_cell_radius_um", "frac_of_domain_half_width")
                    if c in near.columns]
            print(near[cols].head(15).to_string(index=False))

    print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
