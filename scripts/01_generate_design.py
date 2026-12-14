#!/usr/bin/env python3
"""
01_generate_design.py
---------------------
Builds the run design for the DL-surrogate parameter sweep and writes:

  samples.csv   - one row per PhysiCell run: run_id, design_point,
                   replicate_id, seed, split, is_replicate_point, and one
                   column per swept parameter IN REAL UNITS (ready to drop
                   straight into the XML).
  problem.json  - the parameter definition actually used (names, bounds in
                   sampling space, scales, xpaths) plus the design metadata.
                   03_inventory_runs.py and everything downstream reads this
                   back; don't hand-edit it, re-run this script.

TWO MODES
=========

  --mode lhs       (default, the production sweep)
      Latin hypercube over every include:true parameter, N_SWEEP points, one
      seed each. Then a REPLICATE SET: the first --replicate-points design
      points of the TEST split are re-run with --replicates-per-point extra
      seeds. Those extra runs are what measures how much PhysiCell disagrees
      with itself, which is the yardstick every surrogate error is reported
      against.

  --mode corners   (the pilot, run this FIRST)
      A small factorial design over --corner-params only, every other
      parameter held at its baseline, plus one all-baseline center run. With
      4 corner parameters this is a resolution-IV half fraction: 8 corners +
      1 center = 9 runs. Use it to measure per-run wall-clock, confirm no
      corner is degenerate, confirm the tumor stays clear of the domain wall
      at the high-proliferation corner, and check whether m2_pro_tumoral /
      tam_polarization are pegged at 1.0 across the range.

WHY THE SPLIT IS ASSIGNED HERE AND NOT AT TRAINING TIME
=======================================================
Frames within one run are nearly identical to their neighbours. A random
split over frames would put frame 40 of a run in train and frame 41 in test
and report a meaningless score. Fixing train/val/test membership at the RUN
level, here, in the design file, makes that impossible to get wrong later and
makes the split auditable. It also lets the replicate points be drawn from
the test split, so surrogate predictions can be compared directly against a
5-member ABM ensemble at the same parameters.

SEED STRATEGY
=============
seed = base_seed + design_point * 10 + replicate_id

Deterministic, collision-free for replicate_id < 10, and -- unlike the Morris
pipelines -- every sweep point gets a DIFFERENT seed. That is deliberate: a
surrogate should learn the parameter-to-behaviour map, not memorize one noise
realization. Morris needed the same seed within a trajectory so an elementary
effect wasn't partly a different stochastic draw; that reasoning does not
apply here.

Example:
    # pilot first
    python 01_generate_design.py --mode corners --out-dir ../design_pilot

    # then the production sweep
    python 01_generate_design.py --mode lhs --n-sweep 500 --out-dir ../design
"""

import argparse
import datetime
import hashlib
import itertools
import json
import os

import numpy as np
import pandas as pd
import yaml
from SALib.sample import latin as latin_sample


DEFAULT_CORNER_PARAMS = [
    "cancer_base_proliferation_rate",
    "cancer_max_necrosis_rate",
    "macro_recruitment_rate",
    "m1_kill_rate",
    "m0_pro_tumoral_saturation",
    "m0_damps_saturation",
]


def load_parameters(yaml_path, group_filter=None):
    with open(yaml_path, "r") as f:
        spec = yaml.safe_load(f)

    selected = {}
    for name, entry in spec.items():
        if not entry.get("include", False):
            continue
        if group_filter and entry.get("group") != group_filter:
            continue
        selected[name] = entry

    if not selected:
        raise ValueError(
            "No parameters selected -- check 'include: true' flags in "
            f"{yaml_path}" + (f" for group='{group_filter}'" if group_filter else "")
        )
    return spec, selected


def build_problem(selected):
    """SALib problem in SAMPLING space: log-scaled params get log10 bounds."""
    names = list(selected.keys())
    bounds, scales, xpaths, baselines = [], {}, {}, {}
    for name in names:
        lo, hi = selected[name]["bounds"]
        scale = selected[name].get("scale", "linear")
        scales[name] = scale
        xpaths[name] = selected[name].get("xpath")
        baselines[name] = float(selected[name]["baseline"])
        if scale == "log":
            if lo <= 0 or hi <= 0:
                raise ValueError(f"{name}: log scale requires bounds > 0, got {[lo, hi]}")
            bounds.append([np.log10(lo), np.log10(hi)])
        elif scale == "linear":
            bounds.append([lo, hi])
        else:
            raise ValueError(f"{name}: unknown scale '{scale}' (use 'log' or 'linear')")
    return {"num_vars": len(names), "names": names, "bounds": bounds}, scales, xpaths, baselines


def to_real_units(X, names, scales):
    X_real = np.asarray(X, dtype=float).copy()
    for j, name in enumerate(names):
        if scales[name] == "log":
            X_real[:, j] = 10.0 ** X_real[:, j]
    return X_real


def assign_splits(n_points, frac_train, frac_val, rng):
    """Deterministic run-level split. Returns an array of 'train'/'val'/'test'."""
    order = rng.permutation(n_points)
    n_train = int(round(frac_train * n_points))
    n_val = int(round(frac_val * n_points))
    split = np.empty(n_points, dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train:n_train + n_val]] = "val"
    split[order[n_train + n_val:]] = "test"
    return split


def corner_design(names, baselines, selected, corner_params, full_factorial):
    """
    Factorial over corner_params at their bound extremes, everything else at
    baseline, plus one all-baseline center run.

    With 4 corner params and full_factorial=False this is the standard
    resolution-IV half fraction (sign of the 4th = product of the first 3),
    giving 8 corners instead of 16 while keeping all main effects clear of
    each other.
    """
    missing = [p for p in corner_params if p not in names]
    if missing:
        raise ValueError(f"--corner-params not in the included set: {missing}")

    k = len(corner_params)
    if full_factorial or k <= 3:
        sign_rows = list(itertools.product([-1, 1], repeat=k))
    else:
        base_rows = list(itertools.product([-1, 1], repeat=k - 1))
        sign_rows = []
        for r in base_rows:
            last = 1
            for s in r:
                last *= s
            sign_rows.append(tuple(r) + (last,))

    rows = []
    for signs in sign_rows:
        row = dict(baselines)
        for p, s in zip(corner_params, signs):
            lo, hi = selected[p]["bounds"]
            row[p] = float(hi if s > 0 else lo)
        rows.append(row)
    rows.append(dict(baselines))  # center / all-baseline run

    X = np.array([[r[n] for n in names] for r in rows], dtype=float)
    labels = ["".join("+" if s > 0 else "-" for s in signs) for signs in sign_rows] + ["center"]
    return X, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params-yaml", default="../config/parameters.yaml")
    ap.add_argument("--mode", choices=["lhs", "corners"], default="lhs")
    ap.add_argument("--out-dir", default="../design")

    # lhs mode
    ap.add_argument("--n-sweep", type=int, default=500,
                    help="Latin hypercube points for the main sweep (one run each).")
    ap.add_argument("--replicate-points", type=int, default=20,
                    help="How many TEST-split design points get extra seeds.")
    ap.add_argument("--replicates-per-point", type=int, default=3,
                    help="Extra seeds per replicate point (on top of the sweep run, "
                         "so N+1 total realizations each).")
    ap.add_argument("--frac-train", type=float, default=0.80)
    ap.add_argument("--frac-val", type=float, default=0.10)

    # corners mode
    ap.add_argument("--corner-params", default=",".join(DEFAULT_CORNER_PARAMS))
    ap.add_argument("--full-factorial", action="store_true",
                    help="Use all 2^k corners instead of the resolution-IV half fraction.")

    ap.add_argument("--group", default=None)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--sampling-seed", type=int, default=0,
                    help="RNG seed for the design itself (not the simulations).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    spec, selected = load_parameters(args.params_yaml, group_filter=args.group)
    problem, scales, xpaths, baselines = build_problem(selected)
    names = problem["names"]

    print(f"Selected {len(names)} parameter(s):")
    for n in names:
        print(f"  - {n}  scale={scales[n]}  bounds={selected[n]['bounds']}  baseline={baselines[n]:g}")

    rng = np.random.default_rng(args.sampling_seed)
    corner_labels = None

    if args.mode == "lhs":
        X = latin_sample.sample(problem, N=args.n_sweep, seed=args.sampling_seed)
        X_real = to_real_units(X, names, scales)
        n_points = X_real.shape[0]
        split = assign_splits(n_points, args.frac_train, args.frac_val, rng)
        test_points = [i for i in range(n_points) if split[i] == "test"]
        rep_points = set(test_points[:args.replicate_points])
        n_extra = args.replicates_per_point
    else:
        corner_params = [p.strip() for p in args.corner_params.split(",") if p.strip()]
        X_real, corner_labels = corner_design(names, baselines, selected,
                                              corner_params, args.full_factorial)
        n_points = X_real.shape[0]
        split = np.array(["pilot"] * n_points, dtype=object)
        rep_points = set()
        n_extra = 0
        print(f"\nCorner design over: {corner_params}")
        print(f"  {'full factorial' if args.full_factorial else 'resolution-IV half fraction'} "
              f"+ 1 center run")

    # ---- design_id: provenance stamp -----------------------------------
    # Identifies THIS design uniquely. 02_make_run_configs.py writes it into
    # every run directory and into run_list.txt; run_physicell_array.slurm
    # refuses to start a job whose run directory carries a different id.
    # That is the guard against a regenerated design landing under jobs that
    # are still sitting in the queue -- run_ids are positional, so two
    # different designs produce the same run_ids at the same paths.
    # The timestamp is included deliberately: re-running this script with
    # identical settings must still produce a NEW id, because the configs on
    # disk get rewritten either way.
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
    fingerprint = json.dumps({
        "names": names, "bounds": problem["bounds"], "scales": scales,
        "mode": args.mode, "n_points": int(n_points),
        "base_seed": args.base_seed, "sampling_seed": args.sampling_seed,
    }, sort_keys=True)
    design_id = f"{stamp}_{hashlib.sha1(fingerprint.encode()).hexdigest()[:8]}"

    rows = []
    run_counter = 0
    for i in range(n_points):
        n_reps = 1 + (n_extra if i in rep_points else 0)
        for rep in range(n_reps):
            row = {
                "run_id": f"run_{run_counter:05d}",
                "design_id": design_id,
                "design_point": i,
                "replicate_id": rep,
                "seed": args.base_seed + i * 10 + rep,
                "split": split[i],
                "is_replicate_point": bool(i in rep_points),
            }
            if corner_labels is not None:
                row["corner_label"] = corner_labels[i]
            for j, name in enumerate(names):
                row[name] = X_real[i, j]
            rows.append(row)
            run_counter += 1

    df = pd.DataFrame(rows)
    samples_path = os.path.join(args.out_dir, "samples.csv")
    df.to_csv(samples_path, index=False)

    problem_out = {
        "design_id": design_id,
        "problem": problem,
        "scales": scales,
        "xpaths": xpaths,
        "baselines": baselines,
        "param_names": names,
        "mode": args.mode,
        "n_design_points": int(n_points),
        "n_runs": int(len(df)),
        "replicate_points": sorted(int(i) for i in rep_points),
        "replicates_per_point": int(n_extra),
        "base_seed": args.base_seed,
        "sampling_seed": args.sampling_seed,
        "frac_train": args.frac_train,
        "frac_val": args.frac_val,
    }
    problem_path = os.path.join(args.out_dir, "problem.json")
    with open(problem_path, "w") as f:
        json.dump(problem_out, f, indent=2)

    print(f"\ndesign_id = {design_id}")
    print(f"{n_points} design point(s) -> {len(df)} PhysiCell run(s).")
    if args.mode == "lhs":
        counts = df.groupby("split")["run_id"].count().to_dict()
        print(f"  runs by split: {counts}")
        print(f"  replicate points: {len(rep_points)} test points x "
              f"{1 + n_extra} realizations each")
    print(f"Wrote {samples_path}")
    print(f"Wrote {problem_path}")


if __name__ == "__main__":
    main()
