#!/usr/bin/env python3
"""
dataset.py
----------
Turns the rasterized tensors into training samples for the two surrogates.
Imported by 06_train.py and 07_evaluate.py; not a pipeline step itself.

    samples.csv + problem.json + norm_stats.json + tensors/*.npy
        -> RunStore           (training split held in RAM, float16)
        -> DirectDataset      (frame0, params, t)   -> frame_t
        -> AutoregressiveDataset  (frame_i, params) -> frames i+1..i+k

READS, NEVER RE-DERIVES
=======================
Channel order, voxel grid and snapshot indices come from the per-run JSON that
04_rasterize.py wrote. Parameter bounds come from problem.json. Channel scales
come from norm_stats.json. Every one of those is asserted against the tensors
on load, so a mismatched design fails here rather than training quietly on the
wrong thing.

PARAMETER ENCODING
==================
samples.csv stores PHYSICAL values; problem.json stores bounds already in
log10 for log-scaled parameters (see build_problem in 01_generate_design.py).
So a log parameter is encoded as

    u = (log10(v) - lo) / (hi - lo)         lo, hi from problem.json

and a linear one skips the log10. All six current parameters are log-scaled.
u lands in [0, 1], exactly 0 or 1 at the corners. A value outside the bounds
is an error, not a clip: it means samples.csv and problem.json disagree.

TIME ENCODING
=============
t is the ABSOLUTE snapshot index divided by the design's last index, not the
position within whatever frames a run happens to have. A run that died at
frame 40 still has its frame 40 labelled t = 0.5, because that frame is day 5
in every run. Snapshot indices come from the 04 JSON, so a run with a gap in
the middle is still labelled correctly.

FOUR DECLARED CHOICES
=====================
1. RAGGED STORAGE, one tensor per run, not one rectangular (R, T, C, ...)
   block. Runs do not all have 81 frames -- a run that hit the domain wall has
   fewer -- and those are the high-proliferation runs the sweep most needs.
   Padding would waste RAM and risk training on pad; dropping them would bias
   the design toward slow-growing runs. A list plus a flat sample index costs
   nothing and keeps indexing O(1).

2. float16 IN RAM, float32 PER BATCH. The training split is ~42 GB as float16
   and would be ~84 GB as float32. Frames are cast and normalized in
   __getitem__, so the model only ever sees normalized float32.

3. num_workers=0 IS THE INTENDED SETTING. The data is already resident, so
   there is no I/O to hide, and forked workers would touch refcounts on the
   shared pages. Use the loader's default of 0 unless a measurement says
   otherwise.

4. AUTOREGRESSIVE WINDOWS MUST BE CONSECUTIVE in snapshot index. A window
   spanning a missing snapshot would teach the model a 6 h step while every
   other sample teaches 3 h. Such windows are dropped and counted.

Self-test (no cluster, no real data needed):
    python dataset.py --self-test
"""

import argparse
import json
import os
import sys

import numpy as np

# Must match 04_rasterize.py exactly. Asserted against each run's JSON.
CHANNELS = [
    "cancer_live", "cancer_apoptotic", "cancer_necrotic",
    "macro_m0", "macro_m1_weighted", "macro_m2_weighted", "macro_tam_weighted",
    "oxygen", "pro_tumoral", "ecm",
]
N_CHANNELS = len(CHANNELS)


# ------------------------------------------------------------------ metadata
def load_norm_stats(path):
    """Returns (scales (10,) float32, meta dict). Channel order is asserted."""
    with open(path) as fh:
        meta = json.load(fh)
    if meta.get("channels") != CHANNELS:
        raise ValueError(f"norm_stats channel order differs from dataset.py:\n"
                         f"  file: {meta.get('channels')}\n  here: {CHANNELS}")
    scales = np.array([meta["stats"][c]["scale"] for c in CHANNELS], dtype=np.float32)
    if not np.all(scales > 0):
        bad = [c for c, s in zip(CHANNELS, scales) if s <= 0]
        raise ValueError(f"non-positive scale for {bad}; 05 should force 1.0")
    return scales, meta


class ParamEncoder:
    """Physical parameter values -> [0, 1]^P, using problem.json bounds."""

    def __init__(self, problem_json_path):
        with open(problem_json_path) as fh:
            pj = json.load(fh)
        self.design_id = pj.get("design_id")
        self.names = list(pj["problem"]["names"])
        bounds = np.asarray(pj["problem"]["bounds"], dtype=np.float64)
        self.lo, self.hi = bounds[:, 0], bounds[:, 1]
        self.scales = [pj["scales"][n] for n in self.names]
        self.dim = len(self.names)
        if np.any(self.hi <= self.lo):
            raise ValueError("problem.json has a non-increasing bound")

    def encode(self, df):
        """df: rows of samples.csv. Returns (N, P) float32."""
        missing = [n for n in self.names if n not in df.columns]
        if missing:
            raise ValueError(f"samples.csv is missing parameter columns {missing}")
        v = df[self.names].to_numpy(dtype=np.float64)          # physical units
        # log10 only for log-scaled params; problem.json bounds are ALREADY log10
        for j, sc in enumerate(self.scales):
            if sc == "log":
                if np.any(v[:, j] <= 0):
                    raise ValueError(f"{self.names[j]}: non-positive value under log scale")
                v[:, j] = np.log10(v[:, j])
            elif sc != "linear":
                raise ValueError(f"{self.names[j]}: unknown scale '{sc}'")
        u = (v - self.lo) / (self.hi - self.lo)
        tol = 1e-6
        if u.min() < -tol or u.max() > 1 + tol:
            r, c = np.unravel_index(np.argmax(np.abs(u - np.clip(u, 0, 1))), u.shape)
            raise ValueError(
                f"encoded parameter outside [0,1]: {self.names[c]} = "
                f"{df[self.names[c]].to_numpy()[r]} -> u={u[r, c]:.4f}. "
                f"samples.csv and problem.json disagree; check design_id.")
        return np.clip(u, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ store
class RunStore:
    """
    Holds the tensors for a set of runs in RAM as float16, ragged in T.

    store.frames[r]  (T_r, 10, 40, 40, 40) float16
    store.snaps[r]   (T_r,) int64, absolute snapshot indices
    store.params[r]  (P,)   float32, encoded in [0, 1]
    """

    def __init__(self, samples_csv, tensor_dir, problem_json, norm_stats_json,
                 splits=("train",), snap_max=None, verbose=True):
        import pandas as pd

        self.scales, self.norm_meta = load_norm_stats(norm_stats_json)
        self.encoder = ParamEncoder(problem_json)
        self.param_names = self.encoder.names
        self.param_dim = self.encoder.dim

        df = pd.read_csv(samples_csv)
        if "split" not in df.columns:
            raise ValueError("samples.csv has no 'split' column")
        if "design_id" in df.columns:
            ids = sorted(set(df["design_id"].dropna()))
            if len(ids) > 1:
                raise ValueError(f"samples.csv mixes design_ids {ids}")
            if self.encoder.design_id and ids and ids[0] != self.encoder.design_id:
                raise ValueError(f"design_id mismatch: samples.csv {ids[0]} vs "
                                 f"problem.json {self.encoder.design_id}")
        nd = self.norm_meta.get("design_id")
        if nd and self.encoder.design_id and nd != self.encoder.design_id:
            raise ValueError(f"norm_stats design_id {nd} != problem.json "
                             f"{self.encoder.design_id}")

        want = set(splits)
        sel = df[df["split"].isin(want)].reset_index(drop=True)
        if sel.empty:
            raise ValueError(f"no runs with split in {want}")
        U = self.encoder.encode(sel)

        self.run_ids, self.frames, self.snaps, self.params = [], [], [], []
        self.missing, self.grid = [], None
        n_bytes = 0

        for i, run_id in enumerate(sel["run_id"]):
            npy = os.path.join(tensor_dir, f"{run_id}.npy")
            jsn = os.path.join(tensor_dir, f"{run_id}.json")
            if not (os.path.exists(npy) and os.path.exists(jsn)):
                self.missing.append(run_id)
                continue
            with open(jsn) as fh:
                meta = json.load(fh)
            if meta["channels"] != CHANNELS:
                raise ValueError(f"{run_id}: channel order differs from dataset.py")
            arr = np.load(npy)                     # full read: destined for RAM
            if arr.dtype != np.float16:
                arr = arr.astype(np.float16)
            snaps = np.asarray(meta["snapshot_indices"], dtype=np.int64)
            if arr.shape[0] != snaps.size:
                raise ValueError(f"{run_id}: {arr.shape[0]} frames but "
                                 f"{snaps.size} snapshot indices")
            if arr.shape[1] != N_CHANNELS:
                raise ValueError(f"{run_id}: {arr.shape[1]} channels, expected {N_CHANNELS}")
            g = arr.shape[2]
            if arr.shape[2:] != (g, g, g):
                raise ValueError(f"{run_id}: non-cubic grid {arr.shape[2:]}")
            if self.grid is None:
                self.grid = g
            elif g != self.grid:
                raise ValueError(f"{run_id}: grid {g} != {self.grid}")

            self.run_ids.append(run_id)
            self.frames.append(arr)
            self.snaps.append(snaps)
            self.params.append(U[i])
            n_bytes += arr.nbytes
            if verbose and len(self.run_ids) % 25 == 0:
                print(f"  loaded {len(self.run_ids)} runs, {n_bytes/1e9:.1f} GB")

        if not self.run_ids:
            raise ValueError("no tensors found for the requested splits")

        self.params = np.stack(self.params)
        observed = max(int(s.max()) for s in self.snaps)
        self.snap_max = int(snap_max) if snap_max is not None else observed
        if observed > self.snap_max:
            raise ValueError(f"snapshot index {observed} exceeds snap_max {self.snap_max}")
        self.n_bytes = n_bytes

        if verbose:
            Ts = [f.shape[0] for f in self.frames]
            print(f"RunStore: {len(self.run_ids)} runs, splits={sorted(want)}, "
                  f"{n_bytes/1e9:.2f} GB float16 in RAM")
            print(f"  frames per run: min {min(Ts)}  median {int(np.median(Ts))}  "
                  f"max {max(Ts)}   snap_max={self.snap_max}")
            if self.missing:
                print(f"  {len(self.missing)} run(s) had no tensor: "
                      f"{self.missing[:5]}{' ...' if len(self.missing) > 5 else ''}")

    def normalized(self, run_idx, frame_sel):
        """float16 RAM -> normalized float32. frame_sel is an int or a slice."""
        import torch
        x = self.frames[run_idx][frame_sel].astype(np.float32)
        x /= self.scales.reshape((1,) * (x.ndim - 4) + (N_CHANNELS, 1, 1, 1))
        return torch.from_numpy(x)

    @staticmethod
    def estimate_gb(n_runs, n_frames=81, grid=40):
        return n_runs * n_frames * N_CHANNELS * grid ** 3 * 2 / 1e9


# ------------------------------------------------------------------ datasets
class DirectDataset:
    """(frame0, params, t) -> frame_t.  Excludes t = 0."""

    def __init__(self, store):
        self.store = store
        idx = [(r, f) for r in range(len(store.run_ids))
               for f in range(store.frames[r].shape[0]) if store.snaps[r][f] != 0]
        self.index = np.asarray(idx, dtype=np.int64)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import torch
        r, f = self.index[i]
        return {
            "ic": self.store.normalized(r, 0),                 # (10, g, g, g)
            "target": self.store.normalized(r, int(f)),        # (10, g, g, g)
            "params": torch.from_numpy(self.store.params[r]),  # (P,)
            "t": torch.tensor([self.store.snaps[r][f] / self.store.snap_max],
                              dtype=torch.float32),            # (1,)
            "run_idx": int(r), "snap": int(self.store.snaps[r][f]),
        }


class AutoregressiveDataset:
    """(frame_i, params) -> frames i+1..i+k. Windows are consecutive in snapshot."""

    def __init__(self, store, k=3):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.store, self.k = store, k
        idx, dropped = [], 0
        for r in range(len(store.run_ids)):
            s = store.snaps[r]
            for i in range(len(s) - k):
                if s[i + k] - s[i] == k:        # no gap inside the window
                    idx.append((r, i))
                else:
                    dropped += 1
        self.index = np.asarray(idx, dtype=np.int64).reshape(-1, 2)
        self.n_dropped_nonconsecutive = dropped

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import torch
        r, i0 = self.index[i]
        seq = self.store.normalized(r, slice(int(i0), int(i0) + self.k + 1))
        return {
            "seq": seq,                                        # (k+1, 10, g, g, g)
            "params": torch.from_numpy(self.store.params[r]),  # (P,)
            "t0": torch.tensor([self.store.snaps[r][i0] / self.store.snap_max],
                               dtype=torch.float32),
            "run_idx": int(r), "snap0": int(self.store.snaps[r][i0]),
        }


# ------------------------------------------------------------------ self-test
def _self_test():
    """Builds synthetic tensors with known contents and checks every invariant."""
    import tempfile, shutil
    import pandas as pd
    import torch

    tmp = tempfile.mkdtemp()
    try:
        g, P = 8, 2                      # small grid, 2 params, for speed
        tdir = os.path.join(tmp, "tensors"); os.makedirs(tdir)

        # run A: full 11 frames 0..10.  run B: 6 frames with a GAP at 3.
        # run C: val split, must be excluded.
        layout = {"run_A": list(range(11)),
                  "run_B": [0, 1, 2, 4, 5, 6],
                  "run_C": list(range(11))}
        for rid, snaps in layout.items():
            arr = np.zeros((len(snaps), N_CHANNELS, g, g, g), dtype=np.float16)
            for f, s in enumerate(snaps):
                for c in range(N_CHANNELS):
                    arr[f, c] = s * 100 + c          # value encodes (snap, channel)
            np.save(os.path.join(tdir, f"{rid}.npy"), arr)
            with open(os.path.join(tdir, f"{rid}.json"), "w") as fh:
                json.dump({"run_id": rid, "channels": CHANNELS,
                           "snapshot_indices": snaps}, fh)

        # bounds in LOG10 (as 01 writes them); samples.csv in PHYSICAL units
        prob = {"design_id": "TEST", "scales": {"pa": "log", "pb": "linear"},
                "problem": {"num_vars": P, "names": ["pa", "pb"],
                            "bounds": [[-4.0, -2.0], [0.0, 10.0]]}}
        pj = os.path.join(tmp, "problem.json")
        with open(pj, "w") as fh: json.dump(prob, fh)

        ns = {"design_id": "TEST", "channels": CHANNELS,
              "stats": {c: {"scale": float(i + 1)} for i, c in enumerate(CHANNELS)}}
        nsp = os.path.join(tmp, "norm_stats.json")
        with open(nsp, "w") as fh: json.dump(ns, fh)

        pd.DataFrame([
            {"run_id": "run_A", "design_id": "TEST", "split": "train",
             "pa": 1e-4, "pb": 0.0},      # both at the LOWER bound -> u = 0
            {"run_id": "run_B", "design_id": "TEST", "split": "train",
             "pa": 1e-2, "pb": 10.0},     # both at the UPPER bound -> u = 1
            {"run_id": "run_C", "design_id": "TEST", "split": "val",
             "pa": 1e-3, "pb": 5.0},
        ]).to_csv(os.path.join(tmp, "samples.csv"), index=False)

        store = RunStore(os.path.join(tmp, "samples.csv"), tdir, pj, nsp,
                         splits=("train",), verbose=False)
        ok = []

        def check(name, cond, detail=""):
            ok.append(cond)
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

        check("val run excluded", store.run_ids == ["run_A", "run_B"], str(store.run_ids))
        check("ragged T preserved",
              [f.shape[0] for f in store.frames] == [11, 6],
              str([f.shape[0] for f in store.frames]))
        check("snap_max from data", store.snap_max == 10, f"snap_max={store.snap_max}")

        check("param encoding: lower bound -> 0",
              np.allclose(store.params[0], [0.0, 0.0]), str(store.params[0]))
        check("param encoding: upper bound -> 1",
              np.allclose(store.params[1], [1.0, 1.0]), str(store.params[1]))

        # normalization: raw value for (snap s, channel c) is s*100+c, scale is c+1
        x = store.normalized(0, 5)
        exp = np.array([(5 * 100 + c) / (c + 1) for c in range(N_CHANNELS)], dtype=np.float32)
        check("normalization divides by the per-channel scale",
              np.allclose(x[:, 0, 0, 0].numpy(), exp, rtol=1e-3),
              f"ch0={x[0,0,0,0]:.2f} expected {exp[0]:.2f}")
        check("cast to float32", x.dtype == torch.float32, str(x.dtype))

        dd = DirectDataset(store)
        # run_A contributes snaps 1..10 (10), run_B snaps 1,2,4,5,6 (5)
        check("direct: t=0 excluded, 15 samples", len(dd) == 15, f"len={len(dd)}")
        s = dd[0]
        check("direct: shapes",
              tuple(s["ic"].shape) == (N_CHANNELS, g, g, g)
              and tuple(s["target"].shape) == (N_CHANNELS, g, g, g)
              and tuple(s["params"].shape) == (P,) and tuple(s["t"].shape) == (1,))
        check("direct: ic really is snapshot 0",
              abs(float(s["ic"][0, 0, 0, 0]) - 0.0) < 1e-3,
              f"{float(s['ic'][0,0,0,0]):.3f}")
        snap = s["snap"]
        check("direct: target matches its snapshot",
              abs(float(s["target"][0, 0, 0, 0]) - snap * 100) < 1.0,
              f"snap={snap} value={float(s['target'][0,0,0,0]):.1f}")
        check("direct: t = snap / snap_max",
              abs(float(s["t"][0]) - snap / 10) < 1e-6,
              f"t={float(s['t'][0]):.3f} snap={snap}")
        # a run_B sample at snap 5 must still be labelled t = 0.5
        b5 = [dd[i] for i in range(len(dd))
              if dd[i]["run_idx"] == 1 and dd[i]["snap"] == 5][0]
        check("direct: short run keeps ABSOLUTE time", abs(float(b5["t"][0]) - 0.5) < 1e-6,
              f"t={float(b5['t'][0]):.3f}")

        ad = AutoregressiveDataset(store, k=3)
        # run_A: starts 0..7 = 8 windows. run_B snaps [0,1,2,4,5,6]: only start 0
        # would need snaps 0,1,2,3 -> 3 missing; start 2 needs 2,4,5,6 -> not
        # consecutive. So run_B contributes 0 windows, 3 dropped.
        check("AR: consecutive windows only", len(ad) == 8, f"len={len(ad)}")
        check("AR: non-consecutive windows counted",
              ad.n_dropped_nonconsecutive == 3, f"dropped={ad.n_dropped_nonconsecutive}")
        a = ad[0]
        check("AR: sequence shape is (k+1, C, g, g, g)",
              tuple(a["seq"].shape) == (4, N_CHANNELS, g, g, g), str(tuple(a["seq"].shape)))
        vals = [float(a["seq"][j, 0, 0, 0, 0]) for j in range(4)]
        check("AR: frames are consecutive snapshots",
              np.allclose(vals, [0, 100, 200, 300], atol=1.0), str([round(v) for v in vals]))

        # a design_id mismatch must be refused
        bad = dict(ns); bad["design_id"] = "OTHER"
        bp = os.path.join(tmp, "bad_norm.json")
        with open(bp, "w") as fh: json.dump(bad, fh)
        try:
            RunStore(os.path.join(tmp, "samples.csv"), tdir, pj, bp,
                     splits=("train",), verbose=False)
            check("design_id mismatch refused", False, "no error raised")
        except ValueError:
            check("design_id mismatch refused", True)

        # an out-of-bounds parameter must be refused, not clipped
        pd.DataFrame([{"run_id": "run_A", "design_id": "TEST", "split": "train",
                       "pa": 1.0, "pb": 0.0}]).to_csv(
            os.path.join(tmp, "oob.csv"), index=False)
        try:
            RunStore(os.path.join(tmp, "oob.csv"), tdir, pj, nsp,
                     splits=("train",), verbose=False)
            check("out-of-bounds parameter refused", False, "no error raised")
        except ValueError:
            check("out-of-bounds parameter refused", True)

        print(f"\n{sum(ok)}/{len(ok)} checks passed")
        return 0 if all(ok) else 1
    finally:
        shutil.rmtree(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--samples"); ap.add_argument("--tensor-dir")
    ap.add_argument("--problem"); ap.add_argument("--norm-stats")
    ap.add_argument("--splits", default="train")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    if not all([args.samples, args.tensor_dir, args.problem, args.norm_stats]):
        ap.error("need --samples --tensor-dir --problem --norm-stats, or --self-test")

    store = RunStore(args.samples, args.tensor_dir, args.problem, args.norm_stats,
                     splits=tuple(s.strip() for s in args.splits.split(",")))
    dd = DirectDataset(store)
    ad = AutoregressiveDataset(store, k=args.k)
    print(f"\ndirect samples          {len(dd):,}")
    print(f"autoregressive windows  {len(ad):,} (k={args.k}, "
          f"{ad.n_dropped_nonconsecutive} dropped as non-consecutive)")
    print(f"parameters              {store.param_dim} {store.param_names}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
