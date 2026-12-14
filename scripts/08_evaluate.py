#!/usr/bin/env python3
"""
08_evaluate.py
--------------
Scores one trained checkpoint, and the parameter-blind baseline, against the
test split. Everything in RAW units; predictions are un-normalized with the
scales stored inside the checkpoint, so a checkpoint cannot be scored under a
normalization it was not trained with.

    python 08_evaluate.py --checkpoint direct_best.pt ...

SECTION 11 METRICS, AND THE TWO THAT THIS DATA CANNOT SUPPORT
=============================================================
  1 relative L2 per channel          pooled over runs and snapshots
  2 d_surrogate / d_ABM              over the replicate groups
  3 variance vs the simulator's      prediction variance / true variance
  4 total-count trajectory error     agent channels sum to cell counts
  5 spatial statistics               radial profile, mass-weighted radii, M1:M2
  6 wall-clock speedup               PARTIAL -- see below
  7 rollout error vs step index      per-snapshot relative L2
  8 error beyond t = T               NOT COMPUTABLE -- see below

METRIC 8 CANNOT BE COMPUTED FROM THIS DESIGN. Scoring extrapolation past the
training horizon needs ground truth past the training horizon, and every run
stops at snapshot 80, which is day 10. There is nothing to compare against.
The autoregressive model can be rolled past 80 and the result inspected for
stability, but "stable" is not "accurate" and must not be reported as though it
were. Measuring it needs a handful of runs continued past day 10 -- a cheap
addition to the design, but one that does not exist yet.

METRIC 6 IS PARTIAL. Surrogate inference time is measured here. PhysiCell
wall-clock lives in per-run physicell_wallclock_seconds.txt files that outline
Section 15 records as never having been pulled into run_inventory.csv. Pass
--physicell-runs-dir to have them read and the ratio formed; without it only
the surrogate side is reported, and the speedup is left as None rather than
filled in against a remembered number.

THE BASELINE IS SCORED ON EVERY METRIC, IDENTICALLY
===================================================
The parameter-blind mean field (Section 10) goes through the same accumulators
as the network. A network that does not beat it has not learned to use the
parameters at all, which separates a training failure from a genuine limit --
the fourth row of the Section 14 outcome matrix.

--ORACLE VALIDATES THE HARNESS
==============================
With --oracle the true fields are substituted for the model's predictions.
Relative L2 must then be 0 and d_surrogate/d_ABM must be 0. Any other result
means the scoring harness is misaligning predictions with targets, which is a
failure mode that would otherwise be invisible: a half-frame offset would
produce plausible-looking numbers and a wrong conclusion.

Self-test (no cluster, no real data):
    python 08_evaluate.py --self-test
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import CHANNELS, N_CHANNELS, RunStore          # noqa: E402
from models import DirectSurrogate, AutoregressiveSurrogate  # noqa: E402
import metrics as M                                          # noqa: E402


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("channels") != CHANNELS:
        raise ValueError("checkpoint channel order differs from this script")
    if ck["arch"] == "direct":
        model = DirectSurrogate(ck["param_dim"], base=ck["base"])
    else:
        model = AutoregressiveSurrogate(ck["param_dim"],
                                        time_conditioned=ck["ar_time_conditioned"],
                                        base=ck["base"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    scales = np.asarray(ck["channel_scales"], dtype=np.float32)
    if scales.shape != (N_CHANNELS,):
        raise ValueError(f"checkpoint has {scales.shape} scales, need {N_CHANNELS}")
    return model, ck, scales


@torch.no_grad()
def predict_run(model, arch, store, r, scales, device, batch=8, extra_steps=0):
    """Raw-unit prediction for every snapshot of run r. Returns (T, C, g, g, g)."""
    snaps = store.snaps[r]
    ic = store.normalized(r, 0).unsqueeze(0).to(device)
    params = torch.from_numpy(store.params[r]).unsqueeze(0).to(device)
    sc = scales.reshape(N_CHANNELS, 1, 1, 1)

    if arch == "direct":
        out = np.empty((snaps.size, N_CHANNELS) + ic.shape[-3:], dtype=np.float32)
        for s0 in range(0, snaps.size, batch):
            sl = slice(s0, min(s0 + batch, snaps.size))
            n = sl.stop - sl.start
            t = torch.tensor(snaps[sl] / store.snap_max, dtype=torch.float32,
                             device=device).unsqueeze(1)
            p = model(ic.expand(n, -1, -1, -1, -1), params.expand(n, -1), t)
            out[sl] = p.clamp_min(0.0).float().cpu().numpy() * sc    # linear head, clip here
        return out

    # autoregressive: one chain from frame 0, sampled at the run's snapshots
    n_steps = int(snaps.max()) + extra_steps
    keep = {int(s): i for i, s in enumerate(snaps)}
    out = np.empty((snaps.size + extra_steps, N_CHANNELS) + ic.shape[-3:],
                   dtype=np.float32)
    if 0 in keep:
        out[keep[0]] = ic[0].clamp_min(0.0).float().cpu().numpy() * sc
    x = ic
    for step in range(1, n_steps + 1):
        t = (torch.tensor([[step / store.snap_max]], dtype=torch.float32,
                          device=device) if model.time_conditioned else None)
        x = model(x, params, t)
        if step in keep:
            out[keep[step]] = x.clamp_min(0.0).float().cpu().numpy() * sc
        elif step > int(snaps.max()):
            out[snaps.size + (step - int(snaps.max())) - 1] = \
                x.clamp_min(0.0).float().cpu().numpy() * sc
    return out


def evaluate(checkpoint, samples, tensor_dir, problem, norm_stats, baseline_npy,
             baseline_json, device, oracle=False, physicell_runs_dir=None,
             radial_bins_n=20, verbose=True):
    import pandas as pd

    model, ck, scales = load_checkpoint(checkpoint, device)
    arch = ck["arch"]
    store = RunStore(samples, tensor_dir, problem, norm_stats,
                     splits=("test",), snap_max=ck.get("snap_max"), verbose=verbose)
    if ck.get("design_id") and store.encoder.design_id != ck["design_id"]:
        raise ValueError(f"checkpoint design_id {ck['design_id']} != data "
                         f"{store.encoder.design_id}")

    mean_field = np.load(baseline_npy)
    with open(baseline_json) as fh:
        bmeta = json.load(fh)
    if bmeta.get("design_id") and ck.get("design_id") and \
            bmeta["design_id"] != ck["design_id"]:
        raise ValueError("baseline and checkpoint come from different designs")
    sim_var_train = np.asarray(bmeta["sim_spatial_var"], dtype=np.float64)

    df = pd.read_csv(samples)
    by_run = df.set_index("run_id").to_dict("index")

    r_model, r_base = M.PooledRelL2(N_CHANNELS), M.PooledRelL2(N_CHANNELS)
    g = store.grid
    rad = M.radial_bins(g, dx=float(ck.get("dx_um", 20.0)))

    # per-snapshot accumulators for metric 7
    T = store.snap_max + 1
    step_num = np.zeros((T, N_CHANNELS)); step_den = np.zeros((T, N_CHANNELS))
    var_pred = np.zeros((T, N_CHANNELS)); var_true = np.zeros((T, N_CHANNELS))
    var_n = np.zeros(T)
    cnt_num = np.zeros((T, N_CHANNELS)); cnt_den = np.zeros((T, N_CHANNELS))
    groups = defaultdict(list)
    infer_sec, n_runs = 0.0, 0
    tgt_max = np.zeros(N_CHANNELS)
    # metric 9: cells produced where the truth held none
    fp_cells = np.zeros(N_CHANNELS)
    fp_frames = np.zeros(N_CHANNELS)

    for r, run_id in enumerate(store.run_ids):
        snaps = store.snaps[r]
        # RunStore.frames holds the raw .npy as written by 04; only
        # RunStore.normalized() divides by the scales. Multiplying here would
        # inflate the targets by the scale while predictions stay in raw units.
        true = store.frames[r].astype(np.float32)
        t0 = time.time()
        pred = (true.copy() if oracle else
                predict_run(model, arch, store, r, scales, device))
        infer_sec += time.time() - t0
        n_runs += 1
        base = mean_field[snaps]

        tgt_max = np.maximum(tgt_max, true.max(axis=(0, 2, 3, 4)))
        r_model.add(pred, true); r_base.add(base, true)
        for i, s in enumerate(snaps):
            d = (pred[i] - true[i]).astype(np.float64)
            step_num[s] += (d ** 2).sum(axis=(1, 2, 3))
            step_den[s] += (true[i].astype(np.float64) ** 2).sum(axis=(1, 2, 3))
            var_pred[s] += M.spatial_variance(pred[i])
            var_true[s] += M.spatial_variance(true[i])
            var_n[s] += 1
            ct, cp = M.channel_totals(true[i]), M.channel_totals(pred[i])
            cnt_num[s] += np.abs(cp - ct); cnt_den[s] += np.abs(ct)
            z = ct == 0.0                      # frames where this channel is empty
            fp_cells[z] += cp[z]; fp_frames[z] += 1

        row = by_run.get(run_id, {})
        if row.get("is_replicate_point") in (True, "True", "true", 1):
            # snaps travel WITH the member: replicates of one design point can
            # still be ragged, and the baseline has to be indexed by the
            # member's own absolute snapshot, not by another run's
            groups[int(row["design_point"])].append((pred, true, snaps))
        if verbose and (r + 1) % 20 == 0:
            print(f"  scored {r+1}/{len(store.run_ids)} runs")

    # ---- metric 2, over replicate groups ---------------------------------
    rep_model, rep_base = (M.PooledReplicateRatio(N_CHANNELS),
                           M.PooledReplicateRatio(N_CHANNELS))
    n_groups, skipped = 0, 0
    for dp, members in sorted(groups.items()):
        if len(members) < 2:
            skipped += 1
            continue
        nf = min(m[1].shape[0] for m in members)
        P = np.stack([m[0][:nf] for m in members])        # (R, nf, C, g, g, g)
        Tr = np.stack([m[1][:nf] for m in members])
        snaps_r = np.stack([m[2][:nf] for m in members])  # (R, nf)
        for f in range(nf):
            col = snaps_r[:, f]
            if not np.all(col == col[0]):
                raise ValueError(
                    f"design point {dp}: replicates disagree on the snapshot at "
                    f"frame index {f} ({col.tolist()}). Comparing them would "
                    f"pair different simulated times.")
            rep_model.add_group(P[:, f], Tr[:, f])
            # the baseline is parameter-blind, so every replicate gets the same
            # field; it still has to be the field for THIS snapshot
            b = mean_field[int(col[0])]
            rep_base.add_group(np.repeat(b[None], len(members), axis=0), Tr[:, f])
        n_groups += 1

    def pooled(num, den):
        out = []
        for c in range(N_CHANNELS):
            n, d = num[:, c].sum(), den[:, c].sum()
            out.append(None if d <= 0 else float(np.sqrt(n) / np.sqrt(d)))
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        per_step = np.where(step_den > 0, np.sqrt(step_num) / np.sqrt(step_den), np.nan)
        var_ratio = np.where(var_true > 0, var_pred / np.maximum(var_true, 1e-300), np.nan)
        cnt_err = np.where(cnt_den > 0, cnt_num / np.maximum(cnt_den, 1e-300), np.nan)

    last = store.snap_max          # not store.snaps[0][-1]: runs are ragged
    res = {
        "checkpoint": os.path.abspath(checkpoint),
        "arch": arch, "oracle": bool(oracle),
        "design_id": ck.get("design_id"),
        "n_test_runs": n_runs, "n_replicate_groups": n_groups,
        "n_groups_skipped_too_small": skipped,
        "channels": CHANNELS,
        # the physical range of the targets, so a normalization mistake is
        # visible in the output instead of hiding inside a ratio
        "target_channel_max": tgt_max.tolist(),
        "metric_1_rel_l2_model": r_model.finalize(),
        "metric_1_rel_l2_baseline": r_base.finalize(),
        "metric_2_replicate_ratio_model": rep_model.finalize(),
        "metric_2_replicate_ratio_baseline": rep_base.finalize(),
        "metric_3_variance_ratio_at_last_snapshot": var_ratio[last].tolist(),
        "metric_3_last_snapshot": int(last),
        "metric_3_sim_variance_train_last": sim_var_train[-1].tolist(),
        "metric_4_count_rel_err_per_snapshot": np.nan_to_num(cnt_err, nan=-1).tolist(),
        "metric_7_rel_l2_per_snapshot": np.nan_to_num(per_step, nan=-1).tolist(),
        "metric_6_surrogate_inference_sec_per_run": infer_sec / max(1, n_runs),
        "metric_6_surrogate_inference_sec_total": infer_sec,
        "metric_6_physicell_sec_per_run": None,
        "metric_6_speedup": None,
        # METRIC 9, not in Section 11. Mean-squared error on an all-zero channel
        # measures nothing: it is mean(pred^2), a penalty with no reference, and
        # relative L2 cannot be formed at all. The question that does have an
        # answer is whether the surrogate invents the behaviour, so that is what
        # is reported -- in cells, which needs no scale and no normalization.
        "metric_9_invented_cells_per_frame":
            (fp_cells / np.maximum(fp_frames, 1.0)).tolist(),
        "metric_9_n_frames_truth_zero": fp_frames.astype(int).tolist(),
        "metric_8_error_beyond_T": None,
        "metric_8_note": ("not computable: every run stops at snapshot "
                          f"{store.snap_max}, the end of the training horizon, "
                          "so there is no ground truth to score extrapolation "
                          "against. Needs runs continued past it."),
    }

    # ---- metric 6, the PhysiCell side ------------------------------------
    if physicell_runs_dir:
        secs = []
        for run_id in store.run_ids:
            f = os.path.join(physicell_runs_dir, run_id,
                             "physicell_wallclock_seconds.txt")
            if os.path.exists(f):
                try:
                    secs.append(float(open(f).read().strip()))
                except ValueError:
                    pass
        if secs:
            res["metric_6_physicell_sec_per_run"] = float(np.mean(secs))
            res["metric_6_n_wallclock_files"] = len(secs)
            if infer_sec > 0:
                res["metric_6_speedup"] = float(np.mean(secs) /
                                                (infer_sec / max(1, n_runs)))
        else:
            res["metric_6_note"] = (f"no physicell_wallclock_seconds.txt found "
                                    f"under {physicell_runs_dir}")

    # ---- metric 5, spatial statistics at the final snapshot --------------
    sp = {"radial_profile_bins": radial_bins_n, "per_run": []}
    for r, run_id in enumerate(store.run_ids[:10]):      # a sample, not all 130
        tr = store.frames[r][-1].astype(np.float32)          # already raw
        pr = (tr.copy() if oracle else
              predict_run(model, arch, store, r, scales, device)[-1])
        sp["per_run"].append({
            "run_id": run_id,
            "necrotic_radius_true": M.mass_weighted_radius(tr[2], rad),
            "necrotic_radius_pred": M.mass_weighted_radius(pr[2], rad),
            "live_radius_true": M.mass_weighted_radius(tr[0], rad),
            "live_radius_pred": M.mass_weighted_radius(pr[0], rad),
            "m1_m2_true": M.m1_m2_ratio(tr), "m1_m2_pred": M.m1_m2_ratio(pr),
            "radial_profile_true": M.radial_profile(tr, rad, radial_bins_n).tolist(),
            "radial_profile_pred": M.radial_profile(pr, rad, radial_bins_n).tolist(),
        })
    res["metric_5_spatial"] = sp
    return res


def report(res):
    def fmt(v):
        return "  no signal" if v is None else f"{v:>10.4f}"
    print(f"\n{'='*78}\n{res['arch']}  ({res['n_test_runs']} test runs, "
          f"{res['n_replicate_groups']} replicate groups)"
          + ("   [ORACLE]" if res["oracle"] else "") + f"\n{'='*78}")
    print(f"\n{'channel':<22}{'rel L2':>11}{'base':>11}{'d_sur/d_ABM':>14}"
          f"{'base':>11}{'var ratio':>12}")
    for c, ch in enumerate(res["channels"]):
        vr = res["metric_3_variance_ratio_at_last_snapshot"][c]
        print(f"{ch:<22}{fmt(res['metric_1_rel_l2_model'][c])}"
              f"{fmt(res['metric_1_rel_l2_baseline'][c])}"
              f"{fmt(res['metric_2_replicate_ratio_model'][c]):>14}"
              f"{fmt(res['metric_2_replicate_ratio_baseline'][c])}"
              f"{'       nan' if not np.isfinite(vr) else f'{vr:>12.4f}'}")
    print("\n  rel L2 and d_sur/d_ABM: lower is better. d_sur/d_ABM below 1 means"
          "\n  the network is closer than a rerun of the simulator would be; the"
          "\n  achievable floor is about 0.7, not 0 (outline 8.3).")
    print("  var ratio below 1 is over-smoothing, which mean-squared error rewards.")
    print(f"\nsurrogate inference: "
          f"{res['metric_6_surrogate_inference_sec_per_run']:.3f} s/run")
    if res["metric_6_speedup"]:
        print(f"PhysiCell:           {res['metric_6_physicell_sec_per_run']:.1f} s/run")
        print(f"speedup:             {res['metric_6_speedup']:.0f}x")
    else:
        print("PhysiCell wall-clock not supplied; speedup left unfilled "
              "(pass --physicell-runs-dir)")
    inv = res["metric_9_invented_cells_per_frame"]
    nz = res["metric_9_n_frames_truth_zero"]
    if any(n > 0 for n in nz):
        print(f"\nchannels empty in the test data -- relative L2 cannot be formed,")
        print("so the honest measure is how many cells the model invented:")
        print(f"  {'channel':<22}{'frames':>9}{'cells invented / frame':>26}")
        for c, ch in enumerate(res["channels"]):
            if nz[c] > 0:
                print(f"  {ch:<22}{nz[c]:>9}{inv[c]:>26.3f}")
        print("  zero is correct. A large number means the surrogate hallucinates")
        print("  a behaviour that never occurs in the simulator.")

    print(f"\nmetric 8: {res['metric_8_note']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--checkpoint"); ap.add_argument("--samples")
    ap.add_argument("--tensor-dir"); ap.add_argument("--problem")
    ap.add_argument("--norm-stats"); ap.add_argument("--baseline-npy")
    ap.add_argument("--baseline-json"); ap.add_argument("--out")
    ap.add_argument("--physicell-runs-dir", default=None)
    ap.add_argument("--radial-bins", type=int, default=20)
    ap.add_argument("--oracle", action="store_true",
                    help="Substitute ground truth for predictions to validate "
                         "the scoring harness. rel L2 and the ratio must be 0.")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    need = ["checkpoint", "samples", "tensor_dir", "problem", "norm_stats",
            "baseline_npy", "baseline_json", "out"]
    for n in need:
        if getattr(args, n) in (None, ""):
            ap.error(f"--{n.replace('_','-')} is required (or use --self-test)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}")
    res = evaluate(args.checkpoint, args.samples, args.tensor_dir, args.problem,
                   args.norm_stats, args.baseline_npy, args.baseline_json, device,
                   oracle=args.oracle,
                   physicell_runs_dir=args.physicell_runs_dir,
                   radial_bins_n=args.radial_bins)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    report(res)
    print(f"\nwrote {args.out}")
    return 0


def _self_test():
    import tempfile, shutil
    import pandas as pd
    tmp = tempfile.mkdtemp()
    try:
        g, P, T = 8, 3, 5
        tdir = os.path.join(tmp, "tensors"); os.makedirs(tdir)
        rng = np.random.default_rng(1)
        rows = []
        # 2 plain test runs, plus one replicate design point with 3 seeds
        spec = [("run_00000", 0, False), ("run_00001", 1, False),
                ("run_00002", 2, True), ("run_00003", 2, True),
                ("run_00004", 2, True)]
        for rid, dp, isrep in spec:
            arr = np.abs(rng.normal(1.0, 0.2, (T, N_CHANNELS, g, g, g))).astype(np.float16)
            arr[:, 2] = 0.0          # cancer_necrotic empty, as in the real design
            np.save(os.path.join(tdir, f"{rid}.npy"), arr)
            with open(os.path.join(tdir, f"{rid}.json"), "w") as fh:
                json.dump({"run_id": rid, "channels": CHANNELS, "grid": g,
                           "shape": [T, N_CHANNELS, g, g, g],
                           "snapshot_indices": list(range(T))}, fh)
            a = 0.3 + 0.2 * dp
            rows.append({"run_id": rid, "design_id": "T", "split": "test",
                         "design_point": dp, "replicate_id": 0,
                         "is_replicate_point": isrep,
                         "pa": 10 ** (-4 + 2 * a), "pb": a, "pc": 1 - a})
        pd.DataFrame(rows).to_csv(os.path.join(tmp, "samples.csv"), index=False)
        with open(os.path.join(tmp, "problem.json"), "w") as fh:
            json.dump({"design_id": "T",
                       "scales": {"pa": "log", "pb": "linear", "pc": "linear"},
                       "problem": {"num_vars": P, "names": ["pa", "pb", "pc"],
                                   "bounds": [[-4.0, -2.0], [0.0, 1.0], [0.0, 1.0]]}}, fh)
        # DISTINCT NON-UNIT SCALES ON PURPOSE. With every scale at 1.0 a
        # missing or duplicated un-normalization is invisible, which is how the
        # inflated-target bug passed the oracle check.
        SCALES = [4.5, 4.2, 1.0, 4.4, 4.2, 4.2, 4.2, 517.0, 3741.0, 4.4]
        with open(os.path.join(tmp, "norm_stats.json"), "w") as fh:
            json.dump({"design_id": "T", "channels": CHANNELS,
                       "stats": {c: {"scale": v}
                                 for c, v in zip(CHANNELS, SCALES)}}, fh)
        mf = np.ones((T, N_CHANNELS, g, g, g), dtype=np.float32)
        np.save(os.path.join(tmp, "mean_field.npy"), mf)
        with open(os.path.join(tmp, "baseline.json"), "w") as fh:
            json.dump({"design_id": "T", "channels": CHANNELS,
                       "sim_spatial_var": np.zeros((T, N_CHANNELS)).tolist()}, fh)

        dev = torch.device("cpu")
        ok = []

        def check(name, cond, detail=""):
            ok.append(bool(cond))
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

        for arch in ("direct", "autoregressive"):
            m = (DirectSurrogate(P, base=4) if arch == "direct"
                 else AutoregressiveSurrogate(P, time_conditioned=False, base=4))
            ckp = os.path.join(tmp, f"{arch}.pt")
            torch.save({"arch": arch, "state_dict": m.state_dict(), "param_dim": P,
                        "base": 4, "ar_time_conditioned": False, "k": 3,
                        "use_skips": m.net.use_skips, "channels": CHANNELS,
                        "channel_scales": SCALES, "design_id": "T",
                        "snap_max": T - 1, "grid": g}, ckp)

            # --- the oracle must score exactly zero -----------------------
            res = evaluate(ckp, os.path.join(tmp, "samples.csv"), tdir,
                           os.path.join(tmp, "problem.json"),
                           os.path.join(tmp, "norm_stats.json"),
                           os.path.join(tmp, "mean_field.npy"),
                           os.path.join(tmp, "baseline.json"), dev,
                           oracle=True, verbose=False)
            rl = [v for v in res["metric_1_rel_l2_model"] if v is not None]
            rr = [v for v in res["metric_2_replicate_ratio_model"] if v is not None]
            check(f"{arch}: ORACLE rel L2 is 0", max(rl) < 1e-9, f"max {max(rl):.2e}")
            check(f"{arch}: ORACLE d_sur/d_ABM is 0", max(rr) < 1e-9,
                  f"max {max(rr):.2e}")
            check(f"{arch}: baseline is NOT 0 (it is a real prediction)",
                  max(v for v in res["metric_1_rel_l2_baseline"] if v is not None) > 1e-6)
            check(f"{arch}: replicate group found", res["n_replicate_groups"] == 1,
                  f"{res['n_replicate_groups']} groups")
            check(f"{arch}: metric 8 reported as not computable",
                  res["metric_8_error_beyond_T"] is None
                  and "not computable" in res["metric_8_note"])
            check(f"{arch}: speedup unfilled without PhysiCell timings",
                  res["metric_6_speedup"] is None)

            # --- a real untrained model must produce finite numbers -------
            res2 = evaluate(ckp, os.path.join(tmp, "samples.csv"), tdir,
                            os.path.join(tmp, "problem.json"),
                            os.path.join(tmp, "norm_stats.json"),
                            os.path.join(tmp, "mean_field.npy"),
                            os.path.join(tmp, "baseline.json"), dev,
                            oracle=False, verbose=False)
            rl2 = [v for v in res2["metric_1_rel_l2_model"] if v is not None]
            # targets must be the raw data, NOT the raw data times the scales
            tm = np.asarray(res2["target_channel_max"])
            check(f"{arch}: targets are raw, not inflated by the channel scales",
                  tm[8] < 10.0 and tm[7] < 10.0,
                  f"pro_tumoral max {tm[8]:.2f} (raw fixture is ~2; "
                  f"x3741 would be ~7000)")
            check(f"{arch}: untrained model gives finite, non-zero rel L2",
                  all(np.isfinite(rl2)) and max(rl2) > 0, f"max {max(rl2):.3f}")
            check(f"{arch}: inference time recorded",
                  res2["metric_6_surrogate_inference_sec_per_run"] > 0)
            # metric 9: the empty channel must be reported as invented cells
            nzf = res2["metric_9_n_frames_truth_zero"]
            inv9 = res2["metric_9_invented_cells_per_frame"]
            check(f"{arch}: empty channel counted on every frame",
                  nzf[2] == res2["n_test_runs"] * T, f"{nzf[2]} frames")
            check(f"{arch}: populated channels are NOT counted as empty",
                  nzf[0] == 0 and nzf[7] == 0, f"{nzf[0]}, {nzf[7]}")
            check(f"{arch}: an untrained model does invent cells there",
                  inv9[2] > 0, f"{inv9[2]:.2f} cells/frame")
            check(f"{arch}: relative L2 is None for that channel, not a number",
                  res2["metric_1_rel_l2_model"][2] is None)
            check(f"{arch}: ORACLE invents nothing",
                  abs(res["metric_9_invented_cells_per_frame"][2]) < 1e-9,
                  f"{res['metric_9_invented_cells_per_frame'][2]:.2e}")
            check(f"{arch}: spatial statistics present",
                  len(res2["metric_5_spatial"]["per_run"]) >= 1)
            sp = res2["metric_5_spatial"]["per_run"][0]
            check(f"{arch}: radial profile has the right shape",
                  np.asarray(sp["radial_profile_true"]).shape == (N_CHANNELS, 20),
                  str(np.asarray(sp['radial_profile_true']).shape))
            check(f"{arch}: per-snapshot rel L2 has one row per snapshot",
                  np.asarray(res2["metric_7_rel_l2_per_snapshot"]).shape
                  == (T, N_CHANNELS),
                  str(np.asarray(res2['metric_7_rel_l2_per_snapshot']).shape))

        # --- ragged replicates must be refused, not silently mispaired ----
        # run_00005 shares design point 2 but skips snapshot 2, so its frame
        # index 2 is simulated time 3 while the others' is time 2. Comparing
        # them would pair different times and the numbers would look fine.
        arr = np.abs(rng.normal(1.0, 0.2, (T - 1, N_CHANNELS, g, g, g))).astype(np.float16)
        np.save(os.path.join(tdir, "run_00005.npy"), arr)
        with open(os.path.join(tdir, "run_00005.json"), "w") as fh:
            json.dump({"run_id": "run_00005", "channels": CHANNELS, "grid": g,
                       "shape": [T - 1, N_CHANNELS, g, g, g],
                       "snapshot_indices": [0, 1, 3, 4]}, fh)
        ragged = pd.concat([pd.DataFrame(rows), pd.DataFrame([
            {"run_id": "run_00005", "design_id": "T", "split": "test",
             "design_point": 2, "replicate_id": 3, "is_replicate_point": True,
             "pa": 1e-3, "pb": 0.7, "pc": 0.3}])], ignore_index=True)
        ragged.to_csv(os.path.join(tmp, "ragged.csv"), index=False)
        dm = DirectSurrogate(P, base=4)
        rck = os.path.join(tmp, "ragged.pt")
        torch.save({"arch": "direct", "state_dict": dm.state_dict(), "param_dim": P,
                    "base": 4, "ar_time_conditioned": False, "channels": CHANNELS,
                    "channel_scales": SCALES, "design_id": "T",
                    "snap_max": T - 1, "grid": g}, rck)
        try:
            evaluate(rck, os.path.join(tmp, "ragged.csv"), tdir,
                     os.path.join(tmp, "problem.json"),
                     os.path.join(tmp, "norm_stats.json"),
                     os.path.join(tmp, "mean_field.npy"),
                     os.path.join(tmp, "baseline.json"), dev, verbose=False)
            check("ragged replicate group refused", False, "no error raised")
        except ValueError as e:
            check("ragged replicate group refused",
                  "disagree on the snapshot" in str(e))

        # --- a design_id mismatch must be refused -------------------------
        bad = os.path.join(tmp, "bad.pt")
        m = DirectSurrogate(P, base=4)
        torch.save({"arch": "direct", "state_dict": m.state_dict(), "param_dim": P,
                    "base": 4, "ar_time_conditioned": False, "channels": CHANNELS,
                    "channel_scales": SCALES, "design_id": "OTHER",
                    "snap_max": T - 1, "grid": g}, bad)
        try:
            evaluate(bad, os.path.join(tmp, "samples.csv"), tdir,
                     os.path.join(tmp, "problem.json"),
                     os.path.join(tmp, "norm_stats.json"),
                     os.path.join(tmp, "mean_field.npy"),
                     os.path.join(tmp, "baseline.json"), dev, verbose=False)
            check("design_id mismatch refused", False, "no error raised")
        except ValueError:
            check("design_id mismatch refused", True)

        print(f"\n{sum(ok)}/{len(ok)} checks passed")
        return 0 if all(ok) else 1
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
