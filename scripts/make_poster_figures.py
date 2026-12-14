#!/usr/bin/env python3
"""
make_poster_figures.py
----------------------
Regenerates every plotted figure on the ELEC/COMP 576 poster from files the
pipeline already writes. Nothing here renders PhysiCell output as a picture --
those panels are exported from PhysiCell directly and dropped into the poster
by hand.

    python make_poster_figures.py --out-dir fig

DEFAULT PATHS FOLLOW THE CLUSTER LAYOUT
=======================================
    code      /projects/mk182/sl323/dl_surrogate/scripts
    work      /scratch/sl323/dl_surrogate
                samples.csv            parameters per run, plus the split
                run_inventory.csv      per-run readouts from 03
                norm_stats.json        per-channel scales from 05
                checkpoints/*_log.json training history from 07
                results/*_metrics.json test metrics from 08

Override any of them. Each figure is skipped, with a reason, when its inputs
are missing, so this runs before the pipeline is finished.

FIGURES
=======
    fig_design.png      population spread in one run, and the swept ranges
    fig_results.png     A main effects · B channel scales
                        C rasterizer mass conservation · D model comparison

Panel D prefers results/*_metrics.json (test set, written by 08). It falls
back to checkpoints/*_log.json (validation, written by 07) and labels the
figure accordingly, so the poster never implies a test number it does not have.

Panel C calls blur_separable from 04_rasterize.py, so it measures the
rasterizer as it stands rather than repeating numbers from a previous run.
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, RED, GREEN = "#4A6FA5", "#E8743B", "#5C6670", "#C0392B", "#3F7D4F"
CHANNELS = ["cancer_live", "cancer_apoptotic", "cancer_necrotic", "macro_m0",
            "macro_m1_weighted", "macro_m2_weighted", "macro_tam_weighted",
            "oxygen", "pro_tumoral", "ecm"]
# axis labels: the full names do not fit once the text is sized for a poster
SHORT = {"cancer_live": "Live", "cancer_apoptotic": "Apop", "cancer_necrotic": "Necr",
         "macro_m0": "M0", "macro_m1_weighted": "M1", "macro_m2_weighted": "M2",
         "macro_tam_weighted": "TAM", "oxygen": "O$_2$", "pro_tumoral": "Pro-T",
         "ecm": "ECM"}
# POSTER SCALE. These figures are placed about 14.7 in wide in a 48 x 36 in
# poster, which enlarges them ~1.2x, so text drawn at 12 pt would land at ~15 pt
# on the wall -- too small to read at two metres. Every size below is multiplied
# by FS so the smallest label lands near 20 pt on the printed poster.
FS = 1.45
def fs(p):
    return round(p * FS, 1)

def TITLE(ax, text):
    """Panel titles sit well above the axis labels in size and weight."""
    ax.set_title(text, fontsize=fs(13.5), fontweight="bold", loc="left")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs(12),
                     "savefig.facecolor": "white", "axes.linewidth": 1.4,
                     "xtick.major.width": 1.3, "ytick.major.width": 1.3,
                     "xtick.labelsize": fs(10), "ytick.labelsize": fs(10),
                     "axes.labelsize": fs(12), "legend.fontsize": fs(10)})


def load_rasterizer(scripts_dir):
    """Import 04_rasterize.py, whose name cannot be imported normally."""
    path = os.path.join(scripts_dir, "04_rasterize.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("rasterize", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_params_yaml(path):
    """(name, baseline, lo, hi) for each swept parameter. Minimal parser: the
    file is a flat mapping of name -> {include, baseline, bounds, scale, ...},
    so pyyaml is not required on the login node."""
    if not os.path.exists(path):
        return []
    out, cur = [], None
    for raw in open(path):
        line = raw.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" ") and line.rstrip().endswith(":"):
            cur = {"name": line.strip()[:-1]}
            out.append(cur)
        elif cur is not None and ":" in line:
            k, v = line.strip().split(":", 1)
            v = v.strip()
            if k == "bounds":
                try:
                    cur["bounds"] = [float(t) for t in
                                     v.strip("[]").replace(",", " ").split()]
                except ValueError:
                    pass
            elif k in ("baseline",):
                try:
                    cur[k] = float(v)
                except ValueError:
                    pass
            elif k == "include":
                cur[k] = v.lower().startswith("t")
    return [p for p in out if p.get("include") and "bounds" in p]


# ----------------------------------------------------------- fig_design
def fig_design(args):
    import pandas as pd
    inv_p = os.path.join(args.work, "run_inventory.csv")
    if not os.path.exists(inv_p):
        return f"skipped fig_design: {inv_p} not found"
    inv = pd.read_csv(inv_p)
    params = read_params_yaml(args.parameters)
    if not params:
        return f"skipped fig_design: no swept parameters read from {args.parameters}"

    # any n_* column 03 wrote, rather than a guessed list of names: the four
    # largest are the populations worth showing
    cand = [c for c in inv.columns
            if c.startswith("n_") and c != "n_usable_frames"
            and pd.api.types.is_numeric_dtype(inv[c])]
    pops = []
    for c in cand:
        v = float(pd.to_numeric(inv[c], errors="coerce").max())
        if np.isfinite(v) and v > 0:
            pops.append((c.replace("n_", "").replace("_", " "), v))
    pops.sort(key=lambda t: -t[1])
    pops = pops[:4]
    if len(pops) < 2:
        return ("skipped fig_design: run_inventory.csv has fewer than two "
                f"non-empty n_* columns (saw {cand})")
    labels = [p[0] for p in pops]
    vals = [p[1] for p in pops]

    fig = plt.figure(figsize=(15.2, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=1.95,
                          left=0.09, right=0.98, top=0.74, bottom=0.18)
    ax = fig.add_subplot(gs[0])
    yy = np.arange(len(vals))[::-1]
    ax.barh(yy, vals, color=[BLUE,"#2B2B2B",GREEN,ORANGE][:len(vals)], height=0.62, edgecolor="white", linewidth=1.2)
    ax.set_yticks(yy); ax.set_yticklabels([l.title() for l in labels], fontsize=fs(11.5))
    ax.set_xscale("log"); ax.set_xlim(1, max(vals) * 8)
    ax.set_xlabel("Agents at the Largest Run (Log Scale)", fontsize=fs(11.5))
    for y_, v in zip(yy, vals):
        ax.text(v * 1.2, y_, f"{int(v):,}", va="center", fontsize=fs(10.5))
    TITLE(ax, "A   Agent Counts at the End of\nSimulation, Sorted by Cell Type")
    ax.spines[["top", "right"]].set_visible(False)

    # B --- the bar length is the swept range. The previous version drew every
    # bar the same length, so only the text carried information.
    ax = fig.add_subplot(gs[1])
    folds = [p["bounds"][1] / p["bounds"][0] for p in params[:6]]
    names = [p["name"].replace("_", " ").title() for p in params[:6]]
    yy = np.arange(len(folds))[::-1]
    ax.hlines(yy, 1, folds, color=BLUE, lw=9, alpha=0.8)
    ax.plot(folds, yy, "o", color=BLUE, ms=10)
    for y_, f in zip(yy, folds):
        ax.text(f + max(folds) * 0.03, y_, f"{f:.0f}×", va="center",
                fontsize=fs(11), fontweight="bold", color="#2C3E50")
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=fs(11.5))
    ax.set_xlim(0, max(folds) * 1.22)
    ax.set_xlabel("Highest Value Tested, as a Multiple of the Lowest",
                  fontsize=fs(11.5))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    TITLE(ax, "B   Range Swept for Each Parameter,\nas a Multiple of Its Lower Bound")

    out = os.path.join(args.out_dir, "fig_design.png")
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    return f"wrote {out}  ({len(vals)} populations, {len(params[:6])} parameters)"


# ----------------------------------------------------------- fig_results
def main_effects(work):
    """Fold change in each readout between the high and low half of each
    parameter, computed from samples.csv joined to run_inventory.csv."""
    import pandas as pd
    sp, ip = os.path.join(work, "samples.csv"), os.path.join(work, "run_inventory.csv")
    if not (os.path.exists(sp) and os.path.exists(ip)):
        return None
    sam, inv = pd.read_csv(sp), pd.read_csv(ip)
    df = sam.merge(inv, on="run_id", suffixes=("", "_inv"))
    skip = {"run_id", "design_id", "design_point", "replicate_id", "split",
            "is_replicate_point", "seed", "n_usable_frames", "run_dir"}
    pcols = [c for c in sam.columns if c not in skip
             and pd.api.types.is_numeric_dtype(sam[c]) and sam[c].nunique() > 2]
    rcols = [c for c in inv.columns if c.startswith("n_") and c != "n_usable_frames"
             and pd.api.types.is_numeric_dtype(inv[c])]
    if not pcols or not rcols:
        return None
    rows = []
    for p in pcols:
        best = None
        for r in rcols:
            med = df[p].median()
            hi = pd.to_numeric(df.loc[df[p] > med, r], errors="coerce").mean()
            lo = pd.to_numeric(df.loc[df[p] <= med, r], errors="coerce").mean()
            if not (np.isfinite(hi) and np.isfinite(lo)) or lo <= 0:
                continue
            fold = hi / lo
            if best is None or abs(np.log(fold)) > abs(np.log(best[1])):
                best = (r, fold)
        if best:
            rows.append((p, best[0], best[1]))
    return rows or None


def model_curves(work):
    """(label, {channel: error}) per architecture, and whether it is test data."""
    res = os.path.join(work, "results")
    got, is_test = {}, True
    for arch in ("direct", "autoregressive"):
        p = os.path.join(res, f"{arch}_metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            v = m.get("metric_1_rel_l2_model")
            if v:
                got[arch] = {c: x for c, x in zip(m["channels"], v) if x is not None}
    if len(got) == 2:
        return got, True
    got, is_test = {}, False
    for arch in ("direct", "autoregressive"):
        p = os.path.join(work, "checkpoints", f"{arch}_log.json")
        if os.path.exists(p):
            h = json.load(open(p))["history"]
            best = min(h, key=lambda e: e["val"])
            got[arch] = {c: x for c, x in zip(CHANNELS, best["val_per_channel"])}
    return (got, is_test) if len(got) == 2 else (None, False)


def rollout_curves(work):
    """(steps, {arch: error per snapshot}, pooled baseline) from 08's output.

    metric_7_rel_l2_per_snapshot is (snapshot, channel) with -1 where the
    channel had no signal; averaging the real entries gives one curve per model.
    The baseline is pooled over all snapshots, so it is drawn as a level line.
    """
    res = os.path.join(work, "results")
    series, base, steps = {}, None, None
    for arch in ("direct", "autoregressive"):
        p = os.path.join(res, f"{arch}_metrics.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        arr = np.asarray(m.get("metric_7_rel_l2_per_snapshot", []), dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            continue
        arr = np.where(arr < 0, np.nan, arr)
        with np.errstate(invalid="ignore"):
            series[arch] = np.nanmean(arr, axis=1)
        steps = np.arange(arr.shape[0])
        b = [v for v in (m.get("metric_1_rel_l2_baseline") or []) if v is not None]
        if b:
            base = float(np.mean(b))
    return (steps, series, base) if series else None


def fig_results(args):
    rast = load_rasterizer(args.scripts)
    eff = main_effects(args.work)
    curves, is_test = model_curves(args.work)
    ns_p = os.path.join(args.work, "norm_stats.json")
    ns = json.load(open(ns_p)) if os.path.exists(ns_p) else None
    if not any([eff, ns, rast, curves]):
        return "skipped fig_results: none of its four inputs were found"

    fig = plt.figure(figsize=(13.4, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.95, wspace=0.70,
                          left=0.085, right=0.975, top=0.88, bottom=0.095)

    # A --- sensitivity matrix. One bar per parameter would need a different
    # dependent variable per bar, which is unreadable; a parameter x output
    # grid states both variables on the axes instead.
    ax = fig.add_subplot(gs[0, 0])
    if eff:
        params = sorted({r[0] for r in eff})
        outs = sorted({r[1] for r in eff})
        M = np.full((len(params), len(outs)), np.nan)
        for pn, rn, fold in eff:
            M[params.index(pn), outs.index(rn)] = np.log2(fold)
        lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(outs)))
        ax.set_xticklabels([o.replace("n_", "").replace("_", " ").title() for o in outs],
                           rotation=30, ha="right", fontsize=fs(10.5))
        ax.set_yticks(range(len(params)))
        ax.set_yticklabels([p.replace("_", " ").title() for p in params], fontsize=fs(10.5))
        for i in range(len(params)):
            for j in range(len(outs)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{2**M[i, j]:.1f}×", ha="center", va="center",
                            fontsize=fs(9.5),
                            color="white" if abs(M[i, j]) > 0.6 * lim else "black")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Log$_2$ Fold Change", fontsize=fs(10.5))
        cb.ax.tick_params(labelsize=fs(9))
        ax.set_xlabel("Simulation Output", fontsize=fs(11.5))
        ax.set_ylabel("Swept Parameter", fontsize=fs(11.5))
        TITLE(ax, "A   Fold Change in Each Output\n"
                   "Across Each Parameter's Range")
    else:
        ax.text(.5, .5, "needs samples.csv + run_inventory.csv", ha="center",
                va="center", color=GREY); ax.set_axis_off()

    # B --- channel scales
    ax = fig.add_subplot(gs[0, 1])
    if ns:
        sc = [ns["stats"][c].get("std", ns["stats"][c]["scale"]) for c in CHANNELS]
        mx = [ns["stats"][c].get("max", 0.0) for c in CHANNELS]
        x = np.arange(len(CHANNELS))
        ax.bar(x, [max(v, 1e-5) for v in mx], color=[GREY if v > 0 else RED for v in mx],
               width=0.66, edgecolor="white", linewidth=1.0)
        for i, v in enumerate(mx):
            if v <= 0:
                ax.text(i, 2e-5, "Empty", rotation=90, fontsize=fs(8.5), ha="center",
                        va="bottom", color=RED, fontweight="bold")
        ax.set_yscale("log"); ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(c, c) for c in CHANNELS], fontsize=fs(10.5),
                           rotation=45, ha="right")
        ax.set_ylabel("Peak per Voxel (Log Scale)", fontsize=fs(11.5))
        nz = [v for v in mx if v > 0]
        if len(nz) > 1:
            TITLE(ax, "B   Peak Value per Voxel,\nby Channel")
            ax.set_xlabel("Channel", fontsize=fs(11.5))
    else:
        ax.text(.5, .5, "needs norm_stats.json", ha="center", va="center", color=GREY)
        ax.set_axis_off()
    ax.spines[["top", "right"]].set_visible(False)

    # C --- rasterizer mass conservation, measured live
    ax = fig.add_subplot(gs[1, 0])
    if rast:
        k1d, radius = rast.gaussian_kernel_1d(args.sigma)
        n, dx = args.grid, args.dx
        origin = -(n * dx) / 2.0 + dx / 2.0
        edge = origin
        pts = [("Domain\nCentre", (0, 0, 0)), ("50 µm\nfrom Face", (edge + 50, 0, 0)),
               ("On the\nFace", (edge, 0, 0)), ("Domain\nCorner", (edge, edge, edge))]
        now, one = [], np.ones(1, dtype=np.float32)
        for _, p in pts:
            g = rast.deposit_trilinear(np.array([list(p)], float), one, origin, dx, n)
            now.append(float(rast.blur_separable(g, k1d, radius).sum()))
        # the zero-padded blur this replaced, kept only as the comparison
        def discard(vol):
            out = vol
            for axis in (0, 1, 2):
                pad = np.pad(out, [(radius, radius) if a == axis else (0, 0)
                                   for a in range(3)], mode="constant")
                acc = np.zeros_like(out)
                for i, w in enumerate(k1d):
                    sl = [slice(None)] * 3
                    sl[axis] = slice(i, i + out.shape[axis])
                    acc += w * pad[tuple(sl)]
                out = acc
            return out
        before = []
        for _, p in pts:
            g = rast.deposit_trilinear(np.array([list(p)], float), one, origin, dx, n)
            before.append(float(discard(g).sum()))
        x = np.arange(len(pts)); w = 0.37
        ax.bar(x - w/2, before, w, label="Zero-Padded Blur", color=RED, alpha=.85)
        ax.bar(x + w/2, now, w, label="No-Flux Fold (Current)", color=GREEN)
        ax.axhline(1.0, color="#2C3E50", lw=1.2, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([p[0] for p in pts], fontsize=fs(10.5))
        ax.set_ylabel("Mass Recovered from One Cell", fontsize=fs(11.5)); ax.set_ylim(0, 1.18)
        for xi, b in zip(x, before):
            ax.text(xi - w/2, b + 0.03, f"{b:.2f}", ha="center", fontsize=fs(9.5),
                    color=RED, fontweight="bold")
        ax.legend(fontsize=fs(9), loc="lower left", framealpha=.95)
        ax.set_xlabel("Position of the Cell in the Domain", fontsize=fs(11.5))
        TITLE(ax, "C   Mass Recovered from One Cell\n"
                  "vs. Distance from the Wall")
    else:
        ax.text(.5, .5, "needs 04_rasterize.py", ha="center", va="center", color=GREY)
        ax.set_axis_off()
    ax.spines[["top", "right"]].set_visible(False)

    # D --- error against rollout step, with the parameter-blind baseline on
    # the same axes. This is the convention for a surrogate of this kind: the
    # question is whether error compounds as the model is applied repeatedly.
    # Falls back to a per-channel bar chart while only training logs exist.
    ax = fig.add_subplot(gs[1, 1])
    roll = rollout_curves(args.work)
    if roll:
        steps, series, base = roll
        for name, col in (("direct", BLUE), ("autoregressive", ORANGE)):
            if name in series:
                ax.plot(steps, series[name], color=col, lw=2.6, label=name.title())
        if base is not None:
            ax.axhline(base, color=GREY, lw=2.0, ls="--",
                       label="Parameter-Blind Mean Field")
        ax.set_xlabel("Rollout Step (3 h per Step)", fontsize=fs(11.5))
        ax.set_ylabel("Relative L2 Error", fontsize=fs(11.5))
        ax.legend(fontsize=fs(10), loc="upper left")
        TITLE(ax, "D   Relative L2 Error vs.\nRollout Step")
    elif curves:
        chans = [c for c in CHANNELS
                 if c in curves["direct"] and c in curves["autoregressive"]]
        x = np.arange(len(chans)); w = 0.38
        ax.bar(x - w/2, [curves["direct"][c] for c in chans], w, label="Direct",
               color=BLUE, edgecolor="white", linewidth=1.0)
        ax.bar(x + w/2, [curves["autoregressive"][c] for c in chans], w,
               label="Autoregressive", color=ORANGE, edgecolor="white", linewidth=1.0)
        ax.set_yscale("log"); ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(c, c) for c in chans], fontsize=fs(10.5),
                           rotation=45, ha="right")
        ax.set_xlabel("Channel", fontsize=fs(11.5))
        ax.set_ylabel("Validation Error, Normalized", fontsize=fs(11.5))
        ax.legend(fontsize=fs(10), loc="upper left")
        TITLE(ax, "D   Validation Error by Channel,\nTwo Architectures")
        ax.text(0.5, -0.42, "From training logs; the test set is not scored yet",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=fs(9), style="italic")
    else:
        ax.text(.5, .5, "needs results/*_metrics.json\nor checkpoints/*_log.json",
                ha="center", va="center", color=GREY); ax.set_axis_off()
    ax.spines[["top", "right"]].set_visible(False)

    out = os.path.join(args.out_dir, "fig_results.png")
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    return (f"wrote {out}  (panel D from "
            f"{'results/*_metrics.json' if is_test else 'checkpoints/*_log.json'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/scratch/sl323/dl_surrogate")
    ap.add_argument("--scripts", default="/projects/mk182/sl323/dl_surrogate/scripts")
    ap.add_argument("--parameters",
                    default="/projects/mk182/sl323/dl_surrogate/parameters.yaml")
    ap.add_argument("--out-dir", default="fig")
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--dx", type=float, default=20.0)
    ap.add_argument("--sigma", type=float, default=1.5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"work    {args.work}\nscripts {args.scripts}\nout     {args.out_dir}\n")
    for fn in (fig_design, fig_results):
        print(" ", fn(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())