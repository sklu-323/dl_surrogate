#!/usr/bin/env python3
"""
07_train.py
-----------
Trains one of the two surrogates. Run it twice, once per architecture.

    python 07_train.py --arch direct ...
    python 07_train.py --arch autoregressive ...

WHAT EACH ARCHITECTURE OPTIMIZES
================================
direct          MSE( model(frame0, theta, t),  frame_t )
                One forward pass per sample. No compounding, so a measured
                error at t is the model's error rather than an artifact.

autoregressive  k-step UNROLLED MSE. Starting from frame_i, the model is
                applied k times, each time to ITS OWN previous output, and
                every intermediate is scored against the true frame:

                    x <- frame_i
                    for j in 1..k:  x <- model(x, theta);  loss += MSE(x, frame_{i+j})

                Backpropagation runs through all k steps. This is the single
                most important implementation detail for this architecture
                (outline Section 9.2). Training one-step only and rolling out
                80 steps at evaluation drifts, because a one-step model only
                ever sees true frames as input while at inference it reads its
                own prediction from step two onward. k=3 is a stated design
                choice; the one-step-versus-three-step comparison is out of
                scope (Section 12).

                The test `AR loop feeds its own output, not the true frame`
                exists because teacher forcing here would be invisible: the
                loss would still fall, the model would still look trained, and
                it would drift at evaluation exactly as an un-unrolled model
                does.

LOSS IS COMPUTED IN NORMALIZED SPACE
====================================
Targets are divided by the frozen per-channel scales from norm_stats.json, so
the ten channels contribute comparably. Unnormalized, the measured peaks make
the loss about 85% oxygen and 0.004% all seven agent channels together.

Channels that are empty across training keep scale 1.0 and an all-zero target.
They are NOT masked out: predicting zero for them is correct, and per-channel
losses are logged so a channel contributing nothing is visible.

THE CHECKPOINT CARRIES ITS OWN NORMALIZATION
============================================
Every checkpoint stores the channel scales, the design_id, the parameter names
and bounds, and the architecture flags. 08_evaluate rebuilds the model and
un-normalizes from the checkpoint alone, so a checkpoint cannot be scored
against a different normalization than it was trained under.

HYPERPARAMETERS ARE DECLARED, NOT TUNED
=======================================
None of the defaults below have been tuned on this data; there is no budget
for a sweep in a solo three-week project and the outline does not specify any
of them. They are conventional choices for a 3D conditional field regressor,
printed in full at the start of every run so a log proves which version ran.

    AdamW, lr 2e-4, weight decay 1e-5
    cosine decay to 5% of lr, with a 500-step linear warmup
    gradient clipping at norm 1.0
    bfloat16 autocast where supported, otherwise float32
    batch 8 direct / 4 autoregressive -- the k=3 unroll triples activations

bfloat16 rather than float16 is deliberate: the autoregressive model adds a
residual k times, and float16 accumulation over a chain is where overflow
would appear. float16 is available with --amp fp16 but is not the default.

Self-test (no cluster, no real data, CPU, a few seconds):
    python 07_train.py --self-test
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import (CHANNELS, N_CHANNELS, RunStore, DirectDataset,       # noqa: E402
                     AutoregressiveDataset)
from models import DirectSurrogate, AutoregressiveSurrogate, count_params  # noqa: E402


# ------------------------------------------------------------------ loss
def direct_loss(model, batch, device):
    """Returns (scalar loss, per-channel loss (C,))."""
    ic = batch["ic"].to(device, non_blocking=True)
    target = batch["target"].to(device, non_blocking=True)
    params = batch["params"].to(device, non_blocking=True)
    t = batch["t"].to(device, non_blocking=True)
    pred = model(ic, params, t)
    se = (pred - target) ** 2
    return se.mean(), se.mean(dim=(0, 2, 3, 4)).detach()


def autoregressive_loss(model, batch, device, k):
    """k-step unrolled MSE. Feeds the model ITS OWN output at every step."""
    seq = batch["seq"].to(device, non_blocking=True)        # (B, k+1, C, g, g, g)
    params = batch["params"].to(device, non_blocking=True)
    if seq.shape[1] < k + 1:
        raise ValueError(f"need {k+1} frames for k={k}, got {seq.shape[1]}")
    x = seq[:, 0]
    total = 0.0
    per_ch = torch.zeros(N_CHANNELS, device=device)
    for j in range(1, k + 1):
        x = model(x, params)                               # own output, not seq[:, j-1]
        se = (x - seq[:, j]) ** 2
        total = total + se.mean()
        per_ch = per_ch + se.mean(dim=(0, 2, 3, 4)).detach()
    return total / k, per_ch / k


# ------------------------------------------------------------------ schedule
def lr_at(step, total_steps, base_lr, warmup=500, floor_frac=0.05):
    # A fixed 500-step warmup is 0.3% of a real run (4,000 steps x 40 epochs) but
    # longer than a short one, and then the learning rate never leaves warmup and
    # the model appears not to learn for no visible reason. Cap it at 5% of the
    # schedule so a smoke test or a small --train-batches still trains.
    warmup = max(1, min(warmup, total_steps // 20))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total_steps - warmup)
    p = min(1.0, max(0.0, p))
    return base_lr * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * p)))


# ------------------------------------------------------------------ one epoch
def run_epoch(model, loader, device, arch, k, opt=None, scaler=None,
              amp_dtype=None, base_lr=None, total_steps=None, step0=0,
              clip=1.0, max_batches=None):
    """Trains if opt is given, else evaluates. Returns (loss, per-channel, steps)."""
    train = opt is not None
    model.train(train)
    agg, agg_ch, n = 0.0, torch.zeros(N_CHANNELS, device=device), 0
    step = step0
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        if train:
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step, total_steps, base_lr)
        ctx = (torch.autocast(device_type=device.type, dtype=amp_dtype)
               if amp_dtype is not None else _null())
        with ctx:
            if arch == "direct":
                loss, per_ch = direct_loss(model, batch, device)
            else:
                loss, per_ch = autoregressive_loss(model, batch, device, k)
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
            step += 1
        agg += float(loss.detach()); agg_ch += per_ch; n += 1
    if n == 0:
        raise ValueError("loader produced no batches")
    return agg / n, (agg_ch / n).cpu().numpy(), step


class _null:
    def __enter__(self): return None
    def __exit__(self, *a): return False


# ------------------------------------------------------------------ main
def build_model(arch, param_dim, base, ar_time_conditioned):
    if arch == "direct":
        return DirectSurrogate(param_dim, base=base)
    return AutoregressiveSurrogate(param_dim, time_conditioned=ar_time_conditioned,
                                   base=base)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arch", choices=["direct", "autoregressive"])
    ap.add_argument("--samples"); ap.add_argument("--tensor-dir")
    ap.add_argument("--problem"); ap.add_argument("--norm-stats")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--tag", default="", help="Appended to the checkpoint name.")
    ap.add_argument("--k", type=int, default=3, help="Unroll depth. Section 9.2 fixes 3.")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--ar-time-conditioned", action="store_true",
                    help="Give the autoregressive model t. Section 9.2's signature "
                         "does NOT, so this is off by default.")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Default 8 direct / 4 autoregressive.")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--amp", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="Permit CPU training even with a GPU allocated. Only for "
                         "a deliberate CPU run; see the guard below.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="0 is intended: the data is already resident in RAM.")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="Stop cleanly after this much wall-clock.")
    ap.add_argument("--train-batches", type=int, default=None,
                    help="Cap batches per epoch. For smoke tests only.")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    for req in ("arch", "samples", "tensor_dir", "problem", "norm_stats"):
        if getattr(args, req) in (None, ""):
            ap.error(f"--{req.replace('_','-')} is required (or use --self-test)")

    bs = args.batch_size or (8 if args.arch == "direct" else 4)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # A CPU-only torch build in a GPU job is silent: nvidia-smi prints the card,
    # SLURM bills the GPU, and training runs ~60x slower until --max-hours cuts
    # it off mid-schedule. Refuse in the first second instead.
    if device.type == "cpu" and not args.allow_cpu and (
            os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("SLURM_JOB_GPUS")):
        raise SystemExit(
            "REFUSING TO TRAIN: this job holds a GPU "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}) but "
            "torch.cuda.is_available() is False, so the torch build in this "
            "environment is CPU-only.\n"
            "  check:   python -c \"import torch; print(torch.__version__, "
            "torch.version.cuda)\"\n"
            "  a CPU-only build prints a version with no +cuNNN suffix and None "
            "for torch.version.cuda.\n"
            "  fix:     install a CUDA build of torch in this env, then resubmit.\n"
            "  override: --allow-cpu, only if you mean to train on CPU.")

    amp_dtype, scaler = None, None
    if args.amp != "off" and device.type == "cuda":
        if args.amp == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif args.amp == "fp16":
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")
        else:
            print("bf16 unsupported on this device; running in float32")

    # ---- the log must prove which version ran -----------------------------
    print("=" * 72)
    print(f"07_train.py  arch={args.arch}")
    print("=" * 72)
    for key in ("arch", "k", "base", "ar_time_conditioned", "epochs", "lr",
                "weight_decay", "clip", "amp", "seed", "num_workers",
                "samples", "tensor_dir", "problem", "norm_stats", "out_dir",
                "tag", "max_hours", "train_batches"):
        print(f"  {key:22}{getattr(args, key)}")
    print(f"  {'batch_size':22}{bs}" + ("  (default for this arch)"
                                        if args.batch_size is None else ""))
    print(f"  {'device':22}{device}  amp={amp_dtype}")
    if args.arch == "autoregressive" and args.ar_time_conditioned:
        print("  NOTE: t is being supplied to the autoregressive model, which is "
              "NOT the Section 9.2 signature.")
    print()

    os.makedirs(args.out_dir, exist_ok=True)

    print("loading train split into RAM")
    tr = RunStore(args.samples, args.tensor_dir, args.problem, args.norm_stats,
                  splits=("train",))
    print("loading val split into RAM")
    va = RunStore(args.samples, args.tensor_dir, args.problem, args.norm_stats,
                  splits=("val",), snap_max=tr.snap_max)
    if va.param_names != tr.param_names:
        raise ValueError("train and val disagree on parameter names")

    if args.arch == "direct":
        ds_tr, ds_va = DirectDataset(tr), DirectDataset(va)
        extra = {}
    else:
        ds_tr, ds_va = (AutoregressiveDataset(tr, k=args.k),
                        AutoregressiveDataset(va, k=args.k))
        extra = {"dropped_nonconsecutive_train": ds_tr.n_dropped_nonconsecutive,
                 "dropped_nonconsecutive_val": ds_va.n_dropped_nonconsecutive}
        print(f"  windows dropped as non-consecutive: "
              f"train {ds_tr.n_dropped_nonconsecutive}, val {ds_va.n_dropped_nonconsecutive}")
    print(f"  train samples {len(ds_tr):,}   val samples {len(ds_va):,}")

    from torch.utils.data import DataLoader
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, drop_last=True,
                       num_workers=args.num_workers)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False,
                       num_workers=args.num_workers)

    model = build_model(args.arch, tr.param_dim, args.base,
                        args.ar_time_conditioned).to(device)
    print(f"  parameters {count_params(model):,}  cond_dim={model.cond_dim}  "
          f"skips={model.net.use_skips}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    per_epoch = args.train_batches or len(dl_tr)
    total_steps = max(1, per_epoch * args.epochs)

    name = f"{args.arch}{('_' + args.tag) if args.tag else ''}"
    ckpt_path = os.path.join(args.out_dir, f"{name}_best.pt")
    log_path = os.path.join(args.out_dir, f"{name}_log.json")
    history, best, step, t0 = [], float("inf"), 0, time.time()

    print(f"\n{'epoch':>6}{'train':>13}{'val':>13}{'lr':>11}{'min':>8}")
    for ep in range(args.epochs):
        trl, trc, step = run_epoch(model, dl_tr, device, args.arch, args.k, opt=opt,
                                   scaler=scaler, amp_dtype=amp_dtype,
                                   base_lr=args.lr, total_steps=total_steps,
                                   step0=step, clip=args.clip,
                                   max_batches=args.train_batches)
        with torch.no_grad():
            val, vac, _ = run_epoch(model, dl_va, device, args.arch, args.k,
                                    amp_dtype=amp_dtype)
        mins = (time.time() - t0) / 60
        cur_lr = lr_at(step, total_steps, args.lr)
        print(f"{ep:>6}{trl:>13.6g}{val:>13.6g}{cur_lr:>11.3g}{mins:>8.1f}"
              + ("  *" if val < best else ""))
        history.append({"epoch": ep, "train": trl, "val": val, "lr": cur_lr,
                        "minutes": round(mins, 2),
                        "train_per_channel": trc.tolist(),
                        "val_per_channel": vac.tolist()})
        if val < best:
            best = val
            torch.save({
                "arch": args.arch, "state_dict": model.state_dict(),
                "param_dim": tr.param_dim, "param_names": tr.param_names,
                "base": args.base, "k": args.k,
                "ar_time_conditioned": bool(args.ar_time_conditioned),
                "use_skips": bool(model.net.use_skips),
                "channels": CHANNELS,
                "channel_scales": tr.scales.tolist(),   # evaluate un-normalizes from this
                "design_id": tr.encoder.design_id,
                "snap_max": tr.snap_max, "grid": tr.grid,
                "epoch": ep, "val_loss": val, "seed": args.seed,
                "args": vars(args), **extra,
            }, ckpt_path)
        with open(log_path, "w") as fh:
            json.dump({"name": name, "best_val": best, "history": history,
                       "design_id": tr.encoder.design_id, **extra}, fh, indent=2)
        if args.max_hours and (time.time() - t0) / 3600 >= args.max_hours:
            print(f"stopping: reached --max-hours {args.max_hours}")
            break

    print(f"\nbest val {best:.6g}")
    print(f"\n{'channel':<22}{'val MSE (normalized)':>22}")
    for c, ch in enumerate(CHANNELS):
        print(f"{ch:<22}{history[-1]['val_per_channel'][c]:>22.4g}")
    print(f"\nwrote {ckpt_path}\nwrote {log_path}")
    return 0


# ------------------------------------------------------------------ self-test
def _self_test():
    import tempfile, shutil
    import pandas as pd
    from torch.utils.data import DataLoader

    tmp = tempfile.mkdtemp()
    try:
        g, P, T, R = 8, 3, 7, 4
        tdir = os.path.join(tmp, "tensors"); os.makedirs(tdir)
        rng = np.random.default_rng(0)
        rows = []
        for r in range(R):
            rid = f"run_{r:05d}"
            # a smooth parameter-dependent drift, so the task is learnable
            a = 0.2 + 0.6 * (r / max(1, R - 1))
            arr = np.zeros((T, N_CHANNELS, g, g, g), dtype=np.float16)
            bump = rng.normal(size=(N_CHANNELS, g, g, g)).astype(np.float32)
            for f in range(T):
                arr[f] = (bump * (1.0 + a * f)).astype(np.float16)
            np.save(os.path.join(tdir, f"{rid}.npy"), arr)
            with open(os.path.join(tdir, f"{rid}.json"), "w") as fh:
                json.dump({"run_id": rid, "channels": CHANNELS, "grid": g,
                           "shape": [T, N_CHANNELS, g, g, g],
                           "snapshot_indices": list(range(T))}, fh)
            rows.append({"run_id": rid, "design_id": "T", "split":
                         "train" if r < R - 1 else "val",
                         "pa": 10 ** (-4 + 2 * a), "pb": a, "pc": 1 - a})
        pd.DataFrame(rows).to_csv(os.path.join(tmp, "samples.csv"), index=False)
        with open(os.path.join(tmp, "problem.json"), "w") as fh:
            json.dump({"design_id": "T",
                       "scales": {"pa": "log", "pb": "linear", "pc": "linear"},
                       "problem": {"num_vars": P, "names": ["pa", "pb", "pc"],
                                   "bounds": [[-4.0, -2.0], [0.0, 1.0], [0.0, 1.0]]}}, fh)
        with open(os.path.join(tmp, "norm_stats.json"), "w") as fh:
            json.dump({"design_id": "T", "channels": CHANNELS,
                       "stats": {c: {"scale": 1.0} for c in CHANNELS}}, fh)

        store = RunStore(os.path.join(tmp, "samples.csv"), tdir,
                         os.path.join(tmp, "problem.json"),
                         os.path.join(tmp, "norm_stats.json"),
                         splits=("train",), verbose=False)
        dev = torch.device("cpu")
        ok = []

        def check(name, cond, detail=""):
            ok.append(bool(cond))
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

        # ---- the loss that must not be teacher-forced ---------------------
        class Spy(nn.Module):
            """Records what it was called with and returns input + 1."""
            def __init__(s):
                super().__init__(); s.calls = []
                s.w = nn.Parameter(torch.zeros(1))
            def forward(s, x, params, t=None):
                s.calls.append(x.detach().clone())
                return x + 1.0 + s.w
        spy = Spy()
        seq = torch.zeros(1, 4, N_CHANNELS, g, g, g)
        for j in range(4):
            seq[0, j] = j * 10.0                     # true frames 0, 10, 20, 30
        autoregressive_loss(spy, {"seq": seq, "params": torch.zeros(1, P)}, dev, k=3)
        check("AR loop makes exactly k forward passes", len(spy.calls) == 3,
              f"{len(spy.calls)} calls")
        check("AR call 1 receives the true frame 0",
              abs(float(spy.calls[0].mean()) - 0.0) < 1e-6,
              f"{float(spy.calls[0].mean()):.2f}")
        # Spy returns input+1, so its own chain is 0 -> 1 -> 2. Teacher forcing
        # would instead hand it the true frames 10 and 20.
        check("AR call 2 receives its OWN output (1.0), not the true frame (10.0)",
              abs(float(spy.calls[1].mean()) - 1.0) < 1e-6,
              f"{float(spy.calls[1].mean()):.2f}")
        check("AR call 3 receives its OWN output (2.0), not the true frame (20.0)",
              abs(float(spy.calls[2].mean()) - 2.0) < 1e-6,
              f"{float(spy.calls[2].mean()):.2f}")

        # ---- the loss value itself ---------------------------------------
        # chain gives 1, 2, 3 against truth 10, 20, 30 -> MSE 81, 324, 729
        loss, per_ch = autoregressive_loss(
            spy, {"seq": seq, "params": torch.zeros(1, P)}, dev, k=3)
        lv = float(loss.detach())
        check("AR loss is the mean over the k steps",
              abs(lv - (81 + 324 + 729) / 3) < 1e-3, f"{lv:.2f}")
        check("AR per-channel loss has one entry per channel",
              per_ch.shape == (N_CHANNELS,), str(tuple(per_ch.shape)))

        # ---- gradients flow through the whole chain ----------------------
        spy2 = Spy()
        l2, _ = autoregressive_loss(spy2, {"seq": seq, "params": torch.zeros(1, P)},
                                    dev, k=3)
        l2.backward()
        check("gradient flows back through all k steps",
              spy2.w.grad is not None and float(spy2.w.grad.abs()) > 0,
              f"grad {float(spy2.w.grad):.2f}")

        # ---- both architectures actually train ---------------------------
        for arch in ("direct", "autoregressive"):
            torch.manual_seed(0)
            ds = (DirectDataset(store) if arch == "direct"
                  else AutoregressiveDataset(store, k=3))
            dl = DataLoader(ds, batch_size=2, shuffle=True, drop_last=True)
            m = build_model(arch, P, base=4, ar_time_conditioned=False).to(dev)
            o = torch.optim.AdamW(m.parameters(), lr=3e-3)
            first, last = None, None
            for ep in range(6):
                l, _, _ = run_epoch(m, dl, dev, arch, 3, opt=o, base_lr=3e-3,
                                    total_steps=60, step0=ep * 10)
                if first is None:
                    first = l
                last = l
            check(f"{arch}: loss decreases over 6 epochs", last < first,
                  f"{first:.4g} -> {last:.4g}")
            check(f"{arch}: loss is finite", math.isfinite(last), f"{last:.4g}")

        # ---- warmup and cosine schedule ----------------------------------
        check("lr warms up from near zero",
              lr_at(0, 10000, 1e-3, warmup=500) < 1e-3 * 0.01,
              f"{lr_at(0, 10000, 1e-3, warmup=500):.3e}")
        check("lr reaches base at the end of warmup",
              abs(lr_at(499, 10000, 1e-3, warmup=500) - 1e-3) < 1e-9)
        check("lr decays to the 5% floor",
              abs(lr_at(10000, 10000, 1e-3, warmup=500) - 5e-5) < 1e-9,
              f"{lr_at(10000, 10000, 1e-3, warmup=500):.3e}")
        check("lr never exceeds base",
              max(lr_at(s, 10000, 1e-3) for s in range(0, 10001, 97)) <= 1e-3 + 1e-12)

        # ---- checkpoint round-trip ---------------------------------------
        m = build_model("autoregressive", P, base=4, ar_time_conditioned=False)
        ck = {"arch": "autoregressive", "state_dict": m.state_dict(),
              "param_dim": P, "base": 4, "ar_time_conditioned": False,
              "channel_scales": store.scales.tolist(), "channels": CHANNELS}
        pth = os.path.join(tmp, "ck.pt"); torch.save(ck, pth)
        back = torch.load(pth, weights_only=False)
        m2 = build_model(back["arch"], back["param_dim"], back["base"],
                         back["ar_time_conditioned"])
        m2.load_state_dict(back["state_dict"])
        xx = torch.randn(1, N_CHANNELS, g, g, g); pp = torch.rand(1, P)
        m.eval(); m2.eval()
        with torch.no_grad():
            check("checkpoint round-trips to identical outputs",
                  torch.allclose(m(xx, pp), m2(xx, pp), atol=1e-6))
        check("checkpoint carries the channel scales",
              back["channel_scales"] == store.scales.tolist())

        print(f"\n{sum(ok)}/{len(ok)} checks passed")
        return 0 if all(ok) else 1
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
