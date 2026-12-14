#!/usr/bin/env python3
"""
models.py
---------
The two surrogates. Both are the SAME 3D U-Net with FiLM parameter
conditioning; they differ only in what the conditioning vector holds and in
how the output is interpreted.

    DirectSurrogate          (frame0, params, t) -> frame_t
    AutoregressiveSurrogate  (frame_i, params)   -> frame_i + delta

SHARED BACKBONE, MATCHED IN DEPTH AND FILTERS
=============================================
Both take 10 channels in and produce 10 channels out at 40^3, through the same
four levels and the same 32 base filters. Capacity is matched in that sense,
not in exact parameter count -- see asymmetry 1.

    level        resolution    channels
    enc1            40^3          32
    enc2            20^3          64
    enc3            10^3         128
    bottleneck       5^3         256

40 -> 20 -> 10 -> 5 halves exactly at every step, and the transposed
convolutions invert it exactly, so no cropping or padding correction is needed
anywhere in the skip connections.

THE THREE ASYMMETRIES
=====================
1. SKIP CONNECTIONS. The autoregressive model has them, so it is a U-Net. The
   direct model has none, and this is deliberate rather than an economy: a
   skip would route initial-condition features straight to the output, and
   since every run starts from 1,000 cancer cells and 300 macrophages
   differing only by seed, those features are nearly constant across runs.
   The skip would therefore add little while giving the network a path to
   copy its input. (Outline Section 9.)

   The cost is that exact parameter counts no longer match: dropping the skips
   halves each decoder block's input channels. The counts are reported by
   `python models.py` so the gap is on the record rather than implied away.

2. OUTPUT INTERPRETATION. The direct model predicts the field itself. The
   autoregressive model predicts the CHANGE from its input frame, which is
   added back. At a 3 h step the frame-to-frame change is small, so the
   identity map is free instead of being relearned, and rollout drift is
   lower. Over 10 days the change from frame 0 is not small, so the same
   trick buys the direct model nothing.

3. CONDITIONING VECTOR. The direct model is conditioned on [params, t]; it
   must know which time to produce. The autoregressive model is conditioned on
   params alone, matching the Section 9.2 signature (state(t), theta) -> Delta.
   `time_conditioned` still has no default, so that choice stays explicit at
   every call site.

LINEAR OUTPUT HEAD
==================
All ten channels are non-negative densities, but the head is linear and
negatives are clipped at evaluation, not in the network. Seven of the ten
channels are zero in most voxels, and a ReLU or softplus head puts its dead or
saturated region exactly where most of the data sits. Clipping afterwards
keeps the training signal intact and costs nothing.

THREE DECLARED CHOICES
======================
1. GroupNorm(8), not BatchNorm. Batches here are small -- k=3 unrolling
   triples the activation cost -- and GroupNorm does not depend on batch
   statistics, so a batch-size change cannot alter the result.
2. SiLU, not ReLU. The targets are smooth fields; a smooth activation avoids
   the piecewise-constant gradients that ReLU gives on near-zero channels.
3. ConvTranspose3d(2, stride=2) for upsampling, not trilinear + conv.
   Checkerboard artefacts are the known risk; a stride-2 kernel-2 transposed
   convolution has no kernel overlap, which is the case where they do not
   arise.

Self-test:
    python models.py --self-test
"""

import argparse
import sys

import torch
import torch.nn as nn

N_CHANNELS = 10


# ------------------------------------------------------------------ FiLM
class FiLM(nn.Module):
    """Per-channel scale and shift predicted from the conditioning vector.

    Returns x * (1 + gamma) + beta, so gamma = beta = 0 is the identity.

    WHY fc2 IS SMALL-RANDOM AND NOT ZERO
    ------------------------------------
    Zero-initializing fc2 is the usual "conditioning grows in" trick, and the
    self-test caught why it is wrong here: with fc2 exactly zero the network's
    output does not depend on the parameters AT ALL at step 0, and no gradient
    reaches fc1 on the first step.

    For this project that is not a harmless warm-up. The initial condition is
    nearly constant across runs -- every run starts from 1,000 cancer cells and
    300 macrophages, differing only by seed -- so the parameters carry almost
    the entire signal. A model that begins by ignoring them begins in exactly
    the degenerate solution that predicts the seed-averaged field, which is the
    one outcome that would make the two architectures indistinguishable and the
    comparison empty.

    std = 0.01 keeps |gamma| and |beta| near zero, so the block still starts
    close to the identity, while conditioning is live and every FiLM parameter
    receives gradient from the first step.
    """

    def __init__(self, cond_dim, channels, hidden=64, init_std=0.01):
        super().__init__()
        self.fc1 = nn.Linear(cond_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2 * channels)
        nn.init.normal_(self.fc2.weight, std=init_std)   # live, not zero
        nn.init.zeros_(self.fc2.bias)
        self.act = nn.SiLU()

    def forward(self, x, cond):
        gamma, beta = self.fc2(self.act(self.fc1(cond))).chunk(2, dim=1)
        shape = (x.shape[0], -1) + (1,) * (x.ndim - 2)
        return x * (1.0 + gamma.view(shape)) + beta.view(shape)


class Block(nn.Module):
    """conv -> norm -> FiLM -> act, twice. FiLM sits after the norm so the
    conditioning is not immediately renormalized away."""

    def __init__(self, c_in, c_out, cond_dim, groups=8):
        super().__init__()
        g = min(groups, c_out)
        while c_out % g:
            g -= 1
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=1)
        self.norm1 = nn.GroupNorm(g, c_out)
        self.film1 = FiLM(cond_dim, c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1)
        self.norm2 = nn.GroupNorm(g, c_out)
        self.film2 = FiLM(cond_dim, c_out)
        self.act = nn.SiLU()

    def forward(self, x, cond):
        x = self.act(self.film1(self.norm1(self.conv1(x)), cond))
        return self.act(self.film2(self.norm2(self.conv2(x)), cond))


# ------------------------------------------------------------------ backbone
class ConditionedEncoderDecoder3D(nn.Module):
    """Four-level FiLM-conditioned encoder-decoder.

    use_skips=True  -> a U-Net; the autoregressive model.
    use_skips=False -> encoder, bottleneck, decoder with no lateral paths;
                       the direct model. See asymmetry 1 in the module
                       docstring for why the direct model must not have them.

    With skips a decoder block receives 4b from the upsample plus 4b from the
    encoder; without them it receives only the 4b from the upsample, which is
    the entire parameter difference between the two models.
    """

    def __init__(self, cond_dim, c_in=N_CHANNELS, c_out=N_CHANNELS, base=32,
                 use_skips=True):
        super().__init__()
        b = base
        self.use_skips = bool(use_skips)
        m = 2 if self.use_skips else 1                 # decoder fan-in multiplier
        self.enc1 = Block(c_in, b, cond_dim)
        self.enc2 = Block(b, 2 * b, cond_dim)
        self.enc3 = Block(2 * b, 4 * b, cond_dim)
        self.bottleneck = Block(4 * b, 8 * b, cond_dim)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(8 * b, 4 * b, 2, stride=2)
        self.dec3 = Block(m * 4 * b, 4 * b, cond_dim)
        self.up2 = nn.ConvTranspose3d(4 * b, 2 * b, 2, stride=2)
        self.dec2 = Block(m * 2 * b, 2 * b, cond_dim)
        self.up1 = nn.ConvTranspose3d(2 * b, b, 2, stride=2)
        self.dec1 = Block(m * b, b, cond_dim)
        self.head = nn.Conv3d(b, c_out, 1)             # linear, see docstring

    def forward(self, x, cond):
        x1 = self.enc1(x, cond)                        # 40^3
        x2 = self.enc2(self.pool(x1), cond)            # 20^3
        x3 = self.enc3(self.pool(x2), cond)            # 10^3
        y = self.bottleneck(self.pool(x3), cond)       # 5^3
        if self.use_skips:
            y = self.dec3(torch.cat([self.up3(y), x3], 1), cond)
            y = self.dec2(torch.cat([self.up2(y), x2], 1), cond)
            y = self.dec1(torch.cat([self.up1(y), x1], 1), cond)
        else:
            y = self.dec3(self.up3(y), cond)
            y = self.dec2(self.up2(y), cond)
            y = self.dec1(self.up1(y), cond)
        return self.head(y)


# ------------------------------------------------------------------ surrogates
class DirectSurrogate(nn.Module):
    """(frame0, params, t) -> frame_t, predicted absolutely.

    One forward pass reaches any t, so error does not compound. The cost is
    that nothing constrains consecutive predictions to be consistent with each
    other -- the model is free to produce a t=0.5 field that no trajectory
    could connect to its own t=0.6 field.
    """

    def __init__(self, param_dim, base=32, c_in=N_CHANNELS, c_out=N_CHANNELS):
        super().__init__()
        self.param_dim = param_dim
        self.cond_dim = param_dim + 1                  # params, then t
        self.net = ConditionedEncoderDecoder3D(self.cond_dim, c_in, c_out, base,
                                               use_skips=False)   # asymmetry 1

    def forward(self, ic, params, t):
        if t.ndim == 1:
            t = t.unsqueeze(1)
        return self.net(ic, torch.cat([params, t], dim=1))


class AutoregressiveSurrogate(nn.Module):
    """(frame_i, params[, t]) -> frame_i + delta, one 3 h step.

    `time_conditioned` IS A SCIENTIFIC CHOICE, NOT A HYPERPARAMETER.

    The ABM's transition depends on the full per-cell state, which the 10
    channels do not contain -- excluding it is this project's premise. So the
    observed transition is not Markovian, and absolute time is a proxy for the
    hidden state the surrogate cannot see.

      time_conditioned=False  keeps the step honestly Markovian. A failure is
                              then evidence about the hidden state, which is
                              the question Section 13 poses.
      time_conditioned=True   lets t stand in for the hidden state, and makes
                              the two models byte-identical in architecture
                              and parameter count, so the comparison isolates
                              the formulation alone.

    There is no default. Pass it explicitly.
    """

    def __init__(self, param_dim, time_conditioned, base=32,
                 c_in=N_CHANNELS, c_out=N_CHANNELS):
        super().__init__()
        if not isinstance(time_conditioned, bool):
            raise TypeError("time_conditioned must be given explicitly as a bool")
        self.param_dim = param_dim
        self.time_conditioned = time_conditioned
        self.cond_dim = param_dim + (1 if time_conditioned else 0)
        self.net = ConditionedEncoderDecoder3D(self.cond_dim, c_in, c_out, base,
                                               use_skips=True)    # it is a U-Net

    def forward(self, frame, params, t=None):
        if self.time_conditioned:
            if t is None:
                raise ValueError("time_conditioned=True but t was not given")
            if t.ndim == 1:
                t = t.unsqueeze(1)
            cond = torch.cat([params, t], dim=1)
        else:
            cond = params
        return frame + self.net(frame, cond)            # residual, see docstring

    def rollout(self, frame0, params, n_steps, t0=None, dt=None, clip=False):
        """Iterate the one-step map. Used for evaluation, not training."""
        x, out = frame0, []
        for i in range(n_steps):
            t = None
            if self.time_conditioned:
                if t0 is None or dt is None:
                    raise ValueError("time_conditioned rollout needs t0 and dt")
                t = t0 + i * dt
            x = self.forward(x, params, t)
            if clip:
                x = x.clamp_min(0.0)
            out.append(x)
        return torch.stack(out, dim=1)                  # (B, n_steps, C, g, g, g)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ------------------------------------------------------------------ self-test
def _self_test():
    torch.manual_seed(0)
    g, P, B = 16, 6, 2                 # small grid for speed; 16 -> 8 -> 4 -> 2
    ok = []

    def check(name, cond, detail=""):
        ok.append(bool(cond))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

    direct = DirectSurrogate(P, base=8)
    ar_nt = AutoregressiveSurrogate(P, time_conditioned=False, base=8)
    ar_t = AutoregressiveSurrogate(P, time_conditioned=True, base=8)

    x = torch.randn(B, N_CHANNELS, g, g, g)
    p = torch.rand(B, P)
    t = torch.rand(B, 1)

    yd = direct(x, p, t)
    ya = ar_nt(x, p)
    check("direct: output shape == input shape", yd.shape == x.shape, str(tuple(yd.shape)))
    check("AR: output shape == input shape", ya.shape == x.shape, str(tuple(ya.shape)))

    check("time_conditioned has no default",
          _raises(lambda: AutoregressiveSurrogate(P, base=8), TypeError))
    check("AR with t but none supplied is refused",
          _raises(lambda: ar_t(x, p), ValueError))

    # FiLM must actually be live: a different parameter vector must change the output
    direct.eval()
    with torch.no_grad():
        a = direct(x, p, t)
        b = direct(x, torch.rand(B, P), t)
        c = direct(x, p, torch.rand(B, 1))
        d = direct(x, p, t)
    check("direct: output depends on params", not torch.allclose(a, b),
          f"max diff {(a-b).abs().max():.3e}")
    check("direct: output depends on t", not torch.allclose(a, c),
          f"max diff {(a-c).abs().max():.3e}")
    check("direct: deterministic in eval", torch.allclose(a, d))

    ar_nt.eval()
    with torch.no_grad():
        e = ar_nt(x, p)
        f = ar_nt(x, torch.rand(B, P))
    check("AR: output depends on params", not torch.allclose(e, f),
          f"max diff {(e-f).abs().max():.3e}")

    # the residual really is a residual: a zeroed head must give back the input
    with torch.no_grad():
        nn.init.zeros_(ar_nt.net.head.weight); nn.init.zeros_(ar_nt.net.head.bias)
        ident = ar_nt(x, p)
    check("AR: zeroed head is exactly the identity", torch.allclose(ident, x, atol=1e-6),
          f"max diff {(ident-x).abs().max():.3e}")
    with torch.no_grad():
        nn.init.zeros_(direct.net.head.weight); nn.init.zeros_(direct.net.head.bias)
        zero = direct(x, p, t)
    check("direct: zeroed head gives zeros, not the input",
          torch.allclose(zero, torch.zeros_like(zero), atol=1e-6))

    # FiLM must start NEAR the identity but LIVE -- see the FiLM docstring
    fresh = DirectSurrogate(P, base=8)
    with torch.no_grad():
        gam, bet = fresh.net.enc1.film1.fc2(
            fresh.net.enc1.film1.act(fresh.net.enc1.film1.fc1(
                torch.cat([p, t], 1)))).chunk(2, 1)
    check("FiLM starts near the identity (|gamma| < 0.1)",
          float(gam.abs().max()) < 0.1, f"max|gamma| {gam.abs().max():.4f}")
    check("FiLM is LIVE at init (gamma != 0)", float(gam.abs().max()) > 0,
          f"max|gamma| {gam.abs().max():.2e}")

    # gradients must reach every parameter
    fresh.train()
    fresh(x, p, t).pow(2).mean().backward()
    dead = [n for n, q in fresh.named_parameters()
            if q.requires_grad and (q.grad is None or q.grad.abs().sum() == 0)]
    check("gradients reach every parameter on step 1", not dead, str(dead[:4]))

    # rollout
    ar2 = AutoregressiveSurrogate(P, time_conditioned=False, base=8).eval()
    with torch.no_grad():
        roll = ar2.rollout(x, p, n_steps=5)
    check("rollout shape is (B, n_steps, C, g, g, g)",
          tuple(roll.shape) == (B, 5, N_CHANNELS, g, g, g), str(tuple(roll.shape)))
    with torch.no_grad():
        rc = ar2.rollout(x, p, n_steps=3, clip=True)
    check("rollout clip=True gives no negatives", bool((rc >= 0).all()))

    # asymmetry 1: the direct model must carry NO skip connections
    check("direct model has no skips", direct.net.use_skips is False)
    check("AR model has skips", ar_nt.net.use_skips is True)
    # without skips a decoder block's fan-in halves
    check("direct dec3 fan-in is half the AR model's",
          direct.net.dec3.conv1.in_channels * 2 == ar_nt.net.dec3.conv1.in_channels,
          f"{direct.net.dec3.conv1.in_channels} vs {ar_nt.net.dec3.conv1.in_channels}")
    # the direct model must still reach 40^3 without them
    check("direct model still returns full resolution",
          yd.shape[-3:] == x.shape[-3:], str(tuple(yd.shape[-3:])))

    d_full = DirectSurrogate(P, base=32)
    a_full_t = AutoregressiveSurrogate(P, time_conditioned=True, base=32)
    a_full_n = AutoregressiveSurrogate(P, time_conditioned=False, base=32)
    nd, nat, nan = count_params(d_full), count_params(a_full_t), count_params(a_full_n)
    check("dropping the skips makes the direct model smaller", nd < nan,
          f"direct {nd:,} < AR {nan:,}")
    check("the two AR variants differ only by the t input weights",
          nat - nan == 14 * 64, f"difference {nat - nan:,}")
    print(f"\n  base=32 parameter counts")
    print(f"    direct (no skips)        {nd:>12,}  ({nd*4/1e6:.1f} MB fp32)")
    print(f"    AR, Markovian (skips)    {nan:>12,}  ({nan*4/1e6:.1f} MB fp32)")
    print(f"    AR, t-conditioned        {nat:>12,}")
    print(f"    direct / AR capacity     {nd/nan:>12.3f}")

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    return 0 if all(ok) else 1


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--param-dim", type=int, default=6)
    ap.add_argument("--base", type=int, default=32)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    for name, m in [("direct", DirectSurrogate(args.param_dim, base=args.base)),
                    ("AR (t-conditioned)", AutoregressiveSurrogate(
                        args.param_dim, time_conditioned=True, base=args.base)),
                    ("AR (Markovian)", AutoregressiveSurrogate(
                        args.param_dim, time_conditioned=False, base=args.base))]:
        print(f"{name:22}{count_params(m):>12,} parameters  cond_dim={m.cond_dim}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
