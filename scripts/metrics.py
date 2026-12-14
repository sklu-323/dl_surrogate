#!/usr/bin/env python3
"""
metrics.py
----------
The Section 11 metrics as pure functions, so each is testable on its own.
Imported by 08_evaluate.py. Everything here operates in RAW units.

POOLED, NOT AVERAGED
====================
Relative L2 and the replicate-normalized error are both ratios, and the right
way to combine a ratio across runs is to sum numerators and sum denominators,
not to average the per-run ratios. A test run whose channel is all zero
contributes 0 to both sums and is therefore absorbed, where a per-run average
would have had to divide by zero and drop it. Accumulators here hold the two
sums; `finalize` forms the ratio once at the end.

A channel whose pooled denominator is zero across the whole test set has no
signal to be wrong about, and reports None rather than a number.
"""

import numpy as np

EPS = 0.0          # no epsilon: a zero denominator is reported, not papered over


# ------------------------------------------------------------------ relative L2
class PooledRelL2:
    """Accumulates sum((pred-true)^2) and sum(true^2) per channel."""

    def __init__(self, n_channels):
        self.num = np.zeros(n_channels, dtype=np.float64)
        self.den = np.zeros(n_channels, dtype=np.float64)

    def add(self, pred, true):
        """pred, true: (..., C, g, g, g) in raw units, matching shapes."""
        if pred.shape != true.shape:
            raise ValueError(f"shape mismatch {pred.shape} vs {true.shape}")
        d = (pred.astype(np.float64) - true.astype(np.float64))
        t = true.astype(np.float64)
        ax = tuple(i for i in range(d.ndim) if i != d.ndim - 4)
        self.num += (d ** 2).sum(axis=ax)
        self.den += (t ** 2).sum(axis=ax)

    def finalize(self):
        out = []
        for n, dd in zip(self.num, self.den):
            out.append(None if dd <= EPS else float(np.sqrt(n) / np.sqrt(dd)))
        return out


# ------------------------------------------------- replicate-normalized error
def pairwise_distances(fields):
    """Mean pairwise L2 per channel over a replicate group.

    fields: (R, C, g, g, g). Returns (C,). R >= 2 required.
    """
    fields = np.asarray(fields, dtype=np.float64)
    R = fields.shape[0]
    if R < 2:
        raise ValueError(f"need at least 2 replicates, got {R}")
    acc = np.zeros(fields.shape[1], dtype=np.float64)
    pairs = 0
    for i in range(R):
        for j in range(i + 1, R):
            d = fields[i] - fields[j]
            acc += np.sqrt((d ** 2).sum(axis=(1, 2, 3)))
            pairs += 1
    return acc / pairs


def prediction_distances(preds, fields):
    """Mean L2 from each prediction to ITS OWN replicate, per channel.

    preds, fields: (R, C, g, g, g).

    DEFINITIONAL CHOICE. Section 8.3 says "mean distance from a surrogate
    prediction to each replicate", which was written before the initial
    condition became an explicit input. With an IC input there is one
    prediction per replicate, not one per group, so the pairing has to be
    stated: each prediction is scored against the run whose initial condition
    produced it.

    That keeps the ratio apples-to-apples. d_ABM asks how far two runs of the
    simulator sit from each other; this asks how far the surrogate sits from
    the run it was handed. Scoring every prediction against every replicate
    instead would mix in the run-to-run spread that the denominator already
    measures.
    """
    preds = np.asarray(preds, dtype=np.float64)
    fields = np.asarray(fields, dtype=np.float64)
    if preds.shape != fields.shape:
        raise ValueError(f"shape mismatch {preds.shape} vs {fields.shape}")
    d = preds - fields
    return np.sqrt((d ** 2).sum(axis=(2, 3, 4))).mean(axis=0)


class PooledReplicateRatio:
    """Accumulates d_surrogate and d_ABM separately, then divides once."""

    def __init__(self, n_channels):
        self.d_sur = np.zeros(n_channels, dtype=np.float64)
        self.d_abm = np.zeros(n_channels, dtype=np.float64)
        self.n_groups = 0

    def add_group(self, preds, fields):
        self.d_sur += prediction_distances(preds, fields)
        self.d_abm += pairwise_distances(fields)
        self.n_groups += 1

    def finalize(self):
        out = []
        for s, a in zip(self.d_sur, self.d_abm):
            out.append(None if a <= EPS else float(s / a))
        return out


# ------------------------------------------------------------------ variance
def spatial_variance(field):
    """Per-channel variance across voxels. field: (C, g, g, g) -> (C,)."""
    f = np.asarray(field, dtype=np.float64)
    return f.reshape(f.shape[0], -1).var(axis=1)


# ------------------------------------------------------------------ counts
def channel_totals(field):
    """Per-channel sum over voxels. For agent channels this IS the cell count,
    because 04_rasterize uses a mass-conserving kernel."""
    f = np.asarray(field, dtype=np.float64)
    return f.reshape(f.shape[0], -1).sum(axis=1)


# ------------------------------------------------------------------ spatial
def radial_bins(grid, dx=1.0):
    """Index array of radial shell membership, measured from the domain centre."""
    c = (grid - 1) / 2.0
    z, y, x = np.meshgrid(np.arange(grid), np.arange(grid), np.arange(grid),
                          indexing="ij")
    r = np.sqrt((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2) * dx
    return r


def radial_profile(field, r, n_bins=20):
    """Mean of each channel in n_bins equal-width shells. (C, n_bins)."""
    f = np.asarray(field, dtype=np.float64).reshape(field.shape[0], -1)
    rf = r.ravel()
    edges = np.linspace(0, rf.max() + 1e-9, n_bins + 1)
    which = np.clip(np.digitize(rf, edges) - 1, 0, n_bins - 1)
    out = np.zeros((f.shape[0], n_bins))
    counts = np.bincount(which, minlength=n_bins).astype(np.float64)
    for c in range(f.shape[0]):
        out[c] = np.bincount(which, weights=f[c], minlength=n_bins) / np.maximum(counts, 1)
    return out


def mass_weighted_radius(field_channel, r, quantile=0.95):
    """Radius containing `quantile` of a channel's mass.

    DEFINITIONAL CHOICE. Section 11 names "necrotic radius" without defining
    it. A hard density threshold would move with the swept parameters, since
    peak necrotic density varies across the sweep, so a fixed quantile of the
    channel's own mass is used instead: it is scale-free and well defined even
    when the channel is faint. Returns None for an empty channel.
    """
    f = np.asarray(field_channel, dtype=np.float64).ravel()
    total = f.sum()
    if total <= 0:
        return None
    order = np.argsort(r.ravel())
    cum = np.cumsum(f[order]) / total
    idx = int(np.searchsorted(cum, quantile))
    idx = min(idx, order.size - 1)
    return float(r.ravel()[order][idx])


def m1_m2_ratio(field, ch_m1=4, ch_m2=5):
    """Global M1:M2 from the polarization-weighted channels. None if no M2."""
    m1 = float(np.asarray(field, dtype=np.float64)[ch_m1].sum())
    m2 = float(np.asarray(field, dtype=np.float64)[ch_m2].sum())
    return None if m2 <= 0 else m1 / m2
