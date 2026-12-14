#!/usr/bin/env python3
"""
04_rasterize.py
---------------
Turns one PhysiCell run directory into ONE tensor file for the surrogates:

    output########_cells.mat             (158, N_cells)
    output########_microenvironment0.mat  (10, 64000)
        -> run_XXXXX.npy    shape (T, 10, 40, 40, 40), float16
        -> run_XXXXX.json   per-frame audit record

This is the boundary between the simulation pipeline (01-03) and the deep
learning pipeline. Everything downstream reads .npy and never touches .mat.

CHANNEL ORDER -- FIXED, and recorded in the JSON so nothing downstream has to
guess:

    0  cancer_live          agent, Gaussian-rasterized
    1  cancer_apoptotic     agent
    2  cancer_necrotic      agent
    3  macro_m0             agent
    4  macro_m1_weighted    agent, weighted by m1_polarization
    5  macro_m2_weighted    agent, weighted by m2_polarization
    6  macro_tam_weighted   agent, weighted by tam_polarization
    7  oxygen               BioFVM mesh, native
    8  pro_tumoral          BioFVM mesh, native
    9  ecm                  BioFVM mesh, native

ROW LAYOUT OF cells.mat -- verified against the labels block of
output########.xml on 2026-11-28, not assumed:

    row   0  ID                    row  26  dead {0,1}
    row 1-3  position x,y,z        row  37  radius
    row   4  total_volume          row 151  m1_polarization
    row   5  cell_type {0,1,2}     row 152  m2_polarization
    row   6  cycle_model           row 153  tam_polarization
                                   row 157  proliferation_multiplier

cell_type:    0 = cancer cell, 1 = m0, 2 = activated macrophage
cycle_model:  5 = live, 100 = apoptosis death model, 101 = necrosis death model

Note that cycle_model, NOT row 26, is what separates apoptotic from necrotic.
03_inventory_runs.py treats row 6 as a binary "status flag" and tests == 5.0,
which lumps the two death modes together. Here they are separate channels, so
the distinction is load-bearing.

VOXEL ORDERING -- verified empirically, not assumed:
PhysiCell writes microenvironment columns with x fastest, then y, then z, so
column j = iz*1600 + iy*40 + ix and a plain reshape(40,40,40) yields an array
indexed [z, y, x]. Agent channels are rasterized into that SAME convention.
The script asserts this per run instead of trusting it, because a silent
transpose here would be invisible downstream and would corrupt every field.

SIX IMPLEMENTATION CHOICES, stated so they can be overruled:

1. The Gaussian kernel is MASS-CONSERVING. One cell deposits total mass 1.0
   (or its polarization weight) across the kernel, so summing an agent channel
   over all 64,000 voxels returns the cell count exactly. This keeps the
   channels interpretable in cells, and it preserves the partition property
   that makes channel 4 + channel 5 equal the activated-macrophage count
   density -- m1_polarization + m2_polarization = 1 exactly for every
   activated macrophage, measured to 1.1e-15 on run_00005.

2. Deposit is TRILINEAR (cloud-in-cell), not nearest-voxel. A cell at x=15 um
   with 20 um voxels splits its mass between the two neighbouring voxels in
   proportion to distance. Nearest-voxel deposit would quantize every position
   to a half-voxel grid before smoothing. Trilinear costs nothing extra and is
   strictly more faithful to the off-lattice positions, which is the whole
   point of emulating an off-lattice model.

3. The kernel is TRUNCATED at 3*sigma and RENORMALIZED. At sigma = 1.5 voxels
   that is a radius of 5 voxels. Truncation alone would lose ~0.3% of each
   cell's mass; renormalizing the discrete 1D kernel to sum to 1 puts it back,
   so choice 1 holds exactly rather than approximately. The domain faces are
   NO-FLUX: blur_separable folds the convolution overhang onto the boundary
   voxel instead of discarding it, so choice 1 holds there too.

4. The blur is applied as THREE SEPARABLE 1D CONVOLUTIONS. An isotropic 3D
   Gaussian factorizes, so this is exactly equivalent to the 3D kernel at a
   fraction of the cost: 3 * 40^3 * 11 operations instead of N_cells * 11^3.

5. Cells outside the domain are CLIPPED into the nearest valid voxel, and the
   count is recorded per frame as n_clipped, over all cells in the frame rather
   than per channel. They are never silently dropped.
   At high proliferation the tumor can reach the domain faces, and a run whose
   cells are being clipped needs to be visible in the audit record, not
   inferred later from a radius column.

6. Output is float16, one file per run, shape (T, 10, 40, 40, 40). At 81
   frames that is 103.7 MB per run and ~60 GB for 580 runs, which matches the
   budget in Section 8.6 of the outline. float16 tops out at 65504 and the
   largest value seen so far is pro_tumoral at 1573, so there is no overflow
   risk; the script still asserts no inf/nan after the cast.

Example:
    python 04_rasterize.py \
        --run-dir /scratch/sl323/dl_surrogate/runs/run_00005 \
        --out-dir /scratch/sl323/dl_surrogate/tensors
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

# ---------------------------------------------------------------- constants
CELL_TYPE_CANCER = 0
CELL_TYPE_M0 = 1
CELL_TYPE_MACRO = 2

CYCLE_LIVE = 5
CYCLE_APOPTOSIS = 100
CYCLE_NECROSIS = 101

ROW_POS = slice(1, 4)
ROW_CELL_TYPE = 5
ROW_CYCLE_MODEL = 6
ROW_M1_POL = 151
ROW_M2_POL = 152
ROW_TAM_POL = 153
MIN_CELL_ROWS = 158

# microenvironment rows: 0-2 xyz, 3 voxel_volume, then substrates in the order
# they are declared in the settings XML.
SUBSTRATE_ROWS = {"oxygen": 4, "csf1": 5, "damps": 6,
                  "pro_tumoral": 7, "ecm": 8, "mmp": 9}

CHANNELS = [
    "cancer_live", "cancer_apoptotic", "cancer_necrotic",
    "macro_m0", "macro_m1_weighted", "macro_m2_weighted", "macro_tam_weighted",
    "oxygen", "pro_tumoral", "ecm",
]
N_CHANNELS = len(CHANNELS)

CELLS_RE = re.compile(r"output(\d+)_cells\.mat$")


# ---------------------------------------------------------------- kernel
def gaussian_kernel_1d(sigma_voxels, n_sigma=3.0):
    """Truncated, renormalized 1D Gaussian. Sums to exactly 1.0."""
    radius = int(np.ceil(n_sigma * sigma_voxels))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma_voxels) ** 2)
    k /= k.sum()                      # renormalize -> choice 3
    return k.astype(np.float32), radius


def blur_separable(vol, k1d, radius):
    """Three 1D convolutions == one isotropic 3D Gaussian, with NO-FLUX faces.

    Each 1D pass computes the full convolution, whose output spans positions
    -radius .. n+radius-1, then folds the two overhanging slabs onto the first
    and last voxel. Nothing leaves the array, so total mass is conserved
    exactly and choice 1 in the module docstring holds at the boundary as well
    as in the interior.

    A plain 'same' convolution with zero padding would instead discard the
    overhang: a cell sitting on a domain face would keep only 63% of its mass
    and one in a corner 25%. That loss is concentrated in the high
    proliferation runs whose tumours reach the wall, so it would correlate with
    cancer_base_proliferation_rate and the network would learn it as if it were
    biology.

    Folding onto the boundary voxel is the treatment consistent with choice 5,
    which already clips out-of-domain cells inward rather than dropping them.
    Interior voxels further than `radius` from any face are untouched by the
    fold and are bit-identical to the discarding version.
    """
    out = vol
    for axis in (0, 1, 2):
        n = out.shape[axis]

        def span(a, b):
            sl = [slice(None)] * 3
            sl[axis] = slice(a, b)
            return tuple(sl)

        # P[t] = out[t - 2*radius]; acc index m holds output position m - radius
        P = np.pad(out, [(2 * radius, 2 * radius) if a == axis else (0, 0)
                         for a in range(3)], mode="constant")
        ext = list(out.shape)
        ext[axis] = n + 2 * radius
        acc = np.zeros(ext, dtype=out.dtype)
        for i, w in enumerate(k1d):
            if w == 0.0:
                continue
            acc += w * P[span(i, i + n + 2 * radius)]

        out = acc[span(radius, radius + n)].copy()
        out[span(0, 1)] += acc[span(0, radius)].sum(axis=axis, keepdims=True)
        out[span(n - 1, n)] += acc[span(radius + n, n + 2 * radius)].sum(
            axis=axis, keepdims=True)
    return out


# ---------------------------------------------------------------- deposit
def out_of_domain(positions, origin, dx, n):
    """Per-cell mask: True where a trilinear neighbour falls outside the grid.

    Depends on position alone, so it is a property of the FRAME, not of any one
    channel. rasterize_frame calls it once over all cells; deriving it inside
    the per-channel loop instead would force a choice between under-counting
    the disjoint cancer and m0 groups and triple-counting the macrophages,
    which share the same cells across channels 4, 5 and 6.
    """
    lo = np.floor((positions - origin) / dx).astype(np.int64)
    return (lo < 0).any(axis=1) | (lo > n - 2).any(axis=1)


def deposit_trilinear(positions, weights, origin, dx, n):
    """
    Cloud-in-cell deposit into an [z, y, x] array of shape (n, n, n).

    positions : (M, 3) float, physical microns, columns ordered x, y, z
    weights   : (M,)   float, mass per cell
    origin    : float, coordinate of the FIRST voxel centre (-390.0 here)
    Returns the grid. Out-of-domain cells are clipped inward; counting them is
    out_of_domain's job, called once per frame.
    """
    grid = np.zeros((n, n, n), dtype=np.float32)
    if positions.shape[0] == 0:
        return grid

    # continuous voxel coordinates, in units of voxels, measured from centre 0
    g = (positions - origin) / dx                      # (M, 3) in x,y,z order
    lo = np.floor(g).astype(np.int64)                  # lower voxel index
    frac = (g - lo).astype(np.float32)                 # offset into that voxel

    # spread each cell over the 8 surrounding voxels
    for corner in range(8):
        # one bit per axis: 0 = lower neighbour, 1 = upper
        bx, by, bz = (corner >> 0) & 1, (corner >> 1) & 1, (corner >> 2) & 1
        # share of the cell going to this corner = product of per-axis overlaps
        w = weights.astype(np.float32)
        w = w * (frac[:, 0] if bx else 1.0 - frac[:, 0])
        w = w * (frac[:, 1] if by else 1.0 - frac[:, 1])
        w = w * (frac[:, 2] if bz else 1.0 - frac[:, 2])

        ix = np.clip(lo[:, 0] + bx, 0, n - 1)
        iy = np.clip(lo[:, 1] + by, 0, n - 1)
        iz = np.clip(lo[:, 2] + bz, 0, n - 1)
        # array is [z, y, x] -> see VOXEL ORDERING in the module docstring
        np.add.at(grid, (iz, iy, ix), w)

    return grid


# ---------------------------------------------------------------- per frame
def substrate_grids(micro, n, verify=True):
    """Reshape the three predicted substrate rows to [z, y, x]."""
    if micro.shape[0] < max(SUBSTRATE_ROWS.values()) + 1:
        raise ValueError(f"microenvironment has {micro.shape[0]} rows, "
                         f"need at least {max(SUBSTRATE_ROWS.values()) + 1}")
    if micro.shape[1] != n ** 3:
        raise ValueError(f"microenvironment has {micro.shape[1]} voxels, "
                         f"expected {n ** 3}")

    if verify:
        # Assert x-fastest ordering instead of trusting it. A silent transpose
        # here would corrupt every substrate field invisibly.
        ux = np.unique(micro[0]); uy = np.unique(micro[1]); uz = np.unique(micro[2])
        if not (len(ux) == len(uy) == len(uz) == n):
            raise ValueError(f"mesh is not {n}^3: "
                             f"{len(ux)} x {len(uy)} x {len(uz)} unique coords")
        ix = np.searchsorted(ux, micro[0])
        iy = np.searchsorted(uy, micro[1])
        iz = np.searchsorted(uz, micro[2])
        expected = iz * n * n + iy * n + ix
        if not np.array_equal(expected, np.arange(n ** 3)):
            raise ValueError("microenvironment columns are NOT in x-fastest "
                             "order; reshape(40,40,40) would transpose the "
                             "field. Refusing to continue.")

    return {name: micro[row].reshape(n, n, n).astype(np.float32)
            for name, row in SUBSTRATE_ROWS.items()
            if name in ("oxygen", "pro_tumoral", "ecm")}


def rasterize_frame(cells, micro, n, dx, origin, k1d, radius, verify_mesh):
    """One snapshot -> (10, n, n, n) float32 plus an audit dict."""
    if cells.shape[0] < MIN_CELL_ROWS:
        raise ValueError(f"cells.mat has {cells.shape[0]} rows, expected "
                         f">= {MIN_CELL_ROWS}; polarization rows missing")

    pos = np.ascontiguousarray(cells[ROW_POS].T.astype(np.float64))  # (M,3) x,y,z
    ctype = cells[ROW_CELL_TYPE].astype(np.int64)
    cyc = cells[ROW_CYCLE_MODEL].astype(np.int64)
    ones = np.ones(pos.shape[0], dtype=np.float32)

    is_cancer = ctype == CELL_TYPE_CANCER
    # (channel, which cells, mass per cell). Polarization doubles as the mass,
    # so ch4 + ch5 still sums to the activated-macrophage count.
    groups = [
        ("cancer_live", is_cancer & (cyc == CYCLE_LIVE), ones),
        ("cancer_apoptotic", is_cancer & (cyc == CYCLE_APOPTOSIS), ones),
        ("cancer_necrotic", is_cancer & (cyc == CYCLE_NECROSIS), ones),
        ("macro_m0", ctype == CELL_TYPE_M0, ones),
        ("macro_m1_weighted", ctype == CELL_TYPE_MACRO, cells[ROW_M1_POL].astype(np.float32)),
        ("macro_m2_weighted", ctype == CELL_TYPE_MACRO, cells[ROW_M2_POL].astype(np.float32)),
        ("macro_tam_weighted", ctype == CELL_TYPE_MACRO, cells[ROW_TAM_POL].astype(np.float32)),
    ]

    vol = np.zeros((N_CHANNELS, n, n, n), dtype=np.float32)
    # counted over EVERY cell in the frame, unclassified ones included: a cell
    # at the wall is at the wall whatever channel it lands in
    audit = {"n_cells": int(pos.shape[0]),
             "n_clipped": int(out_of_domain(pos, origin, dx, n).sum()),
             "channel_mass": {}}

    # agent channels: deposit point masses, then smooth
    for name, mask, w in groups:
        ci = CHANNELS.index(name)
        grid = deposit_trilinear(pos[mask], w[mask], origin, dx, n)
        vol[ci] = blur_separable(grid, k1d, radius)
        audit["channel_mass"][name] = float(vol[ci].sum())

    # substrate channels: already on the mesh, no rasterization needed
    for name, grid in substrate_grids(micro, n, verify=verify_mesh).items():
        ci = CHANNELS.index(name)
        vol[ci] = grid
        audit["channel_mass"][name] = float(grid.sum())

    # unclassified cells: a cycle_model we have never seen would vanish silently
    classified = int((is_cancer & np.isin(cyc, [CYCLE_LIVE, CYCLE_APOPTOSIS, CYCLE_NECROSIS])).sum()
                     + (ctype == CELL_TYPE_M0).sum() + (ctype == CELL_TYPE_MACRO).sum())
    audit["n_unclassified"] = int(pos.shape[0] - classified)
    if audit["n_unclassified"]:
        audit["unclassified_cycle_models"] = sorted(
            {int(c) for c in cyc[is_cancer & ~np.isin(cyc, [CYCLE_LIVE, CYCLE_APOPTOSIS, CYCLE_NECROSIS])]})
    return vol, audit


# ---------------------------------------------------------------- driver
def snapshot_pairs(output_dir):
    """Snapshot indices that have BOTH files, ascending."""
    cells, micro = {}, set()
    for p in glob.glob(os.path.join(output_dir, "output*_cells.mat")):
        m = CELLS_RE.search(os.path.basename(p))
        if m:
            cells[int(m.group(1))] = p
    for p in glob.glob(os.path.join(output_dir, "output*_microenvironment0.mat")):
        m = re.search(r"output(\d+)_microenvironment0\.mat$", os.path.basename(p))
        if m:
            micro.add(int(m.group(1)))
    idx = sorted(set(cells) & micro)
    return idx, cells


# ---------------------------------------------------------------- self-test
def _blur_discard(vol, k1d, radius):
    """The zero-padded 'same' convolution blur_separable replaced. Kept ONLY as
    the self-test's reference for the interior, which the fold must not touch."""
    out = vol
    for axis in (0, 1, 2):
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0)
                              for a in range(3)], mode="constant")
        acc = np.zeros_like(out)
        for i, w in enumerate(k1d):
            if w == 0.0:
                continue
            sl = [slice(None)] * 3
            sl[axis] = slice(i, i + out.shape[axis])
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def _self_test():
    ok = []

    def check(name, cond, detail=""):
        ok.append(bool(cond))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

    k1d, radius = gaussian_kernel_1d(1.5)
    n, dx = 40, 20.0
    origin = -(n * dx) / 2.0 + dx / 2.0
    one = np.ones(1, dtype=np.float32)

    check("kernel sums to 1", abs(float(k1d.sum()) - 1.0) < 1e-7,
          f"{float(k1d.sum()):.9f}")
    check("kernel radius is 3 sigma", radius == 5, f"radius {radius}")

    # --- choice 1 must hold AT THE FACES, not only in the interior ---------
    worst, worst_at = 0.0, None
    for label, pt in [("centre", (0, 0, 0)), ("near face", (-350, 0, 0)),
                      ("on face", (-390, 0, 0)), ("corner", (-390, -390, -390)),
                      ("outside", (-500, -500, -500)), ("+x face", (390, 0, 0))]:
        g = deposit_trilinear(np.array([list(pt)], dtype=float), one, origin, dx, n)
        m = float(blur_separable(g, k1d, radius).sum())
        if abs(m - 1.0) > worst:
            worst, worst_at = abs(m - 1.0), label
    check("blur conserves mass everywhere, faces and corners included",
          worst < 1e-6, f"worst {worst:.2e} at {worst_at}")

    # --- the fold must be surgical -----------------------------------------
    rng = np.random.default_rng(0)
    pos = rng.uniform(-395, 395, size=(300, 3))
    w = np.ones(300, dtype=np.float32)
    g = deposit_trilinear(pos, w, origin, dx, n)
    folded, discarded = blur_separable(g, k1d, radius), _blur_discard(g, k1d, radius)
    core = (slice(radius, n - radius),) * 3
    check("interior is bit-identical to the discarding blur",
          np.array_equal(folded[core], discarded[core]))
    check("the discarding blur really did lose mass (so this test means something)",
          discarded.sum() < 0.99 * 300, f"{discarded.sum()/300:.4f} per cell")
    check("the folded blur does not", abs(folded.sum() / 300 - 1.0) < 1e-6,
          f"{folded.sum()/300:.8f} per cell")
    check("fold introduces no negative density", float(folded.min()) >= 0.0)

    # --- symmetry about the cell, on a voxel centre ------------------------
    c = origin + 20 * dx
    g = deposit_trilinear(np.array([[c, c, c]]), one, origin, dx, n)
    b = blur_separable(g, k1d, radius)
    prof = b[20, 20, :]
    check("blur is symmetric about an on-centre cell",
          max(abs(float(prof[20 + d] - prof[20 - d])) for d in range(1, 6)) < 1e-9)

    # --- deposit itself -----------------------------------------------------
    g = deposit_trilinear(np.array([[15.0, 15.0, 15.0]]), one, origin, dx, n)
    check("trilinear deposit conserves mass", abs(float(g.sum()) - 1.0) < 1e-6,
          f"{float(g.sum()):.8f}")
    check("an off-centre cell splits across neighbours, not one voxel",
          int(np.count_nonzero(g)) == 8, f"{int(np.count_nonzero(g))} voxels")
    # clipping is now a frame-level predicate, tested directly
    pts = np.array([[15.0, 15.0, 15.0],      # interior
                    [-500.0, 0.0, 0.0],      # outside on x
                    [0.0, 0.0, 500.0],       # outside on z
                    [origin + 20 * dx] * 3])  # on a voxel centre, interior
    m = out_of_domain(pts, origin, dx, n)
    check("out_of_domain flags exactly the outside cells",
          m.tolist() == [False, True, True, False], str(m.tolist()))
    check("n_clipped counts each cell ONCE across channels",
          int(out_of_domain(np.repeat(pts, 3, axis=0), origin, dx, n).sum()) == 6,
          "3 copies of 2 outside cells -> 6, not 2 or 18")

    # --- the [z, y, x] convention the whole pipeline depends on ------------
    g = deposit_trilinear(np.array([[origin, c, c]]), one, origin, dx, n)
    check("x is the LAST array axis", np.unravel_index(int(g.argmax()), g.shape)[2] == 0,
          str(np.unravel_index(int(g.argmax()), g.shape)))

    # --- mesh ordering assertion must refuse a transposed mesh ------------
    ax = np.arange(4, dtype=float) * 10.0
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    good = np.zeros((10, 64)); good[0], good[1], good[2] = xx.ravel(), yy.ravel(), zz.ravel()
    try:
        substrate_grids(good, 4, verify=True)
        check("x-fastest mesh is accepted", True)
    except ValueError as e:
        check("x-fastest mesh is accepted", False, str(e))
    bad = good.copy(); bad[0], bad[2] = good[2].copy(), good[0].copy()
    try:
        substrate_grids(bad, 4, verify=True)
        check("transposed mesh is REFUSED", False, "no error raised")
    except ValueError as e:
        check("transposed mesh is REFUSED", "x-fastest" in str(e))

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    return 0 if all(ok) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true",
                    help="Check the kernel, deposit and no-flux blur. No data needed.")
    ap.add_argument("--run-dir",
                    help="A single run directory (expects ./output inside it).")
    ap.add_argument("--out-dir")
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--dx", type=float, default=20.0)
    ap.add_argument("--sigma-voxels", type=float, default=1.5)
    ap.add_argument("--n-sigma", type=float, default=3.0)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--no-verify-mesh", action="store_true",
                    help="Skip the per-frame x-fastest ordering assertion. Only "
                         "for speed once a design is known good.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    if not args.run_dir or not args.out_dir:
        ap.error("--run-dir and --out-dir are required (or use --self-test)")

    import scipy.io

    run_id = os.path.basename(os.path.normpath(args.run_dir))
    output_dir = os.path.join(args.run_dir, "output")
    if not os.path.isdir(output_dir):
        output_dir = args.run_dir
    os.makedirs(args.out_dir, exist_ok=True)

    npy_path = os.path.join(args.out_dir, f"{run_id}.npy")
    json_path = os.path.join(args.out_dir, f"{run_id}.json")
    if os.path.exists(npy_path) and not args.overwrite:
        print(f"{npy_path} exists; use --overwrite")
        return 0

    idx, cells_paths = snapshot_pairs(output_dir)
    if not idx:
        print(f"ERROR no paired snapshots in {output_dir}", file=sys.stderr)
        return 2

    n = args.grid
    origin = -(n * args.dx) / 2.0 + args.dx / 2.0        # -390.0 for 40 @ 20
    k1d, radius = gaussian_kernel_1d(args.sigma_voxels, args.n_sigma)

    print(f"{run_id}: {len(idx)} paired snapshots, indices "
          f"{idx[0]}..{idx[-1]}, grid {n}^3 dx={args.dx}, "
          f"sigma={args.sigma_voxels} vox (kernel radius {radius}, "
          f"sum={k1d.sum():.6f})")

    arr = np.zeros((len(idx), N_CHANNELS, n, n, n),
                   dtype=np.float16 if args.dtype == "float16" else np.float32)
    frames = []
    t0 = time.time()
    verify = not args.no_verify_mesh

    for f, snap in enumerate(idx):
        # mesh ordering is checked on frame 0 only; it cannot change mid-run
        cd = scipy.io.loadmat(cells_paths[snap])["cells"]
        mi = scipy.io.loadmat(os.path.join(
            output_dir, f"output{snap:08d}_microenvironment0.mat"))["multiscale_microenvironment"]
        vol, audit = rasterize_frame(cd, mi, n, args.dx, origin, k1d, radius,
                                     verify_mesh=(verify and f == 0))
        arr[f] = vol.astype(arr.dtype)        # cast to float16 here
        audit["snapshot_index"] = int(snap)
        frames.append(audit)
        if f == 0 or (f + 1) % 20 == 0 or f == len(idx) - 1:
            print(f"  frame {f + 1}/{len(idx)} (snap {snap}) "
                  f"cells={audit['n_cells']} clipped={audit['n_clipped']}")

    if not np.isfinite(arr.astype(np.float32)).all():
        print("ERROR non-finite values after cast", file=sys.stderr)
        return 3

    np.save(npy_path, arr)
    meta = {
        "run_id": run_id,
        "channels": CHANNELS,
        "shape": list(arr.shape),
        "index_order": "frame, channel, z, y, x",
        "grid": n, "dx_um": args.dx,
        "origin_um": origin,
        "sigma_voxels": args.sigma_voxels,
        "kernel_radius_voxels": int(radius),
        "dtype": args.dtype,
        "mass_conserving": True,
        "deposit": "trilinear",
        "snapshot_indices": [int(i) for i in idx],
        "n_frames": len(idx),
        "elapsed_sec": round(time.time() - t0, 2),
        "frames": frames,
    }
    with open(json_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    mb = arr.nbytes / 1e6
    print(f"wrote {npy_path}  {arr.shape} {args.dtype}  {mb:.1f} MB  "
          f"in {meta['elapsed_sec']}s")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
