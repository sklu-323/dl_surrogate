#!/usr/bin/env python3
"""
make_baseline_xml.py
--------------------
One-shot transformer: takes the production PhysiCell_settings-13.xml and
writes the DL-surrogate sweep baseline (PhysiCell_settings_dl.xml).

Kept in the repo rather than hand-editing the XML so that every difference
from the production config is auditable and re-appliable if the production
file moves on.

Comments are preserved (ET.TreeBuilder(insert_comments=True)) -- a plain
ET.parse() round-trip silently drops every <!-- --> in the file, which would
destroy all the parameter-rationale comments.

Changes applied (and nothing else):

  DOMAIN / CONTAINER
    x,y,z min/max  ->  -400 / +400   (dx=dy=dz left at 20 -> 40^3 = 64,000 voxels)
    use_2D         ->  false         (unchanged; asserted explicitly)

  RUN LENGTH / OUTPUT
    max_time              ->  14400 min (10 days)
    full_data interval    ->  180 min  (81 snapshots per complete run: index 0
                                        is written at t=0, so a complete run
                                        holds indices 0..80 inclusive)
    SVG enable            ->  false    (720 SVGs/run of 10k+ cells was a large
                                        fraction of wall-clock and is never read)
    SVG interval          ->  180 min  (harmless; SVG is off)
    omp_num_threads       ->  1        (parallelize ACROSS runs; also makes a
                                        single run reproducible given its seed)

  SEED
    user_parameters/random_seed  ->  ADDED as type="int", default 0.
      create_cell_types() already contains
          if (parameters.ints.find_index("random_seed") != -1)
              SeedRandom(parameters.ints("random_seed"));
      but there was no such user_parameter, so that branch never fired and
      the effective seed came from the bare SeedRandom() in main.cpp.
      options/random_seed already exists (line 63 of the production file) and
      is left in place; 02_make_run_configs.py writes the SAME value to both,
      so whichever PhysiCell honours, the run is seeded identically.

  EMT / CANCER MIGRATION OFF
    emt_threshold          ->  1e6   (complete kill switch -- see README)
    w_emt_pro_tumoral      ->  0
    w_emt_o2_hypoxic       ->  0
    cancer_mesenchymal_speed -> 0

  SEEDING PROTOCOL
    macro_embeded_spheroid ->  1     (macrophages interspersed through the
                                      spheroid via setup_embedded_spheroid ->
                                      shuffle(); breaks spherical symmetry so
                                      the initial condition carries real
                                      spatial information)
    init_cancer_count      ->  1000
    init_macro_count       ->  300   (1300 positions -> initial radius ~163 um,
                                      leaving ~237 um of margin to the wall)

  FUS SUBSTRATE REMOVED (7 attachment points)
    microenvironment_setup/variable[@name='FUS']
    cell_definition/.../substrate[@name='FUS']                  x3
    cell_definition/.../chemotactic_sensitivity[@substrate='FUS'] x3
      fus_* user_parameters are LEFT IN PLACE: they are read only by
      commented-out code, and fus_treatment() (the one live
      find_density_index("FUS") call) is never invoked from main.cpp.

Usage:
    python make_baseline_xml.py \
        --in  PhysiCell_settings-13.xml \
        --out PhysiCell_settings_dl.xml
"""

import argparse
import sys
import xml.etree.ElementTree as ET


DOMAIN_BOUND = 400.0
MAX_TIME_MIN = 14400.0
SAVE_INTERVAL_MIN = 180.0
OMP_THREADS = 1

USER_PARAM_SETS = {
    # EMT / cancer migration off
    "emt_threshold": "1e6",
    "w_emt_pro_tumoral": "0.0",
    "w_emt_o2_hypoxic": "0.0",
    "cancer_mesenchymal_speed": "0.0",
    # seeding protocol
    "macro_embeded_spheroid": "1",
    "init_cancer_count": "1000",
    "init_macro_count": "300",
}


def require(node, label):
    if node is None:
        sys.exit(f"ERROR: expected element not found: {label}")
    return node


def set_text(parent, tag, value, label):
    node = require(parent.find(tag), label)
    node.text = str(value)
    return node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out", dest="outfile", required=True)
    args = ap.parse_args()

    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(args.infile, parser=parser)
    root = tree.getroot()

    changes = []

    # ---- domain -----------------------------------------------------------
    domain = require(root.find("domain"), "<domain>")
    for axis in ("x", "y", "z"):
        set_text(domain, f"{axis}_min", -DOMAIN_BOUND, f"domain/{axis}_min")
        set_text(domain, f"{axis}_max", DOMAIN_BOUND, f"domain/{axis}_max")
    changes.append(f"domain -> +/-{DOMAIN_BOUND:.0f} um on all three axes")

    for axis in ("dx", "dy", "dz"):
        d = float(require(domain.find(axis), f"domain/{axis}").text)
        if d != 20.0:
            sys.exit(f"ERROR: domain/{axis} is {d}, expected 20 "
                     "(this pipeline assumes dx=dy=dz=20 -> 40^3 grid)")
    n_vox = int(round(2 * DOMAIN_BOUND / 20.0))
    changes.append(f"grid is {n_vox}^3 = {n_vox**3:,} voxels (dx=dy=dz=20, unchanged)")

    use_2d = require(domain.find("use_2D"), "domain/use_2D")
    if use_2d.text.strip().lower() != "false":
        sys.exit(f"ERROR: domain/use_2D is '{use_2d.text}', expected false")
    changes.append("use_2D = false (asserted, unchanged)")

    # ---- overall ----------------------------------------------------------
    overall = require(root.find("overall"), "<overall>")
    set_text(overall, "max_time", MAX_TIME_MIN, "overall/max_time")
    changes.append(f"max_time -> {MAX_TIME_MIN:.0f} min ({MAX_TIME_MIN/1440:.0f} days)")

    # ---- parallel ---------------------------------------------------------
    parallel = require(root.find("parallel"), "<parallel>")
    set_text(parallel, "omp_num_threads", OMP_THREADS, "parallel/omp_num_threads")
    changes.append(f"omp_num_threads -> {OMP_THREADS}")

    # ---- save -------------------------------------------------------------
    save = require(root.find("save"), "<save>")
    full_data = require(save.find("full_data"), "save/full_data")
    set_text(full_data, "interval", SAVE_INTERVAL_MIN, "save/full_data/interval")
    set_text(full_data, "enable", "true", "save/full_data/enable")
    svg = require(save.find("SVG"), "save/SVG")
    set_text(svg, "interval", SAVE_INTERVAL_MIN, "save/SVG/interval")
    set_text(svg, "enable", "false", "save/SVG/enable")
    # index 0 is written at t=0, so a complete run has max_time/interval + 1 frames
    n_frames = int(MAX_TIME_MIN / SAVE_INTERVAL_MIN) + 1
    changes.append(f"full_data interval -> {SAVE_INTERVAL_MIN:.0f} min "
                   f"({n_frames} snapshots per complete run, indices 0..{n_frames - 1}); "
                   f"SVG disabled")

    # ---- options ----------------------------------------------------------
    options = require(root.find("options"), "<options>")
    require(options.find("random_seed"), "options/random_seed")
    changes.append("options/random_seed present and left in place")

    # ---- remove the FUS substrate ----------------------------------------
    me = require(root.find("microenvironment_setup"), "<microenvironment_setup>")
    removed = 0
    for var in list(me.findall("variable")):
        if var.get("name") == "FUS":
            me.remove(var)
            removed += 1
    if removed != 1:
        sys.exit(f"ERROR: expected exactly 1 FUS <variable>, removed {removed}")

    sub_removed = 0
    chemo_removed = 0
    for cd in root.iter("cell_definition"):
        for sec in cd.iter("secretion"):
            for sub in list(sec.findall("substrate")):
                if sub.get("name") == "FUS":
                    sec.remove(sub)
                    sub_removed += 1
        for cs_parent in cd.iter("chemotactic_sensitivities"):
            for cs in list(cs_parent.findall("chemotactic_sensitivity")):
                if cs.get("substrate") == "FUS":
                    cs_parent.remove(cs)
                    chemo_removed += 1
    if sub_removed != 3 or chemo_removed != 3:
        sys.exit(f"ERROR: expected 3 FUS secretion blocks and 3 chemotactic "
                 f"sensitivities, removed {sub_removed} and {chemo_removed}")
    changes.append("FUS substrate removed: 1 variable, 3 secretion blocks, "
                   "3 chemotactic sensitivities (6 substrates remain)")

    # ---- user_parameters --------------------------------------------------
    up = require(root.find("user_parameters"), "<user_parameters>")

    if up.find("random_seed") is None:
        node = ET.SubElement(up, "random_seed")
        node.set("type", "int")
        node.set("units", "dimensionless")
        node.set("description", "PhysiCell RNG seed; set per run by 02_make_run_configs.py")
        node.text = "0"
        changes.append("user_parameters/random_seed ADDED (type=int)")
    else:
        changes.append("user_parameters/random_seed already present")

    for name, value in USER_PARAM_SETS.items():
        node = require(up.find(name), f"user_parameters/{name}")
        old = (node.text or "").strip()
        node.text = value
        changes.append(f"{name}: {old} -> {value}")

    # ---- sanity: no FUS references remain in the tree ---------------------
    leftovers = []
    for el in root.iter():
        if el.tag == "variable" and el.get("name") == "FUS":
            leftovers.append("variable")
        if el.get("name") == "FUS" and el.tag == "substrate":
            leftovers.append("substrate")
        if el.get("substrate") == "FUS":
            leftovers.append(el.tag)
    if leftovers:
        sys.exit(f"ERROR: FUS still referenced by: {sorted(set(leftovers))}")

    tree.write(args.outfile, encoding="utf-8", xml_declaration=False)

    print(f"Wrote {args.outfile}\n")
    print("Changes applied:")
    for c in changes:
        print(f"  - {c}")
    print("\nNOTE: fus_* user_parameters were intentionally left in place "
          "(read only by commented-out code).")


if __name__ == "__main__":
    main()
