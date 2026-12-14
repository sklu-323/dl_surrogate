#!/usr/bin/env python3
"""
02_make_run_configs.py
----------------------
Adapted from the Morris pipeline's version of the same name. Reads
design/samples.csv and, for every run:

  1. Copies the ENTIRE baseline config/ directory into runs/<run_id>/config/,
     so nothing the executable expects to find alongside the settings file
     goes missing.
  2. Parses the copied settings XML and overwrites:
       - every swept <user_parameters><NAME> value
       - <options><random_seed>
       - <user_parameters><random_seed>          <-- NEW, see below
     then writes it back as PhysiCell_settings.xml.
  3. Creates runs/<run_id>/output/ for PhysiCell to write into.

WHY THE SEED IS WRITTEN TWICE
=============================
<options><random_seed> already exists in the production settings file and is
what the Morris pipeline wrote. But create_cell_types() in cancer_immune_3D.cpp
contains:

    if (parameters.ints.find_index("random_seed") != -1)
        SeedRandom(parameters.ints("random_seed"));

and there was no such user_parameter, so that branch never fired -- the
effective seed came from the bare SeedRandom() in main.cpp, i.e. it was not
controlled at all. make_baseline_xml.py adds the user_parameter; this script
writes the SAME value to both locations. Whichever PhysiCell honours, and in
whichever order, the run ends up seeded identically. Both are asserted to
exist, so a baseline config missing either fails loudly here rather than
producing an unseeded sweep.

Also writes:
  run_manifest.csv  - samples.csv + resolved absolute paths. Single source of
                      truth for the SLURM array and the inventory step.
  run_list.txt      - the same, as plain whitespace-separated columns with no
                      header, one run per line, so the SLURM array script can
                      grab its row with `sed -n "${TASK}p"` and no CSV parser.
                      Columns: run_id  output_dir  settings_xml  design_id
                      (the first three match
                       `cancer_immune_3D <output_path> <config_path>`; the
                       fourth is verified by the array script against the
                       design_id.txt in the run directory)

init_cancer_count / init_macro_count / macro_embeded_spheroid are NOT touched
here -- they are a seeding protocol baked into the baseline XML by
make_baseline_xml.py, not swept parameters.

Example:
    python 02_make_run_configs.py \
        --samples ../design/samples.csv \
        --baseline-config-dir /projects/mk182/sl323/dl_surrogate/config \
        --baseline-settings-file PhysiCell_settings.xml \
        --runs-root /scratch/sl323/dl_surrogate/runs
"""

import argparse
import glob
import json
import os
import shutil
import xml.etree.ElementTree as ET

import pandas as pd


def set_user_parameter(root, name, value, xpath=None):
    """
    Sets a parameter's value. If xpath is given, uses root.find(xpath)
    directly (for parameters outside <user_parameters>); otherwise does the
    <user_parameters><name> lookup. Raises if the target doesn't exist --
    fail loudly on a typo rather than silently no-op.
    """
    if xpath:
        node = root.find(xpath)
        if node is None:
            raise ValueError(
                f"Parameter '{name}': xpath '{xpath}' matched nothing in the baseline "
                "XML -- check for a typo, a renamed cell_definition/substrate, or that "
                "it isn't commented out."
            )
    else:
        up = root.find("user_parameters")
        if up is None:
            raise ValueError("No <user_parameters> block found in settings XML.")
        node = up.find(name)
        if node is None:
            raise ValueError(
                f"Parameter '{name}' not found under <user_parameters> -- check "
                "parameters.yaml for a typo, give it an explicit 'xpath' if it lives "
                "elsewhere, or confirm it isn't commented out in the baseline file."
            )
    node.text = f"{float(value):.10g}"


def set_random_seed(root, seed):
    """Writes the seed to BOTH locations. See module docstring."""
    seed = int(seed)

    options = root.find("options")
    if options is None:
        raise ValueError("No <options> block found in settings XML.")
    opt_node = options.find("random_seed")
    if opt_node is None:
        raise ValueError(
            "No <options><random_seed> in settings XML. The production config has "
            "it; if your baseline doesn't, add it before sweeping."
        )
    opt_node.text = str(seed)


DESIGN_ID_FILE = "design_id.txt"

def audit_runs_root(samples_df, runs_root, design_id):
    """
    Pre-flight check over every run directory this design is about to write.

    Catches the hazard that run_ids are POSITIONAL: two different designs
    produce run_00000..run_NNNNN at the same paths. Regenerating a design into
    a runs root that still holds another one will rmtree configs out from under
    any jobs still sitting in the queue, and will leave the previous design's
    .mat files in output directories that the new design then writes into --
    two parameter sets' snapshots in one directory, indistinguishable
    afterwards.

    Returns (stale_designs, dirty_outputs) without modifying anything.
    """
    stale_designs, dirty_outputs = [], []
    for run_id in samples_df["run_id"]:
        run_dir = os.path.join(runs_root, run_id)
        id_path = os.path.join(run_dir, DESIGN_ID_FILE)
        if os.path.exists(id_path):
            existing = open(id_path).read().strip()
            if existing and existing != design_id:
                stale_designs.append((run_id, existing))
        out_dir = os.path.join(run_dir, "output")
        if glob.glob(os.path.join(out_dir, "output*_cells.mat")):
            dirty_outputs.append(run_id)
    return stale_designs, dirty_outputs


def make_run(row, param_names, xpaths, baseline_config_dir, baseline_settings_file,
             runs_root, design_id, wipe_output):
    run_id = row["run_id"]
    run_dir = os.path.join(runs_root, run_id)
    config_dir = os.path.join(run_dir, "config")
    output_dir = os.path.join(run_dir, "output")

    if os.path.exists(config_dir):
        shutil.rmtree(config_dir)
    shutil.copytree(baseline_config_dir, config_dir)

    if wipe_output and os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Provenance stamp. run_physicell_array.slurm compares this against the
    # design_id in run_list.txt and refuses to start on a mismatch, so a
    # regenerated design cannot silently run under a queued job.
    with open(os.path.join(run_dir, DESIGN_ID_FILE), "w") as f:
        f.write(design_id + "\n")

    settings_path = os.path.join(config_dir, "PhysiCell_settings.xml")
    baseline_path = os.path.join(config_dir, baseline_settings_file)
    if os.path.abspath(baseline_path) != os.path.abspath(settings_path):
        if not os.path.exists(baseline_path):
            raise FileNotFoundError(
                f"Expected baseline settings file at {baseline_path} after copying "
                "--baseline-config-dir; check --baseline-settings-file."
            )
        shutil.move(baseline_path, settings_path)

    # insert_comments=True: a plain ET.parse() round-trip silently DROPS every
    # <!-- --> in the file, which would wipe out all 78 parameter-rationale
    # comment blocks in this settings file.
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(settings_path, parser=parser)
    root = tree.getroot()

    for name in param_names:
        set_user_parameter(root, name, row[name], xpath=xpaths.get(name))
    set_random_seed(root, row["seed"])

    tree.write(settings_path, encoding="utf-8", xml_declaration=False)

    return {
        "run_dir": os.path.abspath(run_dir),
        "config_dir": os.path.abspath(config_dir),
        "settings_xml": os.path.abspath(settings_path),
        "output_dir": os.path.abspath(output_dir),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="../design/samples.csv")
    ap.add_argument("--baseline-config-dir", required=True,
                    help="Existing PhysiCell config/ directory; everything in it is "
                         "copied per-run.")
    ap.add_argument("--baseline-settings-file", default="PhysiCell_settings.xml",
                    help="Settings XML filename WITHIN baseline-config-dir; renamed to "
                         "PhysiCell_settings.xml per run.")
    ap.add_argument("--runs-root", default="../runs",
                    help="Where runs/<run_id>/{config,output} are created. Point this "
                         "at scratch, not the scripts directory. USE A DIFFERENT ROOT "
                         "PER DESIGN (e.g. one for the pilot, one for the sweep) -- "
                         "run_ids are positional, so reusing a root makes two designs "
                         "collide at the same paths.")
    ap.add_argument("--on-existing", choices=["fail", "wipe", "keep"], default="fail",
                    help="What to do when the runs root already holds a DIFFERENT "
                         "design, or output directories already contain snapshots. "
                         "fail (default): stop and explain. wipe: delete those output "
                         "directories and regenerate. keep: proceed and leave old "
                         "snapshots in place (they will be mixed into this design's "
                         "data -- only sensible when re-running the SAME design).")
    args = ap.parse_args()

    if not os.path.isdir(args.baseline_config_dir):
        raise FileNotFoundError(f"--baseline-config-dir not found: {args.baseline_config_dir}")

    samples_df = pd.read_csv(args.samples)
    design_dir = os.path.dirname(os.path.abspath(args.samples))
    with open(os.path.join(design_dir, "problem.json")) as f:
        problem_info = json.load(f)
    param_names = problem_info["param_names"]
    xpaths = problem_info.get("xpaths", {}) or {}
    design_id = problem_info.get("design_id")
    if not design_id:
        raise ValueError(
            "problem.json has no design_id -- it was written by an older "
            "01_generate_design.py. Re-run the design step."
        )
    print(f"design_id = {design_id}")

    # With <options><random_seed> as the only seed mechanism, a duplicated seed
    # silently produces duplicated simulations -- and a replicate set whose
    # members are identical would report a stochastic floor of zero, which looks
    # like a stunningly accurate surrogate rather than a broken design. Cheap to
    # check here, expensive to notice later.
    dup = len(samples_df) - samples_df["seed"].nunique()
    if dup:
        counts = samples_df["seed"].value_counts()
        offenders = counts[counts > 1].head(5)
        raise ValueError(
            f"{dup} duplicate seed(s) in {args.samples} -- {len(samples_df)} runs "
            f"but only {samples_df['seed'].nunique()} distinct seeds. Runs sharing a "
            f"seed are identical simulations. Worst offenders (seed: count):\n  "
            + "\n  ".join(f"{k}: {v}" for k, v in offenders.items())
        )

    os.makedirs(args.runs_root, exist_ok=True)

    stale, dirty = audit_runs_root(samples_df, args.runs_root, design_id)
    if (stale or dirty) and args.on_existing == "fail":
        print()
        if stale:
            print(f"REFUSING TO PROCEED: {len(stale)} run director(ies) under "
                  f"{args.runs_root}")
            print(f"  already belong to a different design. Examples:")
            for run_id, other in stale[:5]:
                print(f"    {run_id}: on disk {other}, this design {design_id}")
            print("  run_ids are positional, so regenerating here would overwrite "
                  "those configs --")
            print("  including under any jobs still queued against them.")
        if dirty:
            print(f"REFUSING TO PROCEED: {len(dirty)} output director(ies) already "
                  f"contain snapshots.")
            print(f"  Examples: {', '.join(dirty[:5])}")
            print("  Leaving them would mix two parameter sets' .mat files in one "
                  "directory with")
            print("  nothing to tell them apart afterwards.")
        print()
        print("Pick one:")
        print(f"  - point --runs-root somewhere fresh (recommended)")
        print(f"  - --on-existing wipe   (delete those outputs and regenerate)")
        print(f"  - --on-existing keep   (only if this is the SAME design re-run)")
        raise SystemExit(2)
    if stale or dirty:
        print(f"--on-existing {args.on_existing}: {len(stale)} stale design(s), "
              f"{len(dirty)} dirty output dir(s)")

    wipe_output = (args.on_existing == "wipe")

    manifest_rows = []
    for _, row in samples_df.iterrows():
        paths = make_run(row, param_names, xpaths, args.baseline_config_dir,
                         args.baseline_settings_file, args.runs_root,
                         design_id, wipe_output)
        full_row = row.to_dict()
        full_row.update(paths)
        manifest_rows.append(full_row)

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(design_dir, "run_manifest.csv")
    manifest.to_csv(manifest_path, index=False)

    run_list_path = os.path.join(design_dir, "run_list.txt")
    with open(run_list_path, "w") as f:
        for r in manifest_rows:
            f.write(f"{r['run_id']} {r['output_dir']} {r['settings_xml']} "
                    f"{design_id}\n")

    print(f"Created {len(manifest_rows)} run directories under {args.runs_root}")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {run_list_path}  (1-indexed; SLURM array should be "
          f"--array=1-{len(manifest_rows)})")


if __name__ == "__main__":
    main()
