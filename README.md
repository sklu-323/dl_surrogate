# DL surrogate: parameter-sweep pipeline

Generates the training data for the direct-vs-autoregressive surrogate
comparison. Built on the same scaffolding as the Morris sensitivity pipelines
(design → per-run configs → SLURM array → post-pass) with the differences
noted below.

**Scope: this pipeline runs the sweep and takes stock of what came out. It does
not rasterize to tensors and does not train anything.** Those are the next
step, see "Not built yet."

```
config/parameters.yaml              the six swept parameters, with the code-review
                                    findings that justify each one
model_source/
  PhysiCell_settings_dl.xml         generated sweep baseline
  main.cpp                          patched
  cancer_immune_3D.cpp              patched
scripts/
  make_baseline_xml.py              produced PhysiCell_settings_dl.xml from -13
  01_generate_design.py             LHS + replicate set, or the corner pilot
  02_make_run_configs.py            per-run config dirs + manifest + run_list
  03_inventory_runs.py              how far did every run get
slurm/
  01_generate_design.slurm
  02_make_run_configs.slurm
  run_physicell_array.slurm
  03_inventory_runs.slurm
  submit_pipeline.sh                chains all four, polling between
```

---

## 1. Source changes (both applied in `model_source/`)

### `cancer_immune_3D.cpp` — `shuffle()`

```cpp
srand(time(0));                      →   UniformRandom()
std::rand() % (i + 1)
```

The old version seeded the C library RNG from **wall-clock seconds** and drew
from a stream `random_seed` does not control. Two runs launched in the same
second got identical shuffles; runs a second apart got different ones;
neither followed the configured seed.

Not cosmetic here. The shuffle decides which position receives which
`proliferation_multiplier` draw in `setup_tissue()`, and under
`setup_embedded_spheroid()` it decides where every macrophage sits — which is
the symmetry-breaking the whole design depends on. Both a reproducible sweep
and a fixed-seed replicate set require it.

Also added a `size() < 2` guard: `positions.size() - 1` on an empty vector
underflows to `SIZE_MAX` and the loop walks off the end. Latent, but real.

### `main.cpp` — config archive went to the wrong directory

```cpp
XML_status = load_PhysiCell_config_file( argv[2] );
sprintf( copy_command , "cp %s %s" , argv[2] , PhysiCell_settings.folder.c_str() );
...
system( copy_command );
PhysiCell_settings.folder = argv[1];   // ← was assigned AFTER the command was built
```

At `sprintf` time `PhysiCell_settings.folder` still held whatever `<save><folder>`
said in the XML, because `argv[1]` hadn't been applied yet. So every run copied
its config to the same *relative* path, resolved against the job's working
directory — and since the SLURM script never `cd`s, a whole array raced to write
one shared `./output/PhysiCell_settings.xml`. The `system()` return is ignored,
so it failed silently when that directory didn't exist.

Harmless to the simulation (the config is already parsed into memory by that
point) but it meant **the per-run config archive never happened**. The
assignment now precedes the `sprintf`, so each run archives the exact config it
ran with next to its own output — which is the provenance you need to verify
after the fact which config a given run actually used.

### `main.cpp` — BioFVM matlab output

```cpp
set_save_biofvm_mesh_as_matlab( false );   →   true
set_save_biofvm_data_as_matlab( false );   →   true
```

**This one is load-bearing and worth verifying on your first test run.** The
surrogate's `oxygen`, `pro_tumoral` and `ecm` channels come from
`output########_microenvironment0.mat`. With those flags false the substrate
fields do not land in that file, so three of the ten channels would simply not
exist. The two `set_save_biofvm_cell_data*` flags stay `false` — those are
BioFVM's basic-agent dumps, separate from and redundant with PhysiCell's own
`_cells.mat`.

After the first run, confirm `output00000000_microenvironment0.mat` exists and
is a few MB. `03_inventory_runs.py` checks this across the whole sweep and
prints a loud warning if the files are missing.

---

## 2. Settings changes

`PhysiCell_settings_dl.xml` was produced from `PhysiCell_settings-13.xml` by
`scripts/make_baseline_xml.py` rather than hand-edited, so every difference is
auditable and re-appliable if the production file moves on. All 78 comment
blocks survive (the transformer and `02_make_run_configs.py` both use
`ET.TreeBuilder(insert_comments=True)`; a plain `ET.parse()` round-trip drops
every comment in the file).

| Setting | From | To |
|---|---|---|
| `x/y/z_min`, `x/y/z_max` | ±900 | **±400** |
| `dx`, `dy`, `dz` | 20 | **20 (unchanged)** → 40³ = 64,000 voxels |
| `max_time` | 43,200 min | **14,400 min** (10 days) |
| `full_data` interval | 60 min | **180 min** (81 frames, indices 0…80) |
| `SVG` enable | true | **false** |
| `omp_num_threads` | 32 | **1** |
| `user_parameters/random_seed` | *(absent)* | **added, `type="int"`** |
| `emt_threshold` | 0.75 | **1e6** |
| `w_emt_pro_tumoral` | 0.7 | **0.0** |
| `w_emt_o2_hypoxic` | 0.3 | **0.0** |
| `cancer_mesenchymal_speed` | 0.4 | **0.0** |
| `macro_embeded_spheroid` | 0 | **1** |
| `init_cancer_count` | 5000 | **1000** |
| `init_macro_count` | 10000 | **300** |
| `FUS` substrate | present | **removed** (7 attachment points) |

Grid is 40³ because you wanted `dx = 20` kept for consistency with your other
implementations. 40 is divisible by 8, so a 3-level U-Net downsamples
40 → 20 → 10 → 5 cleanly.

**The seed is written twice, deliberately.** `<options><random_seed>` already
existed and is what the Morris pipeline wrote, but `create_cell_types()` reads
`parameters.ints("random_seed")` from *user_parameters* — which didn't exist,
so that branch never fired. `02_make_run_configs.py` now writes the same value
to both, so whichever PhysiCell honours, in whichever order, the run is seeded
identically. Both are asserted present, so a baseline missing either fails
loudly rather than producing an unseeded sweep.

**FUS removal** took tree surgery, not one deletion: the `<variable>` block
plus a `<substrate name="FUS">` secretion block and a
`<chemotactic_sensitivity substrate="FUS">` entry in each of the three cell
definitions. The `fus_*` user_parameters were left in place — they're read only
by commented-out code, and `fus_treatment()` (the one live
`find_density_index("FUS")`) is never called from `main.cpp`. If anything was
missed the first run dies immediately at an out-of-bounds substrate index,
which is obvious rather than silent — so verify the pilot before scaling up.

`dt_diffusion` stays at 0.01. At 14,400 min that's 1.44M diffusion steps and
it is the single biggest remaining wall-clock lever if the pilot comes back too
slow — but it's a physics-accuracy choice, so it's left alone pending that
measurement.

---

## 3. Keeping `parameters.yaml` — the decision

Kept, despite only six parameters. Three reasons:

1. **The notes field is the proposal.** The rubric's Proposed Experimentation
   section (30 pts) needs the justification for every range, and the pegging
   and degeneracy findings behind each choice are long. Having them beside the
   bounds means they can't drift from what was actually run.
2. **Swapping an alternate is a one-line edit.** If a corner probe shows one of
   the six moves nothing, flipping `include:` on `max_polarization_step` or
   `m0_damps_threshold` is a YAML change, not a code change. Both are already
   in the file with ranges and rationale, set to `include: false`.
3. **`02_make_run_configs.py` is unchanged** in how it reads the schema, so the
   `xpath` capability carries over for free if a parameter later needs to live
   outside `user_parameters`. None of the six does.

---

## 4. Design collisions and the queue-time hazard

Each run already gets its own config file at its own path, and
`load_PhysiCell_config_file()` runs once at startup, so a **running** job is
immune to anything that happens afterward. Only **queued** jobs are exposed —
and they genuinely are, because `run_id` is positional. Two different designs
both produce `run_00000 … run_NNNNN` at the same paths under the same runs root.

Three layers guard this:

**1. Use a different `--runs-root` per design.** One for the pilot, one for the
sweep. Structurally prevents the problem; everything below is defence in depth.

**2. `02_make_run_configs.py` refuses by default.** Before writing anything it
audits every run directory the design is about to touch, and stops if any
already belongs to a different design or already holds `output*_cells.mat`:

```
REFUSING TO PROCEED: 9 run director(ies) under /scratch/.../runs
  already belong to a different design. Examples:
    run_00000: on disk 20261113T163309_33454ed9, this design 20261113T163312_5d67e019
  run_ids are positional, so regenerating here would overwrite those configs --
  including under any jobs still queued against them.
```

Exits 2 without modifying anything. Override with `--on-existing wipe` (delete
those outputs and regenerate) or `--on-existing keep` (only sensible when
re-running the *same* design).

**3. The array job verifies before launching.** `01` stamps every design with a
`design_id` (UTC timestamp + fingerprint hash, so re-running with identical
settings still yields a new id — the configs on disk get rewritten either way).
`02` writes it into each run directory as `design_id.txt` and as a fourth
column in `run_list.txt`. `run_physicell_array.slurm` compares the two and, on
a mismatch, refuses to run, writes a `STALE_DESIGN` marker, and exits 1:

```
STALE DESIGN -- REFUSING TO RUN
  run_list design_id:  20261113T163309_33454ed9
  on-disk design_id:   20261113T000000_deadbeef
  This run directory was regenerated for a different design after this
  job was queued.
```

Note the exit code. A PhysiCell crash exits 0 on purpose (next section); a
stale design exits 1, because that is a pipeline error rather than an expected
simulation death and should not be hidden. `03_inventory_runs.py` reports the
count so it can't pass unnoticed.

## 5. Truncated runs are kept, not dropped

This is the central difference from the Morris pipelines, and the direct answer
to the boundary-crash problem.

Morris needed complete *(k+1)*-point trajectories, so a run that died early had
to be discarded — scoring it on whatever snapshot it reached would look exactly
like "much less growth," a spurious parameter effect.

A surrogate has no such requirement. **Training pairs are frames.** The state
at t = 5400 min under some parameter set is correct regardless of whether the
run went on to reach 14,400. A crash at day 6 costs you 33 of 81 frames, not
all of them.

So:

- `run_physicell_array.slurm` **always exits 0**, even when PhysiCell dies. The
  real exit code and wall-clock go to `physicell_exit_code.txt` and
  `physicell_wallclock_seconds.txt` in each run directory, and to the log.
  Without this, an expected boundary crash would mark the array task FAILED and
  (in the Morris chain's logic) abort the whole sweep.
- `submit_pipeline.sh` uses `wait_tolerant` for the simulation array and
  `wait_strict` for the other three steps. A broken design or broken config
  generation still aborts; a dead simulation does not.
- `03_inventory_runs.py` records and **never deletes.** It classifies each run
  `complete` / `truncated` / `empty`, counts usable frames, and flags
  `usable=False` below `--min-frames` without removing anything.

Only analyses that genuinely need a full horizon — the extrapolation test, and
any comparison pinned at t = max_time — should filter on
`reached_expected_final`.

One useful diagnostic the inventory reports: whether a truncated run wrote
`final_cells.mat`. `main.cpp` catches `std::exception` and then writes `final`,
so its presence means a C++ exception was caught, and its absence means the
process was killed, segfaulted, or hit the SLURM time limit. Those are
different problems.

**A frame is only usable if both `output########_cells.mat` and
`output########_microenvironment0.mat` exist for that index.** The inventory
pairs them and counts the intersection.

---

## 6. The .mat question

Three things, because this needs correcting in one place:

**Don't convert to XML.** `scipy.io.loadmat` reads PhysiCell's `.mat` files
directly — your own `03_extract_features_cancer_only.py` already does exactly
that. Converting to XML would make the files larger, slower to parse, and lose
nothing in return.

**The DL models never touch `.mat` at all.** The next script in the pipeline
reads each run's `.mat` files **once** and writes a single array of shape
`(T, 10, 40, 40, 40)` in float16, one `.npy` per run. Training then memory-maps
those. Parsing `.mat` inside the dataloader would re-parse the same files every
epoch for no reason.

**There are two `.mat` files per snapshot and you need both.**

| File | Holds | Gives channels |
|---|---|---|
| `output########_cells.mat` | agent table | live/apoptotic/necrotic cancer, M0, M1-, M2-, TAM-weighted density (7) |
| `output########_microenvironment0.mat` | substrate fields on the mesh | oxygen, pro_tumoral, ecm (3) |

For the cell file, the row layout your existing extractor already relies on
holds: row 0 = ID, rows 1–3 = x/y/z, row 5 = `cell_type` (0 cancer, 1 m0,
2 activated macrophage), row 6 = status (`5.0` = alive). The polarization
variables live in the `custom_data` rows further down — index those by name
from the companion `output########.xml`, which lists the variable order, rather
than hard-coding row numbers that shift when `custom_data` changes.

For the microenvironment file, the `multiscale_microenvironment` matrix is one
column per voxel with rows `[x, y, z, voxel_volume, substrate_0, substrate_1,
…]` in substrate declaration order — which after FUS removal is `oxygen, csf1,
damps, pro_tumoral, ecm, mmp`. **Verify that layout against your first real
snapshot before trusting it**; `pcdl` is the safer route if you'd rather not
depend on it, since it reconstructs the mesh geometry for you.

---

## 7. Running it

Dependency check first — this env needs PyYAML and SALib on top of
numpy/pandas/scipy:

```bash
python -c "import yaml, SALib"      # pip install pyyaml SALib if this fails
```

### Pilot first. Always.

```bash
# edit MODE="corners" in slurm/01_generate_design.slurm, and point
# RUNS_ROOT in 02_make_run_configs.slurm at a PILOT-ONLY directory, then
sbatch slurm/01_generate_design.slurm
sbatch slurm/02_make_run_configs.slurm
sbatch slurm/run_physicell_array.slurm --array=1-9
sbatch slurm/03_inventory_runs.slurm
```

Use a separate `RUNS_ROOT` for the pilot and the sweep. `run_id`s are
positional, so sharing a root makes the two designs collide at the same paths —
the guards in section 4 will catch it, but a fresh directory means they never
have to.

9 runs: 8 corners over `cancer_base_proliferation_rate`,
`macro_recruitment_rate`, `m0_pro_tumoral_saturation`, `w_tam_pro_tumoral` as a
resolution-IV half fraction, plus one all-baseline center run. Everything else
held at baseline.

What to read off it:

1. **Per-run wall-clock** (`physicell_wallclock_seconds.txt`). This is the
   gating number. With *W* workers over two days you get `W × 2880 / T_minutes`
   runs and you need ~580. Set `--time` in the array script to roughly 6× *T*.
2. **`frac_of_domain_half_width`** at the high-proliferation corners. If
   anything exceeds ~0.9 the tumor reached the Dirichlet boundary and that
   run's oxygen structure is suspect even for the frames that exist — lower the
   `cancer_base_proliferation_rate` upper bound or widen the domain.
3. **`microenv_missing`** — must be zero, or the `main.cpp` patch isn't in the
   binary that ran.
4. **Whether the corners actually differ.** Compare `n_cancer_alive`,
   `n_macro_activated` and `max_cell_radius_um` across the 8. If a parameter
   moves none of them, swap in an alternate from `parameters.yaml` before
   spending 580 runs on it.
5. **Whether `m2_pro_tumoral` and `tam_polarization` are pegged at 1.0** across
   the `m0_pro_tumoral_saturation` range. This is the finding the whole
   parameter choice rests on; if raising the saturation doesn't un-peg them, the
   M1/M2 balance lever isn't working and the choice needs revisiting.

### Then the sweep

```bash
# set MODE="lhs" in slurm/01_generate_design.slurm
bash slurm/submit_pipeline.sh
```

580 runs: 500 LHS points at one seed each, plus 20 test-split points re-run
with 4 extra seeds. Those 20 × 5 realizations are the replicate set — how much
PhysiCell disagrees with itself, which every surrogate error gets reported
against. They sit in the test split on purpose, so a surrogate prediction can be
compared directly against a 5-member ABM ensemble at the same parameters.

### Storage — check your quota before launching

Rough per-run raw output: ~2.5 MB per `_cells.mat` × 81 plus ~5 MB per
`_microenvironment0.mat` × 81 ≈ **600 MB/run**, so **~350 GB** across 580 runs.
The rasterized tensors are far smaller (~60 GB total at float16). The right
pattern is to rasterize at the end of each array task and delete that run's raw
output immediately — worth wiring in before the full sweep, not after.

---

## 8. Design file reference

`samples.csv` columns: `run_id`, `design_id`, `design_point`, `replicate_id`,
`seed`, `split`, `is_replicate_point`, (`corner_label` in pilot mode), then one
column per swept parameter in real units.

`run_list.txt` columns: `run_id  output_dir  settings_xml  design_id`. The first
three are what the executable needs; the fourth is the stale-design check.

`split` is assigned **at the run level, here, at design time** — not at training
time. Frames within one run are nearly identical to their neighbours, so a
random split over frames would put frame 40 of a run in train and frame 41 in
test and report a meaningless score. Fixing membership in the design file makes
that impossible to get wrong later. The learning-curve x-axis is likewise
*number of simulations*, not number of frames.

Seeds are `base_seed + design_point*10 + replicate_id` — deterministic,
collision-free for `replicate_id < 10`, and **different for every sweep point**.
That's the opposite of the Morris strategy, on purpose: Morris needed a fixed
seed within a trajectory so an elementary effect wasn't partly a different
stochastic draw, whereas a surrogate should learn the parameter-to-behaviour
map rather than memorize one noise realization.

---

## 9. Not built yet

- **Rasterizer** (`04_rasterize.py`): `.mat` → `(T, 10, 40, 40, 40)` float16
  `.npy` per run, plus raw-output deletion. The immediate next step.
- Dataset assembly, the two architectures, the controls, and the metrics.

---

## 10. Tested

Everything except PhysiCell itself was exercised locally before delivery:
design generation in both modes (6 parameters, 500 LHS points → 580 runs, 20
replicate points all landing in the test split, full bound coverage, unique
seeds); per-run config generation against a synthetic baseline config (seed in
both locations, all six parameters written, EMT-off and FUS-removal carried
through, all 78 comments surviving the per-run write, sibling config files
copied); and the inventory against synthetic output covering complete,
truncated-with-caught-exception, truncated-killed, empty,
missing-microenvironment, and boundary-hugging runs.

Also tested: the design-collision guards end to end — fresh design into a fresh
root succeeds; re-running the same design over existing output refuses with exit
2; a different design into an occupied root refuses and names both ids;
`--on-existing wipe` clears and regenerates; the array script's stale-design
guard exits 1 and writes its marker; and the inventory surfaces that marker.

That earlier test is how the 81-vs-80 frame count got caught: PhysiCell writes
index 0 at t = 0, so a complete run holds indices 0…80 inclusive. Off by one
and every complete run reads as truncated.
