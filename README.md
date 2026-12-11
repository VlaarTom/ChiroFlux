# ChiroFlux

Collective-variable creation and analysis for TIS/RETIS path sampling with
[infretis](https://github.com/infretis/infretis).

Given a simulation — its `.toml` config, its `infretis_data.txt` path table and a
folder of per-path CV trajectories — ChiroFlux answers *which collective
variables actually decide the outcome*: which CVs separate reactive from
non-reactive paths, or one simulation from another (e.g. two enantiomers).

Every analysis is WHAM-weighted, so paths sampled in different TIS ensembles are
combined without bias, and everything is resolved **per interface**.

**Contents**

1. [Installation](#installation)
2. [Modules](#modules), in alphabetical order, each with the commands it provides
3. [Conventions shared by the commands](#conventions-shared-by-the-commands)
4. [Using ChiroFlux from Python](#using-chiroflux-from-python)
5. [Known issues](#known-issues)

---

## Installation

### Base install

```bash
pip install -e .
```

### Optional extras

`chiroflux train-deeptda` additionally needs torch, lightning and [mlcolvar](https://mlcolvar.readthedocs.io/en/stable/),
which are kept out of the base install because they are large:

```bash
pip install -e '.[deeptda]'      # add the DeepTDA stack
pip install -e '.[dev]'          # pytest + ruff
```

chiroflux never imports infretis - it only reads its output files - so an
environment for the analysis does not need infretis unless you also run
simulations from it.

### GPU acceleration

Two flags move the slowest steps of `shap-ml` and `shap-enantiomer` to the GPU:
`-shap-device` and `-svm-device` (what they do and how much they gain is under
[`shap_analysis`](#shap_analysis)). Both need extra packages.

**A new environment** needs no special sequence. `shap`'s GPU TreeSHAP lives in
the CUDA build of the conda package (the PyPI wheels carry no CUDA extension),
so take `shap` from conda-forge and everything else from pip:

```bash
conda create -n chiroflux_gpu -c conda-forge python=3.13 "shap=0.52.0=cuda129*"
conda activate chiroflux_gpu
pip install -e '.[gpu,deeptda]'
```

pip resolves cuML and torch together in one transaction and picks a mutually
compatible CUDA runtime. Verify with:

```bash
python -c "import importlib.util as u; print(u.find_spec('shap._cext_gpu') is not None)"   # -shap-device gpu
python -c "import cuml, torch; print(cuml.__version__, torch.cuda.is_available())"          # -svm-device gpu
pytest
```

**Migrating an existing environment** is harder, and only because pip will not
renegotiate an already-installed torch. If yours is a cu128 build, pip keeps it
and then takes the newest cuML, which wants CUDA 12.9 - a mismatch that shows
up at runtime as `CUDA_ERROR_INVALID_IMAGE`. In that case:

```bash
conda create --name myenv_gpu --clone myenv          # keep a fallback

pip install --upgrade "torch==2.13.0+cu129" torchvision \
    --index-url https://download.pytorch.org/whl/cu129
pip install -e '.[gpu]'

# orphaned CUDA 13 packages, if any, also cause CUDA_ERROR_INVALID_IMAGE
pip uninstall -y nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc \
    nvidia-cuda-runtime nvidia-cudnn-cu13 nvidia-cufft nvidia-cufile \
    nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-cusparselt-cu13 \
    nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx

# those packages share one nvidia/ tree, so the uninstall above deletes files
# torch owns (libcudnn.so.9 among them) - put them back
pip install --force-reinstall --no-deps \
    nvidia-cudnn-cu12==9.20.0.48 nvidia-cusparselt-cu12==0.8.1 \
    nvidia-nccl-cu12==2.29.7 nvidia-nvshmem-cu12==3.4.5
```

Skipping the last step leaves torch broken, so `train-deeptda` stops working
while cuML starts. Run `pytest` and a `torch.cuda.is_available()` check before
trusting a migrated environment - and prefer the fresh environment above, which
needs none of this.

### Development

```bash
pytest          # packaging/CLI wiring, shared helpers, weighting maths
ruff check .
```

### Running a command

```bash
chiroflux --help
chiroflux COMMAND --help
```

Options use a single dash (`-toml`, `-cv-dir`); see
[Option spelling](#option-spelling).

---

## Modules

Every analysis lives in its own module under `src/chiroflux/`. The commands a
module provides are listed with it; modules without a command are support code
the others are built on.

| Module | Command(s) | What it does |
| --- | --- | --- |
| [`chiral_interface_analysis`](#chiral_interface_analysis) | `chiral-extract`, `chiral-merge-cache`, `chiral-compare` | L vs D at the lipid stereocentres: per-frame contact features cached from the trajectories, then compared by depth. |
| [`chiral_plot`](#chiral_plot) | `chiral-plot` | Redraws the figures of a `chiral-compare` result from its tables. |
| [`cli`](#cli) | `chiroflux` | The command-line entry point; loads each command's module lazily. |
| [`crossings`](#crossings) | `prepare-crossings` | Keeps the frames the SHAP commands use, once, optionally with the `chiral-extract` features added; read with `-crossings`. |
| [`cv_compare`](#cv_compare) | `cv-compare` | Every per-path CV compared between two simulations, or reactive vs unreactive paths, along the order parameter. |
| [`cv_generation`](#cv_generation) | `generate-cvs` | Computes the per-frame CVs from the MD trajectories into per-path `.txt` files. |
| [`cv_histograms`](#cv_histograms) | `histograms` | Weighted CV histograms, statistics and 2D maps over a path ensemble. |
| [`cv_plot`](#cv_plot) | `cv-plot` | Redraws the figures of a `cv-compare` result from its tables. |
| [`cvs`](#cvs) | — | Transforms on a loaded CV matrix: angle folding, z re-referencing, symmetry corrections, renames. |
| [`dynamics`](#dynamics) | `dynamics` | Time-resolved CV features in a window around each crossing. |
| [`leaflet_index`](#leaflet_index) | `leaflet-index` | Writes the `CN_*.ndx` leaflet groups, assigned per lipid rather than per atom height. |
| [`membrane_compare`](#membrane_compare) | `membrane-compare` | The `membrane-spatial` output of two path classes, or two runs, compared bin by bin in permeant depth. |
| [`membrane_spatial`](#membrane_spatial) | `membrane-spatial` | Membrane structure around the permeant: order, tilt, thickness, curvature, deformation, water, diffusion, 2-D maps. |
| [`neighbours`](#neighbours) | `neighbours` | Lipid neighbour composition around the permeant per slab, with enrichment statistics. |
| [`panels`](#panels) | — | The section titles that group options in every command's `--help`. |
| [`pathdata`](#pathdata) | — | Reads a simulation: `.toml`, path table, per-path CV files, WHAM path weights. |
| [`permeant_index`](#permeant_index) | `permeant-index` | Writes the permeant-side `.ndx` files, checked against the topology's bonds. |
| [`permeation_process`](#permeation_process) | `permeation` | Permeability from the solubility-diffusion resistance integral. |
| [`plotting`](#plotting) | — | The plots shared between analyses. |
| [`preference_compare`](#preference_compare) | `preference-compare` | Differences the DOPC/POPC contact preference of two simulations along the OP. |
| [`prepare_deeptda_data`](#prepare_deeptda_data) | `prepare-deeptda-data`, `prepare-deeptda-data-ld` | Builds weighted frame-level DeepTDA training sets. |
| [`principal_component_analysis`](#principal_component_analysis) | `pca` | Weighted PCA of the CV space, optionally on a joint two-simulation basis. |
| [`sasa`](#sasa) | `sasa` | Weighted solvent-accessible surface area profile across the membrane. |
| [`sasa_compare`](#sasa_compare) | `sasa-compare` | Compares two SASA profiles with a bootstrapped difference. |
| [`shap_analysis`](#shap_analysis) | `shap-ml` | WHAM-weighted classifiers per interface, explained with SHAP: which CVs decide reactivity. |
| [`shap_analysis_ld`](#shap_analysis_ld) | `shap-enantiomer` | The same, with *which simulation* a row came from as the label, on crossings or on frames per depth window, beside drift and run-level controls. |
| [`statistical_analysis`](#statistical_analysis) | `statistics` | Model-free weighted effect sizes per interface. |
| [`train_deeptda`](#train_deeptda) | `train-deeptda` | Trains a 2-state DeepTDA CV on a `prepare-deeptda-data` dataset. |

### `chiral_interface_analysis`

**Commands:** `chiral-extract`, `chiral-merge-cache`, `chiral-compare`

L vs D comparison built on the diastereomeric-contact mechanism of Hu et al.
(Nat. Chem. 2021): ddG and observables by depth, the implied ln(P_L/P_D), sn-2
vs sn-1 H-bonding, pose maps, contact lifetimes and glycerol response, with
block-bootstrap errors over paths.

- `chiral-extract` reads each trajectory once and caches per-frame features at
  the lipid stereocentres (depth, pose in the glycerol body frame, H-bond
  partners, glycerol dihedrals) for `chiral-compare`.
- `chiral-merge-cache` merges the caches of one stage that was extracted in
  several places. Chunk files of the same name hold different paths when a
  stage was extracted in parts, so their entries are combined; a path cached
  twice from different `traj.txt` files stops the merge before anything is
  written.
- `chiral-compare` runs the comparison. Its figures can be redrawn with
  [`chiral-plot`](#chiral_plot).

`chiral-extract` and `chiral-compare` work from the raw trajectories rather than
the CV files. Extract once per stage, then compare all stages in chain order
(entry, internal, escape), so that the stages combine into one equilibrium
ensemble:

```bash
for stage in infinit_entry infinit_internal infinit_escape; do
  chiroflux chiral-extract -tpr L/$stage/gromacs_input/topol.tpr -permeant pro_yne \
                           -load-dir L/$stage/load -workers 32
done   # same for D
chiroflux chiral-compare -runs-l L/infinit_entry,L/infinit_internal,L/infinit_escape \
                         -runs-d D/infinit_entry,D/infinit_internal,D/infinit_escape \
                         -data-l post/infretis_data.txt -data-d post/infretis_data.txt
```

Each stage's cache goes to `chiral_cache/` inside its run directory, where
`chiral-compare` finds it, so the stages can be extracted separately and from
anywhere. The cache is kept small in inodes: `-paths-per-file` paths (default
500) share one `.npz`, and the trajectories are read without MDAnalysis's usual
hidden `.xtc_offsets.npz`/`.lock` files. A rerun only extracts paths that are
not cached yet or whose `traj.txt` changed. `chiral-compare` reads only the cache
and each path's `traj.txt`/`order.txt`, not the trajectories.

#### Permeant conformation, two-donor contacts and lipid torsions

**Cache version 5 added these. Older caches are ignored, so every stage has to
be re-extracted.** `chiral-extract` lists, once, any feature the topology lacks
the atoms for; that feature is NaN.

What extraction stores:

- **The permeant's conformation:**
  - the pucker torsion χ1;
  - the side of the N–H (H–N–CA–C);
  - the O=C–X–H torsion: the COOH for `pro`, the amide for `pro_yne`;
  - the H···acceptor distances of the intramolecular N–H···O=C and X–H···N
    bonds.

  The torsions are stored in L's sign convention (D's negated), so one
  definition holds for both enantiomers.
- **Choline N⁺ next to a permeant acceptor**, within 4.5 Å.
- **The contacted lipid's sn-2 and sn-1 carbonyl orientations**, with their
  mean over all lipids.
- **Eight more lipid torsions**, for the contacted lipid and for all lipids:
  - rotation about C2–O21 and the start of the sn-2 chain;
  - the same two for sn-1;
  - the glycerol–phosphate–choline link.

What `chiral-compare` adds:

| output | what it tests |
| --- | --- |
| `depth_profiles.csv`, new rows | populations of `endo` (Cγ-endo), `nh_cis` (N–H on the carboxyl side), `co_anti`, `ihb_nh_o`, `ihb_xh_n` and `bidentate` (both donors on one lipid), plus `n_chol_acc`, `co2_n`/`co1_n` (contacted lipid) and their `_bulk` means |
| `bidentate_pairs.csv` | frames with both donors H-bonded to the same lipid, by acceptor pair (e.g. `PO4+CO_sn2`), per contact depth |
| `ddG_by_bidentate_state.csv` | which two-donor state carries the free-energy difference |
| `conformers_by_contact.csv` | each conformer's population given each donor's H-bond partner |
| `lipid_conformers.csv`, `lipid_torsions.csv`/`.npz` | g−/t/g+ populations and 30° distributions of the new lipid torsions, contacted vs bulk, and the contact-induced shift |

These conformer labels are the same in both mirror images, so L − D is the test.

The blocking analysis follows `Cg-endo` and `two donors on one lipid`. It
reports `O=C-X-H anti` without letting it choose the block: the COOH turns anti
so rarely that paths inherit the state rather than sample it. Its rows
(`co_anti`, `ihb_xh_n`) therefore have error bars that are too small, and
`block_choice.csv` says what block they would need.

Each cache chunk is roughly twice as large in memory as before. If memory runs
short, lower `-workers`.

### `chiral_plot`

**Command:** `chiral-plot`

Redraws the figures of a `chiral-compare` result from its tables, so they can
be remade anywhere the CSVs are, without the cache or the runs: the free
energy and ddG by depth, every depth profile, contact and H-bond lifetimes and
survival curves, H-bond partner fractions, the pose maps around the lipid
stereocentre, and the split-half, blocking and drift checks. The reactive and
unreactive subfolders and the unweighted repeat that `chiral-compare` writes
get the same figures.

L is blue and D orange, a filled marker means q_bh < 0.05 (BH within its own
table), a hollow one means not significant or too few frames to test, and bands
are 95% bootstrap intervals.

### `cli`

**Command:** `chiroflux`

The command-line interface. Each subcommand's module is imported only when that
command runs: the full analysis stack (shap, scikit-learn, lightgbm, pandas,
matplotlib) costs a couple of seconds to import, and `chiroflux --help` imports
nothing beyond typer. The short help strings are therefore kept in `cli.py`
rather than read from the functions.

### `crossings`

**Command:** `prepare-crossings`

Prepares what [`shap-ml`](#shap_analysis) and
[`shap-enantiomer`](#shap_analysis_ld) read from a stage, once. Optionally
it adds the [`chiral-extract`](#chiral_interface_analysis) features of the same
frames as extra CVs.

Both SHAP commands use a path's CVs only at the first frame where the order
parameter reaches each interface. That frame is always one where the order
parameter sets a new maximum along the path, so `prepare-crossings` keeps only
those frames:

- They contain the first crossing of **any** interface grid: the run's own
  interfaces, and the common L/D grid that `shap-enantiomer` builds.
- They are about 2% of the rows: L entry keeps 344 500 of 18.4 million.
- The SHAP commands then get the same values as from the CV files, without
  parsing every file on every run.

```bash
chiroflux prepare-crossings -cv-dir ML_mda -cache-dir chiral_cache -workers 12 \
                            -out crossings.npz
chiroflux shap-ml -toml infretis.toml -data infretis_data.txt -crossings crossings.npz
chiroflux shap-enantiomer -dir-l L/stage -dir-d D/stage \
                          -crossings-l crossings.npz -crossings-d crossings.npz
```

L entry (27 GB of CV files) takes about a minute with 12 workers. The table is
264 MB.

#### The chiral-extract columns

With `-cache-dir`, the cache of the **same** stage is joined in:

- Each cached column is added as `CX_<column>`.
- Each donor's H-bond partner becomes 0/1 columns `CX_hb_<donor>_<class>`.
  - Donor `NH` is the ring N–H.
  - `XH` is the second donor: the COOH O–H, or the amide N–H of `pro_yne`.
  - All zero means no H-bond.
- `CX_bidentate` is 1 when both donors are H-bonded to one lipid.
- The bulk histograms are left out.

Any cache version is read, because every chunk names its own columns.

The cache holds every phase point of `traj.txt`, while `generate-cvs` may
delete the first and/or last. Line 3 of each CV file records how many phase
points there were and which were deleted, and the join uses it:

- CV-file row *i* is cache row *i* + 1 if the first was deleted, else row *i*.
- The cache must hold exactly that many rows.

A path gets NaN in every `CX_` column, and so drops out of SHAP, when:

- it is not in the cache,
- its row counts disagree,
- its line 3 predates the frame-mapping fix,
- or, with `-load-dir`, its `traj.txt` no longer matches the cache entry. A
  missing `traj.txt` is counted but kept.

`prepare-crossings` prints these counts. It also prints r(`CX_z`, OP): near
+1 for a run that entered from −z, near −1 for one that entered from +z.

The SHAP commands then print how much plus-path WHAM weight still has the `CX_`
columns. `-exclude CX_` leaves them out.

**Using the `CX_` columns in SHAP:**

- **Raw contacted-lipid columns.** `CX_pose_*`, `CX_axis_l*`, `CX_chi_l*`,
  `CX_glyc_*`, `CX_co1_n`/`CX_co2_n` and `CX_ltor_*` describe the *nearest*
  lipid stereocentre at any distance. `chiral-compare` uses them only within
  0.7 nm of it. Here they are raw, so read them together with `CX_d_c2`.
- **Duplicates split importance.** Two copies of one feature share its SHAP
  importance, so exclude one of each pair:
  - `CX_conf_r_nh_o` is `PRO_rHB_NH_O`; `CX_conf_r_xh_n` is `PRO_rHB_OH_N`
  - `CX_d_c2` is the smallest `PRO_rMin_*_C2_*`
  - `CX_conf_chi1`, `CX_conf_tau_nh` and `CX_conf_tau_co` are `PRO_dih_chi1`,
    `PRO_dih_NH` and `PRO_dih_OH` with D's sign reversed.
- **Corrections in `shap-enantiomer`.** The table below assumes L and D entered
  from opposite faces, as in the PRO runs.

| `CX_` columns | what they are | correction |
| --- | --- | --- |
| `CX_conf_*` | torsions already stored with D's sign reversed | none; **not** `-mirror-*` |
| `CX_cos_chi_n` | permeant pseudovector against the leaflet normal: D = −L by construction | `-mirror-d` |
| `CX_chi_l*` | the same pseudovector in the contacted lipid's frame; inherits part of that sign (`chiral-compare` treats `chi_lz` as D ≈ −L) | `-mirror-d`, or exclude |
| `CX_z` | stereocentre depth, signed along lab z | `-mirror-d` (×−1; `-flip` would give 180 − z) |
| `CX_cos_axis_n`, `CX_co*_n` | already folded onto each leaflet's outward normal | none |
| `CX_pose_*`, `CX_axis_l*`, `CX_glyc_*`, `CX_ltor_*`, counts, `CX_hb_*` | lipid-frame vectors, lipid torsions, true scalars | none |

The torsions are in degrees. `-angle-cols` folds them to a cosine, which loses
the sign: endo/exo for `CX_conf_chi1`, g+/g− for the lipid torsions. The tree
models can use the raw degrees.

### `cv_compare`

**Command:** `cv-compare`

Every CV of the per-path files compared between two simulations (or the
reactive and unreactive paths of one) along the signed order parameter, all
stages combined with `chiral-compare`'s weights: mean, SD and effect size d per
OP bin, the distributions per OP window (shift vs spread vs tails), a ranking of
the CVs, and their CV × CV correlations, with block-bootstrap errors and BH q.
[`cv-plot`](#cv_plot) redraws its figures.

`cv-compare` takes the run directories of each stage, like `chiral-compare`, but
reads the CV files (`ML_mda/` inside each run) instead of a cache, plus
`load/<path>/order.txt` and `wham/`. With `-runs-b` it compares two simulations;
without it, the reactive and unreactive paths of `-runs-a`:

```bash
chiroflux cv-compare -runs-a L/infinit_entry,L/infinit_internal,L/infinit_escape \
                     -runs-b D/infinit_entry,D/infinit_internal,D/infinit_escape \
                     -label-a L -label-b D -exclude z_,Box -workers 16
chiroflux cv-plot -in-dir cv_compare -top 30 -O     # redraw, e.g. after copying the folder
```

Start from `cv_overview.png` (the CVs that differ most, along the path) and
`ranking.csv`; `profiles/` and `distributions/` show each CV in detail.

#### Inbound and outbound frames

`-direction inbound` keeps only the frames at which the OP is increasing along
the path (the way a crossing goes), `-direction outbound` those at which it is
decreasing (back toward the entry side); the default `all` keeps every frame.
The direction is the sign of each path's own OP gradient (central differences
over the phase points in path order). Write each direction to its own
`-out-dir`:

```bash
chiroflux cv-compare -runs-a L/infinit_entry,L/infinit_internal,L/infinit_escape \
                     -direction inbound  -out-dir cv_compare_L_classes_in
chiroflux cv-compare -runs-a L/infinit_entry,L/infinit_internal,L/infinit_escape \
                     -direction outbound -out-dir cv_compare_L_classes_out
```

An unreactive path starts and ends at λA, so its time reverse is in the
ensemble with the same weight, and reversing a path swaps its inbound and
outbound frames. For the unreactive paths the two directions therefore have the
same distribution of every configurational CV: a difference between them is
sampling noise, which makes it a convergence check. Reactive paths have no
reversed partner; their inbound frames are the crossing and their outbound
frames its recrossings. A folder where one side has paths but no frames in the
chosen direction is skipped with a message.

#### Two runs that entered from opposite faces

The OP column is each run's own infretis order parameter, so the stages of
both runs already line up on the axis (entry at −25 → −13.5) whichever face
they entered from. **Do not use `-flip-op-b` for that case.** It bins B on −OP,
so B's entry stage lands on A's escape and the per-stage folders share no
frames. What does need correcting is the lab frame: B's entry leaflet is A's
exit leaflet, and anything signed along z changes sign. For the L/D proline
runs (L entered from below, D from above):

```bash
chiroflux cv-compare  <-runs-a/-runs-b/... as above> \
  -swap-leaflets-b \
  -exclude z_,tiltN \
  -angle-cols PRO_ang_C_CG,PRO_r_plane_chiral,PRO_cen_vec \
  -sym-angle-cols PRO_r_plane,PRO_r_plane_arccos \
  -flip-b PRO_ang_C_CG,PRO_r_plane_chiral,PRO_cen_vec \
  -mirror-b PRO_sign_vol,PRO_dih_,PRO_hCN_,PRO_nCos_,_def,curvH,'_tilt$',PRO_mode_ \
  -phase-shift-b PRO_CP_phi2
```

| CVs | why | correction |
| --- | --- | --- |
| every `_u_`/`_l_` column | B's entry leaflet is the other one | `-swap-leaflets-b` |
| `z_*` | raw lab z positions; no sign change makes them comparable | exclude |
| `PRO_ang_C_CG`, `PRO_r_plane_chiral`, `PRO_cen_vec` | angle of a true vector against +z | `-flip-b` |
| `Mem_*_def`, `*_defDeep`, `*_curvH`, `Mem_*_tilt`, `PRO_mode_*` | signed along lab z (the last two are already cosines, so `-flip-b`, which would give 180 − cos, is wrong for them) | `-mirror-b` |
| `PRO_sign_vol`, `PRO_dih_*`, `PRO_hCN_*`, `PRO_nCos_*` | chirality-odd; hCN/nCos use the molecule's own frame, so the face does not matter | `-mirror-b` |
| `PRO_CP_phi2` | puckering phase; the mirror image is half a cycle away | `-phase-shift-b` |
| `PRO_r_plane`, `PRO_r_plane_arccos` | PCA ring normal with an arbitrary sign | compare as cos² |
| `PRO_azim_*`, `Mem_*_swirl*` | odd under the enantiomer *and* under the face flip, so the two cancel | none |

Patterns are substrings; `'_tilt$'` is anchored to the end of the name so
it leaves the `Mem_*_tiltN` counts alone (quote it in the shell). They are
excluded here anyway, since excluding them is the only option in older
versions.

#### Populations of a state: `-indicators`

The mean of an angle with two states does not tell how the frames split
between them, and on a periodic axis it is no mean at all (anti at +179° and
−179° average to syn). `-indicators` adds a 0/1 column per state. Its mean in
an OP bin is the population of that state there, so `profiles.csv` gives the
population along the path with CI and q like any other CV:

```bash
chiroflux cv-compare  <-runs-a/-runs-b/... and the corrections above> \
  -indicators 'PRO_anti=abs(PRO_dih_OH)>90,PRO_endo=PRO_dih_chi1>0'
```

A test is `COL>v`, `COL>=v`, `COL<v`, `COL<=v` or `lo<COL<hi` (`<=` allowed),
with `abs(COL)` for |COL|.

- **Joint states.** Tests joined by `&` must all hold, e.g.
  `endo_cis=PRO_dih_chi1>0&abs(PRO_dih_NH)<90`. Two enantiomers can agree on
  every state on its own and still differ in how often the states combine.
- **Switching rates.** `NAME=flip(TEST)` is 1 at each frame where that state
  changes before the next frame. Its mean per bin is the switching rate per
  frame step, by where along the path it happens; divide by the frame spacing
  for a rate in time. Switches faster than the frame spacing are missed.

Each test acts on its CV in the file's units, never on the cos of
`-angle-cols`, after B's corrections of that CV. So write it in A's convention:

- With `-mirror-b PRO_dih_`, D's χ1 is negated first, and `PRO_dih_chi1>0` is
  Cγ-endo for both enantiomers.
- syn/anti (|τ| ≷ 90°) does not change under the mirror anyway.

Indicators are added whatever `-cv-cols` and `-exclude` leave, and
`columns.csv` records each one's test.

The blocking analysis includes the indicators. A slow state that the paths
inherit rather than sample, such as the anti COOH, then sets a large block,
and the CIs widen to match.

### `cv_generation`

**Command:** `generate-cvs`

Computes the per-frame CVs from the MD trajectories and writes the per-path
`.txt` files (see [Input layout](#input-layout)) that most other commands read.
It needs the trajectories, the topology and the `.ndx` index files alongside
them; write those with [`permeant-index`](#permeant_index) and
[`leaflet-index`](#leaflet_index). Besides `generate-cvs`, only
`membrane-spatial`, `neighbours`, `sasa` and `chiral-extract` read
trajectories; everything else works from the CV files or from those commands'
output.

Which symmetry correction each of its chirality CVs needs when two simulations
are compared is tabulated under
[`shap_analysis_ld`](#which-correction-the-geometry-resolved-chirality-cvs-need).

**Ring pucker.** `PRO_dih_chi1` (N–CA–CB–CG) and `PRO_dih_chi2` (CA–CB–CG–CD)
are the pyrrolidine torsions. Their signs name the pucker:

| enantiomer | Cγ-endo | Cγ-exo |
| --- | --- | --- |
| L (S) | χ1 > 0, χ2 < 0 | χ1 < 0, χ2 > 0 |
| D (R) | χ1 < 0, χ2 > 0 | χ1 > 0, χ2 < 0 |

Cγ-endo means CG is on the carboxyl carbon's side of the plane through CA, CB,
CD and N. Endo/exo is defined against the carboxyl, so it is the same in both
mirror images, while the torsions change sign. That is why the χ columns take
`-mirror-*` like the other `PRO_dih_*`.

`PRO_CP_phi2` carries the same information as a phase. Which of its values is
endo depends on the twist of the ring, so label puckers with χ1.

**Ring nitrogen, intramolecular H-bonds, choline contacts.**

- `PRO_dih_NH` (H01–N–CA–C) says which side of the ring the N–H points to.
  |τ| < 90° is the carboxyl's side. The ring nitrogen inverts, so this is a
  real two-state coordinate, not just a vibration.
- `PRO_rHB_NH_O`, `PRO_rHB_NH_O01` and `PRO_rHB_OH_N` are the H···acceptor
  distances (nm) of the intramolecular N–H···O=C, N–H···O(H) and O–H···N
  H-bonds. Below about 0.25 nm the bond is made; O–H···N needs the anti COOH.
- `PRO_chol_O` and `PRO_chol_N` count the choline N⁺ within 0.45 nm of the
  carboxyl oxygens and of the ring N. These are cation–dipole contacts, which
  H-bond counts cannot see, because the lipids have no donors.

**Swirl of the lipids around the permeant.**

- `Mem_{u,l}_swirlPN` and `Mem_{u,l}_swirlPC` are the mean (r̂ × t̂)·ẑ over the
  lipids within 1 nm in the plane, where t is each lipid's P→N (headgroup) or
  P→C2 (glycerol) vector. +1 means every one points anticlockwise about the
  permeant seen from +z, −1 clockwise, and 0 is no net turn.
- A chiral permeant could twist its neighbourhood one way, so this is a
  membrane-side chirality test.
- It is a pseudoscalar about lab +z, like `PRO_azim_*`. It needs `-mirror-*`
  between enantiomers that entered from the same face, and no correction
  between opposite faces.
- An intrinsic swirl of the R-lipid leaflet also enters, with opposite signs
  in the two leaflets, so compare it against the far leaflet's column.
- For each phosphorus of a leaflet's P group (`ZCOM_index.ndx` groups 3 and
  4), the tip is that same lipid's N or glycerol C2, found by residue. A lipid
  without exactly one such atom leaves the column at 0, with a warning. The
  ZCOM "C2" groups (9, 10) cannot serve as tips: they hold C21–C23, three per
  lipid. So `z_C2_T`/`z_C2_B` are the height of the sn-2 ester, not of the
  glycerol C2.
- With about 4 lipids per leaflet within 1 nm, one frame is noisy. In the
  PRO_neutral reference frames, random points give an SD of about 0.3 (P→N)
  and 0.18 (P→C2) around a mean of 0, so only averages over many frames mean
  anything.

All these columns are the last ones in the file. CV files written before they
existed lack them; `cv-compare` lists those paths per stage, with the numbers
to rerun `generate-cvs -O` on.

### `cv_histograms`

**Command:** `histograms`

Weighted CV histograms, statistics and 2D maps over a path ensemble, optionally
merging a second simulation onto a common OP axis. Requires a `-ranges` file.

#### Histogram binning: the `-ranges` file

`chiroflux histograms` requires `-ranges`, a TOML file giving the binning for
every CV:

```toml
[ranges]
"OP_Lamb" = [-25, -13.5, 125]     # min, max, n_bins
"Mem_APL" = [0.6, 0.9, 60]

[ranges_nr_minus]                 # overrides for ("non-reactive", "minus")
"OP_Lamb" = [-36, -24, 120]
```

Start from [`examples/column_ranges.toml`](examples/column_ranges.toml) (every
one of the 174 columns `generate-cvs` writes, binned to cover the L and D
proline runs) and copy it per simulation:

```bash
cp examples/column_ranges.toml L/ranges.toml    # then edit the OP window
chiroflux histograms -cv-dir L/ML -weights L/path_weights.txt -ranges L/ranges.toml
```

These ranges are genuinely per-simulation — each run covers a different OP
window — which is why they are an input rather than a constant in the code.
Keeping them inline is what produced four divergent copies of the original
script, differing only in configuration. There is deliberately **no default**:
the binning determines every histogram in the output, so a plausible-but-wrong
fallback would be worse than refusing to run. Malformed entries (wrong length,
`max <= min`, zero bins) are rejected with the offending column named.

### `cv_plot`

**Command:** `cv-plot`

Redraws the figures of a [`cv-compare`](#cv_compare) result from its tables, so
they can be remade anywhere the tables are: the effect map of the CVs that
differ most along the order parameter, the ranking, shift-vs-spread per OP
window, the CV × CV correlations, the blocking check, every CV's profile per
family, and per-CV distribution maps. A is blue and solid, B orange and dashed;
filled markers are q < 0.05.

Each `distributions/<cv>.png` draws the histogram of every OP window from the
entry stage's λA to the escape stage's λB: one row for OP < 0 and one for
OP > 0 (the midplane, OP 0, is always a window edge), each in OP order, so with
the default `-window-step 5` and stages at ±13.5 and ±25 that is −25/−20,
−20/−15, −15/−13.5, −13.5/−10, −10/−5, −5/0 and the same on the positive side.
A window keeps its column in every folder: one without frames (outside a stage
folder's stage) is drawn empty, one with too few frames to test is marked
"not tested". A side with more than six windows wraps onto a second row.

### `cvs`

**Support module, no command.** Transforms on an already-loaded CV matrix:
angle→cos folding, z re-referencing, enantiomer mirrors / entry flips / renames,
frame subsampling. Depends on numpy only. These are what the
[symmetry corrections](#aligning-angle-conventions-between-two-simulations) of
the two-simulation commands apply.

### `dynamics`

**Command:** `dynamics`

Time-resolved CV features in a window around each crossing: fluctuation
amplitude, autocorrelation time, and lead/lag event ordering against the order
parameter. Optional FFT features, with a built-in redundancy check against
them. `-align event` anchors on the outcome instead (reactive: crossing
`-event-op`; unreactive: turning point) and writes class-averaged traces around
it.

### `leaflet_index`

**Command:** `leaflet-index`

Writes the `CN_*.ndx` leaflet groups, assigning each lipid to a leaflet once
from its own headgroup phosphorus and then writing every marker of that residue
to the matching group. A chain carbon never votes on its own leaflet, so chain
interdigitation stops mattering and the groups come out equal by construction.
Why that matters is under
[Known issues](#leaflet-labels-are-unreliable-for-the-deep-chain-carbons).

```bash
chiroflux leaflet-index -topology gromacs_input/topol.tpr \
                        -coords   gromacs_input/conf.g96 \
                        -resname DOPC,POPC -out-dir gromacs_input
```

`-resname` takes several species at once (comma- or space-separated), writing
`CN_<RESNAME>.ndx` per species; `-out` overrides those names, one path per
species in the same order. Doing them together matters: the midplane is then
computed once over every headgroup rather than per species, which on the
reference system is 38.77 A pooled against 38.69 A from DOPC alone and 39.16 A
from the 22 POPC alone — one bilayer should not be cut in two places.

It prints a per-marker count table; every row should match the headgroup split.
On the reference system it reproduces `gmx select` **exactly** for the fifteen
groups that were already right, and changes only the four chain-carbon groups,
by exactly the one and four atoms that were misassigned. Regenerate both
simulations' files and re-run `generate-cvs`.

The old shell recipe also hardcodes `ZMID=4.06` nm where the actual mean
headgroup plane is 3.87 nm; `leaflet-index` computes the midplane from the
structure, and takes `-midplane` if you need to pin it.

### `membrane_compare`

**Command:** `membrane-compare`

The [`membrane-spatial`](#membrane_spatial) output of two path classes of one
run (reactive vs unreactive) or of two runs (`-run-b`, e.g. L vs D), compared
bin by bin in permeant depth: P2, tilt, thickness, curvature, radial phosphate
deformation, core water, diffusion, and the permeant-centred maps, with
block-jackknife errors on the difference. It works one stage at a time: each
run is the run directory of one stage. Without `-run-b` it compares two path
classes of `-run-a`; with it, the two runs, each with its own weights:

```bash
chiroflux membrane-compare -run-a L/infinit_entry -run-b D/infinit_entry \
                           -label-a L -label-b D -paths unreactive -rotate-b
```

`-dir` and `-weights` are the per-path folder and the WHAM weights file
relative to each run directory, given once for both runs. Their defaults,
`analysis/Memb_OP` and `wham/path_weights.txt`, are where `membrane-spatial`
and the WHAM analysis put them.

There is no path range: every per-path file (`<n>.npz`) in each folder whose
path has a positive weight is used. Paths outside the weights file or in its
burn-in are left out, and the command prints how many weighted paths have no
file yet.

Which paths are [0-] is read from WHAM's `pathweights_0_min.txt` next to the
weights file, here and in `membrane-spatial -paths`; reactive is what each path
file stores. Path files written before 2026-11-18 store the wrong ensemble for
paths made by a [0-]/[0+] swap, which were then counted as unreactive (or, if
reactive, as [0-]). The command prints how many paths the WHAM list reclassifies,
and a warning if there is no such file. Use the WHAM folder that belongs to the
run the path files came from; one made before a restart numbers its paths
differently.

The permeant depth and the leaflet names are in the lab frame, so a run that
entered from the other face sits at the opposite depths with its leaflets
swapped. `-rotate-b` reads run B turned 180° about x (a rotation, not a
mirror, so the chiral lipids stay what they are); the command prints the
depth range each run reaches, so a missing rotation shows up as two disjoint
ranges. `-paths` picks the classes pooled in each run; compare reactive with
reactive and unreactive with unreactive, since the two runs need not have the
same mix of them.

`distortion_ranking.csv` lists what differs most and `overview_t.png` shows it
against depth.

### `membrane_spatial`

**Command:** `membrane-spatial`

Spatial membrane structure around the permeant: chain order (P2) and tilt,
local thickness and curvature, radial phosphate deformation and water defect
profiles, permeant diffusion along and across the normal, and permeant-centred
2-D maps per depth bin. Each path is analysed once into its own file; `-plot`
pools the paths with the WHAM weights, and `-paths` restricts the pool to one
path class. To test a difference between two classes or two runs, use
[`membrane-compare`](#membrane_compare).

`membrane-spatial` accepts both `-option` and `--option`; see
[Option spelling](#option-spelling).

#### Per-path output

Each path's results go into **one** compressed file, `Memb_OP/<path>.npz`. It
used to be seven CSVs plus a spatial `.npz` per path — 80,000 files at 10,000
paths. Measured with the real column counts and a path that visits ~20% of the
depth range:

```
                         per path        at 10,000 paths
7 CSVs + spatial.npz     3.1 MB, 8 files     ~31 GB, 80,000 files
one .npz                 0.9 MB, 1 file       ~9 GB, 10,000 files
```

Reading all seven tables back takes 3.6 ms per path against ~40 ms for the
CSVs. The spatial maps are now ~90% of the file (342 accumulators × 10 depth
bins × 169 grid points, as sums and weights); the tables are ~80 kB.

Each table is stored as three members — `<table>__columns`, `<table>__axis`
(float64, since the axis is matched across paths) and `<table>__data`
(float32) — and the spatial accumulators are stacked into
`spatial__wsum`/`spatial__wcount` of shape (observables, depth, grid). Stacking
matters: storing one member per column made the file *slower* to read than the
CSVs. float32 is not a precision loss against the old files, which were written
with `%.6e` (7 significant digits, what float32 holds).

**The files store unweighted sums; the path weights are applied at
aggregation.** Every path is accumulated with weight 1, and `-weights` only
comes in when the paths are pooled (`-plot`). The WHAM weights renormalise
whenever the simulations are extended. With the weight stored in the files,
every path would need recomputing each time, and a path that had weight 0 would
hold only zeros that can't be rescaled. Now new weights need only a
re-aggregation, and a path with no weight yet still has its data ready. This is
exact, not an approximation: every accumulator is linear in the weight
(`+= w*x`, `+= w`), and a test pins that. Paths without a positive weight are
left out of the pool rather than pooled as zeros.

A run that only recomputes some groups merges them into the existing file, so
`-overwrite`-free reruns still skip what is done. Files are written through a
temporary name and renamed, so a killed worker never leaves a truncated file.
Read one path back with `membrane_spatial.read_path_tables(path)` /
`read_path_spatial(path)`; both return the unweighted sums.

**Older files are recomputed, never mixed in.** Files from the first `.npz`
version (format version 1) had the weights multiplied in. Reading one as
unweighted would apply the weight twice, so it counts as absent: the next run
recomputes it, and the aggregation skips it and says how many it skipped.
Recomputing needs the path's trajectories in `../load`. Files in the old CSV
layout are ignored too — the run says how many it found — and can be deleted.

#### Local diffusion along the normal

`membrane-spatial` writes `diffusion_aggregate.csv`: `D_z`,
its block-jackknife `_err`/`_neff`, and `D_z_lag2`. The estimate is the
short-time limit of the mean squared displacement, taken over the windows that
**start** in each slab,

    D(z) = < [z(t+tau) - z(t)]^2 >_{z(t) in slab} / (2 tau)

with `tau` set by `-lag-frames` (default 1 frame). The axis is
`membrane_z - permeant_z`, the permeant's depth relative to the bilayer centre
— the same coordinate as the order parameter, which is why `permeation` needs
no conversion. `-slab-range` fixes the grid (default `-40,40`) and should stay
fixed: the per-path CSVs are pooled bin by bin, so every path has to be on the
same grid. The permeant's z is its whole-molecule centroid, and the depth is
min-imaged along the normal (`permeant_depth`). Before 2026-12 it was a plain
mean of the wrapped atoms. In a frame where the permeant straddles the box
edge, one wrapped atom then moved the depth by `L/n_atoms`: 9.5 A for
proline. Those jumps put spurious D(z) bumps at ±25 A. Rerun any path that
reaches the box edge with `-O`; the file version is unchanged, so the fix does
not mark existing path files stale.

**Why it is binned by the starting position.** An earlier version cut each path
into *sojourns* — runs of consecutive frames in one slab — and fitted D to
each. That conditions the sample on the permeant not leaving, which keeps the
slowest excursions and throws the rest away, and it bites hardest where the
motion is fastest. Measured on a Brownian walk of known D, 1 A slabs, dt = 1 ps:

```
                         slow region (D=0.05)   fast region (D=0.30)   ratio
sojourns, >=5 frames            66%                    22%             0.49
start-binned windows           100%                   100%             0.167   (true 0.167)
```

So it was not only ~3x low, it compressed a true 6:1 contrast in D(z) to 2:1.
The sojourn scheme could be rescued by widening the slabs to about six times
the rms per-frame step, but the start-binned windows need no such tuning and
are correct at 1 A. `-min-slab-points` and `-max-lag-ps` are gone with it; the
latter never did anything anyway, since the R^2 window scan it fed always
returned the single-lag fit.

**Check `D_z_lag2` before trusting `D_z`.** It is the same estimator at twice
the lag. In the diffusive regime the two agree; where they do not, the motion
is not yet diffusive at the frame spacing and no single D describes it. The
Hummer position-autocorrelation estimate that used to sit in this file has been
removed: it is correct only for confined sampling (verified against an
Ornstein-Uhlenbeck process, 0.196 against 0.200 true), and a slab sojourn is
not that — in the same test it read 49% of the truth at 1 A slabs and 230% at
4 A, with no width in between where it was right.

`D` scales as `1/dt`, and `dt` is read from the first trajectory's own header;
`-dt` overrides it if that header is wrong.

### `neighbours`

**Command:** `neighbours`

Lipid neighbour composition around the permeant per membrane slab, with
bootstrap enrichment statistics against bulk composition.

Its per-path CSVs store counts at weight 1, and `-weights` is applied at
`-plot`/`-stats`, so a new weights file only needs a rerun of those - the same
scheme as [`sasa`](#sasa).

`neighbours` accepts both `-option` and `--option`; see
[Option spelling](#option-spelling).

### `panels`

**Support module, no command.** The section titles that group the options in
every command's `--help` (input data, dataset construction, CV selection,
representation, symmetry corrections, model, output). Keeping them in one place
means every command presents its options in the same order under the same
names, so the same flag is found in the same place in two commands. It imports
nothing.

### `pathdata`

**Support module, no command.** Reading a simulation: the `.toml`, the
`infretis_data.txt` path table, the per-path trajectories, column discovery,
and the WHAM path weights derived from them. Plus `_check_overwrite`. Depends on
numpy and tomli.

`_compute_path_weights` is arithmetic rather than I/O, but lives in `pathdata`
because it is never useful alone — every caller reads the path table and
immediately weights it.

### `permeant_index`

**Command:** `permeant-index`

Writes the permeant-side `.ndx` files, checking each group's atoms are bonded
the way its CV assumes. It writes `C, O01, H02` for `PRO_C_O_H.ndx`, which
changes what `PRO_ang_OH` measures compared with the old hand-made files; see
[Known issues](#pro_ang_oh-measures-the-wrong-angle).

### `permeation_process`

**Command:** `permeation`

Permeability from the inhomogeneous solubility-diffusion model: free energy and
local diffusion combined into a resistance integral.

`permeation` is the Marrink-Berendsen route (J. Phys. Chem. 100 (1996) 16729)
to the number RETIS also computes:

    1/P = integral of exp(beta dG(z)) / D(z) dz

It rests on different assumptions from path sampling - overdamped, Markovian
motion along z. Both inputs already exist: the staged WHAM histograms, and
`D(z)` from `membrane-spatial`'s `diffusion_aggregate.csv` (column `D_z`, in
A^2/ps).

```bash
chiroflux permeation \
  -runs infinit_entry,infinit_internal,infinit_escape \
  -diffusion membrane_plots/diffusion_aggregate.csv
```

`-runs` takes the run directories in order along the permeation coordinate and
reads everything referencing needs from each one's `wham/` folder:
`histo_probability.txt` (with `lA`/`lB` on its header line), the last row of
`Pcross.txt` and the cycle counter in `runav_rate.txt`. Nothing is typed in by
hand.

**The stages are conditional histograms, and they are combined as histograms.**
Stage k (entry, internal or escape) says where the permeant is *given that it started at that stage's own
state A*, so putting it on stage 1's scale costs a factor per junction:

    factor_(k+1) / factor_k = (N_k / N_(k+1)) * (P_k^+ / P_(k+1)^-)

with `P_k^+` stage k's total crossing probability, `P_(k+1)^-` the probability
of escaping backward out of stage k+1's state A, and `N` the total number of paths.
Call the three stages **A** (entry), **M** (internal) and **B** (escape) — each
letter names a *run*, so `P_A` is the entry run's own total crossing
probability — and the chain writes out as

    factor_M = N_A * (P_A / P_M_min) / N_M
    factor_B = N_A * (P_A / P_M_min) * (P_M / P_B_min) / N_B

which is the escape correction `cv_histograms` applies (C and D there for M
and B). The backward probabilities are not simulated directly, but in a
symmetric bilayer they are the mirrored runs — reversing `[lA_k, lB_k]` is
traversing `[-lB_k, -lA_k]` forwards — so they are looked up among the stages by
their own interfaces: `P_B_min` is the escape run and `P_M_min` the internal
run, which is its own mirror, so `P_M / P_M_min` is simply 1.
`-pcross-back` overrides the lookup if the staging is not symmetric.
If the histograms were made with the WHAM weights, the number of paths`N` is
already taken into account and can be set to 1.

The factor multiplies the **histogram**, not the free energy: each stage is
scaled, cut below its own `lA` and added, and `-ln` is taken once at the end.
That is what lets the counts pool instead of having to splice profiles.

**`-symmetrize` is on by default.** A forward histogram
is biased by its own conditioning - on its own it climbs to `-ln(P_tot)` by its
target state, so the forward stages alone step by ~8 kT at each junction.
Adding the combined histogram to its mirror image about z = 0 hands every
region its backward histogram: A mirrored is the B region run backwards, M
mirrored is M itself reversed, and B mirrored is the A region run backwards.
Forward + backward is the unbiased density. That reproduces the D-proline
profile these runs are usually quoted with: minima of -2.1 kT at the two
interfaces and a barrier at the midplane. Turn it off only for a genuinely
asymmetric membrane, and expect the junctions to show.

**Check the stitching before the number.** With `-runs`, the command also writes
`stitching.png` and `stitching.csv`. The top panel shows each stage exactly as
it enters the sum (after its factor and its cut), with the mirror term and the
total. The bottom panel shows the free energy of the forward sum alone next to
the symmetrised total, on the full range, with the free-energy step across
every junction annotated in kT (also printed). On the D-proline stages the
forward sum alone steps by −8.0 and −12.7 kT at ±13.5 Å, and the total by
−0.01 and +0.01 kT.

**The diffusion axis needs no conversion.** `membrane-spatial` bins the
permeant on the z-displacement i.e. the order-parameter coordinate itself,
not lab-frame z — so its `slab_center` is already on the free energy's axis and
the defaults (`-midplane 0 -no-flip`) leave it alone. `-midplane`/`-flip` are
for a diffusion profile that really is on lab z, and `-midplane auto` measures
that offset from the CV trajectories: every frame reports both the order
parameter and the permeant's own z, and `op = ±(z_lab - midplane)`, so
averaging `z_lab ∓ op` gives it. The regression slope throws in the rest — its
sign settles `-flip`, its magnitude says whether the CV files write z in nm
(~0.1) or Angstrom (~1). On the reference data that is 37.689 A from 60 paths
and 154k frames, with a 1.1 A frame-to-frame spread.

Either way the mapping checks itself: get it wrong and the resistance peak
lands away from the free-energy barrier.

**Read the resistance profile, not just the scalar.** Because dG enters
exponentially, the integral is dominated by a few angstroms near the barrier,
which is also where D is worst determined. The bottom panel of
`permeation_profile.png` gives the cumulative resistance and the summary says
how narrow the dominant region is; if 90% of the resistance comes from three
bins, P is a statement about those three bins. The reported 95% interval
propagates the uncertainty on D only, so it is a lower bound on the total. A
profile that does not span the membrane gives a partial integral, which
underestimates 1/P and so **overestimates** P - the command says so.

`-fe` remains for a free-energy profile you already have; staged profiles given
that way need their crossing probabilities with `-pcross`, which shifts them by
`-sum ln(P_tot,j)` and warns if they are missing. Prefer `-runs`.

**dG is zero over the entry stage's bulk, not at one bin.** The default
reference is the mean over `[lm1 + 2, lA - 2]`, read from the entry stage's
wham header line. That is its `[0-]` region, trimmed 2 A at each end. The bin
next to `lm1` is depleted, because the `[0-]` paths end there. On the proline
runs that one bin sat +0.8 (L) and −1.3 (D) kJ/mol off the plateau. Using it
as the reference made the barriers 9.7 and 13.1 kJ/mol instead of 10.5 and
11.8. `-bulk=lo,hi` sets the window by hand.

**`P_retis` is the RETIS number beside it.** With `-runs`, the command also
prints the entry run's `permeability_factor` (from
`runav_permeability_units.txt`) times the crossing probability of the whole
membrane. `transit_probability` builds that probability from the stages. It
treats the stage interfaces as Markovian milestones and lets the permeant
make any number of attempts at each one. For entry (`P_A`), internal (`P_M`)
and escape (`P_B`) stages in a symmetric bilayer it closes to

    P_transit = P_A * P_M / (P_B + 2 * P_M * (1 - P_B))

This is Eq. 6 of Vervust et al., Biophys. J. 122, 2960 (2023), SI section D,
`P_entr k_int / (k_esc + 2 k_int)`, once the fluxes in `k = f P` cancel. They
cancel here because the internal run's `lA` and the mirrored escape run's
`lA` are the same interface. In the diffusive limit the formula is the entry,
internal and escape resistances in series, the same physics as the integral
above. The product
`P_A * P_M * P_B`, used before 2026-12, came from putting the crossing
probabilities straight into the SI's Eq. 5. That equation wants next-state
probabilities. The product treats each stage as attempted once,
with every failure going back to bulk. On the proline runs it was
3.4e-12 against 4.1e-5. If `P_resistance` stays well above `P_retis`, that
means paths recross after the free-energy maximum. The order parameter alone
is then not a sufficient reaction coordinate. The gap is 20–40× on the
proline runs.

### `plotting`

**Support module, no command.** The two plots shared between analyses:
`_plot_importance_bar` and `_plot_interface_heatmap`. Depends on numpy and
matplotlib.

The SHAP-specific plots (beeswarm, dependence, ROC, calibration) stay in
`shap_analysis.py` rather than moving here: they need shap and scikit-learn,
and hoisting them would hand that cost to every importer of `plotting` (see
[Import cost](#import-cost)).

### `preference_compare`

**Command:** `preference-compare`

Differences `frac_DOPC(OP_Lamb)` between two simulations, with a bootstrapped
CI on the difference. Two things make this less obvious than it looks.

**The enrichment curves cannot be differenced directly.** Since
`frac_POPC = 1 - frac_DOPC` and `E = frac/F`, the two are locked together as
`E_POPC = 6 - 5*E_DOPC` — the same number drawn twice, on lever arms that
differ fivefold. E_DOPC lives in [0, 1.20] and E_POPC in [0, 6.00], so one
observation ("DOPC takes 66% of contacts where its abundance predicts 83%")
reads as *E_DOPC = 0.795, just under 1* and *E_POPC = 2.02, doubly enriched*.
Differencing either inherits that distortion. `frac_DOPC` is the one free
quantity and the only undistorted scale, so that is what is compared.

**A leaflet a run never touches does not read as blank.** A permeant entering
from below has empty `*_u_*` columns; all their weight sits in the lowest CN
bin, the first moment collapses to (bin centre 0.05) x (frame weight), the
frame weights cancel between the species, and `frac_DOPC` comes out at exactly
0.5 in every bin — a clean flat line at `E_POPC = 3.0`. Pairing two runs by
like-named label therefore compares real data against a fabrication, and
differencing two empty columns gives exactly zero, which reads as perfect
agreement.

`-leaflet-l`/`-leaflet-d` declare which leaflet each run contacts, and pairs
are matched on the contact-type name, so L's `CA_C2_l_DOPC` is compared with
D's `CA_C2_u_DOPC` under the name `CA_C2`. The name drops the species as well
as the leaflet: every pair *is* a DOPC-against-POPC comparison, so a trailing
`_DOPC` in a file name or a row label would suggest a DOPC-only quantity.
Degenerate bins are masked rather than counted as agreement. Both runs must
have been through `chiroflux histograms` first, since this reads their
per-chunk `intermediates/`.

There are 17 comparisons: 16 marker-atom contact types, plus `whole_lipid`
from the plain `DOPC`/`POPC` columns (every atom of a species within 5 A of
the permeant, over that species' atoms per lipid). That last one is the most
direct preference measure of the set, since it privileges no marker atom, and
it carries no leaflet split — none is needed, because a permeant that only
reaches one leaflet makes the whole-system count the near-leaflet count.

Note that the *signed* chirality CVs (`PRO_hCN_*`, `PRO_nCos_*`) cannot join
this table: an enrichment ratio needs a non-negative contact count and those
are 40-43% negative, so `frac = D/(D+P)` is undefined for them. `PRO_rMin_*`
is excluded for a different reason — it is a distance, not a count. Those
belong in `shap-enantiomer`.

```bash
chiroflux preference-compare \
  -dir-l L/analysis_output -dir-d D/analysis_output \
  -label-l L -label-d D \
  -leaflet-l lower -leaflet-d upper \
  -paths reactive -ensemble plus
```

The confidence interval comes from resampling chunks in *both* runs inside one
loop, so it is an interval on the difference rather than two independent
intervals combined after the fact. Measured false-positive rate under a true
null is 5.3% at 40 chunks against a nominal 5%, rising to 8.3% at 10 chunks —
the usual mild over-rejection of a percentile bootstrap with few resampling
units, worth remembering for a run with few chunks.

### `prepare_deeptda_data`

**Commands:** `prepare-deeptda-data`, `prepare-deeptda-data-ld`

`prepare-deeptda-data` builds a frame-level, weighted DeepTDA training set
labelled reactive/non-reactive; `prepare-deeptda-data-ld` the same, labelled by
which of two simulations each frame came from. Train on either with
[`train-deeptda`](#train_deeptda):

```bash
chiroflux prepare-deeptda-data-ld  -dir-l /path/to/L/folder/ -dir-d /path/to/D/folder/
chiroflux train-deeptda -npz deeptda_ld_dataset.npz -class-names L,D
```

The two-simulation form takes a *root directory* per simulation and expects
the `.toml`, the data file and the CV folder inside it. Both accept
[`-no-reweight`](#unweighted-runs-the--no-reweight-flag).

### `principal_component_analysis`

**Command:** `pca`

Weighted PCA of the CV space, optionally on a joint basis fitted across two
simulations so they can be compared in the same coordinates. `pca` takes the
second simulation as a parallel set of options (`-toml2`, `-data2`, `-cv-dir2`)
and fits one joint basis over both:

```bash
chiroflux pca -toml L/infretis.toml -cv-dir L/ML \
              -toml2 D/infretis.toml -cv-dir2 D/ML -label1 L -label2 D
```

Accepts [`-no-reweight`](#unweighted-runs-the--no-reweight-flag).

### `sasa`

**Command:** `sasa`

Weighted solvent-accessible surface area profile across the membrane, from a
Shrake–Rupley construction on the trajectories. Requires a `-runs` file. Two
profiles are compared with [`sasa-compare`](#sasa_compare).

#### Which simulations to combine: the `-runs` file

`chiroflux sasa` requires `-runs`, a TOML file with one `[[run]]` table per
simulation. Start from [`examples/sasa_runs.toml`](examples/sasa_runs.toml):

```toml
[[run]]
name     = "entry"
load_dir = "L_PRO_neutral/infinit_entry/load"
weights  = "L_PRO_neutral/infinit_entry/wham/path_weights.txt"
ml_dir   = "L_PRO_neutral/infinit_entry/post/ML"
tpr      = "L_PRO_neutral/infinit_entry/topol.tpr"
scale    = 1.0        # multiplies this run's weighted histogram
mirror_z = false      # reflect z, for a run entered from the other leaflet
```

Runs are summed onto one z axis, so `scale` puts them on a common footing: use
`1.0` for the reference run, and for a second run referenced to its own state A
use the ratio of total crossing probabilities (the last row of each run's
`wham/Pcross.txt`, column 2). The ratio of crossing probabilities is sufficient 
since the paths are weighted in the analysis. `mirror_z` is the SASA-profile 
counterpart of `-flip-*` — set it for a run whose permeant entered from the 
opposite leaflet.

Every path in the file is checked for existence before a single trajectory is
read, and a non-positive `scale` or a duplicate run name is rejected outright.

**The weights and scales are applied at analysis, and finished paths are
reused.** The intermediates store each path's sums at weight 1, tagged with its
run, so paths with the same number in two runs stay separate. The weights file
and `scale` are read when the profiles are built. After extending a simulation:

- `chiroflux sasa -runs runs.toml -skip-parsing` redoes the profiles with the
  new weights and reads no trajectories;
- `chiroflux sasa -runs runs.toml` also computes the paths that are new in the
  weights files, and reuses every path already done.

Reuse is only allowed while the settings that change the computation are the
same: bins, probe radius, dots per atom, selections, occlusion, `fold`, and each
run's `mirror_z`. They are recorded in `sasa_meta.json`. A change triggers a
full recomputation, and `-skip-parsing` refuses to run on intermediates made
with different settings. `-recompute` forces a full recomputation. Intermediates
from before this change had the weights multiplied in, so they are removed and
recomputed rather than mixed in. The result is identical to multiplying the
weights in during the computation, and a test checks this.

### `sasa_compare`

**Command:** `sasa-compare`

`sasa` combines the runs in its `-runs` file into one profile; `sasa-compare`
takes two such profiles and reports where they differ:

```bash
chiroflux sasa -runs L_runs.toml -out-dir sasa_L
chiroflux sasa -runs D_runs.toml -out-dir sasa_D
chiroflux sasa-compare -a sasa_L -b sasa_D -label-a L -label-b D
```

It recomputes both profiles from the cached per-path arrays, so no trajectory
is re-read and the comparison can be re-run freely while adjusting it.

If the two permeants traverse the membrane in **opposite directions**, their
depth axes run opposite ways and the profiles are not comparable bin for bin.
`-mirror-b` reflects B through the membrane centre (z → −z) first:

```bash
chiroflux sasa-compare -a sasa_L -b sasa_D -label-a L -label-b D -mirror-b
```

On a test profile peaking at z = −20 against one peaking at z = +20, this took
the bins flagged as different from 24/40 down to 3/40 — the rest were an
artefact of the misaligned axis. The reflection also swaps the phosphate-plane
landmarks, since the upper leaflet becomes the lower one.

Two guards: it requires a z range symmetric about zero (reversing bins is only
z → −z there), and it warns if B was already built with a run-level `mirror_z`,
because mirroring twice returns the original.

The difference Δ(z) = B − A is bootstrapped **jointly**: each replicate
resamples paths within A and within B and differences the two resampled means.
Drawing two separate confidence bands and checking whether they overlap is the
intuitive alternative and it is wrong — non-overlapping intervals do imply a
difference, but overlapping ones do not imply its absence, so that reading
misses real effects. As with `sasa`, the resampling unit is the **path**, since
frames within a path are consecutive points of one trajectory.

Output is one plot per quantity (total / polar / apolar SASA and exposed
fraction) showing both profiles above and Δ with its band below, plus
`sasa_comparison.csv` giving per-bin Δ, interval and a significance flag.

Both runs must share a z axis. `sasa` records its binning in `sasa_meta.json`
and the comparison refuses mismatched `-z-range`, `-z-bin-width`,
`-probe-radius`, `-fold-symmetric` or `-occlude-with-water`.

### `shap_analysis`

**Command:** `shap-ml`

Fits WHAM-weighted classifiers per interface in grouped cross-validation and
explains them with SHAP, to rank which CVs decide whether a path is reactive.
A typical single-simulation run:

```bash
chiroflux shap-ml    -toml infretis.toml -data infretis_data.txt -cv-dir ML
```

`-crossings` reads a [`prepare-crossings`](#crossings) table instead of
`-cv-dir`. It gives the same values without parsing every CV file, plus any
`CX_` columns from the `chiral-extract` cache.

Accepts [`-no-reweight`](#unweighted-runs-the--no-reweight-flag). The two GPU
flags below apply to `shap-enantiomer` too; installing their packages is under
[GPU acceleration](#gpu-acceleration).

#### Models

`-models` defaults to `logreg,gam,lgbm`. The three differ in what they can
express, so comparing their AUCs says what the CV–label relation needs:

| model | what it is | SHAP |
| --- | --- | --- |
| `logreg` | logistic regression on quantile-normalised CVs, C chosen on inner folds; `-optimize` also tries L1 and elastic net | exact, `coef·(x − weighted mean)`, log-odds |
| `gam` | additive model: one cubic spline per CV (in the CV's quantile), L2-penalised logistic fit with C chosen on inner folds, no interactions | exact, the fitted curve of each CV; log-odds |
| `lgbm` | LightGBM, regularised: 15 leaves, ≥ max(20, 0.5% of rows) per leaf, row/column subsampling, L2, learning rate 0.05; the number of trees is set by early stopping on a grouped fifth of the training rows | TreeSHAP, log-odds |
| `rf`, `gbm` | random forest, scikit-learn gradient boosting | TreeSHAP; `rf` in **probability**, so its importances are not comparable with the others |
| `svm` | RBF SVM, `gamma='scale'`, no class re-weighting; probabilities by out-of-fold Platt scaling | none: permutation importance (drop in weighted AUC) |

`gam ≈ logreg` means each CV acts linearly; `gam > logreg` means non-linear
but additive; `lgbm > gam` means interactions matter. The SVM is O(n²), not
calibrated and not explainable with SHAP, which is why it is no longer a
default.

#### Folds, scaling and the hyperparameter search

- **`-block`** (default 250): fold groups are blocks of 250 consecutive path
  numbers, as in `shap-enantiomer`, so slowly drifting membrane CVs cannot
  carry a stretch of the run from training into test. `-block 1` gives one
  group per path.
- **`-scaler`** (default `auto`): fitted on each training fold only. `auto`
  gives `logreg` and `svm` a quantile map to a normal distribution — the
  contact CVs are zero-inflated with skewness 2–10, and a z-score leaves their
  outliers dominating the penalty — and the tree models and the GAM nothing.
  `standard`, `power` (Yeo-Johnson), `quantile` and `none` force one.
- **`-sincos-cols`**: periodic CVs in degrees (dihedrals, phases) become
  `sin(φ)` and `cos(φ)`, so −179° and 179° are neighbours while the sign of φ
  survives (`cos` alone merges φ with −φ).
- Constant columns are left out of the fit and keep importance 0.
- **`-tune-c`** (on; `-fixed-c` gives C = 1): `logreg` and `gam` choose their
  penalty C on three grouped inner folds of every training fold, also
  without `-optimize`. The best C moves by decades between interfaces,
  because the data term Σ wᵢ·lossᵢ grows with the weighted reactive share,
  from ~1e-3 at the first interface to ~0.5 further out. On the L entry
  stage the chosen C fell from ≈ 1 (GAM) and ≈ 0.3 (logreg) at the first
  interface to 0.001–0.01 (GAM) and 0.0003–0.001 (logreg) at the last ones;
  a fixed C = 1 lost up to 0.08 (GAM) and 0.05 (logreg) held-out AUC there,
  and never won by more than 0.001. Calibration improved with it: the GAM's
  Brier skill at λ = −23.7 went from −1.16 to −0.01. The search takes about
  twice the time per interface.
- **`-optimize`** runs a *nested* random search over all of a model's
  hyperparameters: inside every outer training fold, `-n-search-iter`
  candidates are scored on three grouped inner folds (scaler refitted in
  each), and the best is fitted and tested on the outer fold. The grids reach
  the regularising side (small trees, large leaves, strong L2, C down to
  1e-4) on log scales.
- Both searches choose by the **weighted AUC of the inner out-of-fold scores
  pooled** over the inner folds — the metric the outer loop reports. The
  mean of per-fold AUCs cannot choose a penalty: shrinking all coefficients
  by one factor leaves the ranking inside a fold unchanged, so it drifts to
  an extreme C whose predictions all sit near each fold's prevalence, and
  pooling the folds then ranks rows by fold (in a planted test the pooled
  AUC fell 0.81 → 0.69). Weighted log-loss was tried as well: at a reactive
  share of 1e-3 it is barely below that of predicting the prevalence, set
  by a few heavy paths, and on the L entry data it chose C ≈ 0.01 and cost
  0.01–0.03 AUC. It is reported, not used. Both searches write
  `interface_NNN_validation_curves.png` (inner validation and training AUC
  and log-loss per hyperparameter value, the chosen values marked) and
  `interface_NNN_hpo.txt`, and print a note when a chosen value sits at the
  end of its grid.
- **`-learning-curve`** refits on 20–100% of the training fold groups and plots
  validation and training AUC against that fraction.
- **`-min-ess`** (default 10) skips an interface where either class has a Kish
  effective sample size (Σw)²/Σw² below it. The WHAM weights of a stage span
  5–7 decades: ~7000 plus paths are worth a few hundred, and the reactive
  class at a late interface can be worth a handful whatever its row count.

#### Evaluation

Every metric uses the WHAM weights (rescaled to mean 1), since the weighted
reactive share is 1e-3 to 1e-6 while the rows are 10–40% reactive:

- the per-fold ROC curves are weighted, so the area drawn is the AUC in the
  legend; the title gives the mean training AUC beside it;
- the pooled out-of-fold AUC gets a 95% block-bootstrap interval (`-n-boot`)
  and is compared with **`-null-perms`** refits of the whole pipeline on
  shuffled (label, weight) pairs; `auc_vs_lambda.png` draws all three per
  interface;
- `interface_NNN_pr.png`: weighted precision–recall with its average
  precision against the prevalence (log axis below 5%);
- `interface_NNN_calibration.png`: weighted reliability diagram in bins of
  equal weight (log–log below 5% prevalence), with the weighted Brier score,
  its skill against always predicting the prevalence, and the ECE.

#### Reading the importances

- **Noise reference.** `-noise` (on) adds `noise_gauss`, new for every row;
  the bar chart draws its importance as a dashed line. A CV below it carries
  nothing usable. `-block-noise` adds `noise_block`, constant per fold group —
  the importance a model gives to recognising blocks of the run — but a
  flexible model memorises the training groups through it and loses held-out
  AUC, so it is a diagnostic, not on by default.
- **Weighted SHAP.** Mean |SHAP| is a weighted mean; the beeswarm draws rows in
  proportion to their weight and states the Kish ESS; the dependence plots
  draw weighted rows coloured by the CV with the strongest interaction
  (`shap.utils.approximate_interactions`), the weighted mean SHAP per bin
  (for the GAM, its fitted curve) and the weighted histogram of the CV. For
  `logreg` and `gam` the dots are one colour — an additive model has no
  interactions — and their spread at a given x is the fitted curve
  differing between the folds.
- **Fold spread.** The bar chart's error bars are the SD of the importance
  over the folds; the ranking file adds that SD and the best and worst rank
  over the folds.
- **Correlated CVs.** `-group-corr` (default 0.8) groups CVs whose pairwise
  |Spearman ρ| is at least 0.8 (26 CV pairs are above 0.9 in the entry
  stage). Correlated CVs split one importance between them, so each group
  gets its summed SHAP and, with `-perm-repeats` (default 5), the drop in
  held-out AUC when the whole group is permuted together. For `logreg` and
  `gam` the permuted score is exact without predicting again (a group's
  terms just move between rows), which made the GAM ~8× faster per
  interface on the real data.
- `interface_heatmap.png` normalises each interface's row to its maximum and
  washes out interfaces whose AUC interval does not clear the null (`n.s.`).

Per model it writes `<out>_<model>.txt` (the ranking; the first seven
columns as before, then `sd_folds`, `rank_min`, `rank_max`, the AUC interval,
training and null AUC), `<out>_<model>_auc.txt` (per interface: rows, ESS,
prevalence, AUCs, `fails_null`, Brier, Brier skill, ECE, AP, or why it was
skipped) and `<out>_<model>_groups.txt`.

#### GPU SHAP: the `-shap-device` flag

Explaining, not fitting, dominates `shap-ml` and `shap-enantiomer`. On a
300-tree forest, fitting took ~1 s while `TreeExplainer` took ~177 s for a
test fold — **99.4% of the time**. shap ships a CUDA implementation of the same
Tree SHAP algorithm, and `-shap-device` selects it:

| value | behaviour |
| --- | --- |
| `auto` (default) | use the GPU when one is usable, fall back to the CPU explainer with a warning otherwise |
| `gpu` | fail rather than fall back — use when you want to know the GPU is really being used |
| `cpu` | force the multi-core CPU path |

Measured on an RTX 2000 Ada, 300 trees, 600 test rows × 40 CVs:

```
device=cpu (all 22 cores) : 13.58 s
device=gpu                :  3.56 s     x3.8
attributions agree        : True, max|diff| 2.2e-06
```

The difference is float32 on the GPU against float64 on the CPU, so rankings
are unaffected — there is a test asserting the two agree.

The GPU *replaces* the process fan-out rather than adding to it: `-n-jobs`
workers all competing for one card would only contend for it and its VRAM.
Batches are capped at 2000 rows to bound VRAM rather than host RAM.

This applies to `rf` and `gbm`. LightGBM is handed a `DataFrame`, and shap's
GPU TreeSHAP warns that categorical features are unsupported there, so that
model stays on the CPU — it explains in milliseconds either way. `logreg` and
`gam` have exact closed-form SHAP values and `svm` uses permutation
importance, so none of them is affected.

Note this accelerates *explaining*. Fitting is the other 0.6% — for the SVM,
which is not a tree model and is dominated by permutation importance instead,
see `-svm-device` below.

#### GPU SVM: the `-svm-device` flag

`-models svm` spends ~75% of its time in `permutation_importance`, which is
`predict`-bound rather than fit-bound. cuML's SVC accelerates exactly that:

```
                fit        permutation_importance      total
sklearn CPU    1.59 s            192.15 s            193.74 s
cuML GPU       2.73 s              2.44 s              5.17 s     x37.5 overall
ranking agreement (Spearman): 0.9998, identical top-3 CVs
```

`-svm-device` takes `auto` (default), `gpu` or `cpu`, mirroring `-shap-device`.
It needs cuML installed; without it, `auto` falls back to scikit-learn with a
warning and the package behaves exactly as before.

### `shap_analysis_ld`

**Command:** `shap-enantiomer`

Same as [`shap-ml`](#shap_analysis), but the label is *which of two
simulations* a path came from (e.g. L and D enantiomers). It takes a *root
directory* per simulation and expects the `.toml`, the data file and the CV
folder `analysis/ML_mda/` inside it:

```bash
chiroflux shap-enantiomer          -dir-l /path/to/L/folder/ -dir-d /path/to/D/folder/
```

The models, `-scaler`, `-sincos-cols` (applied after the mirror and phase
corrections, which work in degrees), `-noise`, `-block-noise`, `-group-corr`,
`-perm-repeats`, `-min-ess` (counted over paths: a path's rows are summed),
`-tune-c`, `-optimize`, `-learning-curve` and the weighted evaluation plots
are those of [`shap-ml`](#shap_analysis); every control tunes C the same way.

`-crossings-l` and `-crossings-d` name a [`prepare-crossings`](#crossings) table
inside each folder, read instead of its `analysis/ML_mda/`. The `CX_` columns from the
`chiral-extract` cache need their own symmetry corrections; see
[The chiral-extract columns](#the-chiral-extract-columns).

The GPU flags of `shap-ml` and [`-no-reweight`](#unweighted-runs-the--no-reweight-flag)
apply here too. A CV that differs between the two simulations purely by
convention has to be corrected first, which is what most of its options are
for.

#### Rows: crossings or frames

`-rows` sets what one row of the dataset is:

| `-rows` | a row is | models | answers |
| --- | --- | --- | --- |
| `crossings` (default) | a path's first crossing of an interface, with λ as a feature | one, for all interfaces | do L and D *cross* each interface in different states? (the flux) |
| `frames` | a frame of a plus path inside a `-slabs` window | one per window, L and D given equal weight | do L and D *sit* differently at the same depth? (the equilibrium distribution) |

For a structural L/D question, `frames` is the right choice. Each window's
model compares p_L(x | window) with p_D(x | window), the quantity that
`cv-compare` and `chiral-compare`'s ΔΔG measure, and its log-odds estimate
ln p_D − ln p_L, a free-energy difference in kT. A crossing is one frame per
path, while a path that stays in a window samples it many times. `crossings`
answers a rate question, and that is better asked per enantiomer with
`shap-ml`.

```bash
chiroflux shap-enantiomer -dir-l L/infinit_entry -dir-d D/infinit_entry \
  -rows frames -slabs -16:-13.5,-10.6:-7.7 -models logreg,lgbm   # + the corrections below
```

- **`-slabs`** takes either edges (`-25,-20,-16,-13.5`, adjacent windows) or
  windows (`-16:-13.5,-10.6:-7.7`, gaps allowed). The default is one window
  per pair of consecutive interfaces. Each window must lie between the first
  and the last interface, because the plus paths sample nothing below
  λ_A beyond their end points. Choose the windows before looking at the
  results.
- **`-stride`** (default 5) keeps every 5th frame. Consecutive frames are
  nearly identical, so this saves memory at little cost.
- **`-max-rows`** (default 100 000) caps each simulation and window, drawn at
  random. Every row keeps its path's WHAM weight, so the cap does not bias
  the weighted distribution.

The frames are read from the CV files with `-n-jobs` workers, so
`-crossings-l/-d` do not apply. For scale, on the L entry stage (9569 paths,
185 CVs) with 16 workers:

- reading takes about 30 s;
- at stride 5, the windows −25:−20, −20:−16 and −16:−13.5 hold 1.4 M, 1.9 M
  and 0.3 M frames;
- before the cap, those frames take 2.7 GB of float32.

Peak memory is about twice that, for one simulation at a time. Raise
`-stride` if it does not fit.

#### Folds and controls

With one run per enantiomer, a classifier tells *runs* apart. Anything that
differs between the two runs (equilibration, slow drift, a slightly different
box) separates them as well as chirality would, and SHAP then ranks those
columns first. Two settings guard against this:

- **`-block`** (default 250): fold groups are blocks of 250 consecutive path
  numbers of one simulation, not single paths. Infinity-RETIS paths share
  only their shooting frame with their parent, so single paths are nearly
  independent. But area per lipid, thickness and lipid counts drift over
  hundreds of paths; `cv-compare`'s blocking analysis asks 250–500 paths for
  them. `-block 1` restores one group per path. A run whose simulations have
  fewer blocks than `-n-splits` stops with an error.
- **`-controls`** (on by default): the same pipeline is fitted to problems
  that contain no chirality:

  | control | what it is | AUC above 0.5 means |
  | --- | --- | --- |
  | `L_early_vs_late`, `D_early_vs_late` | the first against the second half of one run, split at the median path number on a block edge, same features; explained with SHAP too | drift within that run |
  | `run_level` | L vs D on the `-run-level` CVs alone (default `Box,Mem_APL,Mem_thick`), which leave the main model | the two runs' membranes differ, whatever the permeant does |
  | `lambda_only` (crossings) | L vs D on the interface value alone | the WHAM weight is spread differently over the interfaces (crossing probabilities differ), which the main model sees through λ |

  `-run-level ''` keeps those CVs in the main model and drops that control;
  `-no-controls` skips all of them.

Because the halves are explained, the ranking file puts each CV's drift
importance beside its L/D importance (`drift_L`, `drift_D`, and
`ld_over_drift` = L/D importance over the larger drift importance), and
`ld_vs_drift.png` plots one against the other. A CV at or below the diagonal
separates L from D no better than it separates two stretches of one run. When
L vs D does not clear its controls, the ranking file opens with a `WARNING`
line saying its ranking describes the runs, not the enantiomers.

Each model writes `<out>_<model>_<paths>_auc.txt`. Its rows are for every
interface (crossings, plus `all`) or every window (frames), and for each
comparison:

- the weighted AUC of the out-of-fold predictions, with a 95% interval from
  a block bootstrap over the fold groups (`-n-boot`);
- the per-fold AUCs and the mean training AUC (`train_auc_mean`);
- the rows, fold groups and Kish ESS (`ess_0`, `ess_1`) per class.

The `L_vs_D` rows add three columns:

- `null_max`, the highest control AUC;
- `excess`, the L vs D AUC minus `null_max`;
- `clears_nulls`, whether the L vs D lower bound lies above `null_max`.

`auc_controls.png` in the model's plot folder draws them along the order
parameter, with the L vs D training AUC as open markers.

Read L vs D only where it clears its nulls. Even then it is a floor, not a
proof: the halves measure drift within one run, not the spread between
independent runs. Only a second, independent run of one enantiomer tests
that. The interval covers the evaluated rows, not refitting the models.

#### Worked example: two simulations entered from opposite leaflets

L and D were run with the permeant entering from opposite sides of the
membrane, so this run has to undo *both* a chirality convention and a
direction-of-entry convention before the classifier sees the data:

```bash
chiroflux shap-enantiomer \
  `# ── which simulations ──────────────────────────────────────────────` \
  -dir-l data/L/ -dir-d data/D/ \
  -data-l infretis_data_19.txt -data-d infretis_data_17.txt \
  \
  `# ── drop CVs that cannot inform an L/D comparison ──────────────────` \
  `# z_O2/z_O3/z_C2/z_C3/z_N/z_P: lipid-atom families kept as controls in CV data ` \
  `# intentially kept manually instead of one flag to exclude those               ` \
  `# ACSF, z_PRO, cen_vec: not discriminating here                                ` \
  -exclude z_O,z_C,z_N,z_P,cen_vec,ACSF,lambda \
  \
  `# ── collapse the leaflet pairs onto one naming scheme ──────────────` \
  `# Keep only the LOWER-leaflet columns of L and the UPPER-leaflet    ` \
  `# columns of D, then rename what survives to a single convention.   ` \
  `# Dropping one side of each pair first is what makes the rename     ` \
  `# safe: -name-cv-cols applies substitutions in order, so it cannot  ` \
  `# express a genuine two-way swap.                                   ` \
  `# Every leaflet-marked column spells the leaflet as a MEDIAL field, so   ` \
  `# one pattern reaches all of them: CA_C2_u_DOPC, PRO_hCN_u_P,           ` \
  `# PRO_hCN_u_C2_DOPC_s1, Mem_u_tilt, Mem_u_def. Do not shorten to a bare ` \
  `# "_l": that also matches Mem_thick_loc, which is not leaflet-paired,   ` \
  `# and would rename it to Mem_thick_uoc.                                  ` \
  -exclude-l _u_ \
  -exclude-d _l_ \
  -name-cv-cols _l_:_u_ \
  \
  `# ── symmetry corrections, each applied to ONE simulation ───────────` \
  `# theta -> 180 - theta: unsigned angles (degrees) vs the membrane    ` \
  `# normal, whose +z/-z face is swapped by the opposite entry.         ` \
  -flip-d PRO_ang_C_CG,PRO_r_plane_chiral \
  `# theta -> -theta: chirality-odd pseudoscalars, negated between     ` \
  `# enantiomers by definition (dihedrals, signed volume, handed CNs), ` \
  `# and, for the opposite entry, CVs signed along lab z: the raw       ` \
  `# cosines PRO_mode_* / Mem_*_tilt (-flip would give 180 - cos), the  ` \
  `# P displacements and the curvature. '_tilt$' is anchored to the end ` \
  `# of the name, so the Mem_*_tiltN counts are left alone.             ` \
  `# PRO_azim_* is NOT here: about lab +z, it is odd under both the     ` \
  `# enantiomer and the entry face, and the two cancel.                 ` \
  -mirror-d PRO_dih_,PRO_sign_vol,PRO_hCN_,PRO_nCos_,PRO_mode_,'_tilt$',_def,curvH \
  `# phi -> phi + 180: the Cremer-Pople phase, whose mirror is half a  ` \
  `# pseudorotation cycle away rather than negated.                    ` \
  -phase-shift-l PRO_CP_phi2 \
  \
  `# ── representation ─────────────────────────────────────────────────` \
  `# z_Memb is the reference for the z-corrections; it carries no      ` \
  `# independent signal, so drop it from the feature set afterwards.   ` \
  -drop-z-ref \
  \
  `# ── model, parallelism, output ─────────────────────────────────────` \
  -optimize -n-jobs 28 -O
```

Three things in this example are worth copying deliberately:

- **Corrections are per simulation.** Each one is applied to L *or* D, never
  both — applying the same correction to both cancels it. Which side you
  correct is free (here `-phase-shift-l` brings L into D's frame while the
  other two bring D into L's), as long as each CV is corrected exactly once.
- **Substrings, not names.** `-exclude`, `-mirror-*`, `-flip-*` and
  `-phase-shift-*` match by substring, so `PRO_dih_` catches both
  `PRO_dih_chiral` and `PRO_dih_OH`. Keep them specific: a bare `PRO` would
  match essentially every CV in this feature set. A trailing `$` anchors a
  pattern to the end of the name: `'_tilt$'` matches `Mem_u_tilt` but not
  `Mem_u_tiltN`, which no plain substring can tell apart (quote it in the
  shell). (`-angle-cols`, `-sym-angle-cols` and `-z-cols` match **exact**
  names instead.)
- **`-exclude` runs before the corrections.** A CV dropped there is not
  available to be corrected, so keep the patterns narrow enough not to catch
  something you meant to correct. The `z_`-prefixed patterns above are chosen
  for exactly that reason: they drop the per-atom z columns without touching
  the `PRO_hCN_C2*`/`PRO_nCos_C2*` handed coordination numbers, which a bare
  `C2,O2` would also have removed — and those pseudoscalars are the CVs most
  able to resolve L from D.

  Excluding the z columns also means every entry in the built-in z-correction
  list is now absent, which is reported as one `Skipping z-correction for
  'z_...': dropped by -exclude` line each rather than as a warning.

When copying the block, keep the line continuations clean: a `\` continues a
line only when it is the **last** character. A trailing space turns it into an
escaped space, which arrives as a lone argument and fails with
`Got unexpected extra argument ( )`.

#### Aligning angle conventions between two simulations

A CV that differs between L and D purely by convention will "perfectly"
separate them while carrying no physical information, and will dominate any
importance ranking. `shap-enantiomer` has three corrections for this, grouped
in `--help` under *CV corrections: symmetry*. They fix *different* things, and
which you need depends on how the CV is defined:

| flag | operation | corrects for | applies to |
| --- | --- | --- | --- |
| `-mirror-l` / `-mirror-d` | θ → −θ | **chirality**: a chirality-odd CV is negated between mirror-image enantiomers by definition, so L has φ where D has −φ | **signed** CVs on a zero-centred domain — an `arctan2` dihedral in [−180, 180], a signed volume, a handed coordination number |
| `-flip-l` / `-flip-d` | θ → 180 − θ | **direction of entry/internal/escape**: a permeant entering from the other leaflet sees the membrane normal reversed, swapping the +z (extracellular) and −z (intracellular) face | **unsigned** angles against the membrane normal, e.g. anything from `arccos` in [0, 180] |
| `-phase-shift-l` / `-phase-shift-d` | φ → φ + 180 | **chirality of a periodic phase** whose reference vector is a pseudovector, so the mirror image lies half a cycle away rather than negated | **periodic phases** in (−180, 180] — e.g. a Cremer–Pople puckering phase, measured on a ring normal fixed by the atom order: in the mirror image the same pucker (endo stays endo) sits half a cycle away |

All three are their own inverse, and each should be applied to **one simulation
only**, so its values become comparable to the other's.

`-flip-*` is not a chirality operation — it will not turn L into D. 90°
is its pivot because that is the flat-vs-vertical boundary: below 90° the
reference face points toward +z, above it toward −z.

`-phase-shift-*` exists because neither of the others is right for a puckering
phase: the mirror is φ+180, not −φ and not 180−φ. It wraps back into
(−180, 180] so the shifted simulation stays on the same domain as the
unshifted one, and warns rather than silently re-basing a [0, 360) column.

Match the flag to the domain. Negating an `arccos` angle sends [0, 180] to
[−180, 0], off its own domain; flipping a signed dihedral gives
180 − (−170) = 350, likewise off-domain.

Columns already folded to `cos(...)`/`cos2(...)` by `-angle-cols` are skipped
by `-flip-*` with a warning, since they hold values in [−1, 1] rather
than degrees. (Negating them is the equivalent operation there, because
−cos θ = cos(180 − θ).)

#### Which correction the geometry-resolved chirality CVs need

`generate-cvs` emits four kinds of quantity around the permeant stereocentre,
and they do **not** all take the same correction. Two operations matter: the
other enantiomer (a mirror image) and, when the runs entered from opposite
faces, the face flip (+z becomes −z):

| CVs | kind | same face | opposite faces |
| --- | --- | --- | --- |
| `PRO_hCN_*`, `PRO_hCN_*_s1..s3`, `PRO_nCos_*`, `PRO_sign_vol`, `PRO_dih_*` | signed **pseudoscalar** in the molecule's own frame: odd under the enantiomer, blind to the face | `-mirror-*` | `-mirror-*` |
| `PRO_azim_u_P`, `PRO_azim_l_P`, `Mem_*_swirlPN`, `Mem_*_swirlPC` | signed azimuth or swirl **about lab +z**: odd under the enantiomer *and* under the face flip | `-mirror-*` | **none** (the two cancel) |
| `Mem_u_tilt`, `Mem_l_tilt`, `PRO_mode_ring`, `PRO_mode_O`, `PRO_mode_N` | cosine of a **true vector** against +z: blind to the enantiomer, odd under the face flip | none | `-mirror-*` with `'_tilt$'` (negation; `-flip-*` would compute 180 − cos on a column that is already a cosine) |
| `PRO_rMin_*`, `Mem_u_tiltN`, `Mem_l_tiltN`, `Mem_u_nP`, `Mem_l_nP`, `Water_wire`, `Water_cluster` | true scalar (a distance, a count, a flag) | none | none (leaflet names still swapped) |

Mirroring the handed columns is right and does not throw the chirality signal
away. To leading order the lipid environment is achiral, so an L path's `hCN`
distribution is the mirror of a D path's and the bulk of the L/D difference in
these columns reflects that near-symmetry rather than any discrimination.
`-mirror-*` removes exactly that leading antisymmetry; what survives is the
diastereomeric residual, which is the quantity of interest.

What must **not** be done to them is `-sym-angle-cols`. Folding to cos²θ
discards the sign irreversibly, taking the residual with it — unlike negation,
which is invertible. Reserve it for genuinely head–tail symmetric angles.

> **Known limitation.** `-name-cv-cols` applies its substitutions in order, so
> it cannot express a two-way swap: `'_u_:_l_,_l_:_u_'` collapses both onto
> `_u_` and silently produces duplicate column names. Therefore, the individual
> simulations should already exclude the opposite leaflet with no interaction.
> **Have to come up with a fix for the internal simulations.**

### `statistical_analysis`

**Command:** `statistics`

Model-free weighted effect sizes (Cohen's d, Spearman ρ, KS distance) per
interface — a cheap sanity check on the SHAP rankings. Accepts
[`-no-reweight`](#unweighted-runs-the--no-reweight-flag). Its weighted Spearman
does not average tied ranks; see
[Known issues](#tied-ranks-in-the-weighted-spearman).

### `train_deeptda`

**Command:** `train-deeptda`

Trains a 2-state DeepTDA CV on either dataset of
[`prepare_deeptda_data`](#prepare_deeptda_data) and reports the input
correlations that show which CVs drive it. Needs the `deeptda` extra (see
[Optional extras](#optional-extras)). Accepts
[`-no-reweight`](#unweighted-runs-the--no-reweight-flag).

---

## Conventions shared by the commands

### Input layout

Most commands expect the standard infretis output plus a folder of per-path CV
trajectories (`-cv-dir`, default `ML/`), one `<path_nr>.txt` per path, as
written by [`generate-cvs`](#cv_generation):

```
line 1: # reactive          |  # non-reactive
line 2: # <ensemble info>
line 3: # <duplicate/edit info>
line 4: <column names>            (no leading '#')
line 5+: <data>
```

One column is the order parameter (`-op-col`, default `OP_Lamb`); the rest are
treated as CVs unless narrowed with `-cv-cols` / `-exclude`.

### Option spelling

Options use a single dash (`-toml`, `-cv-dir`), matching the infretis
tooling convention rather than the GNU `--long-option` style.

`membrane-spatial` and `neighbours` came from scripts that already used
double-dash options, so they accept **both** spellings — `-start` and `--start`
are the same flag — and existing command lines keep working. Their few
multi-value options changed from space- to comma-separated, since that has no
single-dash equivalent:

```bash
chiroflux neighbours -start 1 -slab-range -40,40        # was: --slab-range -40 40
chiroflux membrane-spatial -start 1 -near-n 5,10        # was: --near-n 5 10
```

### Unweighted runs: the `-no-reweight` flag

`shap-ml`, `shap-enantiomer`, `statistics`, `pca`, `prepare-deeptda-data(-ld)`
and `train-deeptda` weight every path by its WHAM weight by default. Pass
`-no-reweight` to give every path weight 1 instead, e.g. to check how much a
ranking depends on the reweighting. In the DeepTDA commands the proximity ramp
(`-lambda-low`/`-lambda-high`) still applies. `train-deeptda -no-reweight`
drops the path weights from a dataset that was built weighted, and gives the
same result as building it with `-no-reweight`. It reads the `w_prox` column
for this, which datasets built before this flag existed don't have; for those
it falls back to uniform weights and drops the ramp too.

---

## Using ChiroFlux from Python

Each analysis lives in its own module and is imported from there:

```python
from chiroflux.shap_analysis import shap_ml
from chiroflux.shap_analysis_ld import shap_enantiomer
from chiroflux.statistical_analysis import statistics
from chiroflux.principal_component_analysis import PCA
from chiroflux.prepare_deeptda_data import prepare_deeptda_data, prepare_deeptda_data_ld
from chiroflux.train_deeptda import train_deeptda
```

They are not re-exported from the top-level `chiroflux` namespace on purpose:
two of them share a name with their own module, so an alias would resolve to the
function or the module depending on import order. Importing from the module is
unambiguous, and it keeps `import chiroflux` from pulling in shap, scikit-learn,
lightgbm and torch.

The CLI loads lazily for the same reason — `chiroflux --help` imports nothing
beyond typer, and a subcommand imports only the module it needs.

### Import cost

The analyses sit on three support modules, [`pathdata`](#pathdata),
[`cvs`](#cvs) and [`plotting`](#plotting), which import nothing from the rest of
the package.

**None of these import shap, scikit-learn or lightgbm, and that is load-bearing.**
It is what lets `statistics`, `pca`, `prepare-deeptda-data` and `train-deeptda`
run without the ML stack: PCA used to spend 2.0 s loading gradient boosting to
get `_load_path_table`, and now imports in 0.46 s. Only `shap_analysis` and
`shap_analysis_ld` pull that stack in, which is what they are for. Tests in
`tests/test_packaging.py` enforce this.

---

## Known issues

### Leaflet labels are unreliable for the deep chain carbons

The `CN_*.ndx` leaflet groups are cut by a static z threshold evaluated at
frame 0. For the headgroup, glycerol and ester markers that is exact — C2, P,
N, O22 and O32 all split 55/55 in DOPC and 11/11 in POPC. For the deep chain
carbons it is not: DOPC C210 splits 54/56 and C310 51/59, and POPC C210 10/12.

This is **not** lipid flip-flop. A translocated lipid would carry its whole
headgroup across, and the P/N/C2 counts would be off by the same number; they
are exact. What the cutoff catches is chain **interdigitation** — C10 sits deep
in the hydrophobic core, and chain ends from opposing leaflets reach across the
midplane. The species dependence confirms it: DOPC's sn-3 chain is oleoyl
(18:1, long and kinked) and misassigns four carbons, while POPC's is palmitoyl
(16:0) and misassigns none. A flip-flop rate would not care which carbon you
looked at.

Consequence: the 24 coordination numbers built on groups 11–14
(`CA_CC2_*`, `CA_CC3_*`, `N_CC2_*`, `N_CC3_*`, `O_CC2_*`, `O_CC3_*`) count a
few percent of the opposite leaflet's chain carbons — and, since the
misassigned atoms are exactly those nearest the midplane, that contamination is
concentrated where a permeant crossing the core actually is. `Mem_*_tilt`
avoids the problem by reassigning chain atoms geometrically rather than by
label (see `compute_local_chain_tilt`); the coordination numbers do not.

The error is static and shared across paths *within* a simulation, so it should
largely cancel in reactive-vs-non-reactive comparisons. **It does not
automatically cancel between two simulations**: L and D are built by the same
script, but from their own frame-0 structures, so the misassigned set differs
between them and the affected CVs carry a small systematic L/D difference that
has nothing to do with chirality.

**The fix is [`chiroflux leaflet-index`](#leaflet_index)**, which assigns each
lipid to a leaflet by its own headgroup. Regenerate both simulations' index
files with it and re-run `generate-cvs`.

### `PRO_N_hb` is not an H-bond count

`PRO_N_hb` counts N–H and O–H "H-bonds" to the choline nitrogen. A quaternary
ammonium nitrogen has no lone pair and cannot accept one, so the column is
really a proximity count of a donor next to N⁺. For contacts with choline use
`PRO_chol_O` and `PRO_chol_N`, which count the permeant's acceptors next to N⁺.

### `PRO_ang_OH` measures the wrong angle

The index files came from a hand-maintained `make_ndx.py` copied into each
simulation directory, and the copies drifted. For `PRO_C_O_H.ndx` — the group
behind `PRO_ang_OH` — the copies disagree:

| copy | selection |
| --- | --- |
| `D_PRO_neutral/infinit_entry` | `C, O01, H02` |
| `D_PRO_neutral/infinit_escape` | `C, O, H02` |
| `L_PRO_neutral/infinit_entry` | `C, O, H02` |

In the CHARMM topology (identical in both runs) `O` is the carbonyl oxygen,
type OG2D1, bonded only to `C`; `O01` is the hydroxyl, type OG311, bonded to
`C` and `H02`. The carboxylic C–O–H angle is therefore **C–O01–H02**. The
`C, O, H02` spelling asks for the angle at the carbonyl oxygen subtended by a
hydrogen it is not bonded to — a well-defined number, but not the one the CV
name claims, and not an internal coordinate of the molecule.

The shipped `D_PRO_neutral/infinit_escape/gromacs_input/PRO_C_O_H.ndx` holds
indices `[2, 3, 16]` = C, **O**, H02, so the escape run's `PRO_ang_OH` is the
carbonyl version. Check L's shipped file before comparing the two runs; if they
disagree, `PRO_ang_OH` is a convention artefact and will act as a spurious L/D
discriminator.

[`chiroflux permeant-index`](#permeant_index) writes `C, O01, H02` for both runs
and verifies it against the topology's bond list, so **regenerating changes what
`PRO_ang_OH` means**. That is the intended fix, not a regression. If you did
want the carbonyl geometry, change the one entry in `PERMEANT_INDEX_SPEC` — but
then rename the CV, because `dih_OH` next to it is already the proper
carboxylic torsion `O-C-O01-H02`.

### Tied ranks in the weighted Spearman

`_weighted_spearman` in `statistical_analysis.py` does not average tied ranks:
`np.argsort(np.argsort(x))` gives a constant column the distinct ranks
`0..n-1`, so its `std_r < 1e-12` guard can never fire and a degenerate CV
reports a large spurious ρ instead of 0. Covered by an `xfail` test in
`tests/test_weighting.py`. Cohen's d and the KS distance are unaffected.
