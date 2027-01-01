# HAFS / WoFS precipitation verification — analysis plan

Verification of HAFS and WoFS rainfall forecasts against gridded observations
inside each WoFS deployment domain, for the 2020–2024 TC cases (the summer-2020
storms are Stage IV-only). Each step
below is sized to be implemented and checked in one sitting. "Check" is what to
look at before moving on. Steps named **Delete** remove code the new scope
makes obsolete; they are part of the plan, not an afterthought, and each one
ends with the test suite and the command list still passing.

Revised 2026-10-19 for the WoFS-domain scope (previous plan: best-track grid,
500 km swath, HAFS-vs-obs everywhere). The previous scope is preserved on the
`hafs-only` branch. Status of every step was checked against the code on 2026-12-31;
the condensed plan (`analysis_plan_condensed.md`) mirrors it, and
`adding_new_cases.md` is the how-to for running a case.

## Settled design decisions

- **One grid per WoFS deployment.** All members of a deployment share one
  domain, so they share one grid. A storm can have several deployments (WoFS is
  re-sited between events), so a storm can have several grids. The unit of work
  is (storm, deployment).
- **The WoFS native domain is the verification domain.** No best-track-derived
  grid, no pad, no Lambert parameters chosen by rule: the grid is read from the
  WoFS files and keeps their projection (900 x 900 km). The test region is the
  full grid, so the statistics measure WoFS and HAFS skill for *all* rainfall
  in the box, not only TC rainfall.
- **3 km resolution** (the default; `--res-km 6` gives 6 km), the native WoFS
  grid. A 6 km run is built by 2 x 2 aggregation of the native
  3 km WoFS grid, so cell edges coincide with WoFS cells. HAFS parent is
  6.67 km north-south and 5.1–5.8 km east-west at landfall latitudes, so 6 km
  asks the least of HAFS's interpolation. The upscaling is of WoFS (3 -> 6 km)
  and happens only inside the deployment domain.
- **No track swath.** The only mask is observation validity (below). Storm
  proximity is *not* a mask but a per-window diagnostic: distance of the NHC
  best-track center from the domain, whether it is inside, and the percent of
  domain cells within 500 km of it. Later analysis splits "mostly TC" from
  "little TC" windows on these columns; none of that splits the statistics now.
  The diagnostics are computed in G3, when that analysis is done: they need only
  the best track, the grid JSON and the window times.
- **Observation validity mask.** Stage IV and MRMS have no truth offshore or
  where radar coverage fades, and those cells would count as zero rainfall.
  Cells outside the validity region are excluded from every statistic. The
  region is truth-dependent: the 150 km US-land buffer is the Stage IV rule,
  and an MRMS run may use a different one.
- **Cycle range is independent of the scoring window.** `init_start` /
  `init_end` select which HAFS cycles to pull, so old and recent cycles can be
  compared against the same WoFS output. `valid_start` / `valid_end` come from
  the deployment's active WoFS period and set what is scored. Nothing is scored
  outside it.
- **3 h accumulation windows on an absolute clock** (00/03/06...Z), not
  init-relative. WoFS cycles every 30 min, so init-relative windows would
  compare 1730–2030Z against 1800–2100Z. A run is used for a window if its span
  fully contains that window, whatever its init. Every comparison is between
  full 3 h chunks.
- **One comparison scope: WoFS vs HAFS vs obs**, over the same cells and the
  same windows. Individual runs first (one WoFS member against one HAFS cycle at
  the same valid window); probability-matched means and ensembles come after
  the individual-run pipeline is stable.
- **Files live in flat `data/` and `figures/` folders, by kind.** Similar files
  sit next to each other, not in per-case output trees. Grid specs and grid maps
  are one flat folder each, with the case in the file name; regridded obs and
  their maps get one `<deployment>_<storm>` folder per deployment. There is no
  `output/` folder. Root is
  `/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/`:

  | what | where |
  |---|---|
  | grid specs (`<case>_grid.json`) | `data/json-grids/` |
  | grid sanity maps (`<case>_grid.png`) | `figures/regrid-wofs/` |
  | regridded obs (`<YYYYMMDDHH>_<source>_3km.nc`; `_6km` for `--res-km 6`), each product's conservation CSV and settings guard | `data/stage-iv-regrid/<deployment>_<storm>/`, `data/mrms-regrid/<deployment>_<storm>/` |
  | regridded-obs maps, `stats-regrid` figures and CSVs | `figures/regrid-obs-tests/<deployment>_<storm>/` |
  | observation-validity masks (`<case>_obs_valid.nc`), their maps | `data/obs-valid-masks/`, `figures/obs-valid-masks/` |
  | window manifests (`<case>_manifest.csv`, `<case>_windows.csv`) | `data/window-manifests/` |
  | WoFS 1 h and 3 h accumulations (`<end>_i<init>_wofs_3km.nc`, one variable per member) and their check CSV | `data/wofs-regrid-1h/<deployment>_<storm>/`, `data/wofs-regrid-3h/<deployment>_<storm>/` |
  | `grid_stat` output, per-case stat tables, pooled and bootstrap tables | `data/grid-stat/<deployment>_<storm>/`, `data/grid-stat/csvs/`, `data/grid-stat/csvs_pooled/` |
  | ensemble means and PM means | `data/ensemble-regrid/<deployment>_<storm>/` |
  | rank-histogram counts, storm classes, FSS sums | `data/rank-hist/`, `data/storm-class/`, `data/grid-stat-fss/` |
  | score, swath, ensemble, rank, class and FSS figures | `figures/stats-categorical-continuous/`, `figures/ensemble-swaths/`, `figures/ensemble-means/`, `figures/rank-histograms/`, `figures/storm-class/`, `figures/fraction-skill-score/` |
  | run logs | `data/logs/` |
  | raw downloads | `data/mrms/`, `data/stage-iv/` |
  | model inputs | `data/wofs-full/`, `data/hafs/` |

  Later phases follow the same rule: data products into a `data/<kind>/` folder,
  figures into a `figures/<kind>/` folder, named for the case. The destinations
  are explicit keys in each case YAML (`grid_json_dir`, `grid_plot_dir`,
  `stage4_regrid_dir`, `mrms_regrid_dir`, `regrid_plot_dir`, `mask_dir`, `mask_plot_dir`, `manifest_dir`,
  `wofs_regrid_1h_dir`, `wofs_regrid_3h_dir`, `log_dir`).

  **Resolution.** 3 km is the default (`grid.res_km` in the YAML, or `--res-km N`
  on any `run.py` command, which needs no copy of the YAML). Every resolution,
  the default included, labels every name that depends on it, so no file leaves
  its resolution in doubt: `<case>_3km_grid.json`, `<case>_3km_grid.png`,
  `<case>_3km_obs_valid.nc`, `regrid_budget_<start>_<end>_3km.csv`, the grid_stat
  files, and the map folder `<deployment>_<storm>_3km/` (6 km: `_6km`). The
  regridded files and `regrid_settings_*.txt` carry the label too
  (`2024092707_stage4_3km.nc`) and share the deployment's folder. `regrid-obs`
  stops if the grid JSON it reads is not the resolution of the run, so files
  labelled 3km can never be written onto the 6 km grid. Names written before this
  rule at 6 km, with no label, are not read.
- **Simultaneous deployments are a feature.** A storm can have two WoFS
  domains running at once (separate `dN` runs, different grids), and each is
  verified on its own grid. The same valid window therefore appears once per
  deployment, and a HAFS cycle is regridded once per grid.
- **Data gaps are the norm, and are recorded, not assumed away.** The archive
  has runs of different lengths (3 h and 6 h), runs with holes, empty init
  folders, and one storm (Idalia) with a single file per init. Availability is
  always decided from the steps actually on disk, per (init, window), and every
  unavailable pair stays in the manifest with a reason (`short_run`,
  `missing_steps`, `no_files`) so it is visible instead of silently absent. A
  deployment with nothing to verify is reported, not dropped.
- **HAFS-A and HAFS-B are separate models**, never pooled, because their
  physics differ. A later HAFS "ensemble" is built from several cycles of one
  configuration. Mixing configurations is an experiment, not a default.
- **Truth product: MRMS at 3 km, Stage IV as the backup,** switchable by one
  config key (`truth_source`) with no other change; statistics run at the 3 km
  grid only. The `noaa-mrms-pds` archive of
  `MultiSensor_QPE_01H_Pass2` begins 2020-10-14, so it covers every case from
  then on (the summer-2020 storms have no MRMS and use Stage IV); MRMS matters here because the small sample makes a second truth product
  a worthwhile sensitivity check. Only the truth product is regridded unless
  `regrid.sources` lists more.
- **Resolution advantage is reported, not hidden.** FSS across a range of
  neighborhood scales, since WoFS was run at 3 km and budget interpolation from
  HAFS's 6 km adds no information.
- **HAFS 0-3 h bucket is included (decided 2026-12-04, replacing the
  2026-11-03 exclusion).** A HAFS cycle is a member of a window if it was
  initialized no later than the window start, so the cycle at the window start
  contributes its first 3 h bucket (`lead_h = 3`), as the WoFS member
  initialized there always has. **Caveat to state in the write-up:** HAFS at
  0-3 h is still spinning up, while WoFS starts from an assimilated analysis.
  `--no-spinup` (or `hafs.include_spinup: false`) leaves the cycle out of the
  manifest and regrid; `--first-bucket exclude` drops its rows when pooling.

### Open items

- Idalia (2023) has one file per init and 11 empty init folders, so it has no
  complete 3 h WoFS window as downloaded. It stays in the inventory and
  manifest as unavailable; whether more files can be obtained is outside the
  code.
- Truth is MRMS regridded to the 3 km deployment grid; Stage IV is kept as the
  backup product and sensitivity check. Hand inspection shows Stage IV looking
  worse than MRMS over Hilary's California and Nevada domains, which settles
  the choice there.
- Whether `stats-regrid`'s MRMS-vs-Stage IV comparison earns its place once
  the Stage IV sensitivity check is run; H1 decides. (AORC was removed in B0.)
- Which WoFS members to verify and how to label them (Phase D1).

### Deferred

- Probabilistic ensemble verification (Phase G6; the ensemble mean and PMM
  scored like members are built, the Brier, CRPS and ROC tests are not).
- Splitting statistics by storm proximity, including computing the proximity
  diagnostics (G3).
- Object-based verification (MODE/MTD), designed deliberately later.
- TC-RMW storm-relative composites.
- Track and intensity error (TC-Pairs).
- Data-derived obs validity mask for inland radar gaps and coastal radar
  outages during landfall (these appear as missing, not zero).

---

## Phase A — Deployment domains and the verification grid

### A0. Delete: best-track grid machinery and HAFS-only products
Remove what the new scope no longer calls. First confirm with an import graph
which helper functions in the modules below are still used by modules that
stay, and move those helpers rather than leaving a dependency on dead code.

- HAFS-only multi-cycle and comparison products: `cycles.py`,
  `cycles_compare.py`, `compare.py`, `parent_qpf.py`, `ets_full.py`,
  `ets_score.py`, `rmse_scatter.py`, `precip_structure.py`, `track_skill.py`.
- `skill_metrics.py` (swath and FSS helpers), once its remaining callers are
  known. Scores come from MET.
- `hafs_common.py`, keeping only what a surviving module imports.
- The matching tests, and the `run.py` subcommands `parent`, `ets`, `rmse`,
  `cycles`, `cycles-compare`, `all`, `compare`, `replot`.
- The HAFS-only configs in `storms/helene_only/`, and the old per-storm
  YAMLs (`build_grid_*`, `obs_regrid_plot_*`), replaced by the per-deployment
  files written in A1.
- Helpers that surviving modules used move out first: the US-geography overlay
  and QPF colormap to `plot_common.py`, the MRMS download functions to
  `obs_cases.py`.

*Check:* `pytest` passes; `run.py` with no command lists only the commands that remain;
no surviving module imports a deleted one.

### A1. WoFS deployment inventory (`wofs_inventory.py`)

    python analysis/wofs_inventory.py <wofs_root> --csv inventory.csv \
        --windows-csv windows.csv [--deep]

Walks `<root>/<year>_<STORM>/<YYYYMMDD>_d<N>/<HHMM>/wofs_ALL_<step>_...nc` and
reports one row per deployment folder: first and last init, last valid time,
init and step counts, the grid its files carry, and notes for anything odd.
Init and valid times come from the files' attributes; folder and file names are
only cross-checked, because a folder named for one date holds inits on the
next (a `0300` init in a folder dated the day before).

Facts established from the 2023–2024 archive:

- 12 deployment folders in 5 storms (Hilary, Idalia, Beryl, Helene, Milton),
  **12 distinct grids**: each deployment has its own center and corner. Shared
  across all: 300 x 300 cells at 3 km, Lambert conformal, standard parallels
  30/60, sphere radius 6371.2 km.
- One file is one 5 min step holding all 18 members. `rain` is the
  accumulation over the preceding 5 min, in inches; step 00 is exactly zero.
- `xlat`/`xlon` agree with the grid attributes to ~0.004 degrees, longitudes
  are east-negative. The grid is built from the attributes (A2); the arrays
  are only a check.
- Runs differ in length (37 or 73 steps, i.e. 3 h or 6 h, and shorter in
  Hilary), some have holes, some init folders are empty, and Idalia has a
  single file per init.

**Window availability table** (`--windows-csv`): one row per (init, 3 h clock
window) from the init to 6 h later, with a status judged from the exact steps
the window needs. The window (start, end] is the sum of steps `s+1 .. s+36`,
where `s` is the step at the window start, so step 00 is never needed:

| status | meaning |
|---|---|
| `complete` | all 36 steps are on disk |
| `missing_steps` | the run reaches the window but a step below its last file is absent |
| `short_run` | the run ends before the window does |
| `no_files` | the init folder is empty (init time inferred from the folder names, flagged `init_inferred`) |

This table, not a fixed "6 h run" constant, is the source for D2. The script
also prints a per-deployment summary (windows, windows with at least one
complete run, a flag for deployments with nothing to verify) and the pairs of
deployments that overlap in time.

**Per-deployment case YAMLs** (replace the per-storm files):

    python analysis/make_case_yamls.py wofs_inventory.csv wofs_windows.csv

One file per deployment in `storms/`, named
`<year>_<id>_<storm>_<deployment>.yaml`. The scoring window is not typed in: it
runs from the first complete 3 h window to the last, read from the window table
above. Each file holds the storm and HAFS id, the best-track path, `truth_source`,
the WoFS root with `available` and `complete_windows`, `valid_start` /
`valid_end`, and the HAFS block: `lookback_h: 48`, the `init_start` / `init_end`
range, and one root per configuration (`HFSA`, `HFSB`, each
`.../data/hafs/<id>/<config>/<YYYYMMDDHH>`). A deployment with no complete
window (Idalia) is still written, with `available: false` and no window.

HAFS members for a window are the cycles of one configuration initialized
no more than `lookback_h` (48) before the window start and no later than it:
the cycle exactly 48 h back counts, and so does the cycle initialized at the
window start (its 0-3 h bucket; included since 2026-12-04, `--no-spinup` drops
it). Windows that start on a cycle time therefore have one more per
configuration than the counts below.
Six-hourly cycles then give 8 members per configuration, 16 with HFSA and HFSB
kept as separate models, close to WoFS's 18 members. The case YAML only bounds
the cycle range; D2 picks the members per window.

### A1b. HAFS cycle inventory (`hafs_inventory.py`)

    python analysis/hafs_inventory.py <hafs_root> \
        --wofs-windows wofs_windows.csv --members-csv hafs_members.csv [--deep]

HAFS stops cycling a storm once it is over land or post-tropical, so the
members the 48 h rule asks for are often not on disk, especially for deployments
that run after landfall. This step makes that visible before anything is
regridded. It walks `<root>/<year>-<id>/<HFSA|HFSB>/<YYYYMMDDHH>/`, reports the
cycles and forecast hours per storm and configuration, and, for every complete
WoFS window, counts the HAFS members per configuration under the rule above.

A 3 h window is served by one file: the bucket is named for its end, so the
15-18Z accumulation from an 18Z-prior init is in the f024 file. A (cycle,
window) pair is `complete` when that file exists, `short_run` when the run ends
before it, `missing_file` when the run reaches it but the file is absent, and
`no_files` for an empty cycle folder. `--deep` lists the `tp` intervals in a few
files per configuration; run on the 2023-2024 archive it showed a 3 h bucket
plus the run total at every sampled lead (f003, f006, f012, f024, f048, f126),
closing D1's open question. At f003 the bucket and the run total are the same
interval (`0-3`), so `level="A3"` matches two identical records there; D4 checks
that MET reads that file without complaint.

A window is **HAFS-eligible** (`hafs_status: ok`) with at least
`min_members` (8) members, HFSA and HFSB counted together, so there is enough
spread to treat them as an ensemble; 1-7 is `thin` and none is `none`. The
threshold only decides eligibility: HFSA and HFSB statistics stay separate, so
a window can pass with members from one configuration only. Windows that are
not eligible are not dropped. They stay in the manifest as **WoFS-only**
windows: WoFS vs obs can still be scored, but they are excluded from
head-to-head WoFS/HAFS comparison and pooling.

*Check:* the cycles on disk match the archive by eye; the per-deployment
summary shows, for each deployment, how many windows have both
configurations, one, or none.

*Check:* the table matches the archive by eye; a deployment with nothing
complete is flagged; the empty-folder date inference reproduces the dates the
files give for the non-empty inits.

### A2. Grid builder (`verification_grid.py`)

    python analysis/run.py storms/<case>.yaml build-grid

Nothing about the grid is chosen: it is read from the WoFS files and coarsened.
`wofs_inventory.scan_deployment` finds the deployment's first file and checks
that every init folder carries the same grid. The file's global attributes
describe its native grid the way MET does: lower-left point (`start_lat`,
`start_lon`), Lambert standard longitude `lon_orient`, standard parallels
`scale_lat_1/2` (30 and 60), spacing `d_km` (3) and `nx`/`ny` (300). The
verification grid is that grid at `grid.res_km`: the default 3 km is the native
grid itself (300 x 300 cells, 900 km square); `--res-km 6` coarsens it by whole
2 x 2 blocks, so each 6 km cell is exactly four WoFS cells (150 x 150 cells). Its
lower-left point is the centre of the first block, 1.5 km up and to the right
of the native one, computed in the projection plane. `grid.res_km` must be a
whole multiple of the native spacing and the native grid must divide evenly,
or the build stops.

The spec is written to `<grid_json_dir>/<case>_grid.json`: the MET grid-spec string,
a PROJ.4 string, the native parameters and the spacing and offset checks. Each
deployment gets its own file; the case YAML is loaded by `deployment_case.py`.
A deployment with `wofs.available: false` builds no grid and says so.

*Lesson kept:* MET's grid-specification strings take longitudes
**east**-positive (negative for west) and negate them into its internal
west-positive form (`MET_LON_WEST_POSITIVE = False`). A west-positive spec
fails silently: the grid lands in the wrong hemisphere and every output cell
comes back missing, with no error. MET's debug output gives the check. It
prints the HRAP input grid as `Lon_orient: 105.000` (positive, for 105 W), so
positive means west, and opposite signs on two grids in the same hemisphere
means the spec is wrong.

*Lesson kept:* MET silently clamps the BUDGET width
(`RegridInfo::validate() -> Resetting the regridding width from 5 to 2`).
Tuning `width` upward for BUDGET does nothing.

*Check:* the build compares the grid it made against the file's own `xlat` /
`xlon` arrays: native cell centres, and the means of each 2 x 2 block against
the 6 km cell centres. They agree to better than a metre when the projection
is read correctly. The build stops if the grid is more than 0.75 km from
the file. The limit is a fixed distance, not a fraction of a cell, because the
disagreement is a property of the file (WRF's 6370 km sphere against MET's
6371.2 km, and coordinates stored to 5 significant digits: up to ~0.56 km on
the real 2023-2024 files), not of the resolution; 0.75 km is a quarter of the
finest cell supported (3 km). A misread standard parallel or longitude would
show up as an offset growing away from the lower-left corner.

*MET:* none for construction; the output *is* the grid spec consumed
downstream (`regrid_data_plane -to_grid`, and `grid_stat`'s `regrid.to_grid`).

### A3. Grid sanity plot
One cartopy figure per deployment, drawn by `build-grid`: the domain outline,
the NHC best track faintly for context, and the fixes inside the scored window
in colour by ATCF status. The track is context only and plays no part in the
grid. The title carries the cell count, the ground spacing and the offset from
the WoFS file.

*Check:* by eye: the domain where the WoFS plots put it, storm positions
plausible relative to it, and for far-from-storm deployments (Beryl's Iowa and
Pennsylvania domains) the storm visibly off the domain.

### A4. Grid-spacing check
True ground spacing between adjacent grid points via `pyproj.Geod`: min, max
and mean dx and dy, and the worst deviation from `res_km`, printed by
`build-grid` and stored in the JSON.

This is a recorded property of the WoFS map projection, not a pass/fail guard:
a Lambert grid is exact only on its standard parallels, so at 30/60 the ground
spacing of a domain near 29-37 N runs about 0.5-2.5% above nominal (Helene
`20240927_d1`: 5.97-6.15 km). It is the same for every model and the truth
product once they share the grid, and is worth quoting in the write-up beside
the resolution statement.

---

---

## Phase B — Observations on the deployment grid

### B0. Delete: AORC and the per-case regrid paths
AORC is no longer a truth candidate, and every regrid now targets a
deployment's own grid, so the pieces built for one grid per storm go:
`aorc_common.py` and its tests, AORC in `download-obs`, `regrid-obs` and the
plots, the `regrid.grid_template` route that copied a HAFS parent grid, and the
old per-storm case loader in `obs_cases.py` (`ObsCase`, `from_yaml`, the
`skip_*` flags). The AORC-based land mask and the "anomaly against AORC" panel
go with it; anomalies are now against the case's `truth_source`.

*Check:* `download-obs` and `regrid-obs` handle `stage4` and `mrms` only; no
module imports `aorc_common`; tests pass.

### B1. Cache layout
Each obs product has its own folder per deployment, named
`<deployment>_<storm>` (`20240927_d1_helene/`): `data/stage-iv-regrid/` and
`data/mrms-regrid/` (the `stage4_regrid_dir` and `mrms_regrid_dir` keys), matching
the plot folders. The deployment carries its date because `d1` alone repeats:
Helene has a `d1` on two days that overlap in time. Inside, files are named
`<YYYYMMDDHH>_<source>_3km.nc` (`2024092707_stage4_3km.nc`,
`2024092707_mrms_3km.nc`; `_6km` at 6 km), so each folder sorts chronologically. Beside the files
sit `regrid_settings_3km.txt`, which records the grid spec, method and width, and
`regrid_budget_<start>_<end>.csv`, that product's conservation check. Each
folder keeps its own record, and a different grid or setting refuses to reuse a
folder's files, so a rebuilt grid cannot quietly mix with old output. The
regridded-obs maps stay together in one `regrid-obs-tests/<deployment>_<storm>/`
folder, since their file names start with the product.
**Native downloads are never touched:** the MRMS re-download is the expensive
part and those files are grid-independent.

### B2. Regrid the truth product to the deployment grid

    python analysis/run.py storms/<case>.yaml regrid-obs

`truth_source` is `mrms` (the generated YAMLs and the code default). The
generated case YAMLs carry `regrid: {sources: [stage4, mrms]}`, so both products
are regridded, Stage IV being the sensitivity check; `--sources mrms` (or `stage4`) picks the products for one
run without editing the YAML, and an MRMS-only run needs only the MRMS files. Needs `build-grid` to
have run (it reads `<case>_grid.json`) and `module load met`. Every hour in
`(valid_start, valid_end]` is regridded; the obs files are stamped at the end
of the hour, so the window (15Z, 18Z] is the 16Z, 17Z and 18Z files. The output
shape is checked against the grid JSON. Every command tees its console output
to `<log_dir>/<case>_<command>_<stamp>.log`,
flushed on every write, so a killed job still leaves a usable record.

`download-obs` fetches MRMS for the configured sources only. Stage IV hourly
data is not downloaded by this repo: place the `ST4.<day>` files under
`stage4_cache_dir` yourself.

A deployment with `wofs.available: false` is skipped with a message.

*Check:* the per-hour conservation CSV: domain-mean percent difference within a
few tenths of a percent.

*MET:* `regrid_data_plane` (BUDGET, width 2, `vld_thresh 0.5`).

### B3. Visual QC of the regridded obs
`plot-regrid`: native vs regridded for each product, hour by hour, framed on
the deployment grid with its outline; with both products regridded, also the
two side by side and the anomaly against the truth product. `stats-regrid`
(distributions and a cell-by-cell 1:1 plot) needs both products and is the
MRMS sensitivity diagnostic; it carries a variant restricted to the
observation-validity region once C1 exists.

*Check:* native-vs-regridded pairs look right; where both products are
regridded, distributions have not shifted in a way 6 km smoothing cannot
explain.

*MET:* `plot_data_plane` for a quick raster check on a single NetCDF.

*Pending:* `build-masks`, `plot-masked`, `list-windows`, `regrid-hafs` and
`plot-hafs` are not available until phases C and D rebuild them on the
per-deployment case; their modules stay on disk meanwhile.

---

## Phase C — Observation-validity mask

### C0. Delete: track swath, WoFS-box masks and the old grid configuration
The verification region is the whole WoFS domain, so the masks built for the old
scope are empty operations and go: the 500 km track swath, the per-deployment
WoFS boxes and their union, the per-window mask composition (`active_verify_mask`),
the multi-region figure, and the `build-masks` / `plot-masked` commands. With
them go the best-track grid configuration (`GridConfig`, `pad_km`,
`mask_radius_km`, `WofsDomain`, `trim_track`) in `verification_grid.py`, which
only the old case loader read. `masks.py` now holds the validity mask alone.

*Check:* `masks.py` has one mask; `verification_grid.py` has only the WoFS-domain
grid; no module imports a deleted name; tests pass.

### C1. Observation validity mask

    python analysis/run.py storms/<case>.yaml build-mask

Stage IV and MRMS are CONUS products and have no truth offshore beyond radar
range, so cells outside their coverage must not be scored. The mask is True where
the truth can be trusted: within `masks.coast_buffer_km` (150) of US land, with
land masses not connected to the US cut. Rasterize Natural Earth US-state
polygons onto the deployment grid, distance-transform in cells scaled by the grid
spacing (valid because the grid is Lambert at a near-constant km spacing), keep
everything within the buffer, then cut land masses not connected to US land. The
US land border is the only thing the buffer measures from, and water and foreign
soil follow the same rule: the buffer reaches 150 km into Canada and Mexico and
stops, since radar range does not end at a political line but coverage does fade
inland. The connectivity test (not a country list) keeps Cuba, Hispaniola and
the Bahamas out while keeping Long Island, the Keys and the barrier islands in.

The verification region for every statistic is therefore **the whole domain
intersected with this mask**. It is written as `<case>_obs_valid.nc` (variable
`obs_valid`) to `data/obs-valid-masks/` with a map in
`figures/obs-valid-masks/`, both named for the case and, at a non-default
resolution, with its label (`..._3km_obs_valid.nc`). The rule is the Stage IV
one; MRMS has the same CONUS footprint, so one mask serves both for now, and a
different MRMS rule would become a function of `truth_source` without touching
callers. The valid fraction prints once per deployment, because a WoFS box over
water can be mostly outside it: Helene `20240927_d1` is 92% valid.

`stats-regrid` adds a `valid` variant (every distribution and pair restricted to
the mask) when this file exists.

*Buffer sensitivity:* `--coast-km N` (or `masks.coast_buffer_km`) changes the
150 km default, e.g. 50 km as the sensitivity test from other work. Any other
value adds `_coast<N>km` to the mask file and its figures
(`..._3km_coast50km_obs_valid.nc`), so the default mask and its clean names are
never overwritten. Every command that reads the mask (`build-mask`,
`plot-mask-check`, `plot-eyeball`, statistics) takes the same flag.

*Caveat:* the NetCDF's MET Lambert global attributes are written from MET's
convention, east-positive longitudes per the A2 lesson. Verified readable with
`plot_data_plane <mask>.nc /tmp/m.ps 'name="obs_valid"; level="(*,*)";'`; if MET
ever rejects it, the fallback is writing the field as GRIB2 through
`regrid_data_plane` so MET writes the NetCDF itself.

*Check:* the valid fraction per deployment, and the map: US land, the water
buffer, and any foreign land and cut islands visibly where expected.

*MET:* `gen_vx_mask` has no polygon-buffer type; Python is simpler and the
output feeds `grid_stat` natively.

*Moved:* the storm-proximity diagnostics that used to be C2 are Phase G3. They
stratify the statistics but do not build or filter any gridded data, and they
need only the best track, the grid JSON and the window times, so they can be
computed whenever that analysis is done, with no rework of anything earlier.

---

## Phase D — WoFS and forecast-side 3 h accumulations

### D0. Delete: the old HAFS case, window and plot modules
Done: `hafs_case.py` (the old StormCase and per-initialization ATCF/cycle
logic), `hafs_windows.py` and `hafs_obs_plots.py`, which were written against it
and are rebuilt in D4 and D5b, and the schedule-based run pairing in
`accum_windows.py` (`hafs_runs`, `wofs_runs`, `covers`, `coverage`, `print_windows`).
The two b-deck helpers still needed (`decode_latlon`, `position_on_track`) moved
into `best_track.py`; `accum_windows.py` is now only `Window`, `clock_windows`
and `format_lead`. Runs are paired from what is on disk (D6), not from a
nominal schedule.

*Check:* one case class (`DeploymentCase`); no module imports a deleted name;
tests pass.

### D1. Accumulation convention

**HAFS (established).** HAFS writes *both* forms in the same file:

```
702: Total Precipitation:kg m**-2 (accum):surface:fcst time 21-24 hrs (accum):from 202308171800
703: Total Precipitation:kg m**-2 (accum):surface:fcst time  0-24 hrs (accum):from 202308171800
```

- `21-24` is a per-interval 3 h bucket — the one to use.
- `0-24` is the run total since init — the one to avoid.

Consequences: no `pcp_combine` for HAFS 3 h windows (the bucket already is the
window), and the buckets land on the absolute clock for free, because HAFS
initializes at 00/06/12/18Z, all multiples of 3. The selection must be by
interval, not by name, since both records are APCP at surface:

```
name="APCP"; level="A3";      # the 3 h bucket
name="APCP"; level="A24";     # the run total -- not this
```

Getting this wrong is silent: both decode fine, and a run-total field just
looks like a very wet forecast.

*Still to confirm:* that the bucket is 3 h at **every** lead. Some models emit
`0-1`/`0-2` style buckets at the first leads or widen the bucket past a certain
lead.

```bash
for f in <case>/*.parent.atm.f*.grb2; do
  echo -n "$(basename $f)  "
  grib_get -p stepRange -w shortName=tp $f | tr '\n' ' '; echo
done
```

Every line should show one bucket of width 3 ending at that lead, plus the
`0-N` run total. *Check:* at f024, the eight 3 h buckets sum to the `0-24`
field.

**WoFS (to establish from the data).** Record: precipitation variable and
units, since-init vs per-interval accumulation, output frequency (expected
5 min), cycle spacing (expected 30 min), run length, member count and naming.
Document the member selection rule (D1b) so it cannot be mistaken for
cherry-picking.

*Check:* a WoFS accumulation over one known 3 h window reproduces a hand
calculation from two raw output times.

### D1b. WoFS member labeling
Individual runs come first: each member is a separate "run" in the manifest
with its own id, so member -> ensemble is later a group-by, not a refactor.

### D2. Absolute-clock window definition (`accum_windows.py`)
`clock_windows(valid_start, valid_end)` returns the 3 h windows on the
00/03/06...Z clock that lie fully inside the scored period; a window hanging off
either end would be scored against a partial accumulation. Everything is in
whole minutes: WoFS cycles every 30 min and writes every 5, so leads like
f02:30 are routine. A window is `(start, end]`; the lead of a (run, window)
pair is measured at the window **end** (`format_lead`), so every lead-time plot
means the same thing: how far out the forecast had run when the accumulation was
complete.

Which runs cover a window is not decided here but by what is on disk: the WoFS
availability from A1 (the exact steps `s+1 .. s+36`) and the HAFS members from
A1b. D6 combines them.

*Check:* unit tests: the clock is anchored at 00Z for any `valid_start`, partial
windows at both ends are dropped, leads read as `f003` / `f02:30`.

### D3. WoFS 1 h and 3 h accumulations on the deployment grid (`wofs_windows.py`)

    python analysis/run.py storms/<case>.yaml regrid-wofs [--res-km N]

For every complete (init, window) pair in the D6 manifest:

1. **Sum natively, at 3 km.** `rain` is a per-interval accumulation in inches,
   one file per step holding all 18 members, so a window is the sum of steps
   `s+1 .. s+36`; no differencing is needed, and step 00 (the init itself) is
   never used. Each file is read once and feeds the three 1 h sums; the 3 h sum
   is their total. Convert inches to mm (x 25.4). NaN in any step propagates.
2. **Regrid each accumulation with MET**, the same operator as the obs:
   `regrid_data_plane` with the case's method and width (BUDGET, width 2) onto
   the grid spec from the grid JSON. The 3 km sum is staged as a NetCDF laid out
   like the WoFS files MET already reads (no coordinate arrays, the grid in the
   global attributes, copied from the WoFS file). One call regrids every member,
   since `-field` may be repeated and `-name` takes one output name per field
   (confirmed in the MET documentation). That is four calls per (init, window):
   the 3 h file and three 1 h files, about 640 for the Helene-sized set across
   all deployments.
3. **Keep both**, in separate folders per deployment, `<deployment>_<storm>`:
   `data/wofs-regrid-1h/` and `data/wofs-regrid-3h/`, each file
   `<end YYYYMMDDHH>_i<init YYYYMMDDHHMM>_wofs_3km.nc` (`end` is the hour or
   window end). Members are variables `rain_mm_m00` ... `rain_mm_m17`, so
   `grid_stat` reads one with `name="rain_mm_m03"; level="(*,*)"`. The 1 h files
   exist for hours inside complete 3 h windows only, so the manifest still
   decides what exists; the three 1 h files of a window add up to its 3 h file.

A pair that is not `complete` is never partly summed: a 35-step total is not a
3 h total and would bias every threshold, the same reason a missing obs hour
makes an obs window missing. Existing outputs are reused, so a rerun does only
what is missing. If MET proves too costly, the block-mean route (below) is the
fallback, and the check shows it would give the same answer.

*Check:* `regrid_budget_<start>_<end>.csv` beside the files in each folder, one
row per accumulation. At 6 km each cell is exactly a 2 x 2 block of WoFS cells,
so MET's budget method should return the plain block mean, and that is
**verified, not assumed**: each file is compared with a numpy block mean of the
same sum, the largest difference goes in `met_vs_block_max_mm`, and anything
over 0.01 mm is flagged `CHECK`, as is any NaN cell. The domain-mean change
from coarsening is recorded too.

*To confirm on the cluster:* MET reads the staged input (the first MET call on
the Helene pilot says so; on failure the staged file is kept for
`plot_data_plane <file> out.ps 'name="rain_mm"; level="(0,*,*)";'`), and the
output reads back as `name="rain_mm_m03"; level="(*,*)"`.

*MET:* `regrid_data_plane`.

### D4. HAFS 3 h windows on the deployment grid (`hafs_windows.py`)

    python analysis/run.py storms/<case>.yaml regrid-hafs [--res-km N]

`regrid_data_plane` takes `-field 'name="APCP"; level="A3";'` and selects the
bucket out of the native parent file, so the pass is: read the HAFS file,
write the 3 h field on the grid. No `pcp_combine`, and no intermediate APCP-only
GRIB2: each source file holds exactly one bucket for exactly one window, so
extracting first is read-big, write-small, read-small instead of read-big.
Units are kg m-2, which is mm, so nothing is converted. Same method, width and
grid spec as the obs and WoFS regrids.

**Work list.** Read from the D6 manifest: every HAFS row with status
`complete` in a window that has a complete WoFS run (`testable` or
`wofs_only`; `no_wofs` windows are skipped). The file holding a window is the
one named for the bucket's *end*: the 15-18Z accumulation of an 18Z-prior
cycle is `21-24 hour acc fcst` in the **f024** file, not f021. Originally a
cycle had to start strictly before the window start, so the earliest bucket was
f006; since 2026-12-04 a cycle at the window start also counts (its f003 file,
where the bucket and the run total are the same interval), unless `--no-spinup`.

**Output.** One folder per configuration, files named like the WoFS files
(valid end, cycle, model, resolution), one variable `precip` (mm) so
`grid_stat` reads it as it reads the obs (`name="precip"; level="(*,*)"`):

    data/hafs-regrid/20241009_d1_milton_HFSA/2024100921_i202410091200_hfsa_3km.nc
    data/hafs-regrid/20241009_d1_milton_HFSA/regrid_settings_3km.txt
    data/hafs-regrid/20241009_d1_milton_HFSA/regrid_budget_<start>_<end>.csv

`hafs_regrid_dir` in the case YAML is `data/hafs-regrid/<dep>_<storm>/`; the
code appends `_HFSA` / `_HFSB`, so the two configurations never share a folder,
a settings record or a budget CSV. Another resolution adds `_<N>km` to the file
names, as everywhere. Existing files are reused and their earlier budget rows
carried into the new CSV.

**Budget check** (`regrid.budget_check`, default true): the bucket is also read
natively (eccodes, selected by interval, finest grid) and MET's area-weighted
mean over the cells it covers is compared with an exact box average of the
native field, the same `budget_row` as `regrid-obs`; flagged when
|diff| > `tolerance_pct` (2%) and > 0.01 mm. It costs a full scan of each native
file, so it is the one knob to turn off for a production rerun
(`regrid: {budget_check: false}`). With it on, a cycle whose file lacks the 3 h
bucket (`no_bucket`) or whose domain does not overlap the deployment grid
(`no_overlap`) is a CSV row and no file, instead of a failed MET call; a MET
failure on a populated file still stops the run.

*Check:* `regrid_budget_*.csv` per configuration: one row per (cycle, window)
with its source file, status and mass columns; the run ends with the number of
flagged rows. Rows the manifest marks `no_cycle` / `short_run` never get this
far, so they appear only in the manifest.

*MET:* `regrid_data_plane` (BUDGET).

*Open (Orion):* MET reading the parent GRIB2 with `level="A3"` (selects the
3 h bucket, not the run total) and the HAFS parent grid's overlap with each
deployment; the budget check is what would show either going wrong.

### D5. Obs 3 h windows (`obs_windows.py`)

    python analysis/run.py storms/<case>.yaml window-obs [--res-km N] [--sources mrms]

Sum the already-regridded hourly truth into the same clock windows; a missing
hour makes the window missing. No rescaling: a 2 h total is not a 3 h total,
and pretending otherwise biases every threshold. The hourly files are stamped
at the END of their hour, so the window (15Z, 18Z] is the 16Z, 17Z and 18Z
files. An off-by-one here shifts the whole verification an hour.

Done in numpy rather than with `pcp_combine`: the hourly obs are MET NetCDF on
the grid already, so the window is three arrays added. A cell missing in any of
the three hours is missing in the window (the rule the WoFS sums follow); an
hourly file with no data in it counts as a missing hour. The window file is a
copy of its last hourly file with `precip` replaced, so it keeps MET's grid
attributes and `grid_stat` reads it like the hourly obs
(`name="precip"; level="(*,*)"`); global attributes record the window start,
valid time and the hours summed.

Windows are every clock window between `valid_start` and `valid_end` (the same
set the manifest uses), for each product in `regrid.sources` (`--sources`
overrides). One folder per product and deployment, one file per window named
for its end, and one CSV:

    data/mrms-regrid-3h/20241009_d1_milton/2024101000_mrms_3km.nc
    data/mrms-regrid-3h/20241009_d1_milton/window_sums_<start>_<end>.csv
    data/stage-iv-regrid-3h/20241009_d1_milton/...        (same, for Stage IV)

Another resolution adds `_<N>km` to the file and CSV names. Existing windows are
reused. The CSV has one row per window: `status` (`written`, `cached`,
`missing_hours`), `hours_found` (e.g. `2/3`), `missing_hours` (the stamps), and
the window's mean, max and NaN-cell count.

*Check:* count of valid obs windows vs expected (printed per product at the end
of the run); the missing hours line up with known outages. A product whose
hourly regrid is incomplete shows up here as `missing_hours`.

### D5b. Eyeball panels: WoFS | HAFS | truth (`eyeball_plots.py`)

    python analysis/run.py storms/<case>.yaml plot-eyeball [--res-km N]
        [--members 0 3 6 9] [--windows N] [--cycles N | --cycle-every-h N]
        [--domain wide|wofs]
    python analysis/run.py storms/<case>.yaml plot-hafs-check [--res-km N]

Before any score is computed, look at the fields. `plot-eyeball` draws one
figure per (window, HAFS cycle, WoFS member): three panels (WoFS member | HAFS
cycle | truth) on the same grid and colour scale, so a regridding or pairing
mistake shows up as a displaced or empty panel rather than as a strange FSS
three steps later. It reads only the 3 h files the regrid steps wrote
(`regrid-wofs`, `regrid-hafs`, `window-obs`), and refuses fields that are not on
the same grid.

Restricted by default, because every pair would be thousands of figures (the
case's optional `eyeball:` block): `windows: 3` spread across the period
(first, middle, last of those with WoFS, HAFS and truth), `cycles: 2` per HAFS
configuration (the shortest-lead and the longest-lead cycle of the lookback),
`members: [0, 9]` (WoFS member numbers; one not in the run is skipped). The WoFS
panel is the run with the shortest lead for the window. Panels are drawn
unclipped with the deployment outline and, when `build-mask` has run, the
validity region outlined; the best track is drawn up to the window end.

One-run overrides of that block: `--members 0 3 6 9`, `--windows N`, `--cycles N`,
`--cycle-every-h N` (cycles initialized at multiples of N hours of the day, e.g.
12 keeps the 00Z and 12Z cycles; overrides `--cycles`) and `--domain wide|wofs`.
`wide` (default) frames the deployment with a margin; `wofs` is the deployment
grid alone, where every pixel has data, and adds `_wofsdomain` to the figure
names so the two sets never overwrite each other. They apply to `plot-eyeball`
and `plot-hafs-check` only.

`plot-hafs-check` is the HAFS regrid's own look: for the same windows and
cycles, the native 3 h bucket read straight from the parent file next to the
regridded field, framed on the deployment domain, so a shifted, flipped or
misread grid shows by eye even though the area-mean budget check would pass.
The headline carries the budget change and the native/regridded maxima from the
`regrid-hafs` CSV. A cycle whose parent domain misses the deployment draws an
"unavailable" native panel.

**Colour scale** (`eyeball.colorbar_style`): `true_scale` (default) is a log
scale in inches from 0.01 to 5 in with 20 levels, the QPF ladder's colours
blended into a continuous ramp; cells below 0.01 in (dry and trace rain) are not
drawn, so the coastlines and borders underneath stay visible, cells with no
data are grey, and values past 5 in sit on the open end of the bar; `standard` is the banded ladder
(the existing QPF levels, shown in inches; its first, white band is not drawn). Both are in `plot_common.py`
(`precip_scale`, `draw_precip`) and used by `map_figure`'s `"precip"` style; the
obs-regrid maps (`plot-regrid`) keep the banded scale unless switched.

    figures/eyeball-panels/<dep>_<storm>/eyeball_<end>_<model>_c<cycle>_m<NN>.png
    figures/hafs-regrid-checks/<dep>_<storm>/hafs_check_<end>_<model>_c<cycle>.png

*Check:* subjective. A panel set that disagrees in placement means the
regridding or window pairing is wrong; one that disagrees in amount is the
forecast being wrong, which is the thing being measured.

### D6. Window manifest (`window_manifest.py`)

    python analysis/run.py storms/<case>.yaml build-manifest

Per deployment, two CSVs in `manifest_dir` (`data/window-manifests/`), named for
the case:

- `<case>_manifest.csv`: one row per (window, model run) with `model`, `run`,
  `init`, `lead`, `lead_h`, `status` and `source`. WoFS rows are every init that
  could reach the window, with the A1 status (`complete`, `missing_steps`,
  `short_run`, `no_files`). HAFS rows are every *expected* cycle of each
  configuration, the six-hourly cycles from `lookback_h` back up to but not
  including the window start, with the A1b status plus `no_cycle` for cycles HAFS
  never ran (it stops cycling a storm after landfall). Complete HAFS rows carry
  the path of the file holding the bucket.
- `<case>_windows.csv`: one row per window with the WoFS runs and HAFS members
  counted and a `category`:

  | category | meaning |
  |---|---|
  | `testable` | a complete WoFS run **and** at least `min_members` (8) HAFS members, HFSA and HFSB together |
  | `wofs_only` | a complete WoFS run, too few HAFS members: WoFS can be scored against the obs but the window stays out of head-to-head comparison |
  | `no_wofs` | no complete WoFS run: nothing can be verified |

Nothing is dropped: every pair that cannot be used stays with its reason, so a
silent data gap surfaces here, cheaply, instead of as a strange score later.
Where deployments overlap in time, the same valid window appears once per
deployment. The proximity columns join in G3. `regrid-wofs` and the HAFS regrid
(D4) read their work list from this manifest.

*Check:* read it: windows per category per deployment match the inventories
(A1, A1b), and an unavailable deployment (Idalia) says so and writes nothing.

---

## Phase E — Statistics

### E0. Delete: remaining swath/radius references
Check that `mask_radius_km`, `swath` and the `SWATH`/`WOFS` mask names are gone from every
config, schema and plotting default. Search the repo for each.

*Done:* the only live hits were stale README sections for the deleted per-run
commands (`parent`, `ets`, `cycles`, `compare`), now replaced by the current
command list, and one docstring in `masks.py`. What remains is deliberate: guard
tests that the old names stay gone (`test_masks.py`, `test_deployment_case.py`),
the ATCF radius-of-maximum-wind parser in `best_track.py` and the Earth radius
in the grid spec. The old per-cycle swath is also named in this plan's history
(scope notes, C0).

*Check:* grep finds none outside those; tests pass.

### E0b. Mask check by spatial plot (`mask_check.py`)

    python analysis/run.py storms/<case>.yaml plot-mask-check --res-km 3

Before any statistics, look at the mask against the real truth. Every cell of a
3 h MRMS window is one of: **kept** (in the mask, truth present: what `grid_stat`
will score), **discarded** (outside the mask, truth present), **gap** (in the
mask, truth missing) or outside with no truth. Written beside the mask map in
`figures/obs-valid-masks/`:

- `<case>_3km_mask_check_<end>.png`, a few windows spread across the period
  (`eyeball.windows`): truth | the four classes | truth inside the mask as scored
- `<case>_3km_mask_check_coverage.png`, over every window: how often in-mask
  cells lack truth, and how often out-of-mask cells have it

The run prints the counts per window and the cells that never have truth inside
the mask. It also hands the mask file to MET's `gen_vx_mask` on the truth
window's grid and reports how many cells MET reads differently from the file,
the one place a bad grid attribute in the NetCDF (the C1 caveat) would show.
Needs `build-mask`, `window-obs` and `module load met`; without MET the plots
still draw and the read-back is skipped.

Read it as: the discarded cells are a thin offshore or foreign rim, the gaps are
real radar holes (not coastlines), and MET reports 0 differing cells. Hilary's
inland West domains and Milton's Florida coast first.

*Check:* by eye, per storm; a disagreement is fixed in `masks.py` before E1.

### E1. `grid_stat` configuration (`grid_stat_windows.py`)

    python analysis/run.py storms/<case>.yaml grid-stat-test --res-km 3

- resolution: run at one resolution, the 3 km grid. Every output name carries
  `_3km` (the `--res-km` rule), and `_coast<N>km` off the 150 km buffer, so a
  later 6 km run or the 50 km sensitivity writes beside it, never over it
- thresholds, mm per 3 h: 0.5 / 1 / 2.5 / 5 / 10 / 25 / 50 / 75 / 100 / 125 / 150.
  The top four are very rare events; most windows will have none, so their
  statistics are only meaningful pooled. Kept for now; drop them if they stay empty
- mask: `FULL` = whole deployment grid ∩ `obs_valid` (one region now), built as a
  MET NetCDF by `gen_vx_mask` from the validity mask, and the only region
  (`mask.grid = []`)
- neighborhood widths defined in km: 6 / 18 / 30 / 54 / 126 km, which is 1 / 3 / 5 / 9 / 21 cells at 6 km, so the scales mean the same distances at any resolution. `grid_stat` accepts only odd widths ("neighborhood widths must be odd"), so at 3 km, where the same distances are 2 / 6 / 10 / 18 / 42 cells, each even count goes up to the next odd one: 3 / 7 / 11 / 19 / 43 cells, covering 9 / 21 / 33 / 57 / 129 km. Report those effective distances, not the nominal ones, at 3 km. `cov_thresh` >= 0.5
- line types: `CTC CTS CNT SL1L2 NBRCTC NBRCNT`. The continuous types (`CNT`,
  `SL1L2`) are written twice per run, over all cells (`cnt_thresh` NA) and over wet
  cells only (either field >= 0.5 mm, `cnt_logic = UNION`), since dry cells
  flatter RMSE, MAE and correlation. Both are poolable
- `interp` none (already on a common grid)
- settings live in the case YAML's optional `grid_stat:` block (`thresholds_mm`,
  `widths_km`, `wet_thresh_mm`, `cov_thresh`, `test_end`); the configuration
  file itself is generated, with the forecast field, model label, mask file and
  output prefix passed as environment variables

`grid-stat-test` writes the configuration, builds the mask, and scores one
window, the wettest with WoFS, HAFS and truth files (or `grid_stat.test_end`):
one WoFS member and the shortest-lead cycle of each HAFS configuration against
truth. Files go to `data/grid-stat/<dep>_<storm>/`: the config, the mask, and a
`<window end>/` folder of `.stat` files and logs. It prints row counts per line
type against what the configuration asks for (11 each for `CTC`/`CTS`, 2 for
`CNT`/`SL1L2`, 55 each for `NBRCTC`/`NBRCNT`), the hits, misses, POD, FAR, CSI
and ETS per threshold, and bias, RMSE and MAE for all and wet cells. The third
pairing in E2, WoFS member vs HAFS cycle, is not part of this test.

*Check:* run one window, read the ASCII output by hand, confirm POD/FAR/ETS
are sane at a low threshold; the row counts match; the neighborhood points are
the squared widths; the `FULL` mask is the only mask.

*MET:* `grid_stat`, `gen_vx_mask`.

### E2. Run across all windows, individual runs (`grid_stat_windows.py`)

    python analysis/run.py storms/<case>.yaml grid-stat --res-km 3
    (a SLURM array job, one task per deployment YAML, runs it in parallel)

Every complete window of the scored period that has a truth file is scored with
every run on disk, each against the truth on the same mask cells:

1. each WoFS member of each init vs truth
2. each HAFS cycle of each configuration vs truth

WoFS-vs-HAFS comparison is **not** a third set of `grid_stat` calls and neither
model is treated as truth: it is a join of the per-run results on the valid
window, in E3/E4. Both are scored against the same truth on identical cells, so
a head-to-head difference needs no extra definition.

Files: the E1 layout, `data/grid-stat/<dep>_<storm>/<window end>/`, one `.stat`
and one `.log` per run, plus `grid_stat_runs_<case>[_3km][_coast50km].csv`
listing every (window, run) with its status (done, cached, failed), seconds and
file. A rerun skips runs whose `.stat` is newer than the configuration and the
MET mask, so a killed job resumes and a changed threshold or width reruns
everything for the case. Failed runs do not stop the rest; the command exits
non-zero at the end and a rerun retries only those. `GRID_STAT_WORKERS` (else
`SLURM_CPUS_PER_TASK`) sets how many calls run at once. A window with no truth
file is skipped and named.

*Check:* runtime per window (printed per run and in total), total output size
(printed), and that the per-window run counts match the work list in the CSV.

### E3. Parse the `.stat` files into per-case CSVs (`stat_tables.py`)

    python analysis/run.py storms/<case>.yaml parse-stat --res-km 3

One CSV per line type per case, in `data/grid-stat/csvs/` (the folder beside
the per-case grid-stat folders), named `stat_<linetype>_<case>[_3km][_coast50km].csv`:
`ctc, cts, cnt, sl1l2, nbrctc, nbrcnt`. Cases stay separate; E4 concatenates
them to pool. Line types have different value columns, so they are separate
files, not one wide table.

Identity columns, every file: `case, storm, deployment, truth, source`
(`wofs|hfsa|hfsb`), `member` (WoFS `m00`...; blank for HAFS), `init_time`,
`valid_start`, `valid_end`, `lead_h` (lead at window end, so a first-bucket
forecast is 3), then `thresh_mm` (CTC, CTS, NBRCTC, NBRCNT), `nbr_cells`,
`nbr_width_km`, `cov_thresh` (neighborhood types), or `cell_set` (`all|wet`)
and `wet_thresh_mm` (CNT, SL1L2). `NA` becomes an empty cell, never 0.

Time fields come from the `MODEL` tag (`wofs_m00_i202410092100`,
`hfsa_c2024100918`) and the window-end folder name, **never** from the `.stat`
time columns (WoFS lead 0, valid 1970).

Value columns:

- `ctc`, `nbrctc`: `total, fy_oy, fy_on, fn_oy, fn_on`, plus derived `pod, far,
  csi, ets, fbias` from the counts (empty when a denominator is 0).
- `cts`: `total, baser, fmean, acc, fbias, pod, podn, pofd, far, csi, ets` (MET's
  GSS), `hk, hss`; confidence-interval columns dropped (bootstrapping is off).
- `nbrcnt`: `total, fbs, fss, afss, ufss, f_rate, o_rate`.
- `cnt`: `total, fbar, fstdev, obar, ostdev, pr_corr, me, estdev, mbias, mae,
  mse, bcmse, rmse`.
- `sl1l2`: `total, fbar, obar, fobar, ffbar, oobar, mae` (the partial sums E4
  pools).

The checklist is `grid_stat_runs_<case>.csv` (else the work list). The command
writes what it can, then exits non-zero listing: runs with no `.stat` file, files
whose row counts differ from the configuration (`expected_rows`), duplicate
keys, and an `.stat` whose MODEL tag disagrees with the run expected.

`lead_h` per model makes matched-lead comparison and the HAFS
initialization-degradation test (HAFS f24–f27 vs WoFS f00–f03, same valid
window) filters on these tables, not new code. The G3 proximity columns join by
window when that analysis is done.

*Check:* row counts match runs x thresholds x scales; derived CTC scores equal
MET's CTS; SL1L2 `fbar`/`obar`/`mae` equal CNT's.

### E4. Pooling
Aggregate contingency counts and partial sums *before* deriving scores. Never
average per-run ratios: ETS = (H - H_rand)/(H + M + F - H_rand) with H_rand
depending on each run's base rate and N, so the mean of ratios is not the
ratio of means. Pool across windows within a deployment first; pooling across
deployments is a choice made when the question requires it.

**Implemented in Python (`pool_stats.py`), not `stat_analysis`**, so it runs on
a laptop (no MET) as well as on Orion; the arithmetic is the same sums:

    python analysis/pool_stats.py --csv-dir data/grid-stat/csvs [--out-dir DIR]
        [--tag _3km] [--level case storm all] [--matched windows|leads]

It reads the E3 tables and writes `pooled_<level>_<ctc|nbrctc|sl1l2|nbrcnt>
<tag>[_matched_<mode>].csv`. A row is one (source, lead_h, threshold, scale or
cell set) with all windows, members and cycles of the level pooled in; levels are
`case`, `storm` and `all`. Counts (`ctc`, `nbrctc`) are summed and POD, FAR, CSI,
ETS (GSS), FBIAS, HK, HSS, POFD, PODN, ACC, BASER and FMEAN derived from the sums;
SL1L2 partial means are weighted by `total` and ME, MSE, RMSE, MAE, MBIAS,
standard deviations and correlation derived; NBRCNT FBS is weighted by `total`
and FSS = 1 - FBS / FBS_worst with FBS_worst recovered per run as
FBS / (1 - FSS) (FSS empty or 1 means both fields were dry, worst case 0), UFSS
= 0.5 + o_rate / 2. Rounding of FBS and FSS to 5 decimals in the `.stat` file is
the only loss.

Each row carries `n_runs`, `n_windows` and, for counts, `obs_events` (hits +
misses): a threshold with few events is noise whatever its score, so figures
should hide or mark those. A WoFS row scores the typical *member* (all members
pooled), not the ensemble; ensemble mean and probability-matched mean are Phase G.

Windows are not the same across sources (HAFS has fewer: lead >= 6 h, 6-hourly
cycles, and some deployments have a single HAFS run), so a WoFS-vs-HAFS comparison
should use `--matched windows` (same windows, any lead) or `--matched leads` (the
same windows and lead, which here is lead_h 6 at windows ending 00/06/12/18Z).
The log prints windows and runs per case and source.

*Check:* done in the tests: the pooled ETS of one threshold equals the ETS of the
hand-summed counts (and not the mean of per-run ETS), and a single pooled run
reproduces MET's CTS, CNT and NBRCNT values from the real `.stat` fixtures.

### E4b. Uncertainty: window bootstrap and leave-one-storm-out (`bootstrap_stats.py`)

    python analysis/bootstrap_stats.py --csv-dir data/grid-stat/csvs
        [--out-dir DIR] [--tag _3km] [--level all storm case]
        [--matched windows|leads] [--n-boot 1000] [--seed 0] [--no-loo]

A window is one 3 h valid-time block of one deployment; all runs, thresholds and
scales of a window are resampled together, which keeps the correlation between
the 18 WoFS members, HAFS cycles and thresholds. Each resample draws as many
windows as there are, with replacement, re-adds the counts and partial sums and
derives the scores as in E4. The 2.5th and 97.5th percentiles of `--n-boot`
(1000) resamples are `<score>_lo` / `<score>_hi` beside the all-window point
estimate; an interval is left empty when fewer than 90 % of resamples define the
score. With 12 windows there are C(23, 12) = 1,352,078 distinct resamples (stars
and bars: 12 draws and 11 dividers over 12 windows), so 1,000 draws are nearly
all different. Windows of one storm are correlated and the resampling ignores
that: read the interval as a lower bound.

*Storm resampling is deliberately not used for intervals:* 4 storms have only
C(7, 4) = 35 distinct resamples. Instead **leave-one-storm-out** recomputes the
pooled table without each storm in turn (`dropped_storm`, plus "(none)" for the
full sample): a sensitivity check, not an interval.

With `--matched` the paired differences WoFS - HFSA, WoFS - HFSB and HFSA - HFSB
are scored on the same resampled windows (`bootdiff_*.csv`: `<score>_diff`, `_lo`,
`_hi`); a difference whose interval contains zero is not distinguishable from
none. Without `--matched` the sources cover different windows, so no differences
are written. Outputs: `boot_<level>_<linetype><tag>[_matched_<mode>].csv`,
`bootdiff_...`, `loo_storm_<linetype>...`.

*Check (in the tests):* identical windows give a zero-width interval at the
pooled estimate; the bootstrap of a mean over 200 windows has the textbook
standard error sd / sqrt(n); the same seed repeats; leave-one-storm-out equals
the pooled table of the remaining storms.

### E5. Accumulation diagnostics
Keep the Python distribution and Q-Q summaries on the 3 h fields. Along/across
track error is out of scope for now (see Deferred).

---

## Phase F — Figures

Colorblind-safe palettes throughout (Okabe-Ito; no red/green pairings).

### Completed

- **Spatial 3 h panels, WoFS | HAFS | truth** (`plot-eyeball`, D5b; the first
  half of F4). One figure per (window, HAFS cycle, WoFS member). One-run flags:
  `--members 0 3 6 9`, `--windows 5`, `--cycles N` or `--cycle-every-h 12`, and
  `--domain wide|wofs` (`wofs` zooms to the deployment grid; figure names gain
  `_wofsdomain`). Difference panels (obs - model) are not drawn yet.
- **Validity-mask check** (`plot-mask-check`, E0b): kept / discarded / gap /
  neither classes per window and a coverage summary, for any `--coast-km`.
- **HAFS regrid check** (`plot-hafs-check`, D5b): native 3 h bucket next to the
  regridded file.
- **Categorical and continuous score figures** (`plot_stats.py`, from the
  bootstrap tables; 117 figures, one score per figure, never everything at once):
  - Score vs lead time with 95 % window-bootstrap bands, on a **fixed window set**
    (`bootstrap_stats.py --matched fixed`: the windows that have every one of HAFS
    leads 6-48 h at 6 h steps and WoFS leads 3-6 h; 11 windows). For ETS, CSI,
    frequency bias, POD and success ratio (1 - FAR): one figure per model with a
    line per threshold (`lead_<score>_model-<m>`) and one per threshold with a line
    per model (`lead_<score>_thresh-<t>mm`). RMSE: per model (all and wet cells)
    and per cell set (models).
  - Score vs threshold, a line per model, at lead 6 h (head-to-head sample, 12
    windows) and with all leads summed (`--matched windows --pool-leads`, 44
    windows): `thresh_<score>_lead6|allleads`; RMSE as grouped bars.
  - **Performance diagrams** (POD vs success ratio, CSI contours, bias lines;
    shapes are models: diamond HFSA, square HFSB, circle WoFS; colours are
    thresholds): per model, per threshold (all models), and everything on one plot,
    each for lead 6 h and for all leads. Hollow markers have fewer than 1,000
    observed-event cells; crosses are the bootstrap bands (not drawn on the
    everything plot).
  - Figures go to `figures/stats-categorical-continuous/`, named
    `<kind>_<score or model/threshold>_<sample>_3km.png`.
  - Flags: `--no-bands` (no bootstrap bands, crosses or error bars),
    `--max-thresh 75` (default; 150 for all), and per-model lead figures share one
    y range per score (largest values across the models) so they compare.
  - **All-available-data set** (`--sample-set all`; `both` is the default):
    the same figures from every window of each model, not matched, with
    `_allwindows` in the names. It is not a fair comparison (the models see
    different windows) but is the whole sample, which the inland / landfalling
    split needs. Tables: `boot_all_*_3km.csv` and `boot_all_*_3km_allleads.csv`
    (`bootstrap_stats.py --pool-leads` with no `--matched`). After the Beryl
    exclusion the 10 cases have 47 windows (HAFS up to 24 per lead, WoFS up to
    39), against 12 / 11 / 43 windows in the matched samples.
  - **Samples** (windows, not domains): the lead-6 sample is 12 windows in 7
    domains (Hilary 0819 d1 x2, 0820 d1 x1, 0820 d2 x1; Beryl 0708 d1 x2, 0708 d2
    x1; Helene 0926 d1 x2; Milton x3), with 12 HFSA, 12 HFSB and 216 WoFS runs.
    The fixed lead-curve sample is the same minus Milton 2024-10-10 12Z (11
    windows, 88 / 88 / 792 runs): there WoFS has only lead 6, not leads 3-5, so
    that window lacks the full lead set. The all-leads sample is 44 windows
    (315 / 315 / 2,394 runs). Lead 6 compares forecasts 3-6 h into the run for all
    three models; all leads sums every lead (HAFS 6-51 h, WoFS 3-6 h), so it
    mixes lead ranges. Windows missing a model are dropped so every model is
    scored on the same windows.

- **Beryl 20240710_d1 excluded from all pooled tables** (done 2026-11-12). Its
  domain is centered at 41.6N 92.1W (Iowa) and is not Beryl-related by the
  best-track distances and tracks, and it has a single HAFS window. `pool_stats`
  and `bootstrap_stats` drop it by default (`EXCLUDED_CASES`); `--include-excluded`
  brings it back (files end `_withexcluded`) and `--exclude-case` adds more; the
  per-case `stat_*.csv` are untouched. The five Beryl domains are centered over
  Texas (0708 d1), Missouri (0708 d2), Kentucky (0709 d1), Iowa (0710 d1) and
  eastern Pennsylvania (0710 d2, kept: it spans PA, southern NY and NJ).

### To Complete

Analyses I want to add and have not done yet (commitments; unsorted ideas are
under To Consider).

- **G3. Storm-location stratification** (moved here from Phase G; method revised
  2026-11-11). Locate each WoFS domain relative to the NHC best track, first as
  two printed numbers per domain, before any plot or stratification:
  1. **Distance from the domain center to the TC center.** The domain center is
     the center of the deployment's WoFS grid (mean of the four central cells).
     The TC position is the best-track fix *nearest in time* to each 3 h window's
     midpoint, used only if that fix is within 3 h of it (half the 6-hourly fix
     spacing, so it fails only at the ends of the track). No interpolation. If
     the best track ends before the domain is formed, or starts after it, print
     `time out of bounds: <h> h off` instead of a distance.
  2. **Distance from the domain center to the landfall position,** to quantify
     how far inland the domain sits: the storm's *final mainland landfall*, the
     same position for every window of a domain, with the hours from landfall to
     each window midpoint. A b-deck carries no landfall flag, so landfalls are
     detected from the track: an ocean-to-land step onto a mainland landmass
     (Natural Earth 50 m land polygons above 100,000 km2, which keeps Baja
     California and the Yucatan and drops islands), placed where the line between
     the two fixes crosses the coast. All landfalls found are printed and the last
     is the reference. Limit: a storm that moves from one landmass to another
     over land (Hilary, Baja California into California) has no ocean-to-land step
     for the second, so its reference is the first; check against NHC reports.

  *Done:* `python analysis/run.py storms/<case>.yaml storm-location` prints both
  numbers per window (no files, no plots); `storm_location.py`. Beryl's real best
  track gives landfalls at 2024-07-05 10:54Z (20.29N 87.38W, Yucatan) and
  2024-07-08 07:58Z (28.59N 96.00W, Texas), the second within about 40 km of the
  NHC report. *Remaining:* check the printout for all 11 domains, then the
  stratification itself.

  This is the backbone for stratifying the statistics by storm distance (e.g.
  "mostly TC" vs "little TC" windows); the older design computed the percent of
  obs-valid cells within 500 km of the TC center in the deployment's projected
  plane, and that remains the next step once the two numbers look right. These
  need no model data, so they join the manifest and the statistics tables when
  this is finished.

- **HAFS track plot** (best track drawn over the HAFS tracks, final-position
  circles on top: confirmed on real data 2026-11-12, done) **and best-track location
  plot** (built; `plot-tc-location` still to be checked on the real domains, then
  moved to Completed). Both per domain and per 3 h window, one
  flat folder `figures/storm-tracks/`:
  - `plot-hafs-tracks`: the NHC best track drawn over (thinner, white-outlined) the
    HAFS forecast tracks of every cycle in that window's sample (HFSA blues, HFSB oranges, darker =
    shorter lead), each drawn from its initialization to the window end only,
    from the storm's a-deck (`python analysis/fetch_bdecks.py --adeck`; HAFS-A
    and HAFS-B are techs `HFSA` and `HFSB`; 6-hourly fixes, interpolated linearly
    to the window end). Landfalling storms show cycles back to 48 h before;
    inland cases fewer, still drawn. Final-position circles sit above both. Shows track errors.
  - `plot-tc-location`: the `storm-location` table made visual: best track, WoFS
    domain outline and center, the nearest-in-time fix, the final landfall, and
    the distances from the domain center to each; out-of-bounds windows say so.

- **Work queue** (one at a time, in this order; recorded 2026-11-12):
  1. **Member-exceedance swath maps, WoFS vs HAFS, per window** (built; added
     2026-11-12; the previous item 1, the best track drawn over the HAFS tracks
     in `plot-hafs-tracks`, was confirmed on real data and is in Completed). One
     figure per domain and window, two map panels side by side: WoFS left, HAFS
     right. Each panel's title gives its member count (WoFS 18; HAFS the cycles
     of the window's sample, up to 8 per configuration). Each map shows, at every
     cell, the number of members whose 3 h rain is at or above one threshold (an
     exceedance count, a swaths-of-agreement picture); the colorbar is placed
     on the outer side of each panel (WoFS left, HAFS right). For slide use: a
     single threshold, `--thresh-mm` (default 25 mm per 3 h, about 1 inch: heavy
     rain that separates the swath cores; 10 mm is the alternative for wide
     swaths, 50 mm for extremes only), a sequential colormap with white at 0
     members so the dry area stays clean, the same domain extent and the validity
     mask outline on both panels, and the best-track fix at the window midpoint
     if it is inside the domain. Open choices: color by member count or by the
     fraction of members (the panels have different totals, so a fraction makes the
     two colorbars comparable); whether the HAFS panel pools HFSA and HFSB or
     draws one panel per configuration (default pooled, with the count printed).
     Built from the regridded member files, no new MET run; an obs panel could
     be added later as the dotted contour at the same threshold.
     Revised 2026-11-12 after the first Orion run: three panels, WoFS (N Members) |
     HAFS (N Members) | MRMS (Truth); the truth threshold contour (black) on all
     three panels to judge each ensemble; the full best track and the storm
     position at the window midpoint on the MRMS panel only; 100 % end darker
     (blue #003A63, vermillion #7A2D00), 0 % blank; larger fonts for slides; the
     figure title kept, the member counts only in the panel titles.
     Colorbars: "% Members ≥ 25 mm / 3h" and "3h Precipitation (mm)"; the MRMS
     panel is in mm on the eyeball colormap (0.25-125 mm, log, ticks 0.25 0.5 1 2.5
     5 10 25 50 100).
     Built 2026-11-12 as `plot-swaths` (`analysis/swath_plots.py`; `--thresh-mm`,
     default 25; `--domain wide|wofs`): one pooled HFSA+HFSB panel, percent of
     members (0-100, ten steps, zero cells blank), WoFS white-to-blue with its
     colorbar on the left, HAFS white-to-vermillion (Okabe-Ito) on the right,
     member counts in the figure subtitle (WoFS 18 from the shortest-lead init;
     HAFS cycles split by configuration), one figure per window in
     `figures/ensemble-swaths/swaths_<case>_<window end>_ge25mm.png`. Tested on
     synthetic files, then run and checked on Orion 2026-12-23. The 0-3 h HAFS
     cycle is counted as a member since 2026-12-04 (see item 2).
  2. **The 0-3 h period for HAFS, with a toggle** (built 2026-11-12; made the
     default 2026-12-04; the first bullets below describe the original, off-by-
     default toggle, and the 2026-12-04 decision after them is what applies). WoFS already has it: a WoFS init at the window start has `lead_h` 3
     (forecast hours 0-3) and stays in every table and figure. HAFS had it
     excluded: D4 required a cycle strictly before the window start. Now:
     - `hafs.include_spinup: true` in a case YAML, or `--include-spinup` on
       `run.py` (default off), lets a cycle initialized at the window start into
       the manifest, `regrid-hafs` and so `grid-stat` (which scores whatever is
       regridded, resumable: only the new files are run, nothing is redone) and
       `parse-stat`. Cycles at 00/06/12/18Z give windows ending 03/09/15/21Z.
       Order: `build-manifest`, `regrid-hafs --include-spinup`, `grid-stat`,
       `parse-stat`.
     - `--first-bucket exclude|include` in `pool_stats`, `bootstrap_stats` and
       `plot_stats`; default **exclude** drops the HAFS `lead_h` 3 rows (WoFS
       lead 3 is kept, as before). `include` writes files ending `_withspinup`.
     - `--matched fixed-spinup` (needs include): the second fixed set, windows
       ending 03/09/15/21Z with HAFS leads 3, 9 ... 51 (WoFS 3-6). `plot_stats
       --first-bucket include` uses it for the fixed lead curves.
     - Test plots: `plot-eyeball` / `plot-hafs-check` include the spin-up cycle
       like any other regridded file; `--spinup-only` draws only those cycles.
       `grid-stat-test` never picks the spin-up cycle.
     Decision 2026-12-04: after the 0-3 h eyeball panels, the 0-3 h HAFS runs are
     to be included going forward. Default switched the same day: cases include
     the cycle (`hafs.include_spinup` true; `run.py --no-spinup` to leave it out)
     and `pool_stats`, `bootstrap_stats`, `plot_stats` default to `--first-bucket
     include`. File names keep their meaning: included tables and figures end
     `_withspinup`, `exclude` writes the plain names. `plot_stats` keeps the
     11-window fixed set (HAFS 6-48 h) for lead curves; `--fixed-set spinup`
     draws the 5-window one. `plot-swaths` now counts the 0-3 h cycles as HAFS
     members. Counts with include (MRMS):
     47 windows in 10 cases, 43 matched windows, 24 lead-matched, 11 fixed, 5
     fixed-spinup.
     Expect HAFS to score worst at lead 3 (spin-up); the 0-3 h HAFS windows are a
     different window family from lead 6, so a lead 3 head-to-head uses other
     windows. Whether to make `include` the default waits on the example plots.
     Unchecked: that the f003 file carries an `A3` APCP record (a missing one
     shows as `no_bucket` in the regrid budget CSV).
  3. **(built 2026-12-22; run on Orion and checked 2026-12-23)** `build-ensembles` writes the
     eight products (`wofs`, `hfsa`, `hfsb`, `hafs` x `mean`, `pmm`; module
     `ensemble_fields.py`, names in `ens_sources.py`) under
     `data/ensemble-regrid/<dep>_<storm>/`; MODEL tags `wofsmean_i<init12>`,
     `hfsapmm_c<youngest cycle10>`; `grid-stat` scores them, `parse-stat` reads the
     tags, `pool_stats.matched` ignores them when choosing windows (they follow the
     windows and leads of the members), `bootstrap_stats.ENSEMBLE_PAIRS` adds paired
     differences (mean vs members, PMM vs members and vs mean, WoFS vs HAFS
     ensembles). `plot_stats.py --ensemble-mean/--ensemble-pmmean/--all-members`
     (true/false) choose the sources; error bars now default off. `plot-ensembles`
     draws WoFS | HAFS A+B | HFSA | HFSB | MRMS | Stage IV maps per window, separate
     figures for mean and PMM. Design: ensemble = all cycles in the window's sample,
     labelled by the youngest cycle's lead. Original plan:
     WoFS and HAFS ensembles, mean and probability-matched mean (PMM), scored
     like single members.** WoFS is designed as an ensemble, and single members
     understate it. Build, per window: the WoFS ensemble (the 18 members of one
     init); HAFS lagged ensembles from the cycles in the window's sample, HFSA
     only, HFSB only, and all HAFS (HFSA + HFSB); for each, the ensemble mean and
     the PMM (Ebert 2001: sort the pooled values of all members, take the quantile
     values and assign them by the rank of the ensemble-mean field). Write each as
     a MET-readable 3 h field on the verification grid, run `grid_stat` on it with
     the same configuration as a single member (`MODEL` tags such as
     `wofs_mean_i<init>`, `hfsa_pmm_w<end>`), then `parse-stat` (extend its tag
     parser), pool, bootstrap and plot with the same statistics and paired
     differences against the single members. A lagged HAFS ensemble mixes leads
     (6-48 h), so it is scored per window with an "ensemble" label, not per lead;
     variants such as only the shortest-lead cycles are possible later. Replaces
     G1 and G2's deterministic part; probabilistic scores (`ensemble_stat`)
     remain in Phase G.
  4. **Inland vs landfalling verification** (added 2026-11-12). You go through the
     `storm-location` tables (distance from the domain center to landfall, hours
     from landfall, distance to the TC center) by hand and decide which domains,
     or domain-windows, count as landfalling and which as inland, and enter that
     in a small classification table (`case`, `window_end` or case-level, `class`).
     A `class` level in `pool_stats`, `bootstrap_stats` and `plot_stats` then
     repeats all the statistics for each class. This partitions the sample again,
     so the all-available-data figures (`--sample-set all`) are the main view and
     the matched samples will be small. Open choices for you: per domain or per
     window (the distance changes as the storm moves; per window with hours from
     landfall is the finer option), and the cutoffs.
     **Revised 2026-12-29: classification built, the partition of the statistics
     still to do.** Instead of a hand-made table, `storm-class` classes every window
     from the best track (`storm_class.py`, tests in `test_storm_class.py`), on three
     independent axes: (a) `position_class`, open ocean / coastal / inland, from the
     signed distance of the interpolated TC center to the nearest mainland coast
     (coastal within `--land-km`, default 25 km inland, or `--sea-km`, default 75 km
     offshore, since structure changes faster over land; same Natural Earth land as
     the landfall test); (b) `stage`, pre / post landfall against the active **US**
     landfall (the one nearest in time), with hours from landfall. Revised
     2026-12-30 after the first Orion check: there is no `at` class (a window that
     holds the landfall is decided by its median time, before the landfall time:
     pre, otherwise post), and only US landfalls count, found on Natural Earth
     admin-0 United States land, so Cuba or Mexico never make a window `post` (Ian
     d1 crossed Cuba first); a track with no US landfall is `none`. Revised 2026-12-31 after the Beryl check: a landfall is an ocean-to-US-land step only (leaving the US over Canada and coming back, as Beryl's remnants did at Lake Erie, is not one), and the median-time rule applies only over water; a center over land after a US landfall is `post`; (c)
     `region`, west (Pacific side, including Baja) / gulf / east / other (Mexico's
     Gulf coast, Yucatan, Cuba), from the active landfall point or, with no landfall,
     the nearest coast point. Stage follows the storm center, so rain bands and
     moisture plumes ahead of it fall in `pre` windows (the row keeps `tc_km`, the
     domain-center distance to the TC, to subset them). The table also gives the TC
     intensity and the HAFS cycle centers' distance from the best-track center
     (`hfsa_err_km_*`, `hfsb_err_km_*`); WoFS has no tracked center. Hand
     corrections: `data/storm-class/overrides.csv`. `plot-storm-class` draws the
     track colored by class and a map per window; `storm_class.py --csv-dir` counts
     windows by class, stage and region. Next, after you check the figures: a
     `class` level in `pool_stats`, `bootstrap_stats` and `plot_stats` that repeats
     the statistics per class (one axis, or a combination), with
     `--sample-set all` as the main view since the matched samples will be small.
  *Recommended order:* 1, then 2, then 3, then 4 (4 waits on your classification).
  Item 1 is small and independent; 2 changes which HAFS cycles are scored, so it
  comes before building ensembles from them; 3 is the largest.

### To Consider

**Initial findings** (a snapshot of the pooled E4 / bootstrap E4b tables from
November, before the 0-3 h HAFS bucket joined the default; counts and numbers
change when the tables are regenerated; 11 cases, MRMS truth, 3 km; the head-to-head sample is 12 windows at lead 6 over 4 storms, the
fixed-window lead-curve sample 11 windows). Hypotheses about causes are
untested; none was checked against maps.

1. **WoFS vs HAFS ETS is within noise.** At 10 mm, lead 6: WoFS 0.385, HFSA
   0.389, HFSB 0.365. The paired WoFS - HFSA difference is -0.004, 95 % interval
   -0.086 to +0.061. The one clear ETS separation is WoFS - HFSA at 25 mm
   (-0.037, interval -0.080 to -0.014).
2. **WoFS under-forecasts light rain.** At 0.5 mm its frequency bias is 0.84
   against 1.15 (HFSA) and 1.20 (HFSB); the paired difference (-0.31, interval
   -0.43 to -0.23) excludes zero.
3. **WoFS drifts quickly with lead** (the 32 windows with leads 3-6 h held
   fixed): ETS at 0.5 mm falls from 0.47 at lead 3 to 0.37 at lead 6 and the
   light-rain bias from 0.98 to 0.86, while at 25 mm the bias rises from 0.92 to
   1.23. Light-rain coverage shrinks and heavy rain gets heavier.
4. **The HAFS lead-time decay in the pooled curve is mostly sampling.** The
   unmatched HFSA curve falls from 0.45 (15 h) to 0.27 (51 h), but on the fixed
   set of 12 windows that have a lead-6 cycle, ETS is flat at about 0.38 from 6 to
   36 h and only drops to 0.34 and 0.33 at 42 and 48 h. Different windows enter at
   different leads, so lead curves must use a fixed window set.
5. **No model wins everywhere; it depends on the storm** (10 mm ETS, all leads).
   Milton: WoFS 0.45 vs HAFS 0.39 / 0.40. Helene: HFSB 0.44, HFSA 0.39, WoFS
   0.38. Hilary: all weak (0.17-0.23) and over-forecasting (bias 1.27-1.30).
   Beryl: HAFS under-forecasts (bias 0.73-0.80), WoFS about 1.0.
6. **WoFS members differ more than WoFS differs from HAFS.** At 10 mm the 18
   members' ETS runs 0.315-0.372 and bias 0.84-1.04, a larger spread than the
   model-to-model differences in 1. Which member or summary represents "WoFS"
   matters; ensemble mean and probability-matched mean (Phase G) are needed for a
   fair comparison.
7. **At matched lead WoFS has equal categorical skill but worse continuous
   error.** RMSE is 1.06 mm higher than HFSA over all cells (interval 0.18 to
   2.13) and 2.3 mm higher over wet cells (1.0 to 3.9); correlation 0.55 vs 0.64.
8. **HFSB is better than HFSA at mid leads** in the pooled data: ETS higher by
   0.03-0.06 at 24-36 h, lower at 6 h and 15-18 h. Unequal samples; check on the
   fixed windows.
9. **Useful neighborhood scale.** At 25 mm FSS is below the useful benchmark
   (0.5 + base rate / 2) at 9 km for HFSA and up to about 21 km for WoFS; at 1 and
   10 mm all three are above it at every scale.
10. **The sample is dominated by wet storms.** The share of cells with at least
    10 mm is about 25 % for Helene d1, 16 % Milton, 7-10 % Beryl d1, but only
    0.5-0.8 % for Hilary d1 and d2, so pooled scores are mostly Helene, Milton and
    Beryl.
11. **The 100-150 mm thresholds are too thin to plot unannotated.** HAFS has 484
    cells at 150 mm and 3,267 at 125 mm over the whole sample; their intervals
    include zero or negative ETS. Mark low-`obs_events` points or cap at 50-75 mm.
12. **Data checks.** HFSA and HFSB have identical event counts (same truth cells),
    Beryl 0710 d1 and d2 have a single HAFS window each, and Milton's valid mask
    covers 60,793 cells against 90,000 for most cases.

**Suggested plots**, by finding:

| Finding | Plot |
|---|---|
| 1, 2, 7 | **Forest plot** of paired differences (WoFS - HFSA, WoFS - HFSB, HFSA - HFSB) vs threshold with 95 % intervals and a zero line, one panel each for ETS, bias and RMSE; open markers where the interval includes zero; points with few events greyed. Reads `bootdiff_*_matched_leads.csv`. FSS variant with scale on the vertical axis. |
| 2, 3 | **Performance diagram** (POD vs success ratio, CSI and bias contours), one marker per source and threshold at lead 6, with the WoFS lead 3 -> 6 trajectory as arrows per threshold. |
| 4 | **Lead curves on a fixed window set** with bootstrap bands, labeled with the window count; a faint unmatched curve behind shows the sampling effect. |
| 9 | **FSS vs neighborhood scale** (F1), one panel per threshold, with the useful-FSS line dotted and the first scale above it marked. |
| 5, 10 | **Per-storm dot plot** of ETS and bias by source (storms as rows, marker size ~ event count) annotated with each storm's base rate. |
| 6 | **Strip plot of per-member ETS and bias** (one dot per member) with HFSA and HFSB as horizontal lines; needs the per-run tables, not the pooled ones. |
| 5 | **Leave-one-storm-out dumbbell**: the ETS difference with and without each storm (`loo_storm_*.csv`). |
| 9, 11 | **Heatmap of FSS differences** (WoFS - HAFS), threshold by scale, hatched where the interval includes zero. |
| 12 | **Coverage matrix** (case by lead, window counts in the cells), a supplementary figure. |

The earlier plan, kept as it was:

- **F1.** (Now built for all leads pooled as G11; the per-lead variant is the
  lead panel of G11.) FSS vs neighborhood scale, one curve per lead — the fairness plot for
  the HAFS/WoFS resolution difference.
- **F2.** ETS/CSI vs threshold, per lead.
- **F3.** Lead-time series of bias, RMSE, and FSS at a fixed scale.
- **F4.** Spatial 3 h panels: obs, WoFS, HAFS, differences for selected windows
  (the obs / WoFS / HAFS part is done, see Completed).

*MET:* none — matplotlib reading the Phase E CSV.

---

## Phase G — Later analyses (design when Phase E is stable)

- **G1.** Probability-matched mean of WoFS members; verify it as a field.
  (Queued in Phase F, To Complete, item 3.)
- **G2.** WoFS ensemble and lagged HAFS ensemble (several cycles of one
  configuration, valid at the same window); `gen_ens_prod`, `ensemble_stat`.
  The deterministic part (ensemble mean and PMM scored like members) is queued
  in Phase F, To Complete, item 3; probabilistic scores are G6 below.
- **G3.** Storm-location stratification: moved to Phase F, *To Complete*.
- **G4.** Stage IV sensitivity: repeat E on `truth_source: stage4`.
- **G5.** Mixing HAFS-A and HAFS-B as an explicit experiment.
- **G6. Probabilistic verification** (proposed 2026-12-23; only the rank histograms, G6b, are built).
  Scores the WoFS ensemble and the lagged HAFS ensembles (HFSA, HFSB, pooled) as
  forecasts of exceedance probability, per 3 h window, at the same thresholds as
  the deterministic tests. Weights are scientific relevance (1-5) and effort
  (S/M/L); the build order is below the table.

  | Test | Relevance | Effort | Note |
  |---|---|---|---|
  | Brier score, BSS, reliability and attributes diagram (G6a) | 5 | M | the shared core; ROC and the sharpness histogram come from the same counts |
  | Rank histograms (G6b) | 5 | M | the direct answer to "is the spread right"; the A vs B question |
  | CRPS, spread-skill and spread maps (G6c) | 4 | M | the continuous companion; links to the deterministic MAE |
  | ROC (G6d) | 3 | S | cheap once G6a exists; overlaps reliability and resolution |
  | Ensemble-size fairness (G6e) | 5 | S | not a plot, a condition for every score above |
  | Neighborhood probabilities (G6f) | 4 | M | variant of G6a at 3 km, where point probabilities from 18 members are noisy |
  | Timing errors (G8) | 3 | M-L | needs a definition first |
  | Rain-rate framework (G7) | 2-3 | S (relabel) to L (hourly) | exploratory only |

  *Shared design.* Truth is MRMS on the 3 km grid, the same validity mask, windows
  and bootstrap (resample whole windows) as E4b; counts are pooled by summing, so
  probability-bin counts (reliability, ROC) and rank counts add across windows,
  storms and cases the way contingency counts do. MET can produce them
  (`Ensemble-Stat`: ranks `RHIST`, spread-skill `SSVAR`, CRPS in `ECNT`; `Grid-Stat`
  on a probability field: `PSTD` with the Brier score, `PJC`/`PRC` for reliability and
  ROC), reading the member files the pipeline already regrids; the alternative is
  numpy on the stacked members, which is simpler for random tie-breaking and
  fair-score corrections. Check the exact line types in MET 12.2 before choosing.
  Which route to take is open.

  *Caveats that apply to everything in G6.*
  - **A lagged HAFS ensemble is not a designed ensemble.** Its members are cycles
    at different leads of one configuration (HFSA or HFSB alone), so its spread
    measures cycle-to-cycle forecast change, not perturbation spread, and it is
    expected to differ from WoFS. HFSA vs HFSB spread is therefore a statement about
    lagged variability. HAFS pooled mixes two physics configurations.
  - **Ensemble size varies.** WoFS has 18 members; a HAFS ensemble has a different
    number of cycles per window (2 to about 18 with the 0-3 h cycle). Brier score,
    CRPS and rank histograms depend on the size (fair versions: Ferro 2014). Either
    use the fair Brier score and fair CRPS, or compare at equal size by subsampling
    WoFS to the HAFS count, and bin the rank histogram by relative rank
    (rank / (N + 1)) or by windows of one size.
  - **Dry cells.** Most cells are dry in every member and the observation; they
    produce rank ties and make every score look good. Rank histograms use the
    cells where a member or the observation reaches `wet_thresh_mm` (`--cells
    either`, the default). That selection treats the N members and the observation
    alike, so a reliable ensemble stays exactly flat; only cells dry in all N + 1
    values, which are ties spread evenly over the ranks, are left out. Corrected
    2026-12-28: the first build selected cells where at least one member was wet
    (`forecast`), which keeps unusually wet members while the observation is not
    selected, so it puts the observation too low even for a reliable ensemble (a
    rank-0 spike that grows with member count) and drops the misses; it is kept
    only as a sensitivity set. A trace floor (`--trace-mm`, default 0.1 mm per 3 h)
    counts smaller values as dry before ranking, so regridding residue in a member
    does not put the observation strictly below it; `--trace-mm 0` is the
    unfloored run (`_notrace` files). Ties are split at random with a fixed seed,
    and the cell count is always reported.
  - **Cells are not independent**, so confidence intervals come from the window
    bootstrap, never a per-cell test.

  - **G6a. Brier score, Brier skill score, reliability and attributes diagram.**
    One probability per cell, threshold and window: the fraction of members at or
    above the threshold (`exceedance_percent` in `swath_plots.py` already computes
    it for 25 mm). Brier score per source and threshold, pooled by summing squared
    errors. The Brier decomposition (reliability, resolution, uncertainty) comes
    from the same bin counts, and the attributes diagram is that data drawn with the
    no-resolution and no-skill lines, a sharpness histogram of forecast
    probabilities, and bootstrap consistency bars. *Reference for the skill score:*
    use the **climatological base rate**, one value per threshold, computed leave-
    one-storm-out (the reference is not built from the storm it is scoring). It is
    standard, comparable to the literature, and reuses the leave-one-storm-out
    machinery. A pooled in-sample climatology flatters the forecasts when storms
    differ much in base rate (they do: wet-storm dominance is already finding 10).
    An analytic TC rain solution (R-CLIPER-type: rain rate as a function of
    radius and intensity from the best track) is the better reference for the
    question "does the model beat what you know from the track alone", but it is a
    deterministic pattern, so it has to be turned into probabilities (a 0/1 field
    or a neighborhood fraction), needs the storm intensity per window, and adds a
    model of its own to validate. Recommended: climatology as the primary BSS and
    the analytic baseline as a later, separate "track-only" reference, in the same
    figures as a second set of BSS bars.
  - **G6b. Rank histograms** (WoFS, pooled HAFS, HFSA, HFSB). **Built 2026-12-23,
    run on Orion 2026-12-28 and revised (below):** `run.py <case> rank-hist` writes
    `data/rank-hist/rank_counts_<case>_<res>[_withspinup].csv` (rank counts per
    window, ensemble, lead and cell set: `forecast`, `either`, `all`);
    `rank_hist.py --csv-dir ... --fig-dir ...` pools them and draws
    `rank_all_*`, `rank_storms_*_pN` (5 storms a page) and one
    `rank_windows_<case>_*` per deployment (a panel per window, 1-3 columns by the
    window count, the four ensembles overlaid), plus `rank_summary_*.csv`
    (share of cells with the observation below or above every member against the
    flat share). Member counts: native bins when one size, relative-rank bins
    (counts shared out by overlap over 10 equal bins) when sizes differ; titles
    give the counts. No bootstrap bands yet.
    Revised the same day (2026-12-28): default cells `either`, trace
    floor (`--trace-mm`, default 0.1 mm), a `members` column, `rank_leads_*` (rows
    by lead band: <= 4 h, 5-7 h, > 7 h) and `rank_full_K<K>_*` (only windows whose
    pooled HAFS ensemble has exactly K members, default 16, HFSA and HFSB K / 2
    each, WoFS 18, native bins, with a panel listing the members and the windows
    used). The first results, on forecast-wet cells, showed every ensemble piled at
    rank 0 and WoFS also high at the top ranks; the rank-0 pile is partly the
    selection bias above, so they are to be redone. Original plan: Rank of the
    observation among the sorted members at each wet cell; shape reads as: flat is
    well dispersed, U is under-dispersed (too little spread), dome is
    over-dispersed, a slope is a wet or dry bias. Three aggregation levels in
    separate figures, as asked: all data together, one panel per storm, and one
    small-multiple panel per window (about 47 windows; paged figures). Reading
    across levels is the point: a consistent shape means a systematic spread
    problem, a different shape for each storm means the answer depends on the case.
    Because ranks are counts, they pool by addition and the all-data histogram is
    exact. Every figure states the member count, or uses relative-rank bins.
    **Threshold ladder, built 2026-12-29.** The histograms depend on the rain
    threshold at the low end (a floor turns light values into ties, which are split
    at random, so it also flattens the histogram; raising it from 0.1 to 1 mm took
    HAFS's first bin from about 22% to 12.6%), while the WoFS top-rank excess (12-13%
    against 5.3% if flat) and the HAFS slope's sign hold at every threshold.
    `run.py <case> rank-hist --rain-mm T` sets the trace floor and the wet
    threshold to the same T (files `_rain<T>`). A single-panel figure shows the
    below-all and above-all shares over the flat share against T (0.1, 0.5, 1, 2,
    5, 10 mm per 3 h, 1 = flat). It lives in a separate, small figure project
    (`Hurricane-Rainfall-Figures-AMS-2027/rank_hist_threshold_ladder.ipynb`), fed by
    `trim_data_ams_2027.py rank-ladder`, which pools the counts into
    `example-data/rank_ladder_3km.csv`; that script takes further operations as more
    example figures are added there.
  - **G6c. CRPS, spread-skill and spread maps.** CRPS per source, window and
    storm (mm; with one member it equals the absolute error, so CRPS next to the
    ensemble-mean MAE shows what the distribution adds; CRPS of the PMM and the
    mean from the ensemble work is the deterministic comparison). CRPS is
    dominated by the wettest cells, so report wet cells and log-scaled rain as
    variants. "How members are distributed around the mean at a location" is a
    spread question: plot the ensemble spread (standard deviation of members)
    against the ensemble-mean RMSE (a spread-skill plot, binned by spread; MET's
    `SSVAR`) and add a map of spread beside the mean map in `plot-ensembles`.
  - **G6d. ROC.** Hit rate against false-alarm rate across probability thresholds
    (the member fractions), area under the curve with window-bootstrap bands, one
    curve per source at 10, 25 and 50 mm. False-alarm rate uses all correct
    negatives, so for rare heavy rain the curve sits high; the performance diagram
    (already built) is the companion that ignores them.
  - **G6e. Ensemble-size fairness.** Implemented as the fair scores above and as a
    sensitivity run (WoFS subsampled to the HAFS size).
  - **G6f. Neighborhood probabilities.** Fraction of members exceeding the threshold
    anywhere in a square around each cell (the `nbrhd` widths already in the
    `grid_stat` configuration), then G6a-G6d on that probability field. At 3 km
    with 18 members, point probabilities are coarse and punish small displacements
    that the FSS already treats as acceptable.

  *Build order:* G6e decided first, then G6a with the shared probability field and
  counts, then G6d (nearly free), G6b, then G6c, then G6f.
- **G7. Rain-rate framework (exploratory, not scheduled).** A forecaster prefers
  HAFS rain rate to totals. Two things can be meant, with very different cost.
  (1) The 3 h mean rate (total / 3): the same field, so every score except the
  threshold labels is unchanged (an ETS at 25 mm / 3 h is an ETS at 8.3 mm / h); it
  is a relabelling of thresholds and axes in `plot_stats`, a small change and no new
  information. (2) A real rate verification, at hourly or finer resolution, tests
  intensity and the peak within the 3 h, which is what the totals hide. The
  pipeline would need hourly windows (the accumulation, regrid-wofs/hafs, MRMS and
  Stage IV window builders, the manifest, the `grid_stat` window tags and the
  pooling keys all assume a 3 h window ending on the 00/03/06Z clock); the WoFS
  1 h regrid folder already exists, and whether the HAFS output carries hourly
  accumulations (not only the 3 h bucket) has to be checked first. It would add
  roughly the cost of repeating phases C-E at 1 h with thresholds in mm/h, about
  three times the windows, and much of the `grid_stat`, parse, pool and plot code
  would be reused because it keys on a window end and a tag rather than on the 3 h
  length. Decide after the totals are finished; ask the forecaster which
  thresholds (and which hour of the peak) matter before any design.
- **G8. Timing errors (to define).** "Timing" can mean the rain (when the heavy
  rain arrives and leaves) or the storm (landfall time, position at a given time).
  Candidate definitions: (a) the lag of maximum cross-correlation and the
  peak-hour offset between the observed and forecast domain-mean (or wet-area)
  rain series per case, from the existing 3 h windows, limited to 3 h resolution;
  (b) landfall-time and track errors from the a-deck against the best track
  (`TC-Pairs`, currently not used; the track plots and a-decks already exist),
  which would explain the rain timing; (c) object-based time-shifts with
  `MTD`. Recommended: (b) first because the data are in hand, then (a) to connect
  track timing to rainfall timing. Needs a decision on what "timing" is before
  design.
- **G10. R-CLIPER-type analytic TC rain baseline** (parked 2026-12-23; liked,
  not scheduled). A rain field from the best track and intensity alone (rain rate
  as a function of radius and maximum wind), used as a second reference in the
  Brier skill score (G6a) and as a deterministic baseline for ETS, FSS and RMSE:
  "does the model beat the track alone". It is deterministic, so for probabilities
  it needs a 0/1 or neighborhood-fraction treatment, and it needs the storm's
  intensity per window (best track exists). Revisit after G6a.
- **G9. Other tests suggested** (relevance / effort): spread-skill and spread maps
  (4 / S, in G6c); fair-score size sensitivity (5 / S, G6e); rain volume and peak
  value errors per window (domain-mean rain, domain maximum, area above a
  threshold; 3 / S, from the fields already read); quantile-quantile and
  quantile-bias curves of forecast against observed rain (3 / S, which E5 already
  lists); object-based MODE/MTD verification of rain-area shape and displacement
  (3 / L, already listed under "not used"; the shape-metric port in memory is the
  starting plan); landfalling vs inland partitions of every score above (4 / M,
  waits on item 4 of Phase F, To Complete).

- **G11. Fractions Skill Score over scale and threshold** (built 2026-12-31).
  Computed in Python (`fss.py`, `run.py <case> run-fss`), not through MET, so the
  percentile thresholds, the random reference and the counts are available; MET's
  NBRCNT FSS (already in `grid-stat`) is the check (`run-fss --compare-met`
  recomputes a few runs with the same thresholds and widths and prints the
  differences; expected to agree to MET's 5-decimal rounding). Every window with
  truth is scored against every run on disk (each WoFS member of each init, each
  HFSA and HFSB cycle) on neighborhoods of a x a cells, a = 1 (the grid), 3, 5, 7,
  11, 15, 21, 31, 43, 61 (183 km at 3 km), over scored centres inside the validity
  mask with the whole block on the grid and no missing value. Thresholds: the case
  `grid_stat.thresholds_mm` ladder (as POD) and the 75, 90, 95, 99th percentiles of
  each field in each window (equal event fractions, placement only; windows or
  runs whose percentile is below 0.1 mm are left out). Only sums are stored
  (`data/grid-stat-fss/fss_counts_<case>_<res>.csv`: FBS terms, event counts of
  blocks, the random-reference terms), so pooling over cases, members and HFSA +
  HFSB ("HAFS") is exact (add numerators and denominators, Mittermaier 2021).
  Yardsticks from the same sums: the useful bar 0.5 + o/2 (Roberts and Lean 2008);
  the random-forecast FSS 2of / (o^2 + f^2 + s_o^2 + s_f^2) with s_f^2 = f(1-f)/N
  and s_o^2 measured from MRMS (Antonio and Aitchison, "How to derive skill from
  the Fractions Skill Score"; the paper writes it for o = f and gives no skill
  score, so the general-f form and the skill score (FSS - random)/(1 - random) are
  this project's conventions); and that skill score. `fss_plots.py --csv-dir
  data/grid-stat-fss --fig-dir figures/fraction-skill-score` writes the pooled
  tables and, per kind (mm, pct) and source (WoFS, HAFS, HFSA, HFSB): the FSS grid
  (printed and shaded; star = above random, square = above useful), the skill grid,
  block counts (either field / both fields have an event), WoFS-HAFS, WoFS-HFSA,
  WoFS-HFSB and HFSB-HFSA difference grids, FSS-versus-scale curves with both
  yardsticks, the smallest skilful scale, and FSS against lead. No uncertainty yet
  (bootstrap deferred); boxes with fewer than 200 observed-event blocks are grey.
  Orion run in progress 2026-12-31.
- **G12. AMS 2027 example figures** (separate figure project
  `Hurricane-Rainfall-Figures-AMS-2027`; built 2026-12-30/31). The threshold ladder
  above is one; the others follow.
  **Snapshot maps.** One 3 h window (Beryl,
  2024-07-08 12-15Z: WoFS member 3, HAFS-B cycle 2024-07-07 00Z at 36-39 h, MRMS)
  as three separate figures, each with its own vertical colour bar, in inches on
  the project's example plot's QPF colour ladder (log scale 0.01-5 in, or linear 0-5 in), large fonts, lat/lon
  labels and short titles. `trim_data_ams_2027.py snapshot` writes the three fields
  to `example-data/snapshot_<case>_<YYYYMMDDHH>.nc`; the notebook
  `snapshot_maps.ipynb` in the figure project reads it (case and window set in
  its first cell, with an optional dropdown). Run on Orion and checked 2026-12-31.
  Revised 2026-12-30: the notebook uses the example plot's colour ladder with a
  switch (`COLORBAR = "scaled"` log bar or `"linear"`), "Longitude / Latitude
  (degrees)" labels, default matplotlib fonts at 24 pt, no time stamp, the NHC best
  track and a star at the window midpoint on the MRMS map (titled "MRMS"), and the
  a-deck track of the HAFS cycle on the HAFS map (the snapshot file now carries
  both tracks). The full-ensemble rank figure can be drawn for every rain
  threshold (`rank_hist.py --rain-mm T [T ...] --only full --styles full
  presentation`), the presentation style having bare panel names, no suptitle, cell
  counts, flat line or member list, and larger fonts (`..._presentation.png`).
  Animation (2026-12-30): `trim_data_ams_2027.py snapshot-series --case <yaml> ...
  --hafs-init 2024070700` stacks every 3 h window of one HAFS cycle (WoFS member,
  HAFS, MRMS, both tracks as hours after the init) into
  `series_<case>_<HFSx>_<YYYYMMDDHH>.nc`, one per case (Beryl 7/8 d1, d2 and 7/9
  d1); `snapshot_maps_gif.ipynb` makes one GIF per case and field with fixed
  colour bar and extent and a star moving along the track (smaller star with a white
border, no border on the track lines; the GIFs loop); every window that any of
the HAFS cycle, the WoFS runs or MRMS has is kept, a missing field is blank. Run on
Orion and checked 2026-12-31.

  **Swath GIFs (2027-01-01).** `trim_data_ams_2027.py swath-series --case <yaml>
  [--thresh-mm 25.4]` writes `swath_<case>_ge<thr>mm.nc` (percent of WoFS and of HAFS
  members at or above the threshold per window, the truth, member counts, the best
  track); `swath_maps_gif.ipynb` loops through every valid window and saves one GIF
  per source (WoFS, HAFS, MRMS) and one three-panel GIF, colour bars to the right, lat/lon
  labels, member counts in the panel titles, label "% Members ≥ 1 in / 3h", no
  figure title or contour note. Example case: Milton 20241009 d1. Orion run pending.

  **Available-cases map (2027-01-01).** `trim_data_ams_2027.py cases-map --case
  storms/202[234]_*.yaml` copies each case's `<case>_3km_grid.json` and NHC best track
  into `example-data` (cases without WoFS and the excluded Beryl 20240710 d1 are
  skipped); `available_cases.ipynb` draws a black-and-white US map (states, country
  borders) with every WoFS domain edge and each storm's best track in one colour per
  storm, a legend and lat/lon labels, no rainfall. Orion run pending.

- **G13. Categorical results for the AMS 2027 talk** (built 2027-01-01, in the
  figure project; run pending). `trim_data_ams_2027.py stats-counts --csv-dir
  data/grid-stat/csvs` writes `example-data/ctc_counts_3km.csv`: the contingency
  counts per case, window end, source, lead and threshold (summed over members and
  cycles; Beryl 20240710 d1 excluded, 0-3 h HAFS bucket included, MRMS truth).
  `categorical_results.ipynb` pools them over **every available window** (not the
  matched sets), so HAFS = HFSA + HFSB and WoFS = its members, and draws ETS and
  frequency bias with thresholds labelled in inches per 3 h (rounded: 0.02, 0.04,
  0.1, 0.2, 0.4, 1, 2, 3; the scoring stays in mm): score against threshold (all
  leads) and against lead at 5, 10 and 25 mm. Sets: `main` (WoFS vs HAFS, no error
  bars), `hafs-ab` (adds HAFS-A and HAFS-B), `errors` (window-bootstrap 95 % bands,
  both models resampled together), `wofs-ens` and `hafs-ens` (members, ensemble mean,
  PM mean). No titles, legends inside the axes, large fonts. Leads are the end of the
  3 h window, so the 0-3 h bucket sits at 3 h. Performance diagrams and FSS at a
  fixed scale for the talk come next.

---

## Phase H — Final cleanup

### H1. Delete: dead code and configs
Run a dead-code pass (unused functions, unused config keys, unused imports) and
remove what it finds. Re-decide `obs_regrid_stats` against what the finished pipeline uses.

### H2. Prune the environment and job scripts
Remove dependencies only the deleted code needed from `environment.yml` and
`requirements.txt`. Update the Orion job scripts to the new commands and the
per-deployment YAMLs.

### H3. Documentation
Rewrite `README.md` for the new scope and command list; make this plan reflect
what was built.

*Check:* fresh clone + `conda env create` + `pytest` passes; `run.py --help`
matches the README.

---

## MET programs

**Used**

| Program | Role |
|---|---|
| `regrid_data_plane` | budget regridding of obs and forecasts to the deployment grid |
| `grid_stat` | categorical, continuous, and neighborhood scores (NBRCNT FSS; the FSS-grid test recomputes it in Python and checks against it) |
| `gen_vx_mask` | the MET copy of the validity mask that `grid_stat` reads |
| `stat_analysis` | pooling counts and partial sums across runs and windows (done in `pool_stats.py` instead, so it also runs without MET) |
| `plot_data_plane` | quick raster QC of MET NetCDF output |

**Available but not used, and why**

| Program | Why not |
|---|---|
| `MODE` / `MTD` | object-based verification; to be designed deliberately later |
| `TC-RMW` | storm-relative radial composites; deferred |
| `TC-Pairs` / `TC-Stat` | track error; deferred |
| `Grid-Diag` | joint histograms across cases; existing accumulators cover it |
| `Series-Analysis` | per-grid-point statistics across cases; useful for "where does the model fail" maps, a separate question once E is stable |
| `Point-Stat` | needs point observations; everything here is gridded |
| `Ensemble-Stat` / `gen_ens_prod` | probabilistic verification; gated on Phase G |
