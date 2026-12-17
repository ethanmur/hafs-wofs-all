# HAFS & WoFS rainfall verification

Case-driven tools for verifying 3 h tropical-cyclone rainfall from HAFS (HFSA,
HFSB cycles) and the WoFS 18-member ensemble against MRMS (Stage IV is the
sensitivity product). Each WoFS deployment is one case: every product is
regridded to that deployment's 900 x 900 km domain on a common grid (3 km is
the default and the working resolution; `--res-km 6` or `grid.res_km` changes it;
every output name carries `_3km` or `_6km`), and
scoring uses absolute-clock 3 h windows. `docs/analysis_plan.md` is the
authoritative design, phase by phase.

## Setup

On Orion or Hercules:

```bash
module load miniconda3
conda env create -f environment.yml
conda activate hafs
```

The main dependencies are NumPy, SciPy, PyYAML, boto3, cfgrib, ecCodes,
xarray, Matplotlib, Cartopy, Seaborn, and Pillow. `environment.yml` is preferred because it
installs the required native GRIB and mapping libraries.

## Run one deployment

One YAML per deployment lives in `storms/` (regenerate with
`analysis/make_case_yamls.py`; do not edit scoring windows by hand). Run the
steps in order; global flags `--res-km N`, `--sources stage4 mrms` and `--coast-km N`
(mask buffer, 150 km by default) apply to any of them.

```bash
python analysis/run.py storms/<case>.yaml build-grid       # verification grid
python analysis/run.py storms/<case>.yaml build-mask       # observation-validity mask
python analysis/run.py storms/<case>.yaml build-manifest   # windows and what is on disk
python analysis/run.py storms/<case>.yaml regrid-wofs      # WoFS 1 h / 3 h on the grid
python analysis/run.py storms/<case>.yaml regrid-hafs      # HAFS 3 h buckets on the grid
python analysis/run.py storms/<case>.yaml download-obs     # login node: fetch MRMS
python analysis/run.py storms/<case>.yaml regrid-obs       # hourly obs on the grid
python analysis/run.py storms/<case>.yaml window-obs       # obs 3 h windows
python analysis/run.py storms/<case>.yaml plot-eyeball     # WoFS | HAFS | truth panels
#   one-run overrides: --members 0 3 6 9  --windows 5  --cycle-every-h 12  --domain wide|wofs
python analysis/run.py storms/<case>.yaml plot-hafs-check  # native vs regridded HAFS
python analysis/run.py storms/<case>.yaml plot-mask-check    # validity mask vs truth windows
python analysis/run.py storms/<case>.yaml grid-stat-test     # E1: grid_stat on one window
python analysis/run.py storms/<case>.yaml grid-stat          # E2: every window, every run (one SLURM job per deployment)
python analysis/run.py storms/<case>.yaml parse-stat         # E3: .stat files -> data/grid-stat/csvs/stat_<linetype>_<case>_3km.csv
python analysis/run.py storms/<case>.yaml storm-location     # G3 step 1: distance from the domain center to the TC and to landfall, per window (print only)
python analysis/fetch_bdecks.py --adeck                      # download a-decks (HFSA/HFSB forecast tracks) into data/adeck/
python analysis/fetch_hafs_aws.py --case ian --configs HFSA HFSB --tracks  # 2022 retro 3 h rain from NOAA's S3 bucket (laptop-friendly; --dry-run first; --cycles to limit; writes availability_<case>.csv)
python analysis/run.py storms/<case>.yaml plot-hafs-tracks   # best track under the HAFS cycle tracks, per window
python analysis/run.py storms/<case>.yaml plot-tc-location   # best track, domain, nearest fix and landfall with distances, per window
python analysis/pool_stats.py --csv-dir data/grid-stat/csvs  # E4: pooled scores (laptop or Orion; no MET needed). On Orion data/ is $ROOT/data, so use --csv-dir $ROOT/data/grid-stat/csvs
python analysis/bootstrap_stats.py --csv-dir data/grid-stat/csvs --matched leads  # E4b: window-bootstrap CIs, paired differences, leave-one-storm-out
python analysis/plot_stats.py --pooled-dir data/grid-stat/csvs_pooled --fig-dir figures/stats-categorical-continuous  # F: score vs lead / threshold, performance diagrams; writes with-errorbars/ and no-errorbars/ sets (--errorbars with|without for one)
```

`plot-regrid` and `stats-regrid` are the obs-product checks. The regrid steps
need `module load met` (and eccodes for `regrid-hafs`). Outputs go to flat
`data/<kind>/` and `figures/<kind>/` folders with the case in the file name; a
non-default resolution adds `_<N>km`. Large model data and generated products
are excluded from Git.

## Tests

```bash
python -m pytest analysis/tests -q
```

Tests use synthetic fields and stand-ins for MET, so they need no HPC archive or
downloads.

## Repository layout

```text
analysis/
  run.py              command dispatcher
  deployment_case.py  per-deployment YAML loading and every output path
  make_case_yamls.py  writes the case YAMLs from the inventories
  wofs_inventory.py   WoFS archive inventory (A1)
  hafs_inventory.py   HAFS cycle inventory (A1b)
  accum_windows.py    absolute-clock 3 h windows
  verification_grid.py grid builder       masks.py   observation-validity mask
  window_manifest.py  window manifest (D6)
  wofs_windows.py     WoFS 1 h / 3 h on the grid (D3)
  hafs_windows.py     HAFS 3 h on the grid (D4)
  obs_cases.py        obs download, cache and MET regrid
  obs_windows.py      obs 3 h windows (D5)
  eyeball_plots.py    eyeball and HAFS check panels (D5b)
  mask_check.py       validity mask vs truth windows (E0b)
  grid_stat_windows.py grid_stat configuration, one-window test (E1), all-window run (E2)
  stat_tables.py       .stat files -> one tidy CSV per line type per case (E3)
  pool_stats.py        pooled scores from summed counts and partial sums (E4)
  bootstrap_stats.py   window-bootstrap intervals, paired differences, leave-one-storm-out (E4b)
  plot_stats.py        lead / threshold score curves and performance diagrams (F)
  storm_location.py    domain center vs best-track fix and landfall, printed per window (G3)
  adeck.py / track_plots.py  HAFS forecast tracks from a-decks; the two track maps (G3)
  obs_regrid_plots.py / obs_regrid_stats.py / plot_common.py / plot_units.py
  met_regrid.py       MET regrid_data_plane wrapper and budget check
  stage4_hourly.py    Stage IV hourly access
  best_track.py       NHC b-deck parsing
  fetch_bdecks.py     b-deck downloader        grid_spacing.py  GRIB spacing check
  fetch_hafs_aws.py   Ian/Nicole 2022 HAFS retro 3 h rain from s3://noaa-nws-hafs-pds (byte-range subset of each file)
  tests/              unit and plotting tests
storms/               one YAML per deployment
docs/analysis_plan.md the plan
docs/hafs_aws_2022_availability.md  which Ian/Nicole 2022 retro cycles and leads were fetched or are missing
docs/adding_new_cases.md  step-by-step for a new case on Orion (HAFS branches by year, one common list for obs and scoring)
docs/2022_cases_runbook.md  Orion steps for the Ian/Nicole 2022 cases (data, b-decks, inventories, YAML regeneration)
```
