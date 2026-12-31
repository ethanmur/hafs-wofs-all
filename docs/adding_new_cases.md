# Adding a new case

Step-by-step for putting a new storm through the HAFS-vs-WoFS verification on
Orion. Part A is the only part that depends on the year (where the HAFS files
come from); Part B is the same for every case. The design of the analysis itself
is in `analysis_plan.md`; this file is just the how-to.

Each step says where to run it: **[login]**, **[compute]** (a batch or
interactive job) or **[laptop]**. Blocks marked *Your notes* are for you to fill
in as you learn things.

```bash
# at the top of every Orion session
export ROOT=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs   # data lives in $ROOT/data, repo in $ROOT/hafs-wofs-all
cd $ROOT/hafs-wofs-all
module load miniconda3 && conda activate hafs
echo "ROOT=$ROOT"   # must print the path; an empty ROOT turns $ROOT/data/... into /data/...
CASE=storms/<year>_<id>_<name>_<deployment>.yaml   # e.g. storms/2022_09l_ian_20220927_d1.yaml
```

Everything runs at **3 km by default** (the WoFS native grid), and **every** regridded file, grid, mask and
grid_stat file carries `_3km` or `_6km` in its name. `--res-km 6` gives 6 km.
Grids and masks built before this rule have no label and are not read: rerun
`build-grid` and `build-mask` (B3) once per case.

A **case** is one WoFS deployment (e.g. `20220927_d1`) of one storm. A storm with
several deployments is several cases that share one HAFS archive.

| Step | What | Node |
|---|---|---|
| 0 | Register the storm | login / laptop |
| A | Get HAFS files (2023-24 / 2022 / 2020) | see branch |
| B1 | Best track and a-deck | login |
| B2 | Inventories and case YAML | login |
| B3 | Grid, mask, manifest | login |
| B4 | Download obs | **login** (needs internet) |
| B5 | Regrid obs, WoFS, HAFS | **compute** |
| B6 | Check plots | login or compute |
| B7 | Score (`grid-stat`) | **compute** (SLURM) |
| B8 | Parse and pool | login |
| B9 | Track and location plots (optional) | login |
| B10 | Member maps and ensemble maps (optional) | login |
| B11 | Rank histograms, storm classes, FSS (optional) | login / compute |

---

## 0. Register the storm

Edit `analysis/make_case_yamls.py` once per storm:

```python
STORMS = {
    ...
    "2022_IAN": ("2022-09l", "Ian", "bal092022.dat"),   # WoFS folder -> (HAFS id, name, b-deck)
}
HAFS_DATA_DIR = {}    # storm -> folder under data/, only for one kept apart from data/hafs
```

The key is the WoFS folder name under `$ROOT/data/wofs-full/`. Add the HAFS id to
`storms/storm_list.txt` too (read by `fetch_bdecks.py`).

Already registered: 2020 Fay, Hanna, Isaias, Laura, Sally; 2021 Ida; 2022 Ian, Kay,
Nicole; 2023 Hilary, Idalia; 2024 Beryl, Helene, Milton. The 2020 storms are
generated as **Stage IV-only** cases (`STAGE4_ONLY` in the same file): the public
MRMS bucket starts in Oct 2020, so Isaias and the other summer-2020 storms have no
MRMS (checked on the bucket, 30 Jul to 16 Sep 2020: empty). Their YAML gets
`truth_source: stage4` and `regrid.sources: [stage4]`, so `download-obs` fetches
nothing for them; the Stage IV files (B4) are required.

> **Your notes:**
>
>

---

## Part A. HAFS files: pick your branch

Whatever the branch, the end state is the same: full or subset GRIB files laid
out as below, with the 3 h `APCP` bucket in every `f<LLL>` file (3-hourly leads),
for every 6-hourly cycle from 48 h before the first WoFS window to the last.

```text
$ROOT/data/<hafs dir>/<YYYY>-<id>/<HFSA|HFSB>/<YYYYMMDDHH>/<id>.<YYYYMMDDHH>.<hfsa|hfsb>.parent.atm.f<LLL>.grb2
```

`<hafs dir>` is `hafs` (the 2022 retro files live there too) unless `HAFS_DATA_DIR`
says otherwise. Check what landed with `python analysis/hafs_inventory.py $ROOT/data/hafs`
(several roots allowed). The case YAML's `hafs.models` paths must match where the
files are: `regrid-hafs` finding 0 pairs usually means they do not.

### A1. 2023-24: operational HAFSv2, pulled from storage

HAFS output for these years is on HPSS, reachable from **Hera**; pull there, then
move it to Orion with Globus. Operational output sits under
`/NCEPPROD/5year/hpssprod/runhistory/rh<YYYY>/hafs/<id>/<id>.<YYYYMMDDHH>.<hfsa|hfsb>*`.
Pull it on Hera with an `hsi` batch job like `pull_hpss.sh` (kept in
`data/rainfall-hafs-wofs/`, outside this repo): list one prefix per cycle in
`targets=( ... )`, set the `cd` destination, `sbatch` it on the `service`
partition **[Hera login to submit; runs on a transfer node]**.

```bash
# [Hera]
mkdir -p logs && sbatch pull_hpss.sh
# [Globus]  Hera destination  ->  $ROOT/data/hafs-zip/<storm name>
# [Orion]   untar only the parent atm files, in parallel (~1 min per cycle vs ~6 for a full untar)
sbatch $ROOT/code-local/jobs/unzip_hafs_parallel.sh   # edit the storm/cycles inside first
```

Unzip one cycle first to confirm the layout, then the rest. The untarred files must
end up in the layout above (`data/hafs/<YYYY>-<id>/<HFSA|HFSB>/...`).

> **Your notes** (which system HPSS is reachable from, how files get to Orion,
> whether you can pull only `parent.atm`):
>
>

### A2. 2022: NOAA retrospective runs (HAFSv1) from the public S3 bucket

Only Ian and Nicole exist there; see `2022_cases_runbook.md` and
`hafs_aws_2022_availability.md`. The script subsets each file to its 3 h
rainfall by byte range, so it is small enough for a laptop.

```bash
# [laptop]  --dry-run first; --cycles to limit; --tracks also builds the retro a-deck
python analysis/fetch_hafs_aws.py --case ian --configs HFSA HFSB --tracks --dry-run
python analysis/fetch_hafs_aws.py --case ian --configs HFSA HFSB --tracks
# then Globus  <laptop>/hafs-2022-aws/<YYYY>-<id>/*  ->  $ROOT/data/hafs/<YYYY>-<id>/
#   (i.e. merge the storm folders into data/hafs; keep adeck/ for the next line)
# [login]  retro a-decks go where plot-hafs-tracks looks
mkdir -p $ROOT/data/adeck && cp <where adeck/ landed>/a*2022.dat $ROOT/data/adeck/
```

A storm other than Ian/Nicole needs a `CASES` entry in `fetch_hafs_aws.py`
(only if it is actually in the bucket: `aws s3 ls --no-sign-request s3://noaa-nws-hafs-pds/hfsa_retro/`).

> **Your notes:**
>
>

### A3. 2020, 2021 Ida, 2022 Kay: no archive, so re-run HAFS

Nothing on the public bucket covers these (its retro runs are only Ian, Nicole and
Fiona in Sep-Nov 2022). Initial and boundary conditions come from the same HPSS
route as A1 (pull on Hera, Globus to Orion). Plan: HAFSv2 (`production/hafs.v2`, e.g. tag `hafs.v2.0.2`) on Orion, HFSA and
HFSB, 6-hourly cycles to cover each case (48 h before the first WoFS window to the
last window), forecasts long enough to reach the window end. Outline from the
HAFS docs; fill in the real procedure:

```bash
git clone -b production/hafs.v2 --recursive https://github.com/hafs-community/HAFS.git
cd HAFS/sorc && ./install_hafs.sh > install_hafs.log 2>&1    # builds, links fix files
cd ../parm && cp system.conf.orion system.conf               # edit account, disk paths
# cycles and storms: rocoto/hafs_workflow.xml.in via cronjob_hafs.sh (cron runs on orion-login-1 only)
```

Then copy or link each cycle's `parent.atm.f<LLL>.grb2` into the layout above,
and keep the run's `*.parent.trak.atcfunix` files: they are the forecast tracks
(see B1).

> **Your notes** (system.conf settings, input data for 2020, storm list, rocoto
> commands, run time per cycle):
>
>

---

## Part B. Everything else (all years)

### B1. Best track and a-deck **[login]**

```bash
python analysis/fetch_bdecks.py --storms 2022-09l            # b-deck -> $ROOT/data/bdeck
python analysis/fetch_bdecks.py --adeck --storms 2023-10l    # a-deck (HFSA/HFSB tracks) -> $ROOT/data/adeck
python analysis/fetch_bdecks.py --inventory                  # what is on disk
```

Skip `--adeck` for 2022 (the retro tracks come from A2). For 2020 re-runs the
a-deck must be built from your own run's `parent.trak.atcfunix` files:
`fetch_hafs_aws.py` `write_adeck()` does that concatenation for the retro files.

### B2. Inventories and the case YAML **[login]**

```bash
python analysis/wofs_inventory.py $ROOT/data/wofs-full --csv wofs_inventory.csv --windows-csv wofs_windows.csv
python analysis/hafs_inventory.py $ROOT/data/hafs \
    --wofs-windows wofs_windows.csv --members-csv hafs_members.csv
python analysis/make_case_yamls.py wofs_inventory.csv wofs_windows.csv --out-dir storms
git diff --stat storms/        # only the new/changed cases should differ
```

The YAML holds the scored period, HAFS cycles and every output path; do not edit
the scoring window by hand, fix the inventory instead. A case with no complete
WoFS 3 h window is written with `wofs.available: false` and cannot be run.

### B3. Grid, mask, manifest **[login]**

```bash
python analysis/run.py $CASE build-grid       # verification grid from the WoFS domain
python analysis/run.py $CASE build-mask       # where the obs can be trusted   # both build-grid and build-mask write _3km files, so rerun them once if you only have 6 km ones
python analysis/run.py $CASE build-manifest   # every window and what is on disk for it

# or build the grid for every case at once (~30 s each); check the maps and the grid json
for f in storms/20*.yaml; do echo "== $f"; python analysis/run.py $f build-grid 2>&1 | grep -E "^Grid|^Check|^Spacing|ERROR|no grid"; done
```

Check the sanity maps in `$ROOT/figures/regrid-wofs/` and the grid JSONs in
`$ROOT/data/json-grids/`.

Read the manifest CSVs in `$ROOT/data/window-manifests/` before going on: they
say which windows have enough HAFS cycles (`testable`, `wofs_only`, `no_wofs`).

### B4. Download obs **[login: needs internet]**

```bash
python analysis/run.py $CASE download-obs     # MRMS hourly from s3://noaa-mrms-pds
# every case at once:
for f in storms/20*.yaml; do python analysis/run.py $f download-obs --sources mrms; done
```

`download-obs` skips Stage IV-only cases (2020). Expect up to ~30 min per case.

**Stage IV (by hand, Globus):** nothing in the repo fetches it, and the 2020 storms
need it as truth. From the NCAR archive (ds507.5):

1. Open <https://gdex.ucar.edu/datasets/d507005/> (linked from
   <https://data.eol.ucar.edu/dataset/21.093>), then *Data Access* and the Globus
   transfer for all products; open the `stage4` folder on the NCAR collection.
2. Send the monthly tar files for your storms to
   `/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/stage-iv` on Orion (small, quick).
   2023 and 2024 are already there; add 2020 (Jul-Sep), 2021 (Aug-Sep), 2022 (Sep, Nov).
3. Untar in place **[login]**, then check the case sees every hour (`regrid-obs`
   stops and lists any missing Stage IV hour):

```bash
cd $ROOT/data/stage-iv && for f in *.tar; do tar -xf "$f"; done
```

A start time on the hour (e.g. `2024070512`) makes the obs pull begin at the next
hour (13 UTC): bucket labels are hour-ends.

### B5. Regrid everything onto the grid **[compute]**

Needs `module load met` (eccodes comes with the conda env). Submit one job per
case; 3 km is the default, so no flag is needed; add `--res-km 6` or `--sources mrms` to any step only if you want them. Your
existing example is `$ROOT/code-local/jobs/helene_regrid.sh` (runs one case's YAML):
copy it and change the YAML, or use the template below. Check the output when done
(one `.nc` per product per hour in `$ROOT/data/stage-iv-regrid/` and
`mrms-regrid/`), and move the SLURM log into the jobs `logs/` folder.

```bash
mkdir -p $ROOT/data/logs
cat > regrid_job.sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=regrid
#SBATCH --account=<account>
#SBATCH --partition=orion
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --output=$ROOT/data/logs/slurm_%j.out
module load miniconda3 met && conda activate hafs
cd $PWD
for step in regrid-obs window-obs regrid-wofs regrid-hafs; do
  python analysis/run.py $CASE \$step || exit 1
done
EOF
sbatch regrid_job.sbatch
```

Order matters: `regrid-obs` then `window-obs` (3 h windows); `regrid-wofs` and
`regrid-hafs` need the grid from B3. Each command also writes its own log to
`$ROOT/data/logs/`.

### B6. Look before you score **[login or compute]**

```bash
python analysis/run.py $CASE plot-hafs-check   # native vs regridded HAFS: catches a bad regrid
python analysis/run.py $CASE plot-eyeball      # WoFS | HAFS | truth panels
python analysis/run.py $CASE plot-mask-check   # validity mask vs truth
```

### B7. Score **[compute: SLURM]**

Optional but recommended first: the ensemble mean and probability-matched mean (PMM)
fields. `build-ensembles` reads the regridded WoFS and HAFS members and writes
`$ROOT/data/ensemble-regrid/<deployment>_<storm>/` (WoFS: one ensemble per init;
HAFS: HFSA, HFSB and HFSA+HFSB lagged cycles per window, labelled by the youngest
cycle). `grid-stat` then scores them like members; rerun it after any new regrid
(only changed ensembles are rewritten and rescored).

```bash
python analysis/run.py $CASE build-ensembles
```

`grid-stat` runs `SLURM_CPUS_PER_TASK` MET calls at once and resumes where it
stopped; one job per case.

```bash
sbatch --account=<account> --partition=orion --time=08:00:00 --cpus-per-task=16 \
  --wrap "module load miniconda3 met && conda activate hafs && cd $PWD && \
          python analysis/run.py $CASE grid-stat-test && python analysis/run.py $CASE grid-stat"
```

Run `grid-stat-test` (one window) alone first and check its row counts by hand.

### B8. Parse and pool **[login]**

```bash
python analysis/run.py $CASE parse-stat      # .stat -> $ROOT/data/grid-stat/csvs/stat_*_<case>_3km.csv
# data/ lives in $ROOT, not in the repo: always pass absolute paths to the pooling tools
ls $ROOT/data/grid-stat/csvs | head          # check the *_3km.csv tables exist first
CSV=$ROOT/data/grid-stat/csvs; POOLED=$ROOT/data/grid-stat/csvs_pooled   # always give --out-dir $POOLED
python analysis/pool_stats.py --csv-dir $CSV --out-dir $POOLED
# the bootstrap tables plot_stats.py reads (all five, each with --out-dir $POOLED):
python analysis/bootstrap_stats.py --csv-dir $CSV --out-dir $POOLED --level all storm              # unmatched lead curves
python analysis/bootstrap_stats.py --csv-dir $CSV --out-dir $POOLED --pool-leads --no-loo         # unmatched, all leads summed
python analysis/bootstrap_stats.py --csv-dir $CSV --out-dir $POOLED --matched fixed --no-loo      # matched lead curves
python analysis/bootstrap_stats.py --csv-dir $CSV --out-dir $POOLED --matched leads               # matched, lead 6 h (+ paired differences)
python analysis/bootstrap_stats.py --csv-dir $CSV --out-dir $POOLED --matched windows --pool-leads --no-loo   # matched, all leads summed
python analysis/plot_stats.py --pooled-dir $POOLED --fig-dir $ROOT/figures/stats-categorical-continuous
# error bars are off by default; --errorbars with|both adds the bootstrap bands
# ensembles (after build-ensembles + grid-stat + parse-stat + pool + bootstrap):
python analysis/plot_stats.py --pooled-dir $POOLED --fig-dir $ROOT/figures/stats-categorical-continuous \
    --ensemble-mean true --ensemble-pmmean true            # members plus both ensemble products
python analysis/plot_stats.py --pooled-dir $POOLED --fig-dir $ROOT/figures/stats-categorical-continuous \
    --ensemble-mean true --ensemble-pmmean true --all-members false   # ensembles alone
```

`--ensemble-mean` / `--ensemble-pmmean` (true or false, default false) add the
ensemble mean / probability-matched mean of WoFS, HFSA, HFSB and pooled HAFS (dashed /
dotted lines, names gain `_ensmean` / `_enspmm`); `--all-members` (default true) set to
false leaves the single members out. The bootstrap tables then also hold paired
differences such as `wofspmm - wofs` and `hafspmm - hafsmean`, which say whether
averaging adds skill. A lagged HAFS ensemble is labelled by its youngest cycle's lead.

`plot_stats.py` writes two sets of the same figures: with the 95 % window-bootstrap
error bars/bands (`<fig-dir>/with-errorbars/`, names end `_errorbars`) and without
them (`<fig-dir>/no-errorbars/`, names end `_noerrorbars`). `--errorbars with` or
`--errorbars without` writes one set; `--no-bands` still works and writes unlabelled
names straight into `--fig-dir`.

If `pool_stats.py` prints `no stat_*_3km.csv ... skipped` for every line type, it found
no tables at all (wrong `--csv-dir`, `parse-stat` not run, or a different resolution tag):
nothing was pooled. The `Excluded :` line is only the exclude list.

Pooling covers every case that has CSVs. To keep a case out of the pooled tables
(different HAFS version, bad domain), add it to `EXCLUDED_CASES` in `pool_stats.py`.

### B9. Optional track and location plots **[login]**

```bash
python analysis/run.py $CASE storm-location     # domain center vs best track and landfall (prints)
python analysis/run.py $CASE plot-tc-location
python analysis/run.py $CASE plot-hafs-tracks   # needs the a-deck from B1
```

### B10. Member maps and ensemble maps **[login]**

```bash
# percent of WoFS and HAFS members at or above 25 mm / 3 h, beside MRMS, per window
python analysis/run.py $CASE plot-swaths                  # --thresh-mm 25 is the default
# -> $ROOT/figures/ensemble-swaths/swaths_<case>_<window end>_ge25mm.png
# ensemble mean and PM mean next to the observations (needs build-ensembles from B7)
python analysis/run.py $CASE plot-ensembles
# -> $ROOT/figures/ensemble-means/ensmean_<case>_<window end>.png and enspmm_...png
#    six panels: WoFS | HAFS A+B | HFSA | HFSB | MRMS | Stage IV; a blank panel = not available
```

To see how the members performed for the 2022 cases, run both for each 2022 YAML
(`for Y in "$REPO"/storms/2022*.yaml; do python analysis/run.py "$Y" plot-swaths; done`);
the maps also sit in the same folders as the other cases, one file per window.

### B11. Rank histograms, storm classes and the Fractions Skill Score **[login / compute]**

All three read the regridded files and tables from B5 to B8 (rank histograms and FSS
need `grid-stat` done; FSS and rank-hist read the files directly, so run them as
batch jobs, one case per task, the way B7 does). Each writes a flat folder under
`$ROOT/data` and `$ROOT/figures`.

```bash
# rank of the truth among the members (WoFS, pooled HAFS, HFSA, HFSB)
python analysis/run.py $CASE rank-hist                  # --trace-mm 0.1 floor by default
python analysis/run.py $CASE rank-hist --rain-mm 1      # threshold ladder: floor = wet threshold = 1 mm
python analysis/rank_hist.py --csv-dir $ROOT/data/rank-hist --fig-dir $ROOT/figures/rank-histograms
#   --rain-mm T [T ...] --only full --styles full presentation  for the full-ensemble figure per threshold

# storm center class (ocean/coastal/inland, pre/post US landfall, region) per window
python analysis/run.py $CASE storm-class                # --land-km 25 --sea-km 75 are the defaults
python analysis/run.py $CASE plot-storm-class           # figures to check the table
python analysis/storm_class.py --csv-dir $ROOT/data/storm-class   # counts over all cases
# hand corrections: $ROOT/data/storm-class/overrides.csv

# Fractions Skill Score over block size and threshold (Python, not MET)
python analysis/run.py $CASE run-fss                    # --fss-cells 1 3 5 ... --fss-pct 75 90 95 99
python analysis/run.py $CASE run-fss --compare-met      # sanity check against grid-stat's NBRCNT FSS
python analysis/fss_plots.py --csv-dir $ROOT/data/grid-stat-fss --fig-dir $ROOT/figures/fraction-skill-score
```

`plot-storm-class` needs the Natural Earth land polygons (cartopy downloads them on
first use; compute nodes have no internet, so fill the cache once on a login node,
under `~/.local/share/cartopy`). `run-fss` costs roughly 10-20 minutes a case (not yet
timed): submit one SLURM task per case with the B7 template. The `class` level for the
pooled statistics is not built yet; `storm-class` only writes the table.

The AMS 2027 example figures (snapshot maps, GIFs, threshold ladder) live in a separate
figure project and are fed by `analysis/trim_data_ams_2027.py`; they are not part of
running a case.

> **Your notes** (job sizes that worked, queue times, gotchas per step):
>
>

---

## Quick checklist

- [ ] Storm in `STORMS` (and `HAFS_DATA_DIR` if needed), id in `storm_list.txt`
- [ ] HAFS files in the layout; `hafs_inventory.py` sees every cycle
- [ ] b-deck and a-deck on disk
- [ ] `make_case_yamls.py` run; case says `wofs.available: true`
- [ ] grid, mask, manifest built; manifest read
- [ ] MRMS cached (and Stage IV if used)
- [ ] regrid steps finished with no failed budget checks
- [ ] check plots look right
- [ ] `grid-stat-test` rows verified, then `grid-stat`, `parse-stat`
- [ ] optional: `build-ensembles`, `rank-hist`, `storm-class`, `run-fss` (B10, B11)
