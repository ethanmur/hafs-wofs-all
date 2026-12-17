# 2022 cases (Ian, Nicole): steps on Orion

Ian and Nicole 2022 have WoFS runs on Orion
(`data/wofs-full/2022_IAN/{20220927_d1,20220928_d1}`, `2022_NICOLE/20221109_d1`)
but no HAFSv2 runs. The HAFS side is NOAA's **HAFSv1 retrospective** rainfall,
subset from `s3://noaa-nws-hafs-pds` by `analysis/fetch_hafs_aws.py` (see
`docs/hafs_aws_2022_availability.md` for what is missing).

The three case YAMLs in `storms/` carry the right deployments and paths, but
they are `wofs.available: false` until the WoFS inventory has been run: the
scoring window and the verification grid come from the WoFS files, which are
only on Orion. Steps 1-4 fix that; step 5 onward is the usual per-case run.

Run on Orion from the repo, with `module load miniconda3; conda activate hafs`.
`ROOT=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs`.

## 1. Put the laptop downloads in place

Globus the laptop folder `hafs-2022-aws` to Orion, move its storm folders
(`2022-09l/`, `2022-17l/`) into `$ROOT/data/hafs/`, and keep `adeck/` where you can
find it (below uses `$ROOT/data/hafs-2022-aws/adeck`). Then:

```bash
mkdir -p $ROOT/data/adeck
cp $ROOT/data/hafs-2022-aws/adeck/aal*2022.dat $ROOT/data/adeck/
```

The cycle files must read `$ROOT/data/hafs/2022-09l/HFSA/<YYYYMMDDHH>/09l.<YYYYMMDDHH>.hfsa.parent.atm.f<LLL>.grb2`
(the layout the case YAMLs point at). The two `aal*2022.dat` files are the retro
HFSA/HFSB forecast tracks in a-deck format. **Do not run `fetch_bdecks.py --adeck`
for these storms**: the NHC a-deck does not hold the retro forecasts.

## 2. Best tracks (login node, small)

```bash
python analysis/fetch_bdecks.py --storms 2022-09l,2022-17l
python analysis/fetch_bdecks.py --inventory
```

## 3. Inventories and YAMLs

```bash
python analysis/wofs_inventory.py $ROOT/data/wofs-full --csv wofs_inventory.csv --windows-csv wofs_windows.csv
python analysis/hafs_inventory.py $ROOT/data/hafs --wofs-windows wofs_windows.csv --members-csv hafs_members.csv
python analysis/make_case_yamls.py wofs_inventory.csv wofs_windows.csv --out-dir storms
git diff --stat storms/ wofs_inventory.csv wofs_windows.csv hafs_members.csv
```

`make_case_yamls.py` rewrites every YAML. Check that only the three 2022 files
change among `storms/` (the 2023-24 ones should not). `hafs_inventory.py` takes
one or more HAFS roots; with 2022 in `data/hafs` one root covers all years.

## 4. Check the 2022 windows before going on

- The three YAMLs should now say `wofs.available: true`, with `valid_start`,
  `valid_end` and a `hafs:` block whose models point at `data/hafs/` (where the files are; a wrong path gives "0 pairs" in `regrid-hafs`).
- Read the `hafs_members.csv` rows for 2022. The member rule needs 8 cycles
  (HFSA + HFSB together) initialized in the 48 h before each window. Nicole's
  server holds cycles only from 9 Nov 00Z, so early Nicole windows will be
  `thin` (a few members) and some may be `none`; Ian's missing HFSA cycles
  (24 Sep 06Z/12Z, 25 Sep 00Z) are more than 48 h before the first WoFS
  window, so Ian should be unaffected. This is an expectation from the cycle
  list, not a result: the inventory decides.

## 5. Per case, in order (as in the README)

```bash
for c in 2022_09l_ian_20220927_d1 2022_09l_ian_20220928_d1 2022_17l_nicole_20221109_d1; do
  python analysis/run.py storms/$c.yaml build-grid
  python analysis/run.py storms/$c.yaml build-mask
  python analysis/run.py storms/$c.yaml build-manifest
done
```

Then, per case: `download-obs` (login node), `regrid-wofs`, `regrid-hafs`,
`regrid-obs`, `window-obs`, the plots, `grid-stat`, `parse-stat`.

- **MRMS** (`download-obs`): the S3 bucket has hourly
  `MultiSensor_QPE_01H_Pass2_00.00` for 2022 (checked 27 and 29 Sep and 9 Nov:
  24 files each), so the existing downloader works unchanged.
- **Stage IV** is still placed by hand (`ST4.<YYYYMMDD>` files in
  `data/stage-iv/`); nothing in this repo fetches it. Needed only for the
  Stage IV sensitivity runs (`--sources stage4`).
- **`regrid-hafs`** reads the `tp` 3 h bucket (`APCP` / `A3`) from the subset
  files; the subset keeps only that message, plus a duplicate at f003 that is in
  NOAA's own file. Needs `module load met` as before.
- **Tracks**: `plot-hafs-tracks` and `plot-tc-location` read
  `data/adeck/aal092022.dat` and `aal172022.dat` from step 1.

## Caveats to carry into the analysis

- These HAFS runs are the HAFSv1 retrospective configuration, not the HAFSv2 used
  for 2023-24, so 2022 scores are not strictly like-for-like with the other years.
  Keep them separable in the pooled tables (`pool_stats.py` has an
  `EXCLUDED_CASES` mechanism for this if needed).
- Rainfall maxima in a few 3 h buckets reach 400-550 mm; look at them in
  `plot-hafs-check` before trusting extremes.
- About 28% of each parent grid is masked (GRIB bitmap, fill value 9999). eccodes
  returns 9999 there; MET should treat the bitmap as missing, but that was not
  tested here, so check `plot-hafs-check` for a stray 9999 border.
