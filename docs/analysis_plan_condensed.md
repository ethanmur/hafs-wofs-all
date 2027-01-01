# HAFS / WoFS precipitation verification — condensed plan

One bullet per bullet or step of [analysis_plan.md](analysis_plan.md), for a quick
view of the pipeline and what is left. **Kept in sync with the full plan: every
change to `analysis_plan.md` is made here too.** Detail, numbers and caveats live
in the full plan; ✅ done, 🔧 built but unchecked on real data, ⏳ to do.

## Next up (Phase F work queue, in order)

1. ✅ (checked on Orion 2026-12-23) `plot-swaths` built: WoFS (blue, left) vs HAFS (vermillion, right, HFSA+HFSB pooled), percent of members at or above `--thresh-mm` (default 25 mm / 3 h), now 3 panels (WoFS | HAFS | MRMS with truth contour and full best track), larger fonts, darker 100% end, MRMS in mm with round ticks; 
2. ✅ 0-3 h HAFS period included by default (2026-12-04; `--no-spinup` / `--first-bucket exclude` to leave it out; included files end `_withspinup`); tables and figures to regenerate on Orion.
3. ✅ (run and checked on Orion 2026-12-23) WoFS and HAFS ensembles (HFSA, HFSB, all HAFS): `build-ensembles` + `grid-stat` score mean and PMM like members; `plot_stats --ensemble-mean/--ensemble-pmmean/--all-members` (error bars now off by default); `plot-ensembles` 6-panel maps (WoFS, HAFS A+B, HFSA, HFSB, MRMS, Stage IV). 
4. 🔧 Storm-position classification built 2026-12-29: `storm-class` (ocean/coastal/inland: 25 km inland or 75 km offshore of the coast; pre/post US landfall only, window decided by its median time, no `at`, Cuba/non-US never counts; revised 2026-12-30 and 12-31 (landfall = ocean to US land only; over land after landfall is always `post`), region west/gulf/east/other, HAFS center errors) and `plot-storm-class` figures to check it; Orion run and your check pending, then the `class` level in pool/bootstrap/plot partitions the statistics.
5. 🔧 Probabilistic verification (G6): rank histograms (G6b) built and run on Orion (revised 2026-12-28, results to re-read); next G6e (ensemble-size fairness) and G6a (Brier, attributes diagram).
6. 🔧 FSS-grid (G11) built 2026-12-31: `run-fss` for all cases (+ `--compare-met` on a few), then `fss_plots.py`; Orion run in progress.
- ⏳ G3 stratification (storm distance): step 1 (`storm-location` printout) done; check all 11 domains, then the stratification.
- 🔧 `plot-tc-location`: built on synthetic data; check on the real domains (`plot-hafs-tracks` is confirmed).

## Settled design decisions

- ✅ One grid per WoFS deployment; the unit of work is (storm, deployment).
- ✅ The WoFS native domain is the verification domain (900 x 900 km, WoFS projection), all rainfall in the box.
- ✅ Resolution is configurable (3 km default, the native WoFS grid, used for the statistics; 6 km by `--res-km 6`, built by block-averaging it).
- ✅ No track swath; storm proximity is a per-window diagnostic, not a mask (G3).
- ✅ Observation validity mask (150 km US-land buffer, `--coast-km` for sensitivity) excludes cells with no truth.
- ✅ HAFS cycle range (`init_start`/`init_end`) is independent of the scored period (`valid_start`/`valid_end`).
- ✅ 3 h accumulation windows on an absolute 00/03/06Z clock, not init-relative.
- ✅ One comparison scope, WoFS vs HAFS vs obs, on the same cells and windows; individual runs first, ensembles after.
- ✅ Flat `data/` and `figures/` folders by kind, case in the file name, no `output/` tree.
- ✅ Simultaneous deployments of a storm are separate cases.
- ✅ Data gaps are recorded, not assumed away (manifest reasons `short_run`, `missing_steps`, `no_files`).
- ✅ HAFS-A and HAFS-B are separate models, never pooled by default.
- ✅ Truth is MRMS at 3 km, Stage IV the backup, switched by `truth_source`.
- ✅ The resolution advantage is reported, not hidden (FSS across scales).
- ✅ HAFS 0-3 h spin-up bucket included by default since 2026-12-04 (was excluded 2026-11-03); WoFS at the window start is kept (lead 0-3 h).

### Open items

- ⏳ Idalia has no complete WoFS window; it stays in the inventory as unavailable.
- ✅ Truth choice settled: MRMS, with Stage IV as backup and sensitivity check.
- ⏳ Whether `stats-regrid` earns its place after the Stage IV check (decided in H1).
- ⏳ Which WoFS members to verify and how to label them (D1b).

### Deferred

- 🔧 Probabilistic ensemble verification (mean and PMM built, item 3 above; Brier, CRPS and ROC stay in G6).
- ⏳ Storm-proximity stratification (now G3 in Phase F, To Complete).
- ⏳ Object-based verification (MODE/MTD).
- ⏳ TC-RMW storm-relative composites.
- ⏳ Track and intensity error (TC-Pairs).
- ⏳ Data-derived validity mask for inland radar gaps and coastal outages.

## Phase A — Domains and the verification grid

- ✅ A0 Delete the best-track grid machinery and HAFS-only products.
- ✅ A1 WoFS deployment inventory (`wofs_inventory.py`): deployments, grids, runs, window availability.
- ✅ A1b HAFS cycle inventory (`hafs_inventory.py`): cycles per storm and their forecast hours.
- ✅ A2 Grid builder (`verification_grid.py`): grid read from the WoFS files, `build-grid`.
- ✅ A3 Grid sanity plot: domain outline, best track for context.
- ✅ A4 Grid-spacing check: true ground spacing via `pyproj.Geod`.

## Phase B — Observations on the deployment grid

- ✅ B0 Delete AORC and the per-case regrid paths.
- ✅ B1 Cache layout: obs regrids in one folder per deployment (`<deployment>_<storm>`).
- ✅ B2 Regrid the truth product to the deployment grid (`regrid-obs`, MET).
- ✅ B3 Visual QC of the regridded obs (`plot-regrid`, `stats-regrid`).

## Phase C — Observation-validity mask

- ✅ C0 Delete the swath masks, WoFS boxes and the old grid configuration.
- ✅ C1 Validity mask (`build-mask`): US-land buffer, written as NetCDF with MET version attribute.

## Phase D — Forecast-side 3 h accumulations

- ✅ D0 Delete the old HAFS case, window and plot modules.
- ✅ D1 Accumulation convention: HAFS accumulations from APCP buckets; WoFS `rain` is a 5 min accumulation in inches.
- ✅ D1b WoFS member labeling: each member is its own run (`m00`...`m17`).
- ✅ D2 Absolute-clock windows (`accum_windows.py`): `clock_windows`, whole-minute arithmetic.
- ✅ D3 WoFS 1 h and 3 h accumulations (`regrid-wofs`): sum natively at 3 km, regrid with MET.
- ✅ D4 HAFS 3 h windows (`regrid-hafs`): a cycle counts if initialized at or before the window start (the at-start cycle is the 0-3 h spin-up bucket; `--no-spinup` leaves it out).
- ✅ D5 Obs 3 h windows (`window-obs`): hourly truth summed into the same clock windows.
- ✅ D5b Eyeball panels WoFS | HAFS | truth (`plot-eyeball`, `plot-hafs-check`) with `--members --windows --cycles --cycle-every-h --domain`.
- ✅ D6 Window manifest (`build-manifest`): every (window, run) and what is on disk.

## Phase E — Statistics

- ✅ E0 Delete remaining swath/radius references.
- ✅ E0b Mask check plots (`plot-mask-check`): kept / discarded / gap windows.
- ✅ E1 `grid_stat` configuration and one-window test (`grid-stat-test`): 11 thresholds, 5 neighborhood widths, all and wet cells.
- ✅ E2 `grid-stat` over every window and run, resumable, parallel, with a runs CSV.
- ✅ E3 `parse-stat`: one tidy CSV per line type per case, times from the MODEL tag and folder.
- ✅ E4 Pooling (`pool_stats.py`): sum counts and partial sums, then derive scores; levels case / storm / all; `--matched windows|leads|fixed`, `--pool-leads`; Beryl 20240710_d1 excluded by default.
- ✅ E4b Uncertainty (`bootstrap_stats.py`): window bootstrap intervals, paired differences, leave-one-storm-out.
- ⏳ E5 Accumulation diagnostics: Python distribution and Q-Q summaries of the 3 h fields.

## Phase F — Figures

### Completed

- ✅ Eyeball panels WoFS | HAFS | truth, with `--domain wide|wofs`.
- ✅ Validity-mask check and HAFS regrid check plots.
- ✅ Score figures (`plot_stats.py`): lead and threshold curves, RMSE, performance diagrams; `--no-bands`, `--max-thresh 75`, shared y-limits per score.
- ✅ All-available-data set of the same figures (`--sample-set all|matched|both`, `_allwindows` names).
- ✅ Samples documented: lead 6 = 12 windows in 7 domains; fixed lead curves = 11; all leads matched = 43; unmatched = 47 windows in 10 cases.
- ✅ Beryl 20240710_d1 excluded from all pooled tables (domain over Iowa, not Beryl-related).
- ✅ `plot-hafs-tracks` with the best track over the HAFS tracks and final-position circles on top (confirmed on real data).

### To Complete

- 🔧 G3 storm-location stratification: `storm-location` printout of distances to the TC and to landfall per window; stratification pending.
- 🔧 `plot-tc-location` per domain and window (a-decks via `fetch_bdecks.py --adeck`), to be checked on real data.
- ⏳ Work queue (see Next up): 0-3 h period done (included by default); swath maps 🔧; ensembles and inland vs landfalling to do.

### To Consider

- ⏳ Twelve initial findings (a November snapshot, before the 0-3 h bucket joined the default) from the pooled and bootstrap tables (ETS within noise, WoFS light-rain under-forecast, WoFS lead drift, HAFS lead decay mostly sampling, storm dependence, member spread, continuous-error gap, HFSB mid-lead edge, useful FSS scale, wet-storm dominance, thin 100-150 mm, data checks).
- ⏳ Suggested plots by finding: forest plot of paired differences, performance diagram with WoFS lead trajectory, fixed-window lead curves, FSS vs scale with the useful line, per-storm dot plot, per-member strip plot, leave-one-storm-out dumbbell, FSS-difference heatmap, coverage matrix.
- ⏳ Earlier F1-F4 (FSS vs scale and lead now built as G11): FSS vs scale per lead, ETS/CSI vs threshold per lead, lead series of bias/RMSE/FSS, spatial panels with differences (obs/WoFS/HAFS part done).

## Phase G — Later analyses

- ⏳ G1 Probability-matched mean of WoFS members (queued in the work queue, item 3).
- ⏳ G2 WoFS and lagged HAFS ensembles; deterministic part queued (item 3), probabilistic scores are G6.
- 🔧 G3 Storm-location stratification: now Phase F item 4 (`storm-class`, built; partition of the statistics to do).
- ⏳ G4 Stage IV sensitivity: repeat E on `truth_source: stage4`.
- ⏳ G5 Mixing HAFS-A and HAFS-B as an explicit experiment.
- ⏳ G10 R-CLIPER-type analytic TC rain baseline (parked 2026-12-23): second BSS reference and a deterministic baseline; needs best-track intensity per window.
- ⏳ G6 Probabilistic verification (proposed 2026-12-23; relevance 1-5 / effort S-M-L; build order G6e, G6a, G6d, G6b, G6c, G6f). Caveats: lagged HAFS is not a designed ensemble, ensemble sizes differ (use fair scores or equal size), score wet cells and break rank ties, window bootstrap for intervals.
  - ⏳ G6a Brier score, BSS, reliability and attributes diagram (5 / M); BSS reference = leave-one-storm-out climatological base rate (primary), analytic R-CLIPER-type track baseline later as a second reference.
  - 🔧 G6b Rank histograms for WoFS, pooled HAFS, HFSA, HFSB: all data, per storm (paged), per-deployment window grids, by lead band, and a full-ensemble (exactly 16 HAFS members, native bins, member list panel) figure (5 / M). Run on Orion 2026-12-28; revised same day: default cells `either` (the first `forecast` default biased the observation low), `--trace-mm` floor (0.1 mm), counts need `rank-hist` rerun; results to be re-read. Threshold ladder built 2026-12-29: `rank-hist --rain-mm T` (T in 0.1 0.5 1 2 5 10), `trim_data_ams_2027.py rank-ladder`, then the single-panel figure in the separate AMS 2027 figure project (G12).
  - ⏳ G6c CRPS, spread-skill plot, spread maps in `plot-ensembles` (4 / M).
  - ⏳ G6d ROC with bootstrap bands (3 / S, after G6a).
  - ⏳ G6e Ensemble-size fairness: fair Brier/CRPS or WoFS subsampled to HAFS size (5 / S).
  - ⏳ G6f Neighborhood probabilities (4 / M).
- 🔧 G11 Fractions Skill Score over block size (1-61 cells) and threshold (mm ladder + percentiles), computed in Python (`run.py <case> run-fss`, `fss_plots.py`): FSS grids with random-reference / useful-bar markers, skill grids, block counts, difference grids, scale curves, smallest skilful scale, lead; checked against MET NBRCNT (`--compare-met`); built 2026-12-31, Orion run in progress, uncertainty deferred (3 / M).
- ✅ G12 AMS 2027 example figures (separate figure project): threshold-ladder panel, snapshot maps (Beryl 7/8 12-15Z, WoFS m3 / HFSB 36-39 h / MRMS; scaled or linear colour bar, tracks, star at window midpoint) and looping GIFs of every 3 h window of the HFSB 7/7 00Z cycle (Beryl 7/8 d1, d2, 7/9 d1; every window any dataset has is kept); `trim_data_ams_2027.py rank-ladder|snapshot|snapshot-series`; `rank_hist.py --rain-mm T... --only full --styles full presentation`; run on Orion and checked 2026-12-31.
- ⏳ G7 Rain-rate framework, exploratory only (2-3): a 3 h mean-rate relabel is small, a real hourly rate verification repeats phases C-E at 1 h; check hourly HAFS output and ask the forecaster which thresholds matter first.
- ⏳ G8 Timing errors, to define (3 / M-L): track and landfall time from a-decks (`TC-Pairs`) first, then rain-series lag; MTD later.
- ⏳ G9 Other suggestions: rain volume and peak errors (3 / S), quantile bias curves (3 / S), MODE/MTD shape (3 / L), landfalling vs inland partition of the scores above (4 / M).
- 🔧 G12b Swath GIFs for the talk (built 2027-01-01, Orion run pending): `trim_data_ams_2027.py swath-series` + `swath_maps_gif.ipynb`; percent of WoFS / HAFS members at or above 1 in / 3 h and MRMS, one GIF per source and a three-panel GIF looping through every window (Milton 20241009 d1).
- 🔧 G12c Available-cases map for the talk (built 2027-01-01, Orion run pending): `trim_data_ams_2027.py cases-map` + `available_cases.ipynb`; WoFS domains and best tracks over CONUS, one colour per storm, no rainfall.
- 🔧 G13 Categorical results for the AMS 2027 talk (built 2027-01-01, run pending): `trim_data_ams_2027.py stats-counts` writes the contingency counts, `categorical_results.ipynb` draws ETS and frequency bias (inches per 3 h labels) vs threshold and vs lead (5, 10, 25 mm) from every available window: main WoFS vs HAFS, HAFS-A/B, bootstrap-band, and WoFS / HAFS mean and PM mean sets. Performance diagrams and fixed-scale FSS next.

## Phase H — Final cleanup

- ⏳ H1 Delete dead code and configs; re-decide `obs_regrid_stats`.
- ⏳ H2 Prune `environment.yml`, `requirements.txt` and the Orion job scripts.
- ⏳ H3 Rewrite `README.md` and make the plan match what was built.

## MET programs

- ✅ Used: `regrid_data_plane`, `grid_stat` (its NBRCNT FSS is the check on G11), `gen_vx_mask`, `plot_data_plane` for QC; pooling is done in Python, so `stat_analysis` is not needed.
- ⏳ Not used: `MODE`/`MTD`, `TC-RMW`, `TC-Pairs`/`TC-Stat`, `Grid-Diag`, `Series-Analysis`, `Point-Stat`, `Ensemble-Stat`/`gen_ens_prod` (the last two gated on ensemble work).
