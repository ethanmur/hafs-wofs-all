"""Single entry point for the HAFS/WoFS rainfall verification framework.

    python analysis/run.py <case.yaml> <command> [--res-km N]
                                               [--sources stage4 mrms]
                                               [--coast-km N]
                                               [--include-spinup | --no-spinup]

Loads a per-deployment case (deployment_case.py) and runs one command:
  build-grid    build this deployment's verification grid: the WoFS domain
                read from the WoFS files and coarsened to grid.res_km (3 km, the WoFS
                native grid, unless set; 6 km = 2 x 2 blocks),
                written to <grid_json_dir>/<case>_3km_grid.json with the MET grid
                spec, plus a sanity map in grid_plot_dir (grid outline, best
                track by ATCF status)
  build-mask    the observation-validity mask on that grid: where Stage IV /
                MRMS can be trusted (US land plus 150 km, detached land cut),
                written as a MET NetCDF to <mask_dir> with a map in
                <mask_plot_dir>; needs build-grid to have run
  build-manifest
                every 3 h window of the scored period and what is on disk for
                it: each WoFS init's status, each expected HAFS cycle's status
                (including cycles HAFS never ran), and per window whether it is
                testable, wofs_only or no_wofs. Writes two CSVs to
                <manifest_dir>; reads only directory listings and file headers
  regrid-wofs   for every complete (WoFS init, window): sum the 5-minute files
                natively, convert in -> mm, regrid with MET onto the
                verification grid (one call per file, all members), and keep
                the 1 h and 3 h accumulations in <wofs_regrid_1h_dir> and
                <wofs_regrid_3h_dir>; each is checked against the exact block
                mean. Needs build-grid and `module load met`
  regrid-hafs   for every HAFS (cycle, 3 h window) the manifest lists as
                complete for a window with a WoFS run: regrid the f-hour 3 h
                bucket (level A3) of the native parent file onto the
                verification grid with MET, one file per (cycle, window) in
                <hafs_regrid_dir>_<HFSA|HFSB>, named like the WoFS files.
                Each file is checked against an exact box average of the
                native bucket unless regrid.budget_check is false. Needs
                build-grid, `module load met` and eccodes
  window-obs    sum the regridded hourly obs into the 3 h clock windows: window
                (15Z, 18Z] is the 16Z, 17Z, 18Z files (stamped at the end of
                the hour). One file per window and product in
                <mrms_regrid_3h_dir> / <stage4_regrid_3h_dir>; a window with
                an hour missing is missing, not rescaled. Needs regrid-obs
  plot-eyeball  WoFS | HAFS | truth 3 h panels on the same grid and colour
                scale, for a few windows, HAFS cycles and WoFS members (the
                case's `eyeball:` block), into <eyeball_plot_dir>. Needs
                regrid-wofs, regrid-hafs and window-obs
  plot-hafs-check
                HAFS native 3 h bucket next to its regridded field for the
                same few windows and cycles, into <hafs_check_plot_dir>, to
                catch a regrid that went wrong. Needs regrid-hafs
  plot-mask-check
                the validity mask against the truth 3 h windows: which cells
                the mask keeps, discards or leaves with no truth, per window
                and over all of them, plus a check that MET's gen_vx_mask
                reads the mask file. Figures beside the mask map. Needs
                build-mask and window-obs
  grid-stat-test
                E1 test: write the grid_stat configuration and score one
                window (the wettest, or grid_stat.test_end): one WoFS member and
                the shortest-lead cycle of each HAFS configuration against the
                truth on the validity mask, into <grid_stat_dir>; prints the
                row counts and scores to check by hand. Needs build-mask,
                regrid-wofs, regrid-hafs, window-obs and `module load met`
  grid-stat     E2: score every window of the scored period with every run
                (all members of every WoFS init, every HAFS cycle) against the
                truth on the validity mask, into <grid_stat_dir>/<window end>/.
                Resumable: a run with a current .stat file is skipped; runs
                GRID_STAT_WORKERS (else SLURM_CPUS_PER_TASK) calls at once and
                lists every run in grid_stat_runs_<case>.csv. WoFS-vs-HAFS
                comparison is a later join of these results. Needs build-mask,
                regrid-wofs, regrid-hafs, window-obs and `module load met`
  parse-stat    E3: read every .stat file of the case and write one tidy CSV
                per line type (ctc cts cnt sl1l2 nbrctc nbrcnt) into
                data/grid-stat/csvs/, with model, member, init and valid time
                taken from the MODEL tag and window folder. Exits non-zero
                listing missing runs, wrong row counts or duplicate keys.
                Plain Python; runs on a login node after grid-stat
  storm-location G3 step 1: for each 3 h window, print the distance from the
                center of the WoFS domain to the nearest-in-time NHC best-track
                fix (within 3 h, else "time out of bounds"), and the distance
                to the storm's final mainland landfall (found from the track).
                Print only, no files; needs build-grid and, the first time on a
                host, internet for cartopy's Natural Earth land polygons
  plot-hafs-tracks
                per 3 h window: the NHC best track beneath the HAFS forecast
                tracks (HFSA/HFSB a-deck) of every cycle in the window's sample,
                each from its initialization to the window end. Needs the
                storm's a-deck: fetch_bdecks.py --adeck
  build-ensembles
                the ensemble mean and probability-matched mean of each WoFS init
                (18 members) and of the lagged HAFS cycles of each window (HFSA,
                HFSB, both), written like member files under
                data/ensemble-regrid/ for grid-stat; run after regrid-wofs and
                regrid-hafs, before grid-stat
  storm-class   per case and 3 h window: the best-track storm center classed as
                open ocean / coastal / inland (--land-km, default 25 inland, and
                --sea-km, default 75 offshore, of the coast), pre / post US
                landfall (Cuba and other non-US land never count), and region (west,
                gulf, east, other), with the HAFS cycle centers' distance from it;
                writes data/storm-class/storm_class_<case>.csv (overrides.csv
                there corrects by hand); counts over all cases:
                storm_class.py --csv-dir data/storm-class
  plot-storm-class
                figures to check the table: the track colored by class and a map
                per window with the best-track and HAFS centers
  rank-hist     per case: the rank of the truth among the WoFS and HAFS members in
                every window, counted to data/rank-hist/ (--trace-mm V sets the trace-rain
                floor, default 0.1 mm; 0 = none, files end _notrace; --rain-mm T sets the
                floor and the wet threshold to T, files end _rain<T>); draw the
                histograms with rank_hist.py --csv-dir ... --fig-dir ...
  run-fss       per case: the Fractions Skill Score, computed in Python for every
                window, run, threshold (the grid-stat mm ladder and percentiles) and
                block size (--fss-cells 1 3 5 ... a x a cells; --fss-pct 75 90 ...);
                writes the sums to data/grid-stat-fss/ (fss.py); --compare-met
                recomputes a few runs of the grid-stat NBRCNT table instead and
                prints the differences. Draw the figures with
                fss_plots.py --csv-dir ... --fig-dir ...
  plot-ensembles
                per 3 h window and kind (mean, PM mean): WoFS | HAFS A+B | HFSA |
                HFSB | MRMS | Stage IV maps in mm, blank where not available
  plot-swaths   per 3 h window: WoFS (left, blue) and HAFS (right, vermillion)
                maps of the percentage of members at or above --thresh-mm
                (default 25 mm per 3 h) at each cell; member counts in the title
  plot-tc-location
                per 3 h window: best track, WoFS domain, nearest fix and final
                landfall with the distances from the domain center (the
                storm-location table made visual)
  download-obs  fetch/cache MRMS only -- no regridding or plotting; run this
                on a login node. Stage IV hourly data is NOT fetched here (see
                analysis/stage4_hourly.py); place it in the cache yourself
  regrid-obs    regrid every cached obs hour in the scored period onto the
                deployment grid with MET regrid_data_plane, cached as NetCDF,
                plus a per-hour conservation check CSV; needs build-grid to
                have run and `module load met`. Regrids the truth product, or
                both products if regrid.sources lists them
  plot-regrid   hourly maps of the regrid-obs output: native vs regridded for
                each product and, with both regridded, the products side by
                side and the anomaly against the truth product. Reads the
                caches only
  stats-regrid  distributions and cell-by-cell 1:1 comparison of the two
                regridded products, per hour and over the whole period, plus
                stats CSVs (needs both products regridded); adds a variant
                restricted to the validity mask when build-mask has run

Obs products come from the case's regrid.sources (stage4 and mrms in the
generated cases); --sources picks them for one run, e.g. `regrid-obs --sources
mrms` regrids MRMS alone, without needing the raw Stage IV files.

Resolution is 3 km unless a case sets grid.res_km or the run passes --res-km.
Every resolution, the default included, labels its output names (_3km, _6km),
so no file leaves its resolution in doubt. Names written by older runs at 6 km
without a label are not read; rename or regenerate them.

The mask buffer is 150 km unless a case sets masks.coast_buffer_km or the run
passes --coast-km N (e.g. 50 for the sensitivity test); another buffer adds
`_coast<N>km` to the mask file and its figures. build-mask, plot-mask-check and
every command that reads the mask take the flag, so pass it to each.

plot-eyeball and plot-hafs-check take one-run overrides of the case's
`eyeball:` block: --members 0 3 6 9, --windows N, --cycles N (spread evenly),
--cycle-every-h N (cycles initialized at multiples of N hours; overrides
--cycles) and --domain wide|wofs. `wide` (default) frames the deployment with a
margin; `wofs` zooms to the deployment grid alone and adds `_wofsdomain` to the
figure names, so the two sets never overwrite each other.

Phase D is complete with the eyeball plots (D5b); see docs/analysis_plan.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

COMMANDS = ("build-grid", "build-mask", "build-manifest", "regrid-wofs",
            "regrid-hafs", "window-obs", "plot-eyeball",
            "plot-hafs-check", "plot-mask-check", "grid-stat-test", "grid-stat",
            "parse-stat", "storm-location", "plot-hafs-tracks",
            "plot-tc-location", "plot-swaths", "build-ensembles", "rank-hist",
            "storm-class", "plot-storm-class", "run-fss",
            "plot-ensembles", "download-obs", "regrid-obs", "plot-regrid",
            "stats-regrid")


def parse_args(argv):
    """(yaml_path, command, res_km, sources, coast_km) from argv. The command
    is required; --res-km N overrides the case's grid.res_km, --sources
    stage4 mrms its regrid.sources and --coast-km N its masks.coast_buffer_km
    (None keeps the case's)."""
    argv = list(argv)
    res_km = sources = coast_km = None
    if "--sources" in argv:
        i = argv.index("--sources")
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--") \
                and argv[j] in ("stage4", "mrms"):
            j += 1
        sources = tuple(argv[i + 1:j])
        if not sources:
            print("--sources needs stage4 and/or mrms, e.g. --sources mrms")
            raise SystemExit(2)
        del argv[i:j]
    if "--coast-km" in argv:
        i = argv.index("--coast-km")
        try:
            coast_km = float(argv[i + 1])
            if coast_km < 0:
                raise ValueError
        except (IndexError, ValueError):
            print("--coast-km needs a non-negative number, e.g. --coast-km 50")
            raise SystemExit(2)
        del argv[i:i + 2]
    if "--res-km" in argv:
        i = argv.index("--res-km")
        try:
            res_km = float(argv[i + 1])
        except (IndexError, ValueError):
            print("--res-km needs a number, e.g. --res-km 3")
            raise SystemExit(2)
        del argv[i:i + 2]
    if len(argv) < 2:
        print("usage: run.py <case.yaml> <command> [--res-km N] "
              "[--sources stage4 mrms] [--coast-km N]\n"
              f"commands: {' | '.join(COMMANDS)}")
        raise SystemExit(2)
    yaml_path, command = argv[0], argv[1]
    if command not in COMMANDS:
        print(f"unknown command '{command}'; choose from {COMMANDS}")
        raise SystemExit(2)
    return yaml_path, command, res_km, sources, coast_km


PLOT_FLAGS = ("--members", "--windows", "--cycles", "--cycle-every-h",
              "--domain")


def split_plot_options(argv):
    """(argv without the plot flags, {EyeballSettings field: value}).
    --members 0 3 6 9, --windows N, --cycles N, --cycle-every-h N and
    --domain wide|wofs override the case's `eyeball:` block for one run of
    plot-eyeball or plot-hafs-check; --spinup-only draws only the HAFS 0-3 h
    cycles."""
    argv, found, i = list(argv), {}, 0
    if "--spinup-only" in argv:
        argv.remove("--spinup-only")
        found["spinup_only"] = True
    while i < len(argv):
        flag = argv[i]
        if flag not in PLOT_FLAGS:
            i += 1
            continue
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--") \
                and (flag == "--members" or j == i + 1):
            j += 1
        values = argv[i + 1:j]
        del argv[i:j]
        try:
            if flag == "--members":
                found["members"] = tuple(int(v) for v in values)
                if not found["members"] or min(found["members"]) < 0:
                    raise ValueError
            elif flag == "--domain":
                if values not in (["wide"], ["wofs"]):
                    raise ValueError
                found["domain"] = values[0]
            else:
                if len(values) != 1 or int(values[0]) < 1:
                    raise ValueError
                found[flag[2:].replace("-", "_")] = int(values[0])
        except ValueError:
            print(f"{flag} needs "
                  + {"--members": "member numbers, e.g. --members 0 3 6 9",
                     "--domain": "wide or wofs, e.g. --domain wofs"}.get(
                         flag, "a whole number >= 1, e.g. " + flag + " 5"))
            raise SystemExit(2)
    return argv, found


swath_options = {}        # set by main: {"thresh_mm": ...} for plot-swaths
rank_options = {}         # set by main: {"trace_mm": ...} for rank-hist
class_options = {}        # set by main: {"land_km", "sea_km"} for storm-class
fss_options = {}          # set by main: {"cells", "pcts", "compare_met"} for run-fss


def dispatch(case, command):
    """Run one command for a loaded DeploymentCase."""
    if command == "build-grid":
        from verification_grid import build_grid_case
        return build_grid_case(case)
    if command == "build-mask":
        from masks import build_mask_case
        return build_mask_case(case)
    if command == "build-manifest":
        from window_manifest import build_manifest_case
        return build_manifest_case(case)
    if command == "regrid-wofs":
        from wofs_windows import regrid_wofs_case
        return regrid_wofs_case(case)
    if command == "regrid-hafs":
        from hafs_windows import regrid_hafs_case
        return regrid_hafs_case(case)
    if command == "window-obs":
        from obs_windows import window_obs_case
        return window_obs_case(case)
    if command == "plot-eyeball":
        from eyeball_plots import plot_eyeball
        return plot_eyeball(case)
    if command == "plot-hafs-check":
        from eyeball_plots import plot_hafs_check
        return plot_hafs_check(case)
    if command == "plot-mask-check":
        from mask_check import plot_mask_check
        return plot_mask_check(case)
    if command == "grid-stat-test":
        from grid_stat_windows import grid_stat_test_case
        return grid_stat_test_case(case)
    if command == "grid-stat":
        from grid_stat_windows import grid_stat_case
        return grid_stat_case(case)
    if command == "parse-stat":
        from stat_tables import parse_stat_case
        return parse_stat_case(case)
    if command == "storm-location":
        from storm_location import storm_location_case
        return storm_location_case(case)
    if command == "plot-hafs-tracks":
        from track_plots import plot_hafs_tracks
        return plot_hafs_tracks(case)
    if command == "build-ensembles":
        from ensemble_fields import build_ensembles_case
        return build_ensembles_case(case)
    if command == "storm-class":
        from storm_class import classify_case
        return classify_case(case, **class_options)
    if command == "plot-storm-class":
        from storm_class_plots import plot_storm_class
        return plot_storm_class(case)
    if command == "run-fss":
        from fss import fss_case
        return fss_case(case, **fss_options)
    if command == "rank-hist":
        from rank_hist import rank_hist_case
        return rank_hist_case(case, **rank_options)
    if command == "plot-ensembles":
        from ensemble_plots import plot_ensembles
        return plot_ensembles(case)
    if command == "plot-swaths":
        from swath_plots import plot_swaths
        return plot_swaths(case, **swath_options)
    if command == "plot-tc-location":
        from track_plots import plot_tc_location
        return plot_tc_location(case)
    if command == "download-obs":
        import obs_cases
        return obs_cases.download_obs(case)
    if command == "regrid-obs":
        import obs_cases
        return obs_cases.regrid_obs(case)
    if command == "plot-regrid":
        from obs_regrid_plots import plot_regrid
        return plot_regrid(case)
    from obs_regrid_stats import stats_regrid
    return stats_regrid(case)


def main(argv):
    if "--thresh-mm" in argv:             # plot-swaths threshold
        i = argv.index("--thresh-mm")
        try:
            swath_options["thresh_mm"] = float(argv[i + 1])
            if swath_options["thresh_mm"] <= 0:
                raise ValueError
        except (IndexError, ValueError):
            print("--thresh-mm needs a positive number, e.g. --thresh-mm 25")
            raise SystemExit(2)
        argv = argv[:i] + argv[i + 2:]
    for flag, key in (("--land-km", "land_km"), ("--sea-km", "sea_km")):
        if flag in argv:                  # storm-class coastal band widths
            i = argv.index(flag)
            try:
                class_options[key] = float(argv[i + 1])
                if class_options[key] <= 0:
                    raise ValueError
            except (IndexError, ValueError):
                print(f"{flag} needs a positive number, e.g. {flag} 25")
                raise SystemExit(2)
            argv = argv[:i] + argv[i + 2:]
    if "--trace-mm" in argv:              # rank-hist trace-rain floor
        i = argv.index("--trace-mm")
        try:
            rank_options["trace_mm"] = float(argv[i + 1])
            if rank_options["trace_mm"] < 0:
                raise ValueError
        except (IndexError, ValueError):
            print("--trace-mm needs a number >= 0, e.g. --trace-mm 0.1 "
                  "(0 = no floor)")
            raise SystemExit(2)
        argv = argv[:i] + argv[i + 2:]
    if "--rain-mm" in argv:               # rank-hist: one threshold for "rain"
        i = argv.index("--rain-mm")
        try:
            rank_options["rain_mm"] = float(argv[i + 1])
            if rank_options["rain_mm"] <= 0:
                raise ValueError
        except (IndexError, ValueError):
            print("--rain-mm needs a positive number, e.g. --rain-mm 1")
            raise SystemExit(2)
        argv = argv[:i] + argv[i + 2:]
    for flag, key, kind in (("--fss-cells", "cells", int),
                            ("--fss-pct", "pcts", float)):
        if flag in argv:                  # run-fss: block sizes, percentiles
            i = argv.index(flag)
            j = i + 1
            while j < len(argv) and not argv[j].startswith("--"):
                j += 1
            try:
                fss_options[key] = tuple(kind(v) for v in argv[i + 1:j])
                if not fss_options[key] or min(fss_options[key]) <= 0:
                    raise ValueError
            except ValueError:
                print(f"{flag} needs positive numbers, e.g. {flag} "
                      + ("1 3 5 11" if key == "cells" else "90 99"))
                raise SystemExit(2)
            argv = argv[:i] + argv[j:]
    if "--compare-met" in argv:           # run-fss: check against grid-stat NBRCNT
        argv = [a for a in argv if a != "--compare-met"]
        fss_options["compare_met"] = True
    include_spinup = None
    if "--include-spinup" in argv:        # regrid and score the 0-3 h HAFS cycle
        argv = [a for a in argv if a != "--include-spinup"]
        include_spinup = True
    if "--no-spinup" in argv:             # strictly before the window start
        argv = [a for a in argv if a != "--no-spinup"]
        include_spinup = False
    argv, plot = split_plot_options(argv)
    yaml_path, command, res_km, sources, coast_km = parse_args(argv)
    if plot and command not in ("plot-eyeball", "plot-hafs-check",
                                "plot-swaths", "plot-ensembles"):
        print(f"{', '.join('--' + k.replace('_', '-') for k in plot)} "
              "only apply to plot-eyeball, plot-hafs-check, plot-swaths and "
              "plot-ensembles")
        raise SystemExit(2)
    import dataclasses
    import deployment_case
    import run_log
    case = deployment_case.from_yaml(yaml_path, res_km=res_km, sources=sources,
                                     coast_km=coast_km,
                                     include_spinup=include_spinup)
    if plot:
        case = dataclasses.replace(
            case, eyeball=dataclasses.replace(case.eyeball, **plot))
    with run_log.tee(case, command):
        dispatch(case, command)


if __name__ == "__main__":
    main(sys.argv[1:])
