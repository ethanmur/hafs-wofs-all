"""Trim project data down to the small files the AMS 2027 example figures need.

    python analysis/trim_data_ams_2027.py rank-ladder \\
        --csv-dir $ROOT/data/rank-hist [--out-dir /home/emurray/ams-2027/example-data]

The figure code lives in its own project (Hurricane-Rainfall-Figures-AMS-2027) and
reads only what this script writes to its example-data folder, so it never touches
the big project data. One operation per figure family; add new ones to OPERATIONS.

rank-ladder   the rain-threshold ladder of the rank histograms. Needs the counts
              made with `run.py <case> rank-hist --rain-mm T` for each T of the
              ladder (default 0.1 0.5 1 2 5 10 mm per 3 h). Writes
              rank_ladder_<res>.csv, one row per storm, threshold, ensemble,
              member count and rank:
                  storm, rain_mm, source, n_members, rank, count
              (the `either` cells only; counts add, so any pooling is a sum).
snapshot      one 3 h window of one WoFS member, one HAFS cycle and the truth on
              the case grid, for the side-by-side map figures:
                  python analysis/trim_data_ams_2027.py snapshot \\
                      --case storms/2024_02l_beryl_20240708_d1.yaml \\
                      --window-end "2024-07-08 15" --wofs-member 3 \\
                      --hafs-config HFSB --hafs-init 2024070700
              Writes snapshot_<case>_<YYYYMMDDHH>.nc (variables wofs, hafs, truth in
              mm per 3 h, lat, lon; attributes name the sources; best_* and hafs_track_*
              hold the NHC best track and the HAFS cycle's a-deck track, as hours
              from the window end, lat and lon) to example-data.
snapshot-series
              the same fields for EVERY 3 h window of one HAFS cycle (the frames of
              an animation), one file per case:
                  python analysis/trim_data_ams_2027.py snapshot-series \
                      --case storms/2024_02l_beryl_20240708_d1.yaml \
                              storms/2024_02l_beryl_20240708_d2.yaml \
                              storms/2024_02l_beryl_20240709_d1.yaml \
                      --wofs-member 3 --hafs-config HFSB --hafs-init 2024070700
              Writes series_<case>_<HFSx>_<YYYYMMDDHH>.nc: wofs, hafs, truth as
              (time, y, x) in mm per 3 h, `end_hours` (window end, hours after the HAFS
              init), lead_h, and best_* / hafs_track_* with hours after the HAFS init.
              Every window any of the three has is kept (HAFS cycle, WoFS run(s) or
              truth file); a field with no file for a window is NaN there.
swath-series  the ensemble-swath maps (WoFS and HAFS percent of members at or above a
              threshold, and the truth) for every 3 h window of one case, for the
              swath GIFs:
                  python analysis/trim_data_ams_2027.py swath-series \
                      --case storms/2024_14l_milton_20241009_d1.yaml [--thresh-mm 25.4]
              Writes swath_<case>_ge<thr>mm.nc: wofs_pct, hafs_pct (time, y, x,
              percent), truth (mm per 3 h), the window ends, the member counts
              per window (n_wofs, n_hafs) and the NHC best track as hours after
              the first window end. The windows and members are those of
              `plot-swaths` (latest WoFS init, every HAFS cycle of the window,
              windows with WoFS, HAFS and truth). The default threshold is 1 inch.
cases-map     the WoFS domains and storm tracks for the "available cases" map:
                  python analysis/trim_data_ams_2027.py cases-map \
                      --case storms/202[234]_*.yaml
              Copies each case's grid spec (<case>_3km_grid.json, the domain's
              Lambert projection and lower-left corner) and its NHC best track
              (b<id>.dat, once per storm) into example-data. Cases without WoFS
              and the excluded Beryl 20240710 d1 are skipped (--include-excluded
              keeps it). No rainfall data.
natural-earth downloads the Natural Earth map features the example notebooks draw
              (ocean, land, coast, country borders, US states; 50 m) into cartopy's
              cache (~/.local/share/cartopy) and copies them to
              example-data/natural-earth, which the notebooks read first (so they
              also work offline, or after example-data is copied to a laptop). Run
              it on a login node: compute nodes
              have no internet, and a notebook that needs a missing feature tries
              to download it there. cases-map, snapshot, snapshot-series and
              swath-series run it for you at the end (skipped quietly if the
              download fails, e.g. offline).
stats-counts  the categorical results: every contingency-table count of every
              source, window, lead and threshold, so the notebook can pool any way
              it likes (WoFS, HAFS A+B, HFSA, HFSB, ensemble mean / PM mean; all
              windows, all leads) and bootstrap over windows:
                  python analysis/trim_data_ams_2027.py stats-counts \
                      --csv-dir $ROOT/data/grid-stat/csvs
              Reads the per-case stat_ctc_<case>_<res>.csv that `parse-stat`
              wrote (Beryl 20240710_d1 excluded, the HAFS 0-3 h bucket included,
              as in pool_stats) and writes ctc_counts_<res>.csv to example-data:
                  case, valid_end, source, lead_h, thresh_mm,
                  fy_oy, fy_on, fn_oy, fn_on
              summed over the members and cycles of each (window, source, lead).
              No forecast or obs field is needed, so no MET or cartopy.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rank_hist as rh

DEFAULT_OUT = Path("/home/emurray/ams-2027/example-data")
LADDER_MM = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
LADDER_COLUMNS = ["storm", "rain_mm", "source", "n_members", "rank", "count"]


def rank_ladder(csv_dir, out_dir, thresholds=LADDER_MM, res="3km",
                first_bucket="include", cells="either", log=print):
    """Write rank_ladder_<res>.csv; returns its path."""
    spin = "_withspinup" if first_bucket == "include" else ""
    parts, missing = [], []
    for t in thresholds:
        paths = sorted(Path(csv_dir).glob(
            f"rank_counts_*_{res}{rh.trace_tag(0, t)}{spin}.csv"))
        if not paths:
            missing.append(t)
            continue
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        df = df[df["cells"] == cells]
        grp = (df.groupby(["storm", "source", "n_members", "rank"],
                          as_index=False)["count"].sum())
        grp.insert(1, "rain_mm", float(t))
        parts.append(grp)
        log(f"  {t:g} mm: {len(paths)} case files, {df['storm'].nunique()} "
            f"storms, {int(df['count'].sum()):,} cells")
    if not parts:
        raise SystemExit(
            f"trim_data_ams_2027: no rank_counts_*_{res}_rain<T>{spin}.csv in "
            f"{csv_dir}; run `run.py <case> rank-hist --rain-mm T` for each of "
            f"{', '.join(f'{t:g}' for t in thresholds)}")
    if missing:
        log("  missing thresholds (skipped): "
            + ", ".join(f"{t:g}" for t in missing))
    out = pd.concat(parts, ignore_index=True)[LADDER_COLUMNS]
    path = Path(out_dir) / f"rank_ladder_{res}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log(f"Wrote {path} ({len(out)} rows, "
        f"{path.stat().st_size / 1024:.0f} kB)")
    return path


def swath_series(case_yamls, out_dir, thresh_mm=25.4, res_km=3, log=print):
    """Write swath_<case>_ge<thr>mm.nc for each case; returns the paths."""
    import netCDF4
    import numpy as np
    import accum_windows as aw
    import best_track as bt
    import deployment_case
    import met_regrid
    import swath_plots as sp
    import wofs_windows as ww
    from eyeball_plots import runs_for
    out = []
    for case_yaml in case_yamls:
        case = deployment_case.from_yaml(case_yaml, res_km=res_km)
        truth_source = case.plot_truth
        wins = []
        for w in aw.clock_windows(case.valid_start, case.valid_end):
            wofs = runs_for(case.wofs_regrid_3h_dir, w.end, "wofs", case.res_label)
            hafs = sp.hafs_members(case, w)
            if wofs and hafs and Path(
                    case.obs_window_path(truth_source, w.end)).exists():
                wins.append((w, wofs[-1], hafs))
        if not wins:
            log(f"{case.case_slug}: no window with WoFS, HAFS and truth; skipped")
            continue
        ref = wins[0][0].end
        lat, lon = met_regrid.read_regridded(wins[0][2][0][2])[:2]
        stacks = {"wofs_pct": [], "hafs_pct": [], "truth": []}
        n_wofs, n_hafs, ends = [], [], []
        for w, (_, w_path), hafs in wins:
            members = ww.read_window(w_path)
            fields = np.stack([met_regrid.read_regridded(p)[2] for _, _, p in hafs])
            stacks["wofs_pct"].append(sp.exceedance_percent(members, thresh_mm))
            stacks["hafs_pct"].append(sp.exceedance_percent(fields, thresh_mm))
            stacks["truth"].append(met_regrid.read_regridded(
                case.obs_window_path(truth_source, w.end))[2])
            n_wofs.append(members.shape[0])
            n_hafs.append(len(hafs))
            ends.append((w.end - ref).total_seconds() / 3600)
        path = Path(out_dir) / f"swath_{case.case_slug}_ge{thresh_mm:g}mm.nc"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", len(wins))
            nc.createDimension("y", lat.shape[0])
            nc.createDimension("x", lat.shape[1])
            for name, arr in (("lat", lat), ("lon", lon)):
                v = nc.createVariable(name, "f4", ("y", "x"), zlib=True)
                v[:] = arr
                v.units = "degrees"
            for name, stack in stacks.items():
                v = nc.createVariable(name, "f4", ("time", "y", "x"), zlib=True,
                                      fill_value=np.float32(-9999.0))
                v[:] = np.ma.masked_invalid(np.stack(stack).astype("f4"))
                v.units = "percent of members" if name.endswith("pct") else "mm"
            for name, vals in (("end_hours", ends), ("n_wofs", n_wofs),
                               ("n_hafs", n_hafs)):
                v = nc.createVariable(name, "f8", ("time",))
                v[:] = vals
            nc["end_hours"].units = "hours after the first window end"
            nc.storm, nc.deployment, nc.case = (case.storm_name, case.deployment,
                                                case.case_slug)
            nc.ref_end = f"{ref:%Y-%m-%d %H}Z"
            nc.thresh_mm = float(thresh_mm)
            nc.truth = case.truth_source.upper()
            best = getattr(case, "best_track", None)
            if best and Path(best).exists():
                rows = bt.parse_bdeck_full(best)
                nc.createDimension("best_n", len(rows))
                for suffix, vals in (
                        ("hours", [(r["t"] - ref).total_seconds() / 3600
                                   for r in rows]),
                        ("lat", [r["lat"] for r in rows]),
                        ("lon", [r["lon"] for r in rows])):
                    v = nc.createVariable(f"best_{suffix}", "f8", ("best_n",))
                    v[:] = vals
            else:
                log("  no best-track file: the MRMS map will have no track")
        log(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB): {len(wins)} "
            f"windows, {ref:%m-%d %HZ} to {wins[-1][0].end:%m-%d %HZ}, WoFS "
            f"{min(n_wofs)}-{max(n_wofs)} members, HAFS {min(n_hafs)}-"
            f"{max(n_hafs)} members")
        out.append(path)
    return out


NATURAL_EARTH = (("physical", "ocean"), ("physical", "land"),
                 ("physical", "coastline"),
                 ("cultural", "admin_0_boundary_lines_land"),
                 ("cultural", "admin_1_states_provinces_lakes"))


def natural_earth(out_dir=None, log=print, scale="50m"):
    """Cache the map features of NATURAL_EARTH, and copy them into
    <out_dir>/natural-earth (where the notebooks look first, so they never
    download); returns how many are ready."""
    import shutil
    try:
        from cartopy.io import shapereader
    except ImportError:
        log("natural-earth: cartopy is not installed; nothing to cache")
        return 0
    ready = 0
    for category, name in NATURAL_EARTH:
        try:
            shp = Path(shapereader.natural_earth(
                resolution=scale, category=category, name=name))
            ready += 1
            if out_dir:
                dest = (Path(out_dir) / "natural-earth" / "shapefiles"
                        / "natural_earth" / category)
                dest.mkdir(parents=True, exist_ok=True)
                for part in shp.parent.glob(shp.stem + ".*"):
                    shutil.copy2(part, dest / part.name)
        except Exception as err:          # offline, or a blocked download
            log(f"natural-earth: could not get {scale} {name}: {err}")
    log(f"natural-earth: {ready} of {len(NATURAL_EARTH)} map features cached "
        f"({scale})" + (f" and copied to {Path(out_dir) / 'natural-earth'}"
                        if out_dir and ready else ""))
    return ready


def cases_map(case_yamls, out_dir, res_km=3, include_excluded=False, log=print):
    """Copy the grid JSON and best track of each case into `out_dir`; returns the
    list of grid files."""
    import shutil
    import deployment_case
    import pool_stats as ps
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = set() if include_excluded else set(ps.EXCLUDED_CASES)
    grids, tracks = [], set()
    for y in case_yamls:
        case = deployment_case.from_yaml(y, res_km=res_km)
        if case.case_slug in skip:
            log(f"  {case.case_slug}: excluded case, skipped")
            continue
        if not case.wofs_available:
            log(f"  {case.case_slug}: no WoFS domain, skipped")
            continue
        gj = Path(case.grid_json_path)
        if not gj.exists():
            log(f"  {case.case_slug}: no grid file {gj}, skipped (run build-grid)")
            continue
        shutil.copy2(gj, out_dir / gj.name)
        grids.append(out_dir / gj.name)
        bt_path = Path(case.best_track)
        if bt_path not in tracks:
            if bt_path.exists():
                shutil.copy2(bt_path, out_dir / bt_path.name)
                tracks.add(bt_path)
            else:
                log(f"  no best-track file {bt_path}")
    log(f"Wrote {len(grids)} grid files and {len(tracks)} best tracks to {out_dir}")
    return grids


COUNT_COLUMNS = ["fy_oy", "fy_on", "fn_oy", "fn_on"]
COUNT_KEYS = ["case", "valid_end", "source", "lead_h", "thresh_mm"]


def stats_counts(csv_dir, out_dir, res="3km", first_bucket="include",
                 truth="mrms", log=print):
    """Write ctc_counts_<res>.csv; returns its path."""
    import pool_stats as ps
    df = ps.load(csv_dir, "ctc", f"_{res}", first_bucket=first_bucket)
    if df is None:
        raise SystemExit(f"trim_data_ams_2027: no stat_ctc_<case>_{res}.csv in "
                         f"{csv_dir}; run `run.py <case> parse-stat` first")
    if truth:
        df = df[df["truth"] == truth]
    if df.empty:
        raise SystemExit(f"trim_data_ams_2027: no rows with truth {truth!r}")
    out = (df.groupby(COUNT_KEYS, as_index=False)[COUNT_COLUMNS].sum())
    path = Path(out_dir) / f"ctc_counts_{res}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log(f"Wrote {path} ({len(out):,} rows, {path.stat().st_size / 1e6:.1f} MB): "
        f"{out['case'].nunique()} cases, "
        f"{out.groupby(['case', 'valid_end']).ngroups} windows, sources "
        f"{', '.join(sorted(out['source'].unique()))}")
    return path


def _pick(runs, init, what):
    """The path of the run initialized at `init` (text, or None for the latest)."""
    if not runs:
        raise SystemExit(f"snapshot: no {what} file for that window")
    if init is None:
        return runs[-1]
    for t, path in runs:
        if t.strftime("%Y%m%d%H%M" if len(init) == 12 else "%Y%m%d%H") == init:
            return t, path
    raise SystemExit(f"snapshot: no {what} run initialized {init}; available: "
                     + ", ".join(f"{t:%Y%m%d%H%M}" for t, _ in runs))


def _tracks(case, hafs_config, hafs_init, end, log):
    """{name: (hours relative to `end`, lat, lon)} for the NHC best track and the
    a-deck track of the HAFS cycle; a track is left out when its file or cycle is
    missing."""
    out = {}
    best = getattr(case, "best_track", None)
    if best and Path(best).exists():
        import best_track as bt
        rows = bt.parse_bdeck_full(best)
        out["best"] = ([(r["t"] - end).total_seconds() / 3600 for r in rows],
                       [r["lat"] for r in rows], [r["lon"] for r in rows])
    else:
        log("  no best-track file: the MRMS map will have no track")
    try:
        import adeck
        from track_plots import adeck_path
        path = adeck_path(case)
        fixes = (adeck.parse_adeck(path).get((hafs_config.upper(), hafs_init))
                 if path.exists() else None)
    except (AttributeError, TypeError):
        fixes = None
    if fixes:
        out["hafs_track"] = ([(t - end).total_seconds() / 3600
                              for t, _, _, _ in fixes],
                             [la for _, la, _, _ in fixes],
                             [lo for _, _, lo, _ in fixes])
    else:
        log("  no a-deck track for that HAFS cycle: the HAFS map will have none")
    return out


def _copy_track_files(case, out_dir, log):
    """Copy the storm's b-deck (best track) and a-deck (HAFS tracks) into the
    example-data folder when they exist under the main data folder."""
    import shutil
    from track_plots import adeck_path
    for src in (Path(case.best_track), adeck_path(case)):
        if src.exists():
            shutil.copy2(src, out_dir / src.name)
            log(f"  copied {src.name} ({src.stat().st_size / 1024:.0f} kB)")
        else:
            log(f"  not found, not copied: {src}")


def snapshot(case_yaml, window_end, out_dir, wofs_member=3, wofs_init=None,
             hafs_config="HFSB", hafs_init=None, res_km=3, log=print):
    """Write snapshot_<case>_<end>.nc; returns its path."""
    import netCDF4
    import numpy as np
    import deployment_case
    import met_regrid
    import wofs_windows as ww
    from eyeball_plots import runs_for
    case = deployment_case.from_yaml(case_yaml, res_km=res_km)
    end = pd.Timestamp(window_end).to_pydatetime()
    t_w, p_w = _pick(runs_for(case.wofs_regrid_3h_dir, end, "wofs",
                              case.res_label), wofs_init, "WoFS")
    members = ww.read_window(p_w)
    if not 0 <= wofs_member < members.shape[0]:
        raise SystemExit(f"snapshot: WoFS member {wofs_member} not in "
                         f"0..{members.shape[0] - 1}")
    t_h, p_h = _pick(runs_for(case.hafs_regrid_dir_for(hafs_config), end,
                              hafs_config.lower(), case.res_label), hafs_init,
                     hafs_config)
    obs_path = case.obs_window_path(case.truth_source, end)
    if not Path(obs_path).exists():
        raise SystemExit(f"snapshot: no {case.truth_source} file {obs_path}")
    lat, lon, truth = met_regrid.read_regridded(obs_path)
    hafs = met_regrid.read_regridded(p_h)[2]
    wofs = members[wofs_member]
    if not (wofs.shape == hafs.shape == truth.shape):
        raise SystemExit("snapshot: the three fields are on different grids")
    path = Path(out_dir) / f"snapshot_{case.case_slug}_{end:%Y%m%d%H}.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.unlink(missing_ok=True)       # a read-only old copy cannot be opened "w"
    except PermissionError:
        raise SystemExit(f"snapshot: cannot replace {path} (the folder is not "
                         "writable for you); check `ls -ld` on it")
    lead = (end - t_h).total_seconds() / 3600
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("y", lat.shape[0])
        nc.createDimension("x", lat.shape[1])
        for name, arr in (("lat", lat), ("lon", lon), ("wofs", wofs),
                          ("hafs", hafs), ("truth", truth)):
            v = nc.createVariable(name, "f4", ("y", "x"), zlib=True,
                                  fill_value=np.float32(-9999.0))
            v[:] = np.ma.masked_invalid(arr.astype("f4"))
            v.units = "degrees" if name in ("lat", "lon") else "mm"
        nc.storm, nc.deployment = case.storm_name, case.deployment
        nc.case = case.case_slug
        nc.window_start = f"{end - pd.Timedelta(hours=3):%Y-%m-%d %H}Z"
        nc.window_end = f"{end:%Y-%m-%d %H}Z"
        nc.wofs_member, nc.wofs_init = int(wofs_member), f"{t_w:%Y-%m-%d %H%M}Z"
        nc.hafs_config, nc.hafs_init = hafs_config.upper(), f"{t_h:%Y-%m-%d %H}Z"
        nc.hafs_lead_h = float(lead)
        nc.truth = case.truth_source.upper()
        for name, (hours, tlat, tlon) in _tracks(case, hafs_config, t_h, end,
                                                 log).items():
            nc.createDimension(f"{name}_n", len(hours))
            for suffix, vals, unit in (("hours", hours, "hours relative to window end"),
                                       ("lat", tlat, "degrees"),
                                       ("lon", tlon, "degrees")):
                v = nc.createVariable(f"{name}_{suffix}", "f8", (f"{name}_n",))
                v[:] = vals
                v.units = unit
    _copy_track_files(case, Path(out_dir), log)
    log(f"Wrote {path} ({path.stat().st_size / 1024:.0f} kB): WoFS m"
        f"{wofs_member:02d} init {t_w:%m-%d %H%M}Z, {hafs_config.upper()} init "
        f"{t_h:%m-%d %HZ} (+{lead - 3:g}-{lead:g} h), {case.truth_source.upper()}")
    return path


def _hafs_ends(case, hafs_config, init, res_label):
    """Window ends (datetimes) with a regridded file of the HAFS cycle `init`
    (YYYYMMDDHH), oldest first."""
    import re
    from datetime import datetime
    ends = []
    for path in Path(case.hafs_regrid_dir_for(hafs_config)).glob(
            f"*_i{init}*_{hafs_config.lower()}_{res_label}.nc"):
        m = re.match(r"^(\d{10})_i(\d{10,12})_", path.name)
        if m and m.group(2)[:10] == init:
            ends.append(datetime.strptime(m.group(1), "%Y%m%d%H"))
    return sorted(set(ends))


def _file_ends(directory, pattern, res_label=None):
    """Window ends (datetimes) read from the 10-digit prefix of the files in
    `directory` matching `pattern`, with the optional run filter applied by the
    caller."""
    import re
    from datetime import datetime
    out = {}
    for path in Path(directory).glob(pattern):
        m = re.match(r"^(\d{10})_", path.name)
        if m:
            out[datetime.strptime(m.group(1), "%Y%m%d%H")] = path
    return out


def snapshot_series(case_yamls, out_dir, wofs_member=3, wofs_init=None,
                    hafs_config="HFSB", hafs_init=None, res_km=3, log=print):
    """Write series_<case>_<config>_<init>.nc for each case: the WoFS member, the
    HAFS cycle and the truth for every 3 h window of that cycle. Returns paths."""
    import netCDF4
    import numpy as np
    import deployment_case
    import met_regrid
    import wofs_windows as ww
    from eyeball_plots import runs_for
    if not hafs_init:
        raise SystemExit("snapshot-series needs --hafs-init YYYYMMDDHH")
    t0 = pd.Timestamp(f"{hafs_init[:4]}-{hafs_init[4:6]}-{hafs_init[6:8]} "
                      f"{hafs_init[8:10]}:00").to_pydatetime()
    out = []
    for case_yaml in case_yamls:
        case = deployment_case.from_yaml(case_yaml, res_km=res_km)
        # every window that any of the three has: HAFS cycle, WoFS run(s), truth
        hafs_ends = set(_hafs_ends(case, hafs_config, hafs_init, case.res_label))
        wofs_ends = {e for e in _file_ends(
            case.wofs_regrid_3h_dir, f"*_wofs_{case.res_label}.nc")
            if any(not wofs_init
                   or t.strftime("%Y%m%d%H%M")[:len(wofs_init)] == wofs_init
                   for t, _ in runs_for(case.wofs_regrid_3h_dir, e, "wofs",
                                        case.res_label))}
        truth_ends = set(_file_ends(
            case.regrid_3h_dir_for(case.truth_source),
            f"*_{case.truth_source}_{case.res_label}.nc"))
        ends = sorted(hafs_ends | wofs_ends | truth_ends)
        if not ends:
            log(f"{case.case_slug}: no regridded window found; skipped")
            continue
        n = len(ends)
        frames = {k: [] for k in ("wofs", "hafs", "truth")}
        lat = lon = None
        wofs_inits = []
        for end in ends:
            tp = case.obs_window_path(case.truth_source, end)
            hruns = [pth for t, pth in runs_for(
                case.hafs_regrid_dir_for(hafs_config), end, hafs_config.lower(),
                case.res_label) if t == t0]
            have = [Path(tp).exists(), bool(hruns)]
            if lat is None:                      # the grid, from any file
                if have[0]:
                    lat, lon = met_regrid.read_regridded(tp)[:2]
                elif have[1]:
                    lat, lon = met_regrid.read_regridded(hruns[0])[:2]
                else:
                    lat, lon = met_regrid.read_regridded(
                        runs_for(case.wofs_regrid_3h_dir, end, "wofs",
                                 case.res_label)[-1][1], "rain_mm_m00")[:2]
            nan = np.full(lat.shape, np.nan)
            truth = met_regrid.read_regridded(tp)[2] if have[0] else nan
            hafs = met_regrid.read_regridded(hruns[0])[2] if have[1] else nan
            wofs = nan
            runs = runs_for(case.wofs_regrid_3h_dir, end, "wofs", case.res_label)
            if wofs_init:
                runs = [r for r in runs
                        if r[0].strftime("%Y%m%d%H%M")[:len(wofs_init)] == wofs_init]
            winit = np.nan
            if runs:
                t_w, p_w = runs[-1]
                members = ww.read_window(p_w)
                if 0 <= wofs_member < members.shape[0]:
                    wofs = members[wofs_member]
                    winit = (t_w - t0).total_seconds() / 3600
            wofs_inits.append(winit)
            for k, arr in (("wofs", wofs), ("hafs", hafs), ("truth", truth)):
                frames[k].append(np.asarray(arr, dtype="f4"))
        path = (Path(out_dir) / f"series_{case.case_slug}_{hafs_config.upper()}"
                f"_{hafs_init}.nc")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        end_h = [(e - t0).total_seconds() / 3600 for e in ends]
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", n)
            nc.createDimension("y", lat.shape[0])
            nc.createDimension("x", lat.shape[1])
            for name, arr in (("lat", lat), ("lon", lon)):
                v = nc.createVariable(name, "f4", ("y", "x"), zlib=True)
                v[:] = arr
                v.units = "degrees"
            for name, stack in frames.items():
                v = nc.createVariable(name, "f4", ("time", "y", "x"), zlib=True,
                                      fill_value=np.float32(-9999.0))
                v[:] = np.ma.masked_invalid(np.stack(stack))
                v.units = "mm"
            for name, vals in (("end_hours", end_h), ("lead_h", end_h),
                               ("wofs_init_hours", wofs_inits)):
                v = nc.createVariable(name, "f8", ("time",))
                v[:] = vals
                v.units = "hours after the HAFS init"
            nc.storm, nc.deployment = case.storm_name, case.deployment
            nc.case = case.case_slug
            nc.hafs_config, nc.hafs_init = hafs_config.upper(), f"{t0:%Y-%m-%d %H}Z"
            nc.wofs_member = int(wofs_member)
            nc.truth = case.truth_source.upper()
            for name, (hours, tlat, tlon) in _tracks(case, hafs_config, t0, t0,
                                                     log).items():
                nc.createDimension(f"{name}_n", len(hours))
                for suffix, vals, unit in (
                        ("hours", hours, "hours after the HAFS init"),
                        ("lat", tlat, "degrees"), ("lon", tlon, "degrees")):
                    v = nc.createVariable(f"{name}_{suffix}", "f8",
                                          (f"{name}_n",))
                    v[:] = vals
                    v.units = unit
        _copy_track_files(case, Path(out_dir), log)
        log(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB): {n} windows, "
            f"{ends[0]:%m-%d %HZ} to {ends[-1]:%m-%d %HZ}, "
            f"{sum(np.isfinite(w) for w in wofs_inits)} with WoFS")
        out.append(path)
    return out


def _with_maps(func, out_dir):
    """`func`, then cache the map features and copy them to `out_dir` (login
    node) so the notebook finds them beside its data."""
    def run(*args, **kwargs):
        out = func(*args, **kwargs)
        natural_earth(out_dir)
        return out
    run.__doc__ = func.__doc__
    return run


OPERATIONS = {"rank-ladder": rank_ladder, "snapshot": snapshot,
              "snapshot-series": snapshot_series,
              "stats-counts": stats_counts,
              "swath-series": swath_series,
              "cases-map": cases_map,
              "natural-earth": natural_earth}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("operation", choices=sorted(OPERATIONS))
    ap.add_argument("--csv-dir", default=None,
                    help="folder with the rank_counts_*.csv (data/rank-hist)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT),
                    help=f"example-data folder (default {DEFAULT_OUT})")
    ap.add_argument("--rain-mm", type=float, nargs="+", default=list(LADDER_MM),
                    metavar="T", help="thresholds of the ladder")
    ap.add_argument("--res", default="3km")
    ap.add_argument("--truth", default="mrms", help="stats-counts: truth product")
    ap.add_argument("--first-bucket", choices=("exclude", "include"),
                    default="include")
    ap.add_argument("--case", nargs="+", help="snapshot: the case YAML "
                    "(snapshot-series: one or more)")
    ap.add_argument("--window-end", help='snapshot: e.g. "2024-07-08 15" (UTC)')
    ap.add_argument("--wofs-member", type=int, default=3)
    ap.add_argument("--wofs-init", default=None, help="YYYYMMDDHHMM (default: "
                    "the latest run of the window)")
    ap.add_argument("--hafs-config", default="HFSB", choices=("HFSA", "HFSB"))
    ap.add_argument("--hafs-init", default=None, help="YYYYMMDDHH (default: the "
                    "latest cycle of the window)")
    ap.add_argument("--res-km", type=float, default=3)
    ap.add_argument("--include-excluded", action="store_true",
                    help="cases-map: keep the excluded Beryl 20240710 d1")
    ap.add_argument("--thresh-mm", type=float, default=25.4,
                    help="swath-series: the rain threshold (default 25.4 = 1 in)")
    a = ap.parse_args(argv)
    if a.operation == "snapshot-series":
        if not a.case:
            ap.error("snapshot-series needs --case")
        _with_maps(snapshot_series, a.out_dir)(a.case, a.out_dir, a.wofs_member, a.wofs_init,
                                    a.hafs_config, a.hafs_init, a.res_km)
        return
    if a.operation == "snapshot":
        if not (a.case and a.window_end and len(a.case) == 1):
            ap.error("snapshot needs one --case and --window-end")
        _with_maps(snapshot, a.out_dir)(a.case[0], a.window_end, a.out_dir, a.wofs_member,
                             a.wofs_init, a.hafs_config, a.hafs_init, a.res_km)
        return
    if a.operation == "natural-earth":
        natural_earth(a.out_dir)
        return
    if a.operation == "cases-map":
        if not a.case:
            ap.error("cases-map needs --case (one or more YAMLs)")
        _with_maps(cases_map, a.out_dir)(a.case, a.out_dir, a.res_km, a.include_excluded)
        return
    if a.operation == "swath-series":
        if not a.case:
            ap.error("swath-series needs --case")
        _with_maps(swath_series, a.out_dir)(a.case, a.out_dir, a.thresh_mm, a.res_km)
        return
    if a.operation == "stats-counts":
        if not a.csv_dir:
            ap.error("stats-counts needs --csv-dir")
        stats_counts(a.csv_dir, a.out_dir, a.res, a.first_bucket, a.truth)
        return
    if not a.csv_dir:
        ap.error("rank-ladder needs --csv-dir")
    rank_ladder(a.csv_dir, a.out_dir, tuple(a.rain_mm), a.res, a.first_bucket)


if __name__ == "__main__":
    main(sys.argv[1:])
