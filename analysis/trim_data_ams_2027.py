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
            for suffix, vals, unit in (("hours", hours, "hours since window end"),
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


OPERATIONS = {"rank-ladder": rank_ladder, "snapshot": snapshot}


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
    ap.add_argument("--first-bucket", choices=("exclude", "include"),
                    default="include")
    ap.add_argument("--case", help="snapshot: the case YAML")
    ap.add_argument("--window-end", help='snapshot: e.g. "2024-07-08 15" (UTC)')
    ap.add_argument("--wofs-member", type=int, default=3)
    ap.add_argument("--wofs-init", default=None, help="YYYYMMDDHHMM (default: "
                    "the latest run of the window)")
    ap.add_argument("--hafs-config", default="HFSB", choices=("HFSA", "HFSB"))
    ap.add_argument("--hafs-init", default=None, help="YYYYMMDDHH (default: the "
                    "latest cycle of the window)")
    ap.add_argument("--res-km", type=float, default=3)
    a = ap.parse_args(argv)
    if a.operation == "snapshot":
        if not (a.case and a.window_end):
            ap.error("snapshot needs --case and --window-end")
        snapshot(a.case, a.window_end, a.out_dir, a.wofs_member, a.wofs_init,
                 a.hafs_config, a.hafs_init, a.res_km)
        return
    if not a.csv_dir:
        ap.error("rank-ladder needs --csv-dir")
    rank_ladder(a.csv_dir, a.out_dir, tuple(a.rain_mm), a.res, a.first_bucket)


if __name__ == "__main__":
    main(sys.argv[1:])
