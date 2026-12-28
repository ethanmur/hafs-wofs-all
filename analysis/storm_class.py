"""Storm-position classification of every 3 h window (plan G3 / Phase F item 4).

    python analysis/run.py storms/<case>.yaml storm-class        # table
    python analysis/run.py storms/<case>.yaml plot-storm-class   # figures to check it
    python analysis/storm_class.py --csv-dir $ROOT/data/storm-class   # counts

Each window of a case is described by the NHC best-track center interpolated to
the window midpoint (the verified storm center; no extrapolation beyond the track)
along three independent axes, so any one, or a combination, can partition the
statistics later:

  position_class   open ocean / coastal / inland, from the signed distance of the
                   TC center to the nearest mainland coast: coastal when within
                   `--land-km` (default 25) inland or `--sea-km` (default 75) out
                   over the water (structure changes faster over land), otherwise
                   inland or ocean. Natural Earth 50 m land polygons larger than
                   100 000 km2 (so Baja California, Yucatan and Cuba count as land
                   here, small islands do not).
  stage            pre / post landfall, against the active US landfall: the
                   ocean-to-US-land step of the track nearest in time to the window
                   midpoint. Only US landfalls count: Cuba, Mexico and other
                   non-US land never make a window `post`. A window that contains
                   the landfall is decided by its midpoint (before the landfall
                   time: pre; at or after: post). That rule only applies over
                   water: a center over land after a US landfall is `post`, so the
                   nearest landfall in time cannot relabel a storm that is still
                   inland (Beryl's remnants over the Midwest). A landfall is an
                   ocean-to-US-land step; re-entering the US from Canada or
                   Mexico is not one. `none`: the track has no US
                   landfall. `from_landfall_h` is midpoint minus landfall in hours.
                   Stage follows the storm, not the rain: rain bands and moisture
                   plumes ahead of the center can fall in a `pre` window, so check
                   `tc_km` (domain center to TC).
  region           west / gulf / east / other, from the active US landfall point (the
                   nearest coast point to the TC center when the track has no
                   landfall); rules in `region_of`. `west` is the Pacific side
                   (US west coast and Baja), `other` is Mexico's Gulf coast, the
                   Yucatan, Cuba and Central America.

Also written: the TC intensity and status, the distance to the nearest coast point
(signed: positive inland), and, for each HAFS config (HFSA, HFSB) with cycles in the
window's sample, how many cycle tracks the a-deck has at the midpoint and their
distance from the best-track center (mean and maximum), so a model center that is
far off the verified one is visible. WoFS has no tracked center in its rain files.

Hand corrections: data/storm-class/overrides.csv (columns case, window_end (blank =
every window of the case), column, value) is applied when the table is written, and
the changed columns are listed in `overridden`.

Outputs, flat by kind:
  data/storm-class/storm_class_<case>.csv          one row per window
  data/storm-class/storm_class_hafs_<case>.csv     one row per HAFS cycle and window
  figures/storm-class/storm-class-track_<case>.png     the track, colored by class
  figures/storm-class/storm-class-windows_<case>_pN.png  one map per window
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accum_windows as aw
import adeck
import best_track as bt
import storm_location as sl

LAND_KM = 25.0                      # coastal: this far inland or less
SEA_KM = 75.0                       # coastal: this far offshore or less
POSITION_CLASSES = ("ocean", "coastal", "inland")
STAGES = ("pre", "post", "none")
REGIONS = ("west", "gulf", "east", "other")
HAFS_COLUMNS = ["case", "window_end", "config", "init", "lat", "lon", "err_km"]
REACH_DEG = 6.0                     # coast search box, degrees of latitude


# =============================================================================
# Geometry
# =============================================================================

def _densify(geom, step_deg):
    """`geom` with no segment longer than `step_deg`: a straight segment in
    lon/lat is a curve once projected, so long ones must be cut first."""
    try:
        import shapely
        return shapely.segmentize(geom, step_deg)
    except (ImportError, AttributeError):                 # shapely 1.x
        return geom


class Coast:
    """Land test and distance to the nearest coastline of one land geometry."""

    def __init__(self, land):
        from shapely.prepared import prep
        self.land = land
        self._prep = prep(land)
        self.line = land.boundary

    def on_land(self, lat, lon):
        from shapely.geometry import Point
        return bool(self._prep.contains(Point(lon, lat)))

    def query(self, lat, lon, reach_deg=REACH_DEG):
        """(on_land, km, coast_lat, coast_lon): the distance in km to the nearest
        coastline within `reach_deg` (NaN when there is none that close) and where
        it is."""
        from pyproj import Transformer
        from shapely.geometry import Point, box
        from shapely.ops import nearest_points, transform
        on = self.on_land(lat, lon)
        w = reach_deg / max(np.cos(np.radians(lat)), 0.3)
        near = self.line.intersection(
            box(lon - w, lat - reach_deg, lon + w, lat + reach_deg))
        if near.is_empty:
            return on, np.nan, np.nan, np.nan
        near = _densify(near, 0.05)         # straight lon/lat segments curve
        crs = (f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 "
               "+units=m +no_defs")
        fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        origin = Point(0.0, 0.0)
        hit = nearest_points(origin, transform(fwd.transform, near))[1]
        nlon, nlat = inv.transform(hit.x, hit.y)
        return on, hit.distance(origin) / 1000.0, nlat, nlon


def _online(host="naturalearth.s3.amazonaws.com", timeout=5.0):
    """True when `host` answers on port 443 (a compute node has no route)."""
    import socket
    try:
        socket.create_connection((host, 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def us_land_geometry(land):
    """The part of `land` that is contiguous United States (Natural Earth
    admin-0 'United States of America', clipped to the lower 48), the test for
    a landfall that counts. Alaska, Hawaii and Puerto Rico are left out."""
    import cartopy.io.shapereader as shpreader
    from shapely.geometry import box
    from shapely.ops import unary_union
    import cartopy
    dl = cartopy.io.Downloader.from_config(
        ("shapefiles", "natural_earth", "50m_cultural", "admin_0_countries"))
    fmt = {"config": cartopy.config, "category": "cultural",
           "name": "admin_0_countries", "resolution": "50m"}
    if not Path(dl.target_path(fmt)).exists() and not _online():
        raise SystemExit(
            "storm-class: the Natural Earth country boundaries are not cached "
            f"({dl.target_path(fmt)}) and there is no internet here (a compute "
            "node). Run once on the login node, which downloads them:\n"
            "  python analysis/run.py storms/<any case>.yaml storm-class")
    path = shpreader.natural_earth(resolution="50m", category="cultural",
                                   name="admin_0_countries")
    us = unary_union([r.geometry for r in shpreader.Reader(path).records()
                      if r.attributes.get("ADMIN") == "United States of America"
                      or r.attributes.get("NAME") == "United States of America"])
    # a margin of one coast-width so a coast point is not lost to the 50 m shape
    return land.intersection(us.buffer(0.05).intersection(
        box(-130.0, 23.0, -60.0, 50.0)))


def position_class(on_land, km, land_km=LAND_KM, sea_km=SEA_KM):
    """ocean, coastal or inland (see the module docstring)."""
    if np.isfinite(km) and km <= (land_km if on_land else sea_km):
        return "coastal"
    return "inland" if on_land else "ocean"


def region_of(lat, lon):
    """west / gulf / east / other for a coastal point (landfall or nearest coast).

    west   lon <= -108 (Pacific side: US west coast, Baja California)
    other  lat < 24 (Cuba, Yucatan, Central America); the Mexican Gulf coast
           (lat < 25.9, lon < -86); inland Mexico and far west Texas
           (lon < -98.5)
    east   lon > -81.5 (Atlantic coast, including Florida's east coast)
    gulf   the rest, -98.5 <= lon <= -81.5 (Texas to Florida's west coast)
    """
    if lon <= -108.0:
        return "west"
    if lat < 24.0:
        return "other"
    if lat < 25.9 and lon < -86.0:
        return "other"
    if lon < -98.5:
        return "other"
    return "east" if lon > -81.5 else "gulf"


def stage_of(mid, landfall_time):
    """pre / post for a window midpoint against a landfall time (a window that
    holds the landfall is thus decided by its median time), none without one."""
    if landfall_time is None:
        return "none"
    return "pre" if mid < landfall_time else "post"


def us_landfalls(track, us_on_land, any_on_land):
    """US landfalls of a track [(time, lat, lon, status)]: ocean-to-US-land steps
    only. A step onto US land from other land (a storm that leaves the US over
    Canada or Mexico and comes back, as Beryl's remnants did around Lake Erie) or
    from a lake-side non-US shore is not a landfall."""
    out = []
    for f in sl.landfalls(track, us_on_land):
        before = [p for p in track if p[0] <= f[0]]
        if before and any_on_land(before[-1][1], before[-1][2]):
            continue
        out.append(f)
    return out


def active_landfall(falls, when):
    """The landfall (time, lat, lon) nearest in time to `when`, or None."""
    if not falls:
        return None
    return min(falls, key=lambda f: abs((f[0] - when).total_seconds()))


def interpolate(points, when):
    """(lat, lon, vmax, gap_h, status) of a track [(time, lat, lon, vmax,
    status)] at `when`, linearly between its fixes; None outside the track. `gap_h`
    is the distance in hours to the nearest actual fix."""
    if not points or when < points[0][0] or when > points[-1][0]:
        return None
    gap = min(abs((p[0] - when).total_seconds()) for p in points) / 3600.0
    nearest = min(points, key=lambda p: abs((p[0] - when).total_seconds()))
    for a, b in zip(points, points[1:]):
        if a[0] <= when <= b[0]:
            span = (b[0] - a[0]).total_seconds()
            f = 0.0 if span == 0 else (when - a[0]).total_seconds() / span
            vmax = (None if a[3] is None or b[3] is None
                    else a[3] + f * (b[3] - a[3]))
            return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), vmax,
                    gap, nearest[4])
    a = points[0]
    return a[1], a[2], a[3], gap, a[4]


# =============================================================================
# One case
# =============================================================================

def table_dir(case):
    """data/storm-class/, beside data/ensemble-regrid/."""
    return case.ensemble_regrid_dir.parent.parent / "storm-class"


def figure_dir(case):
    """figures/storm-class/, beside the other figure folders."""
    return Path(case.eyeball_plot_dir).parent.parent / "storm-class"


def table_path(case, root=None):
    return Path(root or table_dir(case)) / f"storm_class_{case.case_slug}.csv"


def hafs_path(case, root=None):
    return Path(root or table_dir(case)) / (
        f"storm_class_hafs_{case.case_slug}.csv")


def best_points(path):
    """[(time, lat, lon, vmax_kt, status)] of the best track."""
    return [(r["t"], r["lat"], r["lon"], r["vmax_kt"], r["status"])
            for r in bt.parse_bdeck_full(path)]


def apply_overrides(df, path):
    """`df` with the hand corrections of `path` applied; adds `overridden`."""
    df = df.copy()
    df["overridden"] = ""
    if not Path(path).exists():
        return df
    ov = pd.read_csv(path, dtype=str).fillna("")
    for _, r in ov[ov["case"] == df["case"].iloc[0]].iterrows():
        if r["column"] not in df.columns or r["column"] == "overridden":
            continue
        rows = (df.index if r["window_end"] == ""
                else df.index[df["window_end"].astype(str) == r["window_end"]])
        if r["column"] in df.select_dtypes("number").columns:
            df.loc[rows, r["column"]] = float(r["value"])
        else:
            df.loc[rows, r["column"]] = r["value"]
        df.loc[rows, "overridden"] = df.loc[rows, "overridden"].map(
            lambda s: ",".join(sorted(set(filter(None, s.split(",")))
                                      | {r["column"]})))
    return df


def classify_windows(case, best, falls, coast, center, adecks, land_km=LAND_KM,
                     sea_km=SEA_KM, hafs_cycles=None):
    """(rows, hafs_rows): the per-window table and the per-cycle HAFS centers."""
    from track_plots import hafs_cycles as _cycles
    cycles_of = hafs_cycles or _cycles
    rows, hafs_rows = [], []
    for w in aw.clock_windows(case.valid_start, case.valid_end):
        mid = w.start + (w.end - w.start) / 2
        row = {"case": case.case_slug, "storm": case.storm_name,
               "deployment": case.deployment, "window_start": w.start,
               "window_end": w.end}
        fix = interpolate(best, mid)
        lf = active_landfall(falls, mid)
        row.update({"landfall_time": lf[0] if lf else None,
                    "landfall_lat": lf[1] if lf else np.nan,
                    "landfall_lon": lf[2] if lf else np.nan,
                    "from_landfall_h": ((mid - lf[0]).total_seconds() / 3600.0
                                        if lf else np.nan),
                    "stage": stage_of(mid, lf[0] if lf else None)})
        if fix is None:
            row.update({"position_class": "no_track", "region": "none",
                        "region_basis": ""})
            rows.append(row)
            continue
        lat, lon, vmax, gap, status = fix
        on, km, clat, clon = coast.query(lat, lon)
        before = [f for f in falls if f[0] <= mid]
        if on and before:           # over land after a US landfall: post it
            lf = before[-1]
            row.update({"landfall_time": lf[0], "landfall_lat": lf[1],
                        "landfall_lon": lf[2],
                        "from_landfall_h": (mid - lf[0]).total_seconds() / 3600.0,
                        "stage": stage_of(mid, lf[0])})
        row.update({
            "tc_lat": lat, "tc_lon": lon, "tc_vmax_kt": vmax,
            "tc_status": status, "fix_gap_h": gap,
            "tc_km": sl.distance_km(center[0], center[1], lat, lon),
            "on_land": on, "coast_km_signed": (km if on else -km),
            "coast_lat": clat, "coast_lon": clon, "class_land_km": land_km,
            "class_sea_km": sea_km,
            "position_class": position_class(on, km, land_km, sea_km)})
        if lf is not None:
            row.update({"region": region_of(lf[1], lf[2]),
                        "region_basis": "landfall"})
        elif np.isfinite(clat):
            row.update({"region": region_of(clat, clon),
                        "region_basis": "nearest coast"})
        else:
            row.update({"region": "none", "region_basis": ""})
        for config, inits in cycles_of(case, w).items():
            errs = []
            for init in inits:
                track = [(t, la, lo, v, "") for t, la, lo, v in
                         adecks.get((config.upper(), init), [])]
                pos = interpolate(track, mid)
                if pos is None:
                    continue
                err = sl.distance_km(lat, lon, pos[0], pos[1])
                errs.append(err)
                hafs_rows.append({
                    "case": case.case_slug, "window_end": w.end,
                    "config": config.upper(), "init": init, "lat": pos[0],
                    "lon": pos[1], "err_km": err})
            key = config.lower()
            row[f"{key}_n"] = len(errs)
            row[f"{key}_err_km_mean"] = float(np.mean(errs)) if errs else np.nan
            row[f"{key}_err_km_max"] = float(np.max(errs)) if errs else np.nan
        rows.append(row)
    return rows, hafs_rows


SHOW = ["window_end", "tc_lat", "tc_lon", "tc_vmax_kt", "tc_status",
        "position_class", "coast_km_signed", "stage", "from_landfall_h",
        "region", "tc_km", "hfsa_n", "hfsa_err_km_mean", "hfsb_n",
        "hfsb_err_km_mean"]


def print_table(df, log=print):
    show = df[[c for c in SHOW if c in df.columns]].copy()
    show["window_end"] = pd.to_datetime(show["window_end"]).dt.strftime(
        "%m-%d %HZ")
    for c, d in (("tc_lat", 1), ("tc_lon", 1), ("tc_vmax_kt", 0),
                 ("coast_km_signed", 0), ("from_landfall_h", 1), ("tc_km", 0),
                 ("hfsa_err_km_mean", 0), ("hfsb_err_km_mean", 0)):
        if c in show:
            show[c] = show[c].round(d)
    log(show.to_string(index=False))


def classify_case(case, land_km=LAND_KM, sea_km=SEA_KM, land=None, us_land=None,
                  log=print):
    """Driver for `storm-class`: write the case's tables, return the DataFrame."""
    log(f"Case   : {case.storm_name} {case.deployment}  ({case.case_slug})")
    if not case.wofs_available:
        raise SystemExit(f"storm-class: {case.case_slug} has no complete WoFS "
                         "window, so there is no domain to classify.")
    best = best_points(case.best_track)
    land = land if land is not None else sl.mainland_geometry()
    coast = Coast(land)
    us = Coast(us_land if us_land is not None else us_land_geometry(land))
    falls = us_landfalls([(t, la, lo, s) for t, la, lo, _, s in best],
                         us.on_land, coast.on_land)
    center = sl.domain_center(case)
    from track_plots import adeck_path
    ap = adeck_path(case)
    adecks = adeck.parse_adeck(ap) if ap.exists() else {}
    log(f"Track  : {len(best)} best-track fixes {best[0][0]:%Y-%m-%d %HZ} to "
        f"{best[-1][0]:%Y-%m-%d %HZ}; {len(falls)} US landfall(s)"
        + "".join(f"\n         {t:%Y-%m-%d %H:%MZ} at {la:.2f}, {lo:.2f} "
                  f"({region_of(la, lo)})" for t, la, lo in falls))
    log(f"HAFS   : {len(adecks)} a-deck cycles" if adecks else
        f"HAFS   : no a-deck at {ap} (fetch_bdecks.py --adeck); HAFS center "
        "columns left empty")
    log(f"Classes: coastal = within {land_km:g} km inland or {sea_km:g} km "
        "offshore of the coast; landfalls are US only\n")
    rows, hrows = classify_windows(case, best, falls, coast, center, adecks,
                                   land_km, sea_km)
    df = apply_overrides(pd.DataFrame(rows),
                         table_dir(case) / "overrides.csv")
    out = table_path(case)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.DataFrame(hrows, columns=HAFS_COLUMNS).to_csv(hafs_path(case),
                                                    index=False)
    print_table(df, log)
    log(f"\nWrote {out}")
    return df


# =============================================================================
# Counts over every case
# =============================================================================

def load(csv_dir):
    paths = [p for p in sorted(Path(csv_dir).glob("storm_class_*.csv"))
             if "_hafs_" not in p.name and "summary" not in p.name]
    return (pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
            if paths else pd.DataFrame())


def summarize(csv_dir, log=print):
    """Print and write counts of windows by class, stage and region over every
    case's table; returns the long-format counts."""
    df = load(csv_dir)
    if df.empty:
        raise SystemExit(f"storm_class: no storm_class_<case>.csv in {csv_dir}; "
                         "run `run.py <case> storm-class` first")
    log(f"{len(df)} windows, {df['case'].nunique()} deployments, "
        f"{df['storm'].nunique()} storms\n")
    parts = []
    for a, b in (("position_class", "stage"), ("position_class", "region"),
                 ("stage", "region")):
        tab = pd.crosstab(df[a], df[b], margins=True, margins_name="all")
        log(f"{a} by {b}\n{tab.to_string()}\n")
        long = tab.stack().rename("windows").reset_index()
        long.columns = ["first", "second", "windows"]
        long.insert(0, "table", f"{a} x {b}")
        parts.append(long)
    per = (df.groupby(["storm", "deployment", "position_class"]).size()
           .unstack(fill_value=0))
    log(f"windows per deployment\n{per.to_string()}\n")
    out = pd.concat(parts, ignore_index=True)
    path = Path(csv_dir) / "storm_class_summary.csv"
    out.to_csv(path, index=False)
    log(f"Wrote {path}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv-dir", required=True,
                    help="folder with the storm_class_<case>.csv tables")
    a = ap.parse_args(argv)
    summarize(a.csv_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
