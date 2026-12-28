"""Figures to check the storm classification of `storm-class` by eye.

    python analysis/run.py storms/<case>.yaml plot-storm-class

Reads the tables `storm-class` wrote (so the figures show exactly what is in them,
hand corrections included) and draws, flat in figures/storm-class/:

  storm-class-track_<case>.png      the best track with a marker at each window's
                                    midpoint position: color = position class
                                    (ocean / coastal / inland), shape = stage
                                    (pre ^, at *, post s), labelled with the window
                                    end (day and hour, Z), the landfall(s), and the
                                    verification domain
  storm-class-windows_<case>_pN.png a map per window (12 a page): the verified
                                    storm center (best track), the HAFS cycle
                                    centers at the midpoint (hollow diamonds HFSA,
                                    squares HFSB), the domain outline, and the line
                                    to the nearest coast point with its length;
                                    the title gives the class, the stage and the
                                    hours from landfall
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import best_track as bt
import storm_class as sc
from plot_common import add_us_geography
from track_plots import _extent, domain_outline

try:
    import cartopy.crs as ccrs
except ImportError:                                  # pragma: no cover
    ccrs = None

CLASS_COLOR = {"ocean": "#0072B2", "coastal": "#E69F00", "inland": "#CC79A7",
               "no_track": "#999999"}
STAGE_MARKER = {"pre": "^", "post": "s", "none": "o"}
STAGE_SIZE = {"pre": 8, "post": 7, "none": 7}
HAFS_STYLE = {"HFSA": ("D", "#56B4E9"), "HFSB": ("s", "#D55E00")}
PER_PAGE, COLS = 12, 3


def _geod_line(ax, a, b, color="#444444", ls="--"):
    ax.plot([a[1], b[1]], [a[0], b[0]], color=color, lw=1.0, ls=ls,
            transform=ccrs.PlateCarree(), zorder=3)


def _grid_ticks(ax, size=6):
    """Latitude / longitude ticks and light grid lines on a PlateCarree axis
    without cartopy's labelled gridliner: its title-placement step crashes in some
    cartopy / matplotlib / shapely combinations ("Points of LinearRing do not form
    a closed linestring") on small multi-panel pages."""
    from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
    lo0, lo1, la0, la1 = ax.get_extent(crs=ccrs.PlateCarree())

    def ticks(a, b):
        step = next(t for t in (0.5, 1, 2, 5, 10, 20) if (b - a) / t <= 5)
        return np.arange(np.ceil(a / step) * step, b + 1e-9, step)
    ax.set_xticks(ticks(lo0, lo1), crs=ccrs.PlateCarree())
    ax.set_yticks(ticks(la0, la1), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=size, length=2)
    ax.grid(True, linewidth=0.2, alpha=0.5, color="#555555")


def plot_track(df, best, olat, olon, center, out_path, dpi=130):
    """The overview figure; returns `out_path`."""
    d = df[df["position_class"] != "no_track"]
    pts = ([(la, lo) for la, lo in zip(d["tc_lat"], d["tc_lon"])]
           + list(zip(olat, olon)))
    extent = _extent(pts)
    fig = plt.figure(figsize=(9.5, 7.6))
    ax = fig.add_axes([0.06, 0.07, 0.68, 0.84], projection=ccrs.PlateCarree())
    ax.set_extent(list(extent), crs=ccrs.PlateCarree())
    add_us_geography(ax)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#bbbbbb")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 8}
    ax.plot(olon, olat, color="#777777", lw=1.2, transform=ccrs.PlateCarree(),
            zorder=2)
    ax.plot([p[2] for p in best], [p[1] for p in best], color="#111111",
            lw=1.2, transform=ccrs.PlateCarree(), zorder=3,
            path_effects=[pe.Stroke(linewidth=3, foreground="white"),
                          pe.Normal()])
    for _, r in d.iterrows():
        ax.plot(r["tc_lon"], r["tc_lat"], marker=STAGE_MARKER[r["stage"]],
                ms=STAGE_SIZE[r["stage"]] + 2, mfc=CLASS_COLOR[r["position_class"]],
                mec="black", mew=0.7, transform=ccrs.PlateCarree(), zorder=5)
        ax.annotate(f"{pd.Timestamp(r['window_end']):%d %H}",
                    (r["tc_lon"], r["tc_lat"]), xytext=(4, 4), fontsize=6.5,
                    textcoords="offset points", transform=ccrs.PlateCarree(),
                    zorder=6, path_effects=[pe.withStroke(linewidth=2,
                                                          foreground="white")])
    falls = d.dropna(subset=["landfall_lat"]).drop_duplicates(
        ["landfall_lat", "landfall_lon"])
    for _, r in falls.iterrows():
        ax.plot(r["landfall_lon"], r["landfall_lat"], marker="X", ms=11,
                mfc="white", mec="black", mew=1.4, ls="none",
                transform=ccrs.PlateCarree(), zorder=7)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="none", mfc=c, mec="black",
                      label=k) for k, c in CLASS_COLOR.items()
               if k in set(d["position_class"])]
    handles += [Line2D([], [], marker=STAGE_MARKER[k], ls="none", mfc="white",
                       mec="black", label=f"{k} landfall")
                for k in ("pre", "post") if k in set(d["stage"])]
    handles += [Line2D([], [], marker="X", ls="none", mfc="white", mec="black",
                       label="landfall"),
                Line2D([], [], color="#777777", label="verification domain")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(0.995, 0.5),
               frameon=False, fontsize=8.5)
    r0 = df.iloc[0]
    ax.set_title(f"{r0['storm']} {r0['deployment']}: storm position class "
                 "at each 3 h window midpoint (best track)", fontsize=11,
                 loc="left")
    fig.text(0.06, 0.02, "coastal = within "
             f"{df['class_land_km'].dropna().iloc[0]:g} km inland or "
             f"{df['class_sea_km'].dropna().iloc[0]:g} km offshore; US "
             "landfalls only; labels are the window end (day hour Z); "
             "windows outside the best track are not drawn",
             fontsize=7.5, color="#555555")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def plot_windows(df, hafs, olat, olon, center, out_dir, case_slug, dpi=120):
    """The per-window map grids, 12 a page; [Path]."""
    rows = [r for _, r in df.iterrows() if r["position_class"] != "no_track"]
    paths = []
    for page, i in enumerate(range(0, len(rows), PER_PAGE), 1):
        chunk = rows[i:i + PER_PAGE]
        nrow = -(-len(chunk) // COLS)
        fig = plt.figure(figsize=(5.2 * COLS, 4.5 * nrow + 0.9))
        for k, r in enumerate(chunk):
            ax = fig.add_subplot(nrow, COLS, k + 1, projection=ccrs.PlateCarree())
            h = hafs[hafs["window_end"].astype(str) == str(r["window_end"])]
            pts = ([(r["tc_lat"], r["tc_lon"])] + list(zip(olat, olon))
                   + list(zip(h["lat"], h["lon"])))
            if np.isfinite(r["coast_lat"]):
                pts.append((r["coast_lat"], r["coast_lon"]))
            ax.set_extent(list(_extent(pts)), crs=ccrs.PlateCarree())
            add_us_geography(ax)
            ax.plot(olon, olat, color="#777777", lw=1.0,
                    transform=ccrs.PlateCarree(), zorder=2)
            if np.isfinite(r["coast_lat"]):
                _geod_line(ax, (r["tc_lat"], r["tc_lon"]),
                           (r["coast_lat"], r["coast_lon"]))
                ax.annotate(f"{abs(r['coast_km_signed']):.0f} km",
                            ((r["tc_lon"] + r["coast_lon"]) / 2,
                             (r["tc_lat"] + r["coast_lat"]) / 2), fontsize=7,
                            transform=ccrs.PlateCarree(), zorder=6,
                            path_effects=[pe.withStroke(linewidth=2,
                                                        foreground="white")])
            for _, hr in h.iterrows():
                m, c = HAFS_STYLE.get(hr["config"], ("o", "#888888"))
                ax.plot(hr["lon"], hr["lat"], marker=m, ms=6, mfc="none",
                        mec=c, mew=1.3, ls="none",
                        transform=ccrs.PlateCarree(), zorder=4)
            ax.plot(r["tc_lon"], r["tc_lat"], marker="*", ms=17,
                    mfc=CLASS_COLOR[r["position_class"]], mec="black", mew=1.0,
                    ls="none", transform=ccrs.PlateCarree(), zorder=7)
            _grid_ticks(ax)
            lf = ("" if not np.isfinite(r["from_landfall_h"])
                  else f" {r['from_landfall_h']:+.0f} h")
            ax.set_title(f"{pd.Timestamp(r['window_end']):%b %d %HZ}  "
                         f"{r['position_class']}, {r['stage']}{lf}, "
                         f"{r['region']}", fontsize=8.5, loc="left")
            ax.text(0.01, 0.01, f"{r['tc_vmax_kt']:.0f} kt {r['tc_status']}"
                    + (f"  HFSA {int(r.get('hfsa_n', 0))} / HFSB "
                       f"{int(r.get('hfsb_n', 0))} cycles"
                       if "hfsa_n" in r.index and pd.notna(r["hfsa_n"]) else ""),
                    transform=ax.transAxes, fontsize=6.5, color="#333333",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.0),
                    zorder=8)
        from matplotlib.lines import Line2D
        fig.legend(handles=[
            Line2D([], [], marker="*", ls="none", mfc="#999999", mec="black",
                   ms=11, label="best-track center (color = class)"),
            Line2D([], [], marker="D", ls="none", mfc="none", mec="#56B4E9",
                   label="HFSA cycle centers"),
            Line2D([], [], marker="s", ls="none", mfc="none", mec="#D55E00",
                   label="HFSB cycle centers"),
            Line2D([], [], color="#777777", label="verification domain"),
            Line2D([], [], color="#444444", ls="--",
                   label="to the nearest coast")],
            loc="lower center", ncol=5, frameon=False, fontsize=8.5)
        fig.suptitle(f"{rows[0]['storm']} {rows[0]['deployment']}: storm center "
                     f"and class by window (page {page})", fontsize=13,
                     x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        p = Path(out_dir) / f"storm-class-windows_{case_slug}_p{page}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, facecolor="white")
        plt.close(fig)
        paths.append(p)
    return paths


def plot_storm_class(case, log=print):
    """Driver for `plot-storm-class`: [Path] of the figures."""
    path = sc.table_path(case)
    if not path.exists():
        raise SystemExit(f"plot-storm-class: no table at {path}; run "
                         "`storm-class` first")
    df = pd.read_csv(path)
    hp = sc.hafs_path(case)
    hafs = pd.read_csv(hp) if hp.exists() else pd.DataFrame(
        columns=["window_end", "config", "lat", "lon"])
    best = sc.best_points(case.best_track)
    olat, olon, center = domain_outline(case)
    out = sc.figure_dir(case)
    log(f"Case   : {case.storm_name} {case.deployment}  ({case.case_slug})")
    log(f"Table  : {path.name}, {len(df)} windows; output {out}")
    written = [plot_track(df, best, olat, olon, center,
                          out / f"storm-class-track_{case.case_slug}.png")]
    written += plot_windows(df, hafs, olat, olon, center, out, case.case_slug)
    log(f"Saved {len(written)} figures")
    return written
