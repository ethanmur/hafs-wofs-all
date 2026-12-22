"""Ensemble mean and probability-matched mean maps next to the observations.

    python analysis/run.py storms/<case>.yaml plot-ensembles [--domain wide|wofs]

For manual verification, one row of six maps per 3 h window and per kind:

    WoFS | HAFS (A+B) | HFSA | HFSB | MRMS | Stage IV

Two figures per window, the ensemble mean (ensmean_...) and the probability-
matched mean (enspmm_...), from the files `build-ensembles` wrote; the same 3 h
rain scale in mm for every panel. WoFS is the shortest-lead init's ensemble; each
HAFS ensemble is the lagged cycles of the window's sample. A panel whose product
or observation is not on disk is left blank. Flat in figures/ensemble-means/.
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accum_windows as aw
import ens_sources as es
import met_regrid
from eyeball_plots import _check_same_grid, plotting_domain, runs_for
from obs_regrid_plots import LABELS
from plot_common import add_us_geography
from swath_plots import MM_TICKS, draw_precip_mm

try:
    import cartopy.crs as ccrs
except ImportError:                                  # pragma: no cover
    ccrs = None

FAMILY_ORDER = ("wofs", "hafs", "hfsa", "hfsb")
FAMILY_TITLE = {"wofs": "WoFS", "hafs": "HAFS A+B", "hfsa": "HFSA",
                "hfsb": "HFSB"}
KIND_TITLE = {"mean": "Mean", "pmm": "PM Mean"}
TRUTHS = ("mrms", "stage4")
PANEL_W_IN = 3.1
DPI = 130


def ensemble_dir(case):
    """figures/ensemble-means/, beside the other figure folders."""
    return Path(case.eyeball_plot_dir).parent.parent / "ensemble-means"


def member_count(path):
    """Members behind an ensemble file (its `members` attribute), or None."""
    import netCDF4
    try:
        with netCDF4.Dataset(path) as nc:
            return len(nc.getncattr("members").split(","))
    except (OSError, AttributeError):
        return None


def window_products(case, window, kind):
    """{family: (init, path)}: the shortest-lead ensemble file of each family for
    the window; families with none are absent."""
    out = {}
    for family in FAMILY_ORDER:
        runs = runs_for(case.ensemble_regrid_dir, window.end,
                        f"{family}{kind}", case.res_label)
        if runs:
            out[family] = runs[-1]
    return out


def _blank(ax, domain, title, note="not available"):
    lat0, lat1, lon0, lon1 = domain
    ax.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())
    add_us_geography(ax)
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color="#999999")
    return ax.text(0.5, 1.03, title, transform=ax.transAxes, ha="center",
                   va="bottom", fontsize=11)


def ensemble_figure(lat, lon, panels, domain, title, subtitle, out_path):
    """`panels`: [(title, field mm or None)] left to right; None is blank."""
    lat0, lat1, lon0, lon1 = domain
    map_h = PANEL_W_IN * (lat1 - lat0) / (lon1 - lon0)
    n = len(panels)
    fig_w, fig_h = n * PANEL_W_IN + (n - 1) * 0.45 + 0.9, map_h + 2.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    axes = [fig.add_axes([(0.55 + k * (PANEL_W_IN + 0.45)) / fig_w,
                          1.15 / fig_h, PANEL_W_IN / fig_w, map_h / fig_h],
                         projection=ccrs.PlateCarree()) for k in range(n)]
    extra, mesh = [], None
    for ax, (ptitle, field) in zip(axes, panels):
        if field is None:
            extra.append(_blank(ax, domain, ptitle))
            continue
        ax.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())
        add_us_geography(ax)
        mesh = draw_precip_mm(ax, lon, lat, field)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5,
                          linestyle="--")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 8}
        extra.append(ax.text(0.5, 1.03, ptitle, transform=ax.transAxes,
                             ha="center", va="bottom", fontsize=11))
    if mesh is not None:
        cax = fig.add_axes([0.25, 0.45 / fig_h, 0.5, 0.2 / fig_h])
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal",
                          ticks=MM_TICKS, extend="max", format="%g")
        cb.set_label("3h Precipitation (mm)", fontsize=11)
        cax.tick_params(labelsize=10)
        extra.append(cax)
    extra.append(fig.text(0.5, 1 - 0.3 / fig_h, title, ha="center",
                          va="center", fontsize=15))
    extra.append(fig.text(0.5, 1 - 0.62 / fig_h, subtitle, ha="center",
                          va="center", fontsize=10, color="#444444"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white",
                bbox_extra_artists=extra, pad_inches=0.25)
    plt.close(fig)
    return out_path


def plot_ensembles(case, log=print):
    """Driver for `plot-ensembles`: [Path] of the figures."""
    log(f"Case   : {case.storm_name} {case.deployment}  ({case.case_slug})")
    if not case.wofs_available:
        raise SystemExit(f"plot-ensembles: {case.case_slug} has no complete "
                         "WoFS window; nothing to plot.")
    if not case.ensemble_regrid_dir.exists():
        raise SystemExit(f"plot-ensembles: {case.ensemble_regrid_dir} does not "
                         "exist; run build-ensembles first.")
    windows = []
    for w in aw.clock_windows(case.valid_start, case.valid_end):
        found = {k: window_products(case, w, k) for k in ("mean", "pmm")}
        if any(found.values()):
            windows.append((w, found))
    log(f"Maps   : {len(windows)} windows with ensemble products; "
        f"{case.eyeball.domain} map extent")
    if not windows:
        log("\nNo window has ensemble files. Run build-ensembles first.")
        return []
    first = next(p for _, f in windows for k in f.values()
                 for _, p in k.values())
    lat, lon, ref = met_regrid.read_regridded(first)
    domain = plotting_domain(case, lat, lon)
    out_dir = ensemble_dir(case)
    log(f"Output : {out_dir}\n")
    written, started = [], time.monotonic()
    for w, found in windows:
        truth = {}
        for src in TRUTHS:
            path = case.obs_window_path(src, w.end)
            if path.exists():
                field = met_regrid.read_regridded(path)[2]
                _check_same_grid(ref.shape, field, f"the {src} window")
                truth[src] = field
        for kind in ("mean", "pmm"):
            products = found[kind]
            if not products:
                continue
            panels, info = [], []
            for family in FAMILY_ORDER:
                if family in products:
                    init, path = products[family]
                    field = met_regrid.read_regridded(path)[2]
                    _check_same_grid(ref.shape, field, f"the {family} product")
                    n = member_count(path)
                    panels.append((f"{FAMILY_TITLE[family]} "
                                   f"{KIND_TITLE[kind]}"
                                   + (f" ({n} Members)" if n else ""), field))
                    info.append(f"{FAMILY_TITLE[family]} "
                                + (f"init {init:%d %H%MZ}" if family == "wofs"
                                   else f"youngest cycle {init:%d %HZ}"))
                else:
                    panels.append((f"{FAMILY_TITLE[family]} "
                                   f"{KIND_TITLE[kind]}", None))
            for src in TRUTHS:
                panels.append((f"{LABELS[src]} (Truth)", truth.get(src)))
            out = out_dir / (f"ens{kind}_{case.case_slug}_{w.end:%Y%m%d%H}"
                             f"{case.plot_domain_suffix}.png")
            ensemble_figure(
                lat, lon, panels, domain,
                f"{case.storm_name} {case.deployment}: "
                f"{es.KIND_LONG[kind]}, 3 h rain ending {w.end:%Y-%m-%d %HZ}",
                "   |   ".join(info), out)
            written.append(out)
            log(f"  {w.end:%Y-%m-%d %HZ}  {kind:<4} {len(products)} products, "
                f"{len(truth)} observations  -> {out.name}  "
                f"(+{time.monotonic() - started:.0f}s)")
    log(f"\nSaved {len(written)} figures under {out_dir}")
    return written
