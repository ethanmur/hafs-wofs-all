"""Rank histograms of the WoFS and HAFS ensembles against the truth (plan G6b).

Two steps:

  python analysis/run.py storms/<case>.yaml rank-hist      # per case: the rank counts
  python analysis/rank_hist.py --csv-dir $ROOT/data/rank-hist \\
                               --fig-dir $ROOT/figures/rank-histograms

The first reads each window's regridded members (WoFS: the 18 members of each init;
HAFS: the lagged cycles of the window's sample, HFSA, HFSB and both pooled, the same
ensembles as `build-ensembles`) and the truth, and writes the counts to
data/rank-hist/rank_counts_<case>_<res>[_withspinup].csv, one row per window,
ensemble and rank. The second pools those counts (they add) and draws the figures.

How a rank is made. At every cell the rank of the observation is the number of
members below it (0 = the observation is below every member, N = above every
member). Members equal to the observation (all the dry ones, when the observation
is dry) are ties, and the rank is placed among them at random with a fixed seed
(the window and the ensemble), never always to one end.

Which cells. The choice matters, so three sets are stored and `--cells` picks one:

  either    cells where a member or the observation reaches `wet_thresh_mm`
            (default). The selection treats the N members and the observation
            alike, so a reliable ensemble still gives a flat histogram, and the
            cells dry in all N + 1 values (tied, spread evenly over the ranks) are
            the only ones left out.
  forecast  cells where at least one member reaches `wet_thresh_mm`. Biased: it
            keeps members that are unusually wet and the observation is not
            selected, so even a reliable ensemble puts the observation too low (a
            spike at rank 0, growing with the member count), and it drops the
            misses (every member dry, observation wet). Kept as a sensitivity set.
  all       every valid cell. Dominated by dry ties, so it is nearly flat.

Trace rain. Values below `--trace-mm` (default 0.1 mm per 3 h) count as dry before
ranking, in the members and the truth, so tiny regridding residue in a member does
not put the observation strictly below it. `--trace-mm 0` is the old behaviour
(ties only within 1e-6 mm); its files end `_notrace`.

Rain threshold ladder. `run.py <case> rank-hist --rain-mm T` sets the trace floor
and the wet threshold to the same T (values below T are dry, cells are kept when a
member or the observation reaches T), so one number defines "rain" in the whole
test; its files end `_rain<T>` (e.g. `_rain1`, `_rain0p5`). The ladder of
thresholds is drawn by the AMS 2027 figure project from `trim_data_ams_2027.py`.

Different member counts. A histogram has N + 1 bins, so ensembles of different
sizes cannot be added bin by bin. A figure draws native rank bins when every
window in it has the same N, and otherwise relative-rank bins: a rank k of N
covers the part [k/(N+1), (k+1)/(N+1)) of the unit interval, and its count is
shared out over `--bins` equal bins (default 10) in proportion to the overlap. The
panel title says which, with the member counts.

Figures (names carry the cell set, resolution, `_notrace` if used, and
`_withspinup`):
  rank_all_*.png      one row: WoFS | HAFS (A+B) | HFSA | HFSB, all data
  rank_storms_*_pN.png  one row per storm (up to 5 rows a page), the same columns
  rank_windows_<case>_*.png  one per deployment: a panel per window (1-3 columns
                      by the number of windows), the four ensembles overlaid on
                      relative-rank bins
  rank_leads_*.png    a row per lead band (the ensemble's lead: the youngest
                      member for HAFS; <= 4 h, 5-7 h, > 7 h), the same columns
  rank_full_K<K>_*.png  only the windows whose pooled HAFS ensemble has exactly K
                      members (default 16; HFSA and HFSB K / 2 each) and WoFS
                      18, so every histogram uses native bins; a fifth panel
                      lists the members (their leads) and the windows used
"""

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accum_windows as aw
import ens_sources as es
import met_regrid
import wofs_windows as ww
from ensemble_fields import MIN_MEMBERS, hafs_family_members
from eyeball_plots import _check_same_grid, runs_for

SOURCES = ("wofs", "hafs", "hfsa", "hfsb")
CELL_SETS = ("forecast", "either", "all")
LABEL = {"wofs": "WoFS", "hafs": "HAFS (A+B)", "hfsa": "HFSA", "hfsb": "HFSB"}
COLOR = {"wofs": "#222222", "hafs": "#009E73", "hfsa": "#0072B2",
         "hfsb": "#E69F00"}
TIE_TOL_MM = 1e-6
DEFAULT_BINS = 10
DEFAULT_TRACE_MM = 0.1
WOFS_FULL = 18
LEAD_BANDS = (("lead <= 4 h", 0, 4.5), ("lead 5-7 h", 4.5, 7.5),
              ("lead > 7 h", 7.5, 1e9))
STORMS_PER_PAGE = 5
COLUMNS = ("case", "storm", "deployment", "truth", "window_end", "source",
           "ens_init", "lead_h", "n_members", "cells", "n_cells", "rank",
           "count", "trace_mm", "members", "wet_mm")


# =============================================================================
# Ranks
# =============================================================================

def floor_trace(x, trace_mm):
    """`x` with values below `trace_mm` set to 0 (NaN stays NaN)."""
    x = np.asarray(x, dtype=float)
    return np.where(x < trace_mm, 0.0, x) if trace_mm > 0 else x


def observation_ranks(members, obs, rng, tol=TIE_TOL_MM):
    """(ny, nx) rank, 0..n, of `obs` among `members` (n, ny, nx), ties placed at
    random among the equal members. Cells with a NaN anywhere return -1."""
    members = np.asarray(members, dtype=float)
    obs = np.asarray(obs, dtype=float)
    bad = np.isnan(members).any(axis=0) | np.isnan(obs)
    below = (members < obs - tol).sum(axis=0)
    ties = (np.abs(members - obs) <= tol).sum(axis=0)
    rank = below + np.floor(rng.random(obs.shape) * (ties + 1)).astype(int)
    return np.where(bad, -1, rank)


def cell_sets(members, obs, wet_mm):
    """{"forecast", "either", "all"}: boolean (ny, nx) cells for each set (see the
    module docstring), always inside the valid cells."""
    members = np.asarray(members, dtype=float)
    valid = ~(np.isnan(members).any(axis=0) | np.isnan(obs))
    with np.errstate(invalid="ignore"):
        fcst = (members >= wet_mm).any(axis=0)
        wet_obs = obs >= wet_mm
    return {"forecast": valid & fcst, "either": valid & (fcst | wet_obs),
            "all": valid}


def rank_counts(members, obs, wet_mm, rng):
    """{cell set: int array of n + 1 counts} for one ensemble and window."""
    n = np.asarray(members).shape[0]
    rank = observation_ranks(members, obs, rng)
    return {name: np.bincount(rank[sel], minlength=n + 1)[:n + 1]
            for name, sel in cell_sets(members, obs, wet_mm).items()}


def rebin(counts, bins):
    """Counts of the n + 1 native rank bins shared out over `bins` equal bins of
    the unit interval by overlap; the total is kept."""
    counts = np.asarray(counts, dtype=float)
    n1 = counts.size
    edges_in = np.arange(n1 + 1) / n1
    edges_out = np.arange(bins + 1) / bins
    lo = np.maximum(edges_in[:-1, None], edges_out[None, :-1])
    hi = np.minimum(edges_in[1:, None], edges_out[None, 1:])
    share = np.clip(hi - lo, 0, None) * n1          # fraction of each native bin
    return counts @ share


# =============================================================================
# Counts per case
# =============================================================================

def _rng(case, end, source, tag):
    return np.random.default_rng(
        [int(f"{end:%Y%m%d%H}"), zlib.crc32(f"{source}{tag}".encode())])


def num_tag(v):
    """1 -> "1", 0.5 -> "0p5"."""
    return f"{v:g}".replace(".", "p")


def trace_tag(trace_mm, rain_mm=None):
    """"" for the default floor, _notrace for none, _trace<v> otherwise;
    _rain<T> when one threshold T sets both the floor and the wet threshold."""
    if rain_mm is not None:
        return f"_rain{num_tag(rain_mm)}"
    if trace_mm == DEFAULT_TRACE_MM:
        return ""
    return "_notrace" if trace_mm == 0 else f"_trace{trace_mm:g}".replace(".", "p")


def counts_path(case, root=None, trace_mm=DEFAULT_TRACE_MM, rain_mm=None):
    """data/rank-hist/rank_counts_<case>_<res>[_notrace][_withspinup].csv."""
    folder = Path(root) if root else rank_hist_dir(case)
    spin = "_withspinup" if case.hafs_include_spinup else ""
    return folder / (f"rank_counts_{case.case_slug}{case.res_suffix}"
                     f"{trace_tag(trace_mm, rain_mm)}{spin}.csv")


def rank_hist_dir(case):
    """data/rank-hist/, beside data/ensemble-regrid/."""
    return case.ensemble_regrid_dir.parent.parent / "rank-hist"


def _rows(case, end, source, tag, init, members, obs, rng, trace_mm,
          names, wet=None):
    wet = case.grid_stat.wet_thresh_mm if wet is None else wet
    members, obs = floor_trace(members, trace_mm), floor_trace(obs, trace_mm)
    out = []
    for cells, counts in rank_counts(members, obs, wet, rng).items():
        for k, c in enumerate(counts):
            out.append({
                "case": case.case_slug, "storm": case.storm_name,
                "deployment": case.deployment, "truth": case.truth_source,
                "window_end": f"{end:%Y-%m-%d %H:%M}", "source": source,
                "ens_init": tag, "lead_h": (end - init).total_seconds() / 3600,
                "n_members": members.shape[0], "cells": cells,
                "n_cells": int(counts.sum()), "rank": k, "count": int(c),
                "trace_mm": trace_mm, "members": ";".join(names),
                "wet_mm": wet})
    return out


def rank_hist_case(case, log=print, trace_mm=DEFAULT_TRACE_MM, rain_mm=None):
    """Driver for `rank-hist`: write the case's counts file, return its path.
    `rain_mm` sets both the trace floor and the wet threshold to one value."""
    wet = case.grid_stat.wet_thresh_mm
    if rain_mm is not None:
        trace_mm = wet = float(rain_mm)
    log(f"Case   : {case.storm_name} {case.deployment}  ({case.case_slug})")
    if not case.wofs_available:
        raise SystemExit(f"rank-hist: {case.case_slug} has no complete WoFS "
                         "window; nothing to count.")
    log(f"Truth  : {case.truth_source}; wet threshold "
        f"{wet:g} mm; trace floor {trace_mm:g} mm"
        + ("; 0-3 h HAFS cycle included" if case.hafs_include_spinup else ""))
    rows, skipped = [], []
    for w in aw.clock_windows(case.valid_start, case.valid_end):
        tpath = case.obs_window_path(case.truth_source, w.end)
        if not Path(tpath).exists():
            skipped.append(f"{w.end:%Y-%m-%d %HZ}: no {case.truth_source} file")
            continue
        obs = met_regrid.read_regridded(tpath)[2]
        n_before = len(rows)
        for init, path in runs_for(case.wofs_regrid_3h_dir, w.end, "wofs",
                                   case.res_label):
            members = ww.read_window(path)
            _check_same_grid(obs.shape, members[0], "the WoFS window")
            tag = f"{init:%Y%m%d%H%M}"
            rows += _rows(case, w.end, "wofs", tag, init, members, obs,
                          _rng(case, w.end, "wofs", tag), trace_mm,
                          [f"m{k:02d}" for k in range(members.shape[0])], wet)
        for family in ("hafs", "hfsa", "hfsb"):
            cycles = hafs_family_members(case, w, "hafs" if family == "hafs"
                                         else family)
            if len(cycles) < MIN_MEMBERS:
                continue
            members = np.stack([met_regrid.read_regridded(p)[2]
                                for _, p, _ in cycles])
            _check_same_grid(obs.shape, members[0], f"the {family} window")
            youngest = max(i for i, _, _ in cycles)
            tag = f"{youngest:%Y%m%d%H}"
            names = [f"{c}+{(w.end - i).total_seconds() / 3600:g}"
                     for i, _, c in cycles]
            rows += _rows(case, w.end, family, tag, youngest, members, obs,
                          _rng(case, w.end, family, tag), trace_mm, names, wet)
        log(f"  {w.end:%Y-%m-%d %HZ}  {len(rows) - n_before:>4} rows")
    for s in skipped:
        log(f"  skipped {s}")
    if not rows:
        raise SystemExit("rank-hist: no window had both members and truth.")
    path = counts_path(case, trace_mm=trace_mm, rain_mm=rain_mm)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    log(f"\nWrote {path}")
    return path


# =============================================================================
# Reading and pooling
# =============================================================================

def load(csv_dir, res="3km", first_bucket="include",
         trace_mm=DEFAULT_TRACE_MM, rain_mm=None):
    """All the cases' counts in one table, or an empty one."""
    spin = "_withspinup" if first_bucket == "include" else ""
    paths = sorted(Path(csv_dir).glob(
        f"rank_counts_*_{res}{trace_tag(trace_mm, rain_mm)}{spin}.csv"))
    if not paths:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "members" not in df:                  # counts made before members were kept
        df["members"] = ""
    df["members"] = df["members"].fillna("")
    return df


def by_size(df):
    """{n_members: counts array} summed over every row of one ensemble in `df`
    (rows of one `cells` set)."""
    out = {}
    for n, g in df.groupby("n_members"):
        out[int(n)] = (g.groupby("rank")["count"].sum()
                       .reindex(range(int(n) + 1), fill_value=0).to_numpy())
    return out


def histogram(df, bins=DEFAULT_BINS, force_relative=False):
    """(frequencies in percent, x positions, kind, member text, n_cells) for one
    ensemble's rows. Native bins when every row has one member count, otherwise
    (or when forced) relative-rank bins."""
    parts = by_size(df)
    if not parts:
        return None
    sizes = sorted(parts)
    total = float(sum(p.sum() for p in parts.values()))
    members = (f"{sizes[0]} members" if len(sizes) == 1
               else f"{sizes[0]}-{sizes[-1]} members")
    if len(sizes) == 1 and not force_relative:
        counts = parts[sizes[0]].astype(float)
        kind = "native"
        x = np.arange(len(counts))
    else:
        counts = sum(rebin(p, bins) for p in parts.values())
        kind = "relative"
        x = (np.arange(bins) + 0.5) / bins
    freq = 100 * counts / total if total else counts
    return freq, x, kind, members, int(total)


def summary(df, bins=DEFAULT_BINS):
    """One row per ensemble: the share of cells with the observation below every
    member and above every member (native ranks, per size, weighted), the total,
    and the member counts. A flat histogram has 100 / (n + 1) in each."""
    rows = []
    for source in SOURCES:
        d = df[df["source"] == source]
        if d.empty:
            continue
        parts = by_size(d)
        total = sum(p.sum() for p in parts.values())
        below = sum(p[0] for p in parts.values()) / total
        above = sum(p[-1] for p in parts.values()) / total
        expect = sum(p.sum() / (n + 1) for n, p in parts.items()) / total
        rows.append({"source": source, "n_cells": int(total),
                     "members": f"{min(parts)}-{max(parts)}",
                     "below_all_pct": 100 * below, "above_all_pct": 100 * above,
                     "flat_pct": 100 * expect,
                     "outer_ratio": (below + above) / (2 * expect)})
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


PLAIN_LABEL = {"wofs": "WoFS", "hafs": "HAFS", "hfsa": "HFSA", "hfsb": "HFSB"}


def _draw(ax, df, source, bins, title_prefix="", force_relative=False,
          fontsize=10, plain=False):
    """One ensemble's histogram on `ax`; False when it has no rows. `plain`
    (presentation style): the bare name as the title, no member counts, cell
    count or flat-histogram line."""
    h = histogram(df, bins, force_relative) if not df.empty else None
    if h is None:
        ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center",
                va="center", color="#999999", fontsize=fontsize)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title_prefix}{(PLAIN_LABEL if plain else LABEL)[source]}",
                     fontsize=fontsize + 1)
        return False
    freq, x, kind, members, n = h
    width = 0.85 if kind == "native" else 0.9 / bins
    flat = 100 / len(x)
    ax.bar(x, freq, width=width, color=COLOR[source],
           alpha=0.9, zorder=3)
    if not plain:
        ax.axhline(flat, color="#555555", lw=1.1, ls="--", zorder=4)
    ax.set_ylim(0, max(freq.max() * 1.15, flat * 1.6))
    if kind == "native":
        step = max(1, len(x) // 6)
        ax.set_xticks(x[::step])
        ax.set_xlabel("Rank of the observation", fontsize=fontsize)
    else:
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("Relative rank", fontsize=fontsize)
    ax.tick_params(labelsize=fontsize - 1)
    if plain:
        ax.set_title(f"{title_prefix}{PLAIN_LABEL[source]}",
                     fontsize=fontsize + 1)
        return True
    ax.set_title(f"{title_prefix}{LABEL[source]} ({members})",
                 fontsize=fontsize + 1)
    ax.text(0.98, 0.96, f"n = {n:,} cells\n" + ("" if kind == "native"
            else f"{bins} relative-rank bins"), transform=ax.transAxes,
            ha="right", va="top", fontsize=fontsize - 2, color="#444444")
    return True


def _note(cells, df):
    what = {"forecast": "cells where at least one member is wet",
            "either": "cells where a member or the observation is wet",
            "all": "all valid cells"}[cells]
    return (f"{what}; dashed line = flat histogram; {df['case'].nunique()} "
            f"deployments, {df['window_end'].nunique()} window ends")


def plot_all(df, cells, fig_dir, tag, bins, dpi=150):
    """rank_all: one row of four ensembles over every window."""
    plt = _plt()
    d = df[df["cells"] == cells]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for ax, s in zip(axes, SOURCES):
        _draw(ax, d[d["source"] == s], s, bins)
    axes[0].set_ylabel("Frequency (%)")
    fig.suptitle("Rank histograms: all data", fontsize=15, y=1.0)
    fig.text(0.5, -0.02, _note(cells, d), ha="center", fontsize=8.5,
             color="#555555")
    fig.tight_layout()
    p = Path(fig_dir) / f"rank_all_{cells}{tag}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [p]


def plot_storms(df, cells, fig_dir, tag, bins, dpi=150):
    """rank_storms_pN: a row per storm (all its deployments), paged."""
    plt = _plt()
    d = df[df["cells"] == cells]
    order = (d.drop_duplicates("storm").assign(y=lambda x: x["case"].str[:4])
             .sort_values(["y", "storm"])["storm"].tolist())
    paths = []
    for page, i in enumerate(range(0, len(order), STORMS_PER_PAGE), 1):
        names = order[i:i + STORMS_PER_PAGE]
        fig, axes = plt.subplots(len(names), 4, figsize=(15, 3.1 * len(names)
                                                         + 0.7), squeeze=False)
        for r, storm in enumerate(names):
            sub = d[d["storm"] == storm]
            for c, s in enumerate(SOURCES):
                _draw(axes[r][c], sub[sub["source"] == s], s, bins,
                      title_prefix=f"{storm}: " if c == 0 else f"", fontsize=9)
                if c == 0:
                    axes[r][c].set_ylabel("Frequency (%)", fontsize=9)
        fig.suptitle(f"Rank histograms by storm (page {page})", fontsize=15)
        fig.text(0.5, 0.0, _note(cells, d), ha="center", fontsize=8.5,
                 color="#555555")
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        p = Path(fig_dir) / f"rank_storms_{cells}{tag}_p{page}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(p)
    return paths


def window_columns(n):
    """1 column for up to 3 windows, 2 up to 8, otherwise 3."""
    return 1 if n <= 3 else 2 if n <= 8 else 3


def plot_windows(df, cells, fig_dir, tag, bins, dpi=150, columns=None):
    """rank_windows_<case>: per deployment, a panel per window with the four
    ensembles overlaid on relative-rank bins; paged at 5 rows."""
    plt = _plt()
    d = df[df["cells"] == cells]
    paths = []
    for case, dc in d.groupby("case", sort=True):
        ends = sorted(dc["window_end"].unique())
        ncol = columns or window_columns(len(ends))
        per_page = ncol * 5
        for page, i in enumerate(range(0, len(ends), per_page), 1):
            chunk = ends[i:i + per_page]
            nrow = -(-len(chunk) // ncol)
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol + 0.4,
                                                          2.9 * nrow + 1.1),
                                     squeeze=False, sharex=True, sharey=True)
            flat = 100 / bins
            for ax, end in zip(axes.ravel(), chunk):
                sub = dc[dc["window_end"] == end]
                for s in SOURCES:
                    h = histogram(sub[sub["source"] == s], bins,
                                  force_relative=True)
                    if h is None:
                        continue
                    ax.plot(h[1], h[0], "-o", color=COLOR[s], ms=3.5, lw=1.5,
                            label=f"{LABEL[s]} ({h[3]})", zorder=3)
                ax.axhline(flat, color="#555555", lw=1.0, ls="--", zorder=2)
                ax.set_title(f"{pd.Timestamp(end):%b %d %HZ}", fontsize=10)
                ax.set_xticks([0, 0.5, 1])
                ax.tick_params(labelsize=8)
            for ax in axes.ravel()[len(chunk):]:
                ax.axis("off")
            for ax in axes[:, 0]:
                ax.set_ylabel("Frequency (%)", fontsize=9)
            for ax in axes[-1]:
                ax.set_xlabel("Relative rank", fontsize=9)
            handles, labels = [], []
            for ax in axes.ravel():
                for h_, l_ in zip(*ax.get_legend_handles_labels()):
                    if l_.split(" (")[0] not in [x.split(" (")[0]
                                                 for x in labels]:
                        handles.append(h_)
                        labels.append(l_)
            fig.legend(handles, [l.split(" (")[0] for l in labels],
                       loc="upper right", ncol=4, fontsize=9, frameon=False)
            storm = dc["storm"].iloc[0]
            dep = dc["deployment"].iloc[0]
            pages = -(-len(ends) // per_page)
            fig.suptitle(f"Rank histograms by window: {storm} {dep}"
                         + (f" (page {page}/{pages})" if pages > 1 else ""),
                         fontsize=13, x=0.02, ha="left")
            fig.text(0.5, 0.0, _note(cells, dc).split(";")[0]
                     + f"; {bins} relative-rank bins, dashed = flat",
                     ha="center", fontsize=8, color="#555555")
            fig.tight_layout(rect=(0, 0.02, 1, 0.94))
            p = Path(fig_dir) / (f"rank_windows_{case}_{cells}{tag}"
                                 + (f"_p{page}" if pages > 1 else "") + ".png")
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            paths.append(p)
    return paths


def lead_band(lead_h):
    """The name of the band a lead (hours) falls in."""
    for name, lo, hi in LEAD_BANDS:
        if lo < lead_h <= hi:
            return name
    return LEAD_BANDS[-1][0]


def plot_leads(df, cells, fig_dir, tag, bins, dpi=150):
    """rank_leads: a row per lead band, the four ensembles across."""
    plt = _plt()
    d = df[df["cells"] == cells].copy()
    d["band"] = d["lead_h"].map(lead_band)
    bands = [b for b, _, _ in LEAD_BANDS if (d["band"] == b).any()]
    if not bands:
        return []
    fig, axes = plt.subplots(len(bands), 4, figsize=(15, 3.1 * len(bands) + 0.7),
                             squeeze=False)
    for r, band in enumerate(bands):
        sub = d[d["band"] == band]
        for c, s in enumerate(SOURCES):
            _draw(axes[r][c], sub[sub["source"] == s], s, bins,
                  title_prefix=f"{band}: " if c == 0 else "", fontsize=9)
            if c == 0:
                axes[r][c].set_ylabel("Frequency (%)", fontsize=9)
    fig.suptitle("Rank histograms by lead (HAFS: youngest member's lead)",
                 fontsize=15)
    fig.text(0.5, 0.0, _note(cells, d), ha="center", fontsize=8.5,
             color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    p = Path(fig_dir) / f"rank_leads_{cells}{tag}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [p]


def full_windows(df, k):
    """DataFrame of the (case, window_end) pairs whose pooled HAFS ensemble has
    exactly `k` members and HFSA and HFSB k / 2 each (a window-level filter on
    the counts), empty when none."""
    one = df.drop_duplicates(["case", "window_end", "source", "ens_init"])
    n = one.pivot_table(index=["case", "window_end"], columns="source",
                        values="n_members", aggfunc="max")
    for s in ("hafs", "hfsa", "hfsb"):
        if s not in n:
            return n.iloc[0:0]
    ok = (n["hafs"] == k) & (n["hfsa"] == k // 2) & (n["hfsb"] == k // 2)
    return n[ok]


def compositions(rows):
    """[(text, windows)] the distinct member sets in `rows` (one source), most
    common first. HAFS members are written config+lead (hours), WoFS m00-m17."""
    seen = {}
    for (case, end, init), g in rows.groupby(["case", "window_end", "ens_init"]):
        names = g["members"].iloc[0].split(";") if len(g) else []
        if names and names[0].startswith("m"):
            text = (names[0] if len(names) == 1
                    else f"{names[0]}-{names[-1]}")
        else:
            by = {}
            for m in names:
                cfg, lead = m.split("+")
                by.setdefault(cfg, []).append(float(lead))
            text = "; ".join(f"{cfg} +" + " +".join(f"{x:g}" for x in sorted(v))
                             + " h" for cfg, v in sorted(by.items()))
        seen[text] = seen.get(text, 0) + 1
    return sorted(seen.items(), key=lambda kv: -kv[1])


def member_panel(ax, d, windows, k):
    """Text panel: the members used and the windows they came from."""
    ax.axis("off")
    lines = [f"Members used (windows with exactly {k} HAFS members):", ""]
    for source in ("wofs", "hfsa", "hfsb"):
        comps = compositions(d[(d["source"] == source)])
        lines.append(LABEL[source] + ":")
        for text, n in comps[:3]:
            lines.append(f"  {text}   ({n} ensembles)")
        if len(comps) > 3:
            lines.append(f"  + {len(comps) - 3} other member sets")
    lines += ["", "HAFS members are cycles, written as config +lead at the",
              "window end; HAFS (A+B) is HFSA and HFSB together.", "",
              f"{len(windows)} windows from "
              f"{windows.index.get_level_values('case').nunique()} deployments"]
    ax.text(0.0, 1.0, "\n".join(lines), transform=ax.transAxes, va="top",
            ha="left", fontsize=7.8, family="monospace", linespacing=1.35)


STYLES = ("full", "presentation")


def plot_full(df, cells, fig_dir, tag, k, dpi=150, log=print, style="full"):
    """rank_full_K<k>: the windows with exactly k pooled HAFS members, native
    bins throughout. `style` "full": member-list panel, titles and notes;
    "presentation": the four histograms only, bare names, no suptitle, cell
    counts, flat line or member information, larger fonts (file name ends
    `_presentation`). [] when no window qualifies."""
    plt = _plt()
    windows = full_windows(df, k)
    if windows.empty:
        log(f"full-ensemble figure: no window has exactly {k} pooled HAFS "
            "members")
        return []
    keep = pd.MultiIndex.from_frame(df[["case", "window_end"]]).isin(
        windows.index)
    d = df[keep & (df["cells"] == cells)]
    d = d[~((d["source"] == "wofs") & (d["n_members"] != WOFS_FULL))]
    pres = style == "presentation"
    if pres:
        plt.rcParams.update({"font.size": 18})
        fig = plt.figure(figsize=(18.0, 5.2))
        gs = fig.add_gridspec(1, 4)
        axes = [fig.add_subplot(gs[0, c]) for c in range(4)]
        for ax, s in zip(axes, SOURCES):
            _draw(ax, d[d["source"] == s], s, DEFAULT_BINS, fontsize=19,
                  plain=True)
        axes[0].set_ylabel("Frequency (%)", fontsize=19)
        fig.tight_layout()
    else:
        fig = plt.figure(figsize=(19.5, 4.2))
        gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.45])
        axes = [fig.add_subplot(gs[0, c]) for c in range(4)]
        for ax, s in zip(axes, SOURCES):
            _draw(ax, d[d["source"] == s], s, DEFAULT_BINS)
        axes[0].set_ylabel("Frequency (%)")
        member_panel(fig.add_subplot(gs[0, 4]), d, windows, k)
        fig.suptitle(f"Rank histograms: windows with a full {k}-member HAFS "
                     "ensemble", fontsize=15)
        fig.text(0.4, -0.02, _note(cells, d), ha="center", fontsize=8.5,
                 color="#555555")
        fig.tight_layout()
    p = Path(fig_dir) / (f"rank_full_K{k}_{cells}{tag}"
                         + ("_presentation" if pres else "") + ".png")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if pres:
        plt.rcdefaults()
    else:        # which windows, for the record (the same for both styles)
        wp = Path(fig_dir) / f"rank_full_K{k}_windows{tag}.csv"
        windows.reset_index()[["case", "window_end"]].to_csv(wp, index=False)
    return [p]


def make_all(csv_dir, fig_dir, res="3km", first_bucket="include",
             cells="either", bins=DEFAULT_BINS,
             only=("all", "storms", "windows", "leads", "full"), dpi=150,
             log=print, trace_mm=DEFAULT_TRACE_MM, full_members=(16,),
             rain_mm=None, styles=("full",)):
    """[Path] of the figures; also writes rank_summary_*.csv beside the counts.
    `rain_mm` reads the counts made with `rank-hist --rain-mm T` instead of the
    `--trace-mm` ones; `styles` are the full-ensemble figure styles."""
    df = load(csv_dir, res, first_bucket, trace_mm, rain_mm)
    if df.empty:
        spin = "_withspinup" if first_bucket == "include" else ""
        raise SystemExit(
            f"rank_hist: no rank_counts_*_{res}{trace_tag(trace_mm, rain_mm)}"
            f"{spin}.csv in {csv_dir}; run `run.py <case> rank-hist"
            + (f" --rain-mm {rain_mm:g}" if rain_mm is not None else
               "" if trace_mm == DEFAULT_TRACE_MM
               else f" --trace-mm {trace_mm:g}")
            + "` first (it writes under data/rank-hist/)"
            + ("" if first_bucket == "include" else ", with --no-spinup"))
    tag = (f"_{res}" + trace_tag(trace_mm, rain_mm)
           + ("_withspinup" if first_bucket == "include" else ""))
    d = df[df["cells"] == cells]
    log(f"Counts : {df['case'].nunique()} deployments, "
        f"{d['window_end'].nunique()} window ends; cells = {cells}; "
        + (f"rain threshold {rain_mm:g} mm" if rain_mm is not None
           else f"trace floor {trace_mm:g} mm"))
    table = summary(d, bins)
    if not table.empty:
        spath = Path(csv_dir) / f"rank_summary_{cells}{tag}.csv"
        table.to_csv(spath, index=False)
        log(table.round(2).to_string(index=False))
        log(f"Wrote {spath}")
    written = []
    for name, fn in (("all", plot_all), ("storms", plot_storms),
                     ("windows", plot_windows), ("leads", plot_leads)):
        if name in only:
            paths = fn(df, cells, fig_dir, tag, bins, dpi)
            written += paths
            log(f"{name:<8} {len(paths):>3} figures")
    if "full" in only:
        for k in full_members:
            paths = []
            for style in styles:
                paths += plot_full(df, cells, fig_dir, tag, k, dpi, log, style)
            written += paths
            log(f"full K={k:<3}{len(paths):>3} figures")
    log(f"\n{len(written)} figures in {fig_dir}")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv-dir", required=True,
                    help="folder with the rank_counts_*.csv (data/rank-hist)")
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--res", default="3km", help="resolution label in names")
    ap.add_argument("--cells", choices=CELL_SETS, default="either",
                    help="cells counted: either (default; unbiased), forecast "
                         "(biased low, a sensitivity set), all")
    ap.add_argument("--trace-mm", type=float, default=DEFAULT_TRACE_MM,
                    help="which counts to read: the floor they were made with "
                         "(default 0.1; 0 reads the _notrace files)")
    ap.add_argument("--rain-mm", type=float, nargs="+", default=None,
                    metavar="T", help="read the counts made with `rank-hist "
                    "--rain-mm T` (files _rain<T>), one set of figures per T; "
                    "thresholds with no counts are skipped")
    ap.add_argument("--styles", nargs="+", choices=STYLES, default=["full"],
                    help="style of the full-ensemble figure: full (as before) "
                    "and/or presentation (names only, larger fonts, no "
                    "suptitle, counts, flat line or member list)")
    ap.add_argument("--first-bucket", choices=("exclude", "include"),
                    default="include",
                    help="read the _withspinup counts (default) or the plain ones")
    ap.add_argument("--bins", type=int, default=DEFAULT_BINS,
                    help="relative-rank bins when member counts differ")
    ap.add_argument("--full-members", type=int, nargs="+", default=[16],
                    metavar="K", help="pooled HAFS member counts for the "
                    "full-ensemble figure, one figure each (default 16; 18 "
                    "with the 0-3 h cycle)")
    ap.add_argument("--only", nargs="+", default=None,
                    choices=("all", "storms", "windows", "leads", "full"),
                    help="default: all of them")
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args(argv)
    kw = {"only": tuple(a.only)} if a.only else {}
    for t in (a.rain_mm or [None]):
        try:
            make_all(a.csv_dir, a.fig_dir, a.res, a.first_bucket, a.cells,
                     a.bins, dpi=a.dpi, trace_mm=a.trace_mm,
                     full_members=tuple(a.full_members), rain_mm=t,
                     styles=tuple(a.styles), **kw)
        except SystemExit as err:
            if t is None:
                raise
            print(f"skipped {t:g} mm: {err}")


if __name__ == "__main__":
    main(sys.argv[1:])
