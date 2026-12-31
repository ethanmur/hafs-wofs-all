"""Figures of the Fractions Skill Score from the sums `run.py <case> run-fss` wrote.

    python analysis/fss_plots.py --csv-dir $ROOT/data/grid-stat-fss \\
        --fig-dir $ROOT/figures/fraction-skill-score [--res-km 3] [--max-cells 61]

Pools every case (minus pool_stats.EXCLUDED_CASES) by summing, writes the pooled
tables next to the inputs (fss_pooled_all_<res>.csv, fss_pooled_by_lead_<res>.csv,
with FSS, the useful bar, the random reference and the skill score), and draws, for
each threshold kind (`mm`: the POD ladder in mm per 3 h; `pct`: percentiles of each
field in each window) and each source (WoFS, HAFS = HFSA + HFSB, HFSA, HFSB):

  fss_heatmap_<source>_<kind>.png     FSS in a threshold x block-size grid, printed in
                                      each box and shaded; a star where FSS is above
                                      the random reference, a square where it is above
                                      the useful bar (0.5 + o / 2)
  fss_skill_<source>_<kind>.png       the same grid shaded and printed by the skill
                                      score (FSS - random) / (1 - random)
  fss_counts_{either,both}_<source>_<kind>.png
                                      how many blocks were compared: those with an
                                      event in either field / in both (sums over
                                      windows, members and cycles)
  fss_diff_<A>_minus_<B>_<kind>.png   differences of FSS between sources
  fss_curves_<source>_<kind>.png      FSS against block size, a panel per threshold,
                                      with the random reference (dotted) and the
                                      useful bar (dashed)
  fss_curves_compare_<kind>.png       the same with the four sources overlaid
  fss_skillful_scale_<kind>.png       the smallest block size above the random
                                      reference / the useful bar, by threshold
  fss_lead_<kind>.png                 FSS against lead time at a few scales

Boxes whose pooled sample has fewer than MIN_EVENTS blocks with an observed event
are grey and unlabelled (the score would be noise); lines skip such points.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fss
from rank_hist import COLOR

SOURCES = ("wofs", "hafs", "hfsa", "hfsb")
LABEL = {"wofs": "WoFS (typical member)", "hafs": "HAFS (HFSA + HFSB)",
         "hfsa": "HFSA", "hfsb": "HFSB"}
SHORT = {"wofs": "WoFS", "hafs": "HAFS", "hfsa": "HFSA", "hfsb": "HFSB"}
KIND_TEXT = {"mm": "fixed rain thresholds (mm per 3 h)",
             "pct": "percentile thresholds (per field and window)"}
MIN_EVENTS = 200
DIFF_PAIRS = (("wofs", "hafs"), ("wofs", "hfsa"), ("wofs", "hfsb"),
              ("hfsb", "hfsa"))
LEAD_SCALES = (3, 11, 31)
LEAD_THRESH = {"mm": (1.0, 5.0, 25.0), "pct": (90.0, 95.0)}
BLUE, ORANGE = "#0072B2", "#E69F00"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _diverging():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_orange",
                                             [BLUE, "#F7F7F7", ORANGE])


def human(n):
    n = float(n)
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            return f"{n / div:.3g}{suf}"
    return f"{n:.0f}"


# =============================================================================
# Tables
# =============================================================================

def grid(p, source, kind, value, cells):
    """Pivot (thresholds x block sizes) of `value`, thresholds ascending."""
    d = p[(p["source"] == source) & (p["thresh_type"] == kind)
          & p["cells"].isin(cells)]
    return d.pivot(index="thresh", columns="cells", values=value).sort_index()


def row_labels(p, source, kind, thresholds):
    if kind == "mm":
        return [f"{t:g}" for t in thresholds]
    d = p[(p["source"] == source) & (p["thresh_type"] == kind)
          & (p["cells"] == p["cells"].min())].set_index("thresh")
    out = []
    for t in thresholds:
        mm = d["thr_o_mean"].get(t, np.nan)
        out.append(f"P{t:g}\n(obs ~{mm:.1f} mm)" if np.isfinite(mm) else f"P{t:g}")
    return out


def column_labels(cells, res_km):
    return [f"{a}x{a}\n{a * res_km:g} km" for a in cells]


# =============================================================================
# The grid drawing
# =============================================================================

def draw_grid(ax, M, ok, text, cmap, norm, xlabels, ylabels, light_above=None,
              star=None, square=None, cbar_label=""):
    """Shade M (rows = thresholds bottom to top, columns = block sizes), print
    `text[i][j]` in each box, grey the boxes where `ok` is false, put a star /
    square where those boolean arrays are true."""
    nr, nc = M.shape
    shown = np.ma.masked_where(~ok | ~np.isfinite(M), M)
    mesh = ax.pcolormesh(np.arange(nc + 1), np.arange(nr + 1), shown, cmap=cmap,
                         norm=norm, edgecolors="white", linewidth=1.0)
    for i in range(nr):
        for j in range(nc):
            if not ok[i, j] or not np.isfinite(M[i, j]):
                ax.add_patch(_rect(j, i, "#E3E3E3"))
                ax.text(j + 0.5, i + 0.5, "-", ha="center", va="center",
                        fontsize=8, color="#888888")
                continue
            v = float(norm(M[i, j]))
            dark = v < 0.15 if light_above == -1 else v < (
                0.62 if light_above is None else light_above)
            col = "white" if dark else "black"
            ax.text(j + 0.5, i + 0.5, text[i][j], ha="center", va="center",
                    fontsize=8.5, color=col)
            if star is not None and star[i, j]:
                ax.plot(j + 0.82, i + 0.80, marker="*", ms=8, color=col, ls="none")
            if square is not None and square[i, j]:
                ax.plot(j + 0.17, i + 0.80, marker="s", ms=4.5, color=col, ls="none")
    ax.set_xticks(np.arange(nc) + 0.5)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_yticks(np.arange(nr) + 0.5)
    ax.set_yticklabels(ylabels, fontsize=8.5)
    ax.set_xlim(0, nc)
    ax.set_ylim(0, nr)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return mesh


def _rect(j, i, color):
    from matplotlib.patches import Rectangle
    return Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", lw=1.0)


def _size(nr, nc):
    return (max(6.5, 0.78 * nc + 3.2), max(3.6, 0.55 * nr + 2.2))


def _finish(fig, mesh, ax, label, path, dpi):
    cb = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(label)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    _plt().close(fig)
    return path


def _prepare(p, source, kind, cells):
    fss_g = grid(p, source, kind, "fss", cells)
    cols = list(fss_g.columns)
    thr = list(fss_g.index)

    def g(name):
        return grid(p, source, kind, name, cols).reindex(index=thr, columns=cols)
    return thr, cols, g


def heatmap(p, source, kind, cells, res_km, fig_dir, tag, dpi=150):
    from matplotlib.colors import Normalize
    plt = _plt()
    thr, cols, g = _prepare(p, source, kind, cells)
    F, R, U = g("fss").to_numpy(), g("fss_random").to_numpy(), g("fss_useful").to_numpy()
    ok = g("n_obs_ev").to_numpy() >= MIN_EVENTS
    fig, ax = plt.subplots(figsize=_size(len(thr), len(cols)))
    text = [[f"{F[i, j]:.2f}" if np.isfinite(F[i, j]) else ""
             for j in range(len(cols))] for i in range(len(thr))]
    mesh = draw_grid(ax, F, ok, text, "cividis", Normalize(0, 1),
                     column_labels(cols, res_km), row_labels(p, source, kind, thr),
                     star=F > R, square=F > U)
    ax.set_xlabel("neighborhood (block of a x a grid cells)")
    ax.set_ylabel("threshold (mm per 3 h)" if kind == "mm"
                  else "percentile of the field")
    ax.set_title(f"{LABEL[source]}: fractions skill score, {KIND_TEXT[kind]}",
                 fontsize=10.5, loc="left")
    ax.text(0.0, -0.20 - 0.01 * len(cols) / 5, "*  above the random-forecast "
            "reference     ■  above the useful bar (0.5 + o/2)     grey: fewer than "
            f"{MIN_EVENTS} blocks with an observed event", transform=ax.transAxes,
            fontsize=8, va="top")
    return _finish(fig, mesh, ax, "FSS", Path(fig_dir) / f"fss_heatmap_{source}_{kind}{tag}.png", dpi)


def skill_heatmap(p, source, kind, cells, res_km, fig_dir, tag, dpi=150):
    from matplotlib.colors import TwoSlopeNorm
    plt = _plt()
    thr, cols, g = _prepare(p, source, kind, cells)
    S = g("skill").to_numpy()
    ok = g("n_obs_ev").to_numpy() >= MIN_EVENTS
    fig, ax = plt.subplots(figsize=_size(len(thr), len(cols)))
    text = [[f"{S[i, j]:+.2f}" if np.isfinite(S[i, j]) else ""
             for j in range(len(cols))] for i in range(len(thr))]
    mesh = draw_grid(ax, np.clip(S, -1, 1), ok, text, _diverging(),
                     TwoSlopeNorm(0, -1, 1), column_labels(cols, res_km),
                     row_labels(p, source, kind, thr), light_above=-1)
    ax.set_xlabel("neighborhood (block of a x a grid cells)")
    ax.set_ylabel("threshold (mm per 3 h)" if kind == "mm"
                  else "percentile of the field")
    ax.set_title(f"{LABEL[source]}: skill over a random forecast, "
                 f"{KIND_TEXT[kind]}", fontsize=10.5, loc="left")
    ax.text(0.0, -0.20 - 0.01 * len(cols) / 5, "(FSS - FSS_random) / (1 - FSS_random);"
            " 0 = no better than scattering the same rain at random, 1 = perfect",
            transform=ax.transAxes, fontsize=8, va="top")
    return _finish(fig, mesh, ax, "skill", Path(fig_dir) / f"fss_skill_{source}_{kind}{tag}.png", dpi)


def counts(p, source, kind, cells, res_km, fig_dir, tag, which, dpi=150):
    from matplotlib.colors import LogNorm
    plt = _plt()
    col = {"either": "n_either", "both": "n_both"}[which]
    thr, cols, g = _prepare(p, source, kind, cells)
    N = g(col).to_numpy()
    ok = np.ones(N.shape, bool)
    fig, ax = plt.subplots(figsize=_size(len(thr), len(cols)))
    vmax = max(np.nanmax(N), 10)
    text = [[human(N[i, j]) if np.isfinite(N[i, j]) else ""
             for j in range(len(cols))] for i in range(len(thr))]
    show = np.where(N > 0, N, np.nan)
    mesh = draw_grid(ax, show, ok, text, "cividis", LogNorm(1, vmax),
                     column_labels(cols, res_km), row_labels(p, source, kind, thr),
                     light_above=0.55)
    ax.set_xlabel("neighborhood (block of a x a grid cells)")
    ax.set_ylabel("threshold (mm per 3 h)" if kind == "mm"
                  else "percentile of the field")
    what = ("with an event in the forecast or the observation" if which == "either"
            else "with an event in both the forecast and the observation")
    ax.set_title(f"{LABEL[source]}: blocks compared {what}\n{KIND_TEXT[kind]}",
                 fontsize=10, loc="left")
    return _finish(fig, mesh, ax, "blocks (sum over windows, members, cycles)",
                   Path(fig_dir) / f"fss_counts_{which}_{source}_{kind}{tag}.png", dpi)


def difference(p, a, b, kind, cells, res_km, fig_dir, tag, dpi=150):
    from matplotlib.colors import TwoSlopeNorm
    plt = _plt()
    thr, cols, ga = _prepare(p, a, kind, cells)
    gb = grid(p, b, kind, "fss", cols).reindex(index=thr, columns=cols)
    D = ga("fss").to_numpy() - gb.to_numpy()
    okb = grid(p, b, kind, "n_obs_ev", cols).reindex(index=thr, columns=cols)
    ok = (ga("n_obs_ev").to_numpy() >= MIN_EVENTS) & (okb.to_numpy() >= MIN_EVENTS)
    vmax = max(0.05, np.ceil(np.nanmax(np.abs(np.where(ok, D, np.nan)))
                             * 20) / 20) if ok.any() else 0.05
    fig, ax = plt.subplots(figsize=_size(len(thr), len(cols)))
    text = [[f"{D[i, j]:+.2f}" if np.isfinite(D[i, j]) else ""
             for j in range(len(cols))] for i in range(len(thr))]
    mesh = draw_grid(ax, D, ok, text, _diverging(), TwoSlopeNorm(0, -vmax, vmax),
                     column_labels(cols, res_km), row_labels(p, a, kind, thr),
                     light_above=-1)
    ax.set_xlabel("neighborhood (block of a x a grid cells)")
    ax.set_ylabel("threshold (mm per 3 h)" if kind == "mm"
                  else "percentile of the field")
    ax.set_title(f"FSS: {SHORT[a]} minus {SHORT[b]}, {KIND_TEXT[kind]}",
                 fontsize=10.5, loc="left")
    ax.text(0.0, -0.20 - 0.01 * len(cols) / 5, f"orange: {SHORT[a]} better; blue: "
            f"{SHORT[b]} better. No uncertainty is shown.", transform=ax.transAxes,
            fontsize=8, va="top")
    return _finish(fig, mesh, ax, f"FSS({SHORT[a]}) - FSS({SHORT[b]})",
                   Path(fig_dir) / f"fss_diff_{a}_minus_{b}_{kind}{tag}.png", dpi)


# =============================================================================
# Lines
# =============================================================================

def _xaxis(ax, cells, res_km):
    ax.set_xscale("log")
    ax.set_xticks(cells)
    ax.set_xticklabels([str(c) for c in cells], fontsize=7)
    ax.minorticks_off()
    ax.set_xlim(min(cells) * 0.85, max(cells) * 1.18)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)


def _panel_grid(n):
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    return rows, cols


def _thr_title(kind, t, p, source):
    if kind == "mm":
        return f">= {t:g} mm"
    d = p[(p["source"] == source) & (p["thresh_type"] == "pct")
          & (p["thresh"] == t) & (p["cells"] == p["cells"].min())]
    mm = d["thr_o_mean"].iloc[0] if len(d) else np.nan
    return f"P{t:g} (obs ~{mm:.1f} mm)" if np.isfinite(mm) else f"P{t:g}"


def curves(p, source, kind, cells, res_km, fig_dir, tag, dpi=150):
    plt = _plt()
    d = p[(p["source"] == source) & (p["thresh_type"] == kind)
          & p["cells"].isin(cells)]
    thr = sorted(d["thresh"].unique())
    rows, ncols = _panel_grid(len(thr))
    fig, axes = plt.subplots(rows, ncols, figsize=(3.3 * ncols, 2.7 * rows),
                             squeeze=False, sharey=True)
    for ax, t in zip(axes.ravel(), thr):
        s = d[d["thresh"] == t].sort_values("cells")
        ok = s["n_obs_ev"] >= MIN_EVENTS
        ax.plot(s["cells"], s["fss_useful"], ls="--", color="#777777", lw=1.2,
                label="useful bar")
        ax.plot(s["cells"], s["fss_random"], ls=":", color="black", lw=1.4,
                label="random forecast")
        ax.plot(s["cells"][ok], s["fss"][ok], "-o", color=COLOR[source], ms=3.5,
                lw=1.8, label=SHORT[source])
        _xaxis(ax, list(s["cells"]), res_km)
        ax.set_title(_thr_title(kind, t, p, source), fontsize=9)
    for ax in axes.ravel()[len(thr):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("block size a (cells)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("FSS")
    axes.ravel()[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{LABEL[source]}: FSS against neighborhood size, "
                 f"{KIND_TEXT[kind]}  (1 cell = {res_km:g} km)", fontsize=10.5, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(fig_dir) / f"fss_curves_{source}_{kind}{tag}.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


def curves_compare(p, kind, cells, res_km, fig_dir, tag, dpi=150):
    plt = _plt()
    d = p[(p["thresh_type"] == kind) & p["cells"].isin(cells)]
    thr = sorted(d["thresh"].unique())
    rows, ncols = _panel_grid(len(thr))
    fig, axes = plt.subplots(rows, ncols, figsize=(3.3 * ncols, 2.7 * rows),
                             squeeze=False, sharey=True)
    for ax, t in zip(axes.ravel(), thr):
        for source in SOURCES:
            s = d[(d["source"] == source) & (d["thresh"] == t)].sort_values("cells")
            s = s[s["n_obs_ev"] >= MIN_EVENTS]
            ax.plot(s["cells"], s["fss"], "-o", ms=3, lw=1.7, color=COLOR[source],
                    label=SHORT[source])
        _xaxis(ax, sorted(d["cells"].unique()), res_km)
        ax.set_title(_thr_title(kind, t, p, "wofs"), fontsize=9)
    for ax in axes.ravel()[len(thr):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("block size a (cells)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("FSS")
    axes.ravel()[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"FSS against neighborhood size, four sources, {KIND_TEXT[kind]}"
                 f"  (1 cell = {res_km:g} km)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(fig_dir) / f"fss_curves_compare_{kind}{tag}.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


def smallest_skilful(d, ref):
    """{threshold: smallest block size whose FSS beats column `ref` (NaN: none)}."""
    out = {}
    for t, s in d.groupby("thresh"):
        s = s.sort_values("cells")
        s = s[s["n_obs_ev"] >= MIN_EVENTS]
        hit = s[s["fss"] > s[ref]]
        out[t] = float(hit["cells"].iloc[0]) if len(hit) else np.nan
    return pd.Series(out).sort_index()


def skilful_scale(p, kind, cells, res_km, fig_dir, tag, dpi=150):
    plt = _plt()
    d = p[(p["thresh_type"] == kind) & p["cells"].isin(cells)]
    cs = sorted(d["cells"].unique())
    top = len(cs)
    pos = {c: i for i, c in enumerate(cs)}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, ref, title in ((axes[0], "fss_random", "above the random-forecast reference"),
                           (axes[1], "fss_useful", "above the useful bar (0.5 + o/2)")):
        for k, source in enumerate(SOURCES):
            sc = smallest_skilful(d[d["source"] == source], ref)
            x = np.arange(len(sc)) + (k - 1.5) * 0.06
            y = np.array([pos.get(v, top) if np.isfinite(v) else top for v in sc])
            ax.plot(x, y, "-o", color=COLOR[source], ms=5, lw=1.6, label=SHORT[source])
        ax.set_xticks(np.arange(len(sc)))
        ax.set_xticklabels([f"{t:g}" if kind == "mm" else f"P{t:g}"
                            for t in sc.index], fontsize=8)
        ax.set_xlabel("threshold (mm per 3 h)" if kind == "mm" else "percentile")
        ax.set_title(f"smallest block size {title}", fontsize=9.5, loc="left")
        ax.grid(alpha=0.25)
    axes[0].set_yticks(range(top + 1))
    axes[0].set_yticklabels([f"{c}  ({c * res_km:g} km)" for c in cs]
                            + [f"none up to {cs[-1]}"], fontsize=8)
    axes[0].set_ylabel("block size a (cells)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Smallest skilful neighborhood, {KIND_TEXT[kind]}", fontsize=10.5,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = Path(fig_dir) / f"fss_skillful_scale_{kind}{tag}.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


def lead_plot(pl, kind, res_km, fig_dir, tag, dpi=150, scales=LEAD_SCALES):
    plt = _plt()
    thr = [t for t in LEAD_THRESH[kind] if (pl["thresh"] == t).any()]
    scales = [a for a in scales if (pl["cells"] == a).any()]
    if not thr or not scales:
        return None
    fig, axes = plt.subplots(len(scales), len(thr),
                             figsize=(3.6 * len(thr), 2.7 * len(scales)),
                             squeeze=False, sharey=True)
    for i, a in enumerate(scales):
        for j, t in enumerate(thr):
            ax = axes[i, j]
            for source in SOURCES:
                s = pl[(pl["source"] == source) & (pl["thresh_type"] == kind)
                       & (pl["thresh"] == t) & (pl["cells"] == a)]
                s = s[s["n_obs_ev"] >= MIN_EVENTS].sort_values("lead_h")
                ax.plot(s["lead_h"], s["fss"], "-o", ms=2.8, lw=1.4,
                        color=COLOR[source], label=SHORT[source])
            ax.grid(alpha=0.25)
            ax.set_ylim(0, 1.02)
            if i == 0:
                ax.set_title(f">= {t:g} mm" if kind == "mm" else f"P{t:g}",
                             fontsize=9.5)
            if i == len(scales) - 1:
                ax.set_xlabel("lead time (h)", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{a}x{a} ({a * res_km:g} km)\nFSS", fontsize=8.5)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"FSS against lead time, {KIND_TEXT[kind]}", fontsize=10.5, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(fig_dir) / f"fss_lead_{kind}{tag}.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


# =============================================================================
# Driver
# =============================================================================

def make_all(csv_dir, fig_dir, res_km=3.0, max_cells=61, kinds=("mm", "pct"),
             dpi=150, log=print, exclude=None):
    """Pool, write the pooled tables, draw every figure; returns the figure paths."""
    df = fss.load_counts(csv_dir, exclude)
    tag = f"_{res_km:g}km"
    df = df[df["cells"] <= max_cells]
    pooled = fss.pool(df)
    by_lead = fss.pool(df, by_lead=True)
    out_csv = Path(csv_dir)
    pooled.to_csv(out_csv / f"fss_pooled_all{tag}.csv", index=False)
    by_lead.to_csv(out_csv / f"fss_pooled_by_lead{tag}.csv", index=False)
    log(f"Pooled {df['case'].nunique()} cases -> {out_csv}/fss_pooled_all{tag}.csv "
        "and fss_pooled_by_lead" + tag + ".csv")
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    cells = sorted(df["cells"].unique())
    paths = []
    for kind in kinds:
        if not (pooled["thresh_type"] == kind).any():
            log(f"no {kind} thresholds in the sums; skipped")
            continue
        for source in SOURCES:
            paths += [heatmap(pooled, source, kind, cells, res_km, fig_dir, tag, dpi),
                      skill_heatmap(pooled, source, kind, cells, res_km, fig_dir, tag, dpi),
                      counts(pooled, source, kind, cells, res_km, fig_dir, tag,
                             "either", dpi),
                      counts(pooled, source, kind, cells, res_km, fig_dir, tag,
                             "both", dpi),
                      curves(pooled, source, kind, cells, res_km, fig_dir, tag, dpi)]
        for a, b in DIFF_PAIRS:
            paths.append(difference(pooled, a, b, kind, cells, res_km, fig_dir, tag, dpi))
        paths += [curves_compare(pooled, kind, cells, res_km, fig_dir, tag, dpi),
                  skilful_scale(pooled, kind, cells, res_km, fig_dir, tag, dpi),
                  lead_plot(by_lead, kind, res_km, fig_dir, tag, dpi)]
    paths = [p for p in paths if p]
    for p in paths:
        log(f"  {p}")
    log(f"{len(paths)} figures in {fig_dir}")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv-dir", required=True,
                    help="folder with the fss_counts_*.csv (data/grid-stat-fss)")
    ap.add_argument("--fig-dir", required=True,
                    help="figure folder (figures/fraction-skill-score)")
    ap.add_argument("--res-km", type=float, default=3.0)
    ap.add_argument("--max-cells", type=int, default=61,
                    help="largest block size drawn, in cells (default 61)")
    ap.add_argument("--kinds", nargs="+", default=["mm", "pct"],
                    choices=("mm", "pct"))
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args(argv)
    make_all(a.csv_dir, a.fig_dir, a.res_km, a.max_cells, tuple(a.kinds), a.dpi)


if __name__ == "__main__":
    main()
