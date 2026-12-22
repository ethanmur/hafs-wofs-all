"""Categorical and continuous score figures from the pooled tables (plan F).

    python analysis/plot_stats.py --pooled-dir data/grid-stat/csvs_pooled
        --fig-dir figures/stats-categorical-continuous [--tag _3km]
        [--only lead thresh perf] [--dpi 150] [--max-thresh 75]
        [--errorbars both|with|without] [--sample-set matched|all|both]

Reads the bootstrap tables bootstrap_stats.py wrote and draws one figure per
score and partition, never everything at once. Plain matplotlib: runs on a
laptop or on Orion, no MET and no map libraries.

Inputs (tag _3km), from bootstrap_stats.py --level all. Sample set "matched"
(the models on the same windows, the fair comparison):
    boot_all_{ctc,sl1l2}_3km_matched_fixed.csv            lead curves
    boot_all_{ctc,sl1l2}_3km_matched_leads.csv            lead 6 h, head to head
    boot_all_{ctc,sl1l2}_3km_matched_windows_allleads.csv all leads summed
Sample set "all" (every available window of each model; the models see different
windows, so it is not a fair comparison but shows the whole sample; figure names
gain _allwindows):
    boot_all_{ctc,sl1l2}_3km.csv                          lead curves, lead 6 h
    boot_all_{ctc,sl1l2}_3km_allleads.csv                 all leads summed

The HAFS 0-3 h bucket is included by default (--first-bucket include): every
table ending above is read with _withspinup added and the figure names gain it.
The fixed lead curves use the standard windows (*_matched_fixed_withspinup);
--fixed-set spinup draws them from *_matched_fixed-spinup_withspinup instead.
--first-bucket exclude reads and writes the plain names.

Scores: ETS, CSI, frequency bias, POD, success ratio (1 - FAR) and RMSE, each
with its 95 % window-bootstrap band.

  lead_<score>_model-<m>_...      score vs lead, one line per threshold
  lead_<score>_thresh-<t>mm_...   score vs lead, one line per model
  thresh_<score>_<sample>_...     score vs threshold, one line per model, at
                                  lead 6 h (lead6) or all leads summed (allleads)
  lead_rmse_*, rmse_<sample>_...  RMSE has no threshold: all cells and wet cells
  perfdiag_model-<m>_<sample>_...  performance diagrams: POD vs success ratio
  perfdiag_thresh-<t>mm_...        with CSI contours and bias lines; shapes are
  perfdiag_all_...                 models, colours thresholds

Ensembles: `--ensemble-mean true` and `--ensemble-pmmean true` (default false)
add the ensemble mean / probability-matched mean of WoFS, HFSA, HFSB and the
pooled HAFS (dashed / dotted lines, one marker shape each) from the sources
build-ensembles + grid-stat + parse-stat + pool_stats + bootstrap_stats made;
`--all-members false` (default true) leaves the single members out so the
ensembles can be compared on their own. Names gain _ensmean, _enspmm, _nomembers.
The HAFS ensembles are lagged cycles labelled by their youngest cycle's lead.

`--errorbars` picks the two sets of figures: `with` draws the 95 % window-bootstrap
bands, crosses and error bars (written to <fig-dir>/with-errorbars/, names gain
_errorbars); `without` draws the same figures with none of them
(<fig-dir>/no-errorbars/, names gain _noerrorbars); `both` writes both
sets; the default is `without` (no error bars). `--no-bands` is the old spelling of `--errorbars without`, kept without the
subfolder and name suffix. `--max-thresh` (default 75 mm) drops the thinner, noisier thresholds above it.
The per-model figures of a score share one y range, set from the largest values
across the models, so they compare at a glance.

Markers are hollow where the threshold has fewer than MIN_EVENTS observed-event
cells (a score from a handful of cells is noise). Colours are Okabe-Ito for the
models and viridis for the thresholds: neither pairs red with green.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ens_sources as es

MIN_EVENTS = 1000
# Set by make_all for one run: draw the bootstrap bands, and the highest
# threshold (mm) plotted (None: all).
SETTINGS = {"bands": True, "max_thresh": None, "models": None}
MODELS = ("hfsa", "hfsb", "wofs")                    # the single members
# Ensemble products (build-ensembles): same family colours, a dashed (mean) or
# dotted (probability-matched mean) line, and one marker shape per source.
ENSEMBLE_MODELS = {
    "mean": ("hfsamean", "hfsbmean", "wofsmean", "hafsmean"),
    "pmm": ("hfsapmm", "hfsbpmm", "wofspmm", "hafspmm"),
}
LABEL = {"hfsa": "HFSA", "hfsb": "HFSB", "wofs": "WoFS"}
LABEL.update({s: es.label(s) for s in es.SOURCES})
_FAMILY_COLOR = {"hfsa": "#0072B2", "hfsb": "#E69F00", "wofs": "#222222",
                 "hafs": "#009E73"}          # Okabe-Ito blue, orange, black,
COLOR = {m: _FAMILY_COLOR[m] for m in MODELS}      # bluish green (no red)
COLOR.update({s: _FAMILY_COLOR[es.split(s)[0]] for s in es.SOURCES})
MARKER = {"hfsa": "D", "hfsb": "s", "wofs": "o",
          "hfsamean": "P", "hfsbmean": "X", "wofsmean": "*", "hafsmean": "^",
          "hfsapmm": "p", "hfsbpmm": "h", "wofspmm": "8", "hafspmm": "v"}
LINESTYLE = {m: "-" for m in MODELS}
LINESTYLE.update({s: "--" if s.endswith("mean") else ":" for s in es.SOURCES})


def active():
    """The sources drawn by the current run (members and/or ensembles)."""
    return tuple(SETTINGS["models"] or MODELS)


def choose_models(all_members=True, ensemble_mean=False,
                  ensemble_pmmean=False):
    """The sources the three plot flags select, members first."""
    models = (MODELS if all_members else ())
    if ensemble_mean:
        models += ENSEMBLE_MODELS["mean"]
    if ensemble_pmmean:
        models += ENSEMBLE_MODELS["pmm"]
    return models


def models_suffix(all_members=True, ensemble_mean=False, ensemble_pmmean=False):
    """File-name ending for a non-default model choice ("" by default)."""
    parts = ([] if all_members else ["nomembers"]) \
        + (["ensmean"] if ensemble_mean else []) \
        + (["enspmm"] if ensemble_pmmean else [])
    return "_" + "-".join(parts) if parts else ""
CELLS = {"all": "all cells", "wet": "wet cells"}

SCORES = {                                  # key: (axis label, table)
    "ets": ("ETS", "ctc"), "csi": ("CSI", "ctc"),
    "fbias": ("Frequency bias", "ctc"), "pod": ("POD", "ctc"),
    "sr": ("Success ratio (1 - FAR)", "ctc"),
}
# key: (table file ending, description). "matched" compares the models on the
# same windows (fair); "all" uses every available window of each model, so the
# models see different windows (not a fair comparison, but the whole sample).
SAMPLE_SETS = {
    "matched": {
        "fixed": ("_matched_fixed", "fixed windows"),
        "lead6": ("_matched_leads", "lead 6 h, same windows"),
        "allleads": ("_matched_windows_allleads", "all leads summed, matched "
                     "windows"),
    },
    "all": {
        "fixed": ("", "all available windows"),
        "lead6": ("", "lead 6 h, all available windows"),
        "allleads": ("_allleads", "all leads summed, all available windows"),
    },
}
SAMPLES = dict(SAMPLE_SETS["matched"])       # the set in use; make_all sets it


def spinup_samples(samples, fixed_set="standard"):
    """The samples for tables pooled with --first-bucket include: every file
    ending gains _withspinup. The fixed-lead curves keep the standard windows
    (HAFS leads 6 ... 48) unless `fixed_set` is "spinup": the other window
    family (leads 3, 9 ... 51; --matched fixed-spinup), which has a 0-3 h point
    but far fewer windows."""
    out = {k: (e + "_withspinup", d) for k, (e, d) in samples.items()}
    if "_matched_fixed" not in samples["fixed"][0]:
        out["fixed"] = (out["fixed"][0],
                        "all available windows, with the HAFS 0-3 h bucket")
    elif fixed_set == "spinup":
        out["fixed"] = ("_matched_fixed-spinup_withspinup",
                        "fixed windows, with the HAFS 0-3 h bucket")
    return out


# =============================================================================
# Data
# =============================================================================

def add_sr(df):
    """Success ratio = 1 - FAR; its interval is the FAR interval flipped."""
    df = df.copy()
    df["sr"], df["sr_lo"], df["sr_hi"] = 1 - df["far"], 1 - df["far_hi"], \
        1 - df["far_lo"]
    return df


def load(pooled_dir, tag):
    """{(sample, line type): DataFrame} for the tables that exist."""
    out = {}
    for sample, (ending, _) in SAMPLES.items():
        for lt in ("ctc", "sl1l2"):
            path = Path(pooled_dir) / f"boot_all_{lt}{tag}{ending}.csv"
            if path.exists():
                df = pd.read_csv(path)
                out[(sample, lt)] = add_sr(df) if lt == "ctc" else df
    return out


def thresholds(df):
    """The thresholds to draw, up to SETTINGS["max_thresh"]."""
    cap = SETTINGS["max_thresh"]
    return sorted(t for t in df["thresh_mm"].unique()
                  if cap is None or t <= cap)


def threshold_colors(values):
    """One colour per threshold, stable across figures (viridis)."""
    cmap = plt.get_cmap("viridis")
    pos = np.linspace(0.05, 0.92, len(values))
    return {t: cmap(p) for t, p in zip(values, pos)}


def _fmt_t(t):
    return f"{t:g}"


def _windows_note(df, what):
    """Footnote: the sample and how many windows (a range when models or leads
    differ), whether bands are drawn, and that WoFS pools its members."""
    d = df[df["obs_events"] >= MIN_EVENTS] if "obs_events" in df else df
    d = d if len(d) else df
    lo, hi = int(d["n_windows"].min()), int(d["n_windows"].max())
    n = f"{lo}" if lo == hi else f"{lo}-{hi}"
    band = "; 95 % window-bootstrap band" if SETTINGS["bands"] else ""
    ens = ("; dashed = ensemble mean, dotted = probability-matched mean; HAFS "
           "ensembles are lagged cycles, at the youngest cycle's lead"
           if any(es.is_ensemble(m) for m in active()) else "")
    return f"{what}; {n} windows{band}; WoFS pools its members{ens}"


# =============================================================================
# Drawing helpers
# =============================================================================

def _style(ax):
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _line(ax, x, y, lo, hi, color, label=None, ls="-", marker="o",
          thin=None, band=True):
    """A line with markers and a band. `thin` is a boolean array: those points
    get hollow markers and no band."""
    x, y, lo, hi = (np.asarray(v, float) for v in (x, y, lo, hi))
    thin = np.zeros(len(x), bool) if thin is None else np.asarray(thin, bool)
    ax.plot(x, y, color=color, ls=ls, lw=1.6, label=label, zorder=3)
    solid = ~thin & np.isfinite(y)
    ax.plot(x[solid], y[solid], ls="none", marker=marker, ms=5, color=color,
            zorder=4)
    ax.plot(x[thin & np.isfinite(y)], y[thin & np.isfinite(y)], ls="none",
            marker=marker, ms=5, mfc="white", mec=color, zorder=4)
    if band and SETTINGS["bands"]:
        ok = ~thin & np.isfinite(lo) & np.isfinite(hi)
        ax.fill_between(x, np.where(ok, lo, np.nan), np.where(ok, hi, np.nan),
                        color=color, alpha=0.11, lw=0, zorder=2)


def _finish(fig, ax, path, title, note, score=None, legend=True,
            legend_title=None, handles=None, dpi=150, ylim=None):
    ax.set_title(title, fontsize=11, loc="left")
    fig.text(0.01, 0.01, note, fontsize=7, color="#555555", ha="left",
             va="bottom")
    if score == "fbias":
        ax.axhline(1.0, color="#888888", lw=0.9, ls="--", zorder=1)
    elif score in ("ets", "csi", "pod", "sr"):
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0.0) if lo < 0.02 else lo, min(max(hi, 0.05), 1.0))
    if ylim is not None:
        ax.set_ylim(*ylim)
    if legend:
        if handles is None:
            ax.legend(title=legend_title, fontsize=8, title_fontsize=8,
                      loc="center left", bbox_to_anchor=(1.01, 0.5),
                      frameon=False)
        else:
            ax.legend(handles=handles, title=legend_title, fontsize=8,
                      title_fontsize=8, loc="center left",
                      bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.subplots_adjust(left=0.1, right=0.76, bottom=0.17, top=0.9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def lock_ylims(df, scores, ts=None):
    """{score: (low, high)}: one y range per score across all models (and
    thresholds drawn), so the per-model figures can be compared side by side."""
    out = {}
    sub = df if ts is None else df[df["thresh_mm"].isin(ts)]
    for score in scores:
        est = sub[score].to_numpy(float)
        hi = sub[f"{score}_hi"].to_numpy(float) if SETTINGS["bands"] else est
        lo = sub[f"{score}_lo"].to_numpy(float) if SETTINGS["bands"] else est
        top = np.nanmax(np.where(np.isfinite(hi), hi, est))
        bottom = np.nanmin(np.where(np.isfinite(lo), lo, est))
        if score == "fbias":
            out[score] = (0.0, min(max(1.5, 1.05 * top), 4.0))
        elif score == "rmse":
            out[score] = (0.0, 1.05 * top)
        else:
            out[score] = (min(0.0, bottom), min(1.0, 1.05 * top))
    return out


def _fbias_ylim(ax, df, col="fbias"):
    top = float(np.nanmax(df[col])) if len(df) else 2.0
    ax.set_ylim(0, min(max(1.5, 1.1 * top), 4.0))


def _axes():
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    _style(ax)
    return fig, ax


def _name(fig_dir, stem, tag):
    return Path(fig_dir) / f"{stem}{tag}.png"


# =============================================================================
# Lead-time curves
# =============================================================================

def plot_lead_by_model(df, score, model, fig_dir, tag, dpi, ylim=None):
    """Score vs lead for one model, one line per threshold."""
    label, _ = SCORES[score]
    sub = df[df["source"] == model]
    ts = thresholds(df)
    colors = threshold_colors(ts)
    fig, ax = _axes()
    for t in ts:
        d = sub[sub["thresh_mm"] == t].sort_values("lead_h")
        if d.empty:
            continue
        _line(ax, d["lead_h"], d[score], d[f"{score}_lo"], d[f"{score}_hi"],
              colors[t], label=_fmt_t(t), thin=d["obs_events"] < MIN_EVENTS)
    ax.set_xlabel("Lead time at window end (h)")
    ax.set_ylabel(label)
    if score == "fbias":
        _fbias_ylim(ax, sub)
    _finish(fig, ax, _name(fig_dir, f"lead_{score}_model-{model}", tag),
            f"{label}: {LABEL[model]}, by rainfall threshold",
            _windows_note(sub, SAMPLES["fixed"][1]) + "; hollow = fewer than "
            f"{MIN_EVENTS} event cells", score,
            legend_title="3 h threshold (mm)", dpi=dpi, ylim=ylim)


def plot_lead_by_threshold(df, score, t, fig_dir, tag, dpi):
    """Score vs lead at one threshold, one line per model."""
    label, _ = SCORES[score]
    sub = df[df["thresh_mm"] == t]
    fig, ax = _axes()
    for m in active():
        d = sub[sub["source"] == m].sort_values("lead_h")
        if d.empty:
            continue
        _line(ax, d["lead_h"], d[score], d[f"{score}_lo"], d[f"{score}_hi"],
              COLOR[m], label=LABEL[m], marker=MARKER[m], ls=LINESTYLE[m],
              thin=d["obs_events"] < MIN_EVENTS)
    ax.set_xlabel("Lead time at window end (h)")
    ax.set_ylabel(label)
    if score == "fbias":
        _fbias_ylim(ax, sub)
    _finish(fig, ax, _name(fig_dir, f"lead_{score}_thresh-{_fmt_t(t)}mm", tag),
            f"{label}: models at {_fmt_t(t)} mm per 3 h",
            _windows_note(sub, SAMPLES["fixed"][1]) + "; hollow = fewer than "
            f"{MIN_EVENTS} event cells", score, dpi=dpi)


def plot_rmse_lead(sl, fig_dir, tag, dpi):
    ylim = lock_ylims(sl, ["rmse"])["rmse"]
    """RMSE vs lead: per model (all and wet cells) and per cell set (models)."""
    paths = []
    for m in active():
        d = sl[sl["source"] == m]
        if d.empty:
            continue
        fig, ax = _axes()
        for cell, ls in (("all", "-"), ("wet", "--")):
            e = d[d["cell_set"] == cell].sort_values("lead_h")
            _line(ax, e["lead_h"], e["rmse"], e["rmse_lo"], e["rmse_hi"],
                  COLOR[m], label=CELLS[cell], ls=ls, marker=MARKER[m])
        ax.set_xlabel("Lead time at window end (h)")
        ax.set_ylabel("RMSE (mm per 3 h)")
        p = _name(fig_dir, f"lead_rmse_model-{m}", tag)
        _finish(fig, ax, p, f"RMSE: {LABEL[m]}",
                _windows_note(d, SAMPLES["fixed"][1]), dpi=dpi,
                legend_title="cells scored", ylim=ylim)
        paths.append(p)
    for cell in ("all", "wet"):
        fig, ax = _axes()
        for m in active():
            e = sl[(sl["source"] == m) & (sl["cell_set"] == cell)
                   ].sort_values("lead_h")
            if e.empty:
                continue
            _line(ax, e["lead_h"], e["rmse"], e["rmse_lo"], e["rmse_hi"],
                  COLOR[m], label=LABEL[m], marker=MARKER[m],
                  ls=LINESTYLE[m])
        ax.set_xlabel("Lead time at window end (h)")
        ax.set_ylabel("RMSE (mm per 3 h)")
        p = _name(fig_dir, f"lead_rmse_cells-{cell}", tag)
        _finish(fig, ax, p, f"RMSE over {CELLS[cell]}: models",
                _windows_note(sl, SAMPLES["fixed"][1]), dpi=dpi)
        paths.append(p)
    return paths


# =============================================================================
# Threshold curves
# =============================================================================

def plot_threshold(df, score, sample, fig_dir, tag, dpi):
    """Score vs threshold, one line per model, for one sample."""
    label, _ = SCORES[score]
    sub = df[df["lead_h"].astype(str).isin(["6", "all"])]
    ts = thresholds(sub)
    sub = sub[sub["thresh_mm"].isin(ts)]
    pos = {t: i for i, t in enumerate(ts)}
    fig, ax = _axes()
    for m in active():
        d = sub[sub["source"] == m].sort_values("thresh_mm")
        if d.empty:
            continue
        _line(ax, d["thresh_mm"].map(pos), d[score], d[f"{score}_lo"],
              d[f"{score}_hi"], COLOR[m], label=LABEL[m], marker=MARKER[m],
              ls=LINESTYLE[m], thin=d["obs_events"] < MIN_EVENTS)
    ax.set_xticks(range(len(ts)))
    ax.set_xticklabels([_fmt_t(t) for t in ts])
    ax.set_xlabel("3 h rainfall threshold (mm)")
    ax.set_ylabel(label)
    if score == "fbias":
        _fbias_ylim(ax, sub)
    _finish(fig, ax, _name(fig_dir, f"thresh_{score}_{sample}", tag),
            f"{label} vs threshold: {SAMPLES[sample][1]}",
            _windows_note(sub, SAMPLES[sample][1]) + "; hollow = fewer than "
            f"{MIN_EVENTS} event cells", score, dpi=dpi)


def plot_rmse_bars(sl, sample, fig_dir, tag, dpi):
    """RMSE for each model over all and wet cells, grouped bars with CIs."""
    sub = sl[sl["lead_h"].astype(str).isin(["6", "all"])]
    fig, ax = _axes()
    models = active()
    width = min(0.26, 0.8 / len(models))
    for k, m in enumerate(models):
        for i, cell in enumerate(("all", "wet")):
            e = sub[(sub["source"] == m) & (sub["cell_set"] == cell)]
            if e.empty:
                continue
            r = e.iloc[0]
            err = ([[r["rmse"] - r["rmse_lo"]], [r["rmse_hi"] - r["rmse"]]]
                   if SETTINGS["bands"] else None)
            ax.bar(i + (k - (len(models) - 1) / 2) * width, r["rmse"], width * 0.92,
                   color=COLOR[m], label=LABEL[m] if i == 0 else None,
                   yerr=err, ecolor="#666666", capsize=3, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["all cells", "wet cells"])
    ax.set_ylabel("RMSE (mm per 3 h)")
    _finish(fig, ax, _name(fig_dir, f"rmse_{sample}", tag),
            f"RMSE: {SAMPLES[sample][1]}", _windows_note(sub,
                                                          SAMPLES[sample][1]),
            dpi=dpi)


# =============================================================================
# Performance diagrams
# =============================================================================

def _perf_background(ax):
    x = np.linspace(0.005, 1, 300)
    xx, yy = np.meshgrid(x, x)
    csi = 1.0 / (1.0 / xx + 1.0 / yy - 1.0)
    cs = ax.contour(xx, yy, csi, levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                                         0.8, 0.9], colors="#bbbbbb",
                    linewidths=0.8, zorder=1)
    ax.clabel(cs, fmt="%.1f", fontsize=7, inline=True)
    for b in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        ax.plot([0, min(1.0, 1.0 / b)], [0, min(1.0, b)], color="#999999",
                lw=1.4 if b == 1 else 0.7, ls="-" if b == 1 else ":",
                zorder=1)
        if b <= 1:
            ax.text(1.005, b, f"{b:g}", fontsize=7, color="#666666",
                    va="center", clip_on=False)
        else:
            ax.text(1.0 / b, 1.012, f"{b:g}", fontsize=7, color="#666666",
                    ha="center", clip_on=False)
    ax.text(0.5, 1.045, "bias lines", fontsize=7, color="#666666", ha="center",
            clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Success ratio (1 - FAR)")
    ax.set_ylabel("Probability of detection")


def plot_performance(df, sample, fig_dir, tag, dpi, models=None,
                     only_t=None, stem="perfdiag_all", ci=False,
                     title="Performance diagram"):
    """One performance diagram: shapes are models, colours are thresholds."""
    models = tuple(models) if models else active()
    sub = df[df["lead_h"].astype(str).isin(["6", "all"])]
    sub = sub[sub["source"].isin(models)]
    all_ts = thresholds(df)
    colors = threshold_colors(all_ts)
    ts = [only_t] if only_t is not None else all_ts
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    _perf_background(ax)
    for m in models:
        d = sub[sub["source"] == m].sort_values("thresh_mm")
        d = d[d["thresh_mm"].isin(ts)]
        d = d[np.isfinite(d["pod"]) & np.isfinite(d["sr"])]
        if len(d) > 1:
            ax.plot(d["sr"], d["pod"], color="#888888", lw=0.7, alpha=0.6,
                    zorder=2)
        for _, r in d.iterrows():
            c = colors[r["thresh_mm"]]
            thin = r["obs_events"] < MIN_EVENTS
            if (ci and SETTINGS["bands"]
                    and np.isfinite([r["pod_lo"], r["sr_lo"]]).all()):
                ax.plot([r["sr_lo"], r["sr_hi"]], [r["pod"], r["pod"]],
                        color=c, lw=1.0, alpha=0.7, zorder=3)
                ax.plot([r["sr"], r["sr"]], [r["pod_lo"], r["pod_hi"]],
                        color=c, lw=1.0, alpha=0.7, zorder=3)
            ax.plot(r["sr"], r["pod"], marker=MARKER[m], ms=9, ls="none",
                    mfc="white" if thin else c, mec=c, mew=1.6, zorder=4)
    handles = []
    if only_t is None:
        handles += [Line2D([], [], marker="o", ls="none", color=colors[t],
                           label=f"{_fmt_t(t)} mm") for t in ts]
    if len(models) > 1:
        handles += [Line2D([], [], marker=MARKER[m], ls="none", mfc="#999999",
                           mec="#444444", label=LABEL[m]) for m in models]
    if handles:
        ax.legend(handles=handles, fontsize=8, frameon=False,
                  loc="center left", bbox_to_anchor=(1.12, 0.5))
    ax.set_title(title, fontsize=10.5, loc="left", pad=22)
    fig.text(0.01, 0.01, _windows_note(sub, SAMPLES[sample][1]).replace(
        "; 95 %", "\n95 %") + "; hollow = fewer than "
        f"{MIN_EVENTS} event cells" + ("; crosses are the bands" if ci and SETTINGS["bands"] else ""),
        fontsize=7, color="#555555", va="bottom")
    fig.subplots_adjust(left=0.1, right=0.72, bottom=0.12, top=0.86)
    p = Path(fig_dir) / f"{stem}_{sample}{tag}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def plot_all_performance(ctc, sample, fig_dir, tag, dpi):
    """Per model, per threshold (all models) and everything on one plot."""
    paths = []
    what = SAMPLES[sample][1]
    for m in active():
        if (ctc["source"] == m).any():
            paths.append(plot_performance(
                ctc, sample, fig_dir, tag, dpi, models=(m,), ci=True,
                stem=f"perfdiag_model-{m}",
                title=f"Performance diagram: {LABEL[m]}, all thresholds"))
    for t in thresholds(ctc):
        paths.append(plot_performance(
            ctc, sample, fig_dir, tag, dpi, only_t=t, ci=True,
            stem=f"perfdiag_thresh-{_fmt_t(t)}mm",
            title=f"Performance diagram: {_fmt_t(t)} mm per 3 h, all models"))
    paths.append(plot_performance(
        ctc, sample, fig_dir, tag, dpi, stem="perfdiag_all",
        title="Performance diagram: all models and thresholds"))
    return paths


# =============================================================================
# Command line
# =============================================================================

def make_all(pooled_dir, fig_dir, tag="_3km", only=("lead", "thresh", "perf"),
             dpi=150, log=print, bands=True, max_thresh=None,
             sample_set="matched", first_bucket="include",
             fixed_set="standard", bars_label="", all_members=True,
             ensemble_mean=False, ensemble_pmmean=False):
    """[Path] of every figure written. `bands` draws the bootstrap bands and
    crosses; `max_thresh` drops thresholds above it (mm); `sample_set` is
    "matched" (same windows for every model) or "all" (every available window;
    figure names gain _allwindows). `first_bucket` "include" reads the
    _withspinup tables (HAFS 0-3 h bucket pooled) and adds _withspinup to the
    figure names. `bars_label` ("_errorbars" / "_noerrorbars") is appended to
    every figure name so the two sets can never be mistaken for each other.
    `all_members` draws the single members (HFSA, HFSB, WoFS); `ensemble_mean`
    and `ensemble_pmmean` add the ensemble mean / probability-matched mean of
    WoFS, HFSA, HFSB and the pooled HAFS (names gain _nomembers, _ensmean,
    _enspmm)."""
    models = choose_models(all_members, ensemble_mean, ensemble_pmmean)
    if not models:
        raise SystemExit("plot_stats: nothing to plot: --all-members is false "
                         "and neither --ensemble-mean nor --ensemble-pmmean "
                         "is true.")
    SETTINGS["bands"], SETTINGS["max_thresh"] = bands, max_thresh
    SETTINGS["models"] = models
    SAMPLES.clear()
    SAMPLES.update(spinup_samples(SAMPLE_SETS[sample_set], fixed_set)
                   if first_bucket == "include" else SAMPLE_SETS[sample_set])
    tables = load(pooled_dir, tag)
    if not tables:
        wanted = sorted({f"boot_all_{lt}{tag}{e}.csv" for e, _ in
                         SAMPLES.values() for lt in ("ctc", "sl1l2")})
        have = sorted(p.name for p in Path(pooled_dir).glob("boot_all_*.csv"))
        msg = [f"plot_stats: none of the tables this run reads are in "
               f"{pooled_dir}.", "  it reads: " + ", ".join(wanted)]
        if have:
            msg.append("  there are: " + ", ".join(have[:6])
                       + (" ..." if len(have) > 6 else ""))
            msg.append("  names must match: --first-bucket include reads "
                       "*_withspinup tables, --first-bucket exclude the plain "
                       "ones; --tag must match too.")
        else:
            msg.append("  there are no boot_all_*.csv at all in that folder.")
        msg.append("  bootstrap_stats.py writes beside the stat CSVs unless "
                   "given --out-dir <the pooled folder>; run it with "
                   "--out-dir, for --matched fixed, leads, and windows "
                   "--pool-leads.")
        raise SystemExit("\n".join(msg))
    tables = {k: v[v["source"].isin(models)] for k, v in tables.items()}
    for want, kind in ((ensemble_mean, "mean"), (ensemble_pmmean, "pmm")):
        have = {s for t in tables.values() for s in t["source"].unique()}
        if want and not have & set(ENSEMBLE_MODELS[kind]):
            log(f"WARNING: no ensemble {kind} rows in the pooled tables; run "
                "build-ensembles, grid-stat, parse-stat, then pool_stats and "
                "bootstrap_stats again")
    # from here `tag` only names the figures
    tag = (("_allwindows" if sample_set == "all" else "") + tag
           + ("_withspinup" if first_bucket == "include" else "")
           + ("_fixedspinup" if first_bucket == "include"
              and fixed_set == "spinup" else "")
           + models_suffix(all_members, ensemble_mean, ensemble_pmmean)
           + bars_label)
    written = []

    def note(what, paths):
        written.extend(paths)
        log(f"{what:<28} {len(paths):>3} figures")

    if "lead" in only:
        ctc = tables.get(("fixed", "ctc"))
        if ctc is not None:
            paths = []
            ylims = lock_ylims(ctc, list(SCORES), thresholds(ctc))
            for score in SCORES:
                for m in active():
                    if (ctc["source"] == m).any():
                        plot_lead_by_model(ctc, score, m, fig_dir, tag, dpi,
                                           ylim=ylims[score])
                        paths.append(_name(fig_dir, f"lead_{score}_model-{m}",
                                           tag))
                for t in thresholds(ctc):
                    plot_lead_by_threshold(ctc, score, t, fig_dir, tag, dpi)
                    paths.append(_name(
                        fig_dir, f"lead_{score}_thresh-{_fmt_t(t)}mm", tag))
            note("lead curves (categorical)", paths)
        else:
            log(f"lead curves: boot_all_ctc{SAMPLES['fixed'][0]}.csv missing; "
                "skipped")
        sl = tables.get(("fixed", "sl1l2"))
        if sl is not None:
            note("lead curves (RMSE)", plot_rmse_lead(sl, fig_dir, tag, dpi))
    if "thresh" in only:
        paths = []
        for sample in ("lead6", "allleads"):
            ctc = tables.get((sample, "ctc"))
            if ctc is None:
                log(f"threshold curves: {SAMPLES[sample][0]} table missing; "
                    f"{sample} skipped")
                continue
            for score in SCORES:
                plot_threshold(ctc, score, sample, fig_dir, tag, dpi)
                paths.append(_name(fig_dir, f"thresh_{score}_{sample}", tag))
            sl = tables.get((sample, "sl1l2"))
            if sl is not None:
                plot_rmse_bars(sl, sample, fig_dir, tag, dpi)
                paths.append(_name(fig_dir, f"rmse_{sample}", tag))
        note("threshold curves + RMSE bars", paths)
    if "perf" in only:
        for sample in ("lead6", "allleads"):
            ctc = tables.get((sample, "ctc"))
            if ctc is not None:
                note(f"performance diagrams {sample}",
                     plot_all_performance(ctc, sample, fig_dir, tag, dpi))
    log(f"\n{len(written)} figures in {fig_dir}")
    return written


def _bool(text):
    t = str(text).strip().lower()
    if t in ("true", "t", "yes", "y", "1"):
        return True
    if t in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pooled-dir", required=True,
                    help="folder with the boot_all_*.csv tables")
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--tag", default="_3km")
    ap.add_argument("--only", nargs="+", choices=("lead", "thresh", "perf"),
                    default=["lead", "thresh", "perf"])
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--errorbars", choices=("both", "with", "without"),
                    default="without",
                    help="with: 95 %% window-bootstrap bands/error bars "
                         "(<fig-dir>/with-errorbars, names gain _errorbars); "
                         "without: none (<fig-dir>/no-errorbars, names gain "
                         "_noerrorbars); default without")
    ap.add_argument("--no-bands", action="store_true",
                    help="same as --errorbars without, but writes straight "
                         "into --fig-dir with unchanged names")
    ap.add_argument("--max-thresh", type=float, default=75.0,
                    help="highest 3 h threshold (mm) drawn; default 75, use "
                         "150 for all")
    ap.add_argument("--sample-set", choices=("matched", "all", "both"),
                    default="both",
                    help="matched: models on the same windows (fair); all: "
                         "every available window of each model (names gain "
                         "_allwindows); default both")
    ap.add_argument("--first-bucket", choices=("exclude", "include"),
                    default="include",
                    help="HAFS 0-3 h bucket: include (default; reads the "
                         "_withspinup tables, names gain _withspinup) or "
                         "exclude")
    ap.add_argument("--fixed-set", choices=("standard", "spinup"),
                    default="standard",
                    help="fixed-lead curves with --first-bucket include: the "
                         "standard windows (HAFS 6-48 h) or the fixed-spinup "
                         "ones (3-51 h, fewer windows)")
    for flag, default, text in (
            ("ensemble-mean", "false", "also plot the ensemble mean of WoFS, "
             "HFSA, HFSB and pooled HAFS (dashed lines; names gain _ensmean)"),
            ("ensemble-pmmean", "false", "also plot the probability-matched "
             "mean of the same ensembles (dotted lines; names gain _enspmm)"),
            ("all-members", "true", "plot the single members (HFSA, HFSB, "
             "WoFS); false leaves them out so the ensembles stand alone "
             "(names gain _nomembers)")):
        ap.add_argument(f"--{flag}", f"--{flag.replace('-', '_')}",
                        dest=flag.replace("-", "_"), type=_bool,
                        default=default == "true", metavar="true|false",
                        help=f"{text}; default {default}")
    a = ap.parse_args(argv)
    sets = ("matched", "all") if a.sample_set == "both" else (a.sample_set,)
    if a.no_bands:
        runs = [(False, a.fig_dir, "")]
    else:
        runs = []
        if a.errorbars in ("both", "with"):
            runs.append((True, Path(a.fig_dir) / "with-errorbars",
                         "_errorbars"))
        if a.errorbars in ("both", "without"):
            runs.append((False, Path(a.fig_dir) / "no-errorbars",
                         "_noerrorbars"))
    for s in sets:
        for bands, fig_dir, label in runs:
            print(f"--- sample set: {s}; error bars: "
                  f"{'with' if bands else 'without'}")
            make_all(a.pooled_dir, fig_dir, a.tag, tuple(a.only), a.dpi,
                     bands=bands, max_thresh=a.max_thresh, sample_set=s,
                     first_bucket=a.first_bucket, fixed_set=a.fixed_set,
                     bars_label=label, all_members=a.all_members,
                     ensemble_mean=a.ensemble_mean,
                     ensemble_pmmean=a.ensemble_pmmean)


if __name__ == "__main__":
    main(sys.argv[1:])
