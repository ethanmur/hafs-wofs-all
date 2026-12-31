"""Fractions Skill Score, computed in Python (plan G-FSS).

Two steps:

  python analysis/run.py storms/<case>.yaml run-fss          # per case: the sums
  python analysis/fss_plots.py --csv-dir $ROOT/data/grid-stat-fss \\
                               --fig-dir $ROOT/figures/fraction-skill-score

The first scores every window with truth against every run on disk (each member of
each WoFS init, each HFSA and HFSB cycle, the same runs as `grid-stat`) and writes
the *sums* the score is made of, one row per (source, lead, threshold, scale), to
data/grid-stat-fss/fss_counts_<case><res>.csv. Sums add, so any pooling (cases,
storms, HFSA + HFSB = "hafs") is a sum, and the pooled score is exact (Mittermaier
2021: add numerators and denominators, never average per-window scores, which are
undefined for dry windows). The second step pools them and draws the figures.

The score (Roberts and Lean 2008). For a threshold, the event fraction P_f, P_o of
each field in the a x a block of cells around a centre (a odd; a = 1 is the grid
itself), and over the scored centres

    FBS   = mean (P_f - P_o)^2          FBS_worst = mean P_f^2 + mean P_o^2
    FSS   = 1 - FBS / FBS_worst = 2 sum(P_f P_o) / (sum P_f^2 + sum P_o^2)

Scored centres: inside the verification validity mask, with the whole block on the
grid and no missing value in the block (MET's `vld_thresh = 1`), so the result is
the same as `grid_stat` NBRCNT for the same threshold and width
(`run-fss --compare-met` checks that on a few runs).

Thresholds. Two kinds, both always computed:
  mm   the `grid_stat.thresholds_mm` of the case (mm per 3 h, event is >=), the same
       ladder as POD, ETS and the other scores, so a model that is too wet or too
       dry loses FSS to amount error as well as placement error;
  pct  percentiles (75, 90, 95, 99) of each field's own valid cells in each window
       (Roberts and Lean 2008; Skok and Roberts 2018), so forecast and observed
       event fractions are equal at the grid scale and only placement is scored.
       A window and run is left out for a percentile whose value, in either field,
       is below 0.1 mm (the field is too dry for that percentile to mean rain).

Three yardsticks, all from the same sums:
  useful   0.5 + o / 2 (Roberts and Lean 2008), o the observed event fraction;
           flat in scale. MET's UFSS.
  random   the FSS of a forecast with the same event fraction f scattered at
           random (Antonio and Aitchison, "How to derive skill from the Fractions
           Skill Score"): 2 o f / (o^2 + f^2 + s_o^2 + s_f^2), where s_f^2 = f(1-f)/N
           for a block of N = a x a cells and s_o^2 is the observed variance of the
           block fractions, measured from the MRMS fields themselves. Rises with the
           scale. The paper writes it for o = f; with fixed mm thresholds f and o
           differ and the same form is used (the decomposition of FSS with the
           correlation set to zero). Pooled as a ratio of sums, like the score.
  skill    (FSS - random) / (1 - random). A convention of this project, not a
           published score.

Columns of the counts CSV (all sums over windows, members, cycles):
  case, storm, deployment, truth, source (wofs, hfsa, hfsb), lead_h, thresh_type
  (mm, pct), thresh (mm or percentile), cells (a),
  n_runs, n_valid (scored centres), sum_f, sum_o (of the fractions), sum_ff,
  sum_oo, sum_fo (of products), n_obs_ev, n_fc_ev (centres with a fraction > 0),
  n_either, n_both, ref_num, ref_den (the random reference), thr_f_sum,
  thr_o_sum (the thresholds used, mm, summed over runs: their mean labels a
  percentile).
"""

import argparse
import sys
from collections import defaultdict
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accum_windows as aw
import grid_stat_windows as gw
import masks
import met_regrid
import wofs_windows as ww
from eyeball_plots import runs_for

CELLS = (1, 3, 5, 7, 11, 15, 21, 31, 43, 61)
PERCENTILES = (75.0, 90.0, 95.0, 99.0)
PCT_FLOOR_MM = 0.1
SOURCES = ("wofs", "hfsa", "hfsb")
SUM_COLUMNS = ("n_runs", "n_valid", "sum_f", "sum_o", "sum_ff", "sum_oo",
               "sum_fo", "n_obs_ev", "n_fc_ev", "n_either", "n_both",
               "ref_num", "ref_den", "thr_f_sum", "thr_o_sum")
KEY_COLUMNS = ("source", "lead_h", "thresh_type", "thresh", "cells")
ID_COLUMNS = ("case", "storm", "deployment", "truth")
COLUMNS = ID_COLUMNS + KEY_COLUMNS + SUM_COLUMNS


# =============================================================================
# The score for one field pair
# =============================================================================


# The netCDF4 / HDF5 libraries in the conda env are not thread-safe: parallel
# reads from the window threads crashed with segfaults, bus errors and "HDF
# error". Only the file reads take this lock; the scoring (numpy) stays parallel.
_READ_LOCK = threading.Lock()


def _read_field(path):
    """met_regrid.read_regridded, one reader at a time."""
    with _READ_LOCK:
        return met_regrid.read_regridded(path)


def integral(img):
    """Summed-area table of `img` (zero row and column first)."""
    c = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    c[1:, 1:] = np.asarray(img, dtype=float).cumsum(0).cumsum(1)
    return c


def box_from(c, a):
    """Sum over every a x a block fully inside the image whose summed-area table
    is `c`: shape (H - a + 1, W - a + 1), entry (i, j) for the block centred at
    (i + a // 2, j + a // 2)."""
    return c[a:, a:] - c[:-a, a:] - c[a:, :-a] + c[:-a, :-a]


def block_fraction(c, a):
    """Event fraction of every a x a block from the summed-area table `c` of an
    event indicator (a = 1: the indicator itself)."""
    if a == 1:
        return np.diff(np.diff(c, axis=0), axis=1)
    return box_from(c, a) / (a * a)


def box_sum(img, a):
    return np.asarray(img, dtype=float) if a == 1 else box_from(integral(img), a)


def percentile_value(field, mask, q):
    """The q-th percentile of the field over the valid (finite, in-mask) cells."""
    x = field[mask & np.isfinite(field)]
    return float(np.percentile(x, q)) if x.size else float("nan")


class Truth:
    """The observed field of one window with its block fractions memoized, so the
    ~100 runs scored against it share them."""

    def __init__(self, obs, mask):
        self.o = np.asarray(obs, dtype=float)
        self.mask = np.asarray(mask, dtype=bool)
        self.nan = ~np.isfinite(self.o)
        self._frac, self._valid, self._any, self._cum = {}, {}, {}, {}

    def has_events(self, thr):
        if thr not in self._any:
            with np.errstate(invalid="ignore"):
                self._any[thr] = bool((self.o >= thr).any())
        return self._any[thr]

    def valid(self, a, nan_f=None):
        """Boolean array of scored centres for blocks of a cells."""
        h = a // 2
        H, W = self.mask.shape
        centre = self.mask[h:H - h, h:W - h]
        extra = nan_f is not None and nan_f.any()
        if not extra and a in self._valid:
            return self._valid[a]
        bad = self.nan | nan_f if extra else self.nan
        v = centre & (box_sum(bad, a) == 0) if bad.any() else centre
        if not extra:
            self._valid[a] = v
        return v

    def frac(self, thr, a):
        """Observed event fraction of every block (full array)."""
        key = (thr, a)
        if key not in self._frac:
            if thr not in self._cum:
                with np.errstate(invalid="ignore"):
                    self._cum[thr] = integral(self.o >= thr)
            c = self._cum[thr]
            self._frac[key] = block_fraction(c, a)
        return self._frac[key]


def sums_for(f, truth, thr_f, thr_o, a, nan_f=None, cum_f=None):
    """Vector of SUM_COLUMNS[1:13] (n_valid ... ref_den) for one forecast field,
    thresholds (mm) and block size; None when no block is scorable. `cum_f` is the
    summed-area table of the forecast event indicator when the caller has it (None
    for "no events", or computed here)."""
    valid = truth.valid(a, nan_f)
    n = int(valid.sum())
    if n == 0:
        return None
    if cum_f is None:
        with np.errstate(invalid="ignore"):
            ind_f = f >= thr_f
        cum_f = integral(ind_f) if ind_f.any() else False
    if cum_f is False and not truth.has_events(thr_o):
        return np.array([n] + [0] * 11, dtype=float)
    po = truth.frac(thr_o, a)[valid]
    if cum_f is False:
        pf = np.zeros(n)
    else:
        pf = block_fraction(cum_f, a)[valid]
    sf, so = pf.sum(), po.sum()
    sff, soo, sfo = (pf * pf).sum(), (po * po).sum(), (pf * po).sum()
    fbar, obar = sf / n, so / n
    sf2 = fbar * (1 - fbar) / (a * a)
    return np.array([n, sf, so, sff, soo, sfo, int((po > 0).sum()),
                     int((pf > 0).sum()), int(((po > 0) | (pf > 0)).sum()),
                     int(((po > 0) & (pf > 0)).sum()), n * fbar * obar,
                     n * (fbar * fbar + sf2) + soo], dtype=float)


# sums_for order -> SUM_COLUMNS[1:13]: n_valid, sum_f, sum_o, sum_ff, sum_oo,
# sum_fo, n_obs_ev, n_fc_ev, n_either, n_both, ref_num, ref_den


def fbs_fss(v):
    """(FBS, FSS) from a sums_for vector (for the MET comparison)."""
    n, sff, soo, sfo = v[0], v[3], v[4], v[5]
    den = sff + soo
    fbs = (sff - 2 * sfo + soo) / n
    return fbs, (2 * sfo / den if den > 0 else float("nan"))


# =============================================================================
# Scoring a case
# =============================================================================

def threshold_specs(case, pcts):
    return ([("mm", float(t)) for t in case.grid_stat.thresholds_mm]
            + [("pct", float(q)) for q in pcts])


def score_window(case, window, mask, cells, pcts, log=print):
    """{key: vector of SUM_COLUMNS} for one window, key = (source, lead_h,
    thresh_type, thresh, cells); None when the window has no truth."""
    tpath = case.obs_window_path(case.truth_source, window.end)
    if not Path(tpath).exists():
        return None
    obs = _read_field(tpath)[2]
    if obs.shape != mask.shape:
        raise SystemExit(f"run-fss: the truth is {obs.shape} but the mask "
                         f"{mask.shape}; rebuild the mask at the same resolution")
    truth = Truth(obs, mask)
    specs = threshold_specs(case, pcts)
    obs_thr = {}
    for kind, t in specs:
        obs_thr[(kind, t)] = (t if kind == "mm"
                              else percentile_value(truth.o, truth.mask, t))
    acc = defaultdict(lambda: np.zeros(len(SUM_COLUMNS)))

    def add(source, lead, field):
        nan_f = ~np.isfinite(field)
        for (kind, t), to in obs_thr.items():
            if kind == "pct":
                tf = percentile_value(field, truth.mask, t)
                if not (to >= PCT_FLOOR_MM and tf >= PCT_FLOOR_MM):
                    continue
            else:
                tf = t
            with np.errstate(invalid="ignore"):
                ind_f = field >= tf
            cum_f = integral(ind_f) if ind_f.any() else False
            for a in cells:
                v = sums_for(field, truth, tf, to, a, nan_f, cum_f)
                if v is None:
                    continue
                row = acc[(source, lead, kind, t, a)]
                row[0] += 1
                row[1:13] += v
                row[13] += tf
                row[14] += to

    for init, path in runs_for(case.wofs_regrid_3h_dir, window.end, "wofs",
                               case.res_label):
        lead = (window.end - init).total_seconds() / 3600
        with _READ_LOCK:
            members = list(ww.read_window(path))
        for member in members:
            add("wofs", lead, member)
    for config in case.hafs_models:
        for init, path in runs_for(case.hafs_regrid_dir_for(config), window.end,
                                   config.lower(), case.res_label):
            add(config.lower(), (window.end - init).total_seconds() / 3600,
                _read_field(path)[2])
    return acc


def counts_path(case, root=None):
    """data/grid-stat-fss/fss_counts_<case><res>.csv"""
    folder = Path(root) if root else fss_dir(case)
    return folder / f"fss_counts_{case.case_slug}{case.res_suffix}.csv"


def fss_dir(case):
    """data/grid-stat-fss/, beside data/rank-hist/."""
    return case.ensemble_regrid_dir.parent.parent / "grid-stat-fss"


def fss_case(case, log=print, cells=CELLS, pcts=PERCENTILES, compare_met=False):
    """Driver for `run-fss`: write the case's sums file, return its path."""
    log(f"Case   : {case.storm_name} {case.deployment}  ({case.case_slug})")
    if not case.wofs_available:
        raise SystemExit(f"run-fss: {case.case_slug} has no complete WoFS window; "
                         "nothing to score.")
    if not case.mask_path.exists():
        raise SystemExit(f"run-fss: {case.mask_path} is missing; run build-mask "
                         "first.")
    mask = masks.read_mask(case.mask_path)
    cells = tuple(sorted(set(int(c) for c in cells)))
    if any(c < 1 or c % 2 == 0 for c in cells):
        raise SystemExit("run-fss: block sizes must be odd (1, 3, 5, ...): a "
                         "block is centred on a cell")
    if compare_met:
        return compare_with_met(case, mask, log=log)
    windows = [w for w in aw.clock_windows(case.valid_start, case.valid_end)
               if Path(case.obs_window_path(case.truth_source, w.end)).exists()]
    log(f"Truth  : {case.truth_source}; {len(windows)} windows with truth; blocks "
        f"{', '.join(map(str, cells))} cells ({cells[0] * case.res_km:g}-"
        f"{cells[-1] * case.res_km:g} km); mm thresholds "
        f"{', '.join(f'{t:g}' for t in case.grid_stat.thresholds_mm)}; "
        f"percentiles {', '.join(f'{q:g}' for q in pcts)}")
    total = defaultdict(lambda: np.zeros(len(SUM_COLUMNS)))
    workers = gw.worker_count()

    def one(w):
        return w, score_window(case, w, mask, cells, pcts)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for w, acc in pool.map(one, windows):
            log(f"  {w.end:%Y-%m-%d %HZ}  {len(acc):>6} sums")
            for k, v in acc.items():
                total[k] += v
    if not total:
        raise SystemExit("run-fss: no window had both runs and truth.")
    rows = []
    for (source, lead, kind, t, a), v in sorted(total.items()):
        rows.append({"case": case.case_slug, "storm": case.storm_name,
                     "deployment": case.deployment, "truth": case.truth_source,
                     "source": source, "lead_h": lead, "thresh_type": kind,
                     "thresh": t, "cells": a,
                     **dict(zip(SUM_COLUMNS, v))})
    path = counts_path(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    log(f"\nWrote {path}  ({len(rows):,} rows)")
    return path


# =============================================================================
# Comparison with MET
# =============================================================================

def compare_with_met(case, mask, k=6, log=print):
    """Recompute FSS and FBS for k runs of the case's `grid-stat` NBRCNT table with
    the same thresholds and widths, and print the differences."""
    table = case.stat_csv_path("NBRCNT")
    if not table.exists():
        raise SystemExit(f"run-fss --compare-met: {table} is missing; run "
                         "grid-stat and parse-stat for this case first.")
    df = pd.read_csv(table, dtype={"member": str}).fillna({"member": ""})
    df = df[df["nbr_cells"].isin(set(
        gw.neighbourhood_cells(case.grid_stat.widths_km, case.res_km)))]
    runs = df[["source", "member", "init_time", "valid_end"]].drop_duplicates()
    picks = []
    for source, g in runs.groupby("source"):          # a spread over the sources
        g = g.iloc[np.linspace(0, len(g) - 1, min(len(g), max(1, k // 3))).astype(int)]
        picks += g.to_dict("records")
    log(f"\nMET NBRCNT ({table.name}) against this module, {len(picks)} runs:")
    log(f"{'run':<34}{'thresh':>7}{'cells':>6}{'FSS met':>10}{'FSS py':>10}"
        f"{'diff':>10}{'FBS met':>11}{'FBS py':>11}")
    worst = 0.0
    for p in picks:
        end = pd.Timestamp(p["valid_end"]).to_pydatetime()
        init = pd.Timestamp(p["init_time"]).to_pydatetime()
        if p["source"] == "wofs":
            path = case.wofs_window_path(end, init)
            f = ww.read_window(path)[int(p["member"])]
        else:
            cand = [pth for t, pth in runs_for(
                case.hafs_regrid_dir_for(p["source"].upper()), end, p["source"],
                case.res_label) if t == init]
            if not cand:
                continue
            f = _read_field(cand[0])[2]
        truth = Truth(_read_field(
            case.obs_window_path(case.truth_source, end))[2], mask)
        sub = df[(df["source"] == p["source"]) & (df["member"] == p["member"])
                 & (df["init_time"] == p["init_time"])
                 & (df["valid_end"] == p["valid_end"])]
        tag = (f"{p['source']}{'_m' + p['member'] if p['member'] else ''} "
               f"{end:%m%d%H}")
        for _, r in sub.iloc[::max(1, len(sub) // 6)].iterrows():
            v = sums_for(f, truth, r["thresh_mm"], r["thresh_mm"],
                         int(r["nbr_cells"]), ~np.isfinite(f))
            if v is None:
                continue
            fbs, fss = fbs_fss(v)
            d = (fss - r["fss"]) if np.isfinite(fss) and np.isfinite(r["fss"]) else 0.0
            worst = max(worst, abs(d))
            log(f"{tag:<34}{r['thresh_mm']:>7g}{int(r['nbr_cells']):>6}"
                f"{r['fss']:>10.5f}{fss:>10.5f}{d:>10.1e}{r['fbs']:>11.6f}{fbs:>11.6f}")
    log(f"\nlargest |FSS difference| {worst:.1e} (MET rounds FSS to 5 decimals)")
    return None


# =============================================================================
# Pooling (used by fss_plots.py)
# =============================================================================

def load_counts(csv_dir, exclude=None):
    """All per-case sums files, minus the excluded cases (pool_stats'
    EXCLUDED_CASES by default)."""
    import pool_stats
    files = sorted(Path(csv_dir).glob("fss_counts_*.csv"))
    if not files:
        raise SystemExit(f"no fss_counts_*.csv in {csv_dir}; run "
                         "`run.py <case> run-fss` first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    drop = set(pool_stats.EXCLUDED_CASES if exclude is None else exclude)
    return df[~df["case"].isin(drop)].reset_index(drop=True)


def derive(df):
    """FSS and its yardsticks from summed columns."""
    out = df.copy()
    n = out["n_valid"].replace(0, np.nan)
    den = out["sum_ff"] + out["sum_oo"]
    out["fss"] = 2 * out["sum_fo"] / den.replace(0, np.nan)
    out["fbs"] = (out["sum_ff"] - 2 * out["sum_fo"] + out["sum_oo"]) / n
    out["obs_rate"] = out["sum_o"] / n
    out["fc_rate"] = out["sum_f"] / n
    out["freq_bias"] = out["fc_rate"] / out["obs_rate"].replace(0, np.nan)
    out["fss_useful"] = 0.5 + out["obs_rate"] / 2
    out["fss_random"] = 2 * out["ref_num"] / out["ref_den"].replace(0, np.nan)
    out["skill"] = (out["fss"] - out["fss_random"]) / (1 - out["fss_random"])
    out["thr_f_mean"] = out["thr_f_sum"] / out["n_runs"].replace(0, np.nan)
    out["thr_o_mean"] = out["thr_o_sum"] / out["n_runs"].replace(0, np.nan)
    return out


def pool(df, by_lead=False):
    """Sum the counts over cases (and leads unless `by_lead`), add the "hafs" source
    (hfsa + hfsb), and derive the scores."""
    keys = ["source"] + (["lead_h"] if by_lead else []) + [
        "thresh_type", "thresh", "cells"]
    s = df.groupby(keys, as_index=False)[list(SUM_COLUMNS)].sum()
    hafs = s[s["source"].isin(("hfsa", "hfsb"))].copy()
    hafs["source"] = "hafs"
    hafs = hafs.groupby(keys, as_index=False)[list(SUM_COLUMNS)].sum()
    return derive(pd.concat([s, hafs], ignore_index=True))
