"""Tests for the rank histograms: ranks and ties, the cell sets, relative-rank
rebinning, pooling and the figures."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rank_hist as rh
from test_eyeball_plots import _case


def _rng():
    return np.random.default_rng(0)


def test_rank_counts_members_below_the_observation():
    members = np.array([1., 2., 3., 4.]).reshape(4, 1, 1)
    for obs, want in ((0.5, 0), (2.5, 2), (9.0, 4)):
        r = rh.observation_ranks(members, np.array([[obs]]), _rng())
        assert r[0, 0] == want


def test_ties_are_split_at_random_not_to_one_end():
    members = np.zeros((4, 400, 1))                    # everything dry
    r = rh.observation_ranks(members, np.zeros((400, 1)), _rng())
    counts = np.bincount(r.ravel(), minlength=5)
    assert counts.min() > 50 and counts.sum() == 400   # all five ranks used
    again = rh.observation_ranks(members, np.zeros((400, 1)), _rng())
    assert (r == again).all()                          # seeded: repeatable


def test_nan_cells_are_marked_and_left_out_of_every_set():
    members = np.ones((3, 2, 2))
    members[0, 0, 0] = np.nan
    obs = np.ones((2, 2))
    obs[1, 1] = np.nan
    r = rh.observation_ranks(members, obs, _rng())
    assert r[0, 0] == -1 and r[1, 1] == -1
    sets = rh.cell_sets(members, obs, 0.5)
    assert sets["all"].sum() == 2 and sets["forecast"].sum() == 2


def test_cell_sets_forecast_vs_either():
    members = np.zeros((3, 1, 3))
    members[2, 0, 0] = 5.0            # a member wet, observation dry
    obs = np.array([[0.0, 5.0, 0.0]])  # cell 1: only the observation is wet
    s = rh.cell_sets(members, obs, 0.5)
    assert s["forecast"].tolist() == [[True, False, False]]
    assert s["either"].tolist() == [[True, True, False]]
    assert s["all"].all()


def test_rank_counts_total_equals_cells_in_each_set():
    rng = np.random.default_rng(2)
    members = np.maximum(rng.normal(1, 3, (6, 20, 20)), 0)
    obs = np.maximum(rng.normal(1, 3, (20, 20)), 0)
    got = rh.rank_counts(members, obs, 0.5, _rng())
    sets = rh.cell_sets(members, obs, 0.5)
    for k, counts in got.items():
        assert counts.size == 7 and counts.sum() == sets[k].sum()


def test_a_reliable_ensemble_is_flat_in_the_forecast_cells():
    rng = np.random.default_rng(5)
    truth = rng.gamma(0.6, 4, (1, 300, 300))
    members = rng.gamma(0.6, 4, (9, 300, 300))        # same distribution
    counts = rh.rank_counts(members, truth[0], 0.5, _rng())["forecast"]
    share = counts / counts.sum()
    assert np.abs(share - 0.1).max() < 0.012


def test_rebin_keeps_the_total_and_maps_equal_sizes_to_equal_shares():
    c = np.array([5, 0, 3, 2, 10, 0, 0])
    out = rh.rebin(c, 10)
    assert out.size == 10 and np.isclose(out.sum(), c.sum())
    flat = rh.rebin(np.ones(19), 10)
    assert np.allclose(flat, 1.9)
    assert np.allclose(rh.rebin(np.arange(1., 6.), 5), np.arange(1., 6.))


def _rows(source="wofs", n=3, counts=(1, 2, 3, 4), cells="forecast",
          case="2024_x_20240701_d1", storm="X", end="2024-07-01 21:00"):
    return [{"case": case, "storm": storm, "deployment": "d1", "truth": "mrms",
             "window_end": end, "source": source, "ens_init": "i",
             "lead_h": 3, "n_members": n, "cells": cells,
             "n_cells": sum(counts), "rank": k, "count": c}
            for k, c in enumerate(counts)]


def test_histogram_is_native_for_one_size_and_relative_for_mixed_sizes():
    one = pd.DataFrame(_rows(n=3) + _rows(n=3, end="2024-07-02 00:00"))
    freq, x, kind, members, n = rh.histogram(one)
    assert kind == "native" and members == "3 members" and n == 20
    assert np.isclose(freq.sum(), 100) and list(freq[:2]) == [10.0, 20.0]
    mixed = pd.DataFrame(_rows(n=3) + _rows(n=1, counts=(4, 6)))
    freq, x, kind, members, n = rh.histogram(mixed, bins=5)
    assert kind == "relative" and members == "1-3 members" and n == 20
    assert freq.size == 5 and np.isclose(freq.sum(), 100)


def test_summary_reports_the_end_ranks_against_flat():
    df = pd.DataFrame(_rows(counts=(40, 10, 10, 40)))
    t = rh.summary(df)
    r = t.iloc[0]
    assert r["below_all_pct"] == 40 and r["above_all_pct"] == 40
    assert r["flat_pct"] == 25 and r["outer_ratio"] == 1.6


def test_window_columns_follow_the_number_of_windows():
    assert [rh.window_columns(n) for n in (1, 3, 4, 8, 9, 30)] == \
        [1, 1, 2, 2, 3, 3]


def test_case_counts_then_figures_on_synthetic_files(tmp_path):
    case = _case(tmp_path, truth_files="mrms")
    case.truth_source = "mrms"
    case.hafs_include_spinup = False
    path = rh.rank_hist_case(case, log=lambda *a: None)
    assert path.name.endswith("_6km.csv") and path.exists()
    assert path.parent.name == "rank-hist"
    df = pd.read_csv(path)
    assert set(df["source"]) == {"wofs", "hafs", "hfsa", "hfsb"}
    assert set(df["cells"]) == set(rh.CELL_SETS)
    wofs = df[(df["source"] == "wofs") & (df["cells"] == "all")]
    assert set(wofs["n_members"]) == {12}
    per = wofs.groupby(["window_end", "ens_init"])["count"].sum()
    assert (per == per.iloc[0]).all()                 # same cells per ensemble
    figs = tmp_path / "rank-figs"
    written = rh.make_all(path.parent, figs, "6km", "exclude",
                          full_members=(8,), log=lambda *a: None)
    names = sorted(p.name for p in written)
    assert "rank_all_either_6km.png" in names
    assert any(n.startswith("rank_storms_either_6km_p1") for n in names)
    assert any(n.startswith("rank_windows_2024_") for n in names)
    assert all(p.exists() for p in written)
    assert (path.parent / "rank_summary_either_6km.csv").exists()


def test_trace_floor_makes_tiny_values_dry_and_ties():
    x = np.array([0.0004, 0.2, 0.0, np.nan])
    assert np.allclose(rh.floor_trace(x, 0.1)[:3], [0.0, 0.2, 0.0])
    assert np.isnan(rh.floor_trace(x, 0.1)[3])
    assert (rh.floor_trace(x, 0) == x).sum() == 3       # off: unchanged
    members = np.full((4, 400, 1), 0.0004)              # drizzle residue
    obs = np.zeros((400, 1))
    bare = rh.observation_ranks(members, obs, _rng())
    assert (bare == 0).all()                            # no floor: always rank 0
    floored = rh.observation_ranks(rh.floor_trace(members, 0.1), obs, _rng())
    assert np.bincount(floored.ravel(), minlength=5).min() > 50


def test_trace_tag_and_counts_names(tmp_path):
    assert rh.trace_tag(0.1) == "" and rh.trace_tag(0) == "_notrace"
    assert rh.trace_tag(0.25) == "_trace0p25"
    case = _case(tmp_path, truth_files="mrms")
    assert rh.counts_path(case).name.endswith("_6km_withspinup.csv")
    assert rh.counts_path(case, trace_mm=0).name.endswith(
        "_6km_notrace_withspinup.csv")


def test_lead_bands():
    assert rh.lead_band(3) == "lead <= 4 h" and rh.lead_band(6) == "lead 5-7 h"
    assert rh.lead_band(12) == "lead > 7 h"


def test_full_windows_keep_only_exact_member_counts_and_list_members():
    rows = []
    for end, nh in (("w1", 16), ("w2", 12)):
        rows += _rows("hafs", n=nh, end=end, case="c1")
        rows += _rows("hfsa", n=nh // 2, end=end, case="c1")
        rows += _rows("hfsb", n=nh // 2, end=end, case="c1")
        rows += _rows("wofs", n=18, end=end, case="c1")
    for r in rows:
        r["members"] = ("m00-m17" if r["source"] == "wofs" else
                        ";".join(f"{c}+{l}" for c in ("HFSA", "HFSB")
                                 for l in (6, 12)))
    df = pd.DataFrame(rows)
    w = rh.full_windows(df, 16)
    assert list(w.index.get_level_values("window_end")) == ["w1"]
    assert rh.full_windows(df, 20).empty
    comps = rh.compositions(df[df["source"] == "hfsa"])
    assert comps[0][1] == 2 and "HFSA +6 +12 h" in comps[0][0]
    assert rh.compositions(df[df["source"] == "wofs"])[0][0] == "m00-m17"


def test_full_ensemble_figure_has_a_member_panel_and_a_window_list(tmp_path):
    case = _case(tmp_path, truth_files="mrms")
    case.truth_source = "mrms"
    case.hafs_include_spinup = False
    path = rh.rank_hist_case(case, log=lambda *a: None)
    df = pd.read_csv(path)
    assert (df["trace_mm"] == 0.1).all()
    hafs = df[(df["source"] == "hafs") & (df["cells"] == "all")]
    assert hafs["members"].str.contains(r"HFSA\+").all()
    figs = tmp_path / "f"
    made = rh.make_all(path.parent, figs, "6km", "exclude",
                       only=("full", "leads"), full_members=(8, 16),
                       log=lambda *a: None)
    names = [p.name for p in made]
    assert "rank_full_K8_either_6km.png" in names
    assert not any("K16" in n for n in names)           # none qualifies
    assert any(n.startswith("rank_leads_") for n in names)
    assert (figs / "rank_full_K8_windows_6km.csv").exists()


def test_rain_threshold_counts_and_presentation_style_of_the_full_figure(tmp_path):
    case = _case(tmp_path, truth_files="mrms")
    case.truth_source = "mrms"
    case.hafs_include_spinup = False
    path = rh.rank_hist_case(case, log=lambda *a: None, rain_mm=1.0)
    assert path.name.endswith("_6km_rain1.csv")
    df = pd.read_csv(path)
    assert (df["trace_mm"] == 1.0).all() and (df["wet_mm"] == 1.0).all()
    figs = tmp_path / "f"
    made = rh.make_all(path.parent, figs, "6km", "exclude", only=("full",),
                       full_members=(8,), rain_mm=1.0,
                       styles=("full", "presentation"), log=lambda *a: None)
    names = sorted(p.name for p in made)
    assert names == ["rank_full_K8_either_6km_rain1.png",
                     "rank_full_K8_either_6km_rain1_presentation.png"]
    assert all((figs / n).stat().st_size > 3000 for n in names)
    # a threshold with no counts is skipped, not fatal, from the command line
    rh.main(["--csv-dir", str(path.parent), "--fig-dir", str(figs), "--res",
             "6km", "--first-bucket", "exclude", "--only", "full",
             "--full-members", "8", "--rain-mm", "1", "7"])
