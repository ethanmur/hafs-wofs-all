"""Tests for the ensemble mean / probability-matched mean fields, the ensemble
source names, their MODEL tags, the pooling that ignores them when choosing
windows, the plot flags and the six-column comparison maps."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import accum_windows as aw
import ens_sources as es
import ensemble_fields as ef
import ensemble_plots as ep
import met_regrid
import plot_stats as pl
import pool_stats as ps
import stat_tables as st
import bootstrap_stats as bs
from test_eyeball_plots import _case
from test_pool_stats import _ctc

T = datetime


def test_mean_ignores_nan_members_and_is_nan_only_where_all_are():
    f = np.array([[[1., np.nan], [np.nan, 4.]], [[3., np.nan], [np.nan, 2.]]])
    m = ef.ensemble_mean(f)
    assert m[0, 0] == 2.0 and m[1, 1] == 3.0
    assert np.isnan(m[0, 1]) and np.isnan(m[1, 0])


def test_pmm_has_the_pooled_distribution_and_the_means_ranks():
    rng = np.random.default_rng(3)
    f = np.maximum(rng.normal(2, 5, (6, 30, 30)), 0)
    f[:, :4, :] = 0
    m, p = ef.ensemble_mean(f), ef.probability_matched_mean(f)
    assert p.max() > m.max()                         # the mean is smoothed
    assert p.max() <= f.max()
    assert (p[:4] == 0).all()                        # all-dry cells stay dry
    # same rank order as the mean (ties aside) and a pooled-quantile histogram
    assert np.corrcoef(m.ravel().argsort().argsort(),
                       p.ravel().argsort().argsort())[0, 1] > 0.85
    pooled = np.sort(f.ravel())
    assert np.isclose(np.mean(p), pooled.mean(), rtol=0.02)
    # monotone: a higher mean never gets a lower PMM value
    order = np.argsort(m.ravel(), kind="stable")
    assert (np.diff(p.ravel()[order]) >= 0).all()


def test_pmm_keeps_nan_cells_nan():
    f = np.ones((3, 2, 2))
    f[:, 0, 0] = np.nan
    p = ef.probability_matched_mean(f)
    assert np.isnan(p[0, 0]) and np.isfinite(p[1:]).all()


def test_source_names_labels_and_tags():
    assert len(es.SOURCES) == 8 and es.split("hafspmm") == ("hafs", "pmm")
    assert es.split("wofs") is None and not es.is_ensemble("hfsa")
    assert es.label("hafsmean") == "HAFS (A+B) ens. mean"
    assert es.ensemble_tag("wofsmean", T(2024, 10, 9, 15, 5)) == \
        "wofsmean_i202410091505"
    assert es.ensemble_tag("hfsapmm", T(2024, 10, 9, 12)) == \
        "hfsapmm_c2024100912"


def test_ensemble_tags_parse_with_the_right_lead():
    got = st.parse_model("wofsmean_i202410091500")
    assert got == {"source": "wofsmean", "member": "", "init": T(2024, 10, 9, 15)}
    got = st.parse_model("hafspmm_c2024100912")
    assert got["source"] == "hafspmm" and got["init"] == T(2024, 10, 9, 12)


def test_ensemble_sources_never_decide_the_matched_windows():
    df = pd.DataFrame([_ctc("wofs", 1, 1, 1, 1, window="w1"),
                       _ctc("wofs", 1, 1, 1, 1, window="w2"),
                       _ctc("hfsa", 1, 1, 1, 1, window="w2"),
                       _ctc("wofsmean", 1, 1, 1, 1, window="w1"),
                       _ctc("wofsmean", 1, 1, 1, 1, window="w2")])
    kept = ps.matched(df, "windows")
    assert set(kept["valid_end"]) == {"w2"}
    assert sorted(kept["source"]) == ["hfsa", "wofs", "wofsmean"]
    only_ens = pd.DataFrame([_ctc("wofsmean", 1, 1, 1, 1, window="w1")])
    assert ps.matched(only_ens, "windows").empty


def test_ensemble_pairs_are_paired_differences():
    assert ("wofspmm", "wofs") in bs.ENSEMBLE_PAIRS
    assert ("hafspmm", "hafsmean") in bs.ENSEMBLE_PAIRS
    assert all(a in es.SOURCES or a in es.MEMBER_SOURCES
               for a, _ in bs.ENSEMBLE_PAIRS)


def test_plot_flags_choose_sources_and_names():
    assert pl.choose_models() == pl.MODELS
    assert pl.choose_models(False, True, False) == pl.ENSEMBLE_MODELS["mean"]
    both = pl.choose_models(True, True, True)
    assert both[:3] == pl.MODELS and len(both) == 3 + 8
    assert pl.models_suffix() == ""
    assert pl.models_suffix(False, True, True) == "_nomembers-ensmean-enspmm"
    for m in both:                                     # every source drawable
        assert m in pl.COLOR and m in pl.MARKER and m in pl.LABEL
    greens = {pl.COLOR[m] for m in both}
    assert "#D55E00" not in greens                     # no red/green pairing


def test_bool_flag_parsing_and_nothing_to_plot(tmp_path):
    assert pl._bool("True") is True and pl._bool("false") is False
    with pytest.raises(Exception):
        pl._bool("maybe")
    with pytest.raises(SystemExit):
        pl.make_all(tmp_path, tmp_path, all_members=False)


def test_error_bars_are_off_by_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(pl, "make_all", lambda *a, **k: seen.update(k))
    pl.main(["--pooled-dir", "p", "--fig-dir", "f", "--sample-set",
             "matched"])
    assert seen["bands"] is False and seen["all_members"] is True
    assert seen["ensemble_mean"] is False and seen["ensemble_pmmean"] is False
    pl.main(["--pooled-dir", "p", "--fig-dir", "f", "--sample-set", "matched",
             "--ensemble-mean", "true", "--all-members", "false"])
    assert seen["ensemble_mean"] is True and seen["all_members"] is False


def test_build_and_plot_ensembles_on_synthetic_files(tmp_path, capsys):
    case = _case(tmp_path)
    case.hafs_include_spinup = False
    total = ef.build_ensembles_case(case)
    assert total["wofsmean"] == total["wofspmm"] > 0
    assert total["hafsmean"] == total["hfsamean"] == total["hfsbmean"]
    again = ef.build_ensembles_case(case)
    assert again == {}                                 # nothing rewritten
    files = sorted(case.ensemble_regrid_dir.glob("*_hafsmean_*.nc"))
    assert files and files[0].name.split("_")[1].startswith("i2024")
    lat, lon, vals = met_regrid.read_regridded(files[0])
    assert vals.shape == lat.shape or vals.ndim == 2
    written = ep.plot_ensembles(case, log=lambda *a: None)
    names = sorted(p.name.split("_")[0] for p in written)
    assert set(names) == {"ensmean", "enspmm"} and len(written) == 4
    assert all(p.exists() and p.parent == ep.ensemble_dir(case)
               for p in written)
