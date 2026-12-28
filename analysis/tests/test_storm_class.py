"""Tests for the storm-position classification: region rules, coast distance on a
synthetic coast, class / stage logic, the per-window table with HAFS centers, hand
overrides, the counts and the figures."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import adeck
import storm_class as sc
import storm_class_plots as scp
from test_track_plots import _adeck, case  # noqa: F401  (case is a fixture)

T = datetime
# land north of 29.05N, 90W to 78W: the synthetic storm moves north along 84W
LAND = box(-90.0, 29.05, -78.0, 35.0)


def test_region_rules_on_known_landfalls():
    for (lat, lon), want in {
            (26.7, -82.2): "gulf",       # Cayo Costa, Ian
            (27.6, -80.4): "east",       # Vero Beach, Nicole
            (29.8, -83.6): "gulf",       # Keaton Beach, Idalia
            (29.1, -90.2): "gulf",       # Port Fourchon, Ida
            (26.9, -97.4): "gulf",       # Padre Island, Hanna
            (33.4, -79.2): "east",       # Georgetown SC
            (30.4, -115.9): "west",      # Baja California, Hilary
            (22.9, -109.9): "west",      # Cabo, Pacific side
            (20.2, -87.4): "other",      # Yucatan, Beryl
            (23.0, -82.0): "other"}.items():   # Cuba
        assert sc.region_of(lat, lon) == want, (lat, lon)


def test_class_and_stage_rules():
    assert sc.position_class(False, 120.0) == "ocean"
    assert sc.position_class(False, 74.0) == "coastal"      # offshore: 75 km
    assert sc.position_class(False, 76.0) == "ocean"
    assert sc.position_class(True, 24.0) == "coastal"       # inland: 25 km
    assert sc.position_class(True, 26.0) == "inland"
    assert sc.position_class(True, 60.0, land_km=100) == "coastal"
    assert sc.position_class(True, np.nan) == "inland"
    assert sc.position_class(False, np.nan) == "ocean"
    lf = T(2024, 9, 27, 0, 30)
    assert sc.stage_of(T(2024, 9, 26, 22, 30), lf) == "pre"
    assert sc.stage_of(T(2024, 9, 27, 0, 29), lf) == "pre"   # window holds it
    assert sc.stage_of(T(2024, 9, 27, 0, 30), lf) == "post"
    assert sc.stage_of(T(2024, 9, 27, 4, 30), lf) == "post"
    assert sc.stage_of(T(2024, 9, 27, 4, 30), None) == "none"
    falls = [(T(2024, 9, 1), 1, 1), (T(2024, 9, 5), 2, 2)]
    assert sc.active_landfall(falls, T(2024, 9, 4)) == falls[1]
    assert sc.active_landfall([], T(2024, 9, 4)) is None


def test_interpolation_is_linear_and_refuses_to_extrapolate():
    pts = [(T(2024, 1, 1, 0), 10.0, -80.0, 40.0, "TS"),
           (T(2024, 1, 1, 6), 12.0, -82.0, 60.0, "HU")]
    lat, lon, vmax, gap, status = sc.interpolate(pts, T(2024, 1, 1, 1, 30))
    assert (lat, lon, vmax) == pytest.approx((10.5, -80.5, 45.0))
    assert gap == 1.5 and status == "TS"
    assert sc.interpolate(pts, T(2024, 1, 1, 7)) is None
    assert sc.interpolate(pts, T(2023, 12, 31)) is None


def test_coast_distance_and_land_test_on_a_synthetic_coast():
    coast = sc.Coast(LAND)
    on, km, clat, clon = coast.query(28.05, -84.0)          # 1 degree offshore
    assert not on and km == pytest.approx(111.2, abs=1.5)
    assert clat == pytest.approx(29.05, abs=0.02)
    assert clon == pytest.approx(-84.0, abs=0.05)
    on, km, _, _ = coast.query(29.55, -84.0)                # 0.5 degree inland
    assert on and km == pytest.approx(55.6, abs=1.0)
    assert np.isnan(coast.query(5.0, -84.0)[1])             # nothing within reach


def _classify(case, **kw):
    case.valid_start, case.valid_end = T(2024, 9, 26, 18), T(2024, 9, 27, 12)
    best = sc.best_points(case.best_track)
    coast = sc.Coast(LAND)
    falls = sc.sl.landfalls([(t, la, lo, s) for t, la, lo, _, s in best],
                            coast.on_land)
    return best, falls, coast


def test_windows_get_class_stage_region_and_hafs_distances(case, tmp_path):
    best, falls, coast = _classify(case)
    assert len(falls) == 1 and falls[0][1] == pytest.approx(29.05, abs=0.02)
    tracks = adeck.parse_adeck(_adeck(tmp_path))
    cyc = lambda c, w: {"HFSA": [T(2024, 9, 26, 0), T(2024, 9, 26, 6)],      # noqa
                        "HFSB": [T(2024, 9, 26, 0)]}
    rows, hrows = sc.classify_windows(case, best, falls, coast,
                                      (28.0, -84.0), tracks, hafs_cycles=cyc)
    df = pd.DataFrame(rows).set_index(pd.to_datetime(
        pd.Series([r["window_end"] for r in rows])))
    got = list(zip(df["position_class"], df["stage"]))
    assert got == [("coastal", "pre"), ("coastal", "pre"), ("coastal", "post"),
                   ("inland", "post"), ("inland", "post"), ("inland", "post")]
    assert set(df["region"]) == {"gulf"} and set(df["region_basis"]) == {
        "landfall"}
    assert df["coast_km_signed"].iloc[0] < 0 < df["coast_km_signed"].iloc[-1]
    assert df["from_landfall_h"].iloc[2] == pytest.approx(1.0, abs=0.2)
    assert set(df["stage"]) == {"pre", "post"}      # no "at" class
    # the two HFSA cycles: one on the best track, one 0.3 degree east
    assert (df["hfsa_n"] == 2).all() and (df["hfsb_n"] == 1).all()
    assert df["hfsa_err_km_max"].iloc[0] == pytest.approx(29, abs=4)
    assert df["hfsb_err_km_mean"].iloc[0] < 2
    assert len(hrows) == 6 * 3 and {r["config"] for r in hrows} == {"HFSA",
                                                                     "HFSB"}


def test_only_us_landfalls_count_cuba_never_makes_a_window_post(case):
    cuba = box(-90.0, 19.0, -78.0, 23.0)               # land south of the storm
    us = LAND
    case.valid_start, case.valid_end = T(2024, 9, 26, 18), T(2024, 9, 27, 12)
    # a track over Cuba, back over the water, then onto the US coast
    pts = [(T(2024, 9, 26, 18) + timedelta(hours=3 * i), la, -84.0, 50.0, "HU")
           for i, la in enumerate([21.0, 22.0, 25.0, 27.0, 28.5, 30.0, 31.0])]
    from shapely.ops import unary_union
    both = sc.Coast(unary_union([cuba, us]))
    falls_all = sc.sl.landfalls([(t, la, lo, s) for t, la, lo, _, s in pts],
                                both.on_land)
    falls_us = sc.sl.landfalls([(t, la, lo, s) for t, la, lo, _, s in pts],
                               sc.Coast(us).on_land)
    assert len(falls_all) == 1 and len(falls_us) == 1   # first fix is on Cuba
    rows, _ = sc.classify_windows(case, pts, falls_us, both, (28.0, -84.0), {},
                                  hafs_cycles=lambda c, w: {})
    stages = [r["stage"] for r in rows]
    assert stages[:3] == ["pre"] * 3 and stages[-1] == "post"
    assert rows[0]["position_class"] == "inland"        # over Cuba, still pre


def test_leaving_the_us_over_canada_and_returning_is_not_a_new_landfall(case):
    from shapely.ops import unary_union
    south, canada, north = (box(-90, 29.05, -78, 35), box(-90, 35, -78, 40),
                            box(-90, 40, -78, 46))
    us, anyland = unary_union([south, north]), unary_union([south, canada,
                                                             north])
    case.valid_start, case.valid_end = T(2024, 9, 26, 18), T(2024, 9, 29, 6)
    lats = [27, 28, 30, 33, 36, 38, 41, 43]            # 9 h apart: water, US,
    pts = [(T(2024, 9, 26, 18) + timedelta(hours=9 * i), la, -84.0, 50.0, "HU")
           for i, la in enumerate(lats)]              # Canada, then the US again
    trk = [(t, la, lo, st) for t, la, lo, _, st in pts]
    falls = sc.us_landfalls(trk, sc.Coast(us).on_land, sc.Coast(anyland).on_land)
    assert len(falls) == 1 and falls[0][1] == pytest.approx(29.05, abs=0.1)
    rows, _ = sc.classify_windows(case, pts, falls, sc.Coast(anyland),
                                  (30.0, -84.0), {},
                                  hafs_cycles=lambda c, w: {})
    land = [r for r in rows if r.get("on_land") is True]
    assert land and {r["stage"] for r in land} == {"post"}
    assert {r["landfall_time"] for r in land} == {falls[0][0]}


def test_windows_outside_the_track_are_marked_not_guessed(case):
    best, falls, coast = _classify(case)
    case.valid_start, case.valid_end = T(2024, 9, 28, 6), T(2024, 9, 28, 12)
    rows, _ = sc.classify_windows(case, best, falls, coast, (28.0, -84.0), {},
                                  hafs_cycles=lambda c, w: {})
    assert {r["position_class"] for r in rows} == {"no_track"}


def test_overrides_change_only_the_named_cells(tmp_path):
    df = pd.DataFrame({"case": ["c"] * 3, "window_end": [
        "2024-09-27 00:00:00", "2024-09-27 03:00:00", "2024-09-27 06:00:00"],
        "position_class": ["ocean", "coastal", "inland"],
        "coast_km_signed": [-60.0, 10.0, 90.0]})
    path = tmp_path / "overrides.csv"
    path.write_text("case,window_end,column,value\n"
                    "c,2024-09-27 03:00:00,position_class,inland\n"
                    "c,,coast_km_signed,5\n"
                    "other,,position_class,ocean\n")
    out = sc.apply_overrides(df, path)
    assert list(out["position_class"]) == ["ocean", "inland", "inland"]
    assert list(out["coast_km_signed"]) == [5.0, 5.0, 5.0]
    assert out["overridden"].iloc[1] == "coast_km_signed,position_class"
    assert out["overridden"].iloc[0] == "coast_km_signed"
    assert (sc.apply_overrides(df, tmp_path / "none.csv")["overridden"]
            == "").all()


def test_case_tables_summary_and_figures(case, tmp_path, capsys):
    case.valid_start, case.valid_end = T(2024, 9, 26, 18), T(2024, 9, 27, 12)
    df = sc.classify_case(case, land=LAND, us_land=LAND, log=lambda *a: None)
    path = sc.table_path(case)
    assert path.exists() and sc.hafs_path(case).exists()
    assert path.parent.name == "storm-class" and path.parent.parent.name == "data" \
        or path.parent.name == "storm-class"
    assert len(df) == 6 and df["stage"].tolist()[0] == "pre"
    counts = sc.summarize(path.parent, log=lambda *a: None)
    assert counts["windows"].max() == 6
    assert (path.parent / "storm_class_summary.csv").exists()
    made = scp.plot_storm_class(case, log=lambda *a: None)
    names = sorted(p.name for p in made)
    assert names[0].startswith("storm-class-track_")
    assert any(n.startswith("storm-class-windows_") and n.endswith("_p1.png")
               for n in names)
    assert all(p.exists() and p.parent == sc.figure_dir(case) for p in made)
