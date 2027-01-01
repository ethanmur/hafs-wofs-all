"""Tests for the AMS 2027 data trim and the rain-threshold tags of rank-hist."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rank_hist as rh
import trim_data_ams_2027 as trim

FIGURE_CODE = (Path(__file__).resolve().parents[3] / "ams-2027-creation"
               / "Hurricane-Rainfall-Figures-AMS-2027"
               / "rank_hist_threshold_ladder.ipynb")


def _counts(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def _rows(storm, source, n, ranks, cells="either"):
    return [{"storm": storm, "source": source, "n_members": n, "cells": cells,
             "rank": k, "count": c} for k, c in enumerate(ranks)]


def test_rain_tag_and_count_file_names():
    assert rh.trace_tag(0.1) == "" and rh.trace_tag(0) == "_notrace"
    assert rh.trace_tag(0.1, 1.0) == "_rain1"
    assert rh.trace_tag(0.1, 0.5) == "_rain0p5"


def test_ladder_pools_storms_and_keeps_only_either_cells(tmp_path):
    for t, tail in ((1.0, 10), (5.0, 30)):
        rows = (_rows("A", "wofs", 2, [tail, 5, 20])
                + _rows("A", "wofs", 2, [99, 99, 99], cells="all")
                + _rows("B", "hafs", 3, [4, 4, 4, 4]))
        _counts(tmp_path / f"rank_counts_x_3km{rh.trace_tag(0, t)}_withspinup.csv",
                rows)
    out = trim.rank_ladder(tmp_path, tmp_path / "out", (1.0, 5.0, 10.0),
                           log=lambda *a: None)
    df = pd.read_csv(out)
    assert list(df.columns) == trim.LADDER_COLUMNS
    assert set(df["rain_mm"]) == {1.0, 5.0}              # 10 mm had no files
    assert (df["count"] != 99).all()                       # `all` cells dropped
    assert df[(df.rain_mm == 5.0) & (df.source == "wofs")
              & (df["rank"] == 0)]["count"].iloc[0] == 30


def test_ladder_without_any_counts_says_what_to_run(tmp_path):
    with pytest.raises(SystemExit, match="--rain-mm"):
        trim.rank_ladder(tmp_path, tmp_path, log=lambda *a: None)


def test_figure_tails_are_one_when_flat_and_the_plot_renders(tmp_path):
    import json
    import matplotlib
    matplotlib.use("Agg")
    cells = json.load(open(FIGURE_CODE))["cells"]
    ladder = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("ladder", loader=None))
    ladder.__dict__.update(DATA=tmp_path, FIG=tmp_path, RES="3km")
    pd.DataFrame([{"storm": "A", "rain_mm": 1.0, "source": "wofs", "n_members": 2,
                   "rank": k, "count": 1} for k in range(3)]).to_csv(
        tmp_path / "rank_ladder_3km.csv", index=False)
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for src in code[:3]:                      # settings, imports + load, functions
        exec(src.replace('Path("../example-data")', "DATA")
                .replace('Path("../example-figures")', "FIG"), ladder.__dict__)
    rows = []
    for t, tail in ((0.5, 1.0), (1.0, 2.0)):             # tail factor of the ends
        for src, n in (("wofs", 18), ("hafs", 8)):
            ranks = np.full(n + 1, 100.0)
            ranks[0] *= tail
            ranks[-1] *= tail
            rows += [{"storm": "A", "rain_mm": t, "source": src, "n_members": n,
                      "rank": k, "count": c} for k, c in enumerate(ranks)]
    df = pd.DataFrame(rows)
    t = ladder.tails(df)
    two = t[(t.rain_mm == 1.0) & (t.source == "wofs")].iloc[0]
    assert two["below"] == pytest.approx(19 * 2.0 / (17 + 2 * 2.0))   # end bins x2
    assert two["above"] == pytest.approx(two["below"])
    flat = t[(t.rain_mm == 0.5) & (t.source == "wofs")].iloc[0]
    assert flat["below"] == pytest.approx(19 / (17 + 2.0))             # tail = 1
    ladder.plot(df, tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 5000


def _write_nc(path, fields, lat, lon):
    import netCDF4
    ny, nx = lat.shape
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("y", ny)
        nc.createDimension("x", nx)
        for name, arr in (("lat", lat), ("lon", lon)):
            nc.createVariable(name, "f4", ("y", "x"))[:] = arr
        for name, arr in fields.items():
            nc.createVariable(name, "f4", ("y", "x"))[:] = arr


def test_snapshot_writes_the_three_fields_for_the_picked_runs(tmp_path,
                                                              monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace
    import deployment_case
    import netCDF4
    lat, lon = np.meshgrid(np.linspace(27, 30, 4), np.linspace(-97, -94, 5),
                           indexing="ij")
    wd, hd, od = tmp_path / "wofs", tmp_path / "hafs", tmp_path / "obs"
    for d in (wd, hd, od):
        d.mkdir()
    members = {f"rain_mm_m{k:02d}": np.full(lat.shape, float(k)) for k in range(5)}
    _write_nc(wd / "2024070815_i202407081200_wofs_3km.nc", members, lat, lon)
    _write_nc(wd / "2024070815_i202407081500_wofs_3km.nc", members, lat, lon)
    _write_nc(hd / "2024070815_i2024070700_hfsb_3km.nc",
              {"precip": np.full(lat.shape, 7.0)}, lat, lon)
    _write_nc(od / "mrms.nc", {"precip": np.full(lat.shape, 9.0)}, lat, lon)
    case = SimpleNamespace(
        wofs_regrid_3h_dir=wd, res_label="3km", case_slug="2024_02l_beryl_x",
        storm_name="Beryl", deployment="20240708_d1", truth_source="mrms",
        best_track=tmp_path / "bal022024.dat",
        hafs_regrid_dir_for=lambda c: hd, obs_window_path=lambda s, e: od / "mrms.nc")
    monkeypatch.setattr(deployment_case, "from_yaml", lambda *a, **k: case)
    import best_track as bt
    import adeck
    monkeypatch.setattr(bt, "parse_bdeck_full", lambda p: [
        {"t": datetime(2024, 7, 8, h), "lat": 28.0 + h / 10, "lon": -96.0}
        for h in (6, 12, 18)])
    (tmp_path / "bal022024.dat").write_text("x")
    monkeypatch.setattr(adeck, "parse_adeck", lambda p: {("HFSB", datetime(
        2024, 7, 7, 0)): [(datetime(2024, 7, 8, h), 27.5, -95.5, 50.0)
                          for h in (12, 15, 18)]})
    import track_plots
    monkeypatch.setattr(track_plots, "adeck_path", lambda c: tmp_path / "a.dat")
    (tmp_path / "a.dat").write_text("x")
    out = trim.snapshot("x.yaml", "2024-07-08 15", tmp_path / "out", 3,
                        wofs_init="202407081200", hafs_init="2024070700",
                        log=lambda *a: None)
    with netCDF4.Dataset(out) as nc:
        assert nc["wofs"][:].mean() == 3 and nc["hafs"][:].mean() == 7
        assert nc["truth"][:].mean() == 9
        assert nc.hafs_lead_h == 39 and nc.wofs_member == 3
        assert nc.window_start == "2024-07-08 12Z" and nc.truth == "MRMS"
        assert list(nc["best_hours"][:]) == [-9, -3, 3]
        assert list(nc["hafs_track_hours"][:]) == [-3, 0, 3]
        assert nc["hafs_track_lat"][:].mean() == 27.5
    with pytest.raises(SystemExit, match="available"):
        trim.snapshot("x.yaml", "2024-07-08 15", tmp_path / "out",
                      hafs_init="2024070600", log=lambda *a: None)
    with pytest.raises(SystemExit, match="member 9"):
        trim.snapshot("x.yaml", "2024-07-08 15", tmp_path / "out", 9,
                      log=lambda *a: None)


def test_snapshot_series_stacks_every_window_of_the_hafs_cycle(tmp_path,
                                                               monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace
    import deployment_case
    import netCDF4
    lat, lon = np.meshgrid(np.linspace(27, 30, 4), np.linspace(-97, -94, 5),
                           indexing="ij")
    wd, hd, od = tmp_path / "wofs", tmp_path / "hafs", tmp_path / "obs"
    for d in (wd, hd, od):
        d.mkdir()
    members = {f"rain_mm_m{k:02d}": np.full(lat.shape, float(k)) for k in range(5)}
    for end, h in (("2024070812", 3.0), ("2024070815", 4.0), ("2024070818", 5.0)):
        _write_nc(hd / f"{end}_i2024070700_hfsb_3km.nc",
                  {"precip": np.full(lat.shape, h)}, lat, lon)
        _write_nc(od / f"{end}_mrms_3km.nc", {"precip": np.full(lat.shape, h * 10)},
                  lat, lon)
    _write_nc(hd / "2024070821_i2024070700_hfsb_3km.nc",      # no truth for it
              {"precip": np.full(lat.shape, 1.0)}, lat, lon)
    _write_nc(hd / "2024070812_i2024070612_hfsb_3km.nc",      # another cycle
              {"precip": np.full(lat.shape, 99.0)}, lat, lon)
    _write_nc(wd / "2024070815_i202407081200_wofs_3km.nc", members, lat, lon)
    _write_nc(wd / "2024070900_i202407081200_wofs_3km.nc", members, lat, lon)
    case = SimpleNamespace(
        wofs_regrid_3h_dir=wd, res_label="3km", case_slug="2024_02l_beryl_x",
        storm_name="Beryl", deployment="20240708_d1", truth_source="mrms",
        best_track=tmp_path / "bal022024.dat",
        hafs_regrid_dir_for=lambda c: hd, regrid_3h_dir_for=lambda s: od,
        obs_window_path=lambda s, e: od / f"{e:%Y%m%d%H}_mrms_3km.nc")
    monkeypatch.setattr(deployment_case, "from_yaml", lambda *a, **k: case)
    import best_track as bt
    import adeck
    import track_plots
    monkeypatch.setattr(bt, "parse_bdeck_full", lambda p: [
        {"t": datetime(2024, 7, 8, h), "lat": 28.0, "lon": -96.0}
        for h in (6, 12)])
    (tmp_path / "bal022024.dat").write_text("x")
    monkeypatch.setattr(adeck, "parse_adeck", lambda p: {})
    monkeypatch.setattr(track_plots, "adeck_path", lambda c: tmp_path / "a.dat")
    out, = trim.snapshot_series(["x.yaml"], tmp_path / "out", 3,
                                hafs_init="2024070700", log=lambda *a: None)
    with netCDF4.Dataset(out) as nc:
        # 08 12, 15, 18 (HAFS + truth), 21 (HAFS only), 09 00 (WoFS only)
        assert nc["hafs"].shape == (5, 4, 5)
        assert list(nc["end_hours"][:]) == [36, 39, 42, 45, 48]
        t = nc["truth"][:]
        assert list(t[:3].mean(axis=(1, 2))) == [30, 40, 50] and t[3:].mask.all()
        h = nc["hafs"][:]
        assert h[3].mean() == 1 and h[4].mask.all()
        w = nc["wofs"][:]
        assert w[1].mean() == 3 and w[4].mean() == 3 and w[0].mask.all()
        assert list(nc["best_hours"][:]) == [30, 36]
        assert nc.hafs_init == "2024-07-07 00Z" and "hafs_track_hours" not in nc.variables


def test_stats_counts_sums_members_and_drops_the_excluded_case(tmp_path):
    rows = []
    for case, src, member, lead in (
            ("2024_09l_helene_20240926_d1", "wofs", "00", 3),
            ("2024_09l_helene_20240926_d1", "wofs", "01", 3),
            ("2024_09l_helene_20240926_d1", "hfsa", "", 6),
            ("2024_02l_beryl_20240710_d1", "hfsa", "", 6)):   # excluded case
        rows.append({"case": case, "storm": "x", "deployment": "d1",
                     "truth": "mrms", "source": src, "member": member,
                     "init_time": "t", "valid_start": "s",
                     "valid_end": "2024-09-26 12:00", "lead_h": lead,
                     "thresh_mm": 10, "total": 100, "fy_oy": 1, "fy_on": 2,
                     "fn_oy": 3, "fn_on": 94})
    pd.DataFrame(rows).to_csv(tmp_path / "stat_ctc_2024_09l_helene_20240926_d1_3km.csv",
                              index=False)
    pd.DataFrame(rows[3:]).to_csv(
        tmp_path / "stat_ctc_2024_02l_beryl_20240710_d1_3km.csv", index=False)
    path = trim.stats_counts(tmp_path, tmp_path / "out", log=lambda *_: None)
    out = pd.read_csv(path)
    assert set(out["case"]) == {"2024_09l_helene_20240926_d1"}
    w = out[out["source"] == "wofs"].iloc[0]
    assert (w["fy_oy"], w["fn_on"]) == (2, 188)          # two members summed


def test_swath_series_writes_percent_of_members_per_window(tmp_path, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace
    import deployment_case
    import netCDF4
    lat, lon = np.meshgrid(np.linspace(27, 30, 4), np.linspace(-97, -94, 5),
                           indexing="ij")
    wd, hd, od = tmp_path / "wofs", tmp_path / "hafs", tmp_path / "obs"
    for d in (wd, hd, od):
        d.mkdir()
    members = {f"rain_mm_m{k:02d}": np.full(lat.shape, 10.0 * k) for k in range(4)}
    _write_nc(wd / "2024100912_i202410090900_wofs_3km.nc", members, lat, lon)
    _write_nc(hd / "2024100912_i2024100900_hfsa_3km.nc",
              {"precip": np.full(lat.shape, 30.0)}, lat, lon)
    _write_nc(hd / "2024100912_i2024100800_hfsb_3km.nc",
              {"precip": np.full(lat.shape, 5.0)}, lat, lon)
    _write_nc(od / "2024100912_mrms_3km.nc", {"precip": np.full(lat.shape, 40.0)},
              lat, lon)
    start = datetime(2024, 10, 9, 9)
    window = SimpleNamespace(start=start, end=datetime(2024, 10, 9, 12))
    case = SimpleNamespace(
        wofs_regrid_3h_dir=wd, res_label="3km", case_slug="2024_14l_milton_x",
        storm_name="Milton", deployment="20241009_d1", truth_source="mrms",
        plot_truth="mrms", best_track=None, hafs_include_spinup=False,
        valid_start=start, valid_end=window.end, hafs_models=("HFSA", "HFSB"),
        hafs_regrid_dir_for=lambda c: hd,
        obs_window_path=lambda s, e: od / f"{e:%Y%m%d%H}_mrms_3km.nc")
    monkeypatch.setattr(deployment_case, "from_yaml", lambda *a, **k: case)
    import accum_windows as aw
    monkeypatch.setattr(aw, "clock_windows", lambda a, b: [window])
    out, = trim.swath_series(["x.yaml"], tmp_path / "out", 25.4,
                             log=lambda *a: None)
    assert out.name == "swath_2024_14l_milton_x_ge25.4mm.nc"
    with netCDF4.Dataset(out) as nc:
        assert nc["wofs_pct"].shape == (1, 4, 5)
        assert nc["wofs_pct"][0].mean() == 25.0        # only the 30 mm member of 4
        assert nc["hafs_pct"][0].mean() == 50.0        # one of two cycles
        assert nc["truth"][0].mean() == 40
        assert (nc["n_wofs"][0], nc["n_hafs"][0]) == (4, 2)


def test_cases_map_copies_grids_and_tracks_and_skips_excluded(tmp_path,
                                                              monkeypatch):
    from types import SimpleNamespace
    import deployment_case
    (tmp_path / "bal022024.dat").write_text("b")
    cases = {}
    for slug, wofs in (("2024_02l_beryl_20240708_d1", True),
                       ("2024_02l_beryl_20240710_d1", True),       # excluded
                       ("2024_02l_beryl_20240709_d1", False)):     # no WoFS
        g = tmp_path / f"{slug}_3km_grid.json"
        g.write_text("{}")
        cases[slug] = SimpleNamespace(case_slug=slug, wofs_available=wofs,
                                      grid_json_path=g,
                                      best_track=tmp_path / "bal022024.dat")
    monkeypatch.setattr(deployment_case, "from_yaml",
                        lambda y, res_km=3: cases[Path(y).stem])
    out = trim.cases_map([f"{s}.yaml" for s in cases], tmp_path / "out",
                         log=lambda *a: None)
    assert [p.name for p in out] == ["2024_02l_beryl_20240708_d1_3km_grid.json"]
    assert (tmp_path / "out" / "bal022024.dat").exists()
