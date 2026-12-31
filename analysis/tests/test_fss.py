"""Tests for the Fractions Skill Score module (fss.py)."""
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fss


def brute(f, o, mask, tf, to, a):
    """FSS and FBS by loops: the definition, with no summed-area tables."""
    h = a // 2
    H, W = f.shape
    pf, po = [], []
    for i in range(h, H - h):
        for j in range(h, W - h):
            if not mask[i, j]:
                continue
            bf, bo = f[i - h:i + h + 1, j - h:j + h + 1], o[i - h:i + h + 1, j - h:j + h + 1]
            if np.isnan(bf).any() or np.isnan(bo).any():
                continue
            pf.append((bf >= tf).mean())
            po.append((bo >= to).mean())
    pf, po = np.array(pf), np.array(po)
    fbs = np.mean((pf - po) ** 2)
    return fbs, 1 - fbs / (np.mean(pf ** 2) + np.mean(po ** 2)), len(pf)


@pytest.fixture
def fields():
    rng = np.random.default_rng(3)
    o = rng.gamma(0.4, 4.0, (23, 29))
    f = np.roll(o, 2, axis=1) * 1.3 + rng.normal(0, 0.3, o.shape).clip(0)
    mask = np.ones(o.shape, bool)
    mask[:3] = False
    o[10, 10] = np.nan
    return f, o, mask


@pytest.mark.parametrize("a", [1, 3, 5, 11])
def test_sums_match_the_definition(fields, a):
    f, o, mask = fields
    truth = fss.Truth(o, mask)
    v = fss.sums_for(f, truth, 2.0, 2.0, a, ~np.isfinite(f))
    fbs, score, n = brute(f, o, mask, 2.0, 2.0, a)
    assert v[0] == n
    got_fbs, got_fss = fss.fbs_fss(v)
    assert got_fbs == pytest.approx(fbs, rel=1e-12)
    assert got_fss == pytest.approx(score, rel=1e-12)


def test_perfect_forecast_scores_one_and_a_missing_value_drops_its_blocks(fields):
    f, o, mask = fields
    truth = fss.Truth(o, mask)
    v = fss.sums_for(np.nan_to_num(o), truth, 2.0, 2.0, 3)
    assert fss.fbs_fss(v)[1] == pytest.approx(1.0)
    assert v[0] == brute(np.nan_to_num(o), o, mask, 2.0, 2.0, 3)[2]
    assert v[0] < int(mask[1:-1, 1:-1].sum())          # the NaN's 9 blocks are out


def test_random_reference_is_the_event_fraction_at_the_grid_and_rises_with_scale():
    rng = np.random.default_rng(0)
    o = (rng.random((200, 200)) < 0.1) * 5.0        # uncorrelated events, p = 0.1
    f = (rng.random((200, 200)) < 0.1) * 5.0        # an independent random forecast
    mask = np.ones(o.shape, bool)
    truth = fss.Truth(o, mask)
    refs, scores = [], []
    for a in (1, 3, 9, 21):
        v = fss.sums_for(f, truth, 1.0, 1.0, a)
        refs.append(2 * v[10] / v[11])
        scores.append(fss.fbs_fss(v)[1])
    assert refs[0] == pytest.approx(0.1, abs=0.01)
    assert refs == sorted(refs) and refs[-1] > 0.5
    # the reference is what an actual random forecast scores
    assert scores == pytest.approx(refs, abs=0.03)


def test_pooling_adds_sums_and_builds_hafs_from_hfsa_and_hfsb():
    base = {c: 0.0 for c in fss.SUM_COLUMNS}

    def row(source, **kw):
        r = dict(base, case="c", storm="s", deployment="d", truth="mrms",
                 source=source, lead_h=6.0, thresh_type="mm", thresh=1.0, cells=3)
        r.update(n_runs=1, n_valid=100, sum_f=10, sum_o=10, sum_ff=8, sum_oo=8,
                 sum_fo=4, ref_num=1.0, ref_den=16.0)
        r.update(kw)
        return r
    df = pd.DataFrame([row("hfsa"), row("hfsb", sum_fo=8), row("wofs")])
    p = fss.pool(df)
    h = p[p.source == "hafs"].iloc[0]
    assert h["n_valid"] == 200 and h["fss"] == pytest.approx(2 * 12 / 32)
    a = p[p.source == "hfsa"].iloc[0]
    assert a["fss"] == pytest.approx(0.5) and a["fss_useful"] == pytest.approx(0.55)
    assert a["fss_random"] == pytest.approx(2 / 16)
    assert a["skill"] == pytest.approx((0.5 - 0.125) / (1 - 0.125))


def test_run_fss_end_to_end_on_a_tiny_case(tmp_path, monkeypatch):
    import accum_windows as aw
    import masks
    import netCDF4
    import fss as F
    lat, lon = np.meshgrid(np.linspace(27, 30, 16), np.linspace(-97, -94, 18),
                           indexing="ij")
    rng = np.random.default_rng(1)
    obs = rng.gamma(0.5, 3.0, lat.shape)
    wd, hd, od = tmp_path / "wofs", tmp_path / "hafs", tmp_path / "obs"
    for d in (wd, hd, od):
        d.mkdir()

    def write(path, fields):
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("y", lat.shape[0])
            nc.createDimension("x", lat.shape[1])
            for n, a in (("lat", lat), ("lon", lon)):
                nc.createVariable(n, "f4", ("y", "x"))[:] = a
            for n, a in fields.items():
                nc.createVariable(n, "f4", ("y", "x"))[:] = a
    write(od / "2024070815_mrms_3km.nc", {"precip": obs})
    write(wd / "2024070815_i202407081200_wofs_3km.nc",
          {f"rain_mm_m{k:02d}": np.roll(obs, k, 1) for k in range(3)})
    write(hd / "2024070815_i2024070700_hfsb_3km.nc", {"precip": obs * 1.2})
    case = SimpleNamespace(
        case_slug="x", storm_name="Beryl", deployment="d1", truth_source="mrms",
        wofs_available=True, mask_path=tmp_path / "m.nc", res_label="3km",
        res_km=3.0, res_suffix="", wofs_regrid_3h_dir=wd,
        hafs_models={"HFSB": None}, hafs_regrid_dir_for=lambda c: hd,
        valid_start=datetime(2024, 7, 8, 12), valid_end=datetime(2024, 7, 8, 15),
        grid_stat=SimpleNamespace(thresholds_mm=(1.0, 5.0)),
        ensemble_regrid_dir=tmp_path / "data" / "ensemble-regrid" / "x",
        obs_window_path=lambda s, e: od / f"{e:%Y%m%d%H}_mrms_3km.nc")
    (tmp_path / "m.nc").write_text("x")
    monkeypatch.setattr(masks, "read_mask", lambda p: np.ones(lat.shape, bool))
    out = F.fss_case(case, log=lambda *a: None, cells=(1, 3, 5), pcts=(90.0,))
    assert out == tmp_path / "data" / "grid-stat-fss" / "fss_counts_x.csv"
    df = pd.read_csv(out)
    assert set(df.source) == {"wofs", "hfsb"} and set(df.cells) == {1, 3, 5}
    w = df[(df.source == "wofs") & (df.thresh_type == "mm") & (df.thresh == 1.0)
           & (df.cells == 3)].iloc[0]
    assert w.n_runs == 3 and w.lead_h == 3          # three members of one init
    truth = fss.Truth(obs, np.ones(lat.shape, bool))
    vs = sum(fss.sums_for(np.roll(obs, k, 1), truth, 1.0, 1.0, 3) for k in range(3))
    assert w.sum_fo == pytest.approx(vs[5]) and w.n_valid == vs[0]
    assert fss.derive(df)["fss"].between(0, 1).all()
    assert (df[df.thresh_type == "pct"]["thresh"] == 90.0).all()


def test_compare_with_met_reads_the_nbrcnt_table_and_reports_zero_difference(
        tmp_path):
    import netCDF4
    lat, lon = np.meshgrid(np.linspace(27, 30, 16), np.linspace(-97, -94, 18),
                           indexing="ij")
    rng = np.random.default_rng(2)
    obs, member = rng.gamma(0.5, 3.0, lat.shape), rng.gamma(0.5, 3.0, lat.shape)
    od, wd = tmp_path / "obs", tmp_path / "wofs"
    od.mkdir()
    wd.mkdir()

    def write(path, fields):
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("y", lat.shape[0])
            nc.createDimension("x", lat.shape[1])
            for n, a in (("lat", lat), ("lon", lon)):
                nc.createVariable(n, "f4", ("y", "x"))[:] = a
            for n, a in fields.items():
                nc.createVariable(n, "f4", ("y", "x"))[:] = a
    write(od / "2024070815_mrms_3km.nc", {"precip": obs})
    write(wd / "2024070815_i202407081200_wofs_3km.nc",
          {"rain_mm_m00": member, "rain_mm_m01": member * 0.5})
    mask = np.ones(lat.shape, bool)
    truth = fss.Truth(obs, mask)
    rows = []
    for t in (1.0, 5.0):
        for a in (3, 7):
            fbs, score = fss.fbs_fss(fss.sums_for(member, truth, t, t, a))
            rows.append({"source": "wofs", "member": "00",
                         "init_time": "2024-07-08 12:00",
                         "valid_end": "2024-07-08 15:00", "thresh_mm": t,
                         "nbr_cells": a, "fbs": round(fbs, 5), "fss": round(score, 5)})
    table = tmp_path / "nbrcnt.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    case = SimpleNamespace(
        stat_csv_path=lambda lt: table, res_km=3.0, res_label="3km",
        grid_stat=SimpleNamespace(widths_km=(6.0, 18.0)), truth_source="mrms",
        wofs_window_path=lambda e, i: wd / f"{e:%Y%m%d%H}_i{i:%Y%m%d%H%M}_wofs_3km.nc",
        obs_window_path=lambda s, e: od / f"{e:%Y%m%d%H}_mrms_3km.nc")
    lines = []
    fss.compare_with_met(case, mask, log=lines.append)
    assert any("largest |FSS difference|" in l for l in lines)
    worst = float(lines[-1].split("difference")[1].split()[1])
    assert worst < 1e-5
