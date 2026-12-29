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
               / "rank_hist_threshold_ladder.py")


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
    spec = importlib.util.spec_from_file_location("ladder", FIGURE_CODE)
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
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
    png = ladder.plot(df, tmp_path / "fig.png")
    assert Path(png).stat().st_size > 5000
