"""Trim project data down to the small files the AMS 2027 example figures need.

    python analysis/trim_data_ams_2027.py rank-ladder \\
        --csv-dir $ROOT/data/rank-hist [--out-dir /home/emurray/ams-2027/example-data]

The figure code lives in its own project (Hurricane-Rainfall-Figures-AMS-2027) and
reads only what this script writes to its example-data folder, so it never touches
the big project data. One operation per figure family; add new ones to OPERATIONS.

rank-ladder   the rain-threshold ladder of the rank histograms. Needs the counts
              made with `run.py <case> rank-hist --rain-mm T` for each T of the
              ladder (default 0.1 0.5 1 2 5 10 mm per 3 h). Writes
              rank_ladder_<res>.csv, one row per storm, threshold, ensemble,
              member count and rank:
                  storm, rain_mm, source, n_members, rank, count
              (the `either` cells only; counts add, so any pooling is a sum).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rank_hist as rh

DEFAULT_OUT = Path("/home/emurray/ams-2027/example-data")
LADDER_MM = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
LADDER_COLUMNS = ["storm", "rain_mm", "source", "n_members", "rank", "count"]


def rank_ladder(csv_dir, out_dir, thresholds=LADDER_MM, res="3km",
                first_bucket="include", cells="either", log=print):
    """Write rank_ladder_<res>.csv; returns its path."""
    spin = "_withspinup" if first_bucket == "include" else ""
    parts, missing = [], []
    for t in thresholds:
        paths = sorted(Path(csv_dir).glob(
            f"rank_counts_*_{res}{rh.trace_tag(0, t)}{spin}.csv"))
        if not paths:
            missing.append(t)
            continue
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        df = df[df["cells"] == cells]
        grp = (df.groupby(["storm", "source", "n_members", "rank"],
                          as_index=False)["count"].sum())
        grp.insert(1, "rain_mm", float(t))
        parts.append(grp)
        log(f"  {t:g} mm: {len(paths)} case files, {df['storm'].nunique()} "
            f"storms, {int(df['count'].sum()):,} cells")
    if not parts:
        raise SystemExit(
            f"trim_data_ams_2027: no rank_counts_*_{res}_rain<T>{spin}.csv in "
            f"{csv_dir}; run `run.py <case> rank-hist --rain-mm T` for each of "
            f"{', '.join(f'{t:g}' for t in thresholds)}")
    if missing:
        log("  missing thresholds (skipped): "
            + ", ".join(f"{t:g}" for t in missing))
    out = pd.concat(parts, ignore_index=True)[LADDER_COLUMNS]
    path = Path(out_dir) / f"rank_ladder_{res}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log(f"Wrote {path} ({len(out)} rows, "
        f"{path.stat().st_size / 1024:.0f} kB)")
    return path


OPERATIONS = {"rank-ladder": rank_ladder}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("operation", choices=sorted(OPERATIONS))
    ap.add_argument("--csv-dir", required=True,
                    help="folder with the rank_counts_*.csv (data/rank-hist)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT),
                    help=f"example-data folder (default {DEFAULT_OUT})")
    ap.add_argument("--rain-mm", type=float, nargs="+", default=list(LADDER_MM),
                    metavar="T", help="thresholds of the ladder")
    ap.add_argument("--res", default="3km")
    ap.add_argument("--first-bucket", choices=("exclude", "include"),
                    default="include")
    a = ap.parse_args(argv)
    rank_ladder(a.csv_dir, a.out_dir, tuple(a.rain_mm), a.res, a.first_bucket)


if __name__ == "__main__":
    main(sys.argv[1:])
