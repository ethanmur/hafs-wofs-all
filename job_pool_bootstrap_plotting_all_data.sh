#!/bin/bash
set -e
REPO=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/hafs-wofs-all
CSV=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat/csvs
OUT=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat/csvs_pooled
FIGS=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/figures/stats-categorical-continuous
TAG=_3km
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hafs
cd "$REPO"

for M in "" "--matched windows" "--matched leads"; do
    python -u analysis/pool_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG $M
done
# bootstrap: unmatched (lead curves) and pooled leads, then the matched samples
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG --level all storm
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG --pool-leads --no-loo
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG --matched leads
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG --matched windows
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG --matched fixed --no-loo
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag $TAG --matched windows --pool-leads --no-loo

python -u analysis/plot_stats.py --pooled-dir "$OUT" --fig-dir "$FIGS" --tag $TAG
