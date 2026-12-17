#!/bin/bash
# E4 pooling + E4b bootstrap on a login node. Pure pandas/numpy, no MET, no sbatch.
REPO=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/hafs-wofs-all
DATA=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat
CSV=$DATA/csvs
OUT=$DATA/csvs_pooled
TAG=_3km                      # use _3km_coast50km for the 50 km buffer sensitivity run

module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hafs

cd "$REPO"
ls "$CSV"/stat_*"$TAG".csv | wc -l      # expect 66 (11 cases x 6 line types)

# E4: pooled scores, three levels (case / storm / all)
python -u analysis/pool_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag "$TAG"
# same windows for every source, and the strict same-window-and-lead sample
python -u analysis/pool_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag "$TAG" --matched windows
python -u analysis/pool_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag "$TAG" --matched leads

# E4b: bootstrap intervals + leave-one-storm-out, unmatched (for lead curves)
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag "$TAG" \
    --level all storm --n-boot 1000 --seed 0
# head-to-head: also writes the paired differences (bootdiff_*.csv)
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag "$TAG" \
    --matched leads --n-boot 1000 --seed 0
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag "$TAG" \
    --matched windows --n-boot 1000 --seed 0

ls -l "$OUT"
