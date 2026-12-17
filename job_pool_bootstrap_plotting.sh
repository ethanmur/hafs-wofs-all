#!/bin/bash
set -e
REPO=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/hafs-wofs-all
CSV=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat/csvs
POOLED=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat/csvs_pooled
FIGS=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/figures/stats-categorical-continuous

module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hafs
cd "$REPO"

# new samples for the lead curves and the all-leads figures
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$POOLED" --tag _3km \
    --matched fixed --n-boot 1000 --seed 0 --no-loo
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$POOLED" --tag _3km \
    --matched windows --pool-leads --n-boot 1000 --seed 0 --no-loo

# the figures (also needs boot_all_*_3km_matched_leads.csv, which you already have)
python -u analysis/plot_stats.py --pooled-dir "$POOLED" --fig-dir "$FIGS" --tag _3km
ls "$FIGS" | wc -l      # expect 117
