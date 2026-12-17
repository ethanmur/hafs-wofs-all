cd /work2/noaa/aoml-hafs1/emurray/ppgc-hafs/hafs-wofs-all
CSV=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat/csvs
OUT=/work2/noaa/aoml-hafs1/emurray/ppgc-hafs/data/grid-stat/pooled
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag _3km --matched leads --n-boot 1000 --seed 0
python -u analysis/bootstrap_stats.py --csv-dir "$CSV" --out-dir "$OUT" --tag _3km --matched windows --n-boot 1000 --seed 0
