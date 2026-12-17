cd /work2/noaa/aoml-hafs1/emurray/ppgc-hafs/hafs-wofs-all
python -u analysis/fetch_bdecks.py --adeck --storms 2023-09e,2024-02l,2024-09l,2024-14l
for case in 2023_09e_hilary_20230819_d1 2023_09e_hilary_20230820_d1 2023_09e_hilary_20230820_d2 \
            2024_02l_beryl_20240708_d1 2024_02l_beryl_20240708_d2 2024_02l_beryl_20240709_d1 \
            2024_02l_beryl_20240710_d1 2024_02l_beryl_20240710_d2 \
            2024_09l_helene_20240926_d1 2024_09l_helene_20240927_d1 2024_14l_milton_20241009_d1; do
    python -u analysis/run.py storms/$case.yaml plot-hafs-tracks --res-km 3
    python -u analysis/run.py storms/$case.yaml plot-tc-location --res-km 3
done
