# HAFS 2022 retrospective rainfall from NOAA's S3 bucket: what was fetched, what is missing

Generated from `availability_<case>.csv` (written by `analysis/fetch_hafs_aws.py`) in
`data/rainfall-hafs-wofs/hafs-2022-aws/`. Source: `s3://noaa-nws-hafs-pds`, prefixes
`hfsa_retro/` and `hfsb_retro/`; parent-grid `APCP` 3 h bucket only (byte-range subset of each
`parent.atm.fXXX.grb2`). A file is "not on server" when its `.idx` or object returns HTTP 403/404.
The reason a file is absent is not known; the bucket carries no explanation.

A cycle counts only for leads whose 3 h bucket ends inside the case window, so each cycle
expects a different number of files.

## Ian (2022-09l), window 2022-09-25 12Z to 2022-09-29 12Z

### HFSA: 420 of 528 expected files on hand (108 missing)

| cycle | expected | on hand | missing leads |
|---|---|---|---|
| 2022092312 | 32 | 26 | f129-f144 |
| 2022092318 | 32 | 28 | f129-f138 |
| 2022092400 | 32 | 30 | f129-f132 |
| 2022092406 | 32 | 0 | **whole cycle absent** (f033-f126) |
| 2022092412 | 32 | 0 | **whole cycle absent** (f027-f120) |
| 2022092418 | 32 | 32 | - |
| 2022092500 | 32 | 0 | **whole cycle absent** (f015-f108) |
| 2022092506 | 32 | 32 | - |
| 2022092512 | 32 | 32 | - |
| 2022092518 | 30 | 30 | - |
| 2022092600 | 28 | 28 | - |
| 2022092606 | 26 | 26 | - |
| 2022092612 | 24 | 24 | - |
| 2022092618 | 22 | 22 | - |
| 2022092700 | 20 | 20 | - |
| 2022092706 | 18 | 18 | - |
| 2022092712 | 16 | 16 | - |
| 2022092718 | 14 | 14 | - |
| 2022092800 | 12 | 12 | - |
| 2022092806 | 10 | 10 | - |
| 2022092812 | 8 | 8 | - |
| 2022092818 | 6 | 6 | - |
| 2022092900 | 4 | 4 | - |
| 2022092906 | 2 | 2 | - |

Coverage by valid time (32 three-hour buckets in the window): 6-18 cycles per bucket (median 14); every bucket has at least one cycle.

Buckets with fewer than 8 cycles (the member rule in `hafs_inventory.py`): 4 of 32; first 2022-09-25 15Z, last 2022-09-26 00Z.

### HFSB: 516 of 528 expected files on hand (12 missing)

| cycle | expected | on hand | missing leads |
|---|---|---|---|
| 2022092312 | 32 | 26 | f129-f144 |
| 2022092318 | 32 | 28 | f129-f138 |
| 2022092400 | 32 | 30 | f129-f132 |
| 2022092406 | 32 | 32 | - |
| 2022092412 | 32 | 32 | - |
| 2022092418 | 32 | 32 | - |
| 2022092500 | 32 | 32 | - |
| 2022092506 | 32 | 32 | - |
| 2022092512 | 32 | 32 | - |
| 2022092518 | 30 | 30 | - |
| 2022092600 | 28 | 28 | - |
| 2022092606 | 26 | 26 | - |
| 2022092612 | 24 | 24 | - |
| 2022092618 | 22 | 22 | - |
| 2022092700 | 20 | 20 | - |
| 2022092706 | 18 | 18 | - |
| 2022092712 | 16 | 16 | - |
| 2022092718 | 14 | 14 | - |
| 2022092800 | 12 | 12 | - |
| 2022092806 | 10 | 10 | - |
| 2022092812 | 8 | 8 | - |
| 2022092818 | 6 | 6 | - |
| 2022092900 | 4 | 4 | - |
| 2022092906 | 2 | 2 | - |

Coverage by valid time (32 three-hour buckets in the window): 9-21 cycles per bucket (median 17); every bucket has at least one cycle.

## Nicole (2022-17l), window 2022-11-07 12Z to 2022-11-10 12Z

### HFSA: 42 of 348 expected files on hand (306 missing)

| cycle | expected | on hand | missing leads |
|---|---|---|---|
| 2022110512 | 24 | 0 | **whole cycle absent** (f051-f120) |
| 2022110518 | 24 | 0 | **whole cycle absent** (f045-f114) |
| 2022110600 | 24 | 0 | **whole cycle absent** (f039-f108) |
| 2022110606 | 24 | 0 | **whole cycle absent** (f033-f102) |
| 2022110612 | 24 | 0 | **whole cycle absent** (f027-f096) |
| 2022110618 | 24 | 0 | **whole cycle absent** (f021-f090) |
| 2022110700 | 24 | 0 | **whole cycle absent** (f015-f084) |
| 2022110706 | 24 | 0 | **whole cycle absent** (f009-f078) |
| 2022110712 | 24 | 0 | **whole cycle absent** (f003-f072) |
| 2022110718 | 22 | 0 | **whole cycle absent** (f003-f066) |
| 2022110800 | 20 | 0 | **whole cycle absent** (f003-f060) |
| 2022110806 | 18 | 0 | **whole cycle absent** (f003-f054) |
| 2022110812 | 16 | 0 | **whole cycle absent** (f003-f048) |
| 2022110818 | 14 | 0 | **whole cycle absent** (f003-f042) |
| 2022110900 | 12 | 12 | - |
| 2022110906 | 10 | 10 | - |
| 2022110912 | 8 | 8 | - |
| 2022110918 | 6 | 6 | - |
| 2022111000 | 4 | 4 | - |
| 2022111006 | 2 | 2 | - |

Coverage by valid time (24 three-hour buckets in the window): 0-6 cycles per bucket (median 1); **12 bucket(s) with no cycle at all**: 2022-11-07 15Z, 2022-11-07 18Z, 2022-11-07 21Z, 2022-11-08 00Z, 2022-11-08 03Z, 2022-11-08 06Z, 2022-11-08 09Z, 2022-11-08 12Z, 2022-11-08 15Z, 2022-11-08 18Z, 2022-11-08 21Z, 2022-11-09 00Z.

Buckets with fewer than 8 cycles (the member rule in `hafs_inventory.py`): 12 of 24; first 2022-11-09 03Z, last 2022-11-10 12Z.

### HFSB: 42 of 348 expected files on hand (306 missing)

| cycle | expected | on hand | missing leads |
|---|---|---|---|
| 2022110512 | 24 | 0 | **whole cycle absent** (f051-f120) |
| 2022110518 | 24 | 0 | **whole cycle absent** (f045-f114) |
| 2022110600 | 24 | 0 | **whole cycle absent** (f039-f108) |
| 2022110606 | 24 | 0 | **whole cycle absent** (f033-f102) |
| 2022110612 | 24 | 0 | **whole cycle absent** (f027-f096) |
| 2022110618 | 24 | 0 | **whole cycle absent** (f021-f090) |
| 2022110700 | 24 | 0 | **whole cycle absent** (f015-f084) |
| 2022110706 | 24 | 0 | **whole cycle absent** (f009-f078) |
| 2022110712 | 24 | 0 | **whole cycle absent** (f003-f072) |
| 2022110718 | 22 | 0 | **whole cycle absent** (f003-f066) |
| 2022110800 | 20 | 0 | **whole cycle absent** (f003-f060) |
| 2022110806 | 18 | 0 | **whole cycle absent** (f003-f054) |
| 2022110812 | 16 | 0 | **whole cycle absent** (f003-f048) |
| 2022110818 | 14 | 0 | **whole cycle absent** (f003-f042) |
| 2022110900 | 12 | 12 | - |
| 2022110906 | 10 | 10 | - |
| 2022110912 | 8 | 8 | - |
| 2022110918 | 6 | 6 | - |
| 2022111000 | 4 | 4 | - |
| 2022111006 | 2 | 2 | - |

Coverage by valid time (24 three-hour buckets in the window): 0-6 cycles per bucket (median 1); **12 bucket(s) with no cycle at all**: 2022-11-07 15Z, 2022-11-07 18Z, 2022-11-07 21Z, 2022-11-08 00Z, 2022-11-08 03Z, 2022-11-08 06Z, 2022-11-08 09Z, 2022-11-08 12Z, 2022-11-08 15Z, 2022-11-08 18Z, 2022-11-08 21Z, 2022-11-09 00Z.

Buckets with fewer than 8 cycles (the member rule in `hafs_inventory.py`): 12 of 24; first 2022-11-09 03Z, last 2022-11-10 12Z.

