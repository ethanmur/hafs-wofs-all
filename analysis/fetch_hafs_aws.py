#!/usr/bin/env python3
"""Download HAFS retrospective 3 h rainfall from NOAA's public S3 bucket.

Source: s3://noaa-nws-hafs-pds (NOAA Open Data Dissemination, no account
needed), prefixes ``hfsa_retro/`` and ``hfsb_retro/``. Only Ian and Nicole
2022 are there, and only the parent-grid atmosphere files:

    <prefix>/<YYYYMMDD>/<HH>/<id>.<YYYYMMDDHH>.<hfsa|hfsb>.parent.atm.f<LLL>.grb2

Each file is hundreds of MB, but the rainfall is a few messages. Next to every
file sits an ``.idx`` listing the byte offset of every GRIB message, so this
script reads the idx, picks the APCP message whose accumulation is the 3 h
bucket ending at the lead (``<lead-3>-<lead> hour acc fcst``), and fetches only
those bytes with an HTTP Range request. Concatenated GRIB2 messages are a valid
GRIB2 file, so the subset keeps the original file name and lands in the same
layout analysis/hafs_inventory.py and `regrid-hafs` read:

    <out-dir>/<YYYY>-<id>/<HFSA|HFSB>/<YYYYMMDDHH>/<id>.<YYYYMMDDHH>.<model>.parent.atm.f<LLL>.grb2

A case is a storm plus a verification window. For each cycle, leads run every
3 h from f003 to the last bucket ending at or before the window end, keeping
only buckets that lie inside the window (valid time in (start, end]). Without
--cycles, cycles are every 6 h from ``--lookback-h`` before the window start up
to (not including) the window end; the 48 h default matches the member rule in
hafs_inventory.py.

Files already on disk are skipped, and each is written to ``.part`` first, so
an interrupted run can simply be repeated. Every file is checked as a whole
GRIB2 stream (message framing, ``7777`` trailers, message count) before it is
renamed into place.

Usage:
    python analysis/fetch_hafs_aws.py --case ian --configs HFSA --cycles 2022092700
    python analysis/fetch_hafs_aws.py --case ian --configs HFSA HFSB
    python analysis/fetch_hafs_aws.py --case nicole --dry-run
    python analysis/fetch_hafs_aws.py --case ian --window-start 2022-09-26T00 \\
        --window-end 2022-09-28T12 --out-dir DIR

--dry-run reads only the small idx files and reports what would be fetched and
roughly how many bytes.

With --tracks the script also fetches each cycle's small
``<id>.<init>.<model>.parent.trak.atcfunix`` forecast-track file (same folder,
same name) and writes ``<out-dir>/adeck/a<basin><NN><year>.dat``, an a-deck
holding those retro HFSA/HFSB tracks in the ATCF format `plot-hafs-tracks`
reads. The NHC a-deck for a 2022 storm does not hold these retro forecasts, so
do not run ``fetch_bdecks.py --adeck`` for 2022 (it keeps a file already there).

Every real run also writes ``<out-dir>/availability_<case>.csv``: one row per
(config, cycle, lead) in the window with its status (fetched, present,
not_on_server, failed), so missing cycles and leads are on record. Give
--report PATH to choose the file (it is also written under --dry-run then,
with status ``planned`` instead of ``fetched``).
"""

import argparse
import csv
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

BASE_URL = "https://noaa-nws-hafs-pds.s3.amazonaws.com"
RETRO_PREFIX = {"HFSA": "hfsa_retro", "HFSB": "hfsb_retro"}
OUT_DIR = Path("/Users/ethanmurray/files-research-postdoc/data/"
               "rainfall-hafs-wofs/hafs-2022-aws")

# Verification windows (UTC) for the retro storms on the bucket.
CASES = {
    "ian": {"storm_id": "09l", "year": 2022,
            "start": datetime(2022, 9, 25, 12), "end": datetime(2022, 9, 29, 12)},
    "nicole": {"storm_id": "17l", "year": 2022,
               "start": datetime(2022, 11, 7, 12), "end": datetime(2022, 11, 10, 12)},
}

BASIN_ATCF = {"l": "al", "e": "ep", "c": "cp"}   # storm-id letter -> a-deck prefix
CYCLE_H = 6
BUCKET_H = 3
LOOKBACK_H = 48
TIMEOUT_S = 60
RETRIES = 4

IDX_RE = re.compile(r"^(?P<num>\d+):(?P<offset>\d+):d=(?P<date>\d{10}):"
                    r"(?P<var>[^:]*):(?P<level>[^:]*):(?P<rest>.*)$")
ACC_RE = re.compile(r"^(?P<a>\d+)-(?P<b>\d+) hour acc fcst")


class NotOnServer(Exception):
    """The object does not exist in the bucket (HTTP 403/404)."""


# =============================================================================
# Pure logic (no network or file I/O)
# =============================================================================

def parse_time(text):
    """'2022-09-25T12', '2022-09-25 12', '2022092512' -> naive UTC datetime."""
    token = text.strip().replace("T", " ").replace("Z", "")
    for fmt in ("%Y-%m-%d %H", "%Y-%m-%d %H:%M", "%Y%m%d%H"):
        try:
            return datetime.strptime(token, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognized time {text!r} (expected e.g. 2022-09-25T12)")


def parse_idx(text):
    """Parse a wgrib2 .idx into dicts with int ``offset`` and the fields.

    Lines are returned in file order, which is also offset order.
    """
    entries = []
    for line in text.splitlines():
        match = IDX_RE.match(line.strip())
        if not match:
            continue
        entry = match.groupdict()
        entry["num"] = int(entry["num"])
        entry["offset"] = int(entry["offset"])
        entries.append(entry)
    if not entries:
        raise ValueError("no messages found in idx")
    return entries


def select_rain(entries, lead_h):
    """Indices of the APCP messages holding the 3 h bucket ending at lead_h."""
    picked = []
    for i, entry in enumerate(entries):
        if entry["var"] != "APCP":
            continue
        acc = ACC_RE.match(entry["rest"])
        if acc and int(acc["b"]) == lead_h and int(acc["b"]) - int(acc["a"]) == BUCKET_H:
            picked.append(i)
    return picked


def byte_ranges(entries, picked):
    """Inclusive (start, end) byte ranges of the picked messages.

    Adjacent messages are merged. A message's end is the byte before the next
    message; the last message in the file has end None (read to the end).
    """
    ranges = []
    for i in picked:
        start = entries[i]["offset"]
        end = entries[i + 1]["offset"] - 1 if i + 1 < len(entries) else None
        if ranges and ranges[-1][1] is not None and ranges[-1][1] + 1 == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    return ranges


def window_leads(init, start, end):
    """Leads (h) of the 3 h buckets of a cycle that lie inside (start, end].

    A bucket is named for its end, so a bucket is inside the window when its
    valid time is after ``start`` and no later than ``end``.
    """
    leads = []
    lead = BUCKET_H
    while init + timedelta(hours=lead) <= end:
        if init + timedelta(hours=lead) > start:
            leads.append(lead)
        lead += BUCKET_H
    return leads


def default_cycles(start, end, lookback_h=LOOKBACK_H):
    """6-hourly cycles from lookback_h before the window start up to the end."""
    first = start - timedelta(hours=lookback_h)
    cycles = []
    cur = first.replace(minute=0, second=0, microsecond=0)
    cur -= timedelta(hours=cur.hour % CYCLE_H)
    while cur < end:
        if cur >= first:
            cycles.append(cur)
        cur += timedelta(hours=CYCLE_H)
    return cycles


def file_name(storm_id, init, config, lead):
    return (f"{storm_id}.{init:%Y%m%d%H}.{config.lower()}"
            f".parent.atm.f{lead:03d}.grb2")


def object_key(storm_id, init, config, lead):
    return (f"{RETRO_PREFIX[config]}/{init:%Y%m%d}/{init:%H}/"
            f"{file_name(storm_id, init, config, lead)}")


def local_path(out_dir, year, storm_id, init, config, lead):
    """Same layout hafs_inventory.py walks."""
    return (Path(out_dir) / f"{year}-{storm_id}" / config / f"{init:%Y%m%d%H}"
            / file_name(storm_id, init, config, lead))


def grib_message_count(data):
    """Number of GRIB2 messages in ``data``; ValueError if it is not a clean
    stream of whole messages (bad framing, missing 7777 trailer, truncation).
    """
    pos = count = 0
    while pos < len(data):
        if data[pos:pos + 4] != b"GRIB":
            raise ValueError(f"no GRIB header at byte {pos}")
        if len(data) < pos + 16:
            raise ValueError("truncated GRIB header")
        total = int.from_bytes(data[pos + 8:pos + 16], "big")
        if pos + total > len(data) or data[pos + total - 4:pos + total] != b"7777":
            raise ValueError(f"message at byte {pos} is truncated or lacks 7777")
        pos += total
        count += 1
    if count == 0:
        raise ValueError("empty GRIB stream")
    return count


def track_key(storm_id, init, config):
    """Bucket key of a cycle's forecast track (ATCF a-deck lines, one model)."""
    return (f"{RETRO_PREFIX[config]}/{init:%Y%m%d}/{init:%H}/"
            f"{storm_id}.{init:%Y%m%d%H}.{config.lower()}.parent.trak.atcfunix")


def track_path(out_dir, year, storm_id, init, config):
    return (Path(out_dir) / f"{year}-{storm_id}" / config / f"{init:%Y%m%d%H}"
            / f"{storm_id}.{init:%Y%m%d%H}.{config.lower()}.parent.trak.atcfunix")


def adeck_file_name(storm_id, year):
    """'09l', 2022 -> 'aal092022.dat' (the NHC a-deck name for the storm)."""
    return f"a{BASIN_ATCF[storm_id[-1]]}{storm_id[:-1]}{year}.dat"


def check_track_text(text, config):
    """ValueError unless ``text`` is non-empty ATCF lines for ``config``."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty track file")
    for ln in lines:
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) < 8 or cols[4].upper() != config.upper():
            raise ValueError(f"not an ATCF {config} line: {ln[:60]!r}")
    return len(lines)


REPORT_FIELDS = ("case", "config", "init", "lead_h", "valid", "status", "detail")


def summarize_rows(rows):
    """Per (config, init): expected, have (fetched/present/planned), and the
    missing leads as compact text. ``rows`` are report dicts."""
    out = {}
    for r in rows:
        key = (r["config"], r["init"])
        item = out.setdefault(key, {"expected": 0, "have": 0, "missing": [],
                                    "failed": []})
        item["expected"] += 1
        if r["status"] in ("fetched", "present", "planned"):
            item["have"] += 1
        elif r["status"] == "not_on_server":
            item["missing"].append(int(r["lead_h"]))
        else:
            item["failed"].append(int(r["lead_h"]))
    return out


def lead_ranges(leads, step=BUCKET_H):
    """[3, 6, 9, 15] -> 'f003-f009, f015' (consecutive leads collapsed)."""
    if not leads:
        return ""
    leads = sorted(leads)
    parts, lo, prev = [], leads[0], leads[0]
    for lead in leads[1:] + [None]:
        if lead is not None and lead == prev + step:
            prev = lead
            continue
        parts.append(f"f{lo:03d}" if lo == prev else f"f{lo:03d}-f{prev:03d}")
        if lead is not None:
            lo = prev = lead
    return ", ".join(parts)


# =============================================================================
# Network and file I/O
# =============================================================================

def http_get(url, byte_range=None):
    """GET ``url`` (optionally a byte range) with retries; returns bytes.

    Raises NotOnServer for 403/404 (S3 answers 403 for a missing key in a
    bucket without list permission on the object) and RuntimeError after the
    retries are spent.
    """
    headers = {}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                body = resp.read()
                if byte_range is not None and resp.status != 206:
                    raise RuntimeError(f"range ignored (HTTP {resp.status})")
                if byte_range is not None and byte_range[1] is not None \
                        and len(body) != byte_range[1] - byte_range[0] + 1:
                    raise RuntimeError("short read")
                return body
        except urllib.error.HTTPError as err:
            if err.code in (403, 404):
                raise NotOnServer(url) from err
            last = err
        except (urllib.error.URLError, OSError, RuntimeError) as err:
            last = err
        if attempt < RETRIES:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: {last}")


def fetch_lead(storm_id, init, config, lead, dest, dry_run=False, get=http_get):
    """Fetch one file's rainfall messages to ``dest``.

    Returns (n_messages, n_bytes); n_bytes is a lower bound when the last
    message of the file is selected (its length is not in the idx). Raises
    NotOnServer if the file is not in the bucket, ValueError if the idx has no
    matching rainfall message or the downloaded bytes are not clean GRIB2.
    """
    url = f"{BASE_URL}/{object_key(storm_id, init, config, lead)}"
    entries = parse_idx(get(url + ".idx").decode())
    picked = select_rain(entries, lead)
    if not picked:
        raise ValueError(f"no APCP {lead - BUCKET_H}-{lead} hour acc message "
                         f"in {url}.idx")
    ranges = byte_ranges(entries, picked)
    known = sum(e - s + 1 for s, e in ranges if e is not None)
    if dry_run:
        return len(picked), known
    data = b"".join(get(url, rng) for rng in ranges)
    count = grib_message_count(data)
    if count != len(picked):
        raise ValueError(f"expected {len(picked)} messages, got {count}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(data)
    part.rename(dest)       # never leave a half-written file under its real name
    return count, len(data)


def fetch_track(storm_id, init, config, dest, dry_run=False, get=http_get):
    """Fetch one cycle's track file to ``dest``; returns its line count.
    Raises NotOnServer, or ValueError if it is not ATCF lines for ``config``."""
    url = f"{BASE_URL}/{track_key(storm_id, init, config)}"
    text = get(url).decode()
    n = check_track_text(text, config)
    if dry_run:
        return n
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_text(text)
    part.rename(dest)
    return n


def write_adeck(out_dir, year, storm_id, track_files):
    """Concatenate ``track_files`` (cycle order, HFSA then HFSB) into the
    a-deck file; returns (path, n_files)."""
    path = Path(out_dir) / "adeck" / adeck_file_name(storm_id, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f.read_text().rstrip("\n") + "\n" for f in track_files)
    tmp = path.with_suffix(".part")
    tmp.write_text(body)
    tmp.rename(path)
    return path, len(track_files)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=sorted(CASES), required=True,
                        help="storm and default window")
    parser.add_argument("--configs", nargs="+", choices=sorted(RETRO_PREFIX),
                        default=["HFSA"], help="HAFS configurations (default HFSA)")
    parser.add_argument("--cycles", nargs="+", metavar="YYYYMMDDHH",
                        help="explicit cycles; default is every 6 h from "
                        "--lookback-h before the window start to the window end")
    parser.add_argument("--window-start", help="override, e.g. 2022-09-25T12")
    parser.add_argument("--window-end", help="override, e.g. 2022-09-29T12")
    parser.add_argument("--lookback-h", type=int, default=LOOKBACK_H,
                        help="hours before the window start that the first "
                        "cycle may be (default 48)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--tracks", action="store_true",
                        help="also fetch each cycle's forecast track and build "
                        "<out-dir>/adeck/a<basin><NN><year>.dat")
    parser.add_argument("--workers", type=int, default=8,
                        help="parallel downloads (default 8)")
    parser.add_argument("--report", type=Path,
                        help="availability CSV (default <out-dir>/availability_"
                        "<case>.csv on real runs)")
    parser.add_argument("--dry-run", action="store_true",
                        help="read the idx files and report; write nothing")
    args = parser.parse_args(argv)

    case = CASES[args.case]
    try:
        start = parse_time(args.window_start) if args.window_start else case["start"]
        end = parse_time(args.window_end) if args.window_end else case["end"]
        cycles = ([parse_time(c) for c in args.cycles] if args.cycles
                  else default_cycles(start, end, args.lookback_h))
    except ValueError as err:
        sys.exit(f"ERROR: {err}")
    if end <= start:
        sys.exit("ERROR: window end must be after window start")

    sid, year = case["storm_id"], case["year"]
    print(f"Case {args.case} ({year}-{sid}), window {start:%Y-%m-%d %HZ} to "
          f"{end:%Y-%m-%d %HZ}")
    print(f"Configs {', '.join(args.configs)}; {len(cycles)} cycle(s): "
          f"{', '.join(f'{c:%Y%m%d%H}' for c in cycles)}")
    print(f"Output  {args.out_dir}{'   (dry run)' if args.dry_run else ''}\n")

    fetched = skipped = 0
    total_bytes = 0
    missing, failed = [], []
    rows = []

    def record(config, init, lead, status, detail=""):
        rows.append({"case": args.case, "config": config,
                     "init": f"{init:%Y%m%d%H}", "lead_h": lead,
                     "valid": f"{init + timedelta(hours=lead):%Y-%m-%d %H}Z",
                     "status": status, "detail": detail})

    tasks = []                      # (config, init, lead, dest) still to fetch
    plan = []                       # every (config, init, lead, dest) in order
    for config in args.configs:
        for init in cycles:
            leads = window_leads(init, start, end)
            if not leads:
                print(f"  {config} {init:%Y%m%d%H}  no 3 h buckets inside the window")
            for lead in leads:
                dest = local_path(args.out_dir, year, sid, init, config, lead)
                plan.append((config, init, lead, dest))
                if not dest.exists():
                    tasks.append((config, init, lead, dest))

    def work(task):
        config, init, lead, dest = task
        try:
            _, nbytes = fetch_lead(sid, init, config, lead, dest,
                                   dry_run=args.dry_run)
        except NotOnServer:
            return "not_on_server", 0, ""
        except (ValueError, RuntimeError) as err:
            return "failed", 0, str(err)[:200]
        return ("planned" if args.dry_run else "fetched"), nbytes, ""

    results = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for n, (task, res) in enumerate(zip(tasks, pool.map(work, tasks)), 1):
            results[task[:3]] = res
            if n % 50 == 0 or n == len(tasks):
                print(f"  ... {n}/{len(tasks)} files handled", flush=True)

    per_cycle = {}
    for config, init, lead, dest in plan:
        res = results.get((config, init, lead))
        if res is None:
            skipped += 1
            record(config, init, lead, "present")
            continue
        status, nbytes, detail = res
        record(config, init, lead, status, detail)
        key = (config, init)
        per_cycle.setdefault(key, [0, 0])[1] += 1
        if status in ("fetched", "planned"):
            per_cycle[key][0] += 1
            fetched += 1
            total_bytes += nbytes
        elif status == "not_on_server":
            missing.append(f"{config} {init:%Y%m%d%H} f{lead:03d}")
        else:
            failed.append(f"{config} {init:%Y%m%d%H} f{lead:03d}: {detail}")
    for (config, init), (got, n) in per_cycle.items():
        print(f"  {config} {init:%Y%m%d%H}  {got}/{n} "
              f"{'planned' if args.dry_run else 'fetched'} (rest already on disk "
              f"or missing)")

    if args.tracks:
        got = absent = bad = 0
        for config in args.configs:
            for init in cycles:
                dest = track_path(args.out_dir, year, sid, init, config)
                if dest.exists():
                    continue
                try:
                    fetch_track(sid, init, config, dest, dry_run=args.dry_run)
                    got += 1
                except NotOnServer:
                    absent += 1
                except (ValueError, RuntimeError) as err:
                    bad += 1
                    print(f"  TRACK FAILED  {config} {init:%Y%m%d%H}: {err}")
        print(f"\nTracks: {got} {'planned' if args.dry_run else 'fetched'}, "
              f"{absent} not on server, {bad} failed")
        if not args.dry_run:
            found = [track_path(args.out_dir, year, sid, i, c)
                     for c in sorted(RETRO_PREFIX) for i in cycles
                     if track_path(args.out_dir, year, sid, i, c).exists()]
            if found:
                path, n = write_adeck(args.out_dir, year, sid, found)
                print(f"a-deck of {n} track file(s): {path}")
        failed += [f"track {bad} file(s)"] if bad else []

    report = args.report or (None if args.dry_run
                             else args.out_dir / f"availability_{args.case}.csv")
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        with open(report, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    verb = "Would fetch" if args.dry_run else "Fetched"
    print(f"\n{verb} {fetched} file(s), {total_bytes / 1e6:.1f} MB"
          f"{' (lower bound)' if args.dry_run else ''}; "
          f"{skipped} already on disk, {len(missing)} not on server, "
          f"{len(failed)} failed")
    for (config, init), item in sorted(summarize_rows(rows).items()):
        if item["missing"] or item["failed"]:
            print(f"  {config} {init}: {item['have']}/{item['expected']} on hand; "
                  f"not on server: {lead_ranges(item['missing']) or '-'}")
    for item in failed:
        print(f"  FAILED         {item}")
    if report is not None:
        print(f"Availability report: {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
