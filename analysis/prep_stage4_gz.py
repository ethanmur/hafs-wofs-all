"""Make gzip-compressed Stage IV day files readable.

The 2020 ST4.<YYYYMMDD> files from NCAR ds507.5 are tar archives whose members
are gzipped (ST4.2020060101.01h.gz). The loader (stage4_hourly.py) finds GRIB
messages in the raw bytes of each ST4.<day> file, which works for the 2022+
tars (members are plain .grb2) but sees nothing in the gzipped ones.

This rewrites each such file as the plain concatenation of its decompressed
members, under the same name, and moves the original tar to <dir>/orig-tar/.
Files with no .gz members are left alone, so it is safe to run on the whole
folder and to run twice. Run it on a login node or in a job; it only reads and
writes local files.

    python analysis/prep_stage4_gz.py $ROOT/data/stage-iv            # all
    python analysis/prep_stage4_gz.py $ROOT/data/stage-iv --dry-run
"""
import argparse
import gzip
import shutil
import sys
import tarfile
from pathlib import Path


def gz_members(path):
    """Names of the gzipped members of a tar file; [] if it is not a tar."""
    try:
        with tarfile.open(path) as tf:
            return [m.name for m in tf.getmembers()
                    if m.isfile() and m.name.endswith(".gz")]
    except tarfile.TarError:
        return []


def convert(path, orig_dir):
    """Rewrite one ST4.<day> tar as concatenated decompressed GRIB. Returns
    the number of members written, or 0 if there was nothing to do."""
    path, orig_dir = Path(path), Path(orig_dir)
    if not gz_members(path):
        return 0
    tmp = path.with_name(path.name + ".part")
    n = 0
    with tarfile.open(path) as tf, open(tmp, "wb") as out:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            f = tf.extractfile(m)
            if m.name.endswith(".gz"):
                with gzip.GzipFile(fileobj=f) as g:
                    shutil.copyfileobj(g, out)
            else:
                shutil.copyfileobj(f, out)
            n += 1
    orig_dir.mkdir(exist_ok=True)
    shutil.move(str(path), str(orig_dir / path.name))
    tmp.rename(path)
    return n


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage4_dir")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    d = Path(args.stage4_dir)
    files = sorted(p for p in d.glob("ST4.????????") if p.is_file())
    todo = failed = 0
    for p in files:
        if not gz_members(p):
            continue
        todo += 1
        if args.dry_run:
            print(f"would convert {p.name}")
            continue
        try:
            n = convert(p, d / "orig-tar")
            print(f"{p.name}: {n} members")
        except (OSError, EOFError, tarfile.TarError) as exc:
            failed += 1
            print(f"{p.name}: FAILED ({exc})", file=sys.stderr)
    print(f"{todo} gzipped day file(s) of {len(files)}"
          f"{f', {failed} failed' if failed else ''}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
