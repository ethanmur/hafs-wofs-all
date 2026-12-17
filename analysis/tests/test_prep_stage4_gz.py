import gzip
import io
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prep_stage4_gz as p


def _tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_gz_tar_becomes_concatenated_bytes(tmp_path):
    f = tmp_path / "ST4.20200601"
    _tar(f, {"a.01h.gz": gzip.compress(b"GRIB-one"),
             "b.06h.gz": gzip.compress(b"GRIB-two")})
    assert p.convert(f, tmp_path / "orig-tar") == 2
    assert f.read_bytes() == b"GRIB-oneGRIB-two"
    assert (tmp_path / "orig-tar" / "ST4.20200601").exists()


def test_plain_tar_left_alone_and_rerun_safe(tmp_path):
    f = tmp_path / "ST4.20220927"
    _tar(f, {"st4_conus.x.grb2": b"GRIB"})
    before = f.read_bytes()
    assert p.convert(f, tmp_path / "orig-tar") == 0
    assert f.read_bytes() == before
    g = tmp_path / "ST4.20200602"
    _tar(g, {"a.gz": gzip.compress(b"GRIB")})
    p.convert(g, tmp_path / "orig-tar")
    assert p.convert(g, tmp_path / "orig-tar") == 0   # already plain
