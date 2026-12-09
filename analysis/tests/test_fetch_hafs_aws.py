"""Unit tests for fetch_hafs_aws: idx parsing, rainfall selection, byte ranges,
window/cycle logic, GRIB framing checks, and a fetch against a fake server.

No network needed. Run directly:   python3 analysis/tests/test_fetch_hafs_aws.py
Or via pytest:  pytest analysis/tests/test_fetch_hafs_aws.py -v
"""
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fetch_hafs_aws as fh
from fetch_hafs_aws import (byte_ranges, default_cycles, fetch_lead, file_name,
                            grib_message_count, lead_ranges, local_path,
                            object_key, parse_idx, parse_time, select_rain,
                            summarize_rows, window_leads)

IDX = """\
700:100:d=2022092700:UGRD:10 m above ground:21-24 hour ave fcst:
701:300:d=2022092700:PRATE:surface:21-24 hour ave fcst:
702:450:d=2022092700:APCP:surface:21-24 hour acc fcst:
703:600:d=2022092700:APCP:surface:0-1 day acc fcst:
704:800:d=2022092700:TMP:2 m above ground:21-24 hour ave fcst:
"""


def fake_message(n_payload):
    """A minimal well-framed GRIB2 message (header, body, 7777)."""
    total = 16 + n_payload + 4
    return (b"GRIB" + b"\x00\x00" + b"\x00" + b"\x02" + total.to_bytes(8, "big")
            + b"x" * n_payload + b"7777")


def test_parse_idx_reads_offsets_and_fields():
    entries = parse_idx(IDX)
    assert [e["offset"] for e in entries] == [100, 300, 450, 600, 800]
    assert entries[2]["var"] == "APCP"
    assert entries[2]["rest"].startswith("21-24 hour acc fcst")


def test_parse_idx_empty_raises():
    try:
        parse_idx("garbage\n")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_select_rain_takes_only_the_3h_bucket_ending_at_the_lead():
    entries = parse_idx(IDX)
    assert select_rain(entries, 24) == [2]       # not PRATE, not 0-1 day APCP
    assert select_rain(entries, 27) == []        # bucket ends elsewhere


def test_select_rain_rejects_accumulations_longer_than_3h():
    entries = parse_idx("1:0:d=2022092700:APCP:surface:0-6 hour acc fcst:\n")
    assert select_rain(entries, 6) == []


def test_byte_ranges_end_before_next_message():
    entries = parse_idx(IDX)
    assert byte_ranges(entries, [2]) == [(450, 599)]


def test_byte_ranges_last_message_is_open_ended():
    entries = parse_idx(IDX)
    assert byte_ranges(entries, [4]) == [(800, None)]


def test_byte_ranges_merge_adjacent_messages():
    entries = parse_idx("1:0:d=2022092700:APCP:surface:0-3 hour acc fcst:\n"
                        "2:50:d=2022092700:APCP:surface:0-3 hour acc fcst:\n"
                        "3:90:d=2022092700:TMP:2 m above ground:anl:\n")
    assert byte_ranges(entries, [0, 1]) == [(0, 89)]


def test_window_leads_keep_buckets_inside_the_window():
    init = datetime(2022, 9, 27, 0)
    leads = window_leads(init, datetime(2022, 9, 25, 12), datetime(2022, 9, 29, 12))
    assert leads[0] == 3 and leads[-1] == 60 and len(leads) == 20


def test_window_leads_drop_buckets_before_the_window_start():
    # bucket ending exactly at the window start belongs to the earlier window
    init = datetime(2022, 9, 25, 0)
    leads = window_leads(init, datetime(2022, 9, 25, 12), datetime(2022, 9, 25, 21))
    assert leads == [15, 18, 21]


def test_window_leads_empty_when_cycle_is_after_the_window():
    init = datetime(2022, 9, 30, 0)
    assert window_leads(init, datetime(2022, 9, 25, 12),
                        datetime(2022, 9, 29, 12)) == []


def test_default_cycles_span_lookback_to_window_end():
    cycles = default_cycles(datetime(2022, 9, 25, 12), datetime(2022, 9, 29, 12))
    assert cycles[0] == datetime(2022, 9, 23, 12)
    assert cycles[-1] == datetime(2022, 9, 29, 6)     # end itself excluded
    assert len(cycles) == 24


def test_default_cycles_snap_to_the_cycle_grid():
    cycles = default_cycles(datetime(2022, 9, 25, 13), datetime(2022, 9, 26, 0),
                            lookback_h=6)
    assert [c.hour for c in cycles] == [12, 18]


def test_parse_time_spellings():
    want = datetime(2022, 9, 25, 12)
    for text in ("2022-09-25T12", "2022-09-25 12", "2022092512", "2022-09-25T12Z"):
        assert parse_time(text) == want, text


def test_names_match_the_bucket_and_the_inventory_layout():
    init = datetime(2022, 9, 27, 0)
    assert file_name("09l", init, "HFSA", 24) == \
        "09l.2022092700.hfsa.parent.atm.f024.grb2"
    assert object_key("09l", init, "HFSA", 24) == \
        "hfsa_retro/20220927/00/09l.2022092700.hfsa.parent.atm.f024.grb2"
    assert object_key("17l", datetime(2022, 11, 9, 6), "HFSB", 3).startswith(
        "hfsb_retro/20221109/06/")
    path = local_path("/data", 2022, "09l", init, "HFSA", 24)
    assert path == Path("/data/2022-09l/HFSA/2022092700/"
                        "09l.2022092700.hfsa.parent.atm.f024.grb2")


def test_grib_message_count_accepts_whole_messages():
    data = fake_message(10) + fake_message(30)
    assert grib_message_count(data) == 2


def test_grib_message_count_rejects_damage():
    good = fake_message(20)
    for bad in (good[:-1], good[:-6], b"junk" + good, good + b"extra", b""):
        try:
            grib_message_count(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad[:12]!r}")


def test_lead_ranges_collapse_consecutive_leads():
    assert lead_ranges([3, 6, 9, 15, 21, 24]) == "f003-f009, f015, f021-f024"
    assert lead_ranges([12]) == "f012"
    assert lead_ranges([]) == ""


def test_summarize_rows_counts_have_missing_and_failed():
    def row(lead, status):
        return {"config": "HFSA", "init": "2022092400", "lead_h": lead,
                "status": status}
    rows = [row(3, "fetched"), row(6, "present"), row(9, "not_on_server"),
            row(12, "not_on_server"), row(15, "failed")]
    item = summarize_rows(rows)[("HFSA", "2022092400")]
    assert item == {"expected": 5, "have": 2, "missing": [9, 12], "failed": [15]}


def test_retro_storms_are_mapped_for_the_case_yamls():
    import make_case_yamls as mk
    assert mk.STORMS["2022_IAN"][0] == "2022-09l"
    assert mk.STORMS["2022_NICOLE"][2] == "bal172022.dat"


class FakeBucket:
    """Stands in for http_get: serves one idx and one data object."""

    def __init__(self, idx_text, blob):
        self.idx_text, self.blob, self.calls = idx_text, blob, []

    def __call__(self, url, byte_range=None):
        self.calls.append((url, byte_range))
        if url.endswith(".idx"):
            return self.idx_text.encode()
        start, end = byte_range
        return self.blob[start:(None if end is None else end + 1)]


def _bucket_with_rain(lead=24):
    """A 3-message 'file': filler, the APCP message, filler; plus its idx."""
    before, rain, after = fake_message(40), fake_message(25), fake_message(15)
    blob = before + rain + after
    idx = (f"1:0:d=2022092700:UGRD:10 m above ground:anl:\n"
           f"2:{len(before)}:d=2022092700:APCP:surface:"
           f"{lead - 3}-{lead} hour acc fcst:\n"
           f"3:{len(before) + len(rain)}:d=2022092700:TMP:2 m above ground:anl:\n")
    return FakeBucket(idx, blob), rain


def test_fetch_lead_writes_only_the_rain_message():
    bucket, rain = _bucket_with_rain()
    dest = Path(tempfile.mkdtemp()) / "a" / "f024.grb2"
    n, nbytes = fetch_lead("09l", datetime(2022, 9, 27, 0), "HFSA", 24, dest,
                           get=bucket)
    assert (n, nbytes) == (1, len(rain))
    assert dest.read_bytes() == rain
    assert not dest.with_suffix(".grb2.part").exists()
    assert bucket.calls[0][0].endswith(".idx")


def test_fetch_lead_dry_run_writes_nothing_and_reads_no_data():
    bucket, rain = _bucket_with_rain()
    dest = Path(tempfile.mkdtemp()) / "f024.grb2"
    n, nbytes = fetch_lead("09l", datetime(2022, 9, 27, 0), "HFSA", 24, dest,
                           dry_run=True, get=bucket)
    assert (n, nbytes) == (1, len(rain))
    assert not dest.exists()
    assert all(call[0].endswith(".idx") for call in bucket.calls)


def test_fetch_lead_without_matching_message_raises():
    bucket, _ = _bucket_with_rain(lead=24)
    dest = Path(tempfile.mkdtemp()) / "f027.grb2"
    try:
        fetch_lead("09l", datetime(2022, 9, 27, 0), "HFSA", 27, dest, get=bucket)
    except ValueError:
        assert not dest.exists()
        return
    raise AssertionError("expected ValueError")


def test_fetch_lead_leaves_no_file_when_the_download_is_damaged():
    bucket, _ = _bucket_with_rain()
    bucket.blob = bucket.blob[:60] + b"\x00" * (len(bucket.blob) - 60)  # smash it
    dest = Path(tempfile.mkdtemp()) / "f024.grb2"
    try:
        fetch_lead("09l", datetime(2022, 9, 27, 0), "HFSA", 24, dest, get=bucket)
    except ValueError:
        assert not dest.exists()
        assert not dest.with_suffix(".grb2.part").exists()
        return
    raise AssertionError("expected ValueError")


def test_fetch_lead_propagates_not_on_server():
    def gone(url, byte_range=None):
        raise fh.NotOnServer(url)
    try:
        fetch_lead("09l", datetime(2022, 9, 24, 6), "HFSA", 24,
                   Path(tempfile.mkdtemp()) / "x.grb2", get=gone)
    except fh.NotOnServer:
        return
    raise AssertionError("expected NotOnServer")


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} passed")


if __name__ == "__main__":
    _run_all()
