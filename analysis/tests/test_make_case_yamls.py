import csv
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_case_yamls as mc


def _win(start, end, status="complete"):
    return {"window_start": start, "window_end": end, "status": status}


def test_floor_to_cycle():
    assert mc.floor_to_cycle(datetime(2024, 7, 6, 21, 0)) == \
        datetime(2024, 7, 6, 18, 0)
    assert mc.floor_to_cycle(datetime(2024, 7, 6, 0, 0)) == \
        datetime(2024, 7, 6, 0, 0)


def test_served_span_uses_only_complete_windows():
    rows = [_win("2024-07-08 1800Z", "2024-07-08 2100Z"),
            _win("2024-07-08 2100Z", "2024-07-09 0000Z", "short_run"),
            _win("2024-07-09 0300Z", "2024-07-09 0600Z"),
            _win("2024-07-09 0300Z", "2024-07-09 0600Z")]   # second init
    start, end, n = mc.served_span(rows)
    assert start == datetime(2024, 7, 8, 18) and end == datetime(2024, 7, 9, 6)
    assert n == 2


def test_served_span_none_when_nothing_complete():
    assert mc.served_span([_win("a", "b", "short_run")]) is None
    assert mc.served_span([]) is None


def test_build_case_hafs_range_is_48h_back_floored_to_a_cycle():
    inv = {"storm": "2024_BERYL", "deployment": "20240708_d1"}
    case = mc.build_case(inv, [_win("2024-07-08 2100Z", "2024-07-09 0000Z")])
    assert case["init_start"] == datetime(2024, 7, 6, 18)
    assert case["init_end"] == datetime(2024, 7, 9, 0)


def test_rendered_available_case_parses_with_expected_keys():
    inv = {"storm": "2024_BERYL", "deployment": "20240708_d1"}
    case = mc.build_case(inv, [_win("2024-07-08 1800Z", "2024-07-08 2100Z")])
    cfg = yaml.safe_load(mc.render_case(case))
    assert cfg["storm_id"] == "2024-02l" and cfg["truth_source"] == "mrms"
    assert cfg["valid_start"] == 2024070818 and cfg["valid_end"] == 2024070821
    assert cfg["wofs"]["available"] is True
    assert cfg["regrid"]["sources"] == ["stage4", "mrms"]
    assert cfg["stage4_regrid_dir"].endswith("/data/stage-iv-regrid/20240708_d1_beryl/")
    assert cfg["mrms_regrid_dir"].endswith("/data/mrms-regrid/20240708_d1_beryl/")
    assert cfg["hafs"]["lookback_h"] == 48
    assert cfg["hafs"]["min_members"] == 8
    assert set(cfg["hafs"]["models"]) == {"HFSA", "HFSB"}
    assert cfg["hafs"]["models"]["HFSB"].endswith("/hafs/2024-02l/HFSB")
    assert cfg["wofs"]["root"].endswith("/2024_BERYL/20240708_d1")


def test_2022_cases_read_hafs_from_the_retro_folder_and_others_do_not():
    win = [_win("2022-09-27 1800Z", "2022-09-27 2100Z")]
    ian = yaml.safe_load(mc.render_case(mc.build_case(
        {"storm": "2022_IAN", "deployment": "20220927_d1"}, win)))
    assert ian["storm_id"] == "2022-09l"
    assert ian["hafs"]["models"]["HFSA"].endswith("/data/hafs-2022-aws/2022-09l/HFSA")
    assert ian["wofs"]["root"].endswith("/wofs-full/2022_IAN/20220927_d1")
    assert ian["best_track"].endswith("/bdeck/bal092022.dat")
    nicole = mc.build_case({"storm": "2022_NICOLE", "deployment": "20221109_d1"}, win)
    assert mc.case_filename(nicole) == "2022_17l_nicole_20221109_d1.yaml"
    beryl = yaml.safe_load(mc.render_case(mc.build_case(
        {"storm": "2024_BERYL", "deployment": "20240708_d1"}, win)))
    assert beryl["hafs"]["models"]["HFSA"].endswith("/data/hafs/2024-02l/HFSA")


def test_summer_2020_cases_use_stage4_as_truth_and_only_product():
    win = [_win("2020-08-03 1800Z", "2020-08-03 2100Z")]
    case = mc.build_case({"storm": "2020_ISAIAS", "deployment": "20200803_d1"}, win)
    for sources in (("stage4", "mrms"), ("mrms",)):      # even if asked for MRMS
        cfg = yaml.safe_load(mc.render_case(case, obs_sources=sources))
        assert cfg["truth_source"] == "stage4"
        assert cfg["regrid"]["sources"] == ["stage4"]
    assert cfg["storm_id"] == "2020-09l"
    assert cfg["best_track"].endswith("/bdeck/bal092020.dat")
    assert mc.case_filename(case) == "2020_09l_isaias_20200803_d1.yaml"


def test_mrms_cases_keep_mrms_truth_and_both_sources():
    win = [_win("2021-08-30 1800Z", "2021-08-30 2100Z")]
    cfg = yaml.safe_load(mc.render_case(mc.build_case(
        {"storm": "2021_IDA", "deployment": "20210830_d1"}, win)))
    assert cfg["truth_source"] == "mrms"
    assert cfg["regrid"]["sources"] == ["stage4", "mrms"]


def test_new_storm_mapping_ids():
    assert mc.STORMS["2022_KAY"][2] == "bep112022.dat"     # East Pacific
    assert mc.STORMS["2020_LAURA"][0] == "2020-13l"
    assert mc.STORMS["2020_SALLY"][0] == "2020-19l"


def test_rendered_unavailable_case_has_no_window_or_hafs_block():
    inv = {"storm": "2023_IDALIA", "deployment": "20230830_d1"}
    cfg = yaml.safe_load(mc.render_case(mc.build_case(inv, [])))
    assert cfg["wofs"]["available"] is False
    assert "valid_start" not in cfg and "hafs" not in cfg
    assert cfg["storm_id"] == "2023-10l"


def test_case_filename():
    inv = {"storm": "2023_HILARY", "deployment": "20230820_d2"}
    assert mc.case_filename(mc.build_case(inv, [])) == \
        "2023_09e_hilary_20230820_d2.yaml"


def test_main_writes_one_file_per_deployment(tmp_path):
    inv = tmp_path / "inv.csv"
    win = tmp_path / "win.csv"
    with open(inv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["storm", "deployment"])
        w.writeheader()
        w.writerows([{"storm": "2024_BERYL", "deployment": "20240708_d1"},
                     {"storm": "2023_IDALIA", "deployment": "20230830_d1"}])
    with open(win, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["storm", "deployment",
                                           "window_start", "window_end",
                                           "status"])
        w.writeheader()
        w.writerow({"storm": "2024_BERYL", "deployment": "20240708_d1",
                    "window_start": "2024-07-08 1800Z",
                    "window_end": "2024-07-08 2100Z", "status": "complete"})
    out = tmp_path / "storms"
    mc.main([str(inv), str(win), "--out-dir", str(out)])
    assert sorted(p.name for p in out.glob("*.yaml")) == [
        "2023_10l_idalia_20230830_d1.yaml",
        "2024_02l_beryl_20240708_d1.yaml"]


def test_obs_sources_can_be_restricted_to_stage_iv():
    inv = {"storm": "2024_BERYL", "deployment": "20240708_d1"}
    case = mc.build_case(inv, [_win("2024-07-08 1800Z", "2024-07-08 2100Z")])
    cfg = yaml.safe_load(mc.render_case(case, obs_sources=("stage4",)))
    assert cfg["regrid"]["sources"] == ["stage4"]
