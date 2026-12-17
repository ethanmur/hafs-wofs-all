import sys
from datetime import datetime
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deployment_case as dc
import make_case_yamls as mc


def _write(tmp_path, cfg, name="2024_02l_beryl_20240708_d1.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg))
    return path


def _generated(windows):
    inv = {"storm": "2024_BERYL", "deployment": "20240708_d1"}
    return yaml.safe_load(mc.render_case(mc.build_case(inv, windows)))


GOOD = [{"window_start": "2024-07-08 1800Z",
         "window_end": "2024-07-08 2100Z", "status": "complete"}]


def test_loads_a_generated_available_case(tmp_path):
    case = dc.from_yaml(_write(tmp_path, _generated(GOOD)))
    assert case.case_slug == "2024_02l_beryl_20240708_d1"
    assert case.storm_id == "2024-02l" and case.truth_source == "mrms"
    assert case.wofs_available and case.complete_windows == 1
    assert case.valid_start == datetime(2024, 7, 8, 18)
    assert case.valid_end == datetime(2024, 7, 8, 21)
    assert case.hafs_lookback_h == 48 and case.hafs_min_members == 8
    assert set(case.hafs_models) == {"HFSA", "HFSB"}
    assert case.res_km == 3.0
    assert case.wofs_storm_folder == "2024_BERYL"


def test_loads_an_unavailable_case_without_a_window(tmp_path):
    cfg = _generated([])
    case = dc.from_yaml(_write(tmp_path, cfg))
    assert not case.wofs_available
    assert case.valid_start is None and case.hafs_models == {}


def test_truth_source_can_switch_to_mrms(tmp_path):
    cfg = _generated(GOOD)
    cfg["truth_source"] = "mrms"
    assert dc.from_yaml(_write(tmp_path, cfg)).truth_source == "mrms"


def test_rejects_unknown_truth_source_and_keys(tmp_path):
    cfg = _generated(GOOD)
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(cfg, truth_source="aorc")))
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(cfg, domain=[1, 2, 3, 4])))
    bad = dict(cfg, wofs=dict(cfg["wofs"], members=18))
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, bad))


def test_available_case_needs_a_window_and_it_must_be_ordered(tmp_path):
    cfg = _generated(GOOD)
    no_window = {k: v for k, v in cfg.items() if k != "valid_end"}
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, no_window))
    backwards = dict(cfg, valid_start=2024070821, valid_end=2024070818)
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, backwards))


def test_grid_resolution_can_be_set(tmp_path):
    cfg = dict(_generated(GOOD), grid={"res_km": 3.0})
    assert dc.from_yaml(_write(tmp_path, cfg)).res_km == 3.0


def test_regrid_defaults_to_the_truth_product_and_derives_paths(tmp_path):
    cfg = {k: v for k, v in _generated(GOOD).items() if k != "regrid"}
    case = dc.from_yaml(_write(tmp_path, cfg), res_km=6.0)   # 6 km labels its names too
    assert case.regrid_sources == ("mrms",)          # the truth product
    assert case.regrid.method == "BUDGET" and case.regrid.width == 2
    assert case.folder_name == "20240708_d1_beryl" and case.res_label == "6km"
    assert case.grid_json_path.name == "2024_02l_beryl_20240708_d1_6km_grid.json"
    assert case.output_slug == "2024_02l_beryl_20240708_d1_2024070818_2024070821"


def test_regrid_block_can_ask_for_both_products(tmp_path):
    cfg = dict(_generated(GOOD),
               regrid={"sources": ["stage4", "mrms"], "width": 3})
    case = dc.from_yaml(_write(tmp_path, cfg))
    assert case.regrid_sources == ("stage4", "mrms") and case.regrid.width == 3


def test_regrid_block_rejects_unknown_keys_and_sources(tmp_path):
    cfg = _generated(GOOD)
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(cfg, regrid={"sources": ["aorc"]})))
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(cfg, regrid={"grid_template": "x"})))
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(cfg, regrid_plots={"panels": ["x"]})))


def test_files_go_to_flat_data_and_figures_folders(tmp_path):
    case = dc.from_yaml(_write(tmp_path, _generated(GOOD)), res_km=6.0)
    root = "/work2/noaa/aoml-hafs1/emurray/ppgc-hafs"
    assert case.grid_json_path == Path(
        f"{root}/data/json-grids/2024_02l_beryl_20240708_d1_6km_grid.json")
    assert case.grid_plot_path == Path(
        f"{root}/figures/regrid-wofs/2024_02l_beryl_20240708_d1_6km_grid.png")
    assert case.stage4_regrid_dir == Path(
        f"{root}/data/stage-iv-regrid/20240708_d1_beryl")
    assert case.mrms_regrid_dir == Path(
        f"{root}/data/mrms-regrid/20240708_d1_beryl")
    assert case.regrid_plot_dir == Path(
        f"{root}/figures/regrid-obs-tests/20240708_d1_beryl_6km")
    assert case.log_dir == Path(f"{root}/data/logs")
    # each product's check sits beside the files it describes
    assert case.budget_csv_path().parent == case.mrms_regrid_dir     # truth: MRMS
    assert case.budget_csv_path("stage4").parent == case.stage4_regrid_dir
    assert case.budget_csv_path("mrms").parent == case.mrms_regrid_dir
    assert case.budget_csv_path("mrms").name == \
        "regrid_budget_2024070818_2024070821_6km.csv"
    assert not hasattr(case, "out_dir")


def test_every_destination_is_required_and_out_dir_is_gone(tmp_path):
    cfg = _generated(GOOD)
    for key in ("grid_json_dir", "grid_plot_dir", "stage4_regrid_dir",
                "mrms_regrid_dir",
                "regrid_plot_dir", "log_dir"):
        missing = {k: v for k, v in cfg.items() if k != key}
        with pytest.raises(ValueError):
            dc.from_yaml(_write(tmp_path, missing))
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(cfg, out_dir="/x")))


def test_default_is_3km_and_every_resolution_labels_its_names(tmp_path):
    case = dc.from_yaml(_write(tmp_path, _generated(GOOD)))
    assert case.res_km == 3.0 and case.res_suffix == "_3km"
    assert case.grid_json_path.name == "2024_02l_beryl_20240708_d1_3km_grid.json"
    assert case.grid_plot_path.name == "2024_02l_beryl_20240708_d1_3km_grid.png"
    assert case.budget_csv_path().name == "regrid_budget_2024070818_2024070821_3km.csv"
    assert case.regrid_plot_dir.name == "20240708_d1_beryl_3km"
    six = dc.from_yaml(_write(tmp_path, _generated(GOOD)), res_km=6.0)
    assert six.res_suffix == "_6km" and six.grid_json_path.name == "2024_02l_beryl_20240708_d1_6km_grid.json"


def test_other_resolutions_add_their_label_where_names_would_collide(tmp_path):
    path = _write(tmp_path, _generated(GOOD))
    three = dc.from_yaml(path)
    six = dc.from_yaml(path, res_km=6.0)
    assert three.res_suffix == "_3km" and three.res_label == "3km"
    assert three.grid_json_path.name == \
        "2024_02l_beryl_20240708_d1_3km_grid.json"
    assert three.grid_plot_path.name == \
        "2024_02l_beryl_20240708_d1_3km_grid.png"
    assert three.budget_csv_path().name == \
        "regrid_budget_2024070818_2024070821_3km.csv"
    assert three.regrid_plot_dir.name == "20240708_d1_beryl_3km"
    # nothing the two runs write can be the same file
    for attr in ("grid_json_path", "grid_plot_path", "regrid_plot_dir"):
        assert getattr(three, attr) != getattr(six, attr), attr
    assert three.budget_csv_path() != six.budget_csv_path()
    # the regridded files and settings already carry the resolution; same folder
    assert three.stage4_regrid_dir == six.stage4_regrid_dir


def test_yaml_grid_block_sets_the_resolution_and_the_override_wins(tmp_path):
    path = _write(tmp_path, dict(_generated(GOOD), grid={"res_km": 3.0}))
    assert dc.from_yaml(path).res_km == 3.0
    assert dc.from_yaml(path, res_km=6.0).res_km == 6.0
    assert dc.from_yaml(_write(tmp_path, dict(_generated(GOOD), grid={"res_km": 6.0}))).res_km == 6.0


def test_mask_paths_follow_the_flat_layout_and_the_resolution_rule(tmp_path):
    path = _write(tmp_path, _generated(GOOD))
    six = dc.from_yaml(path, res_km=6.0)   # 6 km labels too
    root = "/work2/noaa/aoml-hafs1/emurray/ppgc-hafs"
    assert six.mask_path == Path(
        f"{root}/data/obs-valid-masks/2024_02l_beryl_20240708_d1_6km_obs_valid.nc")
    assert six.mask_plot_path == Path(
        f"{root}/figures/obs-valid-masks/2024_02l_beryl_20240708_d1_6km_obs_valid.png")
    three = dc.from_yaml(path)
    assert three.mask_path.name == "2024_02l_beryl_20240708_d1_3km_obs_valid.nc"
    assert three.mask_path != six.mask_path


def test_mask_settings_default_and_validate(tmp_path):
    case = dc.from_yaml(_write(tmp_path, _generated(GOOD)))
    assert case.masks.coast_buffer_km == 150.0 and case.masks.ne_scale == "50m"
    cfg = dict(_generated(GOOD), masks={"coast_buffer_km": 100, "ne_scale": "10m"})
    case = dc.from_yaml(_write(tmp_path, cfg))
    assert case.masks.coast_buffer_km == 100.0 and case.masks.ne_scale == "10m"
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(_generated(GOOD),
                                           masks={"coast_buffer_km": -1})))
    with pytest.raises(ValueError):
        dc.from_yaml(_write(tmp_path, dict(_generated(GOOD),
                                           masks={"swath_km": 500})))


def test_generated_cases_regrid_both_products_each_into_its_own_folder(tmp_path):
    case = dc.from_yaml(_write(tmp_path, _generated(GOOD)), res_km=6.0)
    assert case.regrid_sources == ("stage4", "mrms")
    assert case.truth_source == "mrms"               # MRMS is the truth product
    assert case.regrid_dir_for("stage4") != case.regrid_dir_for("mrms")
    assert case.regrid_dir_for("mrms").parent.name == "mrms-regrid"
    assert case.regrid_dir_for("stage4").parent.name == "stage-iv-regrid"
    # one shared plot folder: the file names carry the source
    assert case.regrid_plot_dir.name == "20240708_d1_beryl_6km"


def test_sources_override_replaces_the_yaml_without_editing_it(tmp_path):
    path = _write(tmp_path, _generated(GOOD))       # the YAML asks for both
    assert dc.from_yaml(path).regrid_sources == ("stage4", "mrms")
    only_mrms = dc.from_yaml(path, sources=("mrms",))
    assert only_mrms.regrid_sources == ("mrms",)
    assert only_mrms.truth_source == "mrms"          # truth is unchanged
    assert only_mrms.plot_truth == "mrms"
    only_stage4 = dc.from_yaml(path, sources=("stage4",))
    assert only_stage4.truth_source == "mrms"        # the setting stays ...
    assert only_stage4.plot_truth == "stage4"        # ... the plot follows --sources
    assert dc.from_yaml(path).plot_truth == "mrms"   # both sources -> truth_source
    with pytest.raises(ValueError):
        dc.from_yaml(path, sources=("aorc",))


def test_coast_buffer_override_names_its_files_and_leaves_the_default_alone(
        tmp_path):
    path = _write(tmp_path, _generated(GOOD))
    default = dc.from_yaml(path, res_km=6.0)
    fifty = dc.from_yaml(path, res_km=6.0, coast_km=50.0)
    assert default.masks.coast_buffer_km == 150.0 and default.mask_suffix == ""
    assert default.mask_path.name == "2024_02l_beryl_20240708_d1_6km_obs_valid.nc"
    assert fifty.masks.coast_buffer_km == 50.0
    assert fifty.mask_path.name == (
        "2024_02l_beryl_20240708_d1_6km_coast50km_obs_valid.nc")
    assert fifty.mask_plot_path.name.endswith("_coast50km_obs_valid.png")
    assert fifty.mask_check_path().name == (
        "2024_02l_beryl_20240708_d1_6km_coast50km_mask_check_coverage.png")
    # with a non-default resolution too, resolution first
    both = dc.from_yaml(path, res_km=3.0, coast_km=50.0)
    assert both.mask_path.name == (
        "2024_02l_beryl_20240708_d1_3km_coast50km_obs_valid.nc")
    for attr in ("mask_path", "mask_plot_path"):
        assert getattr(fifty, attr) != getattr(default, attr)
    assert default.mask_check_path() != fifty.mask_check_path()


def test_coast_buffer_can_come_from_the_yaml_and_the_flag_wins(tmp_path):
    path = _write(tmp_path, dict(_generated(GOOD),
                                 masks={"coast_buffer_km": 100}))
    assert dc.from_yaml(path).mask_suffix == "_coast100km"
    assert dc.from_yaml(path, coast_km=150.0).mask_suffix == ""
    with pytest.raises(ValueError):
        dc.from_yaml(path, coast_km=-1.0)
