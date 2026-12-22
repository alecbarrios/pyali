"""scripts/featurize_plate.py: inventory selection and path mapping."""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import featurize_plate as fp


def test_plate_rows_selects_done_rows_in_field_order(tmp_path):
    p = tmp_path / "inv.csv"
    rows = [dict(plate="3", well="C3", fov="10", burst="10", fov_name="b10", pyali_status="done"),
            dict(plate="3", well="C3", fov="2", burst="2", fov_name="b2", pyali_status="done"),
            dict(plate="3", well="A1", fov="1", burst="1", fov_name="a1", pyali_status="done"),
            dict(plate="3", well="A1", fov="0", burst="0", fov_name="manual", pyali_status="not run (excluded)"),
            dict(plate="4", well="C3", fov="1", burst="1", fov_name="p4", pyali_status="done")]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert [r["fov_name"] for r in fp.plate_rows(str(p), 3)] == ["a1", "b2", "b10"]
    assert [r["fov_name"] for r in fp.plate_rows(str(p), "3", wells=["C3"], bursts=[10])] == ["b10"]
    assert fp.plate_rows(str(p), 9) == []


def test_field_table_keeps_earlier_wells_and_replaces_rerun_wells():
    earlier = [dict(well="A1", fov="2", status="ok"), dict(well="A1", fov="1", status="ok"),
               dict(well="C3", fov="1", status="FAILED")]
    new = [dict(well="C3", fov=2, status="ok"), dict(well="C3", fov=1, status="ok")]
    merged = fp.merged_field_rows(earlier, new, {"C3"})
    assert [(r["well"], int(r["fov"]), r["status"]) for r in merged] == \
        [("A1", 1, "ok"), ("A1", 2, "ok"), ("C3", 1, "ok"), ("C3", 2, "ok")]
    assert fp.merged_field_rows([], new, {"C3"}) == [new[1], new[0]]


def test_a_well_summary_is_read_from_the_wells_own_metadata(tmp_path):
    import json

    from pyali.output_layout import FEATURE_METADATA, PlateOutputs
    features = PlateOutputs(str(tmp_path), 3, "raw").features("443screen2_v1")
    os.makedirs(features.well_directory("C3"))
    meta = dict(n_cells=5, n_fovs=2, n_spikes=40, n_qc_pass=4, n_distinct_stimulus_protocols=1,
                pyali_features_git="abc", profile="443screen2_v1", settings={})
    with open(features.well_file("C3", FEATURE_METADATA), "w") as f:
        json.dump(meta, f)
    assert fp.published_well_summary(features, "C3") == dict(
        n_cells=5, n_fovs=2, n_spikes=40, n_qc_pass=4, n_distinct_stimulus_protocols=1,
        pyali_features_git="abc", profile="443screen2_v1")
    assert fp.read_text(features.well_file("A1", FEATURE_METADATA)) is None


def test_fields_with_another_frame_count_are_left_out_and_recorded():
    rows = [dict(well="C3", fov="25", fov_name="b25", fov_id="id25", n_frames_analyzed="8389"),
            dict(well="C3", fov="26", fov_name="b26", fov_id="id26", n_frames_analyzed="7849"),
            dict(well="C4", fov="1", fov_name="c1", fov_id="id1", n_frames_analyzed="8389")]
    featurized, left_out = fp.split_by_frame_count(rows, 8389)
    assert [r["fov_name"] for r in featurized] == ["b25", "c1"] and [r["fov_name"] for r in left_out] == ["b26"]
    assert fp.split_by_frame_count(rows, 7849) == ([rows[1]], [rows[0], rows[2]])
    assert fp.left_out_field(rows[1]) == dict(well="C3", fov=26, fov_name="b26", fov_id="id26", n_frames_analyzed=7849)
    record = fp.left_out_record(rows[1], 8389)
    assert (record["status"], record["error"]) == ("left out", "7849 frames analysed, 8389 required")
    assert set(record) <= set(fp.FIELD_RECORD_COLUMNS)
    merged = fp.merged_field_rows([dict(well="C3", fov="26", status="ok")], [record, dict(well="C3", fov=25, status="ok")],
                                  {"C3"})
    assert [(r["fov"], r["status"]) for r in merged] == [(25, "ok"), (26, "left out")]
