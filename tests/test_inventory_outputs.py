"""scripts/inventory_outputs.py: the column merge and its checks, on a synthetic inventory."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import inventory_outputs as io_

MOUNT = "/mnt/bucket/"
OUT = "AB/out/"


def _fixture():
    names = ["100_P-1_W-A1_x__burst1", "101_P-1_W-A1_x__burst2", "100_P-1_W-A1_x__burst1"]
    dirs = [f"AB/20260101/{names[0]}", f"AB/20260101/{names[1]}", f"AB/20260101/20260101/{names[2]}"]
    inv = pd.DataFrame(dict(
        run_id="P1_A1", fov_name=names, plate="1", well="A1", batch="b", burst=["1", "2", "1"],
        src_dir=[MOUNT + d for d in dirs], bin_bytes=["10", "10", "10"],
        include=["True", "True", "False"], exclude_reason=["", "", "duplicate"], focus="", denoised="n"))
    raw = {}
    for d in dirs:
        raw[d + "/frames1.bin"] = 10
        raw[d + "/output_data.mat"] = 3
    raw[dirs[0] + "/frames1_dropped_frames.txt"] = 1
    outs, meta = {}, {}
    for i in (0, 1):
        for _, f in io_.OUT_FILES:
            outs[f"{OUT}plate_1/raw/Well_A1/{names[i]}/{f}"] = 5
        meta[("1", "A1", names[i])] = dict(
            pyali_git="abcdef0123", profile="443screen2", params=dict(ws_percentile=95.0), n_frames_analyzed=90,
            n_cells=7 + i, fov_dir="/mnt/s3ab/" + dirs[i],
            identity=dict(plate=1, well="A1", fov=i + 1, fov_index=(1, 3)[i], batch="b"))
    fov_index = pd.DataFrame(dict(
        run_id="P1_A1", fov_name=[names[0], names[2], names[1]], include=["True", "False", "True"],
        fov=["1", "1", "2"], fov_index=["1", "2", "3"], fov_id=["x_F001", "x_F001", "x_F002"]))
    focus = pd.DataFrame(dict(plate="1", well="A1", fov_name=names[:2], focus=["0.002", "0.0001"],
                              well_median=["0.001", "0.001"], suspect_defocus=["False", "True"]))
    return inv, raw, outs, fov_index, meta, focus


def test_columns_are_appended_and_existing_ones_kept():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT)
    assert list(m.columns) == list(inv.columns) + io_.NEW_COLS and len(m) == 3
    for c in inv.columns:
        if c != "focus":
            assert (m[c].values == inv[c].values).all()
    assert list(m.pyali_status) == ["done", "done", "not run (excluded)"]
    assert m.raw_frames_bin[2] == "s3://bucket/AB/20260101/20260101/100_P-1_W-A1_x__burst1/frames1.bin"
    assert list(m.raw_dropped_frames_txt != "") == [True, False, False]
    assert list(m.fov_index) == ["1", "3", "2"] and list(m.fov) == ["1", "2", "1"]
    assert m.out_cells_parquet[1] == "s3://bucket/AB/out/plate_1/raw/Well_A1/101_P-1_W-A1_x__burst2/cells.parquet"
    assert m.out_s3_dir[2] == "" and m.n_cells[2] == "" and m.focus[2] == "" and m.suspect_defocus[2] == ""
    assert list(m.focus[:2]) == ["0.002", "0.0001"] and list(m.ws_percentile[:2]) == ["95", "95"]
    assert io_.check(inv, m, raw, outs, meta, "bucket", MOUNT, OUT) == 0


def test_rerun_on_its_own_output_changes_nothing():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT)
    again = io_.add_columns(m, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT)
    assert again.equals(m)


def test_missing_and_incomplete_outputs_are_flagged():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    del outs[f"{OUT}plate_1/raw/Well_A1/{inv.fov_name[1]}/signals.h5"]
    del meta[("1", "A1", inv.fov_name[0])]
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT)
    assert list(m.pyali_status) == ["MISSING", "INCOMPLETE", "not run (excluded)"]
    assert m.out_signals_h5[1] == "" and m.out_cells_parquet[1] != ""
    assert io_.check(inv, m, raw, outs, {k: v for k, v in meta.items()}, "bucket", MOUNT, OUT) > 0


def _with_features(outs, names, complete=True, folder="TraceAnalysis", **meta):
    wd = f"{OUT}plate_1/raw/{folder}/Well_A1/"
    for _, f in io_.FEATURE_FILES:
        outs[wd + f] = 9
    if complete:
        outs[wd + io_.FEATURE_COMPLETE_MARKER] = 4
    return {(folder, "1", "A1"): dict(dict(pyali_features_git="feedc0de", n_fovs=2, n_cells=15,
                                           fields=[dict(fov_name=names[0]), dict(fov_name=names[1])]), **meta)}


def test_feature_columns_follow_the_well_folder():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    m0 = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT)
    assert set(m0.features_status) == {"not run"} and (m0.features_parquet == "").all()
    fm = _with_features(outs, list(inv.fov_name))
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert list(m.features_status) == ["done", "done", "not run"]
    assert m.features_parquet[0] == m.features_parquet[1] == "s3://bucket/AB/out/plate_1/raw/TraceAnalysis/Well_A1/features.parquet"
    assert m.features_s3_dir[0].endswith("/TraceAnalysis/Well_A1/") and m.features_git[0] == "feedc0de"
    assert m.features_processed_signals_h5[2] == "" and m.features_git[2] == ""
    assert io_.check(inv, m, raw, outs, meta, "bucket", MOUNT, OUT, fm) == 0
    again = io_.add_columns(m, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert again.equals(m)


def test_features_without_the_completion_marker_or_a_file_are_not_done():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    fm = _with_features(outs, list(inv.fov_name), complete=False)
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert set(m.features_status) == {"not run"}
    wd = f"{OUT}plate_1/raw/TraceAnalysis/Well_A1/"
    outs[wd + io_.FEATURE_COMPLETE_MARKER] = 4
    del outs[wd + "spike_events.parquet"]
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert list(m.features_status[:2]) == ["INCOMPLETE", "INCOMPLETE"] and m.features_spike_events_parquet[0] == ""
    assert io_.check(inv, m, raw, outs, meta, "bucket", MOUNT, OUT, fm) > 0
    fm[("TraceAnalysis", "1", "A1")]["fields"] = [dict(fov_name=inv.fov_name[0])]
    outs[wd + "spike_events.parquet"] = 9
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert list(m.features_status) == ["done", "not run", "not run"]


def test_a_second_feature_run_gets_its_own_columns():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    fm = _with_features(outs, list(inv.fov_name))
    fm.update(_with_features(outs, list(inv.fov_name), folder="TraceAnalysis_443screen2_v1", profile="443screen2_v1",
                             pyali_features_git="0ddba11"))
    assert io_.feature_folders(outs, OUT) == ["TraceAnalysis", "TraceAnalysis_443screen2_v1"]
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    new = io_.feature_cols("TraceAnalysis_443screen2_v1")
    assert list(m.columns) == list(inv.columns) + io_.NEW_COLS + new and new[0] == "features_443screen2_v1_status"
    assert list(m.features_status) == list(m.features_443screen2_v1_status) == ["done", "done", "not run"]
    assert m.features_parquet[0].endswith("/TraceAnalysis/Well_A1/features.parquet")
    assert m.features_443screen2_v1_parquet[0].endswith("/TraceAnalysis_443screen2_v1/Well_A1/features.parquet")
    assert (m.features_profile[0], m.features_443screen2_v1_profile[0]) == ("package", "443screen2_v1")
    assert (m.features_git[0], m.features_443screen2_v1_git[0]) == ("feedc0de", "0ddba11")
    assert io_.check(inv, m, raw, outs, meta, "bucket", MOUNT, OUT, fm) == 0
    assert io_.add_columns(m, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm).equals(m)
    for k in [k for k in outs if "TraceAnalysis_443screen2_v1" in k]:
        del outs[k]
    back = io_.add_columns(m, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT,
                           {k: v for k, v in fm.items() if k[0] == "TraceAnalysis"})
    assert list(back.columns) == list(inv.columns) + io_.NEW_COLS


def test_a_field_the_well_metadata_names_as_left_out_is_listed_as_left_out():
    inv, raw, outs, fov_index, meta, focus = _fixture()
    names = list(inv.fov_name)
    fm = _with_features(outs, names, n_fovs=1, n_cells=int(meta[("1", "A1", names[0])]["n_cells"]),
                        fields=[dict(fov_name=names[0])],
                        fields_left_out=[dict(fov_name=names[1], n_frames_analyzed=7849)])
    m = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert list(m.features_status) == ["done", "left out", "not run"]
    assert m.features_parquet[0] != "" and m.features_parquet[1] == "" and m.features_git[1] == ""
    assert io_.check(inv, m, raw, outs, meta, "bucket", MOUNT, OUT, fm) == 0
    assert io_.add_columns(m, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm).equals(m)
    fm[("TraceAnalysis", "1", "A1")]["fields_left_out"] = []
    unexplained = io_.add_columns(inv, raw, outs, fov_index, meta, focus, "bucket", MOUNT, OUT, fm)
    assert list(unexplained.features_status) == ["done", "not run", "not run"]
    assert io_.check(inv, unexplained, raw, outs, meta, "bucket", MOUNT, OUT, fm) > 0
