"""pyali.features.run_report: the report is a pure function of the published records."""
from pyali.features import run_report
from pyali.features.run_report import QC_COUNTS, WELL_TABLE_COLUMNS

PROFILE = "443screen2_v1"
ROOT = "s3://bucket/AB/pyali/443screen2/analysis_outputs"


def _row(plate, well, name, status="done", features="done", defocus="False"):
    return {"plate": plate, "well": well, "fov_name": name, "pyali_status": status, "suspect_defocus": defocus,
            "pyali_git": "89212e0" if status == "done" else "", f"features_{PROFILE}_status": features}


def _metadata(n_cells, commit="611650e2b063"):
    field = dict(summary=dict(n_abnormal_snr=2, n_low_step_snr=5, n_analysis_fail=1))
    return dict(n_cells=n_cells, n_spikes=n_cells * 30, n_qc_pass=n_cells - 10, n_distinct_stimulus_protocols=1,
                pyali_features_git=commit, fields=[field, field])


INVENTORY = [
    _row("3", "C3", "a"), _row("3", "C3", "b", defocus="True"),
    _row("3", "C3", "manual", status="not run (excluded)", features="not run", defocus=""),
    _row("10", "A1", "c", features="not run"), _row("10", "A1", "d", features="not run"),
    _row("0", "", "stray", status="not run (excluded)", features="not run", defocus=""),
]
METADATA = {("3", "C3"): _metadata(100)}
RUNS = {"3": dict(started="2026-12-21T17:04:30Z", finished="2026-12-21T17:40:13Z", minutes=35.73, jobs=58, n_fields=2,
                  n_failed=0, failed=[], pyali_features_git="611650e2b0639f3c")}
ACCEPTANCE = [dict(plate=3, well="C3", commit="611650e2b0639f3c", published_commit="498e2379c27c", passed=True,
                   files=[dict(file="features.parquet", equal=True)], compared_utc="2026-12-21T17:04:20Z")]


def _wells():
    return run_report.well_reports(INVENTORY, METADATA, PROFILE)


def _render(wells=None, runs=RUNS, acceptance=ACCEPTANCE):
    return run_report.render_report("443screen2", ROOT, "raw", PROFILE, "2939e7042d43" + "0" * 52, "release-v7", "7c097e66b38f",
                                    _wells() if wells is None else wells, runs, acceptance)


def test_wells_are_counted_from_the_inventory_and_their_own_metadata():
    done, pending = _wells()
    assert (done.plate, done.well, done.fields_extracted, done.fields_featurized, done.rows_excluded) == ("3", "C3", 2, 2, 1)
    assert (done.focus_suspects, done.cells, done.spikes, done.cells_passing_qc) == (1, 100, 3000, 90)
    assert done.complete() and done.share_passing_qc() == 0.9 and done.extraction_commits == ("89212e0",)
    assert done.qc_counts["n_abnormal_snr"] == 4 and done.qc_counts["n_mixed_trace"] == 0
    assert (pending.plate, pending.fields_featurized, pending.cells, pending.features_commit) == ("10", 0, None, "")
    assert not pending.complete() and pending.share_passing_qc() is None


def test_plates_are_ordered_by_number_and_wells_without_extraction_are_left_out():
    assert [(w.plate, w.well) for w in _wells()] == [("3", "C3"), ("10", "A1")]


def test_a_well_with_metadata_but_unlisted_fields_is_not_complete():
    rows = [_row("3", "C3", "a"), _row("3", "C3", "b", features="not run")]
    (well,) = run_report.well_reports(rows, METADATA, PROFILE)
    assert well.cells == 100 and not well.complete() and well.state() == "written, not in the inventory"
    text = _render(wells=[well])
    assert "**0 of 1 wells are featurized**: 0 of 2 extracted fields, 0 cells, 0 spikes. 0 extracted fields" in text
    assert "| 3 | C3 | written, not in the inventory | 1 of 2 | 0 | 100 |" in text


def test_table_rows_have_exactly_the_declared_columns():
    rows = run_report.well_table_rows(_wells())
    assert all(tuple(r) == WELL_TABLE_COLUMNS for r in rows)
    assert rows[0]["share_passing_qc"] == "0.9000" and rows[0]["state"] == "featurized"
    assert rows[1]["state"] == "not featurized"
    assert rows[1]["cells"] == "" and all(rows[1][name] == "" for name in QC_COUNTS)


def test_profile_differences_name_what_the_profile_changes():
    assert run_report.profile_differences(PROFILE) == {"spike_snr_threshold": (6.0, 4.5)}
    assert run_report.profile_differences("package") == {}


def test_report_states_the_published_state():
    text = _render()
    assert ("**1 of 2 wells are featurized**: 2 of 4 extracted fields, 100 cells, 3,000 spikes. "
            "0 extracted fields of featurized wells were left out.") in text
    assert "| 3 | 1 of 1 | 2 of 2 | 0 | 100 | 3,000 | 90.0% | 1 | 611650e | 2026-12-21T17:40:13Z | 35.73 |" in text
    assert "| 10 | 0 of 1 | 0 of 2 | 0 |  |  |  | 0 |  |  |  |" in text
    assert "## Fields left out" not in text
    assert "`spike_snr_threshold` 4.5 (package 6.0)" in text
    assert "| 3 | C3 | 611650e | 498e237 | passed | 1 of 1 | 2026-12-21T17:04:20Z |" in text
    assert f"`{ROOT}/plate_10/raw/TraceAnalysis_443screen2_v1/`" in text
    assert f"`{ROOT}/reports/features_443screen2_v1.csv`" in text and "1 inventory rows" in text


def test_report_is_the_same_for_the_same_inputs_and_lists_failed_fields():
    assert _render() == _render()
    assert "No acceptance record is published" in _render(acceptance=[])
    failed = dict(RUNS["3"], n_failed=1, failed=[dict(fov_name="b", error="ValueError: x", traceback="")])
    assert "| 3 | b | ValueError: x |" in _render(runs={"3": failed})
    unassembled = {"10": dict(RUNS["3"], assembly_errors={"A1": "ValueError: frame counts"})}
    assert "| 10 | A1 | not featurized | ValueError: frame counts |" in _render(runs=unassembled)


def test_a_well_with_a_left_out_field_is_featurized_and_the_field_is_listed():
    rows = [_row("3", "C3", "a"), _row("3", "C3", "short", features="left out")]
    metadata = {("3", "C3"): dict(_metadata(100), frames_per_recording=8389,
                                  fields_left_out=[dict(fov_name="short", n_frames_analyzed=7849)])}
    (well,) = run_report.well_reports(rows, metadata, PROFILE)
    assert (well.fields_extracted, well.fields_featurized, well.fields_left_out) == (2, 1, 1)
    assert well.complete() and well.state() == "featurized" and well.left_out_fields == (("short", 7849),)
    assert run_report.well_table_rows([well])[0]["fields_left_out"] == 1
    text = _render(wells=[well])
    assert ("**1 of 1 wells are featurized**: 1 of 2 extracted fields, 100 cells, 3,000 spikes. "
            "1 extracted fields of featurized wells were left out.") in text
    assert "| 3 | C3 | featurized | 1 of 2 | 1 | 100 |" in text
    assert "| 3 | C3 | `short` | 7,849 | 8,389 |" in text
    unlisted = run_report.well_reports([_row("3", "C3", "a"), _row("3", "C3", "short", features="not run")], metadata, PROFILE)
    assert not unlisted[0].complete()


def test_report_names_its_release_and_says_the_run_table_is_the_last_run():
    text = _render()
    assert "of release `release-v7` (commit `7c097e6`, config `2939e7042d43`)" in text
    assert "## Last run of each plate" in text and "| Fields in that run |" in text and "| Last run minutes |" in text
