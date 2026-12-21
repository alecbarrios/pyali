"""pyali.output_layout: every builder is inverted by the parser, and the layout is closed."""
import pytest

from pyali import output_layout as layout
from pyali.output_layout import ParsedOutput, PlateOutputs

ROOT = "s3://bucket/AB/pyali/443screen2/analysis_outputs"
PLATE = PlateOutputs(ROOT, 3, "raw")
FEATURES = PLATE.features("443screen2_v1")
FIELD = "150231P-1_W-A1_WT_443screen2_DIV37__burst1"

BUILT = [
    (layout.inventory_path(ROOT, layout.inventory_file("443screen2")),
     ParsedOutput("inventory", "inventory_443screen2.csv")),
    (layout.inventory_path(ROOT, layout.inventory_file("443screen2-2", ["20261203", "20261205"])),
     ParsedOutput("inventory", "inventory_443screen2-2_20261203_20261205.csv")),
    (layout.inventory_backup_path(ROOT, "inventory_443screen2.csv", "20261221T010203Z"),
     ParsedOutput("inventory_backup", "inventory_443screen2_20261221T010203Z.csv", stamp="20261221T010203Z")),
    (PLATE.extraction_file("A1", FIELD, "signals.h5"),
     ParsedOutput("extraction_file", "signals.h5", plate="3", variant="raw", well="A1", field=FIELD)),
    (PLATE.plate_summary(), ParsedOutput("plate_record", "plate_summary.json", plate="3", variant="raw")),
    (PLATE.focus_report(), ParsedOutput("plate_record", "focus_report.csv", plate="3", variant="raw")),
    (PLATE.plate_inventory(), ParsedOutput("plate_record", "inventory_plate_3.csv", plate="3", variant="raw")),
    (PLATE.well_run_record("P3_A1", "fov_index.csv"),
     ParsedOutput("well_run_record", "fov_index.csv", plate="3", variant="raw", run_id="P3_A1")),
    (PLATE.well_run_log("P3_A1", "fov001_P3_A1.log"),
     ParsedOutput("well_run_log", "fov001_P3_A1.log", plate="3", variant="raw", run_id="P3_A1")),
    (FEATURES.well_file("C3", "cells_analysis.parquet"),
     ParsedOutput("feature_file", "cells_analysis.parquet", plate="3", variant="raw", well="C3",
                  profile="443screen2_v1")),
    (PLATE.features("package").well_file("C3", "analysis_complete.txt"),
     ParsedOutput("feature_file", "analysis_complete.txt", plate="3", variant="raw", well="C3", profile="package")),
    (FEATURES.run_record(), ParsedOutput("feature_run_record", "featurize_run_plate_3.json", plate="3",
                                         variant="raw", profile="443screen2_v1")),
    (FEATURES.run_record(["C4", "B4"]),
     ParsedOutput("feature_run_record", "featurize_run_plate_3_B4-C4.json", plate="3", variant="raw",
                  profile="443screen2_v1", wells=("B4", "C4"))),
    (FEATURES.fields_record(), ParsedOutput("feature_fields_record", "featurize_fields_plate_3.csv", plate="3",
                                            variant="raw", profile="443screen2_v1")),
    (FEATURES.log(), ParsedOutput("feature_log", "featurize_plate_3.log", plate="3", variant="raw",
                                  profile="443screen2_v1")),
    (FEATURES.acceptance_record("C3", "0123456789abcdef0123"),
     ParsedOutput("feature_acceptance_record", "acceptance_plate_3_C3_0123456789ab.json", plate="3", variant="raw",
                  well="C3", profile="443screen2_v1", commit="0123456789ab")),
    (layout.features_report_path(ROOT, "443screen2_v1"),
     ParsedOutput("features_report", "features_443screen2_v1.md", profile="443screen2_v1")),
    (layout.features_report_wells_path(ROOT, "443screen2-2_v1"),
     ParsedOutput("features_report_wells", "features_443screen2-2_v1.csv", profile="443screen2-2_v1")),
]


@pytest.mark.parametrize("path,expected", BUILT)
def test_every_builder_is_inverted_by_the_parser(path, expected):
    assert layout.parse_output_key(layout.relative_key(ROOT, path)) == expected


def test_every_kind_of_the_grammar_has_a_builder():
    assert {expected.kind for _, expected in BUILT} == set(layout.OUTPUT_KINDS)


def test_paths_written_by_earlier_runs_are_in_the_layout():
    keys = ["plate_1/raw/Well_A1/150231P-1_W-A1_WT_443screen2_DIV37__burst1/cells.parquet",
            "plate_1/raw/_runs/P1_A1/manifest.jsonl", "plate_1/raw/_runs/P1_A1/logs/fov001_P1_A1.log",
            "plate_3/raw/TraceAnalysis/Well_C3/features.parquet",
            "plate_3/raw/TraceAnalysis/_runs/featurize_run_plate_3_C3.json",
            "plate_3/raw/TraceAnalysis_443screen2_v1/_runs/featurize_plate_3.log",
            "plate_2/raw/TraceAnalysis_443screen2-2_v1/_runs/featurize_fields_plate_2_B4-C3-C4.csv",
            "plate_3/denoised-cellmincer/Well_A2/x__burst1/signals.h5",
            "inventory/inventory_443screen2-2_20261203_20261205_20261206.csv"]
    assert [k for k in keys if layout.parse_output_key(k) is None] == []


@pytest.mark.parametrize("key", [
    "README.md", "plate_3/raw/Well_C3/field/notes.txt", "plate_3/raw/TraceAnalysis_443screen2_v1/Well_C3/extra.parquet",
    "plate_3/other/Well_C3/field/cells.parquet", "plate_3/raw/TraceAnalysis_443screen2_v1/_runs/run.log",
    "plate_2/raw/TraceAnalysis_443screen2-2_v1/_runs/plate_2_20261208/run.log", "plate_x/raw/_runs/plate_summary.json",
    "inventory/_backup/inventory_443screen2_2026-11-30_before_second_feature_run.csv"])
def test_a_key_outside_the_layout_is_not_parsed(key):
    assert layout.parse_output_key(key) is None


def test_feature_folder_and_profile_are_inverses():
    assert layout.feature_folder("package") == "TraceAnalysis"
    assert layout.feature_folder("443screen2_v1") == "TraceAnalysis_443screen2_v1"
    for profile in ("package", "443screen2_v1", "443screen2-2_v1"):
        assert layout.feature_profile(layout.feature_folder(profile)) == profile
    with pytest.raises(ValueError):
        layout.feature_profile("Well_C3")


def test_inventory_columns_of_a_feature_run_are_named_from_its_profile():
    assert layout.inventory_feature_column_prefix("package") == "features"
    assert layout.inventory_feature_column_prefix("443screen2_v1") == "features_443screen2_v1"


def test_roots_can_be_local_or_s3_and_s3_paths_map_through_a_mount():
    assert PlateOutputs("/scratch/root/", 3, "raw").features("package").well_directory("C3") == \
        "/scratch/root/plate_3/raw/TraceAnalysis/Well_C3"
    assert layout.through_mount("s3://bucket/AB/x/y.mat", "/mnt/b") == "/mnt/b/AB/x/y.mat"
    assert layout.through_mount("/already/local", "/mnt/b") == "/already/local"
    assert layout.split_s3_uri("s3://bucket/a/b") == ("bucket", "a/b")
    with pytest.raises(ValueError):
        layout.relative_key(ROOT, "s3://other/key")
