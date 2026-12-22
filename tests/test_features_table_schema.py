"""pyali.features.table_schema: the declared tables equal the published ones, and every deviation is found."""
import copy
import json
import os

import pytest

from pyali.features import table_schema as schema
from pyali.features.config import get_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPOCHS = ("step_1", "step_2", "step_3", "step_4", "ramp_1", "ramp_2")
SETTINGS = get_config("443screen2_v1").as_dict()
N_FRAMES, N_CELLS, N_SPIKES = 8389, 7, 40


def _published():
    with open(os.path.join(REPO, "tests", "data", "published_feature_tables_443screen2.json")) as f:
        return {table: [tuple(column) for column in columns] for table, columns in json.load(f).items()}


def _metadata():
    signature = [[name, 0, 1, 1.0] for name in EPOCHS]
    return dict(settings=SETTINGS, n_frames=N_FRAMES, n_cells=N_CELLS, n_spikes=N_SPIKES,
                fields=[dict(stimulus_signature=signature), dict(stimulus_signature=signature)])


def _contents():
    rows = {schema.FEATURES_TABLE: N_CELLS, schema.CELLS_ANALYSIS_TABLE: N_CELLS, schema.SPIKE_EVENTS_TABLE: N_SPIKES}
    tables = {table: dict(columns=list(columns), rows=rows.get(table, 3)) for table, columns in _published().items()}
    arrays = {schema.SPIKE_WAVEFORMS_ARRAYS: {"waveforms": ((51, N_SPIKES), "float32")},
              schema.PROCESSED_SIGNALS_ARRAYS: {"traces/normalized": ((N_FRAMES, N_CELLS), "float32")}}
    return dict(tables=tables, arrays=arrays)


def test_declared_tables_equal_the_published_443screen2_tables():
    declared = schema.expected_tables(N_FRAMES, SETTINGS, EPOCHS)
    assert {table: [(c.name, c.arrow_type) for c in columns] for table, columns in declared.items()} == _published()
    assert len(declared[schema.FEATURES_TABLE]) == 280


def test_count_bins_follow_the_frame_count():
    assert schema.count_bins(8389, 100) == 84 and schema.count_bins(7849, 100) == 79 and schema.count_bins(8300, 100) == 83
    names = [c.name for c in schema.features_columns(2, ("step_1", "ramp_1"))]
    assert names[3:6] == ["AP_count_bin_001", "AP_count_bin_002", "AP_n_spikes"]
    assert names[-8:] == ["pause_count_ramp_1", "pause_max_gap_ramp_1_ms", "pause_max_ratio_ramp_1", "step_height_step_1",
                          "ramp_area_ramp_1", "rheobase_frame_ramp_1", "decay_tau_step_1_ms", "decay_tau_ramp_1_ms"][-6:] + \
        ["rheobase_ms_ramp_1", "rheobase_stim_frac_ramp_1"]
    with pytest.raises(schema.SchemaError):
        schema.epoch_type("pulse_1")


def test_a_well_that_matches_has_no_differences():
    assert schema.well_differences(_metadata(), _contents()) == []


def _changed(change):
    contents = copy.deepcopy(_contents())
    change(contents)
    return schema.well_differences(_metadata(), contents)


def test_every_kind_of_deviation_is_reported():
    features = schema.FEATURES_TABLE
    assert _changed(lambda c: c["tables"][features]["columns"].append(("new_feature", "double"))) == \
        [f"{features}: column new_feature is not declared"]
    assert _changed(lambda c: c["tables"][features]["columns"].pop(5)) == [f"{features}: column AP_count_bin_003 is missing"]
    assert _changed(lambda c: c["tables"][features]["columns"].__setitem__(1, ("VMAP_ratio", "double"))) == \
        [f"{features}: column VMAP_ratio is double, declared float"]
    assert _changed(lambda c: c["tables"][features]["columns"].reverse()) == [f"{features}: the columns are not in the declared order"]
    assert _changed(lambda c: c["tables"][features].__setitem__("rows", 6)) == \
        [f"{features}: 6 rows, the well's metadata says {N_CELLS}"]
    assert _changed(lambda c: c["tables"].pop(schema.PAUSE_EVENTS_TABLE)) == [f"{schema.PAUSE_EVENTS_TABLE}: the table is missing"]
    assert _changed(lambda c: c["tables"].__setitem__("extra.parquet", dict(columns=[], rows=0))) == \
        ["extra.parquet: the table is not declared"]
    assert "processed_signals.h5: holds" in _changed(
        lambda c: c["arrays"][schema.PROCESSED_SIGNALS_ARRAYS].__setitem__("traces/normalized", ((8000, N_CELLS), "float32")))[0]
    assert "spike_waveforms.h5: holds" in _changed(lambda c: c["arrays"].pop(schema.SPIKE_WAVEFORMS_ARRAYS))[0]


def test_a_short_recording_or_a_second_protocol_does_not_fit_the_well():
    metadata = _metadata()
    metadata["n_frames"] = 7849
    differences = schema.well_differences(metadata, _contents())
    assert f"{schema.FEATURES_TABLE}: column AP_count_bin_080 is not declared" in differences
    metadata = _metadata()
    metadata["fields"][1]["stimulus_signature"] = [["step_1", 0, 1, 1.0]]
    assert schema.well_differences(metadata, _contents()) == \
        ["the well's fields have 2 different stimulus protocols; one is required"]


def test_a_well_without_spikes_holds_the_empty_waveform_dataset():
    metadata = dict(_metadata(), n_spikes=0)
    contents = _contents()
    contents["tables"][schema.SPIKE_EVENTS_TABLE]["rows"] = 0
    contents["arrays"][schema.SPIKE_WAVEFORMS_ARRAYS] = {"empty": ((1, 1), "uint8")}
    assert schema.well_differences(metadata, contents) == []
