"""The schema of a feature well: which tables and arrays it holds and what each contains.

Everything here is pure. :func:`well_differences` compares what a well holds
(:func:`pyali.features.io.read_well_contents`) with what its own metadata says it must hold, and
returns every difference. A column that is not declared here, a missing column, a column of
another type or in another position, and a table or array of the wrong size are all differences.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple


class SchemaError(ValueError):
    """A feature well that does not match the schema."""


@dataclass(frozen=True)
class Column:
    """One column of a table.

    Attributes:
        name: column name.
        arrow_type: its Arrow type, as ``str(pyarrow.DataType)`` writes it.
    """
    name: str
    arrow_type: str


def _columns(*pairs: Tuple[str, str]) -> Tuple[Column, ...]:
    return tuple(Column(name, arrow_type) for name, arrow_type in pairs)


FEATURES_TABLE = "features.parquet"
CELLS_ANALYSIS_TABLE = "cells_analysis.parquet"
SPIKE_EVENTS_TABLE = "spike_events.parquet"
PAUSE_CELL_EPOCHS_TABLE = "pause_cell_epochs.parquet"
PAUSE_EVENTS_TABLE = "pause_events.parquet"
STIMULUS_EPOCHS_TABLE = "stimulus_epochs.parquet"
SPIKE_WAVEFORMS_ARRAYS = "spike_waveforms.h5"
PROCESSED_SIGNALS_ARRAYS = "processed_signals.h5"

STEP, RAMP = "step", "ramp"

FEATURES_IDENTITY_COLUMNS = _columns(("cell_id", "string"), ("VMAP_ratio", "float"), ("weighted_brightness", "float"))
FEATURES_WHOLE_RECORDING_COLUMNS = (
    "AP_width20_median_ms", "AP_width50_median_ms", "AP_width80_median_ms", "AP_width50_std_ms",
    "AP_width50_CV", "AP_width50_rise_median_ms", "AP_width50_fall_median_ms", "AP_height_median",
    "AP_height_CV", "AP_AHP_median", "AP_AHP_delay_median_ms", "AP_upstroke_median", "AP_downstroke_median",
    "AP_STA_width_ms", "AP_STA_height", "AP_STA_AHP", "AP_STA_upstroke", "AP_STA_downstroke")
ADAPTATION_PROPERTIES = (
    ("AP_height", "per_ms", ""), ("AP_width20", "ms_per_ms", "_ms"), ("AP_width50", "ms_per_ms", "_ms"),
    ("AP_width80", "ms_per_ms", "_ms"), ("AP_width50_rise", "ms_per_ms", "_ms"), ("AP_width50_fall", "ms_per_ms", "_ms"),
    ("AP_AHP_delay", "ms_per_ms", "_ms"), ("AP_AHP_depth", "per_ms", ""))
FIRING_COLUMNS = ("first_spike_delay_{epoch}_ms", "first_second_ISI_{epoch}_ms", "penultimate_last_ISI_{epoch}_ms",
                  "last_spike_delay_{epoch}_ms", "frequency_time_slope_{epoch}_Hz_per_s",
                  "frequency_time_intercept_{epoch}_Hz", "max_spike_rate_{epoch}_Hz")
PAUSE_COLUMNS = ("pause_count_{epoch}", "pause_max_gap_{epoch}_ms", "pause_max_ratio_{epoch}")

CELLS_ANALYSIS_COLUMNS = _columns(
    ("cell_id", "string"), ("experiment_id", "string"), ("plate", "uint16"), ("well", "string"), ("fov",
    "uint16"), ("fov_id", "string"), ("fov_index", "uint32"), ("local_cell_id", "uint16"), ("trace_row",
    "uint32"), ("x_px", "float"), ("y_px", "float"), ("region_id", "uint32"), ("n_spikes_pyali", "uint32"),
    ("source", "string"), ("weighted_brightness", "float"), ("analysis_row", "uint32"), ("well_analysis_row",
    "uint32"), ("SNR_step", "float"), ("SNR_spike", "float"), ("noise_std", "float"), ("exp_fit_rmse", "float"),
    ("normalization_baseline", "float"), ("residual_drift_range", "float"), ("residual_drift_slope_per_sec",
    "float"), ("residual_drift_r2", "float"), ("residual_drift_post_range", "float"),
    ("STA_onset_to_peak_frames", "float"), ("STA_onset_to_peak_ms", "float"), ("STA_kernel_available", "bool"),
    ("STA_initial_spike_count", "uint16"), ("STA_valid_spike_count", "uint16"), ("STA_onset_available", "bool"),
    ("STA_onset_used_fallback", "bool"), ("kernel_source", "string"), ("individual_onset_fail_count", "uint16"),
    ("AHP_truncated_by_next_spike_count", "uint16"), ("AHP_unavailable_close_spike_count", "uint16"),
    ("qc_exp_fit_fail", "bool"), ("qc_normalization_fail", "bool"), ("qc_residual_drift_fail", "bool"),
    ("qc_VMAP_ratio_fail", "bool"), ("qc_low_step_SNR", "bool"), ("qc_low_spike_SNR", "bool"),
    ("qc_extreme_step_SNR", "bool"), ("qc_extreme_spike_SNR", "bool"), ("qc_extreme_noise_std", "bool"),
    ("qc_abnormal_SNR", "bool"), ("qc_no_STA_spike", "bool"), ("qc_analysis_fail", "bool"), ("qc_mixed_trace",
    "bool"), ("qc_no_detected_spike", "bool"), ("qc_spike_shape_unavailable", "bool"), ("qc_STA_onset_fail",
    "bool"), ("qc_pass", "bool"), ("n_spikes", "uint32"), ("spike_start_idx", "uint64"), ("spike_end_idx",
    "uint64"))

SPIKE_EVENTS_COLUMNS = _columns(
    ("cell_id", "string"), ("spike_index", "uint32"), ("spike_frames", "int16"), ("onset_frames", "int16"),
    ("width20_frames", "float"), ("width20_rise_frames", "float"), ("width20_fall_frames", "float"),
    ("width50_frames", "float"), ("width50_rise_frames", "float"), ("width50_fall_frames", "float"),
    ("width80_frames", "float"), ("width80_rise_frames", "float"), ("width80_fall_frames", "float"), ("height",
    "float"), ("AHP", "float"), ("AHP_delay_frames", "int16"), ("upstroke", "float"), ("downstroke", "float"),
    ("event_row", "uint64"))

PAUSE_CELL_EPOCHS_COLUMNS = _columns(
    ("cell_id", "string"), ("epoch_index", "uint32"), ("epoch_name", "string"), ("epoch_type", "string"),
    ("start_frame", "double"), ("end_frame", "double"), ("evaluable", "bool"), ("n_spikes", "double"),
    ("pause_count", "uint32"))

PAUSE_EVENTS_COLUMNS = _columns(
    ("cell_id", "string"), ("epoch_index", "uint32"), ("pause_index", "uint32"), ("start_spike_frame",
    "double"), ("restart_spike_frame", "double"), ("gap_ms", "double"), ("ratio", "double"))

STIMULUS_EPOCHS_COLUMNS = _columns(
    ("fov_name", "string"), ("epoch_name", "string"), ("epoch_type", "string"), ("start_frame", "int64"),
    ("end_frame", "int64"), ("level", "double"), ("command_v_start", "double"), ("command_v_max", "double"),
    ("command_v_end", "double"))


def epoch_type(epoch_name: str) -> str:
    """:data:`STEP` or :data:`RAMP`, read from an epoch name such as ``step_3``."""
    kind = epoch_name.split("_")[0]
    if kind not in (STEP, RAMP):
        raise SchemaError(f"epoch {epoch_name!r} is neither a step nor a ramp")
    return kind


def count_bins(n_frames: int, ap_count_bin_frames: int) -> int:
    """Number of spike-count bins of a recording of ``n_frames`` frames."""
    return math.ceil(n_frames / ap_count_bin_frames)


def features_columns(n_count_bins: int, epoch_names: Sequence[str]) -> Tuple[Column, ...]:
    """The columns of the feature table, in order.

    Args:
        n_count_bins: number of spike-count bins (:func:`count_bins`).
        epoch_names: the stimulus epochs in the order of the protocol, e.g. ``step_1`` ... ``ramp_2``.
    """
    steps = [e for e in epoch_names if epoch_type(e) == STEP]
    ramps = [e for e in epoch_names if epoch_type(e) == RAMP]
    doubles = list(FEATURES_WHOLE_RECORDING_COLUMNS)
    for epoch in epoch_names:
        for prop, slope_unit, intercept_suffix in ADAPTATION_PROPERTIES:
            doubles += [f"{prop}_slope_{epoch}_{slope_unit}", f"{prop}_intercept_{epoch}{intercept_suffix}"]
    for epoch in epoch_names:
        doubles += [template.format(epoch=epoch) for template in FIRING_COLUMNS]
    for epoch in epoch_names:
        doubles += [template.format(epoch=epoch) for template in PAUSE_COLUMNS]
    doubles += [f"step_height_{epoch}" for epoch in steps]
    for epoch in ramps:
        doubles += [f"ramp_area_{epoch}", f"rheobase_frame_{epoch}"]
    doubles += [f"decay_tau_{epoch}_ms" for epoch in epoch_names]
    for epoch in ramps:
        doubles += [f"rheobase_ms_{epoch}", f"rheobase_stim_frac_{epoch}"]
    counts = [f"AP_count_bin_{b:03d}" for b in range(1, n_count_bins + 1)] + ["AP_n_spikes"]
    return (FEATURES_IDENTITY_COLUMNS + tuple(Column(name, "uint16") for name in counts)
            + tuple(Column(name, "double") for name in doubles))


def expected_tables(n_frames: int, settings: Mapping[str, Any], epoch_names: Sequence[str]) -> Dict[str, Tuple[Column, ...]]:
    """``{table file: columns}`` of a well recorded with ``n_frames`` frames and ``epoch_names``."""
    return {FEATURES_TABLE: features_columns(count_bins(n_frames, settings["ap_count_bin_frames"]), epoch_names),
            CELLS_ANALYSIS_TABLE: CELLS_ANALYSIS_COLUMNS, SPIKE_EVENTS_TABLE: SPIKE_EVENTS_COLUMNS,
            PAUSE_CELL_EPOCHS_TABLE: PAUSE_CELL_EPOCHS_COLUMNS, PAUSE_EVENTS_TABLE: PAUSE_EVENTS_COLUMNS,
            STIMULUS_EPOCHS_TABLE: STIMULUS_EPOCHS_COLUMNS}


def expected_arrays(n_frames: int, n_cells: int, n_spikes: int, settings: Mapping[str, Any]) -> Dict[str, Dict[str, Tuple[Tuple[int, ...], str]]]:
    """``{array file: {dataset: (shape, dtype)}}`` of a well."""
    waveform_width = settings["spike_extract_pre_frames"] + settings["spike_extract_post_frames"] + 1
    waveforms = {"waveforms": ((waveform_width, n_spikes), "float32")} if n_spikes else {"empty": ((1, 1), "uint8")}
    return {SPIKE_WAVEFORMS_ARRAYS: waveforms,
            PROCESSED_SIGNALS_ARRAYS: {"traces/normalized": ((n_frames, n_cells), "float32")}}


def expected_rows(n_cells: int, n_spikes: int) -> Dict[str, int]:
    """``{table file: rows}`` for the tables whose size the well's counts fix."""
    return {FEATURES_TABLE: n_cells, CELLS_ANALYSIS_TABLE: n_cells, SPIKE_EVENTS_TABLE: n_spikes}


def column_differences(table: str, expected: Sequence[Column], actual: Sequence[Tuple[str, str]]) -> List[str]:
    """Every difference between a table's columns and its declared ones."""
    declared = {c.name: c.arrow_type for c in expected}
    found = dict(actual)
    differences = [f"{table}: column {name} is not declared" for name, _ in actual if name not in declared]
    differences += [f"{table}: column {c.name} is missing" for c in expected if c.name not in found]
    differences += [f"{table}: column {name} is {found[name]}, declared {declared[name]}"
                    for name, _ in actual if name in declared and found[name] != declared[name]]
    if not differences and [name for name, _ in actual] != [c.name for c in expected]:
        differences.append(f"{table}: the columns are not in the declared order")
    return differences


def well_differences(metadata: Mapping[str, Any], contents: Mapping[str, Any]) -> List[str]:
    """Every difference between a well's files and the schema its own metadata implies.

    Args:
        metadata: the well's ``analysis_metadata.json``.
        contents: what the well holds: ``tables`` maps a table file to ``columns`` (``(name, arrow
            type)`` pairs) and ``rows``; ``arrays`` maps an array file to ``{dataset: (shape, dtype)}``.

    Returns:
        One sentence per difference; empty when the well matches.
    """
    signatures = {tuple(epoch[0] for epoch in field["stimulus_signature"]) for field in metadata["fields"]}
    if len(signatures) != 1:
        return [f"the well's fields have {len(signatures)} different stimulus protocols; one is required"]
    settings, n_frames = metadata["settings"], metadata["n_frames"]
    n_cells, n_spikes = metadata["n_cells"], metadata["n_spikes"]
    differences = []
    tables = expected_tables(n_frames, settings, signatures.pop())
    rows = expected_rows(n_cells, n_spikes)
    for table in sorted(set(tables) | set(contents["tables"])):
        if table not in tables:
            differences.append(f"{table}: the table is not declared")
        elif table not in contents["tables"]:
            differences.append(f"{table}: the table is missing")
        else:
            held = contents["tables"][table]
            differences += column_differences(table, tables[table], held["columns"])
            if table in rows and held["rows"] != rows[table]:
                differences.append(f"{table}: {held['rows']} rows, the well's metadata says {rows[table]}")
    arrays = expected_arrays(n_frames, n_cells, n_spikes, settings)
    for file in sorted(set(arrays) | set(contents["arrays"])):
        held = {name: (tuple(shape), dtype) for name, (shape, dtype) in contents["arrays"].get(file, {}).items()}
        if held != arrays.get(file, {}):
            differences.append(f"{file}: holds {held}, declared {arrays.get(file, {})}")
    return differences
