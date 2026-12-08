"""Featurize one field: recorded protocol -> preprocessing -> kernel -> spikes -> tables.

:func:`featurize_fov` is the per-field equivalent of the entry script's per-well body
(``analysis_manuscript_V2.7_weighted_brightness.m``, "E", lines 439-919). Every step is per cell,
so running field by field gives the same per-cell results as the package's well-at-a-time run.
"""
import json
import os
import time

import numpy as np

from . import preprocess as pp
from .config import FeatureConfig
from .protocol import build_protocol
from .spikes import sta_kernel
from .stimulus import frame_stimulus
from .table import SPIKE_FIELDS, extract_features

CELLS_FILE, SIGNALS_FILE, METADATA_FILE = "cells.parquet", "signals.h5", "fov_metadata.json"


def read_fov(results_dir):
    """``(cells DataFrame, traces float32 (N, T), fov_metadata dict)`` of a pyali output folder.

    ``/traces/raw`` is ``[T, N]`` on disk with spikes positive (``pyali/results.py``); only the
    traces are read, not the footprints or images.
    """
    import h5py
    import pandas as pd
    cells = pd.read_parquet(os.path.join(results_dir, CELLS_FILE))
    with h5py.File(os.path.join(results_dir, SIGNALS_FILE), "r") as f:
        traces = np.ascontiguousarray(np.asarray(f["/traces/raw"]).T, dtype=np.float32)
    with open(os.path.join(results_dir, METADATA_FILE)) as fh:
        meta = json.load(fh)
    if traces.shape[0] != len(cells):
        raise ValueError(f"{results_dir}: {traces.shape[0]} traces for {len(cells)} cells")
    if "trace_row" in cells.columns and not np.array_equal(cells["trace_row"].to_numpy(), np.arange(len(cells))):
        raise ValueError(f"{results_dir}: cells.parquet rows are not in trace order")
    return cells, traces, meta


def featurize_traces(cells, traces, protocol, cfg=None, keep_intermediates=False):
    """Run the per-cell stage on one field's traces. Returns a dict of tables and arrays:

    ``features``, ``cells_analysis``, ``spike_events``, ``pause_cell_epochs``, ``pause_events``
    (DataFrames), ``waveforms`` (float32, one row per spike event), ``normalized`` (float32
    ``(N, T)``) and ``summary`` (counts and QC totals for the run record).

    With ``keep_intermediates`` the dict also has ``intermediates``: what the detector saw and
    the outputs do not store (``lowpass``, ``highpass``, ``kernel``, ``kernel_source``,
    ``field_kernel``, ``conv`` = matched-filtered trace, ``detection_noise``, ``exp_fit_params``,
    ``drift_slope_per_sec``, ``drift_intercept``). The tables and arrays are the same either way.
    """
    cfg = cfg or FeatureConfig()
    # One BLAS thread: the exponential fit's matrix products round differently with the thread
    # count, which moves a few cells' fits by ~1e-6. Pinned, a field gives the same bytes everywhere.
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                                                           # pragma: no cover
        return _featurize_traces(cells, traces, protocol, cfg, keep_intermediates)
    with threadpool_limits(limits=1):
        return _featurize_traces(cells, traces, protocol, cfg, keep_intermediates)


def _featurize_traces(cells, traces, protocol, cfg, keep_intermediates=False):
    import pandas as pd
    n_cells, n_frames = traces.shape
    if n_frames != protocol.n_frames:
        raise ValueError(f"traces have {n_frames} frames, the protocol {protocol.n_frames}")
    cell_id = cells["cell_id"].astype(str).to_numpy()
    bf = protocol.baseline_frames

    corrected, exp_info = pp.exp_correct(traces, bf, cfg)                         # E:580
    nm_pre, norm_info = pp.flip_norm(corrected, bf)                               # E:592
    del corrected
    nm, drift_info = pp.residual_drift(nm_pre, protocol, cfg)                     # E:604
    del nm_pre
    low, high = pp.split_bands(nm, cfg)
    snr = pp.snr_qc(nm, low, high, bf, cfg)                                       # E:625
    valid_pre = ~exp_info["fail"] & ~norm_info["fail"] & ~drift_info["fail"] & ~snr["abnormal"]   # E:661
    kernel, sta = sta_kernel(high, bf, valid_pre, cfg)                            # E:673
    fx = extract_features(nm, low, high, kernel, protocol, cfg, keep_conv=keep_intermediates)   # E:693
    fq = fx["qc"]

    # ---- cells_analysis (E:731-869, save_spike_tables_v26.m:53-55) ---- #
    ca = cells.copy()
    if "n_spikes" in ca.columns:                                                  # the package overwrites it
        ca = ca.rename(columns={"n_spikes": "n_spikes_pyali"})
    f32 = np.float32
    ca["SNR_step"] = snr["step"].astype(f32)
    ca["SNR_spike"] = snr["spike"].astype(f32)
    ca["noise_std"] = snr["noise_std"].astype(f32)
    ca["exp_fit_rmse"] = exp_info["rmse"].astype(f32)
    ca["normalization_baseline"] = norm_info["baseline"].astype(f32)
    ca["residual_drift_range"] = drift_info["baseline_range"].astype(f32)
    ca["residual_drift_slope_per_sec"] = drift_info["slope_per_sec"].astype(f32)
    ca["residual_drift_r2"] = drift_info["r2"].astype(f32)
    ca["residual_drift_post_range"] = drift_info["post_correction_range"].astype(f32)
    ca["STA_onset_to_peak_frames"] = sta["onset_to_peak_frames"].astype(f32)
    ca["STA_onset_to_peak_ms"] = (sta["onset_to_peak_frames"] / protocol.fps * 1000.0).astype(f32)
    ca["STA_kernel_available"] = sta["kernel_available"]
    ca["STA_initial_spike_count"] = sta["initial_spike_count"].astype(np.uint16)
    ca["STA_valid_spike_count"] = sta["valid_spike_count"].astype(np.uint16)
    ca["STA_onset_available"] = sta["onset_available"]
    ca["STA_onset_used_fallback"] = sta["onset_used_fallback"]
    ca["kernel_source"] = np.asarray(sta["kernel_source"], dtype=object)         # not in the package
    ca["individual_onset_fail_count"] = fq["individual_onset_fail_count"].astype(np.uint16)
    ca["AHP_truncated_by_next_spike_count"] = fq["AHP_truncated_by_next_spike_count"].astype(np.uint16)
    ca["AHP_unavailable_close_spike_count"] = fq["AHP_unavailable_close_spike_count"].astype(np.uint16)
    qcols = dict(
        qc_exp_fit_fail=exp_info["fail"], qc_normalization_fail=norm_info["fail"],
        qc_residual_drift_fail=drift_info["fail"],
        qc_VMAP_ratio_fail=np.ones(n_cells, bool),              # no VMAP reference frames in these movies
        qc_low_step_SNR=snr["fail_low_step"], qc_low_spike_SNR=snr["fail_low_spike"],
        qc_extreme_step_SNR=snr["fail_extreme_step"], qc_extreme_spike_SNR=snr["fail_extreme_spike"],
        qc_extreme_noise_std=snr["fail_extreme_noise"], qc_abnormal_SNR=snr["abnormal"],
        qc_no_STA_spike=sta["no_spike"], qc_analysis_fail=fq["invalid_input"], qc_mixed_trace=fq["close_spikes"],
        qc_no_detected_spike=fq["no_spike"], qc_spike_shape_unavailable=fq["spike_shape_unavailable"],
        qc_STA_onset_fail=fq["STA_onset_fail"])
    for k, v in qcols.items():
        ca[k] = np.asarray(v, bool)
    ca["qc_pass"] = (~ca["qc_exp_fit_fail"] & ~ca["qc_normalization_fail"] & ~ca["qc_residual_drift_fail"]
                     & ~ca["qc_abnormal_SNR"] & ~ca["qc_analysis_fail"])              # E:824
    counts = np.bincount(fx["spikes"]["cell"], minlength=n_cells).astype(np.uint32)
    ca["n_spikes"] = counts

    # ---- features (E:875-919) ---- #
    feat = {"cell_id": cell_id, "VMAP_ratio": np.full(n_cells, np.nan, f32),
            "weighted_brightness": (cells["weighted_brightness"].to_numpy().astype(f32)
                                    if "weighted_brightness" in cells.columns else np.full(n_cells, np.nan, f32))}
    valid_cell = fx["valid_cell"]
    for name, col in fx["columns"].items():
        if name in fx["count_columns"]:                     # missing, not zero, for invalid cells
            feat[name] = pd.array(np.where(valid_cell, col, 0), dtype="UInt16")
            feat[name][~valid_cell] = pd.NA
        else:
            feat[name] = np.asarray(col, np.float64)
    for name, col in fx["added_columns"].items():
        feat[name] = np.asarray(col, np.float64)
    features = pd.DataFrame(feat)

    # ---- spike events (save_spike_tables_v26.m:84-107) ---- #
    sp = fx["spikes"]
    ev = {"cell_id": cell_id[sp["cell"]] if len(sp["cell"]) else np.zeros(0, dtype=object)}
    idx_in_cell = np.zeros(len(sp["cell"]), np.uint32)
    if len(sp["cell"]):
        starts = np.r_[0, np.flatnonzero(np.diff(sp["cell"])) + 1]
        idx_in_cell = (np.arange(len(sp["cell"])) - np.repeat(starts, np.diff(np.r_[starts, len(sp["cell"])])) + 1).astype(np.uint32)
    ev["spike_index"] = idx_in_cell
    for k in SPIKE_FIELDS:
        ev[k] = sp[k]
    spike_events = pd.DataFrame(ev)

    pe = pd.DataFrame(fx["pause_epochs"], columns=["cell", "epoch_index", "epoch_name", "epoch_type", "start_frame",
                                                   "end_frame", "evaluable", "n_spikes", "pause_count"])
    pe.insert(0, "cell_id", cell_id[pe.pop("cell").to_numpy()] if len(pe) else [])
    pe = pe.astype({"epoch_index": np.uint32, "start_frame": np.float64, "end_frame": np.float64,
                    "n_spikes": np.float64, "pause_count": np.uint32})
    pv = pd.DataFrame(fx["pause_events"], columns=["cell", "epoch_index", "pause_index", "start_spike_frame",
                                                   "restart_spike_frame", "gap_ms", "ratio"])
    pv.insert(0, "cell_id", cell_id[pv.pop("cell").to_numpy().astype(int)] if len(pv) else [])
    pv = pv.astype({"epoch_index": np.uint32, "pause_index": np.uint32, "start_spike_frame": np.float64,
                    "restart_spike_frame": np.float64, "gap_ms": np.float64, "ratio": np.float64})

    summary = dict(
        n_cells=int(n_cells), n_frames=int(n_frames), n_spikes=int(len(sp["cell"])),
        n_qc_pass=int(ca["qc_pass"].sum()),
        n_exp_fit_fail=int(exp_info["fail"].sum()), n_exp1_fallback=int(exp_info["used_fallback"].sum()),
        n_normalization_fail=int(norm_info["fail"].sum()), n_residual_drift_fail=int(drift_info["fail"].sum()),
        n_abnormal_snr=int(snr["abnormal"].sum()), n_low_step_snr=int(snr["fail_low_step"].sum()),
        n_low_spike_snr=int(snr["fail_low_spike"].sum()), n_kernel_available=int(sta["kernel_available"].sum()),
        n_kernel_field_median=int((sta["kernel_source"] == "field_median").sum()), profile=cfg.profile,
        n_no_detected_spike=int(fq["no_spike"].sum()), n_mixed_trace=int(fq["close_spikes"].sum()),
        n_analysis_fail=int(fq["invalid_input"].sum()),
        exp_fail_reasons={str(k): int(v) for k, v in zip(*np.unique(exp_info["fail_reason"][exp_info["fail"]], return_counts=True))})
    out = dict(features=features, cells_analysis=ca, spike_events=spike_events, pause_cell_epochs=pe,
               pause_events=pv, waveforms=fx["waveforms"], normalized=nm, summary=summary)
    if keep_intermediates:
        out["intermediates"] = dict(
            lowpass=low, highpass=high, kernel=kernel, kernel_source=np.asarray(sta["kernel_source"], dtype=object),
            field_kernel=sta["field_kernel"], conv=fx["conv"], detection_noise=fq["detection_noise_std"],
            exp_fit_params=exp_info["fit_params"], drift_slope_per_sec=drift_info["slope_per_sec"],
            drift_intercept=drift_info["intercept"], valid_cell=valid_cell)
    return out


def featurize_fov(results_dir, output_data_mat, cfg=None, protocol_hook=None, keep_intermediates=False,
                  channels=None):
    """Featurize one pyali output folder with the stimulus recorded in ``output_data_mat``.

    ``channels`` names the DAQ channels of the recording: a dict with any of ``stim_channel``,
    ``trigger_channel`` and ``illumination_channel`` (:func:`pyali.features.stimulus.frame_stimulus`;
    default: the 443screen2 names).

    ``protocol_hook`` (optional) maps the field's protocol to the one to analyse with; it exists
    for the baseline-window comparison and is not used in production. Returns the
    :func:`featurize_traces` dict plus ``protocol`` and ``fov_metadata``.
    """
    t0 = time.time()
    cells, traces, meta = read_fov(results_dir)
    stim = frame_stimulus(output_data_mat, **(channels or {}))
    protocol = build_protocol(stim, meta)
    if protocol_hook is not None:
        protocol = protocol_hook(protocol)
    out = featurize_traces(cells, traces, protocol, cfg, keep_intermediates)
    out["protocol"], out["fov_metadata"] = protocol, meta
    out["summary"]["seconds"] = round(time.time() - t0, 1)
    return out
