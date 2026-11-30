"""Per-field intermediate files and the per-well output folder.

A field's result (:func:`pyali.features.pipeline.featurize_fov`) is saved to its own scratch
folder by :func:`save_fov`; :func:`write_well` concatenates a well's fields, in the order given,
into the package's per-well files (``E:933-1152``, ``save_spike_tables_v26.m``,
``flatten_pause_data_v26.m``):

=============================  ==============================================================
``features.parquet``           one row per cell
``cells_analysis.parquet``     one row per cell: ``cells.parquet`` columns, metrics, QC flags
``spike_events.parquet``       one row per spike
``spike_waveforms.h5``         ``/waveforms`` one 51-sample waveform per spike event
``pause_cell_epochs.parquet``  one row per cell and stimulus epoch
``pause_events.parquet``       one row per pause
``processed_signals.h5``       ``/traces/normalized``, cells in ``analysis_row`` order
``stimulus_epochs.parquet``    the recorded epochs each field was analysed with (not in the package)
``analysis_metadata.json``     settings, sources, per-field summaries (the package writes .mat)
``analysis_complete.txt``      completion marker
=============================  ==============================================================

Conventions kept from the package: ``analysis_row``, ``spike_index``, ``event_row``,
``spike_start_idx`` / ``spike_end_idx`` and all frame numbers are 1-based; HDF5 datasets are laid
out as MATLAB writes them, i.e. h5py shape ``(frames, cells)`` for traces and
``(samples, events)`` for waveforms, the same convention as pyali's ``/traces/raw``.
"""
import json
import os

import numpy as np

FOV_TABLES = ("features", "cells_analysis", "spike_events", "pause_cell_epochs", "pause_events")
WELL_FILES = ("features.parquet", "cells_analysis.parquet", "spike_events.parquet", "spike_waveforms.h5",
              "pause_cell_epochs.parquet", "pause_events.parquet", "processed_signals.h5",
              "stimulus_epochs.parquet", "analysis_metadata.json", "analysis_complete.txt")
DONE = "fov_done.json"


def save_fov(out, folder, fov_name, settings=None):
    """Write one field's tables and arrays to ``folder`` (scratch); ``fov_done.json`` is written
    last and records ``settings`` (the :class:`FeatureConfig` dict the field was made with)."""
    import pandas as pd
    os.makedirs(folder, exist_ok=True)
    for k in FOV_TABLES:
        out[k].to_parquet(os.path.join(folder, k + ".parquet"), index=False)
    np.save(os.path.join(folder, "waveforms.npy"), out["waveforms"])
    np.save(os.path.join(folder, "normalized.npy"), out["normalized"])
    p = out["protocol"]
    ep = pd.DataFrame(p.epoch_table())
    ep.insert(0, "fov_name", fov_name)
    ep.to_parquet(os.path.join(folder, "stimulus_epochs.parquet"), index=False)
    done = dict(fov_name=fov_name, summary=out["summary"], fps=p.fps, n_frames=p.n_frames,
                baseline_windows=[[int(b[0]), int(b[-1])] for b in p.baseline_periods],
                full_scale_v=p.full_scale_v, protocol_source=p.source,
                stimulus_signature=[list(x) for x in p.signature()],
                pyali_git_extraction=out["fov_metadata"].get("pyali_git"), settings=settings)
    with open(os.path.join(folder, DONE), "w") as fh:
        json.dump(done, fh, indent=1)
    return done


def fov_is_done(folder, settings=None):
    """True when the field's scratch folder is complete and, if ``settings`` is given, was made
    with exactly those settings (a scratch folder is never reused across profiles)."""
    path = os.path.join(folder, DONE)
    if not os.path.isfile(path):
        return False
    if settings is None:
        return True
    with open(path) as fh:
        return json.load(fh).get("settings") == json.loads(json.dumps(settings))


def write_well(fov_folders, well_dir, metadata):
    """Assemble a well from its fields' scratch folders (in order) into ``well_dir``.

    ``metadata`` is merged into ``analysis_metadata.json``. Returns that metadata dict.
    """
    import h5py
    import pandas as pd
    os.makedirs(well_dir, exist_ok=True)
    marker = os.path.join(well_dir, "analysis_complete.txt")
    if os.path.isfile(marker):
        os.remove(marker)
    dones = [json.load(open(os.path.join(f, DONE))) for f in fov_folders]

    def cat(name):
        parts = [pd.read_parquet(os.path.join(f, name + ".parquet")) for f in fov_folders]
        parts = [p for p in parts if len(p)] or parts[:1]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    features = cat("features")
    ca = cat("cells_analysis")
    ev = cat("spike_events")
    n_cells = len(ca)
    if len(features) != n_cells or not np.array_equal(features["cell_id"].to_numpy(), ca["cell_id"].to_numpy()):
        raise ValueError("features and cells_analysis are not aligned")
    if ca["cell_id"].duplicated().any():
        raise ValueError("duplicate cell_id within the well")

    # analysis_row and the spike index range (E:415-420, save_spike_tables_v26.m:43-55)
    pos = ca.columns.get_loc("SNR_step")
    ca.insert(pos, "analysis_row", np.arange(1, n_cells + 1, dtype=np.uint32))
    ca.insert(pos + 1, "well_analysis_row", np.arange(1, n_cells + 1, dtype=np.uint32))
    counts = ca["n_spikes"].to_numpy().astype(np.int64)
    if int(counts.sum()) != len(ev):
        raise ValueError("spike counts do not add up to the spike events")
    ends = np.cumsum(counts)
    starts = ends - counts + 1
    ca["spike_start_idx"] = np.where(counts > 0, starts, 0).astype(np.uint64)
    ca["spike_end_idx"] = np.where(counts > 0, ends, 0).astype(np.uint64)
    if len(ev):
        expected = np.repeat(ca["cell_id"].to_numpy(), counts)
        if not np.array_equal(expected, ev["cell_id"].to_numpy()):
            raise ValueError("spike events are not in cell order")
    ev["event_row"] = np.arange(1, len(ev) + 1, dtype=np.uint64)
    # qc_* columns after the others, then the spike index columns (E:848-866, SST:53-55)
    qc_cols = [c for c in ca.columns if c.startswith("qc_")]
    tail = ["n_spikes", "spike_start_idx", "spike_end_idx"]
    ca = ca[[c for c in ca.columns if c not in qc_cols and c not in tail] + qc_cols + tail]

    features.to_parquet(os.path.join(well_dir, "features.parquet"), index=False)
    ca.to_parquet(os.path.join(well_dir, "cells_analysis.parquet"), index=False)
    ev.to_parquet(os.path.join(well_dir, "spike_events.parquet"), index=False)
    cat("pause_cell_epochs").to_parquet(os.path.join(well_dir, "pause_cell_epochs.parquet"), index=False)
    cat("pause_events").to_parquet(os.path.join(well_dir, "pause_events.parquet"), index=False)
    pd.concat([pd.read_parquet(os.path.join(f, "stimulus_epochs.parquet")) for f in fov_folders],
              ignore_index=True).to_parquet(os.path.join(well_dir, "stimulus_epochs.parquet"), index=False)

    # spike_waveforms.h5 (SST:112-130)
    n_ev = len(ev)
    wf = os.path.join(well_dir, "spike_waveforms.h5")
    with h5py.File(wf, "w") as f:
        width = 0
        if n_ev:
            row = 0
            dset = None
            for folder in fov_folders:
                w = np.load(os.path.join(folder, "waveforms.npy"))
                if not len(w):
                    continue
                if dset is None:
                    width = w.shape[1]
                    dset = f.create_dataset("waveforms", shape=(width, n_ev), dtype=np.float32,
                                            chunks=(width, min(n_ev, 1024)), compression="gzip", compression_opts=4)
                dset[:, row:row + len(w)] = w.T
                row += len(w)
            if row != n_ev:
                raise ValueError("waveform rows do not match the spike events")
        else:
            f.create_dataset("empty", data=np.zeros((1, 1), np.uint8))
        f.attrs["n_spikes"] = np.uint64(n_ev)
        f.attrs["waveform_width"] = np.uint32(width)

    # processed_signals.h5 (E:1048-1105)
    n_frames = {d["n_frames"] for d in dones}
    if len(n_frames) != 1:
        raise ValueError(f"fields of one well have different frame counts: {sorted(n_frames)}")
    n_frames = n_frames.pop()
    with h5py.File(os.path.join(well_dir, "processed_signals.h5"), "w") as f:
        dset = f.create_dataset("traces/normalized", shape=(n_frames, n_cells), dtype=np.float32,
                                chunks=(min(1024, n_frames), min(64, max(n_cells, 1))),
                                compression="gzip", compression_opts=4)
        col = 0
        for folder in fov_folders:
            nm = np.load(os.path.join(folder, "normalized.npy"))
            dset[:, col:col + nm.shape[0]] = nm.T
            col += nm.shape[0]
        if col != n_cells:
            raise ValueError("normalized traces do not match the cells")
        f.attrs["analysis_version"] = metadata.get("analysis_version", "")
        f.attrs["fps"] = float(dones[0]["fps"])
        f.attrs["n_cells"] = np.uint32(n_cells)
        f.attrs["n_frames"] = np.uint32(n_frames)
        f.attrs["cell_metadata_file"] = "cells_analysis.parquet"
        f.attrs["feature_file"] = "features.parquet"
        f.attrs["residual_drift_corrected"] = "true"
        f["traces"].attrs["row_mapping"] = ("MATLAB row i (h5py column i-1) corresponds to "
                                            "cells_analysis.analysis_row == i within this well")

    sigs = {json.dumps(d["stimulus_signature"]) for d in dones}
    meta = dict(metadata)
    meta.update(n_cells=int(n_cells), n_fovs=len(fov_folders), n_spikes=int(n_ev), n_frames=int(n_frames),
                n_qc_pass=int(ca["qc_pass"].sum()), n_distinct_stimulus_protocols=len(sigs),
                fields=dones)
    with open(os.path.join(well_dir, "analysis_metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(marker, "w") as fh:
        fh.write(f"complete\nn_cells {n_cells}\nn_fovs {len(fov_folders)}\nn_spikes {n_ev}\n")
    return meta
