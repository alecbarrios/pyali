"""Cycle G3: the cell x feature matrix used for UMAP / Leiden and for the feature-pair plots.

Only numpy and pandas are needed here, so the rules can be tested in the pyali environment.

The matrix (decided by the user, 2026-12-01):

* 48 spike-count bins that lie in a stimulus-on epoch (step or ramp). Which bins those are is read
  from the run's own ``stimulus_epochs.parquet``. Counts are log1p-transformed and the whole block
  is divided by ONE factor (its pooled standard deviation), so a bin where almost nobody spikes
  carries almost no weight.
* 7 totals: ``AP_n_spikes`` (log1p), 4 step heights, 2 ramp areas.
* 18 spike-shape columns and 6 decay time constants.

The 31 non-bin columns are scaled one by one with median and MAD, clipped at +-5 and missing values
are set to the column median (0 after scaling).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WELLS = ("A1", "A2", "A3", "A4", "C1", "C2", "C3", "C4")
N_BINS = 84
BIN_COLUMNS = tuple(f"AP_count_bin_{k:03d}" for k in range(1, N_BINS + 1))
TOTAL_COLUMNS = ("AP_n_spikes", "step_height_step_1", "step_height_step_2", "step_height_step_3",
                 "step_height_step_4", "ramp_area_ramp_1", "ramp_area_ramp_2")
SHAPE_COLUMNS = ("AP_width20_median_ms", "AP_width50_median_ms", "AP_width80_median_ms",
                 "AP_width50_rise_median_ms", "AP_width50_fall_median_ms", "AP_height_median",
                 "AP_AHP_median", "AP_AHP_delay_median_ms", "AP_upstroke_median",
                 "AP_downstroke_median", "AP_STA_width_ms", "AP_STA_height", "AP_STA_AHP",
                 "AP_STA_upstroke", "AP_STA_downstroke", "AP_width50_std_ms", "AP_width50_CV",
                 "AP_height_CV")
TAU_COLUMNS = ("decay_tau_step_1_ms", "decay_tau_step_2_ms", "decay_tau_step_3_ms",
               "decay_tau_step_4_ms", "decay_tau_ramp_1_ms", "decay_tau_ramp_2_ms")
CELL_COLUMNS = ("cell_id", "plate", "well", "fov", "x_px", "y_px", "SNR_spike", "SNR_step",
                "noise_std", "weighted_brightness", "qc_pass", "n_spikes", "kernel_source")
CLIP = 5.0


def bin_frames(k: int, n_frames: int, bin_frames_: int = 100) -> tuple[int, int]:
    """First and last frame (1-based, inclusive) of count bin ``k``; the last bin ends at the last frame."""
    first = bin_frames_ * (k - 1) + 1
    last = n_frames if k == N_BINS else bin_frames_ * k
    return first, last


def bin_epochs(epochs: pd.DataFrame, n_frames: int, bin_frames_: int = 100) -> pd.DataFrame:
    """One row per count bin: the epoch that covers most of it and whether the light is on.

    ``epochs`` holds one field's rows of ``stimulus_epochs.parquet``. Frames before the first epoch
    are labelled ``pre_stim``.
    """
    rows = []
    for k in range(1, N_BINS + 1):
        first, last = bin_frames(k, n_frames, bin_frames_)
        name, kind = "pre_stim", "pre_stim"
        for e in epochs.itertuples():
            overlap = min(last, e.end_frame) - max(first, e.start_frame) + 1
            if overlap > (last - first + 1) / 2:
                name, kind = e.epoch_name, e.epoch_type
        rows.append((k, BIN_COLUMNS[k - 1], first, last, name, kind, kind in ("step", "ramp")))
    return pd.DataFrame(rows, columns=["bin", "column", "first_frame", "last_frame", "epoch_name",
                                       "epoch_type", "stimulus_on"])


def single_protocol(epochs_all: pd.DataFrame) -> pd.DataFrame:
    """The one stimulus protocol shared by every field; raises if fields differ."""
    key = pd.Series({name: tuple(zip(d.epoch_name, d.start_frame, d.end_frame))
                     for name, d in epochs_all.groupby("fov_name", sort=False)})
    if key.nunique() != 1:
        raise ValueError(f"{key.nunique()} distinct stimulus protocols; bins cannot be mapped to epochs")
    first = epochs_all.fov_name.iloc[0]
    return epochs_all[epochs_all.fov_name == first].reset_index(drop=True)


def epoch_counts(features: pd.DataFrame, bins: pd.DataFrame) -> pd.DataFrame:
    """Spikes per stimulus-on epoch (sum of that epoch's bins), one column per epoch."""
    out = {}
    for name, d in bins[bins.stimulus_on].groupby("epoch_name", sort=False):
        out[f"spikes_{name}"] = features[list(d.column)].sum(axis=1, min_count=1)
    return pd.DataFrame(out, index=features.index)


def median_spike_snr(features: pd.DataFrame, cells: pd.DataFrame) -> pd.Series:
    """Median spike height over the cell's noise (both on the normalized trace)."""
    return (features["AP_height_median"].astype("float64").to_numpy()
            / cells["noise_std"].astype("float64").to_numpy())


def build_matrix(features: pd.DataFrame, on_bins: list[str]) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Scaled matrix, its column names, and a per-column record of how it was scaled.

    Rows with a missing value in the bin block or in ``TOTAL_COLUMNS`` must be removed by the caller.
    """
    single = list(TOTAL_COLUMNS + SHAPE_COLUMNS + TAU_COLUMNS)
    B = np.log1p(features[on_bins].to_numpy("float64"))
    if np.isnan(B).any():
        raise ValueError("missing spike counts; filter those cells first")
    pooled_sd = float(np.sqrt(((B - B.mean(axis=0)) ** 2).mean()))
    B = B / pooled_sd
    S = features[single].astype("float64").copy()
    S["AP_n_spikes"] = np.log1p(S["AP_n_spikes"])
    filled = S.notna().mean()
    med = S.median()
    mad = (S - med).abs().median() * 1.4826
    scale = mad.where(mad > 0, S.std()).replace(0, 1.0)
    Z = ((S - med) / scale).clip(-CLIP, CLIP).fillna(0.0).to_numpy()
    X = np.hstack([B, Z]).astype("float32")
    block = (["count_bins"] * len(on_bins) + ["totals"] * len(TOTAL_COLUMNS)
             + ["spike_shape"] * len(SHAPE_COLUMNS) + ["decay_tau"] * len(TAU_COLUMNS))
    record = pd.DataFrame({
        "column": on_bins + single, "block": block,
        "transform": ["log1p"] * len(on_bins) + ["log1p" if c == "AP_n_spikes" else "none" for c in single],
        "center": [0.0] * len(on_bins) + med.tolist(),
        "scale": [pooled_sd] * len(on_bins) + scale.tolist(),
        "filled": [1.0] * len(on_bins) + filled.tolist(),
        "variance_in_matrix": X.var(axis=0).tolist()})
    return X, on_bins + single, record


def eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    """Share of the variance of ``values`` that lies between ``groups`` (rows with NaN ignored)."""
    v = np.asarray(values, "float64")
    ok = np.isfinite(v)
    v = v[ok]
    g = pd.Series(v).groupby(np.asarray(groups)[ok])
    total = ((v - v.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    return float((g.size() * (g.mean() - v.mean()) ** 2).sum() / total)


def load_run(root: str, wells=WELLS):
    """Features, cell table and stimulus epochs of one feature run, wells concatenated in order."""
    feats = pd.concat([pd.read_parquet(f"{root}/Well_{w}/features.parquet") for w in wells],
                      ignore_index=True)
    cells = pd.concat([pd.read_parquet(f"{root}/Well_{w}/cells_analysis.parquet",
                                       columns=list(CELL_COLUMNS)) for w in wells], ignore_index=True)
    epochs = pd.concat([pd.read_parquet(f"{root}/Well_{w}/stimulus_epochs.parquet") for w in wells],
                       ignore_index=True)
    if not (feats.cell_id.to_numpy() == cells.cell_id.to_numpy()).all():
        raise ValueError("features.parquet and cells_analysis.parquet are not in the same cell order")
    return feats, cells, epochs
