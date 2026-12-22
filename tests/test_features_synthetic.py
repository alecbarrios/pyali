"""pyali.features end to end on a synthetic field whose spikes, intervals and plateaus are known.

There is no MATLAB reference output for the package this code was ported from, so these tests
pin the port to ground truth instead: planted spikes must be found at their frames and every
feature that follows from them must have the value the planted train implies.
"""
import json
import os

import h5py
import numpy as np
import pandas as pd
import pytest

from tests import features_synth as fs
from pyali import output_layout
from pyali.features import io as fio
from pyali.features import table as tb
from pyali.features.config import FeatureConfig
from pyali.features.pipeline import featurize_traces
from pyali.features.spikes import detect_ap_onset, width_at_level


@pytest.fixture(scope="module")
def result():
    cells, traces, truth, names = fs.field()
    proto = fs.protocol()
    out = featurize_traces(cells, traces, proto)
    out["protocol"], out["fov_metadata"] = proto, fs.metadata()
    return out, cells, truth, names


def _row(out, names, name):
    return out["features"].iloc[names.index(name)]


def test_planted_spikes_are_found_at_their_frames(result):
    out, cells, truth, names = result
    ev = out["spike_events"]
    for i, name in enumerate(names):
        if truth[name] is None:
            continue
        got = ev.loc[ev.cell_id == cells.cell_id[i], "spike_frames"].to_numpy()
        assert got.tolist() == [f + 1 for f in sorted(truth[name])], name          # 1-based frames
    assert out["waveforms"].shape == (len(ev), 51)
    assert ev.spike_index.iloc[0] == 1 and ev.spike_frames.dtype == np.int16


def test_feature_table_layout(result):
    out, cells, truth, names = result
    f = out["features"]
    assert list(f.columns[:3]) == ["cell_id", "VMAP_ratio", "weighted_brightness"]
    assert f.shape[1] == 3 + 273 + 4                                               # the package's 273 + 4 added
    assert list(f.columns[3:87]) == [f"AP_count_bin_{k:03d}" for k in range(1, 85)]
    assert f.columns[87] == "AP_n_spikes"
    assert list(f.columns[-4:]) == ["rheobase_ms_ramp_1", "rheobase_stim_frac_ramp_1",
                                    "rheobase_ms_ramp_2", "rheobase_stim_frac_ramp_2"]
    for name in ("AP_height_slope_step_1_per_ms", "AP_width50_intercept_ramp_2_ms", "AP_AHP_depth_intercept_step_3",
                 "frequency_time_slope_ramp_1_Hz_per_s", "pause_max_gap_step_2_ms", "decay_tau_ramp_2_ms",
                 "step_height_step_4", "ramp_area_ramp_1", "rheobase_frame_ramp_2"):
        assert name in f.columns
    assert f.VMAP_ratio.isna().all() and f.weighted_brightness.dtype == np.float32


def test_regular_train_features(result):
    out, cells, truth, names = result
    a = _row(out, names, "A")
    assert a.AP_n_spikes == len(truth["A"]) == 96
    assert (a.AP_count_bin_009, a.AP_count_bin_010, a.AP_count_bin_001) == (2, 3, 0)
    for e in ("step_1", "step_2", "step_3", "step_4"):
        assert a[f"first_spike_delay_{e}_ms"] == 50.0 and a[f"first_second_ISI_{e}_ms"] == 50.0
        assert a[f"penultimate_last_ISI_{e}_ms"] == 50.0 and a[f"max_spike_rate_{e}_Hz"] == 20.0
        assert a[f"frequency_time_slope_{e}_Hz_per_s"] == pytest.approx(0.0, abs=1e-9)
        assert a[f"frequency_time_intercept_{e}_Hz"] == pytest.approx(20.0)
        assert a[f"pause_count_{e}"] == 0 and a[f"pause_max_gap_{e}_ms"] == 0
    assert a.last_spike_delay_step_1_ms == 450.0
    # rheobase: first spike 400 frames into each ramp
    for k, (first, _last, lvl) in enumerate(fs.RAMPS, 1):
        assert a[f"rheobase_frame_ramp_{k}"] == first + 1 + 400
        assert a[f"rheobase_ms_ramp_{k}"] == 500.0
        assert a[f"rheobase_stim_frac_ramp_{k}"] == pytest.approx(lvl * 401 / 1600, rel=1e-6)
    # spike shape: planted height 0.06; width at half height of the planted shape is 2.69 frames
    assert a.AP_height_median == pytest.approx(fs.SPIKE_HEIGHT, rel=0.1)
    assert a.AP_STA_height == pytest.approx(fs.SPIKE_HEIGHT, rel=0.1)
    true_w50_ms = (1.4 + 9 / 7) * 1000 / fs.FPS
    assert abs(a.AP_width50_median_ms - true_w50_ms) < 1000 / fs.FPS               # within one frame
    assert abs(a.AP_STA_width_ms - true_w50_ms) < 1000 / fs.FPS
    assert a.AP_width20_median_ms > a.AP_width50_median_ms > a.AP_width80_median_ms > 0
    assert a.AP_upstroke_median > 0 > a.AP_downstroke_median


def test_plateaus_and_decay(result):
    out, cells, truth, names = result
    for name in "ABCD":
        r = _row(out, names, name)
        for k, (_a, _b, lvl) in enumerate(fs.STEPS, 1):
            assert r[f"step_height_step_{k}"] == pytest.approx(fs.PLATEAU * lvl, rel=0.1)
        assert r.ramp_area_ramp_1 == pytest.approx(fs.PLATEAU * 1600 / 2, rel=0.05)   # triangle, in frames
        assert r.decay_tau_step_4_ms == pytest.approx(fs.TAU_MS, rel=0.2)
        assert r.decay_tau_ramp_1_ms == pytest.approx(fs.TAU_MS, rel=0.2)


def test_accelerating_train_and_pause(result):
    out, cells, truth, names = result
    b, c = _row(out, names, "B"), _row(out, names, "C")
    t = np.array(truth["B"], float)
    isi = np.diff(t)
    assert b.AP_n_spikes == len(t) and b.frequency_time_slope_step_4_Hz_per_s > 10
    assert b.first_second_ISI_step_4_ms == isi[0] * 1.25 and b.penultimate_last_ISI_step_4_ms == isi[-1] * 1.25
    assert b.max_spike_rate_step_4_Hz == pytest.approx(fs.FPS / isi.min())
    assert np.isnan(b.first_spike_delay_step_1_ms) and np.isnan(b.rheobase_frame_ramp_1)
    assert (c.pause_count_step_4, c.pause_max_gap_step_4_ms, c.pause_max_ratio_step_4) == (1, 200.0, 8.0)
    pv = out["pause_events"]
    assert len(pv) == 1 and pv.cell_id.iloc[0] == cells.cell_id[names.index("C")]
    assert pv.restart_spike_frame.iloc[0] - pv.start_spike_frame.iloc[0] == 160
    pe = out["pause_cell_epochs"]
    assert len(pe) == len(cells) * 6 and pe.evaluable.sum() >= 3


def test_silent_and_invalid_cells(result):
    out, cells, truth, names = result
    f, ca = out["features"], out["cells_analysis"]
    d, e, z = (names.index(k) for k in "DEF")
    assert f.AP_n_spikes[d] == 0 and ca.qc_no_detected_spike[d] and not ca.qc_analysis_fail[d]
    assert np.isnan(f.AP_height_median[d]) and f.step_height_step_4[d] == pytest.approx(fs.PLATEAU, rel=0.1)
    assert ca.qc_residual_drift_fail[e] and ca.qc_analysis_fail[e] and not ca.qc_pass[e]
    assert ca.qc_exp_fit_fail[z] and ca.qc_analysis_fail[z] and not ca.qc_pass[z]
    for i in (e, z):                                                                # missing, not zero
        assert f.AP_n_spikes.isna()[i] and f.AP_count_bin_010.isna()[i] and np.isnan(f.step_height_step_1[i])
    assert not f.AP_n_spikes.isna()[d]
    assert np.isnan(out["normalized"][e]).all() and np.isfinite(out["normalized"][d]).all()
    assert ca.qc_pass[[names.index(k) for k in "ABC"]].all()
    assert "n_spikes_pyali" in ca.columns and ca.n_spikes[names.index("A")] == 96


def test_onset_and_width_on_a_triangle():
    cfg = FeatureConfig()
    w = np.zeros(51)
    w[18:24] = [0.25, 0.5, 1.0, 0.5, 0.25, 0.0]                                     # peak at index 21 (1-based)
    onset, fail, fallback = detect_ap_onset(w, 21, cfg)
    assert not fail and 18 <= onset <= 20
    width, rise, fall = width_at_level(w, 18, 21, 0.5)
    # rising: the last crossing before the peak is at sample 20 (value exactly 0.5); falling: sample 22
    assert (width, rise, fall) == (2.0, 1.0, 1.0)
    assert np.isnan(width_at_level(w, 21, 21, 0.5)[0])
    assert np.isnan(width_at_level(np.ones(51), 18, 21, 2.0)[0])                    # no crossing
    assert detect_ap_onset(np.zeros(51), 21, cfg)[1]                                # flat: fails


def test_linear_fits_and_pause_rule():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    Y = np.column_stack([2 * x + 1, [1.0, np.nan, 5.0, 7.0], [3.0, np.nan, np.nan, 4.0]])
    slope, icpt = tb.linear_fit_columns(x, Y, 3)
    np.testing.assert_allclose(slope[:2], [2.0, 2.0])
    np.testing.assert_allclose(icpt[:2], [1.0, 1.0])
    assert np.isnan(slope[2])                                                       # 2 points < 3
    assert all(np.isnan(tb.linear_fit([1, 1, 1], [1, 2, 3], 3)))                    # no spread in x
    assert all(np.isnan(tb.linear_fit([0, 1], [1, 3], 3)))                          # too few points
    assert tb.linear_fit([0, 1, 2], [1, 3, 5], 3) == (2.0, 1.0)
    # 40 ms gap among 10 ms intervals: ratio 4 but under the 50 ms minimum -> not a pause
    s = np.array([0, 8, 16, 48, 56, 64]) + 100
    assert tb.detect_firing_pauses(s, 800.0, 3, 50.0, 3.0)[0].size == 0
    s = np.array([0, 8, 16, 64, 72, 80]) + 100                                      # 60 ms gap, ratio 6
    ps, pr, gap, ratio = tb.detect_firing_pauses(s, 800.0, 3, 50.0, 3.0)
    assert (ps.tolist(), pr.tolist(), gap.tolist(), ratio.tolist()) == ([116.0], [164.0], [60.0], [6.0])


def test_decay_tau_grid_fit():
    t = np.arange(10, 201) / 800.0
    grid = np.logspace(np.log10(1.25), 3, 192)
    Y = np.vstack([0.05 * np.exp(-t / tau) + 0.01 for tau in (0.012, 0.03, 0.1)] + [np.full(t.size, 0.2)])
    tau, ok = tb.decay_tau_batch(Y, t, np.ones(4, bool), grid)
    np.testing.assert_allclose(tau[:3], [12.0, 30.0, 100.0], rtol=0.02)
    assert ok[:3].all() and not ok[3] and np.isnan(tau[3])                          # flat row: no fit


def test_well_files(result, tmp_path):
    out, cells, truth, names = result
    folders = []
    for k in range(2):                                                              # two "fields"
        o = dict(out)
        for name in fio.FOV_TABLES:
            df = out[name].copy()
            df["cell_id"] = df["cell_id"].astype(str).str.replace("T_", f"F{k}_")
            o[name] = df
        folder = str(tmp_path / "fields" / f"fov{k}")
        done = fio.save_fov(o, folder, f"fov{k}")
        assert fio.fov_is_done(folder) and done["baseline_windows"] == fs.STD_RANGES
        folders.append(folder)
    well = str(tmp_path / "Well_X")
    meta = fio.write_well(folders, well, dict(analysis_version="v", well="X", settings=FeatureConfig().as_dict()))
    assert sorted(os.listdir(well)) == sorted(output_layout.FEATURE_WELL_FILES)
    n = len(cells)
    ca = pd.read_parquet(os.path.join(well, "cells_analysis.parquet"))
    f = pd.read_parquet(os.path.join(well, "features.parquet"))
    ev = pd.read_parquet(os.path.join(well, "spike_events.parquet"))
    assert len(ca) == len(f) == 2 * n and ca.analysis_row.tolist() == list(range(1, 2 * n + 1))
    assert f.cell_id.tolist() == ca.cell_id.tolist() and ca.cell_id.is_unique
    assert ev.event_row.tolist() == list(range(1, len(ev) + 1)) and len(ev) == ca.n_spikes.sum()
    for r in ca.itertuples():                                                       # 1-based inclusive ranges
        if r.n_spikes:
            rows = ev.iloc[r.spike_start_idx - 1:r.spike_end_idx]
            assert len(rows) == r.n_spikes and (rows.cell_id == r.cell_id).all()
        else:
            assert r.spike_start_idx == 0 and r.spike_end_idx == 0
    cols = list(ca.columns)
    qc = [c for c in cols if c.startswith("qc_")]
    assert cols[-3:] == ["n_spikes", "spike_start_idx", "spike_end_idx"] and cols[-4] == "qc_pass"
    assert cols.index("analysis_row") < cols.index("SNR_step") < cols.index(qc[0])
    assert f.AP_n_spikes.isna().sum() == 4 and str(f.AP_n_spikes.dtype) == "UInt16"
    with h5py.File(os.path.join(well, "processed_signals.h5"), "r") as h:
        d = h["traces/normalized"]
        assert d.shape == (fs.N_FRAMES, 2 * n) and h.attrs["n_cells"] == 2 * n
        np.testing.assert_array_equal(d[:, n], out["normalized"][0])
    with h5py.File(os.path.join(well, "spike_waveforms.h5"), "r") as h:
        assert h["waveforms"].shape == (51, len(ev)) and h.attrs["n_spikes"] == len(ev)
        np.testing.assert_array_equal(h["waveforms"][:, 0], out["waveforms"][0])
    ep = pd.read_parquet(os.path.join(well, "stimulus_epochs.parquet"))
    assert len(ep) == 2 * 12 and set(ep.fov_name) == {"fov0", "fov1"}
    m = json.load(open(os.path.join(well, "analysis_metadata.json")))
    assert m["n_cells"] == 2 * n and m["n_distinct_stimulus_protocols"] == 1 and len(m["fields"]) == 2
    assert meta["n_spikes"] == len(ev)
