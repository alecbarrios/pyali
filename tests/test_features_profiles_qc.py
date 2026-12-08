"""Settings profiles, the field-median kernel fallback, intermediates and the detection-QC helpers."""
import numpy as np
import pytest

from tests import features_synth as fs
from pyali.features import qc
from pyali.features.config import PROFILES, FeatureConfig, get_config
from pyali.features.pipeline import featurize_traces
from pyali.features.spikes import sta_kernel


@pytest.fixture(scope="module")
def field():
    cells, traces, truth, names = fs.field()
    return cells, traces, truth, names, fs.protocol()


def test_profiles():
    pkg = get_config("package")
    assert pkg == FeatureConfig() and pkg.spike_snr_threshold == 6.0 and pkg.kernel_fallback == "delta"
    v1 = get_config("443screen2_v1")
    assert v1.profile == "443screen2_v1" and v1.spike_snr_threshold == 4.5 and v1.kernel_fallback == "delta"
    changed = {k for k, v in v1.as_dict().items() if v != pkg.as_dict()[k]}
    assert changed == {"profile"} | set(PROFILES["443screen2_v1"])              # nothing else differs from the package
    v2 = get_config("443screen2-2_v1")                                          # the 443screen2-2 batch: 4 sigma
    assert v2.profile == "443screen2-2_v1" and v2.spike_snr_threshold == 4.0
    assert {k for k, v in v2.as_dict().items() if pkg.as_dict()[k] != v} == {"profile", "spike_snr_threshold"}
    c = get_config("package", {"spike_snr_threshold": "5", "min_peak_distance_frames": "4"})
    assert (c.profile, c.spike_snr_threshold, c.min_peak_distance_frames) == ("package+custom", 5.0, 4)
    for bad in ({"nope": "1"}, {"profile": "x"}, {"kernel_fallback": "mean"}, {"min_peak_distance_frames": "x"}):
        with pytest.raises(ValueError):
            get_config("package", bad)
    with pytest.raises(ValueError):
        get_config("unknown")


def test_package_profile_and_intermediates_leave_outputs_unchanged(field):
    cells, traces, truth, names, proto = field
    a = featurize_traces(cells, traces, proto)
    b = featurize_traces(cells, traces, proto, get_config("package"), keep_intermediates=True)
    for k in ("features", "cells_analysis", "spike_events", "pause_cell_epochs", "pause_events"):
        assert a[k].equals(b[k]), k
    assert np.array_equal(a["normalized"], b["normalized"], equal_nan=True) and "intermediates" not in a
    I = b["intermediates"]
    n, T = traces.shape
    assert I["conv"].shape == I["lowpass"].shape == I["highpass"].shape == (n, T) and I["kernel"].shape == (n, 31)
    assert I["exp_fit_params"].shape == (n, 4) and np.isfinite(I["exp_fit_params"][0]).all()
    assert list(b["cells_analysis"].kernel_source[:4]) == ["own", "own", "own", "none"]


def test_lower_threshold_only_adds_spikes(field):
    cells, traces, truth, names, proto = field
    a = featurize_traces(cells, traces, proto)
    b = featurize_traces(cells, traces, proto, get_config("package", {"spike_snr_threshold": "4.5"}))
    sa = set(zip(a["spike_events"].cell_id, a["spike_events"].spike_frames))
    sb = set(zip(b["spike_events"].cell_id, b["spike_events"].spike_frames))
    assert sa <= sb and b["summary"]["profile"] == "package+custom"


def test_field_median_kernel_fallback():
    rng = np.random.default_rng(0)
    cfg = get_config("package", {"kernel_fallback": "field_median"})
    T, n = 4000, 8
    hp = 0.002 * rng.standard_normal((n, T)).astype(np.float32)
    shape = np.zeros(31)
    shape[13:20] = [0.1, 0.4, 1.0, 0.5, 0.2, 0.1, 0.05]                        # peak at the centre sample
    for i in range(6):                                                          # six cells with big isolated spikes
        for f in range(300, 3600, 200):
            hp[i, f - 15:f + 16] += (0.05 + 0.01 * i) * shape
    bf = np.arange(1, 201)
    k, info = sta_kernel(hp, bf, np.ones(n, bool), cfg)
    assert list(info["kernel_source"]) == ["own"] * 6 + ["field_median"] * 2
    field_kernel = info["field_kernel"]
    assert field_kernel[15] == pytest.approx(1.0) and np.allclose(k[6], field_kernel, atol=1e-6) and np.allclose(k[7], k[6])
    np.testing.assert_allclose(field_kernel[13:20], shape[13:20], atol=0.05)    # unit-peak median of the own kernels
    k0, info0 = sta_kernel(hp, bf, np.ones(n, bool), get_config("package"))
    assert list(info0["kernel_source"]) == ["own"] * 6 + ["none"] * 2 and k0[7, 15] == 1 and k0[7].sum() == 1
    np.testing.assert_array_equal(k0[:6], k[:6])                                # own kernels are untouched
    few = get_config("package", {"kernel_fallback": "field_median", "kernel_fallback_min_cells": "7"})
    assert list(sta_kernel(hp, bf, np.ones(n, bool), few)[1]["kernel_source"][6:]) == ["none", "none"]


def test_peak_classes_reproduce_the_detected_spikes(field):
    cells, traces, truth, names, proto = field
    cfg = get_config("package", {"spike_snr_threshold": "4.5"})
    out = featurize_traces(cells, traces, proto, cfg, keep_intermediates=True)
    I, ev = out["intermediates"], out["spike_events"]
    for i in range(4):
        pk = qc.classify_peaks(I["conv"][i], I["highpass"][i], I["detection_noise"][i], cfg)
        called = np.unique(pk["frame"][pk["cls"] != "uncalled"])
        assert called.tolist() == ev.spike_frames[ev.cell_id == cells.cell_id[i]].tolist()
        assert set(pk["cls"]) <= {"strong", "called", "uncalled"}
        assert (pk["height"][pk["cls"] == "uncalled"] <= 4.5).all() and (pk["height"][pk["cls"] == "strong"] >= 6).all()
        assert (np.diff(pk["peak_frame"]) > cfg.min_peak_distance_frames).all()


def test_control_counts_on_noise_and_on_spikes():
    rng = np.random.default_rng(1)
    cfg = FeatureConfig()
    T = 8000
    conv = rng.standard_normal((2, T))
    for f in range(500, 7500, 400):                                             # cell 1: spikes, each followed by a trough
        conv[1, f] += 15.0
        conv[1, f + 8:f + 20] -= 6.0
    c = qc.control_counts(conv, np.ones(2), cfg, thresholds=(2.5, 3.5))
    # pure noise: flipped and unflipped counts agree, and the noise share is about 1
    assert abs(c["pos"][0, 0] - c["neg"][0, 0]) < 0.35 * c["pos"][0, 0]
    assert 0.6 < (c["neg_far"][0, 0] / c["exposure"][0, 0]) / c["pos"][0, 0] < 1.5
    # the troughs after spikes are large flipped peaks, and they are not counted as noise
    assert c["neg"][1, 1] >= 18
    assert c["neg_far"][1, 1] <= c["neg"][1, 1] - 18 and c["pos"][1, 1] >= 18
    ex = np.zeros(T, bool)
    ex[:4000] = True
    half = qc.control_counts(conv, np.ones(2), cfg, thresholds=(2.5,), exclude=ex)
    assert half["pos"][0, 0] < c["pos"][0, 0] and half["neg"][0, 0] == c["neg"][0, 0]


def test_edge_mask_cell_choice_and_zoom_window():
    p = fs.protocol()
    m = qc.edge_mask(p, after=60)
    e = p.stim_epochs[0]
    assert m[e.start_frame - 1] and m[e.start_frame - 1 + 60] and not m[e.start_frame - 2] and not m[e.start_frame + 60]
    assert m[e.end_frame] and m[e.end_frame + 60] and not m[e.end_frame + 61] and m.sum() == 12 * 61
    snr = np.arange(40.0)
    rows, quart = qc.pick_cells(snr, np.ones(40, bool))
    assert rows.tolist() == [1, 5, 8, 11, 15, 18, 21, 25, 28, 31, 35, 38] and quart.tolist() == [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3
    has = np.zeros(40, bool)
    has[[3, 7, 30]] = True
    rows, quart = qc.pick_cells(snr, has)                                       # a small pool gives fewer cells, no repeats
    assert sorted(rows.tolist()) == [3, 7, 30] and len(set(rows.tolist())) == 3
    assert qc.pick_cells(snr, np.zeros(40, bool))[0].size == 0
    # a 0-based start s covers the 1-based frames s+1 .. s+800
    assert qc.busiest_window([10, 11, 2000, 2001, 2002], 8000, 800) in range(1202, 2000)
    assert qc.busiest_window([100, 5000], 8000, 800, tie_frames=[5100, 5200]) in range(4400, 5000)
