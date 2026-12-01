"""Cycle G3: the rules that build the cell x feature matrix for UMAP / Leiden."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "experiments", "g3"))
import g3_matrix as gm  # noqa: E402

N_FRAMES = 8389


def protocol():
    rows = [("step_1", "step", 800, 1199), ("blue_off_1", "blue_off", 1200, 1599),
            ("step_2", "step", 1600, 1999), ("blue_off_2", "blue_off", 2000, 2399),
            ("step_3", "step", 2400, 2799), ("blue_off_3", "blue_off", 2800, 3199),
            ("step_4", "step", 3200, 3599), ("blue_off_4", "blue_off", 3600, 3999),
            ("ramp_1", "ramp", 4000, 5599), ("blue_off_5", "blue_off", 5600, 5999),
            ("ramp_2", "ramp", 6000, 7599), ("blue_off_6", "blue_off", 7600, 8389)]
    return pd.DataFrame(rows, columns=["epoch_name", "epoch_type", "start_frame", "end_frame"])


def features(n=400, seed=0):
    rng = np.random.default_rng(seed)
    F = pd.DataFrame({c: rng.poisson(0.01, n) for c in gm.BIN_COLUMNS})
    for c in gm.BIN_COLUMNS[16:20]:
        F[c] = rng.poisson(3.0, n)
    F["AP_n_spikes"] = F[list(gm.BIN_COLUMNS)].sum(axis=1)
    for c in gm.TOTAL_COLUMNS[1:] + gm.SHAPE_COLUMNS + gm.TAU_COLUMNS:
        F[c] = rng.normal(5.0, 2.0, n)
    F.loc[:39, list(gm.SHAPE_COLUMNS)] = np.nan
    return F


def test_bins_are_mapped_to_epochs_from_the_protocol():
    bins = gm.bin_epochs(protocol(), N_FRAMES)
    assert len(bins) == 84 and int(bins.stimulus_on.sum()) == 48
    assert bins.loc[bins.bin == 8, "epoch_name"].item() == "pre_stim"
    assert bins.loc[bins.bin == 9, "epoch_name"].item() == "step_1"
    assert not bins.loc[bins.bin == 13, "stimulus_on"].item()
    assert bins.loc[bins.bin == 41, "epoch_type"].item() == "ramp"
    assert bins.loc[bins.bin == 84, "last_frame"].item() == N_FRAMES
    assert list(bins[bins.stimulus_on].bin) == (list(range(9, 13)) + list(range(17, 21)) + list(range(25, 29))
                                                + list(range(33, 37)) + list(range(41, 57)) + list(range(61, 77)))


def test_single_protocol_refuses_fields_that_differ():
    a = protocol().assign(fov_name="a")
    b = protocol().assign(fov_name="b")
    assert len(gm.single_protocol(pd.concat([a, b]))) == 12
    b.loc[0, "start_frame"] = 810
    with pytest.raises(ValueError):
        gm.single_protocol(pd.concat([a, b]))


def test_matrix_has_79_columns_and_bins_share_one_scale():
    F = features()
    on = list(gm.bin_epochs(protocol(), N_FRAMES).query("stimulus_on").column)
    X, cols, rec = gm.build_matrix(F, on)
    assert X.shape == (len(F), 79) and len(cols) == 79 and not np.isnan(X).any()
    assert rec.block.value_counts().to_dict() == {"count_bins": 48, "spike_shape": 18, "totals": 7, "decay_tau": 6}
    assert rec[rec.block == "count_bins"].scale.nunique() == 1
    v = rec.set_index("column").variance_in_matrix
    # a bin where almost nobody spikes keeps almost no weight; an active bin keeps a lot
    assert v["AP_count_bin_041"] < 0.05 * v["AP_count_bin_017"]
    assert abs(v[on].sum() - 48) < 1e-3


def test_missing_values_become_the_median_and_values_are_clipped():
    F = features()
    F.loc[100, "decay_tau_step_1_ms"] = 1e9
    on = list(gm.bin_epochs(protocol(), N_FRAMES).query("stimulus_on").column)
    X, cols, rec = gm.build_matrix(F, on)
    j = cols.index("AP_width50_median_ms")
    assert np.all(X[:40, j] == 0.0)                         # 40 cells without spike-shape values
    assert rec.set_index("column").filled["AP_width50_median_ms"] == pytest.approx(0.9)
    assert X[100, cols.index("decay_tau_step_1_ms")] == gm.CLIP and np.abs(X[:, 48:]).max() <= gm.CLIP


def test_missing_counts_are_refused():
    F = features()
    F["AP_count_bin_017"] = F["AP_count_bin_017"].astype("float64")
    F.loc[0, "AP_count_bin_017"] = np.nan
    on = list(gm.bin_epochs(protocol(), N_FRAMES).query("stimulus_on").column)
    with pytest.raises(ValueError):
        gm.build_matrix(F, on)


def test_epoch_counts_and_eta_squared():
    F = features()
    bins = gm.bin_epochs(protocol(), N_FRAMES)
    ec = gm.epoch_counts(F, bins)
    assert list(ec.columns) == ["spikes_step_1", "spikes_step_2", "spikes_step_3", "spikes_step_4",
                                "spikes_ramp_1", "spikes_ramp_2"]
    assert (ec.spikes_step_2 == F[list(gm.BIN_COLUMNS[16:20])].sum(axis=1)).all()
    g = np.repeat([0, 1], 50)
    assert gm.eta_squared(g.astype(float), g) == pytest.approx(1.0)
    assert gm.eta_squared(np.tile([0.0, 1.0], 50), g) == pytest.approx(0.0)
