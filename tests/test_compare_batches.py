"""scripts/compare_batches.py: the table and selection logic (no S3, no figures)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import compare_batches as cb                                              # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs",
                      "compare_443screen2_vs_443screen2-2.json")


def _cells(n=200, seed=0):
    rng = np.random.default_rng(seed)
    snr = rng.uniform(3, 20, n)
    snr[:5] = np.nan
    return pd.DataFrame(dict(
        cell_id=[f"b_P01_A1_F{1 + i % 4:03d}_C{i:04d}" for i in range(n)], plate=1, well="A1", fov=1 + np.arange(n) % 4,
        source=np.where(np.arange(n) % 10 == 0, "unclustered", "spiking"), n_spikes=rng.integers(0, 50, n),
        SNR_step=rng.uniform(2, 9, n), SNR_spike=snr, noise_std=rng.uniform(0.005, 0.02, n),
        qc_pass=np.arange(n) % 20 != 0, batch="b"))


def test_repo_config_loads_and_names_two_batches():
    config = cb.load_config(CONFIG)
    assert [b["label"] for b in config["batches"]] == ["443screen2", "443screen2-2"]
    assert config["quartile_sheets"]["cells_per_quartile"] == 10 and config["quartile_sheets"]["max_png_mb"] == 24
    assert config["out"].startswith("s3://") and "/analysis_outputs/" in config["out"]


def test_load_config_reports_missing_keys(tmp_path):
    config = json.load(open(CONFIG))
    del config["snr_metric"], config["batches"][1]["frame_px"]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"snr_metric.*batches\[1\]\.frame_px"):
        cb.load_config(str(p))


def test_to_local_maps_only_the_mounted_bucket():
    mount = dict(bucket="bkt", path="/mnt/x")
    assert cb.to_local("s3://bkt/a/b", mount) == "/mnt/x/a/b"
    assert cb.to_local("/local/a", mount) == "/local/a"
    with pytest.raises(ValueError):
        cb.to_local("s3://other/a", mount)


def test_megapixels():
    assert cb.megapixels(dict(frame_px=[800, 800])) == pytest.approx(0.64)
    assert cb.megapixels(dict(frame_px=[1024, 1024])) == pytest.approx(1.048576)


def test_quartiles_are_quarters_of_the_finite_values():
    v = _cells()["SNR_spike"]
    cuts = cb.quartile_cuts(v)
    q = cb.assign_quartile(v, cuts)
    assert (q == 0).sum() == 5                                    # the non-finite values
    sizes = [int((q == k).sum()) for k in (1, 2, 3, 4)]
    assert sum(sizes) == 195 and min(sizes) >= 48 and max(sizes) <= 49
    assert cb.assign_quartile([cuts[0]], cuts)[0] == 2            # a value on a cut point goes up


def test_pick_cells_is_repeatable_sorted_and_inside_the_quartile():
    cells = _cells()
    cuts = cb.quartile_cuts(cells["SNR_spike"])
    field = cells[cells["fov"] == 2]
    a = cb.pick_cells(field, "SNR_spike", cuts, 3, 5)
    b = cb.pick_cells(field.sample(frac=1, random_state=1), "SNR_spike", cuts, 3, 5)
    assert list(a["cell_id"]) == list(b["cell_id"]) and len(a) == 5
    assert a["SNR_spike"].is_monotonic_increasing
    assert ((a["SNR_spike"] >= cuts[1]) & (a["SNR_spike"] < cuts[2])).all()
    few = cb.pick_cells(field.head(3), "SNR_spike", cuts, 3, 5)
    assert len(few) <= 3 and few["cell_id"].is_unique


def test_summarize_counts_and_normalizes_by_field_area():
    cells = _cells()
    t = cb.summarize(cells, "SNR_spike", 0.64, ["batch", "plate", "well"])
    r = t.iloc[0]
    assert (r.n_fields, r.n_cells, r.cells_per_field) == (4, 200, 50.0)
    assert r.cells_per_megapixel == pytest.approx(50 / 0.64, abs=0.1)
    assert (r.n_spiking, r.n_unclustered, r.n_qc_pass, r.n_snr_finite) == (180, 20, 190, 195)
    assert r.share_spiking == pytest.approx(0.9) and r.share_qc_pass == pytest.approx(0.95)
    assert r.SNR_spike_p25 < r.SNR_spike_median < r.SNR_spike_p75
    by_field = cb.summarize(cells, "SNR_spike", 0.64, ["batch", "plate", "well", "fov"])
    assert len(by_field) == 4 and by_field["n_cells"].sum() == 200


def test_footprint_centre_and_crop_stay_inside_the_frame():
    plane = np.zeros((100, 120), np.float32)
    plane[97:100, 5:8] = 1
    centre = cb.footprint_centre(plane)
    assert centre == pytest.approx((98, 6))
    r0, c0, size = cb.crop_origin(centre, plane.shape, 48)
    assert (r0, c0, size) == (52, 0, 48)
    assert cb.footprint_centre(np.zeros((10, 10))) == pytest.approx((4.5, 4.5))
