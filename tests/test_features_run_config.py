"""pyali.features.run_config: the features run config is closed and typed."""
import copy
import json
import os

import pytest

from pyali.features import run_config
from pyali.features.run_config import ConfigError

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO, "configs", "443screen2_features.json")


def _data():
    with open(CONFIG) as f:
        return json.load(f)


def _load(tmp_path, data):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    return run_config.load(str(path))


def test_committed_config_loads_and_derives_its_inventory():
    config = run_config.load(CONFIG)
    assert config.plates == (1, 2, 4, 5) and (config.acceptance.plate, config.acceptance.well) == (3, "C3")
    assert config.features.profile == "443screen2_v1" and config.features.settings["spike_snr_threshold"] == 4.5
    assert config.features.illumination_channel is None and config.features.frames_per_recording == 8389
    assert config.inventory() == config.out_root + "/inventory/inventory_443screen2.csv"
    assert len(config.sha256()) == 64


def _changed(path, value):
    data = _data()
    block = data
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = value
    return data


def _without(path):
    data = _data()
    block = data
    for key in path[:-1]:
        block = block[key]
    del block[path[-1]]
    return data


@pytest.mark.parametrize("data,message", [
    (_changed(["folder"], "TraceAnalysis"), "unknown keys"),
    (_changed(["features", "folder"], "TraceAnalysis"), "unknown keys"),
    (_without(["scratch"]), "missing keys"),
    (_without(["features", "jobs"]), "missing keys"),
    (_changed(["plates"], "1,2"), "expected a list"),
    (_changed(["plates"], [1, "2"]), "expected int"),
    (_changed(["features", "jobs"], True), "expected int"),
    (_changed(["features", "jobs"], 0), "at least 1"),
    (_changed(["plates"], [1, 1]), "without repeats"),
    (_changed(["plates"], [1, 3]), "published plate"),
    (_changed(["variant"], "denoised"), "not one of"),
    (_changed(["out_root"], "/local/root"), "s3://"),
    (_changed(["mount", "bucket"], "other-bucket"), "bucket of out_root"),
    (_changed(["scratch"], "relative/path"), "absolute path"),
    (_changed(["features", "profile"], "443screen2_v9"), "not one of"),
    (_changed(["features", "baseline"], "package-rule"), "not one of"),
    (_changed(["features", "settings", "spike_snr_threshold"], 4.0), "differing \\['spike_snr_threshold'\\]"),
    (_changed(["features", "settings", "spike_snr_treshold"], 4.5), "unknown \\['spike_snr_treshold'\\]"),
    (_without(["features", "settings", "median_filter_size"]), "missing \\['median_filter_size'\\]"),
])
def test_a_config_outside_the_schema_is_refused(tmp_path, data, message):
    with pytest.raises(ConfigError, match=message):
        _load(tmp_path, data)


def test_the_hash_follows_the_values(tmp_path):
    a = _load(tmp_path, _data())
    b = _load(tmp_path, _changed(["features", "jobs"], 56))
    assert a.sha256() == run_config.load(CONFIG).sha256() != b.sha256()
    assert copy.deepcopy(a) == a
