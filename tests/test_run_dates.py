"""``scripts/run_dates.py`` and the 443screen2-2 profile, config and name tokens.

Run: ``/home/jovyan/.venvs/pyali/bin/python -m pytest tests/test_run_dates.py -q``
"""
import csv
import dataclasses
import json
import os
import sys

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "scripts"))
import run_corpus                                                         # noqa: E402
import run_dates as rd                                                    # noqa: E402
import run_pyali                                                          # noqa: E402
from pyali.metadata import parse_dir_name                                 # noqa: E402
from pyali.params import Params                                           # noqa: E402

CONFIG = os.path.join(_REPO, "configs", "443screen2-2.json")
_COLS = ["date", "folder", "timestamp", "plate", "well", "condition", "days_in_vitro", "batch",
         "fov_id", "burst", "frames1_bin", "size_bytes", "positions_fig", "nominal_x", "nominal_y",
         "include", "note"]


def _date_inventory(root, date, entries):
    """Write ``root/date/inventory.csv``; an entry is ``(time, well, condition, fov_id, include, note)``."""
    os.makedirs(os.path.join(root, date))
    rows = []
    for time, well, condition, fov_id, include, note in entries:
        folder = f"{time}_P01_{well}_{condition}_DIV34_443screen2-2__{fov_id}"
        rows.append(dict(date=date, folder=folder, timestamp=time, plate="P01", well=well,
                         condition=condition, days_in_vitro=34, batch="443screen2-2", fov_id=fov_id,
                         burst=fov_id[5:] if fov_id.startswith("burst") else "",
                         frames1_bin=os.path.join(root, date, folder, "frames1.bin"), size_bytes=8,
                         positions_fig="", nominal_x="", nominal_y="", include=include, note=note))
    with open(os.path.join(root, date, "inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_COLS)
        w.writeheader()
        w.writerows(rows)


def _config(root, **changes):
    config = rd.load_config(CONFIG)
    config.update(date_root=root, scratch=os.path.join(root, "scratch"), **changes)
    return config


# --------------------------------------------------------------------------- #
# profile, auto-detection, name tokens
# --------------------------------------------------------------------------- #
def test_profile_443screen2_2_is_the_443screen2_production_run_at_1024():
    a, b = dataclasses.asdict(Params.profile_443screen2_2()), dataclasses.asdict(Params.profile_443screen2())
    assert (a.pop("nrow"), a.pop("ncol")) == (1024, 1024) and (b.pop("nrow"), b.pop("ncol")) == (800, 800)
    assert (a.pop("ws_percentile"), b.pop("ws_percentile")) == (95.0, 90.0)     # the raw run used 95
    assert a == b
    assert Params.profile_443screen2_2(ws_percentile=90.0).ws_percentile == 90.0
    assert run_pyali._AUTO[(1024, 1024, "uint8")] == "443screen2-2"
    assert run_pyali._PROFILES["443screen2-2"]().nrow == 1024


def test_folder_name_tokens_of_the_new_batch():
    d = parse_dir_name("173548_P01_C2_443-30k_DIV34_443screen2-2__burst1")
    assert (d["plate"], d["well"], d["div"], d["burst"], d["batch_id"], d["cell_line"], d["extra"]) == \
        ("P01", "C2", 34, 1, "443screen2-2", "443-30k", [])


# --------------------------------------------------------------------------- #
# the committed config
# --------------------------------------------------------------------------- #
def test_committed_config_lists_every_param_at_the_profile_value():
    config = rd.load_config(CONFIG)
    profile = Params.profile_443screen2_2()
    fields = {f.name for f in dataclasses.fields(profile)} - rd.MANAGED_PARAMS
    assert set(config["params"]) == fields
    assert rd.param_overrides(config) == []
    for name in fields:
        assert config["params"][name] == json.loads(json.dumps(getattr(profile, name))), name


def test_param_overrides_scalars_only_and_names_checked(tmp_path):
    config = _config(str(tmp_path))
    config["params"].update(ws_percentile=90.0, whiten_traces=True, max_region_bbox_frac=None)
    assert rd.param_overrides(config) == ["ws_percentile=90.0", "max_region_bbox_frac=none", "whiten_traces=true"]
    config = _config(str(tmp_path))
    config["params"]["bkg_ranges"] = [[1, 100]]
    with pytest.raises(ValueError, match="bkg_ranges"):
        rd.param_overrides(config)
    config = _config(str(tmp_path))
    config["params"]["ws_percentil"] = 95.0
    with pytest.raises(ValueError, match="ws_percentil"):
        rd.param_overrides(config)
    config = _config(str(tmp_path))
    del config["params"]["svd_rank"]
    with pytest.raises(ValueError, match="svd_rank"):
        rd.param_overrides(config)


# --------------------------------------------------------------------------- #
# date inventory -> run inventory
# --------------------------------------------------------------------------- #
def _entries():
    return [("100000", "A3", "443", "test", True, ""),
            ("100100", "A3", "443", "test", True, ""),
            ("100200", "A3", "443", "burst1", False, "excluded: aborted"),
            ("100300", "A3", "443", "burst1", True, "same plate/well/burst as 100200"),
            ("100400", "A3", "443", "burst2", True, ""),
            ("110000", "B4", "WT", "burst1", True, "")]


def test_run_rows_identity_selection_and_exclusions(tmp_path):
    root = str(tmp_path)
    _date_inventory(root, "20261203", _entries())
    rows = rd.run_rows(_config(root), ["20261203"])
    assert [(r["run_id"], r["burst"], r["batch"], r["include"]) for r in rows] == [
        ("P1_A3", 901, "443", True), ("P1_A3", 902, "443", True), ("P1_A3", 1, "443", False),
        ("P1_A3", 1, "443", True), ("P1_A3", 2, "443", True), ("P1_B4", 1, "WT", True)]
    assert rows[2]["exclude_reason"] == "excluded: aborted"
    assert rows[0]["src_dir"] == os.path.join(root, "20261203", rows[0]["fov_name"])
    bursts_only = rd.run_rows(_config(root, fov_types=["burst"]), ["20261203"])
    assert [r["include"] for r in bursts_only] == [False, False, False, True, True, True]
    assert "test videos are not selected" in bursts_only[0]["exclude_reason"]
    other = rd.run_rows(_config(root, experiment_id="other"), ["20261203"])
    assert not any(r["include"] for r in other)


def test_run_rows_refuses_the_same_fov_twice_and_a_missing_inventory(tmp_path):
    root = str(tmp_path)
    entries = _entries()
    entries[2] = ("100200", "A3", "443", "burst1", True, "")
    _date_inventory(root, "20261203", entries)
    with pytest.raises(ValueError, match="included twice"):
        rd.run_rows(_config(root), ["20261203"])
    with pytest.raises(FileNotFoundError, match="make_inventory.py"):
        rd.run_rows(_config(root), ["20261299"])


def test_run_inventory_is_what_run_corpus_reads(tmp_path):
    root = str(tmp_path)
    _date_inventory(root, "20261203", _entries())
    rows = rd.run_rows(_config(root), ["20261203"])
    inv = str(tmp_path / "run.csv")
    with open(inv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rd.RUN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    run = run_corpus.load_run(inv, "P1_A3", src_root="/mnt/s3ab/AB", experiment_id="443screen2-2")
    assert [r["fov_id"] for r in run if r["include"]] == [
        "443screen2-2_P01_A3_F001", "443screen2-2_P01_A3_F002",
        "443screen2-2_P01_A3_F901", "443screen2-2_P01_A3_F902"]
    assert run[0]["identity"].batch == "443"
    assert all(r["src"] == f"/mnt/s3ab/AB/20261203/{r['fov_name']}" for r in run)


# --------------------------------------------------------------------------- #
# commands and the plan
# --------------------------------------------------------------------------- #
def test_plate_command_carries_the_config(tmp_path):
    config = _config(str(tmp_path), run_pyali_args=["--figures"])
    cmd = rd.plate_command(config, 2, "/s/run.csv", ["ws_percentile=90.0"])
    assert cmd[cmd.index("--plate") + 1] == "2" and cmd[cmd.index("--variant") + 1] == "raw"
    assert cmd[cmd.index("--profile") + 1] == "443screen2-2"
    assert cmd[cmd.index("--experiment-id") + 1] == "443screen2-2"
    assert cmd[cmd.index("--src-root") + 1] == "/mnt/s3ab/AB"
    assert cmd[cmd.index("--kill-below-avail-gb") + 1] == "10" and cmd[cmd.index("--workers") + 1] == "8"
    assert cmd[cmd.index("--max-fov-rss-gb") + 1] == "28"
    assert cmd[cmd.index("--"):] == ["--", "--set", "ws_percentile=90.0", "--figures"]
    plain = rd.plate_command(_config(str(tmp_path), src_root=None), 2, "/s/run.csv", [], verify_only=True)
    assert "--" not in plain and "--src-root" not in plain and plain[-1] == "--verify-only"


def test_plan_runs_nothing_and_writes_nothing(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    _date_inventory(root, "20261203", _entries())
    config_path = str(tmp_path / "config.json")
    with open(config_path, "w") as f:
        json.dump(_config(root), f)
    monkeypatch.setattr(rd.run_plate, "main", lambda args: pytest.fail("the plan must not run a plate"))
    assert rd.main([config_path, "20261203", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "total: 5 videos to run, 1 not run" in out and "NOT RUN 20261203/100200" in out
    assert not os.path.exists(os.path.join(root, "scratch"))


def test_run_stops_at_the_first_incomplete_plate(tmp_path, monkeypatch):
    root = str(tmp_path)
    _date_inventory(root, "20261203", _entries())
    config_path = str(tmp_path / "config.json")
    with open(config_path, "w") as f:
        json.dump(_config(root, src_root=None), f)
    calls = []
    monkeypatch.setattr(rd.shutil, "which", lambda name: "/usr/bin/aws")
    monkeypatch.setattr(rd.run_plate, "main", lambda args: calls.append(args) or 1)
    monkeypatch.setattr(rd, "run_features", lambda *a: pytest.fail("features must wait for a complete extraction"))
    monkeypatch.setattr(rd, "ensure_mount", lambda config: True)
    monkeypatch.setattr(rd, "total_ram_gb", lambda: 261.0)
    assert rd.main([config_path, "20261203"]) == 1
    assert len(calls) == 1 and calls[0][calls[0].index("--plate") + 1] == "1"
    with open(os.path.join(root, "scratch", "run_inventory_443screen2-2.csv"), newline="") as f:
        assert len(list(csv.DictReader(f))) == 6


# --------------------------------------------------------------------------- #
# memory budget, mount
# --------------------------------------------------------------------------- #
def test_memory_budget_is_workers_times_limit_plus_reserve(tmp_path):
    config = _config(str(tmp_path))                                  # 8 x 28 + 25
    assert rd.memory_budget(config, total_gb=261.0) == (249, 261.0, True)
    assert rd.memory_budget(dict(config, max_fov_rss_gb=30), total_gb=261.0) == (265, 261.0, False)
    assert rd.memory_budget(dict(config, workers=5, max_fov_rss_gb=30), total_gb=261.0)[2] is True
    assert rd.memory_budget(dict(config, max_fov_rss_gb=0), total_gb=261.0)[2] is False   # no limit, no bound


def test_run_is_refused_when_the_budget_does_not_fit(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    _date_inventory(root, "20261203", _entries())
    config_path = str(tmp_path / "config.json")
    with open(config_path, "w") as f:
        json.dump(_config(root, workers=20), f)
    monkeypatch.setattr(rd.run_plate, "main", lambda args: pytest.fail("must not run"))
    monkeypatch.setattr(rd, "ensure_mount", lambda config: pytest.fail("must not mount"))
    monkeypatch.setattr(rd, "total_ram_gb", lambda: 261.0)
    assert rd.main([config_path, "20261203"]) == 2
    assert "refusing to run" in capsys.readouterr().out


def test_ensure_mount_mounts_read_only_only_when_needed(tmp_path, monkeypatch):
    config = _config(str(tmp_path))
    calls, mounted = [], [False]

    def run(cmd):
        calls.append(cmd)
        if "mount-s3" in cmd:
            mounted[0] = True
    monkeypatch.setattr(rd.os.path, "ismount", lambda path: mounted[0])
    assert rd.ensure_mount(config, run=run) is True
    assert calls[-1] == ["sudo", "-n", "mount-s3", "--read-only", "--allow-other",
                         "spatial-technology-platform", "/mnt/s3ab"]
    calls.clear()
    assert rd.ensure_mount(config, run=run) is True and calls == []          # already mounted
    assert rd.ensure_mount(dict(config, mount=None), run=run) is True and calls == []
    mounted[0] = False
    assert rd.ensure_mount(config, run=lambda cmd: None) is False            # the mount did not appear


# --------------------------------------------------------------------------- #
# features stage
# --------------------------------------------------------------------------- #
def test_committed_config_lists_every_feature_setting_and_the_channels():
    from pyali.features.config import get_config
    config = rd.load_config(CONFIG)
    feat = config["features"]
    current = get_config(feat["profile"]).as_dict()
    assert current.pop("profile") == "443screen2-2_v1" and feat["settings"] == current
    assert feat["settings"]["spike_snr_threshold"] == 4.0 and feat["folder"] == "TraceAnalysis_443screen2-2_v1"
    assert rd.feature_overrides(config) == []
    assert (feat["stimulus_channel"], feat["illumination_channel"], feat["trigger_channel"]) == \
        ("Blue LED 488", "White LED", "Cam Trigger")


def test_feature_overrides_and_name_check(tmp_path):
    config = _config(str(tmp_path))
    config["features"]["settings"].update(spike_snr_threshold=5.0, exp_use_exp1_fallback=False)
    assert sorted(rd.feature_overrides(config)) == ["exp_use_exp1_fallback=false", "spike_snr_threshold=5.0"]
    config = _config(str(tmp_path))
    config["features"]["settings"]["spike_snr_treshold"] = 5.0
    with pytest.raises(ValueError, match="spike_snr_treshold"):
        rd.feature_overrides(config)


def test_feature_commands(tmp_path):
    config = _config(str(tmp_path))
    cmd = rd.featurize_command(config, 2, "/s/master.csv", ["spike_snr_threshold=5.0"])
    assert cmd[0].endswith("featurize_plate.py") and cmd[cmd.index("--plate") + 1] == "2"
    assert cmd[cmd.index("--out") + 1].endswith("/analysis_outputs/plate_2/raw/TraceAnalysis_443screen2-2_v1")
    assert cmd[cmd.index("--stimulus-channel") + 1] == "Blue LED 488"
    assert cmd[cmd.index("--illumination-channel") + 1] == "White LED"
    assert cmd[cmd.index("--trigger-channel") + 1] == "Cam Trigger"
    assert cmd[cmd.index("--s3-mount") + 1] == "/mnt/s3ab" and cmd[cmd.index("--profile") + 1] == "443screen2-2_v1"
    assert cmd[-2:] == ["--set", "spike_snr_threshold=5.0"]
    config = rd.load_config(CONFIG)
    inv = rd.inventory_outputs_command(config, "/s/run.csv", "/s/master.csv")
    assert inv[inv.index("--mount-prefix") + 1] == "/home/jovyan/spatial-technology-platform/"
    assert inv[inv.index("--out-root") + 1] == config["out_root"]
    assert rd.master_inventory_path(config, ["20261203", "/x/20261205/"]).endswith(
        "inventory_443screen2-2_20261203_20261205.csv")


def test_run_features_order_and_failure(tmp_path, monkeypatch):
    config = rd.load_config(CONFIG)
    calls, uploads = [], []
    rc_of = {}

    def run_script(cmd):
        name = os.path.basename(cmd[0])
        key = (name, cmd[cmd.index("--plate") + 1]) if name == "featurize_plate.py" else (name,)
        calls.append(key)
        return rc_of.get(key, 0)
    monkeypatch.setattr(rd, "run_script", run_script)
    monkeypatch.setattr(rd, "upload", lambda path, dest: uploads.append(dest) or 0)
    assert rd.run_features(config, [1, 2], "/s/run.csv", "/s/master.csv", []) == 0
    assert calls == [("inventory_outputs.py",), ("featurize_plate.py", "1"), ("featurize_plate.py", "2"),
                     ("inventory_outputs.py",)]
    assert uploads == [config["out_root"] + "/inventory/master.csv"]
    calls.clear()
    rc_of[("featurize_plate.py", "1")] = 1                            # plate 2 still runs; the run fails
    assert rd.run_features(config, [1, 2], "/s/run.csv", "/s/master.csv", []) == 1
    assert ("featurize_plate.py", "2") in calls
    calls.clear()
    rc_of[("inventory_outputs.py",)] = 1                              # extraction incomplete: nothing starts
    assert rd.run_features(config, [1, 2], "/s/run.csv", "/s/master.csv", []) == 1
    assert calls == [("inventory_outputs.py",)]
    assert rd.run_features(dict(config, variant="denoised-cellmincer"), [1], "/s/r.csv", "/s/m.csv", []) == 2


def test_stage_selection(tmp_path, monkeypatch):
    root = str(tmp_path)
    _date_inventory(root, "20261203", _entries())
    config_path = str(tmp_path / "config.json")
    with open(config_path, "w") as f:
        json.dump(_config(root, src_root=None), f)
    seen = []
    monkeypatch.setattr(rd.shutil, "which", lambda name: "/usr/bin/aws")
    monkeypatch.setattr(rd, "ensure_mount", lambda config: True)
    monkeypatch.setattr(rd, "total_ram_gb", lambda: 261.0)
    monkeypatch.setattr(rd.run_plate, "main", lambda args: seen.append("extract") or 0)
    monkeypatch.setattr(rd, "run_features", lambda *a: seen.append("features") or 0)
    assert rd.main([config_path, "20261203"]) == 0 and seen == ["extract", "features"]
    seen.clear()
    assert rd.main([config_path, "20261203", "--stage", "extract"]) == 0 and seen == ["extract"]
    seen.clear()
    assert rd.main([config_path, "20261203", "--stage", "features"]) == 0 and seen == ["features"]
