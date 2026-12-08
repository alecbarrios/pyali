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
def test_profile_443screen2_2_is_443screen2_at_1024():
    a, b = dataclasses.asdict(Params.profile_443screen2_2()), dataclasses.asdict(Params.profile_443screen2())
    assert (a.pop("nrow"), a.pop("ncol")) == (1024, 1024) and (b.pop("nrow"), b.pop("ncol")) == (800, 800)
    assert a == b
    assert Params.profile_443screen2_2(ws_percentile=95.0).ws_percentile == 95.0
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
    config["params"].update(ws_percentile=95.0, whiten_traces=True, max_region_bbox_frac=None)
    assert rd.param_overrides(config) == ["ws_percentile=95.0", "max_region_bbox_frac=none", "whiten_traces=true"]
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
    cmd = rd.plate_command(config, 2, "/s/run.csv", ["ws_percentile=95.0"])
    assert cmd[cmd.index("--plate") + 1] == "2" and cmd[cmd.index("--variant") + 1] == "raw"
    assert cmd[cmd.index("--profile") + 1] == "443screen2-2"
    assert cmd[cmd.index("--experiment-id") + 1] == "443screen2-2"
    assert cmd[cmd.index("--src-root") + 1] == "/mnt/s3ab/AB"
    assert cmd[cmd.index("--"):] == ["--", "--set", "ws_percentile=95.0", "--figures"]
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
    assert rd.main([config_path, "20261203"]) == 1
    assert len(calls) == 1 and calls[0][calls[0].index("--plate") + 1] == "1"
    with open(os.path.join(root, "scratch", "run_inventory_443screen2-2.csv"), newline="") as f:
        assert len(list(csv.DictReader(f))) == 6
