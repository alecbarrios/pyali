"""Tests for ``inventory/make_inventory.py``.

Run: ``/home/jovyan/.venvs/pyali/bin/python -m pytest inventory/ -q``

The ``.fig`` reader needs a real MATLAB figure; point ``PYALI_POSITIONS_FIG`` at one
(``<date>/<plate>_<well>_positions.fig``) to run that test, otherwise it is skipped.
"""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_inventory as mi                                               # noqa: E402


def _video(date_dir, folder, n_bytes=8):
    os.makedirs(os.path.join(date_dir, folder))
    with open(os.path.join(date_dir, folder, "frames1.bin"), "wb") as f:
        f.write(b"\0" * n_bytes)


def test_parse_folder_name_burst_and_test():
    r = mi.parse_folder_name("144301_P02_A3_443_DIV36_443screen2-2__burst12")
    assert (r["timestamp"], r["plate"], r["well"], r["condition"], r["days_in_vitro"], r["batch"],
            r["fov_id"], r["burst"], r["note"]) == \
        ("144301", "P02", "A3", "443", 36, "443screen2-2", "burst12", 12, "")
    r = mi.parse_folder_name("165503_P01_C1_443-30k_DIV34_443screen2-2_test")
    assert (r["condition"], r["fov_id"], r["burst"], r["note"]) == ("443-30k", "test", "", "")


def test_parse_folder_name_off_convention_keeps_what_it_can():
    r = mi.parse_folder_name("102442test")
    assert (r["timestamp"], r["fov_id"], r["plate"], r["well"]) == ("102442", "test", "", "")
    assert r["note"] == "folder name does not follow the convention"


def test_inventory_date_writes_one_csv_in_the_date_folder(tmp_path):
    date_dir = str(tmp_path / "20261205")
    _video(date_dir, "144301_P02_A3_443_DIV36_443screen2-2__burst1")
    _video(date_dir, "144324_P02_A3_443_DIV36_443screen2-2__burst2", n_bytes=4)      # aborted
    _video(date_dir, "144400_P02_A3_443_DIV36_443screen2-2__burst2")                 # acquired again
    _video(date_dir, "135547_P02_A3_443_DIV36_443screen2-2_test")
    os.makedirs(os.path.join(date_dir, "Snaps"))                                      # no movie: skipped

    mi.inventory_date(date_dir, corrections=[])
    with open(os.path.join(date_dir, "inventory.csv"), newline="") as f:
        rows = list(csv.DictReader(f))

    assert list(rows[0]) == mi.COLUMNS
    assert [r["fov_id"] for r in rows] == ["test", "burst1", "burst2", "burst2"]      # time order
    assert all(r["date"] == "20261205" and os.path.isabs(r["frames1_bin"]) for r in rows)
    assert rows[1]["frames1_bin"] == os.path.join(
        date_dir, "144301_P02_A3_443_DIV36_443screen2-2__burst1", "frames1.bin")
    assert rows[1]["note"] == "" and rows[1]["nominal_x"] == ""                      # no .fig here
    assert all(r["include"] == "True" for r in rows)
    assert "size differs" in rows[2]["note"]
    assert "same plate/well/burst as 144324" in rows[3]["note"]


def test_corrections_replace_values_exclude_and_are_noted(tmp_path):
    date_dir = str(tmp_path / "20261203")
    _video(date_dir, "102442test")
    _video(date_dir, "162348_P01_C3_443-30k_DIV34_443screen2-2_test")
    _video(date_dir, "173040_P01_C2_443-30k_DIV34_443screen2-2__burst1")
    fix = lambda folder, column, value, reason: dict(date="20261203", folder=folder, column=column,
                                                     value=value, reason=reason)
    rows = mi.build_inventory(date_dir, corrections=[
        fix("102442test", "plate", "P01", "stage position"),
        fix("102442test", "well", "A1", "stage position"),
        fix("102442test", "days_in_vitro", "34", "stage position"),
        fix("162348_P01_C3_443-30k_DIV34_443screen2-2_test", "condition", "443", "typo"),
        fix("173040_P01_C2_443-30k_DIV34_443screen2-2__burst1", "include", "False", "aborted"),
        fix("999999_not_there", "well", "A1", "x"),
        dict(date="20261299", folder="other_date", column="well", value="A1", reason="x")])
    a, b, c = rows
    assert (a["plate"], a["well"], a["days_in_vitro"], a["include"]) == ("P01", "A1", 34, True)
    assert a["note"] == ("folder name does not follow the convention; "
                         "plate, well, days_in_vitro corrected: stage position")
    assert (b["condition"], b["note"], b["include"]) == ("443", "condition corrected: typo", True)
    assert (c["include"], c["note"], c["condition"]) == (False, "excluded: aborted", "443-30k")
    assert mi.build_inventory(date_dir, corrections=[])[1]["condition"] == "443-30k"


def test_committed_corrections_file_is_valid():
    corrections = mi.read_corrections()
    assert corrections and all(c["reason"] and c["date"] and c["folder"] for c in corrections)
    assert mi.read_corrections(os.path.join(os.path.dirname(mi.CORRECTIONS), "no_such_file.csv")) == []


def test_read_fig_positions_real_figure():
    fig = os.environ.get("PYALI_POSITIONS_FIG")
    if not fig or not os.path.isfile(fig):
        pytest.skip("set PYALI_POSITIONS_FIG to a <plate>_<well>_positions.fig")
    from fig_positions import read_fig_objects, read_fig_positions
    xy = read_fig_positions(fig)
    n_boxes = sum(cls == "Rectangle" for cls, _ in read_fig_objects(fig))
    assert len(xy) == n_boxes > 0 and len(set(xy)) == len(xy)
