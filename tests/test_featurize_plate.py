"""scripts/featurize_plate.py: inventory selection and path mapping."""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import featurize_plate as fp                                                # noqa: E402


def test_to_local_maps_the_bucket_to_its_mount():
    assert fp.to_local("s3://bucket/AB/x/y.mat", "/mnt/b") == "/mnt/b/AB/x/y.mat"
    assert fp.to_local("/already/local", "/mnt/b") == "/already/local"


def test_plate_rows_selects_done_rows_in_field_order(tmp_path):
    p = tmp_path / "inv.csv"
    rows = [dict(plate="3", well="C3", fov="10", burst="10", fov_name="b10", pyali_status="done"),
            dict(plate="3", well="C3", fov="2", burst="2", fov_name="b2", pyali_status="done"),
            dict(plate="3", well="A1", fov="1", burst="1", fov_name="a1", pyali_status="done"),
            dict(plate="3", well="A1", fov="0", burst="0", fov_name="manual", pyali_status="not run (excluded)"),
            dict(plate="4", well="C3", fov="1", burst="1", fov_name="p4", pyali_status="done")]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert [r["fov_name"] for r in fp.plate_rows(str(p), 3)] == ["a1", "b2", "b10"]
    assert [r["fov_name"] for r in fp.plate_rows(str(p), "3", wells=["C3"], bursts=[10])] == ["b10"]
    assert fp.plate_rows(str(p), 9) == []
