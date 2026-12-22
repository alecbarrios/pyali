"""scripts/run_features.py: arguments, preflight, acceptance reuse and the inventory replacement."""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import run_features as rf
import releases
from pyali.features import run_config
from pyali.output_layout import PlateOutputs

CONFIG = os.path.join(REPO, "configs", "443screen2_features.json")
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _config(tmp_path):
    with open(CONFIG) as f:
        data = json.load(f)
    data["scratch"] = str(tmp_path / "scratch")
    data["min_free_scratch_gb"] = 1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    return run_config.load(str(path))


def _inventory(tmp_path, plates=(1, 2, 3, 4, 5), mat="s3://b/raw/output_data.mat", short_plates=()):
    path = tmp_path / "inventory.csv"
    lines = ["plate,well,fov,burst,fov_name,pyali_status,raw_output_data_mat,out_s3_dir,fov_id,n_frames_analyzed"]
    lines += [f"{p},C3,1,1,field{p},done,{mat},s3://b/out/{p}/,id{p},8389" for p in plates]
    lines += [f"{p},C3,2,2,short{p},done,{mat},s3://b/out/{p}/,short_id{p},7849" for p in short_plates]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_featurize_arguments_carry_values_not_paths(tmp_path):
    config = _config(tmp_path)
    args = rf.featurize_arguments(config.features, config.out_root, config.variant, 4, "/s/inv.csv", "/s/work",
                                  config.mount.path, wells=("C3",))
    pairs = dict(zip(args[::2], args[1::2]))
    assert pairs["--out-root"] == config.out_root and pairs["--plate"] == "4" and pairs["--variant"] == "raw"
    assert pairs["--profile"] == "443screen2_v1" and pairs["--jobs"] == "58" and pairs["--wells"] == "C3"
    assert pairs["--stimulus-channel"] == "Red LED 615" and "--illumination-channel" not in args
    assert pairs["--frames-per-recording"] == "8389"
    assert "--out" not in args and "--set" not in args


def test_preflight_refuses_missing_inputs_and_a_missing_mount(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr(rf.featurize_plate, "well_is_complete", lambda features, well: True)
    monkeypatch.setattr(rf.os.path, "ismount", lambda path: True)
    monkeypatch.setattr(rf.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(rf.os, "cpu_count", lambda: 64)
    checks = rf.preflight(config, _inventory(tmp_path), mount_expected=True)
    assert all(passed for _, passed, _ in checks)

    def failed(checks):
        return [name for name, passed, _ in checks if not passed]
    assert failed(rf.preflight(config, _inventory(tmp_path, plates=(1, 2, 3, 5)), True)) == ["plate 4 inputs"]
    assert failed(rf.preflight(config, _inventory(tmp_path, mat=""), True)) == \
        [f"plate {p} inputs" for p in (1, 2, 4, 5)]
    with_short = rf.preflight(config, _inventory(tmp_path, short_plates=(2,)), True)
    assert failed(with_short) == []
    assert [detail for name, _, detail in with_short if name == "plate 2 inputs"] == \
        ["1 fields of 8389 frames, 0 without output_data.mat; 1 left out for their frame count"]
    assert rf.plate_state(config, _inventory(tmp_path, short_plates=(2,)), 2) == (["C3"], 1, 1, ["C3"])
    monkeypatch.setattr(rf.os.path, "ismount", lambda path: False)
    assert failed(rf.preflight(config, _inventory(tmp_path), mount_expected=True)) == ["bucket mount"]
    assert failed(rf.preflight(config, _inventory(tmp_path), mount_expected=False)) == []


def test_acceptance_that_passed_for_this_commit_and_config_is_not_repeated(tmp_path, monkeypatch):
    config = _config(tmp_path)
    record = PlateOutputs(config.out_root, 3, "raw").features("443screen2_v1").acceptance_record("C3", COMMIT)
    monkeypatch.setattr(rf, "run_logged", lambda cmd, log_path: 1 / 0)
    monkeypatch.setattr(rf, "s3_read_json", lambda uri: dict(passed=True, config_sha256=config.sha256()) if uri == record else None)
    assert rf.run_acceptance(config, COMMIT, _inventory(tmp_path)) is True


def test_acceptance_compares_the_recomputed_well_and_uploads_its_record(tmp_path, monkeypatch):
    config = _config(tmp_path)
    uploads, equal = {}, [True]
    published_metadata = tmp_path / "published_metadata.json"
    published_metadata.write_text(json.dumps(dict(pyali_features_git="498e237")))
    monkeypatch.setattr(rf, "s3_read_json", lambda uri: None)
    monkeypatch.setattr(rf, "run_logged", lambda cmd, log_path: os.makedirs(os.path.dirname(log_path), exist_ok=True) or 0)
    monkeypatch.setattr(rf.acceptance_comparison, "compare_wells",
                        lambda recomputed, published: [dict(file="features.parquet", equal=equal[0], detail="x")])
    monkeypatch.setattr(rf.output_layout, "through_mount",
                        lambda path, mount: str(published_metadata) if path.endswith(".json") else path)

    def s3_copy(source, destination):
        with open(source) as f:
            uploads[destination] = json.load(f)
        return True
    monkeypatch.setattr(rf, "s3_copy", s3_copy)
    assert rf.run_acceptance(config, COMMIT, _inventory(tmp_path)) is True
    (uri, record), = uploads.items()
    assert uri.endswith("/plate_3/raw/TraceAnalysis_443screen2_v1/_runs/acceptance_plate_3_C3_0123456789ab.json")
    assert record["passed"] and record["commit"] == COMMIT and record["published_commit"] == "498e237"
    assert record["config_sha256"] == config.sha256()
    equal[0] = False
    assert rf.run_acceptance(config, COMMIT, _inventory(tmp_path)) is False


def test_inventory_is_replaced_only_when_changed_and_unchanged_on_s3(tmp_path, monkeypatch):
    config = _config(tmp_path)
    state = dict(s3="old", recomputed="new", etag=1, conditional_fails=0, check_status=0, copies=[])

    def s3_copy(source, destination):
        if source == config.inventory():
            with open(destination, "w") as f:
                f.write(state["s3"])
        else:
            state["copies"].append(destination)
        return True

    def run_logged(cmd, log_path):
        with open(cmd[cmd.index("--out") + 1], "w") as f:
            f.write(state["recomputed"])
        return state["check_status"]

    def replace(local_path, uri, etag):
        if state["conditional_fails"]:
            state["conditional_fails"] -= 1
            return False
        with open(local_path) as f:
            state["s3"] = f.read()
        return True
    monkeypatch.setattr(rf, "s3_copy", s3_copy)
    monkeypatch.setattr(rf, "run_logged", run_logged)
    monkeypatch.setattr(rf, "s3_etag", lambda uri: str(state["etag"]))
    monkeypatch.setattr(rf, "s3_replace_if_unchanged", replace)
    assert rf.publish_inventory(config) is True and state["s3"] == "new"
    (backup,) = state["copies"]
    assert "/inventory/_backup/inventory_443screen2_" in backup
    assert rf.publish_inventory(config) is True and len(state["copies"]) == 1
    state.update(recomputed="newer", conditional_fails=1)
    assert rf.publish_inventory(config) is True and state["s3"] == "newer"
    state.update(recomputed="newest", conditional_fails=2)
    assert rf.publish_inventory(config) is False and state["s3"] == "newer"
    state.update(check_status=1, conditional_fails=0)
    assert rf.publish_inventory(config) is False and state["s3"] == "newer"


def test_report_is_built_from_the_published_records_and_uploaded(tmp_path, monkeypatch):
    config = _config(tmp_path)
    uploads = {}
    inventory = tmp_path / "master.csv"
    column = "features_443screen2_v1_status"
    inventory.write_text(f"plate,well,fov_name,pyali_status,suspect_defocus,pyali_git,{column}\n"
                         "3,C3,a,done,False,89212e0,done\n4,A1,b,done,False,89212e0,not run\n"
                         "0,,stray,not run (excluded),,,not run\n")

    def s3_copy(source, destination):
        if source == config.inventory():
            with open(destination, "w") as f:
                f.write(inventory.read_text())
        else:
            with open(source) as f:
                uploads[destination] = f.read()
        return True

    def records(config, plates, mirror_root):
        assert plates == ["3", "4"]
        metadata = dict(n_cells=10, n_spikes=50, n_qc_pass=9, n_distinct_stimulus_protocols=1, pyali_features_git=COMMIT,
                        fields=[])
        return {("3", "C3"): metadata}, {}, []
    monkeypatch.setattr(rf, "s3_copy", s3_copy)
    monkeypatch.setattr(rf, "read_published_feature_records", records)
    assert rf.publish_report(config, releases.Release("release-v7", COMMIT)) is True
    report = uploads[config.out_root + "/reports/features_443screen2_v1.md"]
    table = uploads[config.out_root + "/reports/features_443screen2_v1.csv"]
    assert "**1 of 2 wells are featurized**" in report and table.splitlines()[1].startswith("3,C3,featurized,1,1,0,0,0,10,50,9,0.9000")
    monkeypatch.setattr(rf, "s3_copy", lambda source, destination: False)
    assert rf.publish_report(config, releases.Release("release-v7", COMMIT)) is False


def test_published_records_are_read_by_their_kind(tmp_path, monkeypatch):
    config = _config(tmp_path)
    mirror = str(tmp_path / "mirror")
    features = PlateOutputs(mirror, 3, "raw").features("443screen2_v1")
    files = {features.well_file("C3", "analysis_metadata.json"): dict(n_cells=1),
             features.run_record(): dict(n_fields=84), features.run_record(["C3"]): dict(n_fields=1),
             features.acceptance_record("C3", COMMIT): dict(passed=True),
             features.fields_record(): None}
    for path, content in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(json.dumps(content) if content is not None else "well,fov\n")

    class Listing:
        returncode, stdout = 0, "PRE Well_C3/"
    monkeypatch.setattr(rf.subprocess, "run", lambda *a, **k: Listing())
    monkeypatch.setattr(rf.featurize_plate, "sh", lambda cmd: "")
    metadata, runs, acceptance = rf.read_published_feature_records(config, ["3"], mirror)
    assert metadata == {("3", "C3"): dict(n_cells=1)} and runs == {"3": dict(n_fields=84)}
    assert acceptance == [dict(passed=True)]


def test_only_an_unchanged_release_copy_with_its_own_config_passes_the_release_checks(tmp_path):
    def failed(checks):
        return [name for name, passed, _ in checks if not passed]
    released = releases.Release("release-v7", COMMIT)
    assert failed(rf.release_checks(CONFIG, COMMIT, released)) == []
    code, config_check = "code is an unchanged release copy", "config is part of the code"
    assert failed(rf.release_checks(CONFIG, COMMIT, None)) == [code]
    assert failed(rf.release_checks(CONFIG, COMMIT + "-dirty", released)) == [code]
    assert failed(rf.release_checks(CONFIG, "f" * 40, released)) == [code]
    assert failed(rf.release_checks(CONFIG, "", None)) == [code]
    outside = tmp_path / "443screen2_features.json"
    outside.write_text("{}")
    assert failed(rf.release_checks(str(outside), COMMIT, released)) == [config_check]
    (detail,) = [d for name, _, d in rf.release_checks(CONFIG, COMMIT, None) if name == code]
    assert "start with: python3 scripts/run_release.py features <config>" in detail
