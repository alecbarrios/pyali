#!/usr/bin/env python3
"""Featurize the extracted plates of one experiment, driven by one config file.

    python3 scripts/run_release.py features configs/443screen2_features.json --plan    # check and print; change nothing
    python3 scripts/run_release.py features configs/443screen2_features.json           # run

It is started by ``scripts/run_release.py``, from a copy of the newest release, with a config of
that release. The run does these steps in order and stops at the first that fails:

1. preflight: the code is an unchanged release copy, the config is part of it, the machine and
   the inputs are ready;
2. acceptance: the config's published well is recomputed and must equal the published files;
3. plates: ``scripts/featurize_plate.py`` for each plate of the config; its log is uploaded
   beside its records;
4. inventory: ``scripts/inventory_outputs.py`` recomputes and checks the master inventory, which
   then replaces the one on S3 (a copy of the previous one is kept);
5. report: the report of the profile's feature runs is rebuilt from the inventory, the wells'
   metadata and the run records on S3 (:mod:`pyali.features.run_report`).

Running the same command again resumes: a passed acceptance, complete wells and an up-to-date
inventory are not redone.

Returns:
    Exit status 0 when every step passed, 2 for a failed preflight, 3 for a failed acceptance,
    1 for a failed plate, inventory or report.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import featurize_plate
import releases
from pyali import output_layout
from pyali.features import acceptance as acceptance_comparison
from pyali.features import run_config, run_report
from pyali.output_layout import FEATURE_COMPLETE_MARKER, FEATURE_METADATA, PlateOutputs

EXIT_OK, EXIT_FAILED, EXIT_PREFLIGHT, EXIT_ACCEPTANCE = 0, 1, 2, 3
INVENTORY_PUBLISH_ATTEMPTS = 2


def log(message):
    print(f"[run_features {featurize_plate.utc_now()}] {message}", flush=True)


def ensure_mount(mount, run=subprocess.run):
    """Mounts ``mount.bucket`` read-only at ``mount.path`` unless it is mounted.

    Returns:
        True when the bucket is mounted afterwards.
    """
    if os.path.ismount(mount.path):
        return True
    run(["sudo", "-n", "mkdir", "-p", mount.path])
    run(["sudo", "-n", "mount-s3", "--read-only", "--allow-other", mount.bucket, mount.path])
    return os.path.ismount(mount.path)


def featurize_arguments(features, out_root, variant, plate, inventory_csv, work, mount_path, wells=()):
    """The ``featurize_plate.py`` arguments for one plate."""
    args = ["--inventory", inventory_csv, "--out-root", out_root, "--variant", variant, "--plate", str(plate),
            "--profile", features.profile, "--work", work, "--jobs", str(features.jobs),
            "--baseline", features.baseline, "--stimulus-channel", features.stimulus_channel,
            "--trigger-channel", features.trigger_channel,
            "--frames-per-recording", str(features.frames_per_recording), "--s3-mount", mount_path]
    if features.illumination_channel:
        args += ["--illumination-channel", features.illumination_channel]
    if wells:
        args += ["--wells", ",".join(wells)]
    return args


def run_logged(cmd, log_path):
    """Runs ``cmd`` with this interpreter, copying its output to the terminal and to ``log_path``.

    Returns:
        The command's exit status.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print("$ " + " ".join(cmd), flush=True)
    with open(log_path, "a") as log_file:
        log_file.write(f"$ {' '.join(cmd)}\n")
        process = subprocess.Popen([sys.executable] + cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True)
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
        return process.wait()


def s3_copy(source, destination):
    return subprocess.run(["aws", "s3", "cp", source, destination, "--only-show-errors"]).returncode == 0


def s3_read_json(uri):
    """The JSON object at ``uri``, or ``None`` when it does not exist."""
    r = subprocess.run(["aws", "s3", "cp", uri, "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def s3_etag(uri):
    bucket, key = output_layout.split_s3_uri(uri)
    return featurize_plate.sh(["aws", "s3api", "head-object", "--bucket", bucket, "--key", key,
                               "--query", "ETag", "--output", "text"]).strip()


def s3_replace_if_unchanged(local_path, uri, etag):
    """Uploads ``local_path`` to ``uri`` only when the object there still has ``etag``.

    Returns:
        True when the object was replaced.
    """
    bucket, key = output_layout.split_s3_uri(uri)
    r = subprocess.run(["aws", "s3api", "put-object", "--bucket", bucket, "--key", key, "--body", local_path,
                        "--if-match", etag, "--content-type", "text/csv"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    return r.returncode == 0


def run_scratch(config):
    return os.path.join(config.scratch, f"{config.experiment_id}_features")


def inventory_rows(inventory_csv, plate, well=None):
    wells = [well] if well else None
    return featurize_plate.plate_rows(inventory_csv, plate, wells)


def plate_state(config, inventory_csv, plate):
    """``(wells, n_fields, n_left_out, complete_wells)`` of a plate: what the inventory lists and what is published.

    ``n_fields`` counts the fields that are featurized; ``n_left_out`` the extracted fields that
    are not, for their frame count.
    """
    rows, left_out = featurize_plate.split_by_frame_count(inventory_rows(inventory_csv, plate),
                                                          config.features.frames_per_recording)
    wells = sorted({r["well"] for r in rows})
    features = PlateOutputs(config.out_root, plate, config.variant).features(config.features.profile)
    complete = [w for w in wells if featurize_plate.well_is_complete(features, w)]
    return wells, len(rows), len(left_out), complete


def release_checks(config_path, commit, released):
    """Checks that the code is an unchanged copy of a release and that the config belongs to it.

    Args:
        config_path: path of the config file the run was given.
        commit: the repository's commit (:func:`featurize_plate.git_commit`).
        released: the release the repository is a copy of (:func:`releases.read_copy_record`), or ``None``.

    Returns:
        ``[(check, passed, detail)]``.
    """
    is_release = released is not None and released.commit == commit
    config_file = os.path.realpath(config_path)
    return [("code is an unchanged release copy", is_release,
             f"{released.tag} = {commit}" if is_release else
             f"commit {commit or 'unknown'}, copy of {released.tag + ' = ' + released.commit if released else 'no release'}; "
             f"start with: python3 scripts/run_release.py features <config>"),
            ("config is part of the code", config_file.startswith(os.path.realpath(_REPO) + os.sep), config_file)]


def preflight(config, inventory_csv, mount_expected):
    """Checks the machine and the inputs.

    Args:
        mount_expected: True when the bucket must already be mounted; False when it is enough
            that the run can mount it.

    Returns:
        ``[(check, passed, detail)]``.
    """
    mounted = os.path.ismount(config.mount.path)
    checks = [("aws command", shutil.which("aws") is not None, shutil.which("aws") or "not on PATH"),
              ("bucket mount", mounted or (not mount_expected and shutil.which("mount-s3") is not None),
               config.mount.path + ("" if mounted else " (not mounted; the run mounts it)")),
              ("cpus", (os.cpu_count() or 0) >= config.features.jobs,
               f"{os.cpu_count()} for {config.features.jobs} fields at a time")]
    os.makedirs(config.scratch, exist_ok=True)
    free_gb = shutil.disk_usage(config.scratch).free / 1e9
    checks.append(("free scratch", free_gb >= config.min_free_scratch_gb,
                   f"{free_gb:.0f} GB free in {config.scratch}, {config.min_free_scratch_gb} GB needed"))
    for plate in config.plates:
        rows, left_out = featurize_plate.split_by_frame_count(inventory_rows(inventory_csv, plate),
                                                              config.features.frames_per_recording)
        without_stimulus = sum(not r["raw_output_data_mat"] for r in rows)
        checks.append((f"plate {plate} inputs", bool(rows) and without_stimulus == 0,
                       f"{len(rows)} fields of {config.features.frames_per_recording} frames, {without_stimulus} "
                       f"without output_data.mat; {len(left_out)} left out for their frame count"))
    accepted = config.acceptance
    published = PlateOutputs(config.out_root, accepted.plate, config.variant).features(config.features.profile)
    checks.append((f"published acceptance well plate {accepted.plate} {accepted.well}",
                   bool(inventory_rows(inventory_csv, accepted.plate, accepted.well))
                   and featurize_plate.well_is_complete(published, accepted.well),
                   published.well_file(accepted.well, FEATURE_COMPLETE_MARKER)))
    return checks


def print_checks(checks):
    for name, passed, detail in checks:
        print(f"  {'ok    ' if passed else 'FAILED'} {name}: {detail}", flush=True)
    return all(passed for _, passed, _ in checks)


def run_acceptance(config, commit, inventory_csv):
    """Recomputes the acceptance well and compares it with the published one.

    Returns:
        True when every compared file is equal. The record is uploaded either way.
    """
    accepted = config.acceptance
    published = PlateOutputs(config.out_root, accepted.plate, config.variant).features(config.features.profile)
    record_uri = published.acceptance_record(accepted.well, commit)
    earlier = s3_read_json(record_uri)
    if earlier and earlier["passed"] and earlier["config_sha256"] == config.sha256():
        log(f"acceptance: passed earlier for this commit and config ({record_uri})")
        return True
    scratch = os.path.join(run_scratch(config), "acceptance", commit[:12])
    local_root = os.path.join(scratch, "root")
    recomputed = PlateOutputs(local_root, accepted.plate, config.variant).features(config.features.profile)
    arguments = featurize_arguments(config.features, local_root, config.variant, accepted.plate, inventory_csv,
                                    os.path.join(scratch, "work"), config.mount.path, wells=(accepted.well,))
    status = run_logged([os.path.join(_HERE, "featurize_plate.py")] + arguments + ["--force"],
                        os.path.join(scratch, "featurize.log"))
    files = [] if status != 0 else acceptance_comparison.compare_wells(
        recomputed.well_directory(accepted.well),
        output_layout.through_mount(published.well_directory(accepted.well), config.mount.path))
    passed = status == 0 and all(f["equal"] for f in files)
    with open(output_layout.through_mount(published.well_file(accepted.well, output_layout.FEATURE_METADATA),
                                          config.mount.path)) as f:
        published_commit = json.load(f).get("pyali_features_git", "")
    record = dict(plate=accepted.plate, well=accepted.well, profile=config.features.profile, passed=passed,
                  commit=commit, published_commit=published_commit, config_sha256=config.sha256(),
                  featurize_exit_status=status, files=files, compared_utc=featurize_plate.utc_now())
    record_path = os.path.join(scratch, "acceptance.json")
    with open(record_path, "w") as f:
        json.dump(record, f, indent=1)
    if not s3_copy(record_path, record_uri):
        log(f"acceptance: could not upload {record_uri}")
        return False
    for row in files:
        log(f"acceptance: {row['file']}: {'equal' if row['equal'] else 'DIFFERENT ' + row['detail']}")
    log(f"acceptance: {'passed' if passed else 'FAILED'} -> {record_uri}")
    if passed:
        shutil.rmtree(scratch)
    return passed


def featurize_and_upload_log(config, plate, inventory_csv):
    """Featurizes one plate and uploads its log.

    Returns:
        True when every well of the plate is written.
    """
    work = os.path.join(run_scratch(config), "featurize", str(plate))
    log_path = os.path.join(run_scratch(config), "logs", f"{plate}.log")
    arguments = featurize_arguments(config.features, config.out_root, config.variant, plate, inventory_csv, work,
                                    config.mount.path)
    status = run_logged([os.path.join(_HERE, "featurize_plate.py")] + arguments, log_path)
    features = PlateOutputs(config.out_root, plate, config.variant).features(config.features.profile)
    uploaded = s3_copy(log_path, features.log())
    if status == 0 and uploaded:
        shutil.rmtree(work, ignore_errors=True)
    return status == 0 and uploaded


def publish_inventory(config):
    """Recomputes the master inventory and replaces the one on S3 if it has not changed meanwhile.

    Returns:
        True when the inventory on S3 passed every check and holds the recomputed columns.
    """
    work = os.path.join(run_scratch(config), "inventory")
    current, recomputed = os.path.join(work, "current.csv"), os.path.join(work, "recomputed.csv")
    for attempt in range(1, INVENTORY_PUBLISH_ATTEMPTS + 1):
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        etag = s3_etag(config.inventory())
        if not s3_copy(config.inventory(), current):
            return False
        status = run_logged([os.path.join(_HERE, "inventory_outputs.py"), "--inventory", current,
                             "--out-root", config.out_root, "--out", recomputed,
                             "--mount-prefix", config.inventory_src_prefix, "--work", os.path.join(work, "records")],
                            os.path.join(run_scratch(config), "logs", "inventory.log"))
        if status != 0:
            log("inventory: a check failed; the inventory on S3 is unchanged")
            return False
        with open(current, "rb") as a, open(recomputed, "rb") as b:
            if a.read() == b.read():
                log("inventory: already up to date")
                return True
        backup = output_layout.inventory_backup_path(
            config.out_root, output_layout.inventory_file(config.experiment_id),
            time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
        if not s3_copy(current, backup):
            return False
        if s3_replace_if_unchanged(recomputed, config.inventory(), etag):
            log(f"inventory: {config.inventory()} replaced; previous copy at {backup}")
            return True
        log(f"inventory: {config.inventory()} changed while it was recomputed (attempt {attempt}); "
            f"its copy {backup} is kept")
    return False


def read_published_feature_records(config, plates, mirror_root):
    """Downloads and reads the feature records of ``plates`` for the config's profile.

    Returns:
        ``(well_metadata, plate_runs, acceptance_records)``: ``{(plate, well): metadata}``,
        ``{plate: whole-plate run record}`` and the list of acceptance records.
    """
    profile = config.features.profile
    for plate in plates:
        published = PlateOutputs(config.out_root, plate, config.variant).features(profile)
        listing = subprocess.run(["aws", "s3", "ls", published.directory() + "/"], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, universal_newlines=True)
        if listing.returncode != 0 or not listing.stdout.strip():
            continue
        metadata_files = output_layout.relative_key(published.directory(), published.well_file("*", FEATURE_METADATA))
        record_files = output_layout.relative_key(published.directory(), published.records_directory()) + "/*"
        featurize_plate.sh(["aws", "s3", "cp", published.directory() + "/",
                            PlateOutputs(mirror_root, plate, config.variant).features(profile).directory(),
                            "--recursive", "--only-show-errors", "--exclude", "*", "--include", metadata_files,
                            "--include", record_files])
    well_metadata, plate_runs, acceptance_records = {}, {}, []
    for folder, _, names in os.walk(mirror_root):
        for name in sorted(names):
            path = os.path.join(folder, name)
            parsed = output_layout.parse_output_key(output_layout.relative_key(mirror_root, path))
            if parsed is None or not path.endswith(".json"):
                continue
            with open(path) as f:
                record = json.load(f)
            if parsed.kind == "feature_file" and parsed.file == FEATURE_METADATA:
                well_metadata[(parsed.plate, parsed.well)] = record
            elif parsed.kind == "feature_run_record" and not parsed.wells:
                plate_runs[parsed.plate] = record
            elif parsed.kind == "feature_acceptance_record":
                acceptance_records.append(record)
    return well_metadata, plate_runs, acceptance_records


def publish_report(config, released):
    """Rebuilds the profile's report from what is published and uploads it.

    Args:
        released: the release that builds the report.

    Returns:
        True when the report and its per-well table are on S3.
    """
    work = os.path.join(run_scratch(config), "report")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    inventory_csv = os.path.join(work, "inventory.csv")
    if not s3_copy(config.inventory(), inventory_csv):
        return False
    with open(inventory_csv, newline="") as f:
        inventory_rows = list(csv.DictReader(f))
    plates = sorted({r["plate"] for r in inventory_rows if r["pyali_status"] == "done"}, key=int)
    well_metadata, plate_runs, acceptance_records = read_published_feature_records(
        config, plates, os.path.join(work, "records"))
    profile = config.features.profile
    wells = run_report.well_reports(inventory_rows, well_metadata, profile)
    report_path, table_path = os.path.join(work, "report.md"), os.path.join(work, "wells.csv")
    with open(report_path, "w") as f:
        f.write(run_report.render_report(config.experiment_id, config.out_root, config.variant, profile,
                                         config.sha256(), released.tag, released.commit, wells, plate_runs,
                                         acceptance_records))
    with open(table_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=run_report.WELL_TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(run_report.well_table_rows(wells))
    report_uri = output_layout.features_report_path(config.out_root, profile)
    uploaded = s3_copy(report_path, report_uri) and s3_copy(
        table_path, output_layout.features_report_wells_path(config.out_root, profile))
    log(f"report: {sum(w.complete() for w in wells)} of {len(wells)} wells featurized -> {report_uri}"
        if uploaded else f"report: could not upload {report_uri}")
    return uploaded


def print_plan(config, commit, released, inventory_csv):
    features = config.features
    print(f"experiment {config.experiment_id}; config sha256 {config.sha256()[:12]}; commit {commit}; "
          f"release {released.tag if released else 'none'}")
    print(f"inventory {config.inventory()}")
    print(f"features: profile {features.profile}, {features.jobs} fields at a time, baseline {features.baseline}, "
          f"stimulus {features.stimulus_channel!r}, illumination {features.illumination_channel!r}, "
          f"trigger {features.trigger_channel!r}, {features.frames_per_recording} frames per recording")
    for plate in config.plates:
        wells, n_fields, n_left_out, complete = plate_state(config, inventory_csv, plate)
        target = PlateOutputs(config.out_root, plate, config.variant).features(features.profile)
        print(f"plate {plate}: {n_fields} fields in {len(wells)} wells, {n_left_out} fields left out, "
              f"{len(complete)} wells already complete -> {target.directory()}")
    accepted = config.acceptance
    published = PlateOutputs(config.out_root, accepted.plate, config.variant).features(features.profile)
    earlier = s3_read_json(published.acceptance_record(accepted.well, commit)) if commit else None
    state = "not run for this commit" if not earlier else ("passed" if earlier["passed"] else "FAILED")
    print(f"acceptance: plate {accepted.plate} well {accepted.well}: {state}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="JSON config, e.g. configs/443screen2_features.json")
    ap.add_argument("--plan", action="store_true", help="check and print what would run; change nothing")
    a = ap.parse_args(argv)
    try:
        config = run_config.load(a.config)
    except run_config.ConfigError as e:
        print(f"{a.config}: {e}")
        return EXIT_PREFLIGHT
    commit = featurize_plate.git_commit()
    released = releases.read_copy_record(_REPO)
    if not a.plan and not ensure_mount(config.mount):
        print(f"could not mount {config.mount.bucket} at {config.mount.path} (sudo mount-s3)")
        return EXIT_PREFLIGHT
    os.makedirs(run_scratch(config), exist_ok=True)
    inventory_csv = os.path.join(run_scratch(config), "inventory_in.csv")
    if not s3_copy(config.inventory(), inventory_csv):
        print(f"could not read {config.inventory()}")
        return EXIT_PREFLIGHT
    print_plan(config, commit, released, inventory_csv)
    ready = print_checks(release_checks(a.config, commit, released)
                         + preflight(config, inventory_csv, mount_expected=not a.plan))
    if a.plan:
        return EXIT_OK if ready else EXIT_PREFLIGHT
    if not ready:
        log("preflight failed: nothing started")
        return EXIT_PREFLIGHT
    if not run_acceptance(config, commit, inventory_csv):
        log("acceptance failed: no plate started")
        return EXIT_ACCEPTANCE
    failed_plates = [plate for plate in config.plates if not featurize_and_upload_log(config, plate, inventory_csv)]
    inventory_ok = publish_inventory(config)
    report_ok = inventory_ok and publish_report(config, released)
    for plate in config.plates:
        wells, n_fields, n_left_out, complete = plate_state(config, inventory_csv, plate)
        log(f"plate {plate}: {len(complete)} of {len(wells)} wells complete ({n_fields} fields, {n_left_out} left out)")
    if failed_plates:
        log(f"features failed on plate(s) {failed_plates}; run the same command again to resume")
    if not inventory_ok:
        log("the master inventory on S3 was not updated; the report was not rebuilt")
    elif not report_ok:
        log("the report on S3 was not rebuilt")
    return EXIT_FAILED if failed_plates or not report_ok else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
