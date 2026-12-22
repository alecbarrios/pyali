#!/usr/bin/env python3
"""Per-cell electrophysiology features for one plate, from pyali outputs (``pyali.features``).

    python scripts/featurize_plate.py --inventory <inventory.csv | s3://...> --out-root <analysis_outputs> \\
        --plate 3 --profile 443screen2_v1 --frames-per-recording 8389 --work <scratch> \\
        [--wells C3] [--bursts 43,22] [--jobs 56]

Every inventory row of the plate with ``pyali_status == done`` and ``n_frames_analyzed`` equal to
``--frames-per-recording`` is featurized (:func:`pyali.features.pipeline.featurize_fov`). A done
row with another frame count is left out: it is named in its well's metadata
(``fields_left_out``), in the per-field table and in the run record. Fields run in parallel, each into its own folder
under ``--work``. A well whose fields all succeeded is assembled, written to the feature folder
of the plate (:class:`pyali.output_layout.FeatureOutputs`) and, when ``--out-root`` is an
``s3://`` URI, uploaded with its completion marker last. The run record and the per-field table
go to the feature folder's records directory.

Inputs are read through ``--s3-mount``. Wells that are already complete are skipped unless
``--force``. A field that fails, or a well that cannot be assembled, is recorded and that well is
left unwritten; the other wells continue. Field results in ``--work`` are reused only by the
commit that wrote them.

Returns:
    Exit status 0 when every well was written, 1 otherwise.
"""
import os

for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import argparse
import csv
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from pyali import output_layout
from pyali.output_layout import (FEATURE_COMPLETE_MARKER, FEATURE_METADATA, FEATURE_WELL_FILES, PACKAGE_PROFILE,
                                 PlateOutputs)

FIELD_RECORD_COLUMNS = [
    "well", "fov", "fov_name", "fov_id", "status", "error", "wall_s", "seconds", "n_cells", "n_spikes",
    "n_qc_pass", "n_exp_fit_fail", "n_exp1_fallback", "n_normalization_fail", "n_residual_drift_fail",
    "n_abnormal_snr", "n_low_step_snr", "n_low_spike_snr", "n_kernel_available", "n_no_detected_spike",
    "n_mixed_trace", "n_analysis_fail", "stimulus_signature"]
WELL_SUMMARY_KEYS = ("n_cells", "n_fovs", "n_spikes", "n_qc_pass", "n_distinct_stimulus_protocols")
LEFT_OUT = "left out"


def sh(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}\n{r.stderr}")
    return r.stdout


def git_commit():
    """The repository's commit, with ``-dirty`` appended when the working tree has changes."""
    try:
        sha = sh(["git", "-C", _REPO, "rev-parse", "HEAD"]).strip()
        dirty = sh(["git", "-C", _REPO, "status", "--porcelain"]).strip()
    except SystemExit:
        return ""
    return sha + ("-dirty" if dirty else "")


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plate_rows(inventory, plate, wells=None, bursts=None):
    """Inventory rows of the plate that have pyali outputs, in (well, fov) order."""
    with open(inventory, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["plate"] == str(plate) and r.get("pyali_status") == "done"]
    if wells:
        rows = [r for r in rows if r["well"] in wells]
    if bursts:
        rows = [r for r in rows if int(r["burst"]) in bursts]
    rows.sort(key=lambda r: (r["well"], int(r["fov"]), r["fov_name"]))
    return rows


def split_by_frame_count(rows, frames_per_recording):
    """``(featurized, left_out)``: the rows analysed with ``frames_per_recording`` frames, and the others."""
    featurized = [r for r in rows if int(r["n_frames_analyzed"]) == frames_per_recording]
    left_out = [r for r in rows if int(r["n_frames_analyzed"]) != frames_per_recording]
    return featurized, left_out


def left_out_field(row):
    """A left-out inventory row as it is recorded in the well's metadata and the run record."""
    return dict(well=row["well"], fov=int(row["fov"]), fov_name=row["fov_name"], fov_id=row["fov_id"],
                n_frames_analyzed=int(row["n_frames_analyzed"]))


def left_out_record(row, frames_per_recording):
    """A left-out inventory row as a row of the per-field table."""
    return dict(well=row["well"], fov=int(row["fov"]), fov_name=row["fov_name"], fov_id=row["fov_id"],
                status=LEFT_OUT, error=f"{row['n_frames_analyzed']} frames analysed, {frames_per_recording} required")


def field_scratch_folder(work, well, fov_name):
    return os.path.join(work, "fields", well, fov_name)


def run_field(job):
    """Featurize one field into its scratch folder.

    Returns:
        The field's row of the per-field table.
    """
    from pyali.features import io as fio
    from pyali.features.config import get_config
    from pyali.features.pipeline import featurize_fov
    from pyali.features.protocol import package_rule_baseline
    t0 = time.time()
    rec = dict(well=job["well"], fov=job["fov"], fov_name=job["fov_name"], fov_id=job["fov_id"], status="ok", error="")
    try:
        cfg = get_config(job["profile"])
        settings = dict(cfg.as_dict(), baseline_windows_from=job["baseline"], channels=job["channels"],
                        pyali_features_git=job["commit"])
        if not job["force"] and fio.fov_is_done(job["folder"], settings):
            with open(os.path.join(job["folder"], fio.DONE)) as fh:
                done = json.load(fh)
            rec["status"] = "skipped (done)"
        else:
            hook = package_rule_baseline if job["baseline"] == "package-rule" else None
            out = featurize_fov(job["results_dir"], job["output_data_mat"], cfg=cfg, protocol_hook=hook,
                                channels=job["channels"])
            done = fio.save_fov(out, job["folder"], job["fov_name"], settings)
        rec.update(done["summary"])
        rec["stimulus_signature"] = json.dumps(done["stimulus_signature"])
    except Exception as e:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def well_is_complete(features, well):
    marker = features.well_file(well, FEATURE_COMPLETE_MARKER)
    if output_layout.is_s3_uri(marker):
        r = subprocess.run(["aws", "s3", "ls", marker], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return r.returncode == 0 and bool(r.stdout.strip())
    return os.path.isfile(marker)


def read_text(path):
    """The text at ``path`` (local or ``s3://``), or ``None`` when it does not exist."""
    if output_layout.is_s3_uri(path):
        r = subprocess.run(["aws", "s3", "cp", path, "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        return r.stdout if r.returncode == 0 else None
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return f.read()


def published_well_summary(features, well):
    """A complete well's counts, commit and profile, read from its own metadata file."""
    meta = json.loads(read_text(features.well_file(well, FEATURE_METADATA)))
    summary = {k: meta[k] for k in WELL_SUMMARY_KEYS}
    summary.update(pyali_features_git=meta.get("pyali_features_git", ""), profile=meta.get("profile", PACKAGE_PROFILE))
    return summary


def merged_field_rows(earlier_rows, new_rows, rerun_wells):
    """The per-field table after a run: earlier rows of wells that were not rerun, then the new rows.

    Args:
        earlier_rows: rows of the table published before this run.
        new_rows: rows of the fields this run processed.
        rerun_wells: wells this run processed; their earlier rows are dropped.

    Returns:
        The rows in (well, fov) order.
    """
    kept = [r for r in earlier_rows if r["well"] not in rerun_wells]
    return sorted(kept + list(new_rows), key=lambda r: (r["well"], int(r["fov"])))


def upload_well(staged, published, well):
    """Copy a well's files to the published feature folder, the completion marker last."""
    ordered = [f for f in FEATURE_WELL_FILES if f != FEATURE_COMPLETE_MARKER] + [FEATURE_COMPLETE_MARKER]
    for file_name in ordered:
        sh(["aws", "s3", "cp", staged.well_file(well, file_name), published.well_file(well, file_name),
            "--only-show-errors"])


def parse_arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True, help="master inventory CSV (local path or s3:// URI)")
    ap.add_argument("--out-root", required=True, help="analysis_outputs root: s3:// URI or local directory")
    ap.add_argument("--variant", default="raw", choices=output_layout.VARIANTS)
    ap.add_argument("--plate", required=True)
    ap.add_argument("--profile", required=True, help="settings profile (pyali.features.config.PROFILES)")
    ap.add_argument("--frames-per-recording", required=True, type=int,
                    help="frames a field must have been analysed with; a field with another count is left out")
    ap.add_argument("--work", required=True, help="local scratch folder")
    ap.add_argument("--wells", default="", help="comma-separated wells (default: all of the plate)")
    ap.add_argument("--bursts", default="", help="comma-separated burst numbers (default: all)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 8))
    ap.add_argument("--s3-mount", default="/mnt/s3ab", help="local mount of the bucket, for reading inputs")
    ap.add_argument("--baseline", choices=("pyali", "package-rule"), default="pyali")
    ap.add_argument("--stimulus-channel", default="Red LED 615",
                    help="DAQ channel of the stimulus command in output_data.mat")
    ap.add_argument("--illumination-channel", default=None,
                    help="DAQ channel of the imaging illumination; default: not read")
    ap.add_argument("--trigger-channel", default="Cam Trigger", help="DAQ channel with one pulse per camera frame")
    ap.add_argument("--force", action="store_true", help="redo fields and wells that are already done")
    a = ap.parse_args(argv)
    from pyali.features.config import PROFILES
    if a.profile not in PROFILES:
        ap.error(f"unknown profile {a.profile!r}; known: {sorted(PROFILES)}")
    return a


def main(argv=None):
    a = parse_arguments(argv)
    from pyali.features import io as fio
    from pyali.features.config import SOURCE, VERSION, get_config
    cfg = get_config(a.profile)
    channels = dict(stim_channel=a.stimulus_channel, trigger_channel=a.trigger_channel,
                    illumination_channel=a.illumination_channel)
    command = [os.path.relpath(__file__, _REPO)] + list(sys.argv[1:] if argv is None else argv)

    os.makedirs(a.work, exist_ok=True)
    inventory = a.inventory
    if output_layout.is_s3_uri(inventory):
        inventory = os.path.join(a.work, "inventory_in.csv")
        sh(["aws", "s3", "cp", a.inventory, inventory, "--only-show-errors"])
    wells = [w for w in a.wells.split(",") if w]
    bursts = [int(b) for b in a.bursts.split(",") if b]
    rows, left_out_rows = split_by_frame_count(plate_rows(inventory, a.plate, wells, bursts), a.frames_per_recording)
    if not rows:
        print(f"[features] plate {a.plate}: no rows with pyali_status == done and {a.frames_per_recording} frames",
              flush=True)
        return 1
    left_out = {}
    for r in left_out_rows:
        left_out.setdefault(r["well"], []).append(r)

    published = PlateOutputs(a.out_root, a.plate, a.variant).features(a.profile)
    to_s3 = output_layout.is_s3_uri(a.out_root)
    staged = PlateOutputs(os.path.join(a.work, "out"), a.plate, a.variant).features(a.profile) if to_s3 else published

    by_well = {}
    for r in rows:
        by_well.setdefault(r["well"], []).append(r)
    todo = {w: rs for w, rs in by_well.items() if a.force or not well_is_complete(published, w)}
    for w in sorted(set(by_well) - set(todo)):
        print(f"[features] well {w}: already complete, skipped", flush=True)
    if not todo:
        print(f"[features] plate {a.plate}: every well is complete; nothing to do", flush=True)
        return 0
    commit = git_commit()
    jobs = []
    for w, rs in todo.items():
        for r in rs:
            if not r["raw_output_data_mat"]:
                raise SystemExit(f"{r['fov_name']}: no output_data.mat in the inventory")
            jobs.append(dict(well=w, fov=int(r["fov"]), fov_name=r["fov_name"], fov_id=r["fov_id"],
                             results_dir=output_layout.through_mount(r["out_s3_dir"], a.s3_mount).rstrip("/"),
                             output_data_mat=output_layout.through_mount(r["raw_output_data_mat"], a.s3_mount),
                             folder=field_scratch_folder(a.work, w, r["fov_name"]),
                             baseline=a.baseline, force=a.force, profile=a.profile, channels=channels,
                             commit=commit))
    started = utc_now()
    t0 = time.time()
    print(f"[features] plate {a.plate}: {len(jobs)} fields in {len(todo)} wells, {a.jobs} at a time; "
          f"baseline windows: {a.baseline}; profile {cfg.profile} (threshold {cfg.spike_snr_threshold:g} sigma, "
          f"kernel fallback {cfg.kernel_fallback}); commit {commit[:7]}{'-dirty' if commit.endswith('-dirty') else ''}",
          flush=True)

    records = [left_out_record(r, a.frames_per_recording) for w in todo for r in left_out.get(w, [])]
    for rec in records:
        print(f"[features] left out {rec['fov_name']}: {rec['error']}", flush=True)
    fields_left = {w: len(rs) for w, rs in todo.items()}
    failed_wells = set()
    assembly_errors = {}
    assembled = {}

    def assemble(well):
        folders = [field_scratch_folder(a.work, well, r["fov_name"]) for r in todo[well]]
        meta = fio.write_well(folders, staged.well_directory(well), dict(
            plate=str(a.plate), well=well, analysis_version=VERSION, source=SOURCE, pyali_features_git=commit,
            baseline_windows_from=a.baseline, profile=cfg.profile, settings=cfg.as_dict(), channels=channels,
            frames_per_recording=a.frames_per_recording,
            fields_left_out=[left_out_field(r) for r in left_out.get(well, [])],
            inventory=a.inventory, command=command))
        if to_s3:
            upload_well(staged, published, well)
        assembled[well] = {k: meta[k] for k in WELL_SUMMARY_KEYS}
        print(f"[features] well {well}: {meta['n_cells']} cells, {meta['n_spikes']} spikes, "
              f"{meta['n_qc_pass']} pass QC, {meta['n_distinct_stimulus_protocols']} stimulus protocol(s), "
              f"{len(meta['fields_left_out'])} field(s) left out", flush=True)

    with ProcessPoolExecutor(a.jobs) as ex:
        futures = [ex.submit(run_field, j) for j in jobs]
        for n_done, future in enumerate(as_completed(futures), 1):
            rec = future.result()
            records.append(rec)
            w = rec["well"]
            fields_left[w] -= 1
            if rec["status"] == "FAILED":
                failed_wells.add(w)
                print(f"[features] FAILED {rec['fov_name']}: {rec['error']}", flush=True)
            elif n_done % 20 == 0 or n_done == len(jobs):
                print(f"[features] {n_done}/{len(jobs)} fields ({time.time() - t0:.0f} s)", flush=True)
            if fields_left[w] == 0 and w not in failed_wells:
                try:
                    assemble(w)
                except Exception as e:
                    failed_wells.add(w)
                    assembly_errors[w] = f"{type(e).__name__}: {e}"
                    print(f"[features] FAILED to assemble well {w}: {assembly_errors[w]}", flush=True)

    record_wells = sorted(by_well) if wells else ()
    earlier_table = read_text(published.fields_record(record_wells))
    earlier_rows = list(csv.DictReader(earlier_table.splitlines())) if earlier_table else []
    os.makedirs(staged.records_directory(), exist_ok=True)
    with open(staged.fields_record(record_wells), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELD_RECORD_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged_field_rows(earlier_rows, records, set(todo)))
    n_failed = sum(r["status"] == "FAILED" for r in records)
    complete_wells = [w for w in sorted(by_well) if w in assembled or w not in todo]
    summary = dict(plate=str(a.plate), out=published.directory(), started=started, finished=utc_now(),
                   minutes=round((time.time() - t0) / 60, 2), pyali_features_git=commit, analysis_version=VERSION,
                   source=SOURCE, baseline_windows_from=a.baseline, profile=cfg.profile, settings=cfg.as_dict(),
                   channels=channels, jobs=a.jobs, n_fields=len(jobs), n_failed=n_failed,
                   frames_per_recording=a.frames_per_recording,
                   fields_left_out=[left_out_field(r) for r in left_out_rows],
                   failed=[dict(fov_name=r["fov_name"], error=r["error"], traceback=r.get("traceback", ""))
                           for r in records if r["status"] == "FAILED"],
                   wells={w: published_well_summary(published, w) for w in complete_wells},
                   wells_written_by_this_run=sorted(assembled), wells_not_assembled=sorted(failed_wells),
                   assembly_errors=assembly_errors,
                   n_distinct_stimulus_protocols=len({r.get("stimulus_signature") for r in records
                                                      if r.get("stimulus_signature")}),
                   command=command)
    with open(staged.run_record(record_wells), "w") as f:
        json.dump(summary, f, indent=1)
    if to_s3:
        sh(["aws", "s3", "cp", staged.fields_record(record_wells), published.fields_record(record_wells),
            "--only-show-errors"])
        sh(["aws", "s3", "cp", staged.run_record(record_wells), published.run_record(record_wells),
            "--only-show-errors"])
    print(f"[features] finished: {len(jobs) - n_failed} fields ok, {n_failed} failed, {len(assembled)} wells written, "
          f"{len(failed_wells)} wells not written, {summary['minutes']} min", flush=True)
    return 1 if failed_wells else 0


if __name__ == "__main__":
    sys.exit(main())
