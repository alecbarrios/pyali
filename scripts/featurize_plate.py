#!/usr/bin/env python3
"""Per-cell electrophysiology features for one plate, from pyali outputs (``pyali.features``).

    python scripts/featurize_plate.py --inventory <inventory.csv | s3://...> --plate 3 \\
        --out s3://<bucket>/AB/pyali/443screen2/analysis_outputs/plate_3/raw/TraceAnalysis \\
        --work /home/jovyan/pyali_scratch/g1 [--wells C3] [--bursts 43,22] [--jobs 56]

For every inventory row of the plate with ``pyali_status == done`` it featurizes the field
(:func:`pyali.features.pipeline.featurize_fov`): the stimulus is read from the field's own
``output_data.mat`` (inventory column ``raw_output_data_mat``) and the baseline windows, frame
rate and frame count from its ``fov_metadata.json``. The DAQ channel names of the recording are
options (``--stimulus-channel``, ``--illumination-channel``, ``--trigger-channel``): 443screen2
names the blue stimulus ``Red LED 615``, 443screen2-2 names it ``Blue LED 488``. Fields run in parallel, each into its own
folder under ``--work``; a well is then assembled into ``<out>/Well_<well>/`` (files listed in
:mod:`pyali.features.io`) and, when ``--out`` is an ``s3://`` prefix, uploaded. A run record goes
to ``<out>/_runs/`` (``featurize_run.json``, ``featurize_fields.csv``).

Inputs are read through a local mount of the bucket: ``--s3-mount`` (default ``/mnt/s3ab``, the
read-only Mountpoint mount) replaces ``s3://<bucket>``. Nothing in the extraction outputs is
modified. Fields already done in ``--work`` and wells already complete in ``--out`` are skipped
unless ``--force``. A field that fails is recorded and its well is left unassembled; the other
wells continue. Exit status 1 if any field failed.

``--baseline package-rule`` analyses with baseline windows built by the package's rule from the
recorded epochs instead of pyali's own windows. It exists for the comparison in the pilot report
and must not be used for production outputs; the choice is written to the metadata.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per field worker
    os.environ.setdefault(_v, "1")

import argparse                                                             # noqa: E402
import csv                                                                  # noqa: E402
import json                                                                 # noqa: E402
import subprocess                                                           # noqa: E402
import sys                                                                  # noqa: E402
import time                                                                 # noqa: E402
import traceback                                                            # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed            # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)


def sh(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}\n{r.stderr}")
    return r.stdout


def git_sha():
    try:
        return sh(["git", "-C", _REPO, "rev-parse", "HEAD"]).strip()
    except SystemExit:
        return ""


def to_local(uri, bucket_mount):
    """``s3://bucket/key`` -> ``<bucket_mount>/key``; other paths unchanged."""
    if uri.startswith("s3://"):
        return os.path.join(bucket_mount, uri[5:].split("/", 1)[1])
    return uri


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


def run_field(job):
    """Worker: featurize one field into its scratch folder. Returns a status dict."""
    from pyali.features import io as fio
    from pyali.features.pipeline import featurize_fov
    from pyali.features.protocol import package_rule_baseline
    t0 = time.time()
    rec = dict(well=job["well"], fov=job["fov"], fov_name=job["fov_name"], fov_id=job["fov_id"], status="ok", error="")
    try:
        from pyali.features.config import get_config
        cfg = get_config(job["profile"], job["overrides"])
        settings = dict(cfg.as_dict(), baseline_windows_from=job["baseline"], channels=job["channels"])
        if not job["force"] and fio.fov_is_done(job["folder"], settings):
            done = json.load(open(os.path.join(job["folder"], fio.DONE)))
            rec["status"] = "skipped (done)"
        else:
            hook = package_rule_baseline if job["baseline"] == "package-rule" else None
            out = featurize_fov(job["results_dir"], job["output_data_mat"], cfg=cfg, protocol_hook=hook,
                                channels=job["channels"])
            done = fio.save_fov(out, job["folder"], job["fov_name"], settings)
        rec.update(done["summary"])
        rec["stimulus_signature"] = json.dumps(done["stimulus_signature"])
    except Exception as e:                                                  # recorded; the run goes on
        rec["status"] = "FAILED"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True, help="master inventory CSV (local path or s3:// URI)")
    ap.add_argument("--plate", required=True)
    ap.add_argument("--out", required=True, help="TraceAnalysis root: local folder or s3:// prefix")
    ap.add_argument("--work", required=True, help="local scratch folder")
    ap.add_argument("--wells", default="", help="comma-separated wells (default: all of the plate)")
    ap.add_argument("--bursts", default="", help="comma-separated burst numbers (default: all)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 8))
    ap.add_argument("--s3-mount", default="/mnt/s3ab", help="local mount of the bucket, for reading inputs")
    ap.add_argument("--baseline", choices=("pyali", "package-rule"), default="pyali")
    ap.add_argument("--profile", required=True,
                    help="settings profile (pyali.features.config.PROFILES): 'package' = the MATLAB package's "
                         "settings, '443screen2_v1' = 4.5 sigma detection, '443screen2-2_v1' = 4 sigma. Required: there is no "
                         "silent default.")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE",
                    help="override one setting of the profile (repeatable); the profile is then recorded as "
                         "'<profile>+custom'")
    ap.add_argument("--stimulus-channel", default="Red LED 615",
                    help="DAQ channel of the blue stimulus command in output_data.mat (443screen2: 'Red LED 615', "
                         "443screen2-2: 'Blue LED 488')")
    ap.add_argument("--illumination-channel", default=None,
                    help="DAQ channel of the imaging illumination (e.g. 'White LED'); checked to be in every "
                         "recording and its level recorded. Default: not read")
    ap.add_argument("--trigger-channel", default="Cam Trigger", help="DAQ channel with one pulse per camera frame")
    ap.add_argument("--force", action="store_true", help="redo fields and wells that are already done")
    a = ap.parse_args(argv)
    channels = dict(stim_channel=a.stimulus_channel, trigger_channel=a.trigger_channel,
                    illumination_channel=a.illumination_channel)

    from pyali.features import io as fio
    from pyali.features.config import SOURCE, VERSION, get_config
    overrides = {}
    for item in a.overrides:
        name, sep, raw = item.partition("=")
        if not sep or not raw:
            ap.error(f"--set expects NAME=VALUE, got {item!r}")
        overrides[name.strip()] = raw.strip()
    try:
        cfg = get_config(a.profile, overrides)
    except ValueError as e:
        ap.error(str(e))

    os.makedirs(a.work, exist_ok=True)
    inv = a.inventory
    if inv.startswith("s3://"):
        inv = os.path.join(a.work, "inventory_in.csv")
        sh(["aws", "s3", "cp", a.inventory, inv, "--only-show-errors"])
    wells = [w for w in a.wells.split(",") if w]
    bursts = [int(b) for b in a.bursts.split(",") if b]
    rows = plate_rows(inv, a.plate, wells, bursts)
    if not rows:
        print(f"[features] plate {a.plate}: no rows with pyali_status == done", flush=True)
        return 1
    to_s3 = a.out.startswith("s3://")
    local_out = os.path.join(a.work, "out") if to_s3 else a.out
    by_well = {}
    for r in rows:
        by_well.setdefault(r["well"], []).append(r)

    def well_complete(well):
        if a.force:
            return False
        if to_s3:
            r = subprocess.run(["aws", "s3", "ls", f"{a.out.rstrip('/')}/Well_{well}/analysis_complete.txt"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return r.returncode == 0 and bool(r.stdout.strip())
        return os.path.isfile(os.path.join(local_out, f"Well_{well}", "analysis_complete.txt"))

    todo = {w: rs for w, rs in by_well.items() if not well_complete(w)}
    for w in sorted(set(by_well) - set(todo)):
        print(f"[features] well {w}: already complete, skipped", flush=True)
    jobs = []
    for w, rs in todo.items():
        for r in rs:
            jobs.append(dict(well=w, fov=int(r["fov"]), fov_name=r["fov_name"], fov_id=r["fov_id"],
                             results_dir=to_local(r["out_s3_dir"], a.s3_mount).rstrip("/"),
                             output_data_mat=to_local(r["raw_output_data_mat"], a.s3_mount),
                             folder=os.path.join(a.work, "fields", f"Well_{w}", r["fov_name"]),
                             baseline=a.baseline, force=a.force, profile=a.profile, overrides=overrides,
                             channels=channels))
    for j in jobs:
        if not j["output_data_mat"]:
            raise SystemExit(f"{j['fov_name']}: no output_data.mat in the inventory")
    sha = git_sha()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.time()
    print(f"[features] plate {a.plate}: {len(jobs)} fields in {len(todo)} wells, {a.jobs} at a time; "
          f"baseline windows: {a.baseline}; profile {cfg.profile} (threshold {cfg.spike_snr_threshold:g} sigma, "
          f"kernel fallback {cfg.kernel_fallback}); commit {sha[:7]}", flush=True)

    records = []
    left = {w: len(rs) for w, rs in todo.items()}
    failed_wells = set()
    assembled = {}

    def assemble(well):
        folders = [os.path.join(a.work, "fields", f"Well_{well}", r["fov_name"]) for r in todo[well]]
        well_dir = os.path.join(local_out, f"Well_{well}")
        meta = fio.write_well(folders, well_dir, dict(
            plate=str(a.plate), well=well, analysis_version=VERSION, source=SOURCE, pyali_features_git=sha,
            baseline_windows_from=a.baseline, profile=cfg.profile, settings=cfg.as_dict(), channels=channels,
            inventory=a.inventory,
            command=[os.path.relpath(__file__, _REPO)] + list(sys.argv[1:])))
        if to_s3:
            dest = f"{a.out.rstrip('/')}/Well_{well}/"
            files = [f for f in fio.WELL_FILES if f != "analysis_complete.txt"]
            for f in files + ["analysis_complete.txt"]:                     # the marker goes last
                sh(["aws", "s3", "cp", os.path.join(well_dir, f), dest + f, "--only-show-errors"])
        assembled[well] = dict(n_cells=meta["n_cells"], n_fovs=meta["n_fovs"], n_spikes=meta["n_spikes"],
                               n_qc_pass=meta["n_qc_pass"],
                               n_distinct_stimulus_protocols=meta["n_distinct_stimulus_protocols"])
        print(f"[features] well {well}: {meta['n_cells']} cells, {meta['n_spikes']} spikes, "
              f"{meta['n_qc_pass']} pass QC, {meta['n_distinct_stimulus_protocols']} stimulus protocol(s)", flush=True)

    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(run_field, j): j for j in jobs}
        for n_done, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            w = rec["well"]
            left[w] -= 1
            if rec["status"] == "FAILED":
                failed_wells.add(w)
                print(f"[features] FAILED {rec['fov_name']}: {rec['error']}", flush=True)
            elif n_done % 20 == 0 or n_done == len(jobs):
                print(f"[features] {n_done}/{len(jobs)} fields ({time.time() - t0:.0f} s)", flush=True)
            if left[w] == 0 and w not in failed_wells:
                assemble(w)

    records.sort(key=lambda r: (r["well"], r["fov"]))
    run_dir = os.path.join(local_out, "_runs")
    os.makedirs(run_dir, exist_ok=True)
    cols = ["well", "fov", "fov_name", "fov_id", "status", "error", "wall_s", "seconds", "n_cells", "n_spikes",
            "n_qc_pass", "n_exp_fit_fail", "n_exp1_fallback", "n_normalization_fail", "n_residual_drift_fail",
            "n_abnormal_snr", "n_low_step_snr", "n_low_spike_snr", "n_kernel_available", "n_no_detected_spike",
            "n_mixed_trace", "n_analysis_fail", "stimulus_signature"]
    tag = f"plate_{a.plate}" + (f"_{'-'.join(sorted(todo))}" if wells else "")
    with open(os.path.join(run_dir, f"featurize_fields_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    n_failed = sum(r["status"] == "FAILED" for r in records)
    summary = dict(plate=str(a.plate), out=a.out, started=started,
                   finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), minutes=round((time.time() - t0) / 60, 2),
                   pyali_features_git=sha, analysis_version=VERSION, source=SOURCE, baseline_windows_from=a.baseline,
                   profile=cfg.profile, settings=cfg.as_dict(), channels=channels,
                   jobs=a.jobs, n_fields=len(jobs), n_failed=n_failed,
                   failed=[dict(fov_name=r["fov_name"], error=r["error"], traceback=r.get("traceback", ""))
                           for r in records if r["status"] == "FAILED"],
                   wells=assembled, wells_not_assembled=sorted(failed_wells),
                   n_distinct_stimulus_protocols=len({r.get("stimulus_signature") for r in records if r.get("stimulus_signature")}),
                   command=[os.path.relpath(__file__, _REPO)] + list(sys.argv[1:]))
    with open(os.path.join(run_dir, f"featurize_run_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if to_s3:
        for f in (f"featurize_fields_{tag}.csv", f"featurize_run_{tag}.json"):
            sh(["aws", "s3", "cp", os.path.join(run_dir, f), f"{a.out.rstrip('/')}/_runs/{f}", "--only-show-errors"])
    print(f"[features] finished: {len(jobs) - n_failed} fields ok, {n_failed} failed, {len(assembled)} wells written, "
          f"{summary['minutes']} min", flush=True)
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
