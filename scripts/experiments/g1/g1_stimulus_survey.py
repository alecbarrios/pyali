#!/usr/bin/env python3
"""Cycle G1: read the recorded stimulus of every field of a plate and say whether they agree.

    python g1_stimulus_survey.py --inventory <inventory.csv> --plate 3 --out stimulus_survey.csv [--jobs 8]

For each inventory row with ``pyali_status == done`` it reads the field's ``output_data.mat``
(:mod:`pyali.features.stimulus`) and its ``fov_metadata.json``, builds the protocol
(:func:`pyali.features.protocol.build_protocol`) and writes one row per field: recorded frames,
trigger frame rate, epochs (name, first and last frame, level), baseline windows. Prints the
distinct protocols and how many fields have each.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))


def one(job):
    from pyali.features.protocol import build_protocol
    from pyali.features.stimulus import frame_stimulus
    rec = dict(well=job["well"], fov=job["fov"], fov_name=job["fov_name"], error="")
    try:
        stim = frame_stimulus(job["mat"])
        with open(os.path.join(job["results_dir"], "fov_metadata.json")) as fh:
            meta = json.load(fh)
        p = build_protocol(stim, meta)
        rec.update(recorded_frames=int(stim["on"].size), trigger_fps=round(float(stim["fps"]), 6),
                   exposure_ms=round(stim["exposure_s"] * 1e3, 4), full_scale_v=round(p.full_scale_v, 5),
                   n_frames_analyzed=p.n_frames, fps=p.fps,
                   epochs=json.dumps([[e.name, e.start_frame, e.end_frame, round(e.level, 4)] for e in p.stim_epochs]),
                   baseline_windows=json.dumps([[int(b[0]), int(b[-1])] for b in p.baseline_periods]))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def main(argv=None):
    import featurize_plate as fp
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--plate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--s3-mount", default="/mnt/s3ab")
    a = ap.parse_args(argv)
    rows = fp.plate_rows(a.inventory, a.plate)
    jobs = [dict(well=r["well"], fov=int(r["fov"]), fov_name=r["fov_name"],
                 mat=fp.to_local(r["raw_output_data_mat"], a.s3_mount),
                 results_dir=fp.to_local(r["out_s3_dir"], a.s3_mount).rstrip("/")) for r in rows]
    with ProcessPoolExecutor(a.jobs) as ex:
        recs = list(ex.map(one, jobs, chunksize=4))
    cols = ["well", "fov", "fov_name", "error", "recorded_frames", "trigger_fps", "exposure_ms", "full_scale_v",
            "n_frames_analyzed", "fps", "epochs", "baseline_windows"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(recs)
    bad = [r for r in recs if r["error"]]
    kinds = {}
    for r in recs:
        if not r["error"]:
            k = (r["epochs"], r["baseline_windows"], r["recorded_frames"], r["trigger_fps"], r["n_frames_analyzed"], r["full_scale_v"])
            kinds.setdefault(k, []).append(r["fov_name"])
    print(f"[survey] plate {a.plate}: {len(recs)} fields, {len(bad)} unreadable, {len(kinds)} distinct protocol(s)")
    for k, names in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(names)} fields: frames recorded {k[2]}, analysed {k[4]}, {k[3]} fps, full scale {k[5]} V")
        print(f"    epochs {k[0]}\n    baseline {k[1]}")
        if len(names) <= 5:
            print(f"    fields: {names}")
    for r in bad[:20]:
        print(f"  UNREADABLE {r['fov_name']}: {r['error']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
