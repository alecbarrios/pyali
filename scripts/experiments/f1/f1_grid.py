#!/usr/bin/env python3
"""Cycle F1: run ``run_pyali.py`` on a few fields under several parameter settings.

    python f1_grid.py --out /home/jovyan/pyali_scratch/f1 [--jobs 8] [--threads 8]
                      [--settings S95,S90,S85,I8] [--bursts 43,22,60,57,48,28]

Each run reproduces the production command for that field (same identity, profile, worker
count and thread environment, taken from the field's production ``fov_metadata.json``) plus the
setting's ``--set NAME=VALUE`` overrides, and writes to ``<out>/<setting>/<fov_name>/``. A run
whose ``fov_metadata.json`` exists is skipped. Nothing is written outside ``--out``.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
RUN_PYALI = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "run_pyali.py")

PROD = ("/home/jovyan/spatial-technology-platform/AB/pyali/443screen2/analysis_outputs/"
        "plate_3/raw/Well_C3")
BURSTS = (43, 22, 60, 57, 48, 28)
SETTINGS = {
    "S95": {"ws_percentile": 95},                # production values: must reproduce the run
    "S90": {"ws_percentile": 90},
    "S85": {"ws_percentile": 85},
    "I8": {"ws_percentile": 95, "min_peak_interval": 8},
}


def production_dir(burst, prod=PROD):
    hits = glob.glob(os.path.join(prod, f"*__burst{burst}"))
    if len(hits) != 1:
        raise SystemExit(f"burst {burst}: expected one production folder, found {len(hits)}")
    return hits[0]


def command(python, meta, out_dir, overrides, threads):
    ident = meta["identity"]
    cmd = [python, RUN_PYALI, meta["fov_dir"], "--out", out_dir,
           "--experiment-id", ident["experiment_id"], "--plate", str(ident["plate"]),
           "--well", ident["well"], "--fov", str(ident["fov"]),
           "--fov-index", str(ident["fov_index"]), "--batch", ident["batch"],
           "--profile", meta["profile"], "--workers", str(threads)]
    for k, v in overrides.items():
        cmd += ["--set", f"{k}={v}"]
    return cmd


def run_one(job):
    setting, burst, cmd, out_dir, threads = job
    if os.path.isfile(os.path.join(out_dir, "fov_metadata.json")):
        return setting, burst, 0, 0.0, "skipped (done)"
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads))
    t0 = time.time()
    with open(os.path.join(out_dir, "run.log"), "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return setting, burst, rc, time.time() - t0, "ok" if rc == 0 else "FAILED"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--bursts", default=",".join(map(str, BURSTS)))
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)

    jobs = []
    for setting in a.settings.split(","):
        for burst in map(int, a.bursts.split(",")):
            pdir = production_dir(burst)
            meta = json.load(open(os.path.join(pdir, "fov_metadata.json")))
            out_dir = os.path.join(a.out, setting, os.path.basename(pdir))
            jobs.append((setting, burst, command(a.python, meta, out_dir, SETTINGS[setting], a.threads),
                         out_dir, a.threads))
    print(f"[f1] {len(jobs)} runs, {a.jobs} at a time, {a.threads} threads each", flush=True)
    failed = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for setting, burst, rc, dt, status in ex.map(run_one, jobs):
            failed += rc != 0
            print(f"[f1] {setting} burst{burst}: {status} ({dt:.0f} s)", flush=True)
    print(f"[f1] finished, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
