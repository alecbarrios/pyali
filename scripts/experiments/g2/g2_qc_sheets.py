#!/usr/bin/env python3
"""Cycle G2: detection QC sheets (``scripts/qc_features.py``) for a set of fields of a plate.

    python g2_qc_sheets.py run --inventory <csv> --plate 3 --profile 443screen2_v1 --out <dir> [--jobs 13]
    python g2_qc_sheets.py verify --out <dir> --trace-analysis <TraceAnalysis root of the same profile>

Fields (by rule): well C3 bursts 43, 22, 60, 57, 48, 28 (the fields of cycles F1 and G1: three
sharp, three soft), and for every other well of the plate the field at the median focus score
(the lower median) among its fields with pyali outputs.

``run`` writes ``<out>/<fov_name>/`` (three PNGs, ``cells.csv``, ``field_summary.json``) for each
field and ``<out>/summary.md`` + ``summary.csv`` with the fields side by side.

``verify`` checks that the spikes each sheet was drawn from equal the rows of that field in the
well's ``spike_events.parquet`` of a plate run made with the same profile.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                             # noqa: E402
import csv                                                                  # noqa: E402
import json                                                                 # noqa: E402
import sys                                                                  # noqa: E402
import time                                                                 # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed            # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))

REFERENCE_WELL, REFERENCE_BURSTS = "C3", (43, 22, 60, 57, 48, 28)


def choose_fields(inventory, plate):
    """The rows to make sheets for (see the module docstring), reference well first."""
    with open(inventory, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["plate"] == str(plate) and r.get("pyali_status") == "done"]
    by_burst = {int(r["burst"]): r for r in rows if r["well"] == REFERENCE_WELL}
    picked = [dict(by_burst[b], why="reference field") for b in REFERENCE_BURSTS if b in by_burst]
    for well in sorted({r["well"] for r in rows} - {REFERENCE_WELL}):
        ws = sorted((r for r in rows if r["well"] == well and r["focus"]), key=lambda r: (float(r["focus"]), r["fov_name"]))
        if ws:
            picked.append(dict(ws[(len(ws) - 1) // 2], why="median focus of the well"))
    return picked


def one(job):
    import qc_features
    t0 = time.time()
    try:
        S = qc_features.run(job["results_dir"], job["mat"], job["movie"], job["out"], job["profile"], job["overrides"])
        return dict(fov_name=job["fov_name"], status="ok", seconds=round(time.time() - t0), summary=S)
    except Exception as e:
        import traceback
        return dict(fov_name=job["fov_name"], status="FAILED", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc())


def summarize(out_dir, fields):
    import pandas as pd
    rows = []
    for r in fields:
        p = os.path.join(out_dir, r["fov_name"], "field_summary.json")
        if not os.path.isfile(p):
            continue
        S = json.load(open(p))
        t = format(S["threshold"], "g")
        d = dict(well=r["well"], burst=int(r["burst"]), why=r["why"], focus=float(r["focus"]) if r["focus"] else float("nan"),
                 cells=S["n_cells"], with_spikes=S["n_cells_with_spikes"], spikes=S["n_spikes"],
                 own_kernel=S["kernel_source"].get("own", 0), field_kernel=S["kernel_source"].get("field_median", 0),
                 spikes_6sigma=S["events"]["strong"], spikes_added=S["events"]["called"], uncalled=S["events"]["uncalled"])
        for k in ("3.5", t, "6"):
            d[f"noise_share_{k}"] = S["noise"]["all"][k]["noise_share"]
        for src in ("own", "field_median", "none"):
            if src in S["noise"]:
                d[f"noise_share_{t}_{src}"] = S["noise"][src][t]["noise_share"]
        for c in ("self", "called", "uncalled", "control"):
            d[f"s_{c}"] = S["spatial_agreement"][c]["median"]
            d[f"s_{c}_cells"] = S["spatial_agreement"][c]["cells"]
        for c in ("called", "uncalled"):
            d[f"s_{c}_expected_if_real"] = S["spatial_agreement"][c].get("expected_if_real")
        d["sd_over_robust"] = S["noise_sd_over_robust"]["median"]
        d["neighbour_coincidence"] = S["neighbour_coincidence"]["median"]
        d["fov_name"] = r["fov_name"]
        rows.append(d)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    return T


def run(a):
    import featurize_plate as fp
    fields = choose_fields(a.inventory, a.plate)
    overrides = dict(x.split("=", 1) for x in a.overrides)
    jobs = []
    for r in fields:
        raw = fp.to_local(r["raw_s3_dir"], a.s3_mount).rstrip("/")
        jobs.append(dict(fov_name=r["fov_name"], results_dir=fp.to_local(r["out_s3_dir"], a.s3_mount).rstrip("/"),
                         mat=os.path.join(raw, "output_data.mat"), movie=os.path.join(raw, "frames1.bin"),
                         out=os.path.join(a.out, r["fov_name"]), profile=a.profile, overrides=overrides))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "fields.json"), "w") as f:
        json.dump([{k: r[k] for k in ("well", "burst", "fov_name", "fov_id", "focus", "suspect_defocus", "why")} for r in fields], f, indent=1)
    print(f"[g2] {len(jobs)} fields, {a.jobs} at a time, profile {a.profile} {overrides or ''}", flush=True)
    failed = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for fut in as_completed([ex.submit(one, j) for j in jobs]):
            rec = fut.result()
            if rec["status"] == "FAILED":
                failed += 1
                print(f"[g2] FAILED {rec['fov_name']}: {rec['error']}\n{rec['tb']}", flush=True)
            else:
                print(f"[g2] {rec['fov_name']}: ok ({rec['seconds']} s)", flush=True)
    T = summarize(a.out, fields)
    print(T.drop(columns=["fov_name", "why"]).to_string(index=False))
    return 1 if failed else 0


def verify(a):
    import pandas as pd
    fields = json.load(open(os.path.join(a.out, "fields.json")))
    bad = 0
    for well in sorted({r["well"] for r in fields}):
        ev = pd.read_parquet(os.path.join(a.trace_analysis, f"Well_{well}", "spike_events.parquet"),
                             columns=["cell_id", "spike_frames"])
        for r in (x for x in fields if x["well"] == well):
            mine = pd.read_parquet(os.path.join(a.out, r["fov_name"], "spike_events_check.parquet"), columns=["cell_id", "spike_frames"])
            prod = ev[ev.cell_id.str.startswith(r["fov_id"] + "_")].reset_index(drop=True)
            same = mine.reset_index(drop=True).equals(prod)
            bad += not same
            print(f"[g2] {r['fov_name']}: sheet spikes {len(mine)}, plate run {len(prod)}, identical {same}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--inventory", required=True)
    p.add_argument("--plate", required=True)
    p.add_argument("--profile", required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=13)
    p.add_argument("--s3-mount", default="/mnt/s3ab")
    p = sub.add_parser("verify")
    p.add_argument("--out", required=True)
    p.add_argument("--trace-analysis", required=True)
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else verify(a)


if __name__ == "__main__":
    sys.exit(main())
