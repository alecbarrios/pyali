#!/usr/bin/env python3
"""Cycle G2 pilot: one well under several detection settings, with the sign-flipped control.

    python g2_pilot.py run --inventory <csv> --plate 3 --well C3 --work <scratch> [--jobs 56]
    python g2_pilot.py report --work <scratch> --inventory <csv> --plate 3 --well C3 --out <dir>
                              --production <TraceAnalysis/Well_C3 of the 6-sigma run>
                              [--f1-peaks <dir with peaks_burst*.parquet>]

Variants (``VARIANTS``): ``P6`` = the package's settings (must reproduce the production run),
``T45`` = detection threshold 4.5 sigma, ``T45K`` = 4.5 sigma and the field's median kernel for
cells with no kernel of their own.

``run`` featurizes every field of the well under each variant into
``<work>/<variant>/fields/<fov_name>/`` (the usual per-field files plus ``control.npz``: peaks of
the matched-filtered trace and of its sign-flipped copy above 3.5, 4.5 and 6 sigma per cell,
:func:`pyali.features.qc.control_counts`) and assembles ``<work>/<variant>/Well_<well>/``.

``report`` writes ``pilot_compare.md`` / ``.json``: per variant the spikes, cells with spikes,
active cells, share of spikes expected from noise, cycle F1's peaks found by height (all cells
and cells without their own kernel), spikes in the first frames of each step and firing by
epoch; whether P6 equals the production run; and the adoption rule for the kernel fallback
(``RULE``), which is this script's and was fixed in the plan before the run.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                             # noqa: E402
import glob                                                                 # noqa: E402
import json                                                                 # noqa: E402
import sys                                                                  # noqa: E402
import time                                                                 # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed            # noqa: E402

import numpy as np                                                          # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))
sys.path.insert(0, os.path.join(_REPO, "scripts", "experiments", "g1"))

VARIANTS = {"P6": {}, "T45": {"spike_snr_threshold": 4.5},
            "T45K": {"spike_snr_threshold": 4.5, "kernel_fallback": "field_median"}}
THRESHOLDS = (3.5, 4.5, 6.0)
RULE = dict(max_noise_share_increase=0.01)       # T45K against T45, as a fraction of called peaks
HEIGHT_BINS = [(4.5, 5), (5, 6), (6, 7), (7, 8), (8, 99)]


def one(job):
    from pyali.features import io as fio
    from pyali.features import qc
    from pyali.features.config import get_config
    from pyali.features.pipeline import featurize_fov
    t0 = time.time()
    rec = dict(variant=job["variant"], fov_name=job["fov_name"], status="ok", error="")
    try:
        cfg = get_config("package", VARIANTS[job["variant"]])
        settings = cfg.as_dict()
        if not fio.fov_is_done(job["folder"], settings) or not os.path.isfile(os.path.join(job["folder"], "control.npz")):
            out = featurize_fov(job["results_dir"], job["mat"], cfg=cfg, keep_intermediates=True)
            I = out["intermediates"]
            c = qc.control_counts(I["conv"], I["detection_noise"], cfg, THRESHOLDS, rows=np.flatnonzero(I["valid_cell"]),
                                  exclude=qc.edge_mask(out["protocol"]))
            os.makedirs(job["folder"], exist_ok=True)
            np.savez(os.path.join(job["folder"], "control.npz"), thresholds=np.array(THRESHOLDS),
                     kernel_source=np.asarray(I["kernel_source"], dtype=str), **c)
            fio.save_fov(out, job["folder"], job["fov_name"], settings)
    except Exception as e:
        rec["status"], rec["error"] = "FAILED", f"{type(e).__name__}: {e}"
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def run(a):
    import featurize_plate as fp
    from pyali.features import io as fio
    from pyali.features.config import get_config
    rows = fp.plate_rows(a.inventory, a.plate, [a.well])
    jobs = [dict(variant=v, fov_name=r["fov_name"], results_dir=fp.to_local(r["out_s3_dir"], a.s3_mount).rstrip("/"),
                 mat=fp.to_local(r["raw_output_data_mat"], a.s3_mount),
                 folder=os.path.join(a.work, v, "fields", r["fov_name"]))
            for v in a.variants.split(",") for r in rows]
    print(f"[g2] {len(jobs)} field runs ({a.variants} x {len(rows)} fields), {a.jobs} at a time", flush=True)
    t0, failed = time.time(), 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for n, fut in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            rec = fut.result()
            if rec["status"] == "FAILED":
                failed += 1
                print(f"[g2] FAILED {rec['variant']} {rec['fov_name']}: {rec['error']}", flush=True)
            elif n % 40 == 0 or n == len(jobs):
                print(f"[g2] {n}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    if failed:
        return 1
    for v in a.variants.split(","):
        cfg = get_config("package", VARIANTS[v])
        folders = [os.path.join(a.work, v, "fields", r["fov_name"]) for r in rows]
        meta = fio.write_well(folders, os.path.join(a.work, v, f"Well_{a.well}"),
                              dict(variant=v, profile=cfg.profile, settings=cfg.as_dict(), baseline_windows_from="pyali"))
        print(f"[g2] {v}: {meta['n_cells']} cells, {meta['n_spikes']} spikes, {meta['n_qc_pass']} pass QC", flush=True)
    print(f"[g2] finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


def control_table(work, variant, well_cells):
    """Pooled control counts of one variant, split by the cell's kernel source."""
    import pandas as pd
    pos, neg, far, expo, src, qcp = [], [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(work, variant, "fields", "*", "control.npz"))):
        z = np.load(f)
        ca = pd.read_parquet(os.path.join(os.path.dirname(f), "cells_analysis.parquet"), columns=["qc_pass"])
        pos.append(z["pos"]), neg.append(z["neg"]), far.append(z["neg_far"]), expo.append(z["exposure"])
        src.append(z["kernel_source"]), qcp.append(ca.qc_pass.to_numpy())
    pos, neg, far, expo = (np.vstack(x) for x in (pos, neg, far, expo))
    src, qcp = np.concatenate(src), np.concatenate(qcp)
    rows = []
    for name, m in [("all cells passing QC", qcp)] + [(f"kernel: {s}", qcp & (src == s)) for s in ("own", "field_median", "none")]:
        if not m.any():
            continue
        for k, t in enumerate(THRESHOLDS):
            est = float((far[m, k] / np.maximum(expo[m, k], 1e-9)).sum())
            rows.append(dict(cells=name, n_cells=int(m.sum()), threshold=t, peaks=int(pos[m, k].sum()),
                             flipped_peaks=int(neg[m, k].sum()), noise_estimate=est,
                             noise_share=est / max(int(pos[m, k].sum()), 1),
                             kept_frames=float(np.mean(expo[m, k]))))
    return pd.DataFrame(rows)


def report(a):
    import pandas as pd
    from g1_pilot_report import load_well, match_within, md_table, pct, per_epoch_counts
    os.makedirs(a.out, exist_ok=True)
    variants = [v for v in VARIANTS if os.path.isdir(os.path.join(a.work, v, f"Well_{a.well}"))]
    W = {v: load_well(os.path.join(a.work, v, f"Well_{a.well}")) for v in variants}
    T, L = {}, [f"# G2 pilot: detection settings on plate {a.plate} well {a.well}", ""]

    # P6 against production
    if "P6" in W and a.production:
        prod = load_well(a.production)
        same = dict(features=bool(prod["features"].equals(W["P6"]["features"])),
                    spike_events=bool(prod["events"].equals(W["P6"]["events"])))
        shared = [c for c in prod["cells"].columns if c in W["P6"]["cells"].columns]
        same["cells_analysis_shared_columns"] = bool(prod["cells"][shared].equals(W["P6"]["cells"][shared]))
        T["P6_equals_production"] = same
        L += [f"- Variant P6 against the production 6σ run: features identical {same['features']}, spike events identical "
              f"{same['spike_events']}, QC table identical on shared columns {same['cells_analysis_shared_columns']}.", ""]

    # overview
    rows = []
    for v in variants:
        c = W[v]["cells"]
        act = c.qc_pass & (c.n_spikes >= 5)
        rows.append(dict(variant=v, threshold=W[v]["meta"]["settings"]["spike_snr_threshold"],
                         kernel_fallback=W[v]["meta"]["settings"]["kernel_fallback"], cells=len(c),
                         spikes=int(c.n_spikes.sum()), cells_with_spikes=float((c.n_spikes > 0).mean()),
                         active_cells=int(act.sum()), qc_pass=float(c.qc_pass.mean()),
                         field_kernel_cells=int((c.kernel_source == "field_median").sum()),
                         mixed_trace=float(c.qc_mixed_trace.mean())))
    O = pd.DataFrame(rows)
    T["overview"] = O.to_dict("records")
    L += ["## Overview", "", md_table(O), "",
          "`active_cells` = pass QC with at least 5 spikes. `mixed_trace` = share of cells with two spikes 5 frames apart or less.", ""]

    # noise share
    L += ["## Share of called peaks expected from noise", "",
          "The same peak rule on the sign-flipped matched-filtered trace, counted only more than 35 frames from any peak "
          "of the trace of 3.5σ or more (a spike's after-hyperpolarization is a deep trough that flipped looks like a peak) "
          "and outside the 60 frames after each stimulus edge, then scaled to the whole trace. `flipped_peaks` counts every "
          "flipped peak and is not a noise estimate. Each variant is read at its own threshold; the others are for reference.", ""]
    noise = {}
    for v in variants:
        C = control_table(a.work, v, W[v]["cells"])
        T.setdefault("noise", {})[v] = C.to_dict("records")
        thr = W[v]["meta"]["settings"]["spike_snr_threshold"]
        noise[v] = float(C[(C.cells == "all cells passing QC") & (C.threshold == thr)].noise_share.iloc[0])
        L += [f"**{v}** (threshold {thr:g}σ)", "", md_table(C), ""]

    # F1 agreement by height
    if a.f1_peaks:
        rec = {}
        for v in variants:
            cells, ev = W[v]["cells"], W[v]["events"]
            height = {b: {True: [0, 0], False: [0, 0]} for b in HEIGHT_BINS}
            n_g1 = on_any = 0
            for f in sorted(glob.glob(os.path.join(a.f1_peaks, "peaks_burst*.parquet"))):
                burst = int(os.path.basename(f)[len("peaks_burst"):-len(".parquet")])
                pk = pd.read_parquet(f)
                cf = cells[cells.fov == burst].reset_index(drop=True)
                by = {cid: np.sort(g.spike_frames.to_numpy().astype(int) - 1)
                      for cid, g in ev[ev.cell_id.isin(cf.cell_id)].groupby("cell_id")}
                for r, grp in pk.groupby("cell_row"):
                    if r >= len(cf) or not cf.qc_pass[r]:
                        continue
                    g1 = by.get(cf.cell_id[r], np.zeros(0, int))
                    own = bool(cf.STA_kernel_available[r])
                    fr = np.sort(grp.frame.to_numpy().astype(int))
                    n_g1 += g1.size
                    on_any += int(match_within(g1, fr, 2).sum())
                    for lo, hi in HEIGHT_BINS:
                        sel = np.sort(grp.frame[(grp.z_r >= lo) & (grp.z_r < hi)].to_numpy().astype(int))
                        height[(lo, hi)][own][0] += sel.size
                        height[(lo, hi)][own][1] += int(match_within(sel, g1, 2).sum())
            rec[v] = dict(height=height, on_f1=on_any / max(n_g1, 1), spikes=n_g1)
        rows = []
        for lo, hi in HEIGHT_BINS:
            d = dict(f1_peak_height=f"{lo:g}-{hi:g}" if hi < 99 else f"{lo:g}+",
                     peaks=sum(x[0] for x in rec[variants[0]]["height"][(lo, hi)].values()))
            for v in variants:
                h = rec[v]["height"][(lo, hi)]
                d[f"{v}_found"] = (h[True][1] + h[False][1]) / max(h[True][0] + h[False][0], 1)
                d[f"{v}_no_own_kernel"] = h[False][1] / max(h[False][0], 1)
            rows.append(d)
        H = pd.DataFrame(rows)
        strong = {v: sum(rec[v]["height"][b][False][1] for b in HEIGHT_BINS if b[0] >= 6) /
                  max(sum(rec[v]["height"][b][False][0] for b in HEIGHT_BINS if b[0] >= 6), 1) for v in variants}
        T["f1"] = dict(by_height=H.to_dict("records"), on_f1={v: rec[v]["on_f1"] for v in variants},
                       found_6sigma_no_own_kernel=strong)
        L += ["## Peaks of cycle F1 found, by height", "",
              "F1 = pyali's own peak detector on the same traces (six fields; heights in its robust σ). Matching within "
              "2 frames, cells passing QC. `_no_own_kernel` = cells with no kernel of their own.", "", md_table(H), "",
              "- Detected spikes that sit on any F1 peak: " + ", ".join(f"{v} {pct(rec[v]['on_f1'])}" for v in variants) + ".",
              "- F1 peaks of 6σ or more found in cells with no kernel of their own: "
              + ", ".join(f"{v} {pct(strong[v])}" for v in variants) + ".", ""]

    # step onsets and firing
    rows, fire, offs = [], [], []
    for v in variants:
        cells, ev = W[v]["cells"], W[v]["events"]
        C, stim = per_epoch_counts(W[v])
        keep = ev.cell_id.isin(set(cells.cell_id[cells.qc_pass])).to_numpy()
        frames = ev.spike_frames.to_numpy().astype(int)[keep]
        ids = ev.cell_id.to_numpy()[keep]
        n_pass = int(cells.qc_pass.sum())
        tot_after = tot_expected = 0.0
        hit = set()
        for e in stim.itertuples():                                           # the 5 frames after each stimulus ends
            m = (frames > e.end_frame) & (frames <= e.end_frame + 5)
            after = int(m.sum())
            before = int(((frames > e.end_frame - 25) & (frames <= e.end_frame - 5)).sum()) / 20.0 * 5.0
            hit |= set(ids[m])
            tot_after += after
            tot_expected += before
            offs.append(dict(variant=v, epoch=e.epoch_name, spikes_in_5_frames_after_end=after,
                             expected_from_the_20_frames_before=before, ratio=after / before if before else np.nan))
        offs.append(dict(variant=v, epoch="all six", spikes_in_5_frames_after_end=int(tot_after),
                         expected_from_the_20_frames_before=tot_expected, ratio=tot_after / tot_expected,
                         excess_share_of_all_spikes=(tot_after - tot_expected) / max(frames.size, 1),
                         cells_with_a_spike_there=len(hit) / max(n_pass, 1)))
        for e in stim[stim.epoch_type == "step"].itertuples():
            at = int(((frames >= e.start_frame) & (frames <= e.start_frame + 2)).sum())
            rest = int(((frames >= e.start_frame + 40) & (frames <= e.end_frame)).sum())
            per3 = rest / ((e.end_frame - e.start_frame - 39) / 3.0)
            rows.append(dict(variant=v, epoch=e.epoch_name, spikes_in_first_3_frames=at, expected_from_rest_of_step=per3,
                             ratio=at / per3 if per3 else np.nan))
        act = (cells.qc_pass & (cells.n_spikes >= 5)).to_numpy()
        d = dict(variant=v, active_cells=int(act.sum()))
        for e in stim.itertuples():
            d[f"{e.epoch_name}_Hz"] = float(C[act][e.epoch_name].mean() / ((e.end_frame - e.start_frame + 1) / 800.0))
        fire.append(d)
    S, Fz, Of = pd.DataFrame(rows), pd.DataFrame(fire), pd.DataFrame(offs)
    T["step_onset"], T["firing"], T["stimulus_offset"] = S.to_dict("records"), Fz.to_dict("records"), Of.to_dict("records")
    L += ["## Spikes in the first three frames of each step", "", md_table(S), "",
          "## Spikes in the five frames after each stimulus ends", "",
          "Against the rate in frames 25 to 5 before the end. The firing rate should fall when the light goes off, so a "
          "ratio above 1 is an excess. (The plateau decays over tens of ms, but an abrupt change of fluorescence when "
          "the blue light switches off would pass the high-pass filter as a spike-like edge.)", "", md_table(Of), "",
          "## Mean firing rate by epoch (active cells of each variant)", "", md_table(Fz), ""]

    # rule
    if {"T45", "T45K"} <= set(variants) and "f1" in T:
        inc = noise["T45K"] - noise["T45"]
        better = T["f1"]["found_6sigma_no_own_kernel"]["T45K"] > T["f1"]["found_6sigma_no_own_kernel"]["T45"]
        adopt = bool(inc <= RULE["max_noise_share_increase"] and better)
        T["rule"] = dict(noise_share_T45=noise["T45"], noise_share_T45K=noise["T45K"], increase=inc,
                         finds_more_strong_peaks_without_own_kernel=bool(better), adopt_kernel_fallback=adopt)
        L[2:2] = ["## Decision on the kernel fallback", "",
                  f"- Noise share of called peaks: T45 {pct(noise['T45'])}, T45K {pct(noise['T45K'])} "
                  f"(change {100 * inc:+.2f} points; allowed +{100 * RULE['max_noise_share_increase']:.0f}).",
                  f"- F1 peaks of 6σ or more found in cells with no kernel of their own: T45 "
                  f"{pct(T['f1']['found_6sigma_no_own_kernel']['T45'])}, T45K {pct(T['f1']['found_6sigma_no_own_kernel']['T45K'])}.",
                  f"- **Rule result: {'adopt the field-median kernel (T45K)' if adopt else 'threshold change only (T45)'}.**", ""]
    with open(os.path.join(a.out, "pilot_compare.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.out, "pilot_compare.json"), "w") as f:
        json.dump(T, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\n".join(L[:60]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--inventory", required=True)
        p.add_argument("--plate", required=True)
        p.add_argument("--well", required=True)
        p.add_argument("--work", required=True)
        p.add_argument("--s3-mount", default="/mnt/s3ab")
        if name == "run":
            p.add_argument("--jobs", type=int, default=56)
            p.add_argument("--variants", default=",".join(VARIANTS))
        else:
            p.add_argument("--out", required=True)
            p.add_argument("--production", default="")
            p.add_argument("--f1-peaks", default="")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    sys.exit(main())
