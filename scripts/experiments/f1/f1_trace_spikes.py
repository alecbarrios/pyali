#!/usr/bin/env python3
"""Cycle F1, test 2: spike detection on the cell traces a run already wrote (no movie, no re-run).

    python f1_trace_spikes.py --well-dir <.../plate_3/raw/Well_C3> --out <dir>
                              [--detail-bursts 43,22,60,57,48,28] [--jobs 32]

For every cell trace (``/traces/raw``, spikes positive) of every field in ``--well-dir`` the
pipeline's own ``detect_peaks`` (32-frame median, 4 x mean absolute deviation) is run on the
sign-flipped trace, giving every threshold-crossing peak before any minimum-interval rule;
``dedup_close_peaks`` then marks the peaks the production 25-frame rule keeps.

Tables (per field for ``--detail-bursts``, and summed over the well), spiking cells only unless
stated:

* A  peaks dropped by the 25-frame rule, by gap to the nearest kept peak x height (robust sigma),
     with the number expected by chance from the noise-peak rate and the share that dip below
     half the smaller peak in between (a separate event rather than a shoulder);
* B  kept peaks by height, with the polarity-control count (same detector on the un-flipped
     trace; noise is symmetric, spikes are not) as the false-positive estimate, and rates inside
     and outside the stimulus-off windows;
* C  trace peaks >= 3.7 sigma with no pyali spike of that cell within 2 frames, by gap to the
     cell's nearest pyali spike; and pyali's spikes by the height of the trace at that frame;
* D  threshold_factor x minimum-interval sweep: peaks kept and the polarity-control share.

Heights: ``sigma_p`` = mean absolute deviation / 0.7979 (the pipeline's noise unit, spikes
included) and ``sigma_r`` = 1.4826 x the median absolute deviation (robust to spikes). The 3.7
sigma split uses ``sigma_r``.
"""
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
from pyali.extract import detect_peaks, dedup_close_peaks                 # noqa: E402
from pyali.params import Params                                           # noqa: E402
from pyali.results import load_results                                    # noqa: E402

MS_PER_FRAME = 1.25
GAP_BINS = [("1-4 ms", 1, 3), ("5-9 ms", 4, 7), ("10-14 ms", 8, 11), ("15-30 ms", 12, 24),
            (">30 ms", 25, 10 ** 9)]
GAP_WIDTH = {"1-4 ms": 2, "5-9 ms": 4, "10-14 ms": 4, "15-30 ms": 13}    # frames a second peak can occupy
Z_SPLIT = 3.7
Z_BINS = [("<3.7", -np.inf, 3.7), ("3.7-5", 3.7, 5.0), (">=5", 5.0, np.inf)]
FACTORS = (4.0, 4.64, 5.5)
INTERVALS = (25, 12, 8, 4, 2)
MATCH = 2                                                                 # frames, trace peak <-> pyali spike
NEAR_PX = 12.0                                                            # a "nearby" spike of another cell


def gap_bin(g):
    for name, lo, hi in GAP_BINS:
        if lo <= g <= hi:
            return name
    return "0"


def keep_mask(frames, amps, interval):
    """Which peaks ``dedup_close_peaks`` keeps (the pipeline's rule, unchanged)."""
    if len(frames) == 0:
        return np.zeros(0, bool)
    ap = np.column_stack([np.zeros(len(frames)), np.zeros(len(frames)), frames, amps]).astype(float)
    return np.isin(frames, dedup_close_peaks(ap, interval)[:, 2].astype(int))


def nearest_gap(frames, ref):
    """|frame - nearest ref frame| and that ref's index (gap = a large number when ref is empty)."""
    if len(ref) == 0 or len(frames) == 0:
        return np.full(len(frames), 10 ** 6), np.full(len(frames), -1)
    i = np.clip(np.searchsorted(ref, frames), 1, len(ref) - 1) if len(ref) > 1 else np.zeros(len(frames), int)
    if len(ref) > 1:
        left, right = ref[i - 1], ref[i]
        use_left = np.abs(frames - left) <= np.abs(right - frames)
        idx = np.where(use_left, i - 1, i)
    else:
        idx = i
    return np.abs(frames - ref[idx]), idx


def analyze_cell(x, pyali_frames, off, p, other_frames=(), loose_frames=()):
    """Per-peak table and counts for one cell trace (spikes positive)."""
    amp, fr, diag = detect_peaks(-np.asarray(x, np.float64), p.detect_median_window,
                                 p.detect_edge_frames, p.threshold_factor)
    dF = diag["dF"]                                                       # x - medfilt(x): spikes positive
    mad = diag["sigma"]
    e = p.detect_edge_frames
    core = dF[e:len(dF) - e]
    sig_r = 1.4826 * float(np.median(np.abs(core - np.median(core))))
    sig_p = mad / 0.7979
    if not (sig_r > 0 and mad > 0):
        return None
    fr = np.asarray(fr, int)
    amp = np.asarray(amp, float)
    kept = keep_mask(fr, amp, p.min_peak_interval)
    kf, ka = fr[kept], amp[kept]
    gap, idx = nearest_gap(fr, kf)
    dip = np.full(len(fr), np.nan)
    for j in np.flatnonzero(~kept):
        if idx[j] < 0:
            continue
        a, b = sorted((fr[j], kf[idx[j]]))
        dip[j] = float(dF[a:b + 1].min()) / min(amp[j], ka[idx[j]])
    pg, _ = nearest_gap(fr, pyali_frames)
    og, _ = nearest_gap(fr, np.asarray(other_frames, int))               # a neighbouring cell's spike
    lg, _ = nearest_gap(fr, np.asarray(loose_frames, int))               # a nearby spike in no cell
    peaks = pd.DataFrame(dict(frame=fr, amp=amp, z_r=amp / sig_r, z_p=amp / sig_p, kept=kept,
                              gap=np.where(kept, 0, gap), dip=dip, off=off[fr],
                              gap_pyali=pg, near_other=og <= MATCH, near_loose=lg <= MATCH))

    # polarity control: the same detector on the un-flipped trace (peaks of -dF)
    camp, cfr, _ = detect_peaks(np.asarray(x, np.float64), p.detect_median_window,
                                p.detect_edge_frames, p.threshold_factor)
    cfr = np.asarray(cfr, int)
    camp = np.asarray(camp, float)
    ckept = keep_mask(cfr, camp, p.min_peak_interval)
    ctrl = pd.DataFrame(dict(frame=cfr, amp=camp, z_r=camp / sig_r, kept=ckept, off=off[cfr]))

    sweep = {}
    for f in FACTORS:
        m, cm = amp >= f * mad, camp >= f * mad
        for iv in INTERVALS:
            sweep[(f, iv)] = (int(keep_mask(fr[m], amp[m], iv).sum()),
                              int(keep_mask(cfr[cm], camp[cm], iv).sum()))

    # pyali's own spikes for this cell: the trace height at that frame (max over +-MATCH frames)
    pz = np.array([dF[max(0, t - MATCH):t + MATCH + 1].max() / sig_r for t in pyali_frames]) \
        if len(pyali_frames) else np.zeros(0)
    tg, _ = nearest_gap(np.asarray(pyali_frames, int), fr)
    return dict(peaks=peaks, ctrl=ctrl, sweep=sweep, sig_r=sig_r, sig_p=sig_p,
                pyali_z=pz, pyali_matched=tg <= MATCH)


def table_counts(cells):
    """Aggregate the per-cell results of one field into the count tables."""
    T = dict(A={}, A_expected={}, A_dip={}, B={}, B_ctrl={}, B_off={}, B_on={}, C={}, D={}, misc={})

    def add(d, k, v=1):
        d[k] = d.get(k, 0) + v

    n_frames_off = n_frames_on = 0
    ratio = []
    for c in cells:
        pk, ct = c["peaks"], c["ctrl"]
        hi = pk.z_r.to_numpy() >= Z_SPLIT
        kept = pk.kept.to_numpy()
        add(T["misc"], "peaks_all", len(pk))
        add(T["misc"], "peaks_kept", int(kept.sum()))
        add(T["misc"], "cells")
        ratio.append(c["sig_p"] / c["sig_r"])
        n_off = int(c["n_off"])
        n_frames_off += n_off
        n_frames_on += int(c["n_valid"]) - n_off
        # A: dropped peaks by gap x height, expected by chance, dipped share
        for g, h, d in zip(pk.gap.to_numpy()[~kept], hi[~kept], pk.dip.to_numpy()[~kept]):
            key = (gap_bin(int(g)), ">=3.7" if h else "<3.7")
            add(T["A"], key)
            add(T["A_dip"], key, int(d < 0.5))
        for hname, sel in ((">=3.7", ct.z_r.to_numpy() >= Z_SPLIT), ("<3.7", ct.z_r.to_numpy() < Z_SPLIT)):
            rate = sel.sum() / max(1, c["n_valid"])                        # noise peaks per frame
            for name, w in GAP_WIDTH.items():
                add(T["A_expected"], (name, hname), float(kept.sum()) * 2 * w * rate)
        # B: kept peaks by height; control; off / on
        for name, lo, hi_ in Z_BINS:
            m = kept & (pk.z_r.to_numpy() >= lo) & (pk.z_r.to_numpy() < hi_)
            add(T["B"], name, int(m.sum()))
            add(T["B_off"], name, int((m & pk.off.to_numpy()).sum()))
            add(T["B_on"], name, int((m & ~pk.off.to_numpy()).sum()))
            cm = ct.kept.to_numpy() & (ct.z_r.to_numpy() >= lo) & (ct.z_r.to_numpy() < hi_)
            add(T["B_ctrl"], name, int(cm.sum()))
        # C: trace peaks >= 3.7 sigma without a pyali spike of this cell within MATCH frames
        gp = pk.gap_pyali.to_numpy()
        add(T["misc"], "peaks_hi", int(hi.sum()))
        add(T["misc"], "peaks_hi_with_pyali", int((hi & (gp <= MATCH)).sum()))
        zr = pk.z_r.to_numpy()
        miss = hi & (gp > MATCH)
        for g, z, no, nl in zip(gp[miss], zr[miss], pk.near_other.to_numpy()[miss],
                                pk.near_loose.to_numpy()[miss]):
            gb = gap_bin(int(g)) if g < 10 ** 6 else ">30 ms"
            add(T["C"], (gb, ">=5" if z >= 5 else "3.7-5"))
            add(T["C"], (gb, "other cell" if no else ("no cell" if nl else "none")))
        z = c["pyali_z"]
        add(T["misc"], "pyali_spikes", len(z))
        add(T["misc"], "pyali_matched_to_trace_peak", int(c["pyali_matched"].sum()))
        for name, lo, hi_ in (("<2", -np.inf, 2.0), ("2-3.2", 2.0, 3.2), ("3.2-3.7", 3.2, 3.7),
                              (">=3.7", 3.7, np.inf)):
            add(T["misc"], f"pyali_z {name}", int(((z >= lo) & (z < hi_)).sum()))
        for k, (r, cc) in c["sweep"].items():
            a = T["D"].setdefault(k, [0, 0])
            a[0] += r
            a[1] += cc
    T["misc"]["frames_off"] = n_frames_off
    T["misc"]["frames_on"] = n_frames_on
    T["misc"]["sigma_p_over_sigma_r"] = [float(np.percentile(ratio, q)) for q in (10, 50, 90)] if ratio else []
    return T


def run_field(args):
    fov_dir, detail_dir = args
    burst = int(re.search(r"burst(\d+)$", fov_dir).group(1))
    R = load_results(fov_dir)
    meta = json.load(open(os.path.join(fov_dir, "fov_metadata.json")))
    p = Params(**{k: v for k, v in meta["params"].items()
                  if k in ("detect_median_window", "detect_edge_frames", "threshold_factor",
                           "min_peak_interval")})
    T = R.traces.shape[1]
    off = np.zeros(T, bool)
    for a, b in meta["params"]["std_ranges"]:
        off[a - 1:b] = True
    n_valid = T - 2 * p.detect_edge_frames
    sp = R.spikes[R.spikes.cell_row >= 0]
    by_cell = sp.groupby("cell_row").frame.apply(lambda s: np.sort(s.to_numpy().astype(int)))
    out = {"spiking": [], "fallback": []}
    rows = []
    # spikes localized within NEAR_PX of each cell centre: another cell's, or assigned to no cell
    from scipy.spatial import cKDTree
    S = R.spikes
    s_rc = np.column_stack([S.row.to_numpy(float), S.col.to_numpy(float)])
    s_fr, s_cell = S.frame.to_numpy().astype(int), S.cell_row.to_numpy().astype(int)
    centers = np.column_stack([R.cells.y_px.to_numpy(float), R.cells.x_px.to_numpy(float)])
    near = cKDTree(s_rc).query_ball_point(centers, NEAR_PX) if len(S) else [[] for _ in centers]
    for i, src in enumerate(R.cells.source.to_numpy()):
        pf = by_cell.get(i, np.zeros(0, int))
        nb = np.asarray(near[i], int)
        other = np.unique(s_fr[nb][(s_cell[nb] >= 0) & (s_cell[nb] != i)])
        loose = np.unique(s_fr[nb][s_cell[nb] < 0])
        c = analyze_cell(R.traces[i], pf, off, p, other, loose)
        if c is None:
            continue
        c["n_valid"], c["n_off"] = n_valid, int(off[p.detect_edge_frames:T - p.detect_edge_frames].sum())
        out["spiking" if src == "spiking" else "fallback"].append(c)
        if detail_dir:
            d = c["peaks"].copy()
            d.insert(0, "cell_row", i)
            d["source"] = src
            rows.append(d)
    if detail_dir and rows:
        pd.concat(rows).to_parquet(os.path.join(detail_dir, f"peaks_burst{burst}.parquet"), index=False)
    # check: cells alone in their region -- trace peaks kept vs the pipeline's own count
    alone = R.cells.region_id.map(R.cells.region_id.value_counts()).to_numpy() == 1
    chk = [(len(by_cell.get(i, ())), int(c["peaks"].kept.sum()))
           for i, c in zip(np.flatnonzero(R.cells.source.to_numpy() == "spiking"), out["spiking"])
           if alone[i]] if len(out["spiking"]) == int((R.cells.source == "spiking").sum()) else []
    res = dict(burst=burst, n_cells=len(R.cells), focus=meta.get("focus_score"),
               tables={k: table_counts(v) for k, v in out.items()},
               check_alone=[int(np.sum([a for a, _ in chk])), int(np.sum([b for _, b in chk])), len(chk)])
    return res


def merge(tabs):
    """Sum count tables over fields."""
    out = {}
    for t in tabs:
        for name, d in t.items():
            o = out.setdefault(name, {})
            for k, v in d.items():
                if k == "sigma_p_over_sigma_r":
                    o.setdefault(k, []).append(v)
                elif isinstance(v, list):
                    cur = o.setdefault(k, [0] * len(v))
                    o[k] = [a + b for a, b in zip(cur, v)]
                else:
                    o[k] = o.get(k, 0) + v
    return out


def fmt_tables(T, label):
    L = [f"### {label}", ""]
    m = T["misc"]
    n_all = max(1, m.get("peaks_all", 0))
    L += [f"{m.get('cells', 0):,} cells, {n_all:,} peaks above threshold, {m.get('peaks_kept', 0):,} kept by "
          f"the 25-frame rule ({100 * m.get('peaks_kept', 0) / n_all:.1f}%).", ""]
    L += ["**A. Peaks dropped by the 25-frame rule**", "",
          "| gap to kept peak | height | dropped | % of all peaks | expected by chance | dip below half |",
          "|---|---|---|---|---|---|"]
    for name, _, _ in GAP_BINS:
        for h in (">=3.7", "<3.7"):
            n = T["A"].get((name, h), 0)
            if name == ">30 ms" and n == 0:
                continue
            ex = T["A_expected"].get((name, h))
            dp = T["A_dip"].get((name, h), 0)
            L.append(f"| {name} | {h}σ | {n:,} | {100 * n / n_all:.2f} | "
                     f"{'' if ex is None else f'{ex:,.0f}'} | {'' if n == 0 else f'{100 * dp / n:.0f}%'} |")
    L += ["", "**B. Kept peaks by height**", "",
          "| height | kept | polarity control | control / kept | per s, stimulus off | per s, other frames |",
          "|---|---|---|---|---|---|"]
    for name, _, _ in Z_BINS:
        n, c = T["B"].get(name, 0), T["B_ctrl"].get(name, 0)
        off = T["B_off"].get(name, 0) / max(1, m["frames_off"]) * 800
        on = T["B_on"].get(name, 0) / max(1, m["frames_on"]) * 800
        L.append(f"| {name}σ | {n:,} | {c:,} | {'' if n == 0 else f'{100 * c / n:.1f}%'} | "
                 f"{off:.3f} | {on:.3f} |")
    hi, hip = m.get("peaks_hi", 0), m.get("peaks_hi_with_pyali", 0)
    L += ["", "**C. Trace peaks ≥3.7σ and pyali's spike table**", "",
          f"{hi:,} trace peaks ≥3.7σ; {hip:,} ({100 * hip / max(1, hi):.1f}%) have a pyali spike of that cell "
          f"within {MATCH} frames. The rest, by gap to the cell's nearest pyali spike:", "",
          "| gap to the cell's nearest pyali spike | 3.7–5σ | ≥5σ | % of peaks ≥3.7σ | same frame as a "
          f"neighbouring cell's spike (within {NEAR_PX:g} px) | same frame as a nearby spike in no cell | "
          "no pyali spike nearby |", "|---|---|---|---|---|---|---|"]
    for name, _, _ in GAP_BINS:
        lo_, hi_ = T["C"].get((name, "3.7-5"), 0), T["C"].get((name, ">=5"), 0)
        n = max(1, lo_ + hi_)
        L.append(f"| {name} | {lo_:,} | {hi_:,} | {100 * (lo_ + hi_) / max(1, hi):.1f} | "
                 + " | ".join(f"{100 * T['C'].get((name, k), 0) / n:.0f}%" for k in ("other cell", "no cell", "none"))
                 + " |")
    ps = max(1, m.get("pyali_spikes", 0))
    L += ["", f"pyali spikes assigned to these cells: {m.get('pyali_spikes', 0):,}; "
          f"{100 * m.get('pyali_matched_to_trace_peak', 0) / ps:.1f}% coincide with a trace peak above threshold. "
          "Height of the trace at pyali's spike frames: "
          + ", ".join(f"{k[8:]}σ {100 * m.get(k, 0) / ps:.1f}%" for k in
                      ("pyali_z <2", "pyali_z 2-3.2", "pyali_z 3.2-3.7", "pyali_z >=3.7")) + ".", ""]
    L += ["**D. Settings sweep** (peaks kept; polarity control as % of kept)", "",
          "| threshold_factor | " + " | ".join(f"interval {iv} ({iv * MS_PER_FRAME:g} ms)" for iv in INTERVALS) + " |",
          "|---|" + "---|" * len(INTERVALS)]
    for f in FACTORS:
        cells = []
        for iv in INTERVALS:
            r, c = T["D"].get((f, iv), [0, 0])
            cells.append(f"{r:,} ({100 * c / max(1, r):.1f}%)")
        L.append(f"| {f:g} ({f * 0.7979:.1f}σ) | " + " | ".join(cells) + " |")
    L.append("")
    return L


def jsonable(T):
    return {name: {(" | ".join(map(str, k)) if isinstance(k, tuple) else str(k)): v for k, v in d.items()}
            for name, d in T.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--well-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detail-bursts", default="43,22,60,57,48,28")
    ap.add_argument("--only-detail", action="store_true", help="skip the rest of the well")
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    detail = [int(b) for b in a.detail_bursts.split(",") if b]
    dirs = sorted(glob.glob(os.path.join(a.well_dir, "*__burst*")),
                  key=lambda d: int(re.search(r"burst(\d+)$", d).group(1)))
    jobs = []
    for d in dirs:
        b = int(re.search(r"burst(\d+)$", d).group(1))
        if a.only_detail and b not in detail:
            continue
        jobs.append((d, a.out if b in detail else None))
    with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
        res = list(ex.map(run_field, jobs))
    res.sort(key=lambda r: r["burst"])

    L = ["# F1 test 2: spike detection on the existing cell traces", "",
         f"Source: `{a.well_dir}` ({len(res)} fields). Heights in robust σ unless stated. "
         "One frame is 1.25 ms.", ""]
    well = merge([r["tables"]["spiking"] for r in res])
    ratios = np.array(well["misc"].pop("sigma_p_over_sigma_r"))
    well["misc"]["sigma_p_over_sigma_r"] = []
    L += fmt_tables(well, f"Whole well, spiking cells ({len(res)} fields)")
    L += [f"Pipeline noise unit over robust σ, per cell (field medians): {np.median(ratios[:, 1]):.2f} "
          f"(10th–90th percentile within a field: {np.median(ratios[:, 0]):.2f}–{np.median(ratios[:, 2]):.2f}).", ""]
    fb = merge([r["tables"]["fallback"] for r in res])
    fb["misc"].pop("sigma_p_over_sigma_r", None)
    fb["misc"]["sigma_p_over_sigma_r"] = []
    L += fmt_tables(fb, f"Whole well, fallback cells (unclustered / no_ap / no_com)")
    a_sum = sum(r["check_alone"][0] for r in res)
    b_sum = sum(r["check_alone"][1] for r in res)
    n_chk = sum(r["check_alone"][2] for r in res)
    L += ["### Check", "",
          f"Cells alone in their region ({n_chk:,}): pyali assigned {a_sum:,} spikes; the trace detector at the "
          f"production settings keeps {b_sum:,} ({100 * b_sum / max(1, a_sum):.1f}%).", ""]
    for r in res:
        if r["burst"] in detail:
            L += fmt_tables(r["tables"]["spiking"],
                            f"Burst {r['burst']} (focus {r['focus']:.5f}, {r['n_cells']:,} cells), spiking cells")
    open(os.path.join(a.out, "trace_spikes_report.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(well_dir=a.well_dir,
                   well_spiking=jsonable(well), well_fallback=jsonable(fb),
                   fields=[dict(burst=r["burst"], focus=r["focus"], n_cells=r["n_cells"],
                                check_alone=r["check_alone"],
                                spiking=jsonable(r["tables"]["spiking"]),
                                fallback=jsonable(r["tables"]["fallback"])) for r in res]),
              open(os.path.join(a.out, "trace_spikes_tables.json"), "w"), indent=1)
    print("\n".join(L[:70]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
