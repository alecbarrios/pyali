#!/usr/bin/env python3
"""Cycle G1: checks on a featurized well before the plate run (the pilot's gate).

    python g1_pilot_report.py --well-dir <TraceAnalysis/Well_C3> --run-dir <TraceAnalysis/_runs>
        --inventory <inventory.csv> --plate 3 --well C3 --out <report dir>
        [--f1-peaks <dir with peaks_burst*.parquet>] [--alt-well-dir <Well_C3 made with --baseline package-rule>]
        [--rerun <fields scratch dir of one field>]

Writes ``pilot_report.md``, ``pilot_tables.json``, ``qc_by_field.csv``, ``pilot_summary.png`` and
``cells_sheet.png`` to ``--out``. Checks:

* every field completed; a fresh run of one field equals the saved one (``--rerun``);
* share of cells passing QC per field and each failure reason, against the field's focus score;
* agreement of the detected spikes with the trace-level peaks of cycle F1 (``--f1-peaks``):
  F1 peaks of at least 5 robust sigma found within 2 frames, and detected spikes that coincide
  with any F1 threshold-crossing peak;
* spike counts per stimulus epoch (do they rise with the step level?), ramp recruitment and the
  rheobase columns;
* spikes in the first frames after each step onset (a step edge can pass the matched filter);
* share of missing values per feature;
* the effect of the baseline windows (``--alt-well-dir``): pyali's own windows against windows
  built by the package's rule from the recorded epochs, on the fields both runs contain;
* the recorded protocol against the constants of the package's
  ``make_protocol_double_ramp_800Hz.m`` (typed in below for this comparison only).

The pass/fail thresholds of the gate are set here (``GATE``); they are this script's choice.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)

GATE = dict(min_recall_f1_5sigma=0.80, min_g1_on_f1_peak=0.80)
HEIGHT_BINS = [(5, 6), (6, 7), (7, 8), (8, 10), (10, 99)]
# make_protocol_double_ramp_800Hz.m:172-207 (1-based frames, level as a fraction of full scale)
MATLAB_PROTOCOL = [("step_1", 800, 1199, 0.25), ("step_2", 1600, 1999, 0.55), ("step_3", 2400, 2799, 0.75),
                   ("step_4", 3200, 3599, 1.0), ("ramp_1", 4000, 5599, 1 / 3), ("ramp_2", 6000, 7599, 1.0)]
MATLAB_BASELINE = [(50, 799), (1550, 1599), (2350, 2399), (3150, 3199), (3950, 3999), (5950, 5999), (8200, 8379)]
INK, MUTED, BLUE, ORANGE, GREEN = "#1f1f1f", "#6b6b6b", "#257de0", "#f47230", "#00b894"
QC_FLAGS = ["qc_exp_fit_fail", "qc_normalization_fail", "qc_residual_drift_fail", "qc_abnormal_SNR",
            "qc_analysis_fail", "qc_low_step_SNR", "qc_low_spike_SNR", "qc_no_STA_spike", "qc_no_detected_spike",
            "qc_mixed_trace", "qc_spike_shape_unavailable", "qc_STA_onset_fail"]


def load_well(d):
    out = dict(features=pd.read_parquet(os.path.join(d, "features.parquet")),
               cells=pd.read_parquet(os.path.join(d, "cells_analysis.parquet")),
               events=pd.read_parquet(os.path.join(d, "spike_events.parquet")),
               epochs=pd.read_parquet(os.path.join(d, "stimulus_epochs.parquet")),
               meta=json.load(open(os.path.join(d, "analysis_metadata.json"))))
    return out


def match_within(a, b, tol):
    """For sorted int arrays: mask over ``a`` of entries with an entry of ``b`` within ``tol``."""
    if a.size == 0 or b.size == 0:
        return np.zeros(a.size, bool)
    j = np.searchsorted(b, a)
    lo = np.abs(a - b[np.clip(j - 1, 0, b.size - 1)])
    hi = np.abs(b[np.clip(j, 0, b.size - 1)] - a)
    return np.minimum(lo, hi) <= tol


def pct(x):
    return f"{100 * x:.1f}%"


def md_table(df, floatfmt=3):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{floatfmt}g}")
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    L = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    L += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(L)


def per_epoch_counts(W):
    """Spike count per cell and stimulus epoch (cells x epochs DataFrame), from the spike events."""
    ep = W["epochs"]
    one = ep[ep.fov_name == ep.fov_name.iloc[0]]
    stim = one[one.epoch_type.isin(["step", "ramp"])]
    ev = W["events"]
    frames = ev.spike_frames.to_numpy().astype(int)
    out = {}
    for e in stim.itertuples():
        m = (frames >= e.start_frame) & (frames <= e.end_frame)
        out[e.epoch_name] = ev.cell_id[m].value_counts()
    C = pd.DataFrame(out).reindex(W["cells"].cell_id).fillna(0).astype(int)
    return C, stim


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--well-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--plate", required=True)
    ap.add_argument("--well", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--f1-peaks", default="")
    ap.add_argument("--alt-well-dir", default="")
    ap.add_argument("--rerun", default="", help="scratch folder of one field (from featurize_plate --work) to re-run and compare")
    ap.add_argument("--s3-mount", default="/mnt/s3ab")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    T, L, gate = {}, [], []

    W = load_well(a.well_dir)
    cells, feat, ev = W["cells"], W["features"], W["events"]
    inv = pd.read_csv(a.inventory, dtype=str, keep_default_na=False)
    inv = inv[(inv.plate == str(a.plate)) & (inv.well == a.well) & (inv.pyali_status == "done")].copy()
    inv["fov"] = inv.fov.astype(int)
    inv["focus"] = pd.to_numeric(inv.focus, errors="coerce")
    run_csv = glob.glob(os.path.join(a.run_dir, "featurize_fields_*.csv"))
    run_json = glob.glob(os.path.join(a.run_dir, "featurize_run_*.json"))
    fields = pd.concat([pd.read_csv(f) for f in run_csv], ignore_index=True)
    fields = fields[fields.well == a.well]
    run = json.load(open(run_json[0])) if run_json else {}

    L += [f"# G1 pilot: features for plate {a.plate} well {a.well}", "",
          f"Outputs checked: `{a.well_dir}`. Code: `pyali.features` at commit `{W['meta'].get('pyali_features_git', '')[:7]}`; "
          f"baseline windows from: {W['meta'].get('baseline_windows_from')}.", ""]

    # ---- 1. completion ---- #
    n_ok = int((fields.status != "FAILED").sum())
    ok = n_ok == len(inv) and len(fields) == len(inv)
    gate.append(("every field completes", ok, f"{n_ok} of {len(inv)} fields"))
    T["completion"] = dict(fields=len(inv), ok=n_ok, cells=int(len(cells)), spikes=int(len(ev)),
                           minutes=run.get("minutes"), jobs=run.get("jobs"),
                           field_seconds_median=float(fields.seconds.median()), field_seconds_max=float(fields.seconds.max()))
    L += ["## 1. Completion", "",
          f"- {n_ok} of {len(inv)} fields completed; {len(cells):,} cells, {len(ev):,} spikes.",
          f"- Run time: {run.get('minutes')} min with {run.get('jobs')} fields at a time "
          f"(per field: median {fields.seconds.median():.0f} s, longest {fields.seconds.max():.0f} s).",
          f"- Distinct recorded stimulus protocols in the well: {W['meta'].get('n_distinct_stimulus_protocols')}.", ""]

    # ---- re-run ---- #
    if a.rerun:
        from pyali.features import io as fio
        from pyali.features.pipeline import featurize_fov
        name = os.path.basename(a.rerun.rstrip("/"))
        row = inv[inv.fov_name == name].iloc[0]
        to_local = lambda u: os.path.join(a.s3_mount, u[5:].split("/", 1)[1])        # noqa: E731
        fresh = featurize_fov(to_local(row.out_s3_dir).rstrip("/"), to_local(row.raw_output_data_mat))
        same = {}
        for k in fio.FOV_TABLES:
            old = pd.read_parquet(os.path.join(a.rerun, k + ".parquet"))
            same[k] = bool(old.equals(fresh[k].reset_index(drop=True)))
        same["waveforms"] = bool(np.array_equal(np.load(os.path.join(a.rerun, "waveforms.npy")), fresh["waveforms"], equal_nan=True))
        same["normalized"] = bool(np.array_equal(np.load(os.path.join(a.rerun, "normalized.npy")), fresh["normalized"], equal_nan=True))
        ok = all(same.values())
        gate.append(("a re-run of one field is identical", ok, name))
        T["rerun"] = dict(field=name, identical=same)
        L += [f"- Re-run of `{name}`: " + ("identical in every table and array." if ok else f"DIFFERS: {same}"), ""]

    # ---- 2. QC per field ---- #
    g = cells.groupby("fov")
    q = pd.DataFrame(dict(n_cells=g.size(), qc_pass=g.qc_pass.mean()))
    for c in QC_FLAGS:
        q[c] = g[c].mean()
    q["spikes_per_cell"] = g.n_spikes.mean()
    q["cells_with_spikes"] = g.n_spikes.apply(lambda s: (s > 0).mean())
    q = q.reset_index().merge(inv[["fov", "fov_name", "focus", "suspect_defocus"]], on="fov", how="left")
    q.to_csv(os.path.join(a.out, "qc_by_field.csv"), index=False)
    infocus = q[q.suspect_defocus != "True"]
    zero = infocus[infocus.qc_pass == 0]
    gate.append(("no in-focus field with zero cells passing QC", len(zero) == 0, f"{len(zero)} such fields"))
    overall = {c: float(cells[c].mean()) for c in ["qc_pass"] + QC_FLAGS}
    T["qc"] = dict(overall=overall, per_field_pass=dict(min=float(q.qc_pass.min()), median=float(q.qc_pass.median()),
                                                      max=float(q.qc_pass.max())),
                   n_suspect_defocus_fields=int((q.suspect_defocus == "True").sum()))
    q["focus_group"] = pd.qcut(q.focus, 3, labels=["lowest third", "middle third", "highest third"])
    by = q.groupby("focus_group", observed=True).agg(fields=("fov", "size"), focus_median=("focus", "median"),
                                                     cells=("n_cells", "sum"), qc_pass=("qc_pass", "median"),
                                                     cells_with_spikes=("cells_with_spikes", "median"),
                                                     spikes_per_cell=("spikes_per_cell", "median"),
                                                     drift_fail=("qc_residual_drift_fail", "median"),
                                                     abnormal_SNR=("qc_abnormal_SNR", "median"),
                                                     no_spike=("qc_no_detected_spike", "median")).reset_index()
    L += ["## 2. QC", "",
          f"`qc_pass` (the package's rule: no fit, normalization or drift failure, SNR not abnormal, input valid) "
          f"holds for {pct(overall['qc_pass'])} of cells; per field {pct(q.qc_pass.min())} to {pct(q.qc_pass.max())}, "
          f"median {pct(q.qc_pass.median())}.", "",
          "Share of cells with each flag (whole well):", "",
          md_table(pd.DataFrame(dict(flag=list(overall), share=[pct(v) for v in overall.values()]))), "",
          "By focus score of the field (medians over fields):", "", md_table(by), "",
          "`qc_low_step_SNR` and `qc_low_spike_SNR` are reported by the package but are not part of `qc_pass`. "
          "Per-field values: `qc_by_field.csv`.", ""]

    # ---- 3. agreement with F1 trace-level peaks ---- #
    if a.f1_peaks:
        rows = []
        height = {b: {True: [0, 0], False: [0, 0]} for b in HEIGHT_BINS}
        for f in sorted(glob.glob(os.path.join(a.f1_peaks, "peaks_burst*.parquet"))):
            burst = int(os.path.basename(f)[len("peaks_burst"):-len(".parquet")])
            pk = pd.read_parquet(f)
            cf = cells[cells.fov == burst].reset_index(drop=True)
            if not len(cf):
                continue
            evf = ev[ev.cell_id.isin(cf.cell_id)]
            by_cell = {cid: np.sort(grp.spike_frames.to_numpy().astype(int) - 1) for cid, grp in evf.groupby("cell_id")}
            n5 = hit5 = n_g1 = on_any = n37 = hit37 = 0
            for r, grp in pk.groupby("cell_row"):
                if r >= len(cf) or not cf.qc_pass[r]:
                    continue
                g1 = by_cell.get(cf.cell_id[r], np.zeros(0, int))
                fr = np.sort(grp.frame.to_numpy().astype(int))
                strong = np.sort(grp.frame[grp.z_r >= 5].to_numpy().astype(int))
                mid = np.sort(grp.frame[(grp.z_r >= 3.7) & (grp.z_r < 5)].to_numpy().astype(int))
                n5 += strong.size
                hit5 += int(match_within(strong, g1, 2).sum())
                n37 += mid.size
                hit37 += int(match_within(mid, g1, 2).sum())
                n_g1 += g1.size
                on_any += int(match_within(g1, fr, 2).sum())
                kern = bool(cf.STA_kernel_available[r])
                for lo, hi in HEIGHT_BINS:
                    sel = np.sort(grp.frame[(grp.z_r >= lo) & (grp.z_r < hi)].to_numpy().astype(int))
                    height[(lo, hi)][kern][0] += sel.size
                    height[(lo, hi)][kern][1] += int(match_within(sel, g1, 2).sum())
            rows.append(dict(burst=burst, qc_pass_cells=int(cf.qc_pass.sum()), f1_peaks_5sigma=n5,
                             found=hit5 / max(n5, 1), f1_peaks_3p7_to_5=n37, found_3p7_to_5=hit37 / max(n37, 1),
                             g1_spikes=n_g1, on_an_f1_peak=on_any / max(n_g1, 1)))
        A = pd.DataFrame(rows)
        Hb = pd.DataFrame([dict(f1_peak_height=f"{lo}-{hi}" if hi < 99 else f"{lo}+", **{
            k: v for k, v in dict(f1_peaks=sum(x[0] for x in height[(lo, hi)].values()),
                                  found=sum(x[1] for x in height[(lo, hi)].values()) / max(sum(x[0] for x in height[(lo, hi)].values()), 1),
                                  cells_with_own_kernel=height[(lo, hi)][True][1] / max(height[(lo, hi)][True][0], 1),
                                  cells_without=height[(lo, hi)][False][1] / max(height[(lo, hi)][False][0], 1)).items()})
                           for lo, hi in HEIGHT_BINS])
        tot = dict(recall5=float((A.found * A.f1_peaks_5sigma).sum() / max(A.f1_peaks_5sigma.sum(), 1)),
                   recall37=float((A.found_3p7_to_5 * A.f1_peaks_3p7_to_5).sum() / max(A.f1_peaks_3p7_to_5.sum(), 1)),
                   on_f1=float((A.on_an_f1_peak * A.g1_spikes).sum() / max(A.g1_spikes.sum(), 1)))
        gate.append((f"F1 peaks of 5 sigma or more are found (at least {pct(GATE['min_recall_f1_5sigma'])})",
                     tot["recall5"] >= GATE["min_recall_f1_5sigma"], pct(tot["recall5"])))
        gate.append((f"detected spikes sit on an F1 peak (at least {pct(GATE['min_g1_on_f1_peak'])})",
                     tot["on_f1"] >= GATE["min_g1_on_f1_peak"], pct(tot["on_f1"])))
        T["f1_agreement"] = dict(total=tot, per_field=A.to_dict("records"), by_height=Hb.to_dict("records"))
        L += ["## 3. Agreement with the trace-level peaks of cycle F1", "",
              "F1 ran pyali's own detector (32-frame median, 4 x mean absolute deviation) on the same traces. For cells "
              "passing QC here, on the six F1 fields, matching within 2 frames:", "", md_table(A), "",
              f"- F1 peaks of 5 robust sigma or more that have a detected spike: {pct(tot['recall5'])}.",
              f"- F1 peaks of 3.7 to 5 sigma that have a detected spike: {pct(tot['recall37'])}.",
              f"- Detected spikes that coincide with an F1 threshold-crossing peak: {pct(tot['on_f1'])}.", "",
              "The same F1 peaks by height (robust sigma), and by whether the cell has its own spike kernel. The package's "
              "threshold is 6 sigma of the matched-filtered trace; a cell with no isolated spike of 8 sigma has no kernel "
              "of its own and is thresholded at 6 sigma of the high-passed trace:", "", md_table(Hb), ""]

    # ---- 4. firing against stimulus ---- #
    C, stim = per_epoch_counts(W)
    passing = cells.qc_pass.to_numpy()
    active = passing & (cells.n_spikes.to_numpy() >= 5)
    steps = [e for e in stim.epoch_name if e.startswith("step")]
    ramps = [e for e in stim.epoch_name if e.startswith("ramp")]
    Ca = C[active]
    st = pd.DataFrame(dict(epoch=stim.epoch_name.to_numpy(), level=stim.level.round(3).to_numpy(),
                           frames=(stim.end_frame - stim.start_frame + 1).to_numpy().astype(int),
                           mean_spikes=[Ca[e].mean() for e in stim.epoch_name],
                           median_spikes=[Ca[e].median() for e in stim.epoch_name],
                           cells_firing=[float((Ca[e] > 0).mean()) for e in stim.epoch_name]))
    st["mean_rate_Hz"] = st.mean_spikes / (st.frames / 800.0)
    step_means = [Ca[e].mean() for e in steps]
    monotone = all(b >= a_ for a_, b in zip(step_means, step_means[1:]))
    gate.append(("mean spike count rises with step level", monotone, " -> ".join(f"{m:.2f}" for m in step_means)))
    fa = feat[active]
    rh = {}
    both = fa[["rheobase_ms_ramp_1", "rheobase_ms_ramp_2"]].dropna()
    for r in ramps:
        rh[r] = dict(cells_firing=float(fa[f"rheobase_ms_{r}"].notna().mean()),
                     median_ms=float(fa[f"rheobase_ms_{r}"].median()),
                     median_stim_frac=float(fa[f"rheobase_stim_frac_{r}"].median()))
    paired = dict(n=int(len(both)), ramp1_earlier=float((both.rheobase_ms_ramp_1 < both.rheobase_ms_ramp_2).mean()) if len(both) else np.nan,
                  median_frac_ramp_1=float(fa.loc[both.index, "rheobase_stim_frac_ramp_1"].median()) if len(both) else np.nan,
                  median_frac_ramp_2=float(fa.loc[both.index, "rheobase_stim_frac_ramp_2"].median()) if len(both) else np.nan)
    ok = rh[ramps[0]]["cells_firing"] >= rh[ramps[1]]["cells_firing"] and (not len(both) or paired["ramp1_earlier"] > 0.5)
    gate.append(("the larger ramp recruits more cells, and earlier", ok,
                 f"{pct(rh[ramps[0]]['cells_firing'])} vs {pct(rh[ramps[1]]['cells_firing'])} of active cells fire; "
                 f"ramp 1 earlier in {pct(paired['ramp1_earlier'])} of cells firing in both"))
    T["stimulus_response"] = dict(n_active_cells=int(active.sum()), epochs=st.to_dict("records"), rheobase=rh, paired=paired)
    L += ["## 4. Firing against the stimulus", "",
          f"Cells passing QC with at least 5 spikes: {int(active.sum()):,} of {len(cells):,}.", "", md_table(st), "",
          "Rheobase (added columns), same cells:", "",
          md_table(pd.DataFrame([dict(ramp=r, **v) for r, v in rh.items()])), "",
          f"- Among the {paired['n']:,} cells firing in both ramps, ramp 1 reaches the first spike earlier in "
          f"{pct(paired['ramp1_earlier'])}; median stimulus level at the first spike {paired['median_frac_ramp_1']:.3f} "
          f"(ramp 1) and {paired['median_frac_ramp_2']:.3f} (ramp 2).", ""]

    # ---- 5. spikes at step onsets ---- #
    frames = ev.spike_frames.to_numpy().astype(int)
    pass_ids = set(cells.cell_id[passing])
    evp = frames[ev.cell_id.isin(pass_ids).to_numpy()]
    rows = []
    for e in stim[stim.epoch_type == "step"].itertuples():
        at = int(((evp >= e.start_frame) & (evp <= e.start_frame + 2)).sum())
        rest = int(((evp >= e.start_frame + 40) & (evp <= e.end_frame)).sum())
        per3 = rest / ((e.end_frame - e.start_frame - 39) / 3.0)
        rows.append(dict(epoch=e.epoch_name, spikes_in_first_3_frames=at, expected_from_rest_of_step=per3,
                         ratio=at / per3 if per3 else np.nan))
    O = pd.DataFrame(rows)
    T["step_onset"] = O.to_dict("records")
    L += ["## 5. Spikes in the first three frames of each step", "",
          "A step edge passes the high-pass filter for one frame; on a synthetic cell with an instantaneous plateau it "
          "was detected as a spike. Count in real data against the count expected from the rest of the step (frames 41 on):",
          "", md_table(O), ""]

    # ---- 6. missing values ---- #
    fcols = [c for c in feat.columns if c not in ("cell_id", "VMAP_ratio", "weighted_brightness")]
    na_all = feat[fcols].isna().mean()
    na_act = feat.loc[active, fcols].isna().mean()
    all_empty = [c for c in fcols if na_all[c] == 1.0]
    gate.append(("no feature is empty for every cell", not all_empty, f"{len(all_empty)} empty: {all_empty[:5]}"))

    def family(c):
        for k in ("AP_count_bin", "AP_STA", "rheobase", "first_spike_delay", "first_second_ISI", "penultimate_last_ISI",
                  "last_spike_delay", "frequency_time", "max_spike_rate", "pause", "step_height", "ramp_area", "decay_tau"):
            if c.startswith(k):
                return k
        if "_slope_" in c or "_intercept_" in c:
            return "AP adaptation fits"
        return "AP whole-trace shape" if c.startswith("AP_") else c
    fam = pd.DataFrame(dict(feature=fcols, family=[family(c) for c in fcols], all_cells=na_all.to_numpy(), active=na_act.to_numpy()))
    F = fam.groupby("family", sort=False).agg(columns=("feature", "size"), missing_all_cells=("all_cells", "median"),
                                              missing_active_cells=("active", "median"),
                                              most_missing_active=("active", "max")).reset_index()
    T["missing"] = dict(families=F.to_dict("records"), all_empty=all_empty, VMAP_ratio_missing=float(feat.VMAP_ratio.isna().mean()))
    L += ["## 6. Missing values", "",
          "Median share of missing values per feature family, over all cells and over active cells (QC pass, 5 or more spikes):",
          "", md_table(F), "",
          f"`VMAP_ratio` is empty for every cell by design (no reference frames in these movies). "
          f"Other features empty for every cell: {all_empty or 'none'}.", ""]

    # ---- 7. headline feature values ---- #
    head = ["AP_n_spikes", "AP_height_median", "AP_width50_median_ms", "AP_AHP_median", "AP_STA_width_ms",
            "max_spike_rate_step_4_Hz", "first_spike_delay_step_4_ms", "step_height_step_4", "decay_tau_step_4_ms",
            "rheobase_ms_ramp_1", "rheobase_stim_frac_ramp_1"]
    H = pd.DataFrame([dict(feature=c, **{f"p{p}": float(np.nanpercentile(fa[c].astype(float), p)) for p in (5, 25, 50, 75, 95)})
                      for c in head])
    T["feature_percentiles_active"] = H.to_dict("records")
    L += ["## 7. Feature values (active cells; percentiles)", "", md_table(H), ""]

    # ---- 8. baseline windows ---- #
    if a.alt_well_dir:
        V = load_well(a.alt_well_dir)
        ids = set(V["cells"].cell_id)
        c0 = cells[cells.cell_id.isin(ids)].set_index("cell_id")
        c1 = V["cells"].set_index("cell_id").loc[c0.index]
        e0 = ev[ev.cell_id.isin(ids)]
        s0 = set(zip(e0.cell_id, e0.spike_frames))
        s1 = set(zip(V["events"].cell_id, V["events"].spike_frames))
        both_pass = (c0.qc_pass & c1.qc_pass).to_numpy()
        B = pd.DataFrame([
            dict(measure="cells", pyali_windows=len(c0), package_rule_windows=len(c1)),
            dict(measure="qc_pass", pyali_windows=pct(c0.qc_pass.mean()), package_rule_windows=pct(c1.qc_pass.mean())),
            dict(measure="residual drift failures", pyali_windows=int(c0.qc_residual_drift_fail.sum()),
                 package_rule_windows=int(c1.qc_residual_drift_fail.sum())),
            dict(measure="abnormal SNR", pyali_windows=int(c0.qc_abnormal_SNR.sum()), package_rule_windows=int(c1.qc_abnormal_SNR.sum())),
            dict(measure="median noise_std", pyali_windows=float(c0.noise_std.median()), package_rule_windows=float(c1.noise_std.median())),
            dict(measure="median residual drift range", pyali_windows=float(c0.residual_drift_range.median()),
                 package_rule_windows=float(c1.residual_drift_range.median())),
            dict(measure="spikes", pyali_windows=len(s0), package_rule_windows=len(s1)),
            dict(measure="spikes per cell (mean)", pyali_windows=float(c0.n_spikes.mean()), package_rule_windows=float(c1.n_spikes.mean())),
        ])
        common = len(s0 & s1)
        ratio = (c1.noise_std / c0.noise_std).to_numpy()[both_pass]
        dn = (c1.n_spikes.astype(float) - c0.n_spikes.astype(float)).to_numpy()[both_pass]
        T["baseline_windows"] = dict(table=B.astype(str).to_dict("records"), spikes_in_both=common,
                                     share_of_pyali_spikes_in_both=common / max(len(s0), 1),
                                     share_of_rule_spikes_in_both=common / max(len(s1), 1),
                                     noise_ratio_percentiles=[float(np.nanpercentile(ratio, p)) for p in (5, 50, 95)],
                                     cells_same_spike_count=float((dn == 0).mean()),
                                     fields=sorted(set(V["cells"].fov.astype(int))))
        L += ["## 8. Effect of the baseline windows", "",
              f"Fields {sorted(set(V['cells'].fov.astype(int)))}, analysed twice: with pyali's five windows (production) "
              f"and with seven windows built by the package's rule from the recorded epochs "
              f"({[(int(x[0]), int(x[1])) for x in V['meta']['fields'][0]['baseline_windows']]}).", "", md_table(B), "",
              f"- Spikes found at the same cell and frame in both: {common:,} "
              f"({pct(common / max(len(s0), 1))} of the production run's, {pct(common / max(len(s1), 1))} of the other's).",
              f"- Noise ratio (package rule / pyali windows) over cells passing in both: 5th, 50th, 95th percentile "
              f"{np.nanpercentile(ratio, 5):.3f}, {np.nanpercentile(ratio, 50):.3f}, {np.nanpercentile(ratio, 95):.3f}.",
              f"- Cells with the same spike count in both: {pct((dn == 0).mean())}.", ""]

    # ---- 9. recorded protocol against the package's constants ---- #
    ep = W["epochs"]
    one = ep[(ep.fov_name == ep.fov_name.iloc[0]) & ep.epoch_type.isin(["step", "ramp"])]
    P = pd.DataFrame([dict(epoch=r.epoch_name, recorded_frames=f"{r.start_frame}-{r.end_frame}", recorded_level=round(r.level, 3),
                           matlab_frames=f"{m[1]}-{m[2]}", matlab_level=round(m[3], 3),
                           frames_agree=(r.start_frame, r.end_frame) == (m[1], m[2]),
                           level_agrees=abs(r.level - m[3]) < 0.01)
                      for r, m in zip(one.itertuples(), MATLAB_PROTOCOL)])
    bw = W["meta"]["fields"][0]["baseline_windows"]
    T["protocol_crosscheck"] = dict(epochs=P.to_dict("records"), baseline_used=bw, matlab_baseline=MATLAB_BASELINE)
    L += ["## 9. Recorded protocol against the package's constants", "",
          "For reference only; the analysis uses the recorded column.", "", md_table(P), "",
          f"- Baseline windows used (pyali `std_ranges`): {[tuple(x) for x in bw]}.",
          f"- Baseline windows in the package's protocol file: {MATLAB_BASELINE}.", ""]

    # ---- figures ---- #
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150)
    susp = q.suspect_defocus == "True"
    ax[0].scatter(q.focus[~susp] * 1e3, q.qc_pass[~susp] * 100, s=26, color=BLUE, edgecolor="white", lw=0.6, label="field")
    ax[0].scatter(q.focus[susp] * 1e3, q.qc_pass[susp] * 100, s=34, color=ORANGE, marker="s", edgecolor="white", lw=0.6,
                  label="field flagged as possibly defocused")
    ax[0].set_xlabel("focus score of the field (x 1e-3)"), ax[0].set_ylabel("cells passing QC (%)")
    ax[0].set_title("QC pass share per field", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].scatter(q.focus[~susp] * 1e3, q.cells_with_spikes[~susp] * 100, s=26, color=BLUE, edgecolor="white", lw=0.6)
    ax[1].scatter(q.focus[susp] * 1e3, q.cells_with_spikes[susp] * 100, s=34, color=ORANGE, marker="s", edgecolor="white", lw=0.6)
    ax[1].set_xlabel("focus score of the field (x 1e-3)"), ax[1].set_ylabel("cells with at least one detected spike (%)")
    ax[1].set_title("Cells with spikes per field", loc="left", fontsize=10)
    x = np.arange(len(st))
    ax[2].bar(x, st.mean_rate_Hz, width=0.62, color=BLUE)
    for xi, (r, lv) in enumerate(zip(st.mean_rate_Hz, st.level)):
        ax[2].text(xi, r, f"{r:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax[2].set_xticks(x), ax[2].set_xticklabels([f"{e}\n{lv:.0%}" for e, lv in zip(st.epoch, st.level)], fontsize=8)
    ax[2].set_ylabel("mean firing rate in the epoch (Hz)")
    ax[2].set_title(f"Firing by stimulus epoch ({int(active.sum()):,} active cells)", loc="left", fontsize=10)
    for b in ax:
        for s in ("top", "right"):
            b.spines[s].set_visible(False)
        b.tick_params(labelsize=8, colors=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "pilot_summary.png"))
    plt.close(fig)

    # sheet: 12 cells across the spike-count distribution of cells passing QC with at least one spike
    import h5py
    pool = cells[passing & (cells.n_spikes.to_numpy() > 0)].sort_values("n_spikes", kind="stable")
    picks = pool.iloc[np.unique(np.round(np.linspace(0.04, 0.99, 12) * (len(pool) - 1)).astype(int))]
    stim_all = ep[ep.fov_name == ep.fov_name.iloc[0]]
    fig = plt.figure(figsize=(17, 1.75 * len(picks) + 0.8), dpi=140)
    gs = fig.add_gridspec(len(picks), 3, width_ratios=[5.2, 2.2, 1.0], hspace=0.75, wspace=0.12,
                          left=0.045, right=0.99, top=1 - 0.75 / (1.75 * len(picks) + 0.8), bottom=0.035)
    with h5py.File(os.path.join(a.well_dir, "processed_signals.h5"), "r") as h, \
            h5py.File(os.path.join(a.well_dir, "spike_waveforms.h5"), "r") as hw:
        for r, c in enumerate(picks.itertuples()):
            tr = h["traces/normalized"][:, c.analysis_row - 1]
            sp = ev.spike_frames.to_numpy()[c.spike_start_idx - 1:c.spike_end_idx].astype(int)
            fr = feat.iloc[c.analysis_row - 1]
            t = np.arange(tr.size) / 800.0
            s4 = stim_all[stim_all.epoch_name == "step_4"].iloc[0]
            for col, (lo, hi) in enumerate(((0, tr.size), (int(s4.start_frame) - 60, int(s4.end_frame) + 60))):
                axx = fig.add_subplot(gs[r, col])
                for e in stim_all[stim_all.epoch_type.isin(["step", "ramp"])].itertuples():
                    axx.axvspan((e.start_frame - 1) / 800.0, e.end_frame / 800.0, color="#dbe9fb", lw=0)
                axx.plot(t[lo:hi], tr[lo:hi], color=INK, lw=0.5)
                top = float(np.nanmax(tr)) * 1.12 + 1e-3
                m = sp[(sp > lo) & (sp <= hi)]
                axx.vlines((m - 1) / 800.0, top * 0.94, top, color=ORANGE, lw=0.8)
                axx.set_xlim(lo / 800.0, hi / 800.0)
                axx.set_ylim(float(np.nanmin(tr)) - 0.005, top)
                axx.tick_params(labelsize=7, colors=MUTED)
                for s in ("top", "right"):
                    axx.spines[s].set_visible(False)
                if col == 0:
                    axx.set_title(
                        f"{c.cell_id}   spikes {c.n_spikes}   SNR spike {c.SNR_spike:.1f}   height {fr.AP_height_median:.3f}   "
                        f"half-width {fr.AP_width50_median_ms:.2f} ms   peak rate step 4 {fr.max_spike_rate_step_4_Hz:.0f} Hz   "
                        f"rheobase ramp 1 {fr.rheobase_ms_ramp_1:.0f} ms at {fr.rheobase_stim_frac_ramp_1:.2f} of full stimulus",
                        fontsize=8, loc="left", color=INK)
                    axx.set_ylabel("-dF/F0", fontsize=7.5, color=INK)
                if r == len(picks) - 1:
                    axx.set_xlabel("time (s)" if col == 0 else "time (s), around step 4", fontsize=8)
            axw = fig.add_subplot(gs[r, 2])
            wv = hw["waveforms"][:, c.spike_start_idx - 1:c.spike_end_idx].T
            wv = wv[np.isfinite(wv).all(axis=1)]
            if len(wv):
                axw.plot((np.arange(51) - 20) * 1.25, np.median(wv, axis=0), color=BLUE, lw=1.3)
            axw.tick_params(labelsize=7, colors=MUTED)
            for s in ("top", "right"):
                axw.spines[s].set_visible(False)
            if r == len(picks) - 1:
                axw.set_xlabel("ms from peak", fontsize=8)
    fig.suptitle("Twelve cells across the spike-count distribution (QC pass, at least one spike). Shaded: stimulus on. "
                 "Orange ticks: detected spikes. Right: median spike waveform.", fontsize=9.5, x=0.045, ha="left", color=INK)
    fig.savefig(os.path.join(a.out, "cells_sheet.png"))
    plt.close(fig)

    # ---- gate ---- #
    G = pd.DataFrame([dict(check=c, result="pass" if ok else "FAIL", value=v) for c, ok, v in gate])
    T["gate"] = G.to_dict("records")
    passed = bool(all(ok for _c, ok, _v in gate))
    head = ["## Gate", "", md_table(G), "",
            ("**All gate checks pass.**" if passed else "**At least one gate check fails: the plate run waits.**"), "",
            "Reported for judgement, not part of the gate: sections 5 (step onsets), 6 (missing values), 8 (baseline windows). "
            "The gate thresholds are set in this script.", ""]
    L = L[:3] + head + L[3:]
    with open(os.path.join(a.out, "pilot_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.out, "pilot_tables.json"), "w") as f:
        json.dump(T, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\n".join(head))
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
