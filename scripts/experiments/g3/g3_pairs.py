"""Cycle G3: feature-pair plots and their scores.

    python g3_pairs.py --features-root <.../TraceAnalysis_443screen2_v1> --out <dir>

A pair of features is plotted against each other and scored on the criteria agreed on 2026-12-01:

1. each axis is defined for at least 95% of the cells (no imputation);
2. each axis is mostly NOT explained by recording quality or position: the share of its variance
   explained by field (which contains well) plus, within fields, by spike SNR, noise and brightness
   is below 0.5;
3. a "map" pair has |Spearman rho| < 0.5 (the axes are not redundant); a pair at or above 0.5 is a
   "law" pair, where the trend is expected and the distance from it is the quantity of interest;
4. the joint plot shows more than a straight line: the best curve explains at least 0.02 more
   variance than the best line, or the density has two or more modes (thresholds chosen here);
5. the pairs come from different feature blocks.

Not scored here (noted by the user for later): repeatability of an axis within a cell, and whether
a pair separates perturbations.

Writes ``pair_scores.csv`` (the five suggested pairs), ``axis_scores.csv`` (every candidate axis),
``all_pairs_scores.csv`` (every pair of candidate axes, on a random subsample), one PNG per
suggested pair and ``pairs_sheet.png``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_matrix as gm  # noqa: E402
import g3_plot as gp  # noqa: E402

MIN_FILLED = 0.95
MAX_TECHNICAL = 0.5
MAP_MAX_RHO = 0.5
MIN_CURVE_GAIN = 0.02
QUALITY = ("SNR_spike", "noise_std", "weighted_brightness")

LABELS = {
    "spikes_step_1": "spikes in step 1 (count)", "spikes_step_2": "spikes in step 2 (count)",
    "spikes_step_3": "spikes in step 3 (count)", "spikes_step_4": "spikes in step 4 (count)",
    "spikes_ramp_1": "spikes in ramp 1 (count)", "spikes_ramp_2": "spikes in ramp 2 (count)",
    "rheobase_stim_frac_ramp_1": "rheobase on ramp 1 (fraction of full light)",
    "AP_width50_median_ms": "spike half-height width, median (ms)",
    "AP_height_median": "spike height, median (normalized units)",
    "AP_upstroke_median": "upstroke, median (normalized units / ms)",
    "AP_downstroke_median": "downstroke, median (normalized units / ms)",
    "AP_downstroke_magnitude": "downstroke magnitude, median (normalized units / ms)",
    "spikes_step_4_first_bin": "spikes in the first 100 frames of step 4 (count)",
    "spikes_step_4_last_bin": "spikes in the last 100 frames of step 4 (count)",
}


def suggested_pairs():
    return [
        ("input_output", "Input-output", "spikes_step_2", "spikes_step_4"),
        ("threshold_output", "Threshold against output", "rheobase_stim_frac_ramp_1", "spikes_step_4"),
        ("spike_shape", "Spike shape", "AP_width50_median_ms", "AP_height_median"),
        ("spike_kinetics", "Spike kinetics", "AP_upstroke_median", "AP_downstroke_magnitude"),
        ("adaptation", "Adaptation within step 4", "spikes_step_4_first_bin", "spikes_step_4_last_bin"),
    ]


def block_of(col: str) -> str:
    if col.startswith("spikes_") or col.startswith("AP_count_bin_") or col == "AP_n_spikes":
        return "spike counts"
    if col.startswith("step_height_") or col.startswith("ramp_area_"):
        return "step heights and ramp areas"
    if col.startswith("decay_tau_"):
        return "decay time constants"
    if col.startswith("rheobase_"):
        return "rheobase"
    return "spike shape"


def winsor(v: np.ndarray, lo=0.1, hi=99.9) -> np.ndarray:
    a, b = np.nanpercentile(v, [lo, hi])
    return np.clip(v, a, b)


def axis_score(v: np.ndarray, cells: pd.DataFrame, field: np.ndarray) -> dict:
    """Coverage and the share of variance explained by position and recording quality."""
    filled = float(np.isfinite(v).mean())
    ok = np.isfinite(v)
    y = winsor(v[ok])
    fld, well = field[ok], cells.well.to_numpy()[ok]
    by_well = gm.eta_squared(y, well)
    by_field = gm.eta_squared(y, fld)
    Q = np.column_stack([np.log(np.clip(cells[c].to_numpy("float64")[ok], 1e-9, None)) for c in QUALITY])
    good = np.isfinite(Q).all(axis=1)
    y, Q, fld = y[good], Q[good], fld[good]
    Q = np.column_stack([Q, Q ** 2])

    def r2(yv, Xv):
        Xc = np.column_stack([np.ones(len(yv)), Xv])
        beta = np.linalg.lstsq(Xc, yv, rcond=None)[0]
        return float(1 - ((yv - Xc @ beta) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())

    quality_alone = r2(y, (Q - Q.mean(0)) / Q.std(0))
    g = pd.Series(fld)
    y_in = y - pd.Series(y).groupby(g.to_numpy()).transform("mean").to_numpy()
    Q_in = Q - pd.DataFrame(Q).groupby(g.to_numpy()).transform("mean").to_numpy()
    beta = np.linalg.lstsq(Q_in, y_in, rcond=None)[0]
    within = float(((Q_in @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    technical = by_field + within
    return {"filled": filled, "variance_by_well": by_well, "variance_by_field": by_field,
            "variance_by_quality_alone": quality_alone, "variance_by_quality_within_field": within,
            "technical_share": technical,
            "pass_filled": filled >= MIN_FILLED, "pass_technical": technical < MAX_TECHNICAL}


def edges_for(v: np.ndarray, n=70):
    w = winsor(v)
    if gp.is_count(v):
        return np.arange(np.floor(w.min()) - 0.5, np.ceil(w.max()) + 1.5, 1.0)
    return np.linspace(w.min(), w.max(), n + 1)


def curve_gain(x: np.ndarray, y: np.ndarray, n_bins=50) -> float:
    """Share of the variance of y that a curve in x explains beyond the best straight line.

    The line is fitted first; what is left is averaged in quantile bins of x. Never negative.
    """
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (slope * x + icpt)
    q = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(q) < 3:
        return 0.0
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    between = pd.Series(resid).groupby(b).agg(["size", "mean"])
    return float((between["size"] * between["mean"] ** 2).sum() / ((y - y.mean()) ** 2).sum())


def count_modes(H: np.ndarray, sigma=2.0, min_height=0.10) -> int:
    from scipy import ndimage
    S = ndimage.gaussian_filter(H.astype("float64"), sigma, mode="constant")
    peak = (S == ndimage.maximum_filter(S, size=7)) & (S >= min_height * S.max())
    return int(ndimage.label(peak)[1])


def pair_score(x: np.ndarray, y: np.ndarray) -> dict:
    from scipy import stats
    ok = np.isfinite(x) & np.isfinite(y)
    xs, ys = winsor(x[ok]), winsor(y[ok])
    rho = float(stats.spearmanr(xs, ys).statistic)
    r = float(np.corrcoef(xs, ys)[0, 1])
    gain = max(curve_gain(xs, ys), curve_gain(ys, xs))
    H = np.histogram2d(xs, ys, bins=[edges_for(x[ok]), edges_for(y[ok])])[0]
    modes = count_modes(H)
    return {"n_cells_both": int(ok.sum()), "share_cells_both": float(ok.mean()),
            "spearman_rho": rho, "pearson_r": r, "line_r2": r ** 2, "curve_gain_r2": float(gain),
            "density_modes": modes, "type": "map" if abs(rho) < MAP_MAX_RHO else "law",
            "pass_more_than_line": bool(gain >= MIN_CURVE_GAIN or modes >= 2)}


# ----------------------------------------------------------------------------------------------- #
def _note(score) -> str:
    return (f"{score['type']} pair   Spearman {score['spearman_rho']:+.2f}\n"
            f"{score['n_cells_both']:,} cells with both ({score['share_cells_both'] * 100:.0f}%)")


def figure_pair(path, title, x, y, xlabel, ylabel, score):
    plt = gp.pyplot()
    fig = plt.figure(figsize=(8.4, 7.5), facecolor=gp.SURFACE)
    gs = fig.add_gridspec(2, 3, width_ratios=[4, 1, 0.14], height_ratios=[1, 4], wspace=0.06, hspace=0.06,
                          left=0.11, right=0.92, top=0.90, bottom=0.09)
    ax = fig.add_subplot(gs[1, 0])
    im, ex, ey, (xs, ys), line = gp.pair_panel(ax, x, y, xlabel, ylabel, _note(score))
    top = fig.add_subplot(gs[0, 0], sharex=ax)
    right = fig.add_subplot(gs[1, 1], sharey=ax)
    top.hist(xs, bins=ex, color=gp.BAR, edgecolor=gp.SURFACE, linewidth=0.3)
    right.hist(ys, bins=ey, color=gp.BAR, edgecolor=gp.SURFACE, linewidth=0.3, orientation="horizontal")
    for a in (top, right):
        a.tick_params(which="both", labelbottom=False, labelleft=False, length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
    gp.colorbar(fig, im, "cells per bin (log scale)", cax=fig.add_subplot(gs[1, 2]))
    fig.legend(handles=[line], loc="upper right", bbox_to_anchor=(0.92, 0.985), fontsize=8, frameon=False,
               labelcolor=gp.INK)
    fig.suptitle(title, x=0.11, y=0.975, ha="left", fontsize=13, color=gp.INK, fontweight="bold")
    gp.save_slide_png(fig, path)


def figure_sheet(path, pairs, data, scores, population):
    plt = gp.pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(13.33, 8.4), facecolor=gp.SURFACE)
    for ax, (key, title, cx, cy) in zip(axes.ravel(), pairs):
        im = gp.pair_panel(ax, data[cx], data[cy], LABELS[cx], LABELS[cy], _note(scores[key]))[0]
        ax.set_title(title, loc="left", fontsize=11, color=gp.INK, fontweight="bold")
        gp.colorbar(fig, im, "cells per bin (log)", ax=ax, fraction=0.045, pad=0.02)
    ax = axes.ravel()[-1]
    ax.axis("off")
    ax.plot([0.02, 0.10], [0.90, 0.90], color=gp.TREND, lw=2, transform=ax.transAxes)
    ax.text(0.13, 0.90, "median of y at each x", transform=ax.transAxes, va="center", fontsize=9, color=gp.INK)
    lines = ["Colour: cells per bin, log scale (white = none).",
             "The outer 0.1% at each end of an axis is not drawn.",
             "map pair: |Spearman| < 0.5; law pair: 0.5 or more.",
             f"Cells: plate 3, {population}.", "Scores: pair_scores.csv."]
    ax.text(0.02, 0.78, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=9, color=gp.INK2, linespacing=1.6)
    fig.tight_layout()
    gp.save_slide_png(fig, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-median-spike-snr", type=float, default=None,
                    help="keep cells with AP_height_median / noise_std at or above this")
    ap.add_argument("--min-snr-spike", type=float, default=None, help="keep cells with SNR_spike at or above this")
    ap.add_argument("--scan-cells", type=int, default=150_000, help="random subsample for the all-pairs table")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    feats, cells, epochs = gm.load_run(args.features_root)
    meta = json.load(open(f"{args.features_root}/Well_{gm.WELLS[0]}/analysis_metadata.json"))
    bins = gm.bin_epochs(gm.single_protocol(epochs), int(meta["n_frames"]), int(meta["settings"]["ap_count_bin_frames"]))
    on_bins = list(bins[bins.stimulus_on].column)
    keep = cells.qc_pass.to_numpy() & ~feats[on_bins + list(gm.TOTAL_COLUMNS)].isna().any(axis=1).to_numpy()
    if args.min_median_spike_snr is not None:
        keep &= gm.median_spike_snr(feats, cells) >= args.min_median_spike_snr
    if args.min_snr_spike is not None:
        keep &= (cells.SNR_spike >= args.min_snr_spike).to_numpy()
    F, C = feats[keep].reset_index(drop=True), cells[keep].reset_index(drop=True)
    field = (C.well.astype(str) + "_" + C.fov.astype(str)).to_numpy()
    print("cells", len(C), flush=True)

    ec = gm.epoch_counts(F, bins)
    s4 = bins[bins.epoch_name == "step_4"].column.tolist()
    data = {c: ec[c].to_numpy("float64") for c in ec}
    data["spikes_step_4_first_bin"] = F[s4[0]].to_numpy("float64")
    data["spikes_step_4_last_bin"] = F[s4[-1]].to_numpy("float64")
    extra = ["rheobase_stim_frac_ramp_1", "rheobase_stim_frac_ramp_2"]
    for c in list(gm.TOTAL_COLUMNS + gm.SHAPE_COLUMNS + gm.TAU_COLUMNS) + extra:
        data[c] = F[c].to_numpy("float64")
    data["AP_downstroke_magnitude"] = -data["AP_downstroke_median"]      # positive, so it can go on a log axis

    axis = {c: axis_score(v, C, field) for c, v in data.items()}
    A = pd.DataFrame(axis).T
    A.insert(0, "block", [block_of(c) for c in A.index])
    A.index.name = "axis"
    A.to_csv(f"{args.out}/axis_scores.csv")
    print(A.round(3).to_string(), flush=True)

    pairs = suggested_pairs()
    rows, scores = [], {}
    for key, title, cx, cy in pairs:
        s = pair_score(data[cx], data[cy])
        scores[key] = s
        ax_, ay_ = axis[cx], axis[cy]
        rows.append({"pair": key, "title": title, "x": cx, "y": cy, "block_x": block_of(cx), "block_y": block_of(cy),
                     **s, "x_filled": ax_["filled"], "y_filled": ay_["filled"],
                     "x_technical_share": ax_["technical_share"], "y_technical_share": ay_["technical_share"],
                     "pass_filled": ax_["pass_filled"] and ay_["pass_filled"],
                     "pass_technical": ax_["pass_technical"] and ay_["pass_technical"]})
        figure_pair(f"{args.out}/pair_{key}.png", title, data[cx], data[cy], LABELS[cx], LABELS[cy], s)
    P = pd.DataFrame(rows)
    P.to_csv(f"{args.out}/pair_scores.csv", index=False)
    print(P.drop(columns=["title"]).round(3).T.to_string(), flush=True)
    population = "QC pass"
    if args.min_median_spike_snr is not None:
        population += f", median spike SNR >= {args.min_median_spike_snr:g}"
    if args.min_snr_spike is not None:
        population += f", SNR_spike >= {args.min_snr_spike:g}"
    figure_sheet(f"{args.out}/pairs_sheet.png", pairs, data, scores, population)

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(C), size=min(args.scan_cells, len(C)), replace=False))
    rows = []
    for cx, cy in itertools.combinations([c for c in data if c != "AP_downstroke_magnitude"], 2):
        s = pair_score(data[cx][idx], data[cy][idx])
        rows.append({"x": cx, "y": cy, "block_x": block_of(cx), "block_y": block_of(cy), **s,
                     "axes_pass_filled": axis[cx]["pass_filled"] and axis[cy]["pass_filled"],
                     "axes_pass_technical": axis[cx]["pass_technical"] and axis[cy]["pass_technical"],
                     "max_technical_share": max(axis[cx]["technical_share"], axis[cy]["technical_share"])})
    S = pd.DataFrame(rows)
    S["passes_all"] = S.axes_pass_filled & S.axes_pass_technical & S.pass_more_than_line
    S.sort_values(["passes_all", "curve_gain_r2"], ascending=False).to_csv(f"{args.out}/all_pairs_scores.csv", index=False)
    print("all pairs", len(S), "pass all", int(S.passes_all.sum()), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
