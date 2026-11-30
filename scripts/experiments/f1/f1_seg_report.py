#!/usr/bin/env python3
"""Cycle F1, test 1: compare the soma-mask settings (and the interval check) with production.

    python f1_seg_report.py --runs /home/jovyan/pyali_scratch/f1 --out <dir>
                            [--settings S95,S90,S85,I8] [--bursts 43,22,60,57,48,28]

Reads ``<runs>/<setting>/<fov_name>/`` written by ``f1_grid.py`` and the production result of the
same field. Writes ``seg_report.md`` / ``seg_report.json``, one mask-outline figure per field
(``masks_burst<N>.png``) and ``new_cells_<setting>_burst<N>.txt`` (cell ids for
``scripts/qc_footprints.py --cells``).

A spiking cell is *kept* when a baseline (S95) spiking cell lies within ``--tol`` px, *new*
otherwise; a new cell is *far* when no baseline cell of any kind lies within ``--far`` px.
Strong spikes are peaks of the 20 Hz high-passed trace at 5 robust sigma or more (the polarity
control of test 2 puts noise at about 0.1% of such peaks).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "e1"))
from pyali.results import load_results                                    # noqa: E402
from pyali.metrics import per_cell_snr                                    # noqa: E402
from e1_ab import match_cells                                             # noqa: E402
from f1_grid import production_dir                                        # noqa: E402

COLOURS = {"S95": "#257de0", "S90": "#f47230", "S85": "#00b894"}          # fixed categorical order


def meta(d):
    return json.load(open(os.path.join(d, "fov_metadata.json")))


def region_areas(binary_map):
    from scipy import ndimage
    lab, n = ndimage.label(np.asarray(binary_map) > 0, structure=np.ones((3, 3), bool))
    return np.bincount(lab.ravel())[1:] if n else np.zeros(0, int)


def nearest_dist(ca, cb):
    """Distance from each cell of ``ca`` to the nearest cell of ``cb``."""
    from scipy.spatial import cKDTree
    if len(cb) == 0 or len(ca) == 0:
        return np.full(len(ca), np.inf)
    d, _ = cKDTree(np.column_stack([cb.y_px, cb.x_px])).query(np.column_stack([ca.y_px, ca.x_px]))
    return d


def synchrony(R, radius=30.0, min_spikes=5):
    """Per cell: the largest share of its spikes that fall within one frame of a spike of one
    neighbouring cell (centre within ``radius`` px). NaN below ``min_spikes`` or with no neighbour.

    Two pieces of one neuron (a soma and a neurite, or a split soma) fire together and score
    near 1; separate neurons driven by the same stimulus score much lower.
    """
    from scipy.spatial import cKDTree
    c, sp = R.cells, R.spikes[R.spikes.cell_row >= 0]
    N, T = len(c), R.traces.shape[1]
    hit = np.zeros((N, T + 2), bool)
    rows, frames = sp.cell_row.to_numpy().astype(int), sp.frame.to_numpy().astype(int)
    for d in (0, 1, 2):                                                   # frame - 1, frame, frame + 1 (offset 1)
        hit[rows, frames + d] = True
    order = np.argsort(rows, kind="stable")
    bounds = np.searchsorted(rows[order], np.arange(N + 1))
    xy = np.column_stack([c.y_px, c.x_px])
    nbrs = cKDTree(xy).query_ball_point(xy, radius)
    out = np.full(N, np.nan)
    for i in range(N):
        f = frames[order[bounds[i]:bounds[i + 1]]]
        nb = [j for j in nbrs[i] if j != i]
        if len(f) < min_spikes or not nb:
            continue
        out[i] = hit[np.asarray(nb)][:, f + 1].mean(1).max()
    return out


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def summarize(R, m, base, tol, far):
    """One (field, setting) row; ``base`` is the S95 summary dict (or None for S95 itself)."""
    c = R.cells
    fps = float(R.attrs["fps"])
    snr = per_cell_snr(R.traces, fps)
    strong = per_cell_snr(R.traces, fps, k=5.0)["n_spikes"]
    sync = synchrony(R)
    areas = region_areas(R.images["binary_map"])
    seg = m["segmentation"]
    spk = c.source.to_numpy() == "spiking"
    row = dict(
        px_signal=seg["n_px_intensity"], px_soma=seg["n_px_watershed"], px_final=seg["n_px_final"],
        regions=m["n_regions_kept"], regions_dropped=m["n_regions_dropped"],
        area_median=med(areas), area_p90=float(np.percentile(areas, 90)) if areas.size else float("nan"),
        cells=int(len(c)), **{f"n_{s}": int(v) for s, v in m["n_cells_by_source"].items()},
        ap_localized=m["n_ap_localized"],
        merged_pct=100 * (1 - m["n_spikes_after_merge"] / max(1, m["n_spikes_before_merge"])),
        unclustered_pct=100 * (1 - m["n_spikes_clustered"] / max(1, m["n_spikes_after_merge"])),
        cond=m["trace_solve"].get("cond"), seconds=m["timing_s"]["total"], peak_gb=m["peak_mem_gb"],
        spk_spikes_median=med(c.n_spikes.to_numpy()[spk]), spk_snr_median=med(snr["snr_median"][spk]),
        spk_strong_median=med(strong[spk]),
        spk_strong5_pct=100 * float(np.mean(strong[spk] >= 5)) if spk.any() else float("nan"),
        spk_sync_median=med(sync[spk]),
        spk_sync50_pct=100 * float(np.nanmean(sync[spk] >= 0.5)) if np.isfinite(sync[spk]).any() else float("nan"),
    )
    extra = dict(R=R, snr=snr, strong=strong, spk=spk, sync=sync)
    if base is None:
        return row, extra
    B = base["R"]
    cb = B.cells
    ia, ib = match_cells(c[spk], cb[base["spk"]], tol=tol)                 # indices into the spiking subsets
    rows_a = np.flatnonzero(spk)[ia]
    rows_b = np.flatnonzero(base["spk"])[ib]
    new = np.setdiff1d(np.flatnonzero(spk), rows_a)
    lost_rows = np.setdiff1d(np.flatnonzero(base["spk"]), rows_b)
    lost = int(len(lost_rows))
    lost_far = int(np.sum(nearest_dist(cb.iloc[lost_rows], c) > far))
    lost_strong5 = int(np.sum((base["strong"][lost_rows] >= 5) & (nearest_dist(cb.iloc[lost_rows], c) > far)))
    d_any = nearest_dist(c.iloc[new], cb)
    far_new = new[d_any > far]
    was_fallback = new[d_any <= tol]
    ta, tb = R.traces[rows_a].astype(np.float64), B.traces[rows_b].astype(np.float64)
    ta -= ta.mean(1, keepdims=True)
    tb -= tb.mean(1, keepdims=True)
    corr = (ta * tb).sum(1) / np.sqrt((ta ** 2).sum(1) * (tb ** 2).sum(1))
    nsa, nsb = c.n_spikes.to_numpy()[rows_a], cb.n_spikes.to_numpy()[rows_b]
    row.update(
        kept=int(len(rows_a)), lost=lost, lost_far=lost_far, lost_far_strong5=lost_strong5, new=int(len(new)), new_far=int(len(far_new)),
        new_was_fallback=int(len(was_fallback)),
        new_spikes_median=med(c.n_spikes.to_numpy()[new]), new_snr_median=med(snr["snr_median"][new]),
        new_brightness_median=med(c.weighted_brightness.to_numpy()[new]),
        new_strong_median=med(strong[new]),
        new_strong5_pct=100 * float(np.mean(strong[new] >= 5)) if len(new) else float("nan"),
        far_strong5_pct=100 * float(np.mean(strong[far_new] >= 5)) if len(far_new) else float("nan"),
        far_strong5=int(np.sum(strong[far_new] >= 5)),
        new_sync_median=med(sync[new]),
        new_sync50_pct=100 * float(np.nanmean(sync[new] >= 0.5)) if np.isfinite(sync[new]).any() else float("nan"),
        far_sync50_pct=100 * float(np.nanmean(sync[far_new] >= 0.5)) if np.isfinite(sync[far_new]).any() else float("nan"),
        far_strong5_independent=int(np.sum((strong[far_new] >= 5) & ~(sync[far_new] >= 0.5))),
        new_strong5_independent=int(np.sum((strong[new] >= 5) & ~(sync[new] >= 0.5))),
        kept_brightness_median=med(c.weighted_brightness.to_numpy()[rows_a]),
        kept_spikes_delta_median=med(nsa - nsb),
        kept_spikes_ratio=float(nsa.sum() / max(1, nsb.sum())),
        kept_snr_ratio_median=med(snr["snr_median"][rows_a] / base["snr"]["snr_median"][rows_b]),
        kept_noise_ratio_median=med(snr["noise_sigma"][rows_a] / base["snr"]["noise_sigma"][rows_b]),
        kept_strong_ratio=float(strong[rows_a].sum() / max(1, base["strong"][rows_b].sum())),
        kept_corr_median=med(corr), kept_corr_p5=float(np.percentile(corr, 5)) if len(corr) else float("nan"),
    )
    extra.update(new=new, far_new=far_new)
    return row, extra


def identical(a_dir, b_dir):
    A, B = load_results(a_dir), load_results(b_dir)
    return dict(cells=bool(A.cells.equals(B.cells)), spikes=bool(A.spikes.equals(B.spikes)),
                traces=bool(np.array_equal(A.traces, B.traces)),
                footprints=bool(np.array_equal(A.footprints.values, B.footprints.values)
                                and np.array_equal(A.footprints.pixel, B.footprints.pixel)))


def mask_figure(results, burst, out_png):
    """Mask outlines of each soma-mask setting on the segmentation's own reference image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ref = results["S95"].images["brightness_reference"]
    H, W = ref.shape
    win = 160
    r0, c0 = H // 2 - win // 2, W // 2 - win // 2
    vmax = float(np.percentile(ref, 99.7))
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), dpi=170)
    for ax, (ra, rb, ca, cb), lw in ((axes[0], (0, H, 0, W), 0.35), (axes[1], (r0, r0 + win, c0, c0 + win), 1.1)):
        ax.imshow(ref[ra:rb, ca:cb], cmap="gray", vmin=0, vmax=vmax, extent=(ca - 0.5, cb - 0.5, rb - 0.5, ra - 0.5),
                  interpolation="nearest")
        for s in ("S85", "S90", "S95"):                                    # widest first, so the tightest stays visible
            if s in results:
                bm = results[s].images["binary_map"][ra:rb, ca:cb].astype(float)
                ax.contour(np.arange(ca, cb), np.arange(ra, rb), bm, levels=[0.5], colors=[COLOURS[s]], linewidths=lw)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].add_patch(plt.Rectangle((c0, r0), win, win, fill=False, ec="white", lw=0.8))
    axes[0].set_title(f"burst {burst}: whole field", fontsize=10, loc="left")
    axes[1].set_title(f"centre {win} x {win} px", fontsize=10, loc="left")
    labels = {"S95": "top 5% (production)", "S90": "top 10%", "S85": "top 15%"}
    fig.legend(handles=[Line2D([], [], color=COLOURS[s], lw=2, label=labels[s]) for s in ("S95", "S90", "S85")
                        if s in results], loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.07, wspace=0.03)
    fig.savefig(out_png)
    plt.close(fig)


def pick_cells(R, rows, strong, n, seed):
    """``n`` cell ids from ``rows``, spread over the strong-spike count (not cherry-picked)."""
    rows = np.asarray(rows, int)
    if len(rows) == 0:
        return []
    order = rows[np.argsort(strong[rows], kind="stable")]
    take = order[np.unique(np.linspace(0, len(order) - 1, min(n, len(order))).round().astype(int))]
    return [str(R.cells.cell_id.iloc[k]) for k in take]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default="S95,S90,S85,I8")
    ap.add_argument("--bursts", default="43,22,60,57,48,28")
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("--far", type=float, default=6.0)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    settings = a.settings.split(",")
    rep = {}
    for burst in map(int, a.bursts.split(",")):
        pdir = production_dir(burst)
        name = os.path.basename(pdir)
        rows, loaded, base = {}, {}, None
        for s in settings:
            d = os.path.join(a.runs, s, name)
            if not os.path.isfile(os.path.join(d, "fov_metadata.json")):
                continue
            R, m = load_results(d), meta(d)
            row, extra = summarize(R, m, base if s != "S95" else None, a.tol, a.far)
            row["overrides"] = {k: v for k, v in m["params"].items()
                                if k in ("ws_percentile", "min_peak_interval", "threshold_factor")}
            if s == "S95":
                base = extra
                row["identical_to_production"] = identical(d, pdir)
            else:
                ids = pick_cells(R, extra["far_new"], extra["strong"], 12, burst)
                open(os.path.join(a.out, f"new_cells_{s}_burst{burst}.txt"), "w").write(",".join(ids) + "\n")
            rows[s] = row
            loaded[s] = R
        rep[burst] = dict(fov_name=name, focus=meta(pdir)["focus_score"], settings=rows)
        if not a.no_figures and "S95" in loaded:
            mask_figure(loaded, burst, os.path.join(a.out, f"masks_burst{burst}.png"))
        print(f"[f1] burst {burst}: {list(rows)}", flush=True)
    json.dump(rep, open(os.path.join(a.out, "seg_report.json"), "w"), indent=1, default=float)

    def table(title, cols, sel):
        L = [f"**{title}**", "", "| burst | setting | " + " | ".join(h for h, _ in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
        for b, r in rep.items():
            for s, row in r["settings"].items():
                if not sel(s):
                    continue
                L.append(f"| {b} | {s} | " + " | ".join(f(row) for _, f in cols) + " |")
        return L + [""]

    g = lambda k, fmt="{:,.0f}": (lambda row: fmt.format(row[k]) if row.get(k) is not None and row.get(k) == row.get(k) else "")
    L = ["# F1 test 1: soma mask (`ws_percentile`) and the internal interval check", ""]
    L += ["S95 identical to production: " + ", ".join(
        f"burst {b} {'yes' if all(r['settings']['S95']['identical_to_production'].values()) else 'NO ' + str(r['settings']['S95']['identical_to_production'])}"
        for b, r in rep.items() if "S95" in r["settings"]), ""]
    L += table("Mask and regions", [("soma mask px", g("px_soma")), ("final mask px", g("px_final")),
                                    ("regions", g("regions")), ("oversized dropped", g("regions_dropped")),
                                    ("median area px", g("area_median")), ("90th pct area px", g("area_p90"))],
               lambda s: s != "I8")
    L += table("Cells", [("cells", g("cells")), ("spiking", g("n_spiking")), ("unclustered", g("n_unclustered")),
                         ("no_ap", g("n_no_ap")), ("kept", g("kept")), ("lost", g("lost")),
                         ("lost, no cell within 6 px", g("lost_far")), ("of those, ≥5 strong spikes", g("lost_far_strong5")),
                         ("new", g("new")),
                         ("new, was a fallback cell", g("new_was_fallback")), ("new, >6 px from any cell", g("new_far"))],
               lambda s: True)
    L += table("Are the new spiking cells real? (strong = peaks ≥5σ in the trace)",
               [("new", g("new")), ("median spikes", g("new_spikes_median")), ("median strong spikes", g("new_strong_median")),
                ("% with ≥5 strong", g("new_strong5_pct", "{:.0f}%")), ("far new with ≥5 strong", g("far_strong5")),
                ("median SNR", g("new_snr_median", "{:.1f}")), ("median brightness", g("new_brightness_median", "{:.1f}")),
                ("all spiking: median strong", g("spk_strong_median")), ("all spiking: % ≥5 strong", g("spk_strong5_pct", "{:.0f}%")),
                ("all spiking: median SNR", g("spk_snr_median", "{:.1f}")), ("kept: median brightness", g("kept_brightness_median", "{:.1f}"))],
               lambda s: s != "S95")
    L += table("Do the new cells fire with a neighbour? (share of a cell's spikes within one frame of one "
               "neighbouring cell's spikes, best neighbour within 30 px)",
               [("new: median", g("new_sync_median", "{:.2f}")), ("new: % at ≥0.5", g("new_sync50_pct", "{:.0f}%")),
                ("far new: % at ≥0.5", g("far_sync50_pct", "{:.0f}%")),
                ("all spiking: median", g("spk_sync_median", "{:.2f}")), ("all spiking: % at ≥0.5", g("spk_sync50_pct", "{:.0f}%")),
                ("new with ≥5 strong and <0.5", g("new_strong5_independent")),
                ("far new with ≥5 strong and <0.5", g("far_strong5_independent"))],
               lambda s: True)
    L += table("Kept cells against S95",
               [("spikes ratio", g("kept_spikes_ratio", "{:.3f}")), ("strong spikes ratio", g("kept_strong_ratio", "{:.3f}")),
                ("SNR ratio (median)", g("kept_snr_ratio_median", "{:.3f}")), ("noise ratio (median)", g("kept_noise_ratio_median", "{:.3f}")),
                ("trace corr median", g("kept_corr_median", "{:.4f}")), ("trace corr 5th pct", g("kept_corr_p5", "{:.4f}"))],
               lambda s: s != "S95")
    L += table("Spikes and cost", [("spikes localized", g("ap_localized")), ("merged %", g("merged_pct", "{:.1f}")),
                                   ("unclustered %", g("unclustered_pct", "{:.1f}")), ("solve cond", g("cond", "{:.0f}")),
                                   ("seconds", g("seconds")), ("peak GB", g("peak_gb", "{:.1f}"))], lambda s: True)
    open(os.path.join(a.out, "seg_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
