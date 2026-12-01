"""Cycle G3: UMAP figures for one run of g3_embed.py.

    python g3_figures.py --run <dir with embedding.parquet> --features-root <.../TraceAnalysis_443screen2_v1>

Every panel is a 2-D histogram of the UMAP plane (one pixel = one bin), so 700,000 points do not
overplot. Writes, as high-resolution PNGs:

    umap_clusters_r<res>.png   cell density with the cluster numbers, and one small panel per cluster
    umap_by_well.png           one panel per well (share of that well's cells per pixel)
    umap_quality.png           mean per pixel of spike SNR, median spike SNR, noise, brightness, spikes
    umap_features.png          mean per pixel of nine of the features that went into the embedding
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_matrix as gm  # noqa: E402
import g3_plot as gp  # noqa: E402

MAX_CLUSTER_PANELS = 24


def population(meta: dict) -> str:
    n = meta["counts"]["cells_embedded"]
    thr = meta.get("min_median_spike_snr")
    return f"plate 3, QC pass{'' if thr is None else f', median spike SNR >= {thr:g}'}: {n:,} cells"


def fig_clusters(path, E, R, col, pop):
    from matplotlib.colors import LogNorm
    import matplotlib.patheffects as pe
    plt = gp.pyplot()
    lab = E[col].to_numpy()
    k = int(lab.max() + 1)
    sizes = np.bincount(lab)
    shown = min(k, MAX_CLUSTER_PANELS)
    ncol = 6
    nrow = int(np.ceil(shown / ncol))
    fig = plt.figure(figsize=(13.33, 7.5), facecolor=gp.SURFACE)
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], left=0.02, right=0.985, top=0.86, bottom=0.13, wspace=0.05)
    ax = fig.add_subplot(outer[0])
    total = R.count()
    im = R.show(ax, np.ma.masked_equal(total, 0), cmap=gp.seq_cmap(), norm=LogNorm(vmin=1, vmax=total.max()))
    for c in range(k):
        m = lab == c
        ax.text(np.median(R.u1[m]), np.median(R.u2[m]), str(c), ha="center", va="center", fontsize=10,
                color=gp.INK, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2.5, foreground=gp.SURFACE)])
    gp.colorbar(fig, im, "cells per pixel (log scale)", ax=ax, orientation="horizontal", fraction=0.035, pad=0.03, shrink=0.6)
    ax.set_title("All cells; numbers mark each cluster's median position", loc="left", fontsize=10, color=gp.INK)
    ax.set_anchor("N")
    inner = outer[1].subgridspec(max(nrow, 3), ncol, wspace=0.06, hspace=0.30)
    back = np.ma.masked_equal((total > 0).astype(float), 0)
    from matplotlib.colors import ListedColormap
    for c in range(shown):
        a = fig.add_subplot(inner[c // ncol, c % ncol])
        R.show(a, back, cmap=ListedColormap([gp.BACKDROP]), vmin=0, vmax=1)
        own = R.count(lab == c)
        R.show(a, np.ma.masked_equal((own > 0).astype(float), 0), cmap=ListedColormap([gp.HIGHLIGHT]), vmin=0, vmax=1)
        a.set_title(f"{c}: {sizes[c]:,} ({sizes[c] / len(lab) * 100:.1f}%)", fontsize=7.5, color=gp.INK, pad=2)
        a.set_anchor("N")
        for s in a.spines.values():
            s.set_visible(False)
    res = col.replace("leiden_r", "")
    fig.suptitle(f"UMAP of 79 features with Leiden clusters, resolution {res}: {k} clusters", x=0.02, y=0.965,
                 ha="left", fontsize=14, color=gp.INK, fontweight="bold")
    more = "" if shown == k else (f"  The {k - shown} smallest clusters "
                                  f"({sizes[shown:].sum() / len(lab) * 100:.1f}% of cells) have no panel.")
    fig.text(0.02, 0.025, f"{pop}. Right: each cluster's cells in blue over all cells in grey; "
                          f"cluster 0 is the largest.{more}", fontsize=8.5, color=gp.INK2)
    gp.save_slide_png(fig, path)


def fig_wells(path, E, R, pop):
    from matplotlib.colors import LogNorm
    plt = gp.pyplot()
    wells = sorted(E.well.unique())
    fig, axes = plt.subplots(2, 4, figsize=(13.33, 7.5), facecolor=gp.SURFACE)
    shares = {w: R.count((E.well == w).to_numpy()) for w in wells}
    shares = {w: h / h.sum() for w, h in shares.items()}
    vmax = max(h.max() for h in shares.values())
    vmin = min(h[h > 0].min() for h in shares.values())
    for ax, w in zip(axes.ravel(), wells):
        im = R.show(ax, np.ma.masked_equal(shares[w], 0), cmap=gp.seq_cmap(), norm=LogNorm(vmin=vmin, vmax=vmax))
        ax.set_title(f"Well {w}: {(E.well == w).sum():,} cells", loc="left", fontsize=10, color=gp.INK)
    fig.subplots_adjust(left=0.02, right=0.90, top=0.88, bottom=0.07, wspace=0.04, hspace=0.12)
    gp.colorbar(fig, im, "share of the well's cells per pixel (log scale)", cax=fig.add_axes([0.915, 0.2, 0.012, 0.55]))
    fig.suptitle("The same UMAP, one well per panel", x=0.02, y=0.965, ha="left", fontsize=14, color=gp.INK,
                 fontweight="bold")
    fig.text(0.02, 0.025, f"{pop}. Panels that look alike mean the wells occupy the map in the same way.",
             fontsize=8.5, color=gp.INK2)
    gp.save_slide_png(fig, path)


def fig_means(path, R, panels, title, pop, nrow, ncol):
    plt = gp.pyplot()
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.33, 7.5), facecolor=gp.SURFACE)
    for ax, (name, values) in zip(axes.ravel(), panels):
        lo, hi = np.nanpercentile(values, [2, 98])
        im = R.show(ax, R.mean(values), cmap=gp.seq_cmap(), vmin=lo, vmax=hi)
        ax.set_title(name, loc="left", fontsize=9.5, color=gp.INK)
        gp.colorbar(fig, im, "", ax=ax, fraction=0.045, pad=0.02)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.97, top=0.87, bottom=0.07, wspace=0.10, hspace=0.16)
    fig.suptitle(title, x=0.02, y=0.965, ha="left", fontsize=14, color=gp.INK, fontweight="bold")
    fig.text(0.02, 0.025, f"{pop}. Colour: mean of the cells in a pixel (pixels with fewer than 3 cells are blank); "
                          "limits are the 2nd and 98th percentile over cells.", fontsize=8.5, color=gp.INK2)
    gp.save_slide_png(fig, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--features-root", required=True)
    args = ap.parse_args(argv)
    E = pd.read_parquet(f"{args.run}/embedding.parquet")
    meta = json.load(open(f"{args.run}/run_metadata.json"))
    pop = population(meta)
    R = gp.Raster(E.umap_1.to_numpy(), E.umap_2.to_numpy())

    for col in [c for c in E.columns if c.startswith("leiden_r")]:
        fig_clusters(f"{args.run}/umap_clusters_{col.replace('leiden_', '')}.png", E, R, col, pop)
    fig_wells(f"{args.run}/umap_by_well.png", E, R, pop)
    quality = [("Spike SNR (largest peak / noise)", E.SNR_spike.to_numpy("float64")),
               ("Median spike SNR (median height / noise)", E.median_spike_SNR.to_numpy("float64")),
               ("Step SNR", E.SNR_step.to_numpy("float64")),
               ("Noise (normalized units)", E.noise_std.to_numpy("float64")),
               ("Brightness (weighted, camera counts)", E.weighted_brightness.to_numpy("float64")),
               ("Spikes detected, log10(1 + count)", np.log10(1 + E.n_spikes.to_numpy("float64")))]
    fig_means(f"{args.run}/umap_quality.png", R, quality,
              "Recording quality on the UMAP (none of these went into the embedding except the spike count)",
              pop, 2, 3)

    feats, cells, epochs = gm.load_run(args.features_root)
    bins = gm.bin_epochs(gm.single_protocol(epochs), int(meta_frames(args.features_root)["n_frames"]),
                         int(meta_frames(args.features_root)["settings"]["ap_count_bin_frames"]))
    F = feats.set_index("cell_id").loc[E.cell_id].reset_index(drop=True)
    ec = gm.epoch_counts(F, bins)
    panels = [("Spikes in step 1 (count)", ec.spikes_step_1.to_numpy("float64")),
              ("Spikes in step 4 (count)", ec.spikes_step_4.to_numpy("float64")),
              ("Spikes in ramp 1 (count)", ec.spikes_ramp_1.to_numpy("float64")),
              ("Spike half-height width, median (ms)", F.AP_width50_median_ms.to_numpy("float64")),
              ("Spike height, median (normalized units)", F.AP_height_median.to_numpy("float64")),
              ("After-hyperpolarization, median (normalized units)", F.AP_AHP_median.to_numpy("float64")),
              ("Step height, step 4 (normalized units)", F.step_height_step_4.to_numpy("float64")),
              ("Ramp area, ramp 1 (normalized units x frames)", F.ramp_area_ramp_1.to_numpy("float64")),
              ("Decay time constant after step 4 (ms)", F.decay_tau_step_4_ms.to_numpy("float64"))]
    fig_means(f"{args.run}/umap_features.png", R, panels, "Nine of the 79 features on the UMAP", pop, 3, 3)
    print("DONE", flush=True)


def meta_frames(root: str) -> dict:
    return json.load(open(f"{root}/Well_{gm.WELLS[0]}/analysis_metadata.json"))


if __name__ == "__main__":
    main()
