"""Cycle G3: UMAP and Leiden clustering of plate 3 cells on 79 per-cell features.

    python g3_embed.py --features-root <.../TraceAnalysis_443screen2_v1> --out <dir> \
        [--min-median-spike-snr 4]

Needs umap-learn, pynndescent, igraph and scikit-learn (see requirements.txt; not part of the pyali
package).

Steps: matrix (g3_matrix.build_matrix) -> PCA (30) -> 15 nearest neighbours (pynndescent) -> UMAP's
weighted neighbour graph -> Leiden at three resolutions on that graph, and the UMAP layout from the
same neighbours. Writes

    embedding.parquet        one row per cell: identity, position, quality columns, UMAP, clusters
    feature_scaling.csv      per column: block, transform, centre, scale, filled share, variance
    bins.csv                 per count bin: frames, epoch, light on/off, used or not
    cluster_summary_r<res>.csv   per cluster: size, share per well, medians of quality and features
    technical_check.json     how much of quality / well each clustering explains
    run_metadata.json        inputs, settings, counts, timing, package versions, git commit
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_matrix as gm  # noqa: E402

RESOLUTIONS = (0.5, 1.0, 2.0)


def cramers_v(a, b) -> float:
    ct = pd.crosstab(a, b).to_numpy("float64")
    n = ct.sum()
    exp = np.outer(ct.sum(1), ct.sum(0)) / n
    chi = ((ct - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi / n / (min(ct.shape) - 1)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-median-spike-snr", type=float, default=None,
                    help="keep cells with AP_height_median / noise_std at or above this")
    ap.add_argument("--n-pcs", type=int, default=30)
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subsample", type=int, default=None, help="random subset of cells, for a quick test")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    import random

    import igraph as ig
    import umap
    from pynndescent import NNDescent
    from umap.umap_ import fuzzy_simplicial_set

    timing, t0 = {}, time.time()
    feats, cells, epochs = gm.load_run(args.features_root)
    meta_json = json.load(open(f"{args.features_root}/Well_{gm.WELLS[0]}/analysis_metadata.json"))
    n_frames = int(meta_json["n_frames"])
    bin_width = int(meta_json["settings"]["ap_count_bin_frames"])
    timing["load"] = time.time() - t0

    protocol = gm.single_protocol(epochs)
    bins = gm.bin_epochs(protocol, n_frames, bin_width)
    on_bins = list(bins[bins.stimulus_on].column)
    cells["median_spike_SNR"] = gm.median_spike_snr(feats, cells)

    counts = {"cells_in_run": int(len(cells)), "qc_pass": int(cells.qc_pass.sum())}
    keep = cells.qc_pass.to_numpy().copy()
    dense = on_bins + list(gm.TOTAL_COLUMNS)
    has_dense = ~feats[dense].isna().any(axis=1).to_numpy()
    counts["qc_pass_with_counts_and_totals"] = int((keep & has_dense).sum())
    keep &= has_dense
    if args.min_median_spike_snr is not None:
        ok = (cells.median_spike_SNR >= args.min_median_spike_snr).to_numpy()
        counts["median_spike_SNR_defined"] = int((keep & cells.median_spike_SNR.notna().to_numpy()).sum())
        counts["dropped_by_median_spike_SNR"] = int((keep & ~ok).sum())
        counts["of_those_SNR_spike_at_least_same_threshold"] = int(
            (keep & (cells.SNR_spike >= args.min_median_spike_snr).to_numpy()).sum())
        keep &= ok
    if args.subsample:
        drop = np.flatnonzero(keep)
        drop = np.random.default_rng(args.seed).choice(drop, size=max(len(drop) - args.subsample, 0), replace=False)
        keep[drop] = False
    counts["cells_embedded"] = int(keep.sum())
    print(counts, flush=True)

    F = feats[keep].reset_index(drop=True)
    C = cells[keep].reset_index(drop=True)
    bins["pct_cells_spiking"] = [(F[c] > 0).mean() * 100 for c in bins.column]
    bins["used"] = bins.stimulus_on
    bins.to_csv(f"{args.out}/bins.csv", index=False)

    X, columns, record = gm.build_matrix(F, on_bins)
    record.to_csv(f"{args.out}/feature_scaling.csv", index=False)
    block_var = record.groupby("block", sort=False).variance_in_matrix.sum()
    print("matrix", X.shape, "variance share by block",
          (block_var / block_var.sum()).round(3).to_dict(), flush=True)

    from sklearn.decomposition import PCA
    t = time.time()
    pca = PCA(n_components=args.n_pcs, svd_solver="full").fit(X)
    P = pca.transform(X).astype("float32")
    var_ratio = pca.explained_variance_ratio_
    timing["pca"] = time.time() - t
    print("pca s", round(timing["pca"]), "cumulative variance", np.cumsum(var_ratio)[[4, 9, 19, -1]].round(3), flush=True)

    t = time.time()
    nnd = NNDescent(P, n_neighbors=args.n_neighbors, metric="euclidean", random_state=args.seed, n_jobs=-1)
    knn_idx, knn_dist = nnd.neighbor_graph
    timing["neighbors"] = time.time() - t; print("neighbors s", round(timing["neighbors"]), flush=True)

    t = time.time()
    graph = fuzzy_simplicial_set(P, args.n_neighbors, np.random.RandomState(args.seed), "euclidean",
                                 knn_indices=knn_idx, knn_dists=knn_dist)[0].tocoo()
    upper = graph.row < graph.col
    g = ig.Graph(n=len(P), edges=np.column_stack([graph.row[upper], graph.col[upper]]).tolist(), directed=False)
    g.es["weight"] = graph.data[upper].tolist()
    timing["graph"] = time.time() - t; print("graph s", round(timing["graph"]), "edges", g.ecount(), flush=True)
    labels = {}
    for r in RESOLUTIONS:
        t = time.time()
        random.seed(args.seed)
        part = g.community_leiden(objective_function="modularity", weights="weight", resolution=r, n_iterations=2)
        labels[r] = np.asarray(part.membership)
        timing[f"leiden_r{r}"] = time.time() - t
        print(f"leiden r={r} s", round(timing[f"leiden_r{r}"]), "clusters", labels[r].max() + 1, flush=True)
    t = time.time()
    emb = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist, init="pca", metric="euclidean",
                    random_state=args.seed, precomputed_knn=(knn_idx, knn_dist, nnd)).fit_transform(P)
    timing["umap"] = time.time() - t; print("umap s", round(timing["umap"]), flush=True)

    out = C[["cell_id", "plate", "well", "fov", "x_px", "y_px", "SNR_spike", "SNR_step", "noise_std",
             "median_spike_SNR", "weighted_brightness", "n_spikes", "kernel_source"]].copy()
    out["umap_1"] = emb[:, 0]
    out["umap_2"] = emb[:, 1]
    for i in range(10):
        out[f"pc_{i + 1:02d}"] = P[:, i]
    technical = {}
    ec = gm.epoch_counts(F, bins)
    field = (C.well.astype(str) + "_" + C.fov.astype(str)).to_numpy()
    for r in RESOLUTIONS:
        # relabel so that cluster 0 is the largest
        lab = labels[r]
        order = np.argsort(-np.bincount(lab))
        lab = np.argsort(order)[lab]
        out[f"leiden_r{r}"] = lab.astype("int16")
        tech = {"n_clusters": int(lab.max() + 1),
                "smallest_cluster": int(np.bincount(lab).min()),
                "largest_cluster_share": float(np.bincount(lab).max() / len(lab)),
                "cramers_v_cluster_x_well": cramers_v(lab, C.well.to_numpy()),
                "cramers_v_cluster_x_field": cramers_v(lab, field)}
        for col in ("SNR_spike", "SNR_step", "noise_std", "weighted_brightness", "median_spike_SNR"):
            tech[f"variance_explained_{col}"] = gm.eta_squared(C[col].to_numpy(), lab)
        tech["variance_explained_log1p_n_spikes"] = gm.eta_squared(np.log1p(C.n_spikes.to_numpy()), lab)
        technical[f"r{r}"] = tech
        g = pd.concat([C[["SNR_spike", "SNR_step", "noise_std", "median_spike_SNR", "weighted_brightness",
                          "n_spikes"]], ec, F[list(gm.TOTAL_COLUMNS[1:] + gm.SHAPE_COLUMNS + gm.TAU_COLUMNS)]],
                      axis=1).astype("float64").groupby(lab).median().add_prefix("median_")
        wells = pd.crosstab(lab, C.well.to_numpy(), normalize="index").add_prefix("share_well_")
        size = pd.Series(np.bincount(lab), name="n_cells")
        summary = pd.concat([size, (size / len(lab)).rename("share_of_cells"), wells, g], axis=1)
        summary.index.name = "cluster"
        summary.to_csv(f"{args.out}/cluster_summary_r{r}.csv")
    out.to_parquet(f"{args.out}/embedding.parquet", index=False)
    json.dump(technical, open(f"{args.out}/technical_check.json", "w"), indent=1)

    import importlib.metadata as im
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        git = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        git = ""
    timing["total"] = time.time() - t0
    json.dump({
        "features_root": args.features_root, "feature_profile": meta_json.get("profile"),
        "pyali_features_git": meta_json.get("pyali_features_git"), "g3_git": git,
        "command": " ".join(sys.argv), "min_median_spike_snr": args.min_median_spike_snr,
        "n_features": len(columns), "n_on_bins": len(on_bins), "counts": counts,
        "settings": {"n_pcs": args.n_pcs, "n_neighbors": args.n_neighbors, "min_dist": args.min_dist,
                     "leiden_resolutions": list(RESOLUTIONS), "leiden": "igraph community_leiden, modularity, weighted, 2 iterations", "umap_init": "pca",
                     "seed": args.seed, "clip": gm.CLIP},
        "pca_variance_ratio": [float(v) for v in var_ratio],
        "variance_share_by_block": (block_var / block_var.sum()).to_dict(),
        "timing_seconds": {k: round(v, 1) for k, v in timing.items()},
        "packages": {p: im.version(p) for p in ("umap-learn", "igraph", "pynndescent",
                                                "scikit-learn", "scipy", "numpy", "pandas")},
    }, open(f"{args.out}/run_metadata.json", "w"), indent=1)
    print("technical", json.dumps(technical, indent=1))
    print("DONE s", round(timing["total"]), flush=True)


if __name__ == "__main__":
    main()
