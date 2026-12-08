#!/usr/bin/env python3
"""Compare two featurized batches: cell counts, spike SNR, and cells by SNR quartile.

    python scripts/compare_batches.py configs/compare_443screen2_vs_443screen2-2.json
    python scripts/compare_batches.py <config> --plan          # print what would be read; write nothing
    python scripts/compare_batches.py <config> --no-upload     # write to the config's `work` only

Everything is read from stored outputs: each batch's feature folder
(``plate_<N>/raw/<feature_folder>/Well_<well>/``: ``cells_analysis.parquet``,
``processed_signals.h5``, ``spike_events.parquet``, ``stimulus_epochs.parquet``) and, for the cell
sheets, the field's extraction ``signals.h5`` (reference image and footprints). Nothing is
recomputed and no movie is read. Only wells with ``analysis_complete.txt`` are used, so the
command can be run again as more wells finish; the wells used are listed in the run record.

Written to ``<work>/out`` and uploaded to the config's ``out``:

``summary_by_batch.csv``, ``summary_by_well.csv``, ``summary_by_field.csv``
    fields, cells, cells per field, cells per megapixel of field (the batches differ in frame
    size), cells by detection source, QC-pass share, and the 25th / 50th / 75th percentile of the
    SNR metric (plus the median step SNR and noise).
``snr_distribution.png``    the SNR metric of every cell, one line per batch, and each well's
                            median and interquartile range.
``counts_by_well.png``      per well: cells per megapixel (median and interquartile range over
                            fields), share detected by spiking, share passing QC.
``quartile_<q>.png``        q = 1..4: ``cells_per_quartile`` cells of one field per batch, side by
                            side, each as footprint outline on the reference image next to its
                            normalized trace. Quartiles are each batch's own: the cut points are
                            the batch's 25th / 50th / 75th percentile over all its cells with a
                            finite SNR. Within a quartile the cells shown are the field's cells at
                            evenly spaced ranks, lowest SNR first.
``quartile_cells.csv``      the cells shown.
``_runs/compare_run.json``  config, commit, wells used, cut points, resolution and size of each PNG.

A PNG over ``max_png_mb`` is written again at 85 % of the resolution until it fits.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

REQUIRED = ["name", "out", "work", "mount", "snr_metric", "batches", "quartile_sheets", "figures"]
REQUIRED_BATCH = ["label", "analysis_outputs", "plates", "feature_folder", "frame_px", "field"]
REQUIRED_SHEETS = ["cells_per_quartile", "crop_px", "dpi", "max_png_mb"]
CELL_COLUMNS = ["cell_id", "plate", "well", "fov", "fov_id", "trace_row", "well_analysis_row", "x_px", "y_px",
                "source", "n_spikes", "SNR_step", "SNR_spike", "noise_std", "qc_pass"]
SOURCES = ["spiking", "unclustered", "no_ap", "no_com"]
MARKER = "analysis_complete.txt"
# light theme of scripts/snr_figures.py; one colour per batch in config order, never by rank
SERIES = ["#2a78d6", "#eb6834"]
SURFACE, PRIMARY, SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dededa"
OUTLINE = "#ffd400"                                       # footprint outline on the gray image


# --------------------------------------------------------------------------- #
# config and paths
# --------------------------------------------------------------------------- #
def load_config(path):
    with open(path) as f:
        config = json.load(f)
    missing = [k for k in REQUIRED if k not in config]
    for i, b in enumerate(config.get("batches", [])):
        missing += [f"batches[{i}].{k}" for k in REQUIRED_BATCH if k not in b]
    missing += [f"quartile_sheets.{k}" for k in REQUIRED_SHEETS if k not in config.get("quartile_sheets", {})]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    if len(config["batches"]) != 2:
        raise ValueError(f"{path}: `batches` must list exactly two batches")
    return config


def to_local(uri, mount):
    """``s3://bucket/key`` -> ``<mount path>/key``; other paths unchanged."""
    if uri.startswith("s3://"):
        bucket, _, key = uri[5:].partition("/")
        if bucket != mount["bucket"]:
            raise ValueError(f"{uri} is not in the mounted bucket {mount['bucket']}")
        return os.path.join(mount["path"], key)
    return uri


def feature_root(batch, plate, mount):
    return os.path.join(to_local(batch["analysis_outputs"], mount), f"plate_{plate}", "raw", batch["feature_folder"])


def complete_wells(batch, mount):
    """``[(plate, well, folder)]`` of the batch's wells whose features are complete."""
    out = []
    for plate in batch["plates"]:
        for marker in sorted(glob.glob(os.path.join(feature_root(batch, plate, mount), "Well_*", MARKER))):
            folder = os.path.dirname(marker)
            out.append((int(plate), os.path.basename(folder)[5:], folder))
    return out


def megapixels(batch):
    return batch["frame_px"][0] * batch["frame_px"][1] / 1e6


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def load_cells(batch, wells):
    """One row per cell of the batch's complete wells (``CELL_COLUMNS`` plus ``batch``)."""
    import pandas as pd
    frames = [pd.read_parquet(os.path.join(folder, "cells_analysis.parquet"), columns=CELL_COLUMNS)
              for _, _, folder in wells]
    cells = pd.concat(frames, ignore_index=True)
    cells["plate"] = cells["plate"].astype(int)
    cells["batch"] = batch["label"]
    return cells


def quartile_cuts(values):
    """The 25th / 50th / 75th percentile of the finite ``values``."""
    v = np.asarray(values, float)
    return [float(x) for x in np.percentile(v[np.isfinite(v)], [25, 50, 75])]


def assign_quartile(values, cuts):
    """1..4 by the cut points (a value equal to a cut point goes to the upper quartile); 0 where
    the value is not finite."""
    v = np.asarray(values, float)
    q = np.searchsorted(np.asarray(cuts, float), v, side="right") + 1
    return np.where(np.isfinite(v), q, 0).astype(int)


def _stats(g, metric, mp):
    v = g[metric].to_numpy(float)
    fin = np.isfinite(v)
    n, n_fields = len(g), g.groupby(["plate", "well", "fov"]).ngroups
    row = dict(n_fields=n_fields, n_cells=n, cells_per_field=round(n / n_fields, 1),
               cells_per_megapixel=round(n / n_fields / mp, 1))
    for s in SOURCES:
        row[f"n_{s}"] = int((g["source"] == s).sum())
    row["share_spiking"] = round(row["n_spiking"] / n, 4)
    row["n_qc_pass"] = int(g["qc_pass"].sum())
    row["share_qc_pass"] = round(row["n_qc_pass"] / n, 4)
    row["n_snr_finite"] = int(fin.sum())
    p = np.percentile(v[fin], [25, 50, 75]) if fin.any() else [np.nan] * 3
    row.update({f"{metric}_p25": round(float(p[0]), 3), f"{metric}_median": round(float(p[1]), 3),
                f"{metric}_p75": round(float(p[2]), 3),
                "SNR_step_median": round(float(np.nanmedian(g["SNR_step"].to_numpy(float))), 3),
                "noise_std_median": round(float(np.nanmedian(g["noise_std"].to_numpy(float))), 5)})
    return row


def summarize(cells, metric, mp, by):
    """Counts and SNR per group of ``by`` (a list of columns)."""
    import pandas as pd
    rows = []
    for key, g in cells.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **_stats(g, metric, mp)})
    return pd.DataFrame(rows)


def pick_cells(field_cells, metric, cuts, quartile, n):
    """``n`` cells of the field in ``quartile`` (by the batch's ``cuts``), at evenly spaced ranks of
    the metric, lowest first; fewer when the field has fewer cells there."""
    q = assign_quartile(field_cells[metric], cuts)
    band = field_cells[q == quartile].sort_values([metric, "cell_id"]).reset_index(drop=True)
    if len(band) == 0:
        return band
    ranks = sorted({min(len(band) - 1, int((i + 0.5) / n * len(band))) for i in range(n)})
    return band.iloc[ranks].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# one field: images, traces, spikes, stimulus
# --------------------------------------------------------------------------- #
def field_result_dir(batch, mount):
    """The extraction result folder of the batch's ``field`` and its ``fov_name`` (from the
    run's ``fov_index.csv``)."""
    import pandas as pd
    f = batch["field"]
    raw = os.path.join(to_local(batch["analysis_outputs"], mount), f"plate_{f['plate']}", "raw")
    for path in sorted(glob.glob(os.path.join(raw, "_runs", "*", "fov_index.csv"))):
        idx = pd.read_csv(path, dtype=str, keep_default_na=False)
        hit = idx[(idx["well"] == f["well"]) & (idx["fov"] == str(f["fov"])) & (idx["include"] == "True")]
        if len(hit):
            name = hit["fov_name"].iloc[0]
            return os.path.join(raw, f"Well_{f['well']}", name), name
    raise ValueError(f"{batch['label']}: no included field plate {f['plate']} well {f['well']} fov {f['fov']}")


def load_field(batch, mount, picked):
    """What the sheets draw for the ``picked`` cells of the batch's field: ``reference`` image,
    ``planes`` (one dense footprint per cell), ``traces`` (cells x frames, normalized),
    ``spikes`` (frame lists, 0-indexed), ``steps`` ((start, end) frames of the stimulus), ``fps``."""
    import h5py
    import pandas as pd
    import pyarrow.dataset as ds
    result_dir, fov_name = field_result_dir(batch, mount)
    f = batch["field"]
    well_dir = os.path.join(feature_root(batch, f["plate"], mount), f"Well_{f['well']}")
    with h5py.File(os.path.join(result_dir, "signals.h5"), "r") as h:
        reference = h["images/reference"][()]
        offsets = h["footprints/offsets"][()].astype(np.int64)
        planes = []
        for row in picked["trace_row"].astype(int):
            a, b = offsets[row], offsets[row + 1]
            plane = np.zeros(reference.size, np.float32)
            plane[h["footprints/pixel"][a:b].astype(np.int64)] = h["footprints/values"][a:b]
            planes.append(plane.reshape(reference.shape))
    cols = picked["well_analysis_row"].to_numpy(int) - 1
    order = np.argsort(cols)
    with h5py.File(os.path.join(well_dir, "processed_signals.h5"), "r") as h:
        block = h["traces/normalized"][:, cols[order]]
        fps = float(h.attrs["fps"])
    traces = np.empty((len(cols), block.shape[0]), np.float32)
    traces[order] = block.T
    ids = list(picked["cell_id"])
    ev = ds.dataset(os.path.join(well_dir, "spike_events.parquet")).to_table(
        filter=ds.field("cell_id").isin(ids), columns=["cell_id", "spike_frames"]).to_pandas()
    spikes = [ev.loc[ev["cell_id"] == c, "spike_frames"].to_numpy(int) - 1 for c in ids]
    ep = pd.read_parquet(os.path.join(well_dir, "stimulus_epochs.parquet"))
    ep = ep[(ep["fov_name"] == fov_name) & (ep["level"] > 0)]
    steps = [(int(a), int(b)) for a, b in zip(ep["start_frame"], ep["end_frame"])]
    return dict(reference=reference, planes=planes, traces=traces, spikes=spikes, steps=steps, fps=fps,
                fov_name=fov_name)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": SECONDARY,
                         "axes.labelcolor": PRIMARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
                         "axes.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE})
    return plt


def _clean(ax, grid_axis=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def save_capped(fig, path, dpi, max_mb):
    """Save ``fig``; lower the resolution by 15 % at a time until the file is under ``max_mb``.
    Returns ``(dpi used, bytes)``."""
    while True:
        fig.savefig(path, dpi=dpi)
        size = os.path.getsize(path)
        if size <= max_mb * 1e6 or dpi <= 72:
            return int(dpi), size
        dpi = int(dpi * 0.85)


def footprint_centre(plane):
    """``(row, col)`` of the footprint's weighted centre (0-indexed); the frame centre when empty."""
    rows, cols = np.nonzero(plane)
    if len(rows) == 0:
        return (plane.shape[0] - 1) / 2, (plane.shape[1] - 1) / 2
    w = plane[rows, cols].astype(float)
    return float((rows * w).sum() / w.sum()), float((cols * w).sum() / w.sum())


def crop_origin(centre, shape, size):
    """Top-left ``(r0, c0)`` and side of a ``size`` crop centred on the 0-indexed ``centre``
    ``(row, col)``, kept inside the frame."""
    size = int(min(size, *shape))
    r0 = int(round(centre[0])) - size // 2
    c0 = int(round(centre[1])) - size // 2
    return min(max(r0, 0), shape[0] - size), min(max(c0, 0), shape[1] - size), size


def quartile_sheet(path, q, sides, metric, snr_label, sheets):
    """One PNG: for each batch (``sides``: label, colour, field text, band text, picked, data) a
    column of cells, each as [reference crop with the footprint outline | normalized trace]."""
    plt = _pyplot()
    n_rows = max(max(len(s["picked"]) for s in sides), 1)
    fig = plt.figure(figsize=(22, 2.15 + 1.22 * n_rows))
    inch = 1 / fig.get_figheight()
    gs = fig.add_gridspec(n_rows, 7, width_ratios=[1, 0.34, 7.2, 0.5, 1, 0.34, 7.2], left=0.012, right=0.992,
                          top=1 - 1.72 * inch, bottom=0.55 * inch, hspace=0.18, wspace=0.0)
    lo = min(float(np.percentile(s["data"]["traces"], 0.05)) for s in sides if len(s["picked"]))
    hi = max(float(s["data"]["traces"].max()) for s in sides if len(s["picked"]))
    pad = 0.06 * (hi - lo)
    fig.text(0.012, 1 - 0.36 * inch, f"{snr_label} quartile {q} of 4: {sheets['cells_per_quartile']} cells per batch, "
             "lowest SNR at the top", fontsize=16, color=PRIMARY, fontweight="bold")
    fig.text(0.012, 1 - 0.68 * inch,
             f"Each row is one cell: {sheets['crop_px']} px crop of the mean image with the footprint outlined at half its "
             "maximum, and the cell's normalized fluorescence trace (same vertical scale in every panel).  "
             "Shaded: blue light on.  Ticks above a trace: detected spikes.", fontsize=10, color=SECONDARY)
    for k, s in enumerate(sides):
        c_img, c_tr = (0, 2) if k == 0 else (4, 6)
        x0 = gs[0, c_img].get_position(fig).x0
        fig.text(x0, 1 - 1.22 * inch, s["label"], fontsize=14, color=PRIMARY, fontweight="bold")
        fig.text(x0, 1 - 1.52 * inch, f"{s['field_text']}   |   {s['band_text']}", fontsize=10, color=SECONDARY)
        d = s["data"]
        for i in range(len(s["picked"])):
            r = s["picked"].iloc[i]
            ax = fig.add_subplot(gs[i, c_img])
            r0, c0, size = crop_origin(footprint_centre(d["planes"][i]), d["reference"].shape, sheets["crop_px"])
            img = d["reference"][r0:r0 + size, c0:c0 + size]
            a, b = np.percentile(img, [1, 99.7])
            ax.imshow(img, cmap="gray", vmin=a, vmax=b if b > a else a + 1e-9, interpolation="nearest")
            plane = d["planes"][i][r0:r0 + size, c0:c0 + size]
            if plane.max() > 0:
                ax.contour(plane / plane.max(), levels=[0.5], colors=OUTLINE, linewidths=1.1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax = fig.add_subplot(gs[i, c_tr])
            t = np.arange(d["traces"].shape[1]) / d["fps"]
            for a_f, b_f in d["steps"]:
                ax.axvspan(a_f / d["fps"], (b_f + 1) / d["fps"], color="#e8eef7", linewidth=0)
            ax.plot(t, d["traces"][i], color=s["colour"], linewidth=0.55)
            if len(d["spikes"][i]):
                ax.plot(d["spikes"][i] / d["fps"], np.full(len(d["spikes"][i]), hi + 0.45 * pad), "|",
                        color=PRIMARY, markersize=3.2, markeredgewidth=0.5)
            ax.set_xlim(0, t[-1])
            ax.set_ylim(lo - pad, hi + pad)
            ax.text(0.004, 0.93, f"SNR {r[metric]:.1f}   {int(r['n_spikes'])} spikes   {r['cell_id'].rsplit('_', 1)[-1]}"
                    + ("" if bool(r["qc_pass"]) else "   (fails QC)"), transform=ax.transAxes, va="top",
                    fontsize=8.5, color=PRIMARY, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2, alpha=0.85))
            _clean(ax)
            ax.tick_params(labelsize=7.5, length=2.5)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            if i < len(s["picked"]) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (s)", fontsize=9)
    out = save_capped(fig, path, sheets["dpi"], sheets["max_png_mb"])
    plt.close(fig)
    return out


def snr_figure(path, cells, by_well, metric, snr_label, labels, cuts, fig_cfg, max_mb):
    plt = _pyplot()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
    hi = float(fig_cfg["snr_axis_max"])
    bins = np.linspace(0, hi, int(hi / 0.25) + 1)
    for k, lab in enumerate(labels):
        v = cells.loc[cells["batch"] == lab, metric].to_numpy(float)
        v = v[np.isfinite(v)]
        h, _ = np.histogram(np.clip(v, 0, hi), bins=bins)
        ax.step(bins[:-1], h / len(v) / 0.25, where="post", color=SERIES[k], linewidth=2, label=f"{lab} ({len(v):,} cells)")
        ax.plot(cuts[lab], [1.02 + 0.035 * k] * 3, "|", color=SERIES[k], markersize=9, markeredgewidth=2, clip_on=False,
                transform=ax.get_xaxis_transform())
    ax.set_xlim(0, hi)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"{snr_label} per cell (values above {hi:g} drawn at {hi:g})")
    ax.set_ylabel("share of cells per unit SNR")
    ax.set_title("All cells", loc="left", fontsize=11, color=PRIMARY, fontweight="bold", pad=22)
    ax.legend(frameon=False, fontsize=9, title="marks above the plot: 25th, 50th, 75th percentile", title_fontsize=8)
    _clean(ax, "y")
    rows = by_well.reset_index(drop=True)
    y = np.arange(len(rows))[::-1]
    for k, lab in enumerate(labels):
        m = (rows["batch"] == lab).to_numpy()
        bx.hlines(y[m], rows.loc[m, f"{metric}_p25"], rows.loc[m, f"{metric}_p75"], color=SERIES[k], linewidth=2)
        bx.plot(rows.loc[m, f"{metric}_median"], y[m], "o", color=SERIES[k], markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=lab)
    bx.set_yticks(y)
    bx.set_yticklabels([f"{r.batch}  P{r.plate} {r.well}" for r in rows.itertuples()], fontsize=8.5)
    bx.set_xlabel(f"{snr_label}: median and interquartile range of the well's cells")
    bx.set_title("By well", loc="left", fontsize=11, color=PRIMARY, fontweight="bold", pad=22)
    bx.set_xlim(left=0)
    _clean(bx, "x")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.12)
    out = save_capped(fig, path, fig_cfg["dpi"], max_mb)
    plt.close(fig)
    return out


def counts_figure(path, by_field, by_well, labels, fig_cfg, max_mb):
    plt = _pyplot()
    rows = by_well.reset_index(drop=True)
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    for k, lab in enumerate(labels):
        m = (rows["batch"] == lab).to_numpy()
        for j in np.flatnonzero(m):
            r = rows.iloc[j]
            f = by_field[(by_field["batch"] == lab) & (by_field["plate"] == r["plate"]) & (by_field["well"] == r["well"])]
            p = np.percentile(f["cells_per_megapixel"], [25, 50, 75])
            axes[0].hlines(y[j], p[0], p[2], color=SERIES[k], linewidth=2)
            axes[0].plot(p[1], y[j], "o", color=SERIES[k], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2,
                         label=lab if j == np.flatnonzero(m)[0] else None)
        for ax, col in ((axes[1], "share_spiking"), (axes[2], "share_qc_pass")):
            ax.plot(100 * rows.loc[m, col], y[m], "o", color=SERIES[k], markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.batch}  P{r.plate} {r.well}  ({r.n_fields} fields)" for r in rows.itertuples()], fontsize=8.5)
    for ax, title, xl in ((axes[0], "Cells per megapixel of field", "median and interquartile range over the well's fields"),
                          (axes[1], "Detected by spiking", "% of the well's cells"),
                          (axes[2], "Pass QC", "% of the well's cells")):
        ax.set_title(title, loc="left", fontsize=11, color=PRIMARY, fontweight="bold")
        ax.set_xlabel(xl)
        _clean(ax, "x")
    axes[0].set_xlim(left=0)
    axes[1].set_xlim(right=100)
    axes[2].set_xlim(right=100)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.subplots_adjust(left=0.19, right=0.98, top=0.92, bottom=0.12)
    out = save_capped(fig, path, fig_cfg["dpi"], max_mb)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def git_state():
    def git(*a):
        r = subprocess.run(["git", "-C", _REPO, *a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="JSON config, e.g. configs/compare_443screen2_vs_443screen2-2.json")
    ap.add_argument("--plan", action="store_true", help="print what would be read and written; write nothing")
    ap.add_argument("--no-upload", action="store_true", help="write to the config's `work` only")
    a = ap.parse_args(argv)
    config = load_config(a.config)
    mount, metric, sheets = config["mount"], config["snr_metric"], config["quartile_sheets"]
    snr_label = config.get("snr_label") or metric.replace("_", " ")
    if not os.path.ismount(mount["path"]):
        print(f"{mount['bucket']} is not mounted at {mount['path']} (scripts/run_dates.py mounts it)")
        return 2
    labels = [b["label"] for b in config["batches"]]
    wells = {b["label"]: complete_wells(b, mount) for b in config["batches"]}
    for b in config["batches"]:
        f = b["field"]
        print(f"{b['label']}: plates {b['plates']}, {b['feature_folder']}, {len(wells[b['label']])} complete wells "
              f"({' '.join(f'P{p}_{w}' for p, w, _ in wells[b['label']])}); sheet field: plate {f['plate']} well {f['well']} fov {f['fov']}")
        if not wells[b["label"]]:
            print(f"{b['label']}: no well has {MARKER}; nothing to compare")
            return 1
        if (int(f["plate"]), f["well"]) not in {(p, w) for p, w, _ in wells[b["label"]]}:
            print(f"{b['label']}: the sheet field's well is not complete")
            return 1
    out_dir = os.path.join(config["work"], "out")
    print(f"outputs -> {out_dir} -> {config['out']}")
    if a.plan:
        return 0

    import pandas as pd
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.join(out_dir, "_runs"), exist_ok=True)
    cells = pd.concat([load_cells(b, wells[b["label"]]) for b in config["batches"]], ignore_index=True)
    mp = {b["label"]: megapixels(b) for b in config["batches"]}
    tables = {}
    for name, by in (("batch", ["batch"]), ("well", ["batch", "plate", "well"]), ("field", ["batch", "plate", "well", "fov"])):
        parts = [summarize(cells[cells["batch"] == lab], metric, mp[lab], by) for lab in labels]
        tables[name] = pd.concat(parts, ignore_index=True)
        tables[name].to_csv(os.path.join(out_dir, f"summary_by_{name}.csv"), index=False, lineterminator="\n")
    cuts = {lab: quartile_cuts(cells.loc[cells["batch"] == lab, metric]) for lab in labels}
    for lab in labels:
        r = tables["batch"][tables["batch"]["batch"] == lab].iloc[0]
        print(f"{lab}: {r.n_fields} fields, {r.n_cells:,} cells, {r.cells_per_megapixel} per megapixel, "
              f"{100 * r.share_spiking:.1f}% by spiking, {100 * r.share_qc_pass:.1f}% pass QC, "
              f"{metric} quartile cut points {[round(c, 2) for c in cuts[lab]]}")

    pngs = {}
    pngs["snr_distribution.png"] = snr_figure(os.path.join(out_dir, "snr_distribution.png"), cells, tables["well"],
                                              metric, snr_label, labels, cuts, config["figures"], sheets["max_png_mb"])
    pngs["counts_by_well.png"] = counts_figure(os.path.join(out_dir, "counts_by_well.png"), tables["field"],
                                               tables["well"], labels, config["figures"], sheets["max_png_mb"])
    shown, fields = [], {}
    for q in (1, 2, 3, 4):
        sides = []
        for k, b in enumerate(config["batches"]):
            f = b["field"]
            fc = cells[(cells["batch"] == b["label"]) & (cells["plate"] == int(f["plate"])) & (cells["well"] == f["well"])
                       & (cells["fov"] == int(f["fov"]))]
            picked = pick_cells(fc, metric, cuts[b["label"]], q, sheets["cells_per_quartile"])
            data = load_field(b, mount, picked)
            fields[b["label"]] = dict(field=f, fov_name=data["fov_name"], n_cells=int(len(fc)))
            edges = [-np.inf] + cuts[b["label"]] + [np.inf]
            band = (f"SNR below {edges[1]:.1f}" if q == 1 else f"SNR above {edges[3]:.1f}" if q == 4
                    else f"SNR {edges[q - 1]:.1f} to {edges[q]:.1f}") + f" (this batch's quartile {q})"
            sides.append(dict(label=b["label"], colour=SERIES[k], picked=picked, data=data, band_text=band,
                              field_text=f"plate {f['plate']} well {f['well']} field {f['fov']}, {len(fc):,} cells in the field"))
            shown.append(picked.assign(quartile=q, fov_name=data["fov_name"]))
        name = f"quartile_{q}.png"
        pngs[name] = quartile_sheet(os.path.join(out_dir, name), q, sides, metric, snr_label, sheets)
        print(f"{name}: {' + '.join(str(len(s['picked'])) for s in sides)} cells, {pngs[name][0]} dpi, {pngs[name][1] / 1e6:.1f} MB")
    cols = ["quartile", "batch", "plate", "well", "fov", "fov_name", "cell_id", metric, "SNR_step", "noise_std",
            "n_spikes", "source", "qc_pass", "x_px", "y_px"]
    pd.concat(shown, ignore_index=True)[cols].to_csv(os.path.join(out_dir, "quartile_cells.csv"), index=False, lineterminator="\n")

    record = dict(name=config["name"], started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  pyali_git=git_state(), command=[os.path.relpath(__file__, _REPO)] + list(sys.argv[1:]), config=config,
                  wells_used={lab: [f"P{p}_{w}" for p, w, _ in wells[lab]] for lab in labels},
                  megapixels_per_field=mp, quartile_cut_points={lab: cuts[lab] for lab in labels}, sheet_fields=fields,
                  pngs={k: dict(dpi=v[0], bytes=v[1]) for k, v in pngs.items()})
    with open(os.path.join(out_dir, "_runs", "compare_run.json"), "w") as f:
        json.dump(record, f, indent=1)
    if a.no_upload:
        print(f"written to {out_dir} (not uploaded)")
        return 0
    rc = subprocess.run(["aws", "s3", "cp", out_dir, config["out"].rstrip("/") + "/", "--recursive", "--only-show-errors"]).returncode
    print(f"uploaded to {config['out']}" if rc == 0 else f"could not upload {out_dir} to {config['out']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
