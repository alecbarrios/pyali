#!/usr/bin/env python3
"""Visual QC of the featurization's spike detection for one field.

    python scripts/qc_features.py <results_dir> --mat <output_data.mat> --movie <frames1.bin>
                                  --profile 443screen2_v1 --out <folder> [--cells-per-quartile 3]

The field is recomputed with :func:`pyali.features.pipeline.featurize_fov` (same profile as the
run being checked), so every panel shows what the detector saw. Written to ``--out``:

``cells_sheet.png``     twelve cells, three from each quartile of spike SNR among the cells with
                        detected spikes; one row each:

    * spike map: crop of the corrected mean image with this cell's footprint outline and its
      localized spike positions, each neighbour in the crop in its own colour, and the
      segmentation mask outline (``qc_footprints.draw_spike_map``);
    * four spike-triggered average images of the raw movie (fluorescence drop shown positive),
      each in units of its own standard error per pixel and all on one colour range (+-6), so a
      class with few events is not mistaken for a strong pattern: at the spikes of 6 sigma or more, at the spikes between the
      detection threshold and 6 sigma, at the uncalled peaks between 3.5 sigma and the threshold,
      and, as a control, at peaks of the *sign-flipped* detection signal in the 4.5-6 band shown
      with its sign reversed;
    * the whole normalized trace with its low pass, stimulus epochs, baseline windows and tick
      rows for the detected spikes (two colours by class) and for pyali's own spike table;
    * a 1 s zoom on the window with the most detected spikes: the trace with ticks and onset
      marks (a spike within one frame of a neighbour's spike takes that neighbour's colour), and
      under it the matched-filtered trace in noise units with the threshold lines and every peak
      marked by class;
    * the kernel used and the cell's median spike waveform.

``preprocessing.png``   the same cells: raw trace with the fitted bleaching curve and baseline
                        windows; normalized trace with low pass, epochs and baseline medians.
``field_views.png``     the whole field: spike raster sorted by spike SNR with the number of cells
                        spiking per frame; peak heights of the detection signal against its
                        sign-flipped copy; spatial agreement per class; noise estimates.
``cells.csv``, ``field_summary.json``   the numbers behind them.

**Reading the spike-triggered images.** Events are chosen because the footprint-weighted trace
went up, so *inside the footprint* any event class shows the footprint, noise included. The
control panel shows what that selection alone produces. The independent evidence is in pixels
that carry no footprint weight: ``s`` in the panel titles is the regression slope of the class
image on the 6-sigma image over such pixels that respond reliably in the 6-sigma image. It is
near 0 for noise and near the ratio of spike sizes for real spikes, and is given with its
standard error; it is blank when the cell has too few strong spikes or too few such pixels.

``s`` is biased low: the pixels are chosen because they are bright in the reference image, which
inflates the reference there. To calibrate it, the strong spikes are split in two: the reference
is the image of every second strong spike, and ``self`` is the slope of the image of the other
half on it. If a class were as real as the strong spikes, its ``s`` would be about ``self`` times
the ratio of mean spike heights (given in the tables as ``expected_if_real``).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                             # noqa: E402
import json                                                                 # noqa: E402
import sys                                                                  # noqa: E402

import numpy as np                                                          # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import qc_footprints as qf                                                  # noqa: E402
from pyali.features import matlab_compat as mc                              # noqa: E402
from pyali.features import qc                                               # noqa: E402
from pyali.features.config import get_config                                # noqa: E402
from pyali.features.pipeline import featurize_fov                           # noqa: E402
from pyali.results import load_results                                      # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#c9c9c9"
C_STRONG, C_CALLED, C_UNCALLED, C_LOW, C_PYALI, C_EPOCH = "#f47230", "#00b894", "#8a8a8a", "#257de0", "#9a9a9a", "#dbe9fb"
FLOOR, STRONG = 3.5, 6.0
CLASSES = ("strong", "called", "uncalled", "control")
MIN_REF, MIN_EVENTS, MIN_PIXELS = 15, 10, 8      # MIN_REF: strong spikes in each half
Z_MAX = 6.0                                    # colour range of the spike-triggered images, in standard errors
STA_LAG, STA_MAX = 8, 150


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_movie(path, H, W, dtype="uint8"):
    """The whole movie in memory, ``(frames, H, W)``."""
    return np.fromfile(path, dtype=dtype).reshape(-1, H, W)


def even_subsample(frames, k):
    frames = np.asarray(frames, np.int64)
    if frames.size <= k:
        return frames
    return frames[np.unique(np.round(np.linspace(0, frames.size - 1, k)).astype(int))]


def class_frames(i, inter, cfg):
    """1-based spike/peak frames of cell ``i`` by class, plus the peak table.

    ``strong`` / ``called`` / ``uncalled`` come from :func:`pyali.features.qc.classify_peaks`;
    ``control`` are peaks of the sign-flipped detection signal whose height falls in the
    ``called`` band (threshold .. 6 sigma), refined the same way on the flipped high pass."""
    pk = qc.classify_peaks(inter["conv"][i], inter["highpass"][i], inter["detection_noise"][i], cfg, FLOOR, STRONG)
    out = {c: pk["frame"][pk["cls"] == c] for c in ("strong", "called", "uncalled")}
    nf, nh = qc.peaks_by_height(inter["conv"][i], inter["detection_noise"][i], cfg, min_sigma=FLOOR, flip=True)
    band = (nh > cfg.spike_snr_threshold) & (nh < STRONG)
    out["control"] = qc.refine_frames(nf[band], -np.asarray(inter["highpass"][i]), cfg)
    return out, pk, (nf, nh)


def sta_image(movie, frames1, r0, c0, size):
    """Spike-triggered average over the crop at 1-based ``frames1`` (drop shown positive), and the
    number of events used; ``(None, 0)`` when none is usable."""
    fr = even_subsample(np.asarray(frames1, np.int64) - 1, STA_MAX)
    fr = fr[(fr >= STA_LAG) & (fr < movie.shape[0])]
    if fr.size == 0:
        return None, 0
    return qf.sta_crop(movie, fr, r0, c0, size, lag=STA_LAG, max_frames=10 ** 9), int(fr.size)


def pixel_diff_sigma(movie, r0, c0, size, n=240, seed=0):
    """Per-pixel standard deviation of ``F[t] - F[t - lag]`` over ``n`` frames spread through the
    movie: the single-event noise of a spike-triggered image."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.choice(np.arange(STA_LAG, movie.shape[0]), size=min(n, movie.shape[0] - STA_LAG), replace=False))
    d = movie[t, r0:r0 + size, c0:c0 + size].astype(np.float64) - movie[t - STA_LAG, r0:r0 + size, c0:c0 + size]
    return d.std(axis=0, ddof=1)


def spatial_slope(ref, n_ref, img, n_img, weightless, sigma):
    """Slope of a class image on the strong-spike image over pixels with no footprint weight that
    respond reliably in the strong image (more than 3 standard errors). ``(slope, se, n_pixels)``;
    NaN when there are too few events or pixels."""
    if ref is None or img is None or n_ref < MIN_REF or n_img < MIN_EVENTS:
        return np.nan, np.nan, 0
    U = weightless & (ref > 3.0 * sigma / np.sqrt(n_ref))
    if int(U.sum()) < MIN_PIXELS:
        return np.nan, np.nan, int(U.sum())
    den = float(np.sum(ref[U] ** 2))
    slope = float(np.sum(ref[U] * img[U]) / den)
    se = float(np.sqrt(np.sum(ref[U] ** 2 * sigma[U] ** 2 / n_img)) / den)
    return slope, se, int(U.sum())


def neighbour_coincidence(centers, spikes_by_cell, radius=12.0, tol=1):
    """Per cell: share of its spikes within ``tol`` frames of a spike of another cell whose centre
    is within ``radius`` px, and that neighbour count."""
    from scipy.spatial import cKDTree
    tree = cKDTree(centers)
    share = np.full(len(centers), np.nan)
    n_nb = np.zeros(len(centers), int)
    for i, nb in enumerate(tree.query_ball_point(centers, radius)):
        mine = spikes_by_cell[i]
        others = [spikes_by_cell[j] for j in nb if j != i and spikes_by_cell[j].size]
        n_nb[i] = len([j for j in nb if j != i])
        if mine.size == 0:
            continue
        if not others:
            share[i] = 0.0
            continue
        pool = np.unique(np.concatenate(others))
        j = np.searchsorted(pool, mine)
        d = np.minimum(np.abs(mine - pool[np.clip(j - 1, 0, pool.size - 1)]), np.abs(pool[np.clip(j, 0, pool.size - 1)] - mine))
        share[i] = float((d <= tol).mean())
    return share, n_nb


def analyse(results_dir, mat, movie_path, profile="443screen2_v1", overrides=None, crop=48, stat_crop=32,
            per_quartile=3):
    """Everything the figures and tables need for one field (a dict)."""
    cfg = get_config(profile, overrides)
    R = load_results(results_dir)
    out = featurize_fov(results_dir, mat, cfg=cfg, keep_intermediates=True)
    I, ca, ev, P = out["intermediates"], out["cells_analysis"].reset_index(drop=True), out["spike_events"], out["protocol"]
    H, W = int(R.attrs["height"]), int(R.attrs["width"])
    params = out["fov_metadata"]["params"]
    movie = load_movie(movie_path, H, W, str(params.get("read_dtype", "uint8")))
    n = len(ca)
    cid = ca.cell_id.to_numpy()
    by_cell = {c: g for c, g in ev.groupby("cell_id", sort=False)}
    spikes = [np.sort(by_cell[c].spike_frames.to_numpy().astype(np.int64)) if c in by_cell else np.zeros(0, np.int64) for c in cid]

    frames, peaks, flipped = [None] * n, [None] * n, [None] * n
    for i in range(n):
        if I["valid_cell"][i]:
            frames[i], peaks[i], flipped[i] = class_frames(i, I, cfg)
            got = np.unique(np.r_[frames[i]["strong"], frames[i]["called"]])
            if not np.array_equal(got, spikes[i]):
                raise RuntimeError(f"cell {cid[i]}: peak classes do not reproduce the detected spikes")

    # spatial agreement for every cell with enough events (small crop)
    kinds = CLASSES[1:] + ("self",)
    slopes = {c: np.full(n, np.nan) for c in kinds}
    slope_se = {c: np.full(n, np.nan) for c in kinds}
    n_ev = {c: np.zeros(n, int) for c in CLASSES}
    mean_height = {c: np.full(n, np.nan) for c in ("strong", "called", "uncalled")}
    for i in range(n):
        if frames[i] is None:
            continue
        for c in CLASSES:
            n_ev[c][i] = frames[i][c].size
        for c in mean_height:
            h = peaks[i]["height"][peaks[i]["cls"] == c]
            if h.size:
                mean_height[c][i] = float(h.mean())
        strong = frames[i]["strong"]
        if strong.size < 2 * MIN_REF:
            continue
        r0, c0 = qf.crop_window(R.centers[i], H, W, stat_crop)
        ref, n_ref = sta_image(movie, strong[0::2], r0, c0, stat_crop)           # reference: every second strong spike
        sig = pixel_diff_sigma(movie, r0, c0, stat_crop, seed=i)
        weightless = R.footprints.plane(i)[r0:r0 + stat_crop, c0:c0 + stat_crop] == 0
        for c in kinds:
            img, k = sta_image(movie, strong[1::2] if c == "self" else frames[i][c], r0, c0, stat_crop)
            if c == "control" and img is not None:
                img = -img
            slopes[c][i], slope_se[c][i], _ = spatial_slope(ref, n_ref, img, k, weightless, sig)

    # field-wide numbers
    ctrl = qc.control_counts(I["conv"], I["detection_noise"], cfg, (FLOOR, cfg.spike_snr_threshold, STRONG),
                             rows=np.flatnonzero(I["valid_cell"]), exclude=qc.edge_mask(P))
    bi = P.baseline_frames - 1
    with np.errstate(invalid="ignore"):
        cb = I["conv"][:, bi].astype(np.float64)
        robust = 1.4826 * np.nanmedian(np.abs(cb - np.nanmedian(cb, axis=1, keepdims=True)), axis=1)
    share, n_nb = neighbour_coincidence(R.centers, spikes)
    rows, quart = qc.pick_cells(ca.SNR_spike.to_numpy(), ca.n_spikes.to_numpy() > 0, per_quartile)
    return dict(cfg=cfg, R=R, out=out, movie=movie, frames=frames, peaks=peaks, flipped=flipped, spikes=spikes,
                slopes=slopes, slope_se=slope_se, n_ev=n_ev, mean_height=mean_height, control=ctrl, robust_noise=robust,
                neighbour_share=share, n_neighbours=n_nb, picked=rows, quartile=quart, crop=crop, H=H, W=W)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _clean(ax, ticks=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
    if not ticks:
        ax.set_xticks([]), ax.set_yticks([])


def _shade_epochs(ax, P, lo=None, hi=None):
    for e in P.stim_epochs:
        a, b = (e.start_frame - 1) / P.fps, e.end_frame / P.fps
        if lo is None or (b > lo and a < hi):
            ax.axvspan(a, b, color=C_EPOCH, lw=0, zorder=0)


def cells_sheet(A, out_png, dpi=130):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R, out, cfg, P = A["R"], A["out"], A["cfg"], A["out"]["protocol"]
    I, ca, nm = out["intermediates"], out["cells_analysis"].reset_index(drop=True), out["normalized"]
    ev = out["spike_events"]
    rows = A["picked"]
    n_rows = max(len(rows), 1)
    fps, T, size = P.fps, P.n_frames, A["crop"]
    fig = plt.figure(figsize=(25, 2.25 * n_rows + 1.3), dpi=dpi)
    gs = fig.add_gridspec(n_rows * 2, 8, width_ratios=[1.15, 0.8, 0.8, 0.8, 0.8, 4.6, 3.3, 0.95],
                          hspace=0.55, wspace=0.14, left=0.012, right=0.992,
                          top=1 - 1.0 / (2.25 * n_rows + 1.3), bottom=0.5 / (2.25 * n_rows + 1.3))
    t = np.arange(T) / fps
    thr = cfg.spike_snr_threshold
    for r, i in enumerate(rows):
        i = int(i)
        r0, c0 = qf.crop_window(R.centers[i], A["H"], A["W"], size)
        fr = A["frames"][i]
        # --- spike map --- #
        ax = fig.add_subplot(gs[2 * r:2 * r + 2, 0])
        cmap = qf.draw_spike_map(ax, R, [i], r0, c0, size)
        ax.contour(R.images["binary_map"][r0:r0 + size, c0:c0 + size].astype(float), levels=[0.5], colors="white",
                   linewidths=0.35, alpha=0.7)
        if r == 0:
            ax.set_title("corrected image, footprint,\nlocalized spikes", fontsize=7.5, color=INK)
        # --- spike-triggered images --- #
        imgs = {}
        for c in CLASSES:
            img, k = sta_image(A["movie"], fr[c], r0, c0, size)
            imgs[c] = (None if img is None else (-img if c == "control" else img), k)
        sig = pixel_diff_sigma(A["movie"], r0, c0, size, seed=i)                # single-event noise per pixel
        plane = R.footprints.plane(i)[r0:r0 + size, c0:c0 + size]
        heads = {"strong": f"≥{STRONG:g}σ", "called": f"{thr:g}–{STRONG:g}σ (added)", "uncalled": f"{FLOOR:g}–{thr:g}σ uncalled",
                 "control": f"flipped {thr:g}–{STRONG:g}σ"}
        for k_, c in enumerate(CLASSES):
            ax = fig.add_subplot(gs[2 * r:2 * r + 2, 1 + k_])
            img, k = imgs[c]
            if img is not None:                                                     # in standard errors, one scale for all
                ax.imshow(img / np.maximum(sig / np.sqrt(k), 1e-12), cmap="RdBu_r", vmin=-Z_MAX, vmax=Z_MAX,
                          interpolation="nearest")
                qf._half_max_contour(ax, plane, "black", 0.7)
            else:
                ax.text(0.5, 0.5, "no events", transform=ax.transAxes, ha="center", va="center", fontsize=7, color=MUTED)
            s = "" if c == "strong" or not np.isfinite(A["slopes"][c][i]) else \
                f"  s={A['slopes'][c][i]:.2f}±{A['slope_se'][c][i]:.2f}"
            ax.set_title(f"{heads[c]}\nn={fr[c].size}{s}", fontsize=6.8, color=INK)
            _clean(ax, ticks=False)
        # --- full trace --- #
        ax = fig.add_subplot(gs[2 * r:2 * r + 2, 5])
        tr = nm[i]
        _shade_epochs(ax, P)
        ax.plot(t, tr, color=INK, lw=0.4)
        ax.plot(t, I["lowpass"][i], color=C_LOW, lw=0.8)
        lo_y, hi_y = float(np.nanmin(tr)), float(np.nanmax(tr))
        span = max(hi_y - lo_y, 1e-6)
        y1, y2, y3 = hi_y + 0.05 * span, hi_y + 0.13 * span, hi_y + 0.21 * span
        ax.vlines((fr["strong"] - 1) / fps, y1, y2, color=C_STRONG, lw=0.7)
        ax.vlines((fr["called"] - 1) / fps, y1, y2, color=C_CALLED, lw=0.7)
        py = R.spikes.frame.to_numpy()[R.spikes.cell_row.to_numpy() == i]
        ax.vlines(py / fps, y2 + 0.02 * span, y3, color=C_PYALI, lw=0.6)
        for b in P.baseline_periods:
            ax.plot([(b[0] - 1) / fps, b[-1] / fps], [lo_y - 0.06 * span] * 2, color=MUTED, lw=2.2, solid_capstyle="butt")
        w0 = qc.busiest_window(np.r_[fr["strong"], fr["called"]], T, int(round(fps)), fr["uncalled"])
        ax.axvspan(w0 / fps, (w0 + fps) / fps, ymin=0, ymax=0.03, color=INK, lw=0)
        ax.set_xlim(0, T / fps)
        ax.set_ylim(lo_y - 0.1 * span, y3 + 0.03 * span)
        c_ = ca.iloc[i]
        flags = [k for k, v in (("QC fail", not c_.qc_pass), ("mixed", c_.qc_mixed_trace), ("abnormal SNR", c_.qc_abnormal_SNR)) if v]
        ax.set_title(f"{c_.cell_id}   spike SNR {c_.SNR_spike:.1f} (quartile {A['quartile'][r]})   spikes: {fr['strong'].size} at ≥{STRONG:g}σ + "
                     f"{fr['called'].size} added   uncalled peaks: {fr['uncalled'].size}   kernel: {c_.kernel_source}"
                     f"   pyali table: {py.size}" + (f"   [{', '.join(flags)}]" if flags else ""),
                     fontsize=7.6, loc="left", color=INK)
        _clean(ax)
        if r == len(rows) - 1:
            ax.set_xlabel("time (s); black bar = the 1 s zoom, gray bars = baseline windows", fontsize=7.5)
        # --- zoom: trace --- #
        lo, hi = w0, min(w0 + int(round(fps)), T)
        sl = slice(lo, hi)
        ax = fig.add_subplot(gs[2 * r, 6])
        _shade_epochs(ax, P, lo / fps, hi / fps)
        ax.plot(t[sl], tr[sl], color=INK, lw=0.55)
        zs = float(np.nanmax(tr[sl])) - float(np.nanmin(tr[sl])) + 1e-6
        ztop = float(np.nanmax(tr[sl]))
        nb_spikes = {k: A["spikes"][k] for k in cmap if k != i}
        mine = ev[ev.cell_id == c_.cell_id]
        onset = dict(zip(mine.spike_frames.to_numpy().astype(int), mine.onset_frames.to_numpy().astype(int)))
        for cls, col in (("strong", C_STRONG), ("called", C_CALLED)):
            for f in fr[cls][(fr[cls] > lo) & (fr[cls] <= hi)]:
                colour = col
                for k, s_ in nb_spikes.items():
                    if s_.size and np.min(np.abs(s_ - f)) <= 1:
                        colour = cmap[k]
                        break
                ax.vlines((f - 1) / fps, ztop + 0.05 * zs, ztop + 0.2 * zs, color=colour, lw=1.0)
                o = onset.get(int(f), -1)
                if o > 0:
                    ax.plot((o - 1) / fps, tr[o - 1], marker="^", ms=2.2, color=colour, mew=0)
        ax.set_xlim(lo / fps, hi / fps)
        ax.set_ylim(float(np.nanmin(tr[sl])) - 0.05 * zs, ztop + 0.24 * zs)
        ax.set_xticklabels([])
        _clean(ax)
        # --- zoom: detection signal --- #
        ax = fig.add_subplot(gs[2 * r + 1, 6])
        z = I["conv"][i].astype(np.float64) / I["detection_noise"][i]
        ax.plot(t[sl], z[sl], color=INK, lw=0.55)
        ax.axhline(thr, color=C_CALLED, lw=0.8)
        ax.axhline(STRONG, color=C_STRONG, lw=0.8, ls=(0, (4, 2)))
        ax.axhline(FLOOR, color=C_UNCALLED, lw=0.7, ls=(0, (1, 2)))
        pk = A["peaks"][i]
        m = (pk["peak_frame"] > lo) & (pk["peak_frame"] <= hi)
        for cls, col, kw in (("strong", C_STRONG, dict(marker="o", mfc=C_STRONG)), ("called", C_CALLED, dict(marker="s", mfc=C_CALLED)),
                             ("uncalled", C_UNCALLED, dict(marker="o", mfc="none"))):
            mm = m & (pk["cls"] == cls)
            ax.plot((pk["peak_frame"][mm] - 1) / fps, pk["height"][mm], ls="none", ms=3.2, mec=col, mew=0.8, **kw)
        ax.set_xlim(lo / fps, hi / fps)
        ax.set_ylim(min(-3.0, float(np.nanmin(z[sl]))), max(8.0, float(np.nanmax(z[sl])) * 1.08))
        ax.set_ylabel("σ", fontsize=7, color=INK)
        _clean(ax)
        if r == len(rows) - 1:
            ax.set_xlabel("time (s), 1 s zoom", fontsize=7.5)
        # --- kernel --- #
        ax = fig.add_subplot(gs[2 * r:2 * r + 2, 7])
        k = I["kernel"][i].astype(np.float64)
        half = (k.size - 1) // 2
        if c_.kernel_source != "none":
            ax.plot(np.arange(-half, half + 1) * 1000.0 / fps, k / max(k[half], 1e-12), color=C_LOW, lw=1.2)
        wv = out["waveforms"][(ev.cell_id == c_.cell_id).to_numpy()]
        wv = wv[np.isfinite(wv).all(axis=1)] if len(wv) else wv
        if len(wv):
            med = np.median(wv, axis=0)
            med = med - np.median(med[:10])
            pre = cfg.spike_extract_pre_frames
            ax.plot((np.arange(med.size) - pre) * 1000.0 / fps, med / max(med[pre], 1e-12), color=INK, lw=0.9, ls=(0, (3, 1.5)))
        ax.set_xlim(-half * 1000.0 / fps, half * 1000.0 / fps)
        ax.set_title(f"kernel ({c_.kernel_source})", fontsize=6.8, color=INK)
        _clean(ax)
        ax.set_yticks([])
        if r == len(rows) - 1:
            ax.set_xlabel("ms", fontsize=7.5)
    handles = [Line2D([], [], color=C_STRONG, lw=1.5, label=f"spike ≥{STRONG:g}σ"),
               Line2D([], [], color=C_CALLED, lw=1.5, label=f"spike {thr:g}–{STRONG:g}σ (added by the {thr:g}σ threshold)"),
               Line2D([], [], color=C_UNCALLED, marker="o", mfc="none", ls="none", ms=4, label=f"uncalled peak {FLOOR:g}–{thr:g}σ"),
               Line2D([], [], color=C_PYALI, lw=1.5, label="pyali spike table"),
               Line2D([], [], color=C_LOW, lw=1.5, label="low pass / kernel"),
               Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="median spike waveform")]
    fig.legend(handles=handles, loc="upper right", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.992, 1.0))
    name = os.path.basename(str(out["fov_metadata"].get("fov_dir", "")).rstrip("/"))
    fig.suptitle(f"{name}   profile {cfg.profile}: threshold {thr:g}σ, kernel fallback {cfg.kernel_fallback}. "
                 f"Spike-triggered images: fluorescence drop positive (red), in standard errors (colour range ±{Z_MAX:g}); "
                 "s = agreement with the ≥6σ image on pixels outside the footprint (0 = noise). Traces in −ΔF/F0.", fontsize=9, x=0.012, ha="left", y=1 - 0.28 / (2.25 * n_rows + 1.3), color=INK)
    fig.savefig(out_png)
    plt.close(fig)


def preprocessing_sheet(A, out_png, dpi=120):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R, out, P = A["R"], A["out"], A["out"]["protocol"]
    I, ca, nm = out["intermediates"], out["cells_analysis"].reset_index(drop=True), out["normalized"]
    rows = A["picked"]
    n_rows = max(len(rows), 1)
    T, fps = P.n_frames, P.fps
    t = np.arange(T) / fps
    x = np.arange(T) / (T - 1)
    fig, axes = plt.subplots(n_rows, 2, figsize=(18, 1.55 * n_rows + 0.9), dpi=dpi, squeeze=False)
    for r, i in enumerate(rows):
        i = int(i)
        raw = R.traces[i].astype(np.float64)
        ax = axes[r, 0]
        for b in P.baseline_periods:
            ax.axvspan((b[0] - 1) / fps, b[-1] / fps, color="#e6e6e6", lw=0, zorder=0)
        ax.plot(t, raw, color=INK, lw=0.35)
        p = I["exp_fit_params"][i]
        p = p[np.isfinite(p)]
        if p.size:
            ax.plot(t, mc.exp_eval(p, x)[0], color=C_STRONG, lw=1.1)
        ax.set_title(f"{ca.cell_id[i]}   raw trace, fitted bleaching curve ({'double' if p.size == 4 else 'single'} exponential), "
                     f"baseline windows shaded", fontsize=7.5, loc="left", color=INK)
        ax.set_xlim(0, T / fps)
        _clean(ax)
        ax = axes[r, 1]
        _shade_epochs(ax, P)
        ax.plot(t, nm[i], color=INK, lw=0.35)
        ax.plot(t, I["lowpass"][i], color=C_LOW, lw=0.9)
        mids = [(np.median(b) - 1) / fps for b in P.baseline_periods]
        meds = [float(np.nanmedian(nm[i][b - 1])) for b in P.baseline_periods]
        ax.plot(mids, meds, ls="none", marker="o", ms=4, mfc="white", mec=C_STRONG, mew=1.1, zorder=5)
        ax.axhline(0, color=GRID, lw=0.6, zorder=1)
        ax.set_title(f"normalized (−ΔF/F0) with low pass; circles = baseline-window medians "
                     f"(range before drift removal {ca.residual_drift_range[i]:.3f})", fontsize=7.5, loc="left", color=INK)
        ax.set_xlim(0, T / fps)
        _clean(ax)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def field_views(A, out_png, dpi=130):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, cfg, P = A["out"], A["cfg"], A["out"]["protocol"]
    I, ca = out["intermediates"], out["cells_analysis"].reset_index(drop=True)
    fps, T, thr = P.fps, P.n_frames, cfg.spike_snr_threshold
    fig = plt.figure(figsize=(19, 11.5), dpi=dpi)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.7, 3.2, 2.6], hspace=0.32, wspace=0.2, left=0.05, right=0.985, top=0.95, bottom=0.06)
    # raster
    snr = ca.SNR_spike.to_numpy()
    order = [i for i in np.argsort(-np.nan_to_num(snr, nan=-1.0), kind="stable") if A["spikes"][i].size]
    xs = np.concatenate([(A["spikes"][i] - 1) / fps for i in order]) if order else np.zeros(0)
    ys = np.concatenate([np.full(A["spikes"][i].size, k) for k, i in enumerate(order)]) if order else np.zeros(0)
    ax0 = fig.add_subplot(gs[0, :])
    pop = np.zeros(T)
    for i in order:
        pop[A["spikes"][i] - 1] += 1
    _shade_epochs(ax0, P)
    ax0.plot(np.arange(T) / fps, pop, color=INK, lw=0.5)
    ax0.set_xlim(0, T / fps)
    ax0.set_ylabel("cells spiking\nin the frame", fontsize=8)
    ax0.set_xticklabels([])
    ax0.set_title(f"Spike raster, {len(order)} cells with spikes sorted by spike SNR (highest at the top); "
                  f"largest count in one frame: {int(pop.max())} cells", fontsize=9.5, loc="left", color=INK)
    _clean(ax0)
    ax = fig.add_subplot(gs[1, :])
    _shade_epochs(ax, P)
    ax.plot(xs, ys, ls="none", marker=",", color=INK, alpha=0.7)
    ax.set_xlim(0, T / fps), ax.set_ylim(len(order), -1)
    ax.set_xlabel("time (s)", fontsize=8), ax.set_ylabel("cell (rank by spike SNR)", fontsize=8)
    _clean(ax)
    # peak heights against the flipped control
    ax = fig.add_subplot(gs[2, 0])
    bins = np.arange(FLOOR, 14.01, 0.25)
    src = np.asarray(I["kernel_source"])
    for kind, ls in (("own", "-"), ("field_median", (0, (4, 2))), ("none", (0, (1, 1.5)))):
        m = [i for i in range(len(ca)) if A["peaks"][i] is not None and src[i] == kind and ca.qc_pass[i]]
        if not m:
            continue
        pos = np.concatenate([A["peaks"][i]["height"] for i in m])
        neg = np.concatenate([A["flipped"][i][1] for i in m])
        hp, _ = np.histogram(pos, bins)
        hn, _ = np.histogram(neg, bins)
        c = (bins[:-1] + bins[1:]) / 2
        ax.plot(c, np.maximum(hp, 0.5), color=INK, lw=1.3, ls=ls, label=f"trace, kernel {kind.replace('_', ' ')} ({len(m)} cells)")
        ax.plot(c, np.maximum(hn, 0.5), color=C_STRONG, lw=1.3, ls=ls, label="sign-flipped, same cells")
    ax.set_yscale("log")
    ax.axvline(thr, color=C_CALLED, lw=1.0), ax.axvline(STRONG, color=MUTED, lw=0.9, ls=(0, (4, 2)))
    ax.set_xlabel("peak height of the detection signal (σ)", fontsize=8), ax.set_ylabel("peaks per 0.25σ", fontsize=8)
    ax.set_title(f"Peak heights: trace against its sign-flipped copy (green = {thr:g}σ, dashed = {STRONG:g}σ)\n"
                 "Flipped peaks include the troughs that follow spikes, so they are not all noise",
                 fontsize=8.5, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7)
    _clean(ax)
    # spatial agreement
    ax = fig.add_subplot(gs[2, 1])
    b2 = np.linspace(-0.6, 1.4, 41)
    for c, col, lab in (("self", INK, f"other half of the ≥{STRONG:g}σ spikes"), ("called", C_CALLED, f"spikes {thr:g}–{STRONG:g}σ"),
                        ("uncalled", C_UNCALLED, f"uncalled {FLOOR:g}–{thr:g}σ"), ("control", C_STRONG, "sign-flipped control")):
        v = A["slopes"][c]
        v = v[np.isfinite(v)]
        if v.size:
            ax.hist(np.clip(v, b2[0], b2[-1]), bins=b2, histtype="step", color=col, lw=1.4,
                    label=f"{lab}: median {np.median(v):.2f} ({v.size} cells)")
    ax.axvline(0, color=GRID, lw=0.8)
    ax.set_xlabel("s: agreement with the ≥6σ image on pixels outside the footprint", fontsize=8), ax.set_ylabel("cells", fontsize=8)
    ax.set_title("Agreement with strong spikes outside the footprint\n(0 = noise; black = strong spikes against themselves)",
                 fontsize=8.5, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=7)
    _clean(ax)
    # noise estimates
    ax = fig.add_subplot(gs[2, 2])
    sd, rb = np.asarray(I["detection_noise"], float), A["robust_noise"]
    ok = np.isfinite(sd) & np.isfinite(rb) & (rb > 0) & ca.qc_pass.to_numpy()
    ratio = sd[ok] / rb[ok]
    ax.hist(np.clip(ratio, 0.8, 1.6), bins=np.linspace(0.8, 1.6, 41), color=C_LOW)
    ax.axvline(1.0, color=GRID, lw=0.8)
    ax.set_xlabel("detection noise: standard deviation ÷ robust estimate", fontsize=8), ax.set_ylabel("cells", fontsize=8)
    ax.set_title(f"Noise estimate\n(median ratio {np.median(ratio):.3f}; above 1.1 in {100 * (ratio > 1.1).mean():.1f}% of cells)",
                 fontsize=8.5, loc="left", color=INK)
    _clean(ax)
    fig.savefig(out_png)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def tables(A, out_dir):
    import pandas as pd
    out, cfg = A["out"], A["cfg"]
    I, ca = out["intermediates"], out["cells_analysis"].reset_index(drop=True)
    rows = []
    for r, i in enumerate(A["picked"]):
        i = int(i)
        d = dict(cell_id=ca.cell_id[i], quartile=int(A["quartile"][r]), SNR_spike=float(ca.SNR_spike[i]), qc_pass=bool(ca.qc_pass[i]),
                 kernel_source=str(ca.kernel_source[i]), neighbour_coincidence=float(A["neighbour_share"][i]))
        for c in CLASSES:
            d[f"n_{c}"] = int(A["n_ev"][c][i])
        for c in CLASSES[1:] + ("self",):
            d[f"s_{c}"], d[f"s_{c}_se"] = float(A["slopes"][c][i]), float(A["slope_se"][c][i])
        rows.append(d)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "cells.csv"), index=False)

    qp = ca.qc_pass.to_numpy()
    src = np.asarray(I["kernel_source"])
    ctl = A["control"]
    thresholds = (FLOOR, cfg.spike_snr_threshold, STRONG)
    noise = {}
    for name, m in [("all", qp)] + [(s, qp & (src == s)) for s in ("own", "field_median", "none")]:
        if not m.any():
            continue
        noise[name] = {}
        for k, t in enumerate(thresholds):
            est = float((ctl["neg_far"][m, k] / np.maximum(ctl["exposure"][m, k], 1e-9)).sum())
            pos = int(ctl["pos"][m, k].sum())
            noise[name][f"{t:g}"] = dict(cells=int(m.sum()), peaks=pos, noise_estimate=est, noise_share=est / max(pos, 1),
                                         flipped_peaks=int(ctl["neg"][m, k].sum()), kept_frames=float(np.mean(ctl["exposure"][m, k])))

    def stat(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        return dict(cells=int(v.size), median=float(np.median(v)) if v.size else None,
                    p25=float(np.percentile(v, 25)) if v.size else None, p75=float(np.percentile(v, 75)) if v.size else None)
    spatial = {c: stat(A["slopes"][c]) for c in CLASSES[1:] + ("self",)}
    have = np.isfinite(A["slopes"]["self"])
    for c in ("called", "uncalled"):                 # what s would be if the class were as real as the strong spikes
        m = have & np.isfinite(A["slopes"][c])
        ratio = A["mean_height"][c][m] / A["mean_height"]["strong"][m]
        spatial[c]["expected_if_real"] = float(np.median(A["slopes"]["self"][m] * ratio)) if m.any() else None
        spatial[c]["height_ratio_to_strong"] = float(np.median(ratio)) if m.any() else None
    sd, rb = np.asarray(I["detection_noise"], float), A["robust_noise"]
    ok = np.isfinite(sd) & np.isfinite(rb) & (rb > 0) & qp
    share = A["neighbour_share"][qp & (ca.n_spikes.to_numpy() >= 5) & (A["n_neighbours"] > 0)]
    S = dict(fov=os.path.basename(str(out["fov_metadata"].get("fov_dir", "")).rstrip("/")), profile=cfg.profile,
             threshold=cfg.spike_snr_threshold, kernel_fallback=cfg.kernel_fallback,
             n_cells=int(len(ca)), n_qc_pass=int(qp.sum()), n_cells_with_spikes=int((ca.n_spikes > 0).sum()),
             n_spikes=int(ca.n_spikes.sum()), kernel_source={k: int(v) for k, v in zip(*np.unique(src, return_counts=True))},
             events={c: int(A["n_ev"][c][qp].sum()) for c in CLASSES},
             noise=noise, spatial_agreement=spatial,
             noise_sd_over_robust=dict(median=float(np.median(sd[ok] / rb[ok])), share_above_1p1=float((sd[ok] / rb[ok] > 1.1).mean())),
             neighbour_coincidence=dict(cells=int(share.size), median=float(np.nanmedian(share)) if share.size else None,
                                        share_of_cells_above_0p2=float((share > 0.2).mean()) if share.size else None),
             picked_cells=[r["cell_id"] for r in rows])
    with open(os.path.join(out_dir, "field_summary.json"), "w") as f:
        json.dump(S, f, indent=1)
    return S


def run(results_dir, mat, movie_path, out_dir, profile="443screen2_v1", overrides=None, per_quartile=3, crop=48):
    os.makedirs(out_dir, exist_ok=True)
    A = analyse(results_dir, mat, movie_path, profile, overrides, crop=crop, per_quartile=per_quartile)
    cells_sheet(A, os.path.join(out_dir, "cells_sheet.png"))
    preprocessing_sheet(A, os.path.join(out_dir, "preprocessing.png"))
    field_views(A, os.path.join(out_dir, "field_views.png"))
    S = tables(A, out_dir)
    A["out"]["spike_events"].to_parquet(os.path.join(out_dir, "spike_events_check.parquet"), index=False)
    return S


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", help="a pyali result folder (cells.parquet, spikes.parquet, signals.h5, fov_metadata.json)")
    ap.add_argument("--mat", required=True, help="the field's output_data.mat")
    ap.add_argument("--movie", required=True, help="the field's frames1.bin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--cells-per-quartile", type=int, default=3)
    ap.add_argument("--crop", type=int, default=48)
    a = ap.parse_args(argv)
    overrides = dict(x.split("=", 1) for x in a.overrides)
    S = run(a.results_dir, a.mat, a.movie, a.out, a.profile, overrides, a.cells_per_quartile, a.crop)
    print(f"[qc] {S['fov']}: {S['n_spikes']} spikes in {S['n_cells_with_spikes']} cells; noise share at the threshold "
          f"{100 * S['noise']['all'][format(S['threshold'], 'g')]['noise_share']:.1f}% -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
