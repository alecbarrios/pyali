"""Helpers for checking the spike detection: peaks of the matched-filtered trace by height, the
sign-flipped control, and the class of each detected spike.

Heights are in units of the cell's detection noise (the standard deviation of the
matched-filtered trace over the baseline windows), the unit the threshold is set in. The peak
rule is the detector's own (:func:`pyali.features.matlab_compat.findpeaks` with the minimum
spacing of the settings), so the peaks at or above the detection threshold are exactly the ones
the detector starts from; because taller peaks are visited first, lowering the floor never
changes which taller peaks survive.
"""
import numpy as np

from . import matlab_compat as mc


def peaks_by_height(conv_row, noise, cfg, min_sigma=3.5, flip=False):
    """Peaks of one cell's matched-filtered trace at or above ``min_sigma``.

    Returns ``(frames, heights)``: 1-based frames in ascending order and heights in noise units.
    ``flip`` runs the same rule on the sign-flipped trace: noise is symmetric and spikes are not,
    so those peaks estimate how many of the real ones are noise.
    """
    if not np.isfinite(noise) or noise <= 0:
        return np.zeros(0, np.int64), np.zeros(0)
    det = np.asarray(conv_row, dtype=np.float64)
    det = np.where(np.isfinite(det), det, 0.0)
    if flip:
        det = -det
    thr = float(min_sigma) * float(noise)
    if det.max() <= thr:
        return np.zeros(0, np.int64), np.zeros(0)
    idx = mc.findpeaks(det, min_height=thr, min_distance=cfg.min_peak_distance_frames)
    return idx + 1, det[idx] / float(noise)


def refine_frames(frames, highpass_row, cfg):
    """The detector's refinement: each peak moves to the largest high-pass value within
    ``peak_refine_radius_frames`` (TEF:707-729). 1-based frames in, 1-based frames out, same order."""
    frames = np.asarray(frames, np.int64)
    if frames.size == 0:
        return frames
    hp = np.asarray(highpass_row)
    off = np.arange(-cfg.peak_refine_radius_frames, cfg.peak_refine_radius_frames + 1)
    idx = np.clip(frames[:, None] + off[None, :], 1, hp.size)
    return idx[np.arange(idx.shape[0]), np.argmax(hp[idx - 1], axis=1)]


def classify_peaks(conv_row, highpass_row, noise, cfg, floor=3.5, strong=6.0):
    """Every peak at or above ``floor`` with its spike frame and class.

    Returns a dict of arrays, one entry per peak: ``peak_frame`` (matched-filter peak),
    ``frame`` (after refinement; equals the frame in ``spike_events`` for called peaks),
    ``height`` (noise units) and ``cls``: ``'strong'`` (>= ``strong``), ``'called'``
    (detection threshold up to ``strong``) or ``'uncalled'`` (``floor`` up to the threshold).
    """
    pf, h = peaks_by_height(conv_row, noise, cfg, min_sigma=min(floor, cfg.spike_snr_threshold))
    cls = np.where(h >= strong, "strong", np.where(h > cfg.spike_snr_threshold, "called", "uncalled")).astype(object)
    return dict(peak_frame=pf, frame=refine_frames(pf, highpass_row, cfg), height=h, cls=cls)


def edge_mask(protocol, after=60):
    """Frames within ``after`` frames after the start or the end of a stimulus epoch (bool, one
    per frame). The plateau moves fast there and the high pass carries its edge, in both signs,
    so these frames are left out of the noise control."""
    m = np.zeros(protocol.n_frames, bool)
    for e in protocol.stim_epochs:
        for f in (e.start_frame, e.end_frame + 1):
            m[max(f - 1, 0):f - 1 + after + 1] = True
    return m


def control_counts(conv, noise, cfg, thresholds=(3.5, 4.5, 6.0), rows=None, guard=35, exclude=None):
    """Peaks above each threshold on the trace and on its sign-flipped copy, per cell.

    Noise is symmetric and spikes are not, so peaks of the flipped signal estimate the noise
    peaks, but only away from real events: a spike is followed by an after-hyperpolarization and
    the matched filter turns that into a deep trough, which flipped looks like a large peak. The
    flipped peaks are therefore counted only more than ``guard`` frames from every peak of the
    trace at or above the lowest threshold, and outside ``exclude`` (a bool per frame, e.g.
    :func:`edge_mask`).

    Returns a dict of ``(n_cells, n_thresholds)`` arrays:

    ``pos``       peaks of the trace above the threshold, outside ``exclude``;
    ``neg``       every peak of the flipped signal above it (not a noise estimate: it includes
                  the troughs after spikes);
    ``neg_far``   flipped peaks above it in the frames kept (see above);
    ``exposure``  the fraction of the non-excluded frames that are kept.

    ``neg_far / exposure`` estimates the noise peaks among ``pos``; their ratio is the share of
    called peaks expected from noise. It assumes the noise rate in the kept frames (mostly quiet
    stretches) holds for the rest.
    """
    n, T = conv.shape
    out = dict(pos=np.zeros((n, len(thresholds)), np.int64), neg=np.zeros((n, len(thresholds)), np.int64),
               neg_far=np.zeros((n, len(thresholds)), np.int64), exposure=np.ones((n, len(thresholds))))
    lo = min(thresholds)
    excl = np.zeros(T, bool) if exclude is None else np.asarray(exclude, bool)
    n_in = max(int((~excl).sum()), 1)
    for i in (range(n) if rows is None else rows):
        pf, ph = peaks_by_height(conv[i], noise[i], cfg, min_sigma=lo)
        nf, nh = peaks_by_height(conv[i], noise[i], cfg, min_sigma=lo, flip=True)
        near = np.zeros(T + 2 * guard + 2, bool)
        for f in pf:
            near[f:f + 2 * guard + 1] = True                     # frames f-guard .. f+guard, shifted by guard
        near = near[guard + 1:guard + 1 + T]
        keep = ~near & ~excl
        expo = keep.sum() / n_in
        pos_in = ~excl[pf - 1] if pf.size else np.zeros(0, bool)
        neg_keep = keep[nf - 1] if nf.size else np.zeros(0, bool)
        for k, t in enumerate(thresholds):
            out["pos"][i, k] = int(((ph > t) & pos_in).sum())
            out["neg"][i, k] = int((nh > t).sum())
            out["neg_far"][i, k] = int(((nh > t) & neg_keep).sum())
            out["exposure"][i, k] = expo
    return out


def pick_cells(snr, has_spikes, per_quartile=3):
    """Rows of the cells to show: among cells with spikes, ``per_quartile`` from each quartile of
    spike SNR, at evenly spaced positions inside the quartile (1/6, 1/2, 5/6 for three).

    Returns ``(rows, quartile)`` in ascending SNR; fewer cells when the pool is small."""
    snr = np.asarray(snr, dtype=np.float64)
    pool = np.flatnonzero(np.asarray(has_spikes, bool) & np.isfinite(snr))
    if pool.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    order = pool[np.argsort(snr[pool], kind="stable")]
    rows, quart = [], []
    for q in range(4):
        a, b = (q * order.size) // 4, ((q + 1) * order.size) // 4
        if b <= a:
            continue
        for j in range(per_quartile):
            k = a + int((2 * j + 1) * (b - a) / (2 * per_quartile))
            if order[k] not in rows:
                rows.append(int(order[k]))
                quart.append(q + 1)
    return np.array(rows, np.int64), np.array(quart, np.int64)


def busiest_window(frames, n_frames, width, tie_frames=None):
    """0-based start of the ``width``-frame window holding the most of ``frames`` (1-based);
    ties go to the window with the most ``tie_frames``, then to the earliest."""
    width = int(min(width, n_frames))
    counts = np.zeros(n_frames + 1)
    tie = np.zeros(n_frames + 1)
    np.add.at(counts, np.asarray(frames, np.int64), 1)
    if tie_frames is not None:
        np.add.at(tie, np.asarray(tie_frames, np.int64), 1)
    c = np.cumsum(counts)
    t = np.cumsum(tie)
    starts = np.arange(0, n_frames - width + 1)
    score = (c[starts + width] - c[starts]) * (len(np.atleast_1d(tie_frames)) + 1 if tie_frames is not None else 1) \
        + (t[starts + width] - t[starts])
    return int(starts[int(np.argmax(score))])
