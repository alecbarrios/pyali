"""Spike detection and the per-cell feature table (``traces_extract_features.m``, "TEF").

:func:`extract_features` follows TEF from its setup (lines 97-334) through filtering and
matched-filter detection (339-376, 675-746), per-spike measurements (754-994), per-cell summaries
(1023-1163), per-epoch adaptation, firing, pause and rheobase features (1173-1355) and the
feature table (1386-1497). Frames named ``*_frame`` are 1-based.

Two things differ from the package and are listed in ``docs/features/feature_dictionary.md``:
cells with invalid input get *missing* spike counts instead of zeros, and four rheobase columns
are added.
"""
import numpy as np

from . import matlab_compat as mc
from .spikes import detect_ap_onset, width_at_level

SPIKE_FIELDS = ("spike_frames", "onset_frames",
                "width20_frames", "width20_rise_frames", "width20_fall_frames",
                "width50_frames", "width50_rise_frames", "width50_fall_frames",
                "width80_frames", "width80_rise_frames", "width80_fall_frames",
                "height", "AHP", "AHP_delay_frames", "upstroke", "downstroke")   # TEF:496-513
_INT16_FIELDS = ("spike_frames", "onset_frames", "AHP_delay_frames")
ADAPT_PROPS = (("AP_height", "per_ms", ""), ("AP_width20", "ms_per_ms", "ms"), ("AP_width50", "ms_per_ms", "ms"),
               ("AP_width80", "ms_per_ms", "ms"), ("AP_width50_rise", "ms_per_ms", "ms"),
               ("AP_width50_fall", "ms_per_ms", "ms"), ("AP_AHP_delay", "ms_per_ms", "ms"),
               ("AP_AHP_depth", "per_ms", ""))                                    # TEF:1422-1444


# --------------------------------------------------------------------------- #
# helpers (TEF local functions)
# --------------------------------------------------------------------------- #
def linear_fit_columns(x, Y, min_points):
    """Least-squares line of each column of ``Y`` against ``x`` over its finite rows
    (``local_linear_fit_columns``, TEF:1628-1691). Returns ``(slope, intercept)`` per column,
    NaN with fewer than ``min_points`` points or no spread in ``x``."""
    x = np.asarray(x, np.float64).ravel()
    Y = np.asarray(Y, np.float64)
    if Y.size == 0:
        return np.full(Y.shape[1] if Y.ndim == 2 else 0, np.nan), np.full(Y.shape[1] if Y.ndim == 2 else 0, np.nan)
    valid_x = np.isfinite(x)
    valid = np.isfinite(Y) & valid_x[:, None]
    n = valid.sum(axis=0)
    xm = np.where(valid_x, x, 0.0)[:, None] * valid
    Ys = np.where(valid, Y, 0.0)
    sx, sy, sxx, sxy = xm.sum(0), Ys.sum(0), (xm ** 2).sum(0), (xm * Ys).sum(0)
    ns = np.maximum(n, 1)
    denom = sxx - sx ** 2 / ns
    numer = sxy - sx * sy / ns
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = numer / denom
        intercept = (sy - slope * sx) / ns
    mean_x = sx / ns
    bad = (n < min_points) | ~np.isfinite(denom) | (denom <= np.spacing(np.maximum(np.abs(mean_x), 1.0)))
    slope[bad] = np.nan
    intercept[bad] = np.nan
    return slope, intercept


def linear_fit(x, y, min_points):
    """``local_linear_fit`` (TEF:1910-1941): ``(slope, intercept)`` or NaNs."""
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_points:
        return np.nan, np.nan
    x, y = x[ok], y[ok]
    xm, ym = x.mean(), y.mean()
    dx = x - xm
    denom = float(np.sum(dx ** 2))
    if not np.isfinite(denom) or denom <= np.spacing(max(abs(xm), 1.0)):
        return np.nan, np.nan
    slope = float(np.sum(dx * (y - ym)) / denom)
    return slope, float(ym - slope * xm)


def _finite(x):
    x = np.asarray(x, np.float64).ravel()
    return x[np.isfinite(x)]


def nan_median(x):
    v = _finite(x)
    return float(np.median(v)) if v.size else np.nan


def nan_std(x):
    """``local_nan_std`` (TEF:1945-1953): sample std of the finite values, NaN with fewer than 2."""
    v = _finite(x)
    return float(np.std(v, ddof=1)) if v.size >= 2 else np.nan


def nan_cv(x):
    """``local_nan_cv`` (TEF:1957-1970): std / |mean| of the finite values."""
    v = _finite(x)
    if v.size < 2:
        return np.nan
    mu = float(v.mean())
    if not np.isfinite(mu) or abs(mu) < np.finfo(np.float64).eps:
        return np.nan
    return float(np.std(v, ddof=1) / abs(mu))


def decay_tau_batch(Y, t_sec, valid_rows, tau_grid_ms):
    """Time constant of ``a*exp(-t/tau) + c`` for each row of ``Y``
    (``local_fast_decay_tau_batch``, TEF:1695-1840).

    For each tau on the grid the amplitude and offset are linear, so the fit quality is the
    squared correlation numerator ``(y_c . e_c)^2 / (e_c . e_c)`` of the centred row with the
    centred exponential; the best grid tau is refined by a parabola through its two neighbours in
    log tau, the shift clipped to one grid step. Returns ``(tau_ms, ok)``.
    """
    Y = np.asarray(Y, np.float64)
    n = Y.shape[0]
    tau_ms = np.full(n, np.nan)
    ok = np.zeros(n, bool)
    t = np.asarray(t_sec, np.float64).ravel()
    grid = np.asarray(tau_grid_ms, np.float64).ravel()
    if t.size < 5 or grid.size < 3:
        return tau_ms, ok
    rows = np.flatnonzero(np.asarray(valid_rows, bool))
    if rows.size == 0:
        return tau_ms, ok
    eps = np.finfo(np.float64).eps
    E = np.exp(-t[:, None] / (grid[None, :] / 1000.0))
    Ec = E - E.mean(axis=0)
    Ess = (Ec ** 2).sum(axis=0)
    good_basis = np.isfinite(Ess) & (Ess > eps)
    if good_basis.sum() < 3:
        return tau_ms, ok
    Ec, Ess, tau_use = Ec[:, good_basis], Ess[good_basis], grid[good_basis]
    log_tau = np.log(tau_use)
    dlog = log_tau[1] - log_tau[0]
    full = np.isfinite(Y[rows]).all(axis=1)
    rf = rows[full]
    if rf.size:
        Yc = Y[rf] - Y[rf].mean(axis=1, keepdims=True)
        Yss = (Yc ** 2).sum(axis=1)
        score = (Yc @ Ec) ** 2 / Ess
        j = np.argmax(score, axis=1)
        best = score[np.arange(rf.size), j]
        good = np.isfinite(Yss) & (Yss > eps) & np.isfinite(best) & (best > 0)
        tau = tau_use[j].astype(np.float64)
        interior = good & (j > 0) & (j < tau_use.size - 1)
        if interior.any():
            r = np.flatnonzero(interior)
            s1, s2, s3 = score[r, j[r] - 1], score[r, j[r]], score[r, j[r] + 1]
            dq = s1 - 2 * s2 + s3
            delta = np.zeros(r.size)
            vq = np.isfinite(dq) & (np.abs(dq) > eps)
            delta[vq] = 0.5 * (s1[vq] - s3[vq]) / dq[vq]
            delta = np.clip(delta, -1.0, 1.0)
            tau[r] = np.exp(log_tau[j[r]] + delta * dlog)
        tau_ms[rf[good]] = tau[good]
        ok[rf[good]] = True
    for r in rows[~full]:                                                  # rows with some NaN (TEF:1819-1838)
        y = Y[r]
        v = np.isfinite(y) & np.isfinite(t)
        if v.sum() < 5:
            continue
        one, ok1 = decay_tau_batch(y[v][None, :], t[v], [True], grid)
        if ok1[0]:
            tau_ms[r], ok[r] = one[0], True
    return tau_ms, ok


def detect_firing_pauses(spike_frames, fps, n_neighbor, min_gap_ms, ratio_threshold):
    """Pauses in one epoch's spike train (``local_detect_firing_pauses``, TEF:1974-2099).

    An inter-spike interval is a pause when it is at least ``min_gap_ms`` and at least
    ``ratio_threshold`` x the median of up to ``n_neighbor`` intervals on each side. Returns
    ``(start_frames, restart_frames, gap_ms, ratio)``.
    """
    s = np.asarray(spike_frames, np.float64).ravel()
    empty = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    if s.size < 3:
        return empty
    isi = np.diff(s) / float(fps) * 1000.0
    n = isi.size
    is_pause = np.zeros(n, bool)
    ratio = np.full(n, np.nan)
    for k in range(n):
        nb = np.r_[isi[max(0, k - n_neighbor):k], isi[k + 1:min(n, k + 1 + n_neighbor)]]
        nb = nb[np.isfinite(nb) & (nb > 0)]
        if nb.size == 0:
            continue
        expected = float(np.median(nb))
        if not np.isfinite(expected) or expected <= 0 or not np.isfinite(isi[k]):
            continue
        ratio[k] = isi[k] / expected
        is_pause[k] = isi[k] >= min_gap_ms and ratio[k] >= ratio_threshold
    p = np.flatnonzero(is_pause)
    if p.size == 0:
        return empty
    return s[p], s[p + 1], isi[p], ratio[p]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def extract_features(traces_nm, lowpass, highpass, kernel, protocol, cfg, keep_conv=False):
    """Detect spikes and compute every per-cell feature for one field.

    Parameters are the normalized traces, their low- and high-pass parts
    (:func:`pyali.features.preprocess.split_bands`), the per-cell kernel
    (:func:`pyali.features.spikes.sta_kernel`), the field's
    :class:`~pyali.features.protocol.Protocol` and the settings.

    Returns a dict:

    ``columns``   ordered ``{name: array}`` of the feature columns (no identity columns);
    ``spikes``    ``{'cell': int32, <SPIKE_FIELDS...>}`` one entry per spike, cells in order;
    ``waveforms`` float32 ``(n_spikes, pre + post + 1)`` peak-aligned normalized traces;
    ``qc``        per-cell flags and counts (``feature_qc`` of the package);
    ``pause_epochs`` / ``pause_events``  lists of row dicts with the cell's row index.

    With ``keep_conv`` the dict also has ``conv``, the matched-filtered trace the detector
    thresholds (float32 ``(N, T)``); its noise is ``qc['detection_noise_std']``.
    """
    X = np.asarray(traces_nm)
    n_cells, n_frames = X.shape
    fps = float(protocol.fps)
    bf = protocol.baseline_frames
    bi = bf[(bf >= 1) & (bf <= n_frames)] - 1
    if bi.size == 0:
        raise ValueError("no valid baseline frames")
    kernel = np.asarray(kernel, np.float64)
    if kernel.shape[0] != n_cells:
        raise ValueError("kernel must have one row per cell")

    epochs = sorted(protocol.epochs, key=lambda e: e.start_frame)             # TEF:264-266
    stim = [e for e in epochs if e.type in ("step", "ramp")]
    steps = [e for e in epochs if e.type == "step"]
    ramps = [e for e in epochs if e.type == "ramp"]
    offs = [e for e in epochs if e.type == "blue_off"]
    n_stim = len(stim)

    # decay windows: the first blue-off epoch starting after each stimulus (TEF:286-321)
    decay_frames, decay_t = [], []
    for e in stim:
        cand = [o for o in offs if o.start_frame > e.end_frame]
        if not cand:
            decay_frames.append(None), decay_t.append(None)
            continue
        o = cand[0]
        a = o.start_frame + cfg.decay_start_offset_frames
        b = min(o.start_frame + cfg.decay_end_offset_frames, o.end_frame, n_frames)
        if b <= a:
            decay_frames.append(None), decay_t.append(None)
            continue
        fr = np.arange(a, b + 1)
        decay_frames.append(fr)
        decay_t.append((fr - o.start_frame) / fps)
    tau_min = max(1000.0 / fps, 1.0)                                          # TEF:219
    tau_grid = np.logspace(np.log10(tau_min), np.log10(cfg.decay_tau_hard_max_ms), int(round(cfg.decay_tau_grid_points)))

    bin_start = np.arange(1, n_frames + 1, cfg.ap_count_bin_frames)           # TEF:328-334
    n_bins = bin_start.size
    bin_edges = np.r_[bin_start, n_frames + 1].astype(np.float64)

    # matched filter and its noise (TEF:345-373)
    conv = np.full(X.shape, np.nan, dtype=np.float32)
    finite_any = np.isfinite(X).any(axis=1)
    for i in range(n_cells):
        if not finite_any[i] or not np.all(np.isfinite(kernel[i])):
            continue
        conv[i] = mc.imfilter_row(highpass[i], kernel[i]).astype(np.float32)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        noise = np.asarray(mc.nanstd_sample(conv[:, bi], axis=1), np.float64)
    valid_cell = finite_any & np.isfinite(noise) & (noise > 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        step_height = np.column_stack([np.nanmedian(lowpass[:, e.start_frame - 1:e.end_frame].astype(np.float64), axis=1)
                                       for e in steps]) if steps else np.zeros((n_cells, 0))
    trapz = getattr(np, "trapezoid", None) or np.trapz
    ramp_area = np.column_stack([trapz(lowpass[:, e.start_frame - 1:e.end_frame].astype(np.float64), axis=1)
                                 for e in ramps]) if ramps else np.zeros((n_cells, 0))
    step_height[~valid_cell] = np.nan
    ramp_area[~valid_cell] = np.nan

    def nan_cols(k=None):
        return np.full(n_cells if k is None else (n_cells, k), np.nan)

    count_bin = np.zeros((n_cells, n_bins), np.int64)
    n_spikes = np.zeros(n_cells, np.int64)
    whole = {k: nan_cols() for k in (
        "AP_width20_median_ms", "AP_width50_median_ms", "AP_width80_median_ms", "AP_width50_std_ms", "AP_width50_CV",
        "AP_width50_rise_median_ms", "AP_width50_fall_median_ms", "AP_height_median", "AP_height_CV", "AP_AHP_median",
        "AP_AHP_delay_median_ms", "AP_upstroke_median", "AP_downstroke_median",
        "AP_STA_width_ms", "AP_STA_height", "AP_STA_AHP", "AP_STA_upstroke", "AP_STA_downstroke")}
    rheobase_frame = nan_cols(len(ramps))
    rheobase_ms = nan_cols(len(ramps))
    rheobase_frac = nan_cols(len(ramps))
    firing = {k: nan_cols(n_stim) for k in ("first_spike_delay_ms", "first_second_ISI_ms", "penultimate_last_ISI_ms",
                                            "last_spike_delay_ms", "frequency_time_slope_Hz_per_s",
                                            "frequency_time_intercept_Hz", "max_spike_rate_Hz")}
    pause = {k: nan_cols(n_stim) for k in ("pause_count", "pause_max_gap_ms", "pause_max_ratio")}
    adapt_slope = np.full((n_cells, n_stim, len(ADAPT_PROPS)), np.nan)
    adapt_icpt = np.full((n_cells, n_stim, len(ADAPT_PROPS)), np.nan)

    qc = dict(invalid_input=np.zeros(n_cells, bool), no_spike=np.zeros(n_cells, bool),
              close_spikes=np.zeros(n_cells, bool), spike_shape_unavailable=np.zeros(n_cells, bool),
              STA_onset_fail=np.zeros(n_cells, bool), individual_onset_fail_count=np.zeros(n_cells, np.int64),
              AHP_truncated_by_next_spike_count=np.zeros(n_cells, np.int64),
              AHP_unavailable_close_spike_count=np.zeros(n_cells, np.int64),
              decay_fit_fail=np.zeros((n_cells, n_stim), bool), detection_noise_std=noise)

    # decay time constants on the low-pass trace (TEF:618-656)
    decay_tau = nan_cols(n_stim)
    for k in range(n_stim):
        if decay_frames[k] is None:
            qc["decay_fit_fail"][valid_cell, k] = True
            continue
        tau, ok = decay_tau_batch(lowpass[:, decay_frames[k] - 1].astype(np.float64), decay_t[k], valid_cell, tau_grid)
        if tau_grid.size >= 5:
            hit = np.isfinite(tau) & ((tau <= tau_grid[1]) | (tau >= tau_grid[-2]))
            tau[hit] = np.nan
            ok[hit] = False
        decay_tau[:, k] = tau
        qc["decay_fit_fail"][valid_cell, k] = ~ok[valid_cell]

    pre, post = cfg.spike_extract_pre_frames, cfg.spike_extract_post_frames
    wave_len = pre + post + 1
    peak_idx = pre + 1
    ahp_post = int(round(cfg.ahp_search_post_frames))
    offsets = np.arange(-cfg.peak_refine_radius_frames, cfg.peak_refine_radius_frames + 1)
    ms = 1000.0 / fps
    cmd = protocol.command_frac

    sp_cell, sp_fields, waves_out = [], {k: [] for k in SPIKE_FIELDS}, []
    pause_epochs, pause_events = [], []

    for i in range(n_cells):
        if not valid_cell[i]:
            qc["invalid_input"][i] = True                                     # TEF:667-669
            continue
        det = conv[i].astype(np.float64)
        det[~np.isfinite(det)] = 0.0
        thr = cfg.spike_snr_threshold * noise[i]
        if det.max() <= thr:
            spikes = np.zeros(0, np.int64)
        else:
            spikes = mc.findpeaks(det, min_height=thr, min_distance=cfg.min_peak_distance_frames) + 1
        if spikes.size == 0:
            qc["no_spike"][i] = True
        hp = highpass[i]
        if spikes.size:                                                       # refine to the high-pass maximum
            idx = np.clip(spikes[:, None] + offsets[None, :], 1, n_frames)
            choice = np.argmax(hp[idx - 1], axis=1)
            spikes = np.unique(idx[np.arange(idx.shape[0]), choice])
        if spikes.size > 1 and np.min(np.diff(spikes)) <= cfg.close_spike_fail_frames:
            qc["close_spikes"][i] = True

        n = spikes.size
        wav = np.full((n, wave_len), np.nan, dtype=np.float32)
        loc = {k: (np.full(n, -1, np.int64) if k in ("onset_frames", "AHP_delay_frames") else np.full(n, np.nan))
               for k in SPIKE_FIELDS if k != "spike_frames"}
        next_delay = np.r_[np.diff(spikes).astype(np.float64), np.inf] if n else np.zeros(0)
        tr = X[i]
        for k in range(n):
            f = int(spikes[k])
            if f <= cfg.spike_edge_pre_frames or f >= n_frames - cfg.spike_edge_post_frames:
                continue
            a, b = f - pre, f + post
            if a < 1 or b > n_frames:
                continue
            w = tr[a - 1:b].astype(np.float64)
            if not np.all(np.isfinite(w)):
                continue
            wav[k] = w.astype(np.float32)
            onset, fail, _fb = detect_ap_onset(w, peak_idx, cfg)
            if fail or not np.isfinite(onset):
                qc["individual_onset_fail_count"][i] += 1
                continue
            I = int(onset)
            loc["onset_frames"][k] = a + I - 1
            onset_v, peak_v = w[I - 1], w[peak_idx - 1]
            height = peak_v - onset_v
            for pct, name in ((0.20, "width20"), (0.50, "width50"), (0.80, "width80")):
                wd, rise, fall = width_at_level(w, I, peak_idx, onset_v + pct * height)
                loc[name + "_frames"][k], loc[name + "_rise_frames"][k], loc[name + "_fall_frames"][k] = wd, rise, fall
            nominal = min(ahp_post, wave_len - peak_idx)                      # TEF:881-941
            if np.isfinite(next_delay[k]):
                allowed = int(np.floor(next_delay[k])) - 1
                ahp_max = min(nominal, allowed)
                if allowed < nominal:
                    qc["AHP_truncated_by_next_spike_count"][i] += 1
            else:
                ahp_max = nominal
            if ahp_max >= 1:
                seg = w[peak_idx:peak_idx + ahp_max]
                j = int(np.argmin(seg))
                loc["AHP"][k] = seg[j] - onset_v
                loc["AHP_delay_frames"][k] = j + 1
            else:
                qc["AHP_unavailable_close_spike_count"][i] += 1
            d1 = np.diff(w) * fps / 1000.0                                    # d1[j] = d1_per_ms(j+1), TEF:951-972
            up_end = min(peak_idx - 1, wave_len - 1)
            loc["upstroke"][k] = np.max(d1[I - 1:up_end]) if up_end >= I else np.nan
            dn_end = min(peak_idx + cfg.downstroke_search_frames, wave_len - 1)
            loc["downstroke"][k] = np.min(d1[peak_idx - 1:dn_end]) if dn_end >= peak_idx else np.nan
            loc["height"][k] = height

        sp_cell.append(np.full(n, i, np.int32))
        sp_fields["spike_frames"].append(spikes.astype(np.int64))
        for kf in loc:
            sp_fields[kf].append(loc[kf])
        waves_out.append(wav)

        valid_rows = np.isfinite(wav).all(axis=1) if n else np.zeros(0, bool)
        if not valid_rows.any():
            qc["spike_shape_unavailable"][i] = True
        n_spikes[i] = n

        # the package stores per-spike values as single before summarising them (TEF:978-994, 1033-1041)
        w20, w50, w80, w50r, w50f = (np.float32(loc[k_]).astype(np.float64) * ms for k_ in (
            "width20_frames", "width50_frames", "width80_frames", "width50_rise_frames", "width50_fall_frames"))
        ahp_delay = np.where(loc["AHP_delay_frames"] < 0, np.nan, loc["AHP_delay_frames"].astype(np.float64)) * ms
        h32 = np.float32(loc["height"]).astype(np.float64)
        ahp32 = np.float32(loc["AHP"]).astype(np.float64)
        up32 = np.float32(loc["upstroke"]).astype(np.float64)
        dn32 = np.float32(loc["downstroke"]).astype(np.float64)
        whole["AP_width20_median_ms"][i] = nan_median(w20)
        whole["AP_width50_median_ms"][i] = nan_median(w50)
        whole["AP_width80_median_ms"][i] = nan_median(w80)
        whole["AP_width50_std_ms"][i] = nan_std(w50)
        whole["AP_width50_CV"][i] = nan_cv(w50)
        whole["AP_width50_rise_median_ms"][i] = nan_median(w50r)
        whole["AP_width50_fall_median_ms"][i] = nan_median(w50f)
        whole["AP_height_median"][i] = nan_median(h32)
        whole["AP_height_CV"][i] = nan_cv(h32)
        whole["AP_AHP_median"][i] = nan_median(ahp32)
        whole["AP_AHP_delay_median_ms"][i] = nan_median(ahp_delay)
        whole["AP_upstroke_median"][i] = nan_median(up32)
        whole["AP_downstroke_median"][i] = nan_median(dn32)

        if valid_rows.any():                                                  # median waveform (TEF:1060-1163)
            sta = np.median(wav[valid_rows].astype(np.float64), axis=0)
            so, fail, _fb = detect_ap_onset(sta, peak_idx, cfg)
            if fail or not np.isfinite(so) or so >= peak_idx:
                qc["STA_onset_fail"][i] = True
            else:
                so = int(so)
                s_on, s_pk = sta[so - 1], sta[peak_idx - 1]
                s_h = s_pk - s_on
                s_w, _, _ = width_at_level(sta, so, peak_idx, s_on + 0.5 * s_h)
                sta_ahp = np.nan
                isolated = next_delay > ahp_post
                rows_ahp = valid_rows & isolated
                if rows_ahp.any():
                    sta2 = np.median(wav[rows_ahp].astype(np.float64), axis=0)
                    so2, fail2, _ = detect_ap_onset(sta2, peak_idx, cfg)
                    if not fail2 and np.isfinite(so2) and so2 < peak_idx:
                        end = min(peak_idx + ahp_post, wave_len)
                        if end >= peak_idx + 1:
                            seg = sta2[peak_idx:end]
                            m = np.min(seg) if np.isfinite(seg).any() else np.nan
                            if np.isfinite(m):
                                sta_ahp = m - sta2[int(so2) - 1]
                d1 = np.diff(sta) * fps / 1000.0
                up_end = min(peak_idx - 1, wave_len - 1)
                dn_end = min(peak_idx + cfg.downstroke_search_frames, wave_len - 1)
                whole["AP_STA_width_ms"][i] = s_w * ms
                whole["AP_STA_height"][i] = s_h
                whole["AP_STA_AHP"][i] = sta_ahp
                whole["AP_STA_upstroke"][i] = np.max(d1[so - 1:up_end]) if up_end >= so else np.nan
                whole["AP_STA_downstroke"][i] = np.min(d1[peak_idx - 1:dn_end]) if dn_end >= peak_idx else np.nan

        for k, e in enumerate(stim):                                          # adaptation fits (TEF:1173-1235)
            ev = (spikes >= e.start_frame) & (spikes <= e.end_frame)
            if not ev.any():
                continue
            t_ms = (spikes[ev] - e.start_frame) / fps * 1000.0
            Y = np.column_stack([h32[ev], w20[ev], w50[ev], w80[ev], w50r[ev], w50f[ev], ahp_delay[ev], ahp32[ev]])
            adapt_slope[i, k], adapt_icpt[i, k] = linear_fit_columns(t_ms, Y, cfg.min_aps_for_adaptation_fit)

        count_bin[i] = np.histogram(spikes.astype(np.float64), bins=bin_edges)[0]   # TEF:1241

        for k, e in enumerate(ramps):                                         # rheobase (TEF:1252-1261) + additions
            se = spikes[(spikes >= e.start_frame) & (spikes <= e.end_frame)]
            if se.size:
                rheobase_frame[i, k] = se[0]
                rheobase_ms[i, k] = (se[0] - e.start_frame) / fps * 1000.0
                if cmd is not None:
                    rheobase_frac[i, k] = cmd[int(se[0]) - 1]

        for k, e in enumerate(stim):                                          # firing and pauses (TEF:1266-1355)
            se = spikes[(spikes >= e.start_frame) & (spikes <= e.end_frame)].astype(np.float64)
            ne = se.size
            row = dict(cell=i, epoch_index=k + 1, epoch_name=e.name, epoch_type=e.type, start_frame=e.start_frame,
                       end_frame=e.end_frame, evaluable=False, n_spikes=ne, pause_count=0)
            if ne >= cfg.pause_min_spikes:
                ps, pr, pg, prt = detect_firing_pauses(se, fps, cfg.pause_neighbor_isis, cfg.pause_min_gap_ms,
                                                       cfg.pause_ratio_threshold)
                pg, prt = np.float32(pg).astype(np.float64), np.float32(prt).astype(np.float64)
                row["evaluable"] = True
                row["pause_count"] = int(pg.size)
                pause["pause_count"][i, k] = pg.size
                pause["pause_max_gap_ms"][i, k] = pg.max() if pg.size else 0.0
                pause["pause_max_ratio"][i, k] = prt.max() if pg.size else 0.0
                for q in range(pg.size):
                    pause_events.append(dict(cell=i, epoch_index=k + 1, pause_index=q + 1, start_spike_frame=ps[q],
                                             restart_spike_frame=pr[q], gap_ms=pg[q], ratio=prt[q]))
            pause_epochs.append(row)
            if ne >= 1:
                firing["first_spike_delay_ms"][i, k] = (se[0] - e.start_frame) / fps * 1000.0
                firing["last_spike_delay_ms"][i, k] = (se[-1] - e.start_frame) / fps * 1000.0
            if ne >= 2:
                isi = np.diff(se)
                firing["first_second_ISI_ms"][i, k] = isi[0] / fps * 1000.0
                firing["penultimate_last_ISI_ms"][i, k] = isi[-1] / fps * 1000.0
                firing["max_spike_rate_Hz"][i, k] = fps / isi.min()
            if ne >= cfg.min_spikes_for_frequency_fit:
                isi = np.diff(se)
                mid = (se[:-1] + se[1:]) / 2.0
                firing["frequency_time_slope_Hz_per_s"][i, k], firing["frequency_time_intercept_Hz"][i, k] = \
                    linear_fit((mid - e.start_frame) / fps, fps / isi, 3)

    # invalid cells still get a row per stimulus epoch in the pause table, not evaluable (TEF:537-559)
    done = {(r["cell"], r["epoch_index"]) for r in pause_epochs}
    for i in np.flatnonzero(~valid_cell):
        for k, e in enumerate(stim):
            if (i, k + 1) not in done:
                pause_epochs.append(dict(cell=int(i), epoch_index=k + 1, epoch_name=e.name, epoch_type=e.type,
                                         start_frame=e.start_frame, end_frame=e.end_frame, evaluable=False,
                                         n_spikes=0, pause_count=0))
    pause_epochs.sort(key=lambda r: (r["cell"], r["epoch_index"]))

    # ---- feature columns in the package's order (TEF:1386-1497) ---- #
    cols = {}
    for b in range(n_bins):
        cols[f"AP_count_bin_{b + 1:03d}"] = count_bin[:, b]
    cols["AP_n_spikes"] = n_spikes
    cols.update(whole)
    for k, e in enumerate(stim):
        for p, (prop, slope_unit, icpt_unit) in enumerate(ADAPT_PROPS):
            cols[f"{prop}_slope_{e.name}_{slope_unit}"] = adapt_slope[:, k, p]
            cols[f"{prop}_intercept_{e.name}" + (f"_{icpt_unit}" if icpt_unit else "")] = adapt_icpt[:, k, p]
    for k, e in enumerate(stim):
        cols[f"first_spike_delay_{e.name}_ms"] = firing["first_spike_delay_ms"][:, k]
        cols[f"first_second_ISI_{e.name}_ms"] = firing["first_second_ISI_ms"][:, k]
        cols[f"penultimate_last_ISI_{e.name}_ms"] = firing["penultimate_last_ISI_ms"][:, k]
        cols[f"last_spike_delay_{e.name}_ms"] = firing["last_spike_delay_ms"][:, k]
        cols[f"frequency_time_slope_{e.name}_Hz_per_s"] = firing["frequency_time_slope_Hz_per_s"][:, k]
        cols[f"frequency_time_intercept_{e.name}_Hz"] = firing["frequency_time_intercept_Hz"][:, k]
        cols[f"max_spike_rate_{e.name}_Hz"] = firing["max_spike_rate_Hz"][:, k]
    for k, e in enumerate(stim):
        cols[f"pause_count_{e.name}"] = pause["pause_count"][:, k]
        cols[f"pause_max_gap_{e.name}_ms"] = pause["pause_max_gap_ms"][:, k]
        cols[f"pause_max_ratio_{e.name}"] = pause["pause_max_ratio"][:, k]
    for k, e in enumerate(steps):
        cols[f"step_height_{e.name}"] = step_height[:, k]
    for k, e in enumerate(ramps):
        cols[f"ramp_area_{e.name}"] = ramp_area[:, k]
        cols[f"rheobase_frame_{e.name}"] = rheobase_frame[:, k]
    for k, e in enumerate(stim):
        cols[f"decay_tau_{e.name}_ms"] = decay_tau[:, k]
    added = {}
    for k, e in enumerate(ramps):                                             # not in the package
        added[f"rheobase_ms_{e.name}"] = rheobase_ms[:, k]
        added[f"rheobase_stim_frac_{e.name}"] = rheobase_frac[:, k]

    n_total = int(sum(a.size for a in sp_cell))
    spikes_out = dict(cell=np.concatenate(sp_cell) if sp_cell else np.zeros(0, np.int32))
    for kf in SPIKE_FIELDS:
        v = np.concatenate(sp_fields[kf]) if sp_fields[kf] else np.zeros(0)
        spikes_out[kf] = v.astype(np.int16) if kf in _INT16_FIELDS else v.astype(np.float32)
    waveforms = np.vstack(waves_out) if n_total else np.zeros((0, wave_len), np.float32)
    out = dict(columns=cols, added_columns=added, count_columns=[f"AP_count_bin_{b + 1:03d}" for b in range(n_bins)] + ["AP_n_spikes"],
               valid_cell=valid_cell, spikes=spikes_out, waveforms=waveforms, qc=qc,
               pause_epochs=pause_epochs, pause_events=pause_events)
    if keep_conv:
        out["conv"] = conv
    return out
