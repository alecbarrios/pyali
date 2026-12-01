"""Spike kernel, action-potential onset and width measurements.

Ported from ``traces_STA_kernel.m``, ``detect_AP_onset.m`` and the width helpers of
``traces_extract_features.m`` (``TEF:1519-1624``). Indices inside a waveform (``peak_idx``,
``onset_idx``) are 1-based, as in the package; frames named ``*_frame`` are 1-based too.
"""
import numpy as np

from . import matlab_compat as mc


def detect_ap_onset(trace, peak_idx, cfg):
    """Onset of an action potential in a peak-aligned waveform (``detect_AP_onset.m``).

    ``trace`` is smoothed (``smoothdata(...,'gaussian', smooth_window_frames)``, line 31) and
    differentiated twice with ``gradient`` (36-37). Inside ``peak_idx - search_prepeak_frames ..
    peak_idx - 1`` (42-43) the onset candidate is the first sample from which dV/dt stays at or
    above ``dvdt_fraction`` x its maximum for ``min_sustain_frames`` samples (57-71); it is then
    moved to the largest second derivative within ``d2_refine_radius_frames`` among samples with
    positive dV/dt (93-103). With no candidate, the fallback is the largest second derivative
    among the samples with positive dV/dt (78-87).

    Returns ``(onset_idx or nan, fail, used_fallback)``; ``onset_idx`` is 1-based.
    """
    x = np.asarray(trace, dtype=np.float64).ravel()
    n = x.size
    sm = mc.smoothdata_gaussian(x, cfg.onset_smooth_window_frames)
    d1 = mc.gradient(sm)
    d2 = mc.gradient(d1)
    start = max(2, peak_idx - cfg.onset_search_prepeak_frames)
    end = min(peak_idx - 1, n - 1)
    if start >= end:
        return np.nan, True, False
    idx = np.arange(start, end + 1)                                        # 1-based
    seg = d1[idx - 1]
    max_d1 = np.nanmax(seg) if np.isfinite(seg).any() else np.nan
    if not np.isfinite(max_d1) or max_d1 <= 0:
        return np.nan, True, False
    thr = cfg.onset_dvdt_fraction * max_d1
    candidate = None
    for k in idx:
        k_end = k + cfg.onset_min_sustain_frames - 1
        if k_end > end:
            break
        if np.all(d1[k - 1:k_end] >= thr):
            candidate = int(k)
            break
    if candidate is None:
        valid = idx[d1[idx - 1] > 0]
        if valid.size == 0:
            return np.nan, True, False
        return float(valid[int(np.argmax(d2[valid - 1]))]), False, True
    r = cfg.onset_d2_refine_radius_frames
    ref = np.arange(max(start, candidate - r), min(end, candidate + r) + 1)
    ref = ref[d1[ref - 1] > 0]
    if ref.size == 0:
        return float(candidate), False, False
    return float(ref[int(np.argmax(d2[ref - 1]))]), False, False


def width_at_level(trace, onset_idx, peak_idx, threshold):
    """Width of a waveform at ``threshold`` (``TEF:1544-1623``).

    The rising crossing is the last sign change of ``trace - threshold`` between the onset and the
    peak; the falling crossing is the first one from the peak on. Both are placed by linear
    interpolation between the two samples. Returns ``(width, rise_to_peak, peak_to_fall)`` in
    frames, NaN when a crossing is missing. Indices are 1-based.
    """
    nan3 = (np.nan, np.nan, np.nan)
    onset_idx, peak_idx = int(onset_idx), int(peak_idx)
    if onset_idx >= peak_idx:
        return nan3
    tr = np.asarray(trace, dtype=np.float64)
    left = tr[onset_idx - 1:peak_idx] - threshold
    cross = np.flatnonzero(left[:-1] * left[1:] <= 0)
    if cross.size == 0:
        return nan3
    x1 = onset_idx + int(cross[-1])
    y1, y2 = tr[x1 - 1], tr[x1]
    if not (np.isfinite(y1) and np.isfinite(y2)) or y2 == y1:
        return nan3
    left_pos = x1 + (threshold - y1) / (y2 - y1)
    right = tr[peak_idx - 1:] - threshold
    cross = np.flatnonzero(right[:-1] * right[1:] <= 0)
    if cross.size == 0:
        return nan3
    x1 = peak_idx + int(cross[0])
    y1, y2 = tr[x1 - 1], tr[x1]
    if not (np.isfinite(y1) and np.isfinite(y2)) or y2 == y1:
        return nan3
    right_pos = x1 + (threshold - y1) / (y2 - y1)
    return right_pos - left_pos, peak_idx - left_pos, right_pos - peak_idx


def sta_kernel(highpass, baseline_frames, valid_preprocessing, cfg):
    """Per-cell matched-filter kernel from the cell's own large, isolated spikes
    (``traces_STA_kernel.m``).

    For each cell with valid preprocessing: noise = sample std of the high-pass trace over the
    baseline frames (109-110); samples under ``spike_SNR_threshold`` x noise are zeroed (123-124)
    and peaks found with ``MinPeakDistance = min_peak_distance_frames`` (126); both spikes of any
    pair ``<= min_spike_interval_frames`` apart are dropped (141-147); spikes within the edge
    exclusions, or whose ``-extract_pre .. +extract_post`` window is not fully finite, are skipped
    (166-181). The kernel is the mean waveform from ``-kernel_half_width`` to
    ``+kernel_half_width`` around the peak (200-234). A cell with no usable spike keeps a delta
    kernel (72-73).

    With ``cfg.kernel_fallback == 'field_median'`` (not in the package) every cell left with the
    delta kernel gets the median of the field's own kernels instead, each scaled to unit peak
    first so that large spikes do not dominate; the detection threshold is relative to the
    filtered noise, so the kernel's scale does not matter. ``info['kernel_source']`` says which
    kernel each cell has: ``'own'``, ``'field_median'`` or ``'none'`` (delta).

    Returns ``(kernel float32 (N, 2*half+1), info)``.
    """
    H = np.asarray(highpass)
    n_cells, n_frames = H.shape
    bf = np.unique(np.asarray(baseline_frames, dtype=np.int64))
    bi = bf[(bf >= 1) & (bf <= n_frames)] - 1
    half = cfg.sta_kernel_half_width_frames
    pre, post = cfg.sta_extract_pre_frames, cfg.sta_extract_post_frames
    expected_peak = pre + 1
    kernel = np.zeros((n_cells, 2 * half + 1), dtype=np.float32)
    kernel[:, half] = 1.0
    info = dict(initial_spike_count=np.zeros(n_cells), valid_spike_count=np.zeros(n_cells),
                kernel_available=np.zeros(n_cells, bool), no_spike=np.zeros(n_cells, bool),
                onset_available=np.zeros(n_cells, bool), onset_index=np.full(n_cells, np.nan),
                onset_to_peak_frames=np.full(n_cells, np.nan), onset_used_fallback=np.zeros(n_cells, bool),
                STA_observed_peak_index=np.full(n_cells, np.nan))
    valid_preprocessing = np.asarray(valid_preprocessing, bool)
    for i in range(n_cells):
        if not valid_preprocessing[i]:
            continue
        tr = H[i].astype(np.float64)
        noise = mc.nanstd_sample(tr[bi])
        if not np.isfinite(noise) or noise <= 0:
            info["no_spike"][i] = True
            continue
        det = np.where(np.isfinite(tr), tr, 0.0)
        det[det < cfg.sta_spike_snr_threshold * noise] = 0.0
        spikes = mc.findpeaks(det, min_distance=cfg.sta_min_peak_distance_frames) + 1    # 1-based frames
        info["initial_spike_count"][i] = spikes.size
        if spikes.size == 0:
            info["no_spike"][i] = True
            continue
        if spikes.size > 1:
            close = np.flatnonzero(np.diff(spikes) <= cfg.sta_min_spike_interval_frames)
            remove = np.zeros(spikes.size, bool)
            remove[close] = True
            remove[close + 1] = True
            spikes = spikes[~remove]
        if spikes.size == 0:
            info["no_spike"][i] = True
            continue
        waves = []
        for f in spikes:
            if f <= cfg.sta_edge_start_exclusion_frames or f >= n_frames - cfg.sta_edge_end_exclusion_frames:
                continue
            a, b = f - pre, f + post
            if a < 1 or b > n_frames:
                continue
            w = tr[a - 1:b]
            if not np.all(np.isfinite(w)):
                continue
            waves.append(w)
        info["valid_spike_count"][i] = len(waves)
        if not waves:
            info["no_spike"][i] = True
            continue
        sta = np.mean(np.vstack(waves), axis=0)
        info["STA_observed_peak_index"][i] = int(np.argmax(sta)) + 1
        onset, fail, fallback = detect_ap_onset(sta, expected_peak, cfg)
        if not fail and np.isfinite(onset):
            info["onset_available"][i] = True
            info["onset_index"][i] = onset
            info["onset_to_peak_frames"][i] = expected_peak - onset
        info["onset_used_fallback"][i] = fallback
        new = sta[expected_peak - half - 1:expected_peak + half]
        if not np.all(np.isfinite(new)):
            continue
        kernel[i] = new.astype(np.float32)
        info["kernel_available"][i] = True
    own = info["kernel_available"]
    source = np.where(own, "own", "none").astype(object)
    info["field_kernel"] = None
    if cfg.kernel_fallback == "field_median" and int(own.sum()) >= cfg.kernel_fallback_min_cells:
        K = kernel[own].astype(np.float64)
        peak = K[:, half]
        ok = np.isfinite(peak) & (peak > 0)
        if int(ok.sum()) >= cfg.kernel_fallback_min_cells:
            field = np.median(K[ok] / peak[ok, None], axis=0)
            kernel[~own] = field.astype(np.float32)
            source[~own] = "field_median"
            info["field_kernel"] = field
    info["kernel_source"] = source
    return kernel, info
