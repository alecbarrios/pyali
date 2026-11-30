"""Trace preprocessing of the package: bleaching correction, normalization, residual drift, SNR QC.

Ported from ``traces_exp_corr.m``, ``traces_flip_norm.m``, ``traces_residual_drift_corr.m`` and
``traces_SNR_filter.m``, in the order the entry script calls them (``E:580-656``). Traces are
``(cells, frames)``. A cell that fails a step becomes a row of NaN and is flagged, as in the
package. Baseline frames are 1-based.
"""
import numpy as np

from . import matlab_compat as mc


def exp_correct(raw, baseline_frames, cfg):
    """Divide each trace by an exponential fitted to its baseline (``traces_exp_corr.m``).

    * the trace is median-filtered (``medfilt1(raw, median_filter_size, 'omitnan', 'truncate')``,
      line 254) and the model is fitted to the filtered values at the baseline frames against
      normalised time ``x = (frame - 1) / (n_frames - 1)`` (lines 207-224, 266-277);
    * model ``exp2`` (``a*exp(b*x) + c*exp(d*x)``), with ``exp1`` as fallback (lines 312-383);
    * a fit is rejected if it is non-finite, changes sign or crosses zero, or comes closer to zero
      than ``min_fitted_baseline_fraction`` x the median absolute baseline (lines 598-645);
    * ``corrected = raw / fit`` (line 404); the cell fails if the result is non-finite or its
      largest absolute value exceeds ``max_corrected_fold`` x its median absolute baseline (412-451).

    Returns ``(corrected float32 (N, T), info)`` with ``info`` arrays ``fail``, ``rmse``,
    ``relative_rmse``, ``model_used`` ('' / 'exp1' / 'exp2'), ``used_fallback``, ``fail_reason``.
    """
    raw = np.asarray(raw)
    n_cells, n_frames = raw.shape
    bf = np.unique(np.asarray(baseline_frames, dtype=np.int64))
    bf = bf[(bf >= 1) & (bf <= n_frames)]
    if bf.size == 0:
        raise ValueError("no valid baseline frames")
    bi = bf - 1
    all_x = np.arange(n_frames, dtype=np.float64) / (n_frames - 1) if n_frames > 1 else np.zeros(n_frames)
    base_x = all_x[bi]

    info = dict(fail=np.zeros(n_cells, bool), rmse=np.full(n_cells, np.nan),
                relative_rmse=np.full(n_cells, np.nan), model_used=np.array([""] * n_cells, dtype=object),
                used_fallback=np.zeros(n_cells, bool), fail_reason=np.array([""] * n_cells, dtype=object),
                max_corrected_fold=np.full(n_cells, np.nan),
                fit_params=np.full((n_cells, 4), np.nan))        # [a, b, c, d] of the accepted fit (exp1: c, d NaN)
    corrected = np.full(raw.shape, np.nan, dtype=np.float32)

    raw64 = raw.astype(np.float64)
    filtered = mc.movmedian(raw64, cfg.median_filter_size)                 # medfilt1 'omitnan','truncate'
    Yb = filtered[:, bi]

    def fail(i, reason):
        info["fail"][i] = True
        info["fail_reason"][i] = reason

    # observed baseline (lines 279-305)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            center = np.nanmedian(Yb, axis=1)
            scale = np.nanmedian(np.abs(Yb), axis=1)
    n_valid = np.isfinite(Yb).sum(axis=1)
    usable = np.zeros(n_cells, bool)
    for i in range(n_cells):
        if n_valid[i] < 5:
            fail(i, "too few valid baseline points")
        elif not (np.isfinite(center[i]) and np.isfinite(scale[i])) or scale[i] <= 0 or center[i] == 0:
            fail(i, "observed baseline has invalid scale/sign")
        elif n_valid[i] < bi.size:
            fail(i, "baseline contains non-finite values")                 # never the case for pyali traces
        else:
            usable[i] = True
    rows = np.flatnonzero(usable)
    if rows.size == 0:
        return corrected, info

    def accept(fitted, c, s):
        """Lines 598-645 for one cell: (ok, reason, min |fit|)."""
        if not np.all(np.isfinite(fitted)):
            return False, "fitted baseline contains non-finite values", np.nan
        if np.any(fitted * np.sign(c) <= 0):
            return False, "fitted baseline changes sign / crosses zero", np.nan
        m = float(np.min(np.abs(fitted)))
        if m < cfg.exp_min_fitted_baseline_fraction * s:
            return False, "fitted baseline approaches zero", m
        return True, "", m

    primary_fit = mc.fit_exp2_batch if cfg.exp_model == "exp2" else mc.fit_exp1_batch
    P, sse = primary_fit(base_x, Yb[rows])
    n_par = P.shape[1]
    fitted_all = mc.exp_eval(P, all_x)
    need_fallback = []
    chosen = {}
    for k, i in enumerate(rows):
        ok, reason, m = accept(fitted_all[k], center[i], scale[i])
        if ok:
            chosen[i] = (fitted_all[k], sse[k], n_par, cfg.exp_model, False, m)
            info["fit_params"][i, :n_par] = P[k]
        elif cfg.exp_use_exp1_fallback and cfg.exp_model == "exp2":
            need_fallback.append((i, reason))
        else:
            fail(i, reason)
    if need_fallback:
        idx = np.array([i for i, _ in need_fallback])
        P1, sse1 = mc.fit_exp1_batch(base_x, Yb[idx])
        fitted1 = mc.exp_eval(P1, all_x)
        for k, (i, reason2) in enumerate(need_fallback):
            ok, reason1, m = accept(fitted1[k], center[i], scale[i])
            if ok:
                chosen[i] = (fitted1[k], sse1[k], 2, "exp1", True, m)
                info["fit_params"][i, :2] = P1[k]
            else:
                fail(i, f"exp2: {reason2} | exp1: {reason1}")

    for i, (fitted, s, n_par_i, model, fallback, _m) in chosen.items():
        info["model_used"][i] = model
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = raw64[i] / fitted
        if not np.all(np.isfinite(corr)):
            fail(i, "corrected trace contains non-finite values")
            continue
        cscale = float(np.median(np.abs(corr[bi])))
        if not np.isfinite(cscale) or cscale <= 0:
            fail(i, "corrected baseline has invalid scale")
            continue
        fold = float(np.max(np.abs(corr))) / cscale
        info["max_corrected_fold"][i] = fold
        if not np.isfinite(fold) or fold > cfg.exp_max_corrected_fold:
            fail(i, "corrected trace amplification exceeds the allowed fold")
            continue
        corrected[i] = corr.astype(np.float32)
        dfe = max(bi.size - n_par_i, 1)
        rmse = float(np.sqrt(s / dfe))                                     # gof.rmse = sqrt(SSE / dfe)
        info["rmse"][i] = rmse
        info["relative_rmse"][i] = rmse / scale[i]
        info["used_fallback"][i] = fallback
    return corrected, info


def flip_norm(corrected, baseline_frames):
    """``(b - x) / b`` with ``b`` the mean over the baseline frames (``traces_flip_norm.m:34-42``):
    baseline ~ 0, depolarisation positive. Returns ``(normalized float32, info {fail, baseline})``."""
    corrected = np.asarray(corrected)
    n_cells, n_frames = corrected.shape
    bf = np.unique(np.asarray(baseline_frames, dtype=np.int64))
    bi = bf[(bf >= 1) & (bf <= n_frames)] - 1
    out = np.full(corrected.shape, np.nan, dtype=np.float32)
    info = dict(fail=np.zeros(n_cells, bool), baseline=np.full(n_cells, np.nan))
    eps = np.finfo(np.float64).eps
    for i in range(n_cells):
        tr = corrected[i].astype(np.float64)
        b = tr[bi]
        b = b[np.isfinite(b)]
        if b.size == 0:
            info["fail"][i] = True
            continue
        base = float(b.mean())
        if not np.isfinite(base) or abs(base) < eps:
            info["fail"][i] = True
            continue
        nm = (base - tr) / base
        if not np.isfinite(nm).any():
            info["fail"][i] = True
            continue
        out[i] = nm.astype(np.float32)
        info["baseline"][i] = base
    return out, info


def residual_drift(traces_nm, protocol, cfg):
    """Subtract a line through the baseline-window medians (``traces_residual_drift_corr.m``).

    One anchor per baseline window: its median frame, as a time in seconds ``(frame - 1) / fps``
    (lines 252-266), and the median of the trace over the window (275-289). A cell fails, and is
    set to NaN, when fewer than ``min_anchor_periods`` anchors are finite or when the anchors'
    range is ``>= max_baseline_range`` (365-411). Otherwise ``polyfit`` degree 1 through the
    anchors is subtracted from the whole trace (424-482).
    """
    X = np.asarray(traces_nm)
    n_cells, n_frames = X.shape
    periods = []
    for p in protocol.baseline_periods:
        f = np.unique(np.asarray(p, dtype=np.int64))
        f = f[(f >= 1) & (f <= n_frames)]
        if f.size:
            periods.append(f)
    n_p = len(periods)
    if n_p < cfg.drift_min_anchor_periods:
        raise ValueError(f"only {n_p} baseline windows; residual drift needs {cfg.drift_min_anchor_periods}")
    anchor_frames = np.array([np.median(f) for f in periods])
    anchor_t = (anchor_frames - 1.0) / protocol.fps
    all_t = np.arange(n_frames, dtype=np.float64) / protocol.fps
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        anchors = np.column_stack([np.nanmedian(X[:, f - 1].astype(np.float64), axis=1) for f in periods])

    out = np.full(X.shape, np.nan, dtype=np.float32)
    info = dict(fail=np.zeros(n_cells, bool), baseline_range=np.full(n_cells, np.nan),
                slope_per_sec=np.full(n_cells, np.nan), intercept=np.full(n_cells, np.nan),
                r2=np.full(n_cells, np.nan), post_correction_range=np.full(n_cells, np.nan),
                n_valid_anchors=np.zeros(n_cells, np.uint16), fail_reason=np.array([""] * n_cells, dtype=object),
                anchor_frames=anchor_frames, anchor_times_sec=anchor_t, anchor_values=anchors)
    for i in range(n_cells):
        y = anchors[i]
        valid = np.isfinite(y)
        nv = int(valid.sum())
        info["n_valid_anchors"][i] = nv
        if nv < cfg.drift_min_anchor_periods:
            info["fail"][i] = True
            info["fail_reason"][i] = "too_few_valid_baseline_anchors"
            continue
        vy = y[valid]
        rng = float(vy.max() - vy.min())
        info["baseline_range"][i] = rng
        if not np.isfinite(rng) or rng >= cfg.drift_max_baseline_range:
            info["fail"][i] = True
            info["fail_reason"][i] = "baseline_drift_range_too_large"
            continue
        x = anchor_t[valid]
        slope, intercept = np.polyfit(x, vy, 1)
        resid = vy - (slope * x + intercept)
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((vy - vy.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if np.isfinite(ss_tot) and ss_tot > 0 else np.nan
        corr = X[i].astype(np.float64) - (slope * all_t + intercept)
        if not np.all(np.isfinite(corr)):
            info["fail"][i] = True
            info["fail_reason"][i] = "nonfinite_corrected_trace"
            continue
        ca = np.array([np.median(corr[f - 1]) for f in periods])
        ok = np.isfinite(ca)
        out[i] = corr.astype(np.float32)
        info["slope_per_sec"][i] = slope
        info["intercept"][i] = intercept
        info["r2"][i] = r2
        info["post_correction_range"][i] = float(ca[ok].max() - ca[ok].min()) if ok.sum() >= 2 else np.nan
    return out, info


def split_bands(traces_nm, cfg):
    """``lowpass = movmedian(traces_nm, median_filter_size, 2, 'omitnan')`` and
    ``highpass = traces_nm - lowpass``, both float32 (``traces_SNR_filter.m:175-182``; the same
    pair is recomputed identically at ``traces_STA_kernel.m:91-92`` and ``TEF:339-340``, so it is
    computed once here)."""
    X = np.asarray(traces_nm, dtype=np.float32)
    low = mc.movmedian(X, cfg.median_filter_size).astype(np.float32)
    return low, (X - low).astype(np.float32)


def snr_qc(traces_nm, lowpass, highpass, baseline_frames, cfg):
    """SNR metrics and failure flags (``traces_SNR_filter.m:190-340``).

    ``noise_std`` = sample std of the high-pass trace over the baseline frames; ``SNR_step`` and
    ``SNR_spike`` = the largest low-pass / high-pass value outside ``edge_exclusion_frames`` at
    each end, over ``noise_std``. Returns a dict of arrays; ``abnormal`` is the combination the
    entry script uses for ``qc_abnormal_SNR`` (``E:651``).
    """
    X = np.asarray(traces_nm)
    n_cells, n_frames = X.shape
    bf = np.unique(np.asarray(baseline_frames, dtype=np.int64))
    bi = bf[(bf >= 1) & (bf <= n_frames)] - 1
    edge = int(np.floor(cfg.snr_edge_exclusion_frames))
    s0, s1 = edge, n_frames - edge                                         # frames edge+1 .. n-edge (1-based)
    if s0 >= s1:
        raise ValueError(f"movie too short for a {edge}-frame edge exclusion at both ends")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        noise = np.asarray(mc.nanstd_sample(highpass[:, bi], axis=1), dtype=np.float64)
        step_sig = np.nanmax(np.where(np.isfinite(lowpass[:, s0:s1]), lowpass[:, s0:s1], -np.inf), axis=1).astype(np.float64)
        spike_sig = np.nanmax(np.where(np.isfinite(highpass[:, s0:s1]), highpass[:, s0:s1], -np.inf), axis=1).astype(np.float64)
    step_sig[~np.isfinite(step_sig)] = np.nan                              # max over no finite value is NaN
    spike_sig[~np.isfinite(spike_sig)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_step = step_sig / noise
        snr_spike = spike_sig / noise
    invalid_trace = ~np.isfinite(X).any(axis=1)
    invalid_noise = ~np.isfinite(noise) | (noise <= 0)
    invalid_snr = ~np.isfinite(snr_step) | ~np.isfinite(snr_spike)
    with np.errstate(invalid="ignore"):
        low_step = snr_step < cfg.snr_step_threshold
        low_spike = snr_spike < cfg.snr_spike_threshold
        step_gt_spike = snr_step > 1.5 * snr_spike
        ext_step = snr_step > cfg.snr_extreme_step_threshold
        ext_spike = snr_spike > cfg.snr_extreme_spike_threshold
        ext_noise = noise > cfg.snr_extreme_noise_std_threshold
    invalid = invalid_trace | invalid_noise | invalid_snr
    return dict(step=snr_step, spike=snr_spike, noise_std=noise,
                fail=invalid | low_step | low_spike | step_gt_spike | ext_step | ext_spike | ext_noise,
                fail_low_step=low_step, fail_low_spike=low_spike, fail_step_gt_spike=step_gt_spike,
                fail_extreme_step=ext_step, fail_extreme_spike=ext_spike, fail_extreme_noise=ext_noise,
                fail_invalid=invalid,
                abnormal=step_gt_spike | ext_step | ext_spike | ext_noise | invalid)
