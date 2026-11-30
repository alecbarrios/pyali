"""Equivalents of the MATLAB functions the package relies on, with MATLAB's edge rules.

Each function states the MATLAB behaviour it reproduces. None of this could be compared with
MATLAB itself (no licence on the machine that ran the port); the rules are those of MATLAB's
documentation and of its shipped ``findpeaks.m``, and each is unit-tested on hand-computed cases.
The one behaviour taken from documentation alone with no independent check is the width of the
``smoothdata(...,'gaussian')`` window (:func:`smoothdata_gaussian`).
"""
import numpy as np

from ..utils import findpeaks as _local_maxima


# --------------------------------------------------------------------------- #
# moving median
# --------------------------------------------------------------------------- #
def movmedian(x, k, chunk_rows=32):
    """``movmedian(x, k, 2, 'omitnan')`` along the last axis.

    MATLAB's window for sample ``i`` is ``i - floor(k/2) .. i + ceil(k/2) - 1`` (for even ``k``:
    ``k/2`` samples before, the sample itself and ``k/2 - 1`` after), truncated at the ends
    (``'Endpoints','shrink'``); NaNs are left out and an all-NaN window gives NaN. The median of
    an even count is the mean of the two middle values.

    ``medfilt1(x, k, 'omitnan', 'truncate')`` is the same operation for even ``k`` (window
    ``x(i-k/2 : i+k/2-1)``, edge medians over the samples that exist).

    Rows without NaN take a fast path (sliding window + ``np.median`` on the interior, explicit
    shrinking windows at the two ends); a row with NaN is done sample by sample.
    """
    x = np.asarray(x)
    one_d = x.ndim == 1
    a = np.atleast_2d(x)
    out_dtype = a.dtype if a.dtype.kind == "f" else np.float64
    n, T = a.shape
    out = np.full((n, T), np.nan, dtype=out_dtype)
    k = int(k)
    back, fwd = k // 2, (k + 1) // 2 - 1                # samples before / after the current one
    if k <= 1 or T == 0:
        out[:] = a
        return out[0] if one_d else out
    finite = np.isfinite(a).all(axis=1)
    rows = np.flatnonzero(finite)
    if T >= k:
        from numpy.lib.stride_tricks import sliding_window_view
        lo, hi = back, T - fwd                           # samples whose window is complete: [lo, hi)
        for c0 in range(0, rows.size, chunk_rows):
            r = rows[c0:c0 + chunk_rows]
            block = a[r]
            w = sliding_window_view(block, k, axis=1)    # w[:, j] = block[:, j : j+k]
            out[r, lo:hi] = np.median(w, axis=2)
            for i in range(0, lo):                       # left end: window 0 .. i+fwd
                out[r, i] = np.median(block[:, :i + fwd + 1], axis=1)
            for i in range(hi, T):                       # right end: window i-back .. T-1
                out[r, i] = np.median(block[:, i - back:], axis=1)
    else:
        for r in rows:
            out[r] = [np.median(a[r, max(0, i - back):i + fwd + 1]) for i in range(T)]
    for r in np.flatnonzero(~finite):                    # NaN-aware slow path
        row = a[r].astype(np.float64)
        if not np.isfinite(row).any():
            continue
        vals = np.full(T, np.nan)
        for i in range(T):
            seg = row[max(0, i - back):i + fwd + 1]
            seg = seg[~np.isnan(seg)]
            if seg.size:
                vals[i] = np.median(seg)
        out[r] = vals
    return out[0] if one_d else out


# --------------------------------------------------------------------------- #
# peaks
# --------------------------------------------------------------------------- #
def findpeaks(x, min_height=None, min_distance=None):
    """``[~, locs] = findpeaks(x, 'MinPeakHeight', h, 'MinPeakDistance', d)``; 0-based indices.

    As in MATLAB's ``findpeaks.m``:

    1. local maxima are samples strictly greater than both neighbours; the two end samples are
       never peaks; a flat top is reported at its first sample
       (:func:`pyali.utils.findpeaks`);
    2. ``MinPeakHeight`` keeps peaks with ``x > h`` (strict);
    3. ``MinPeakDistance``: peaks are visited from tallest to smallest (ties: earliest first), and
       each kept peak removes every other peak within ``d`` samples of it, ``d`` included. Kept
       peaks are therefore more than ``d`` samples apart.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    _, idx = _local_maxima(x)
    idx = np.asarray(idx, dtype=np.int64)
    if min_height is not None and idx.size:
        idx = idx[x[idx] > min_height]
    if min_distance is not None and min_distance > 0 and idx.size > 1:
        order = np.argsort(-x[idx], kind="stable")
        locs = idx[order]
        delete = np.zeros(locs.size, bool)
        for i in range(locs.size):
            if not delete[i]:
                delete |= (locs >= locs[i] - min_distance) & (locs <= locs[i] + min_distance)
                delete[i] = False
        idx = np.sort(locs[~delete])
    return idx


# --------------------------------------------------------------------------- #
# filtering
# --------------------------------------------------------------------------- #
def imfilter_row(x, kernel):
    """``imfilter(x, kernel)`` for a row vector and an odd-length row kernel: correlation (the
    kernel is not flipped), zero padding, output the size of ``x``."""
    kernel = np.asarray(kernel, dtype=np.float64).ravel()
    if kernel.size % 2 != 1:
        raise ValueError("kernel length must be odd")
    return np.correlate(np.asarray(x, dtype=np.float64).ravel(), kernel, mode="same")


def smoothdata_gaussian(x, window):
    """``smoothdata(x, 'gaussian', window)`` for a row vector and an odd integer ``window``.

    A Gaussian-weighted moving average over ``window`` samples centred on each sample, the
    weights renormalised over the samples that exist at the two ends. MATLAB documents the
    Gaussian's standard deviation as one fifth of the window length; that is what is used
    (``sigma = window / 5``). This is the one MATLAB detail in the port taken from documentation
    alone; it only affects where the spike onset is placed.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    window = int(window)
    if window <= 1:
        return x.copy()
    half = (window - 1) // 2
    d = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (d / (window / 5.0)) ** 2)
    num = np.convolve(x, w[::-1], mode="same")
    den = np.convolve(np.ones_like(x), w[::-1], mode="same")
    return num / den


def gradient(x):
    """MATLAB ``gradient`` of a vector with unit spacing: central differences inside, one-sided
    differences at the two ends."""
    return np.gradient(np.asarray(x, dtype=np.float64))


# --------------------------------------------------------------------------- #
# exponential fits (Curve Fitting Toolbox ``fit(x, y, 'exp1' | 'exp2')``)
# --------------------------------------------------------------------------- #
# Rates searched for a starting point, per unit of normalised time (x runs 0..1 over the trace).
_RATE_GRID = np.array([-80.0, -40.0, -20.0, -10.0, -5.0, -2.5, -1.2, -0.6, -0.3, -0.12, -0.04,
                       0.04, 0.12, 0.3, 0.6, 1.2, 2.5])


def _exp_design(x, rates):
    return np.exp(np.outer(np.asarray(x, np.float64), rates))            # (n, G)


def fit_exp1_batch(x, Y):
    """Least-squares ``a*exp(b*x)`` for every row of ``Y`` (start: best grid rate, then refined
    with :func:`_refine`). Returns ``(params (n, 2) [a, b], sse (n,))``."""
    x = np.asarray(x, np.float64)
    Y = np.atleast_2d(np.asarray(Y, np.float64))
    E = _exp_design(x, _RATE_GRID)                                         # (n_pts, G)
    ee = (E * E).sum(axis=0)
    ey = Y @ E                                                             # (rows, G)
    a = ey / ee
    sse = (Y * Y).sum(axis=1)[:, None] - a * ey
    g = np.argmin(sse, axis=1)
    p0 = np.column_stack([a[np.arange(len(Y)), g], _RATE_GRID[g]])
    return _refine(x, Y, p0)


def fit_exp2_batch(x, Y):
    """Least-squares ``a*exp(b*x) + c*exp(d*x)`` for every row of ``Y``.

    MATLAB's ``fit(...,'exp2')`` minimises the same sum of squares from a start point chosen by
    an undocumented heuristic. Here the start is the best pair of rates on a fixed grid (the
    amplitudes are linear and solved exactly for each pair), refined by Levenberg-Marquardt on
    all four parameters. Both reach a minimum of the same objective; when the problem has several
    local minima they can settle in different ones, so values are close to MATLAB's but not
    guaranteed identical. Returns ``(params (n, 4) [a, b, c, d], sse (n,))``.
    """
    x = np.asarray(x, np.float64)
    Y = np.atleast_2d(np.asarray(Y, np.float64))
    E = _exp_design(x, _RATE_GRID)
    G = E.T @ E                                                            # (G, G)
    EY = Y @ E                                                             # (rows, G)
    i, j = np.triu_indices(_RATE_GRID.size, k=1)
    det = G[i, i] * G[j, j] - G[i, j] ** 2
    ok = det > 1e-12 * G[i, i] * G[j, j]
    i, j, det = i[ok], j[ok], det[ok]
    a = (EY[:, i] * G[j, j] - EY[:, j] * G[i, j]) / det                    # (rows, pairs)
    c = (EY[:, j] * G[i, i] - EY[:, i] * G[i, j]) / det
    sse = (Y * Y).sum(axis=1)[:, None] - a * EY[:, i] - c * EY[:, j]
    g = np.argmin(sse, axis=1)
    r = np.arange(len(Y))
    p0 = np.column_stack([a[r, g], _RATE_GRID[i[g]], c[r, g], _RATE_GRID[j[g]]])
    return _refine(x, Y, p0)


def _refine(x, Y, p0):
    from scipy.optimize import least_squares
    n_terms = p0.shape[1] // 2
    P = np.array(p0, dtype=np.float64)
    sse = np.empty(len(Y))

    def model(p):
        return sum(p[2 * t] * np.exp(p[2 * t + 1] * x) for t in range(n_terms))

    for r in range(len(Y)):
        y = Y[r]

        def res(p):
            return model(p) - y

        def jac(p):
            J = np.empty((x.size, 2 * n_terms))
            for t in range(n_terms):
                e = np.exp(p[2 * t + 1] * x)
                J[:, 2 * t] = e
                J[:, 2 * t + 1] = p[2 * t] * x * e
            return J

        start_sse = float(np.sum(res(P[r]) ** 2))
        best, best_sse = P[r], start_sse
        if np.all(np.isfinite(y)):
            try:
                with np.errstate(over="ignore", invalid="ignore"):         # a trial step may overflow; it is rejected
                    sol = least_squares(res, P[r], jac=jac, method="lm", x_scale="jac", max_nfev=200)
                s = float(np.sum(sol.fun ** 2))
                if np.all(np.isfinite(sol.x)) and s <= start_sse:
                    best, best_sse = sol.x, s
            except Exception:                                              # keep the grid solution
                pass
        P[r], sse[r] = best, best_sse
    return P, sse


def exp_eval(params, x):
    """Evaluate ``sum_t params[2t] * exp(params[2t+1] * x)`` (rows of ``params`` x points)."""
    params = np.atleast_2d(np.asarray(params, np.float64))
    x = np.asarray(x, np.float64)
    out = np.zeros((params.shape[0], x.size))
    for t in range(params.shape[1] // 2):
        with np.errstate(over="ignore", invalid="ignore"):
            out += params[:, [2 * t]] * np.exp(params[:, [2 * t + 1]] * x[None, :])
    return out


def nanstd_sample(a, axis=None):
    """``std(a, 0, axis, 'omitnan')``: sample standard deviation (N - 1), NaN when no value."""
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            n = np.sum(np.isfinite(a) | np.isinf(a), axis=axis)
            s = np.nanstd(a, axis=axis, ddof=1)
    # MATLAB: std of a single value is 0, of none is NaN
    s = np.where(n == 1, 0.0, s)
    return s if np.ndim(s) else float(s)
