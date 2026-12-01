"""Cycle G3: shared drawing helpers (matplotlib). Every figure is a high-resolution PNG for slides."""
from __future__ import annotations

import numpy as np
import pandas as pd

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SEQ = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")   # one hue, light to dark
HIGHLIGHT, BACKDROP, TREND, BAR = "#257de0", "#e3e3e3", "#f47230", "#84b9f3"
MAX_PIXELS = 24e6          # Google Slides refuses images above 25 megapixels
MAX_DPI = 600


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    cm.set_bad(SURFACE)
    return cm


def save_slide_png(fig, path: str) -> None:
    """Save at the highest resolution that stays under the slide limit of 25 megapixels."""
    w, h = fig.get_size_inches()
    dpi = min(MAX_DPI, float(np.sqrt(MAX_PIXELS / (w * h))))
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    pyplot().close(fig)


def style_axis(ax) -> None:
    ax.tick_params(which="both", colors=INK2, labelsize=8, length=3)
    ax.tick_params(which="minor", labelsize=7, length=2)
    for s in ax.spines.values():
        s.set_color(GRID)


def colorbar(fig, im, label: str, **kw):
    cb = fig.colorbar(im, **kw)
    cb.set_label(label, color=INK2, fontsize=8)
    from matplotlib.ticker import NullFormatter
    cb.ax.tick_params(which="both", colors=INK2, labelsize=7, length=2)
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    cb.outline.set_edgecolor(GRID)
    return cb


# ------------------------------------- feature-pair panels ------------------------------------- #
def is_count(v: np.ndarray) -> bool:
    w = v[np.isfinite(v)]
    return bool(np.all(w == np.round(w)) and (w.max() - w.min()) <= 200)


def plot_range(v: np.ndarray, lo=0.1, hi=99.9):
    return np.nanpercentile(v, [lo, hi])


def use_log(v: np.ndarray) -> bool:
    """Log axis for a strictly positive, long-tailed variable."""
    w = v[np.isfinite(v)]
    if is_count(v) or w.min() <= 0:
        return False
    a, m, b = np.percentile(w, [0.1, 50, 99.9])
    return bool((b - m) > 6 * (m - a))


def plot_edges(v: np.ndarray, log: bool, n=80) -> np.ndarray:
    a, b = plot_range(v)
    if is_count(v):
        return np.arange(np.floor(a) - 0.5, np.ceil(b) + 1.5, 1.0)
    return np.geomspace(a, b, n + 1) if log else np.linspace(a, b, n + 1)


def pair_panel(ax, x, y, xlabel, ylabel, note: str | None):
    """2-D histogram of two features (log colour scale) with the median of y at each x.

    Cells outside the 0.1-99.9 percentile range of either axis are not drawn.
    """
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    lx, ly = use_log(x), use_log(y)
    ex, ey = plot_edges(x, lx), plot_edges(y, ly)
    inside = (x >= ex[0]) & (x <= ex[-1]) & (y >= ey[0]) & (y <= ey[-1])
    x, y = x[inside], y[inside]
    H = np.histogram2d(x, y, bins=[ex, ey])[0]
    im = ax.pcolormesh(ex, ey, np.ma.masked_equal(H.T, 0), cmap=seq_cmap(),
                       norm=LogNorm(vmin=1, vmax=max(H.max(), 10)))
    q = ex if is_count(x) else np.unique(np.quantile(x, np.linspace(0, 1, 31)))
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    g = pd.Series(y).groupby(b)
    keep = g.size() >= 200
    mid, med = pd.Series(x).groupby(b).median()[keep], g.median()[keep]
    ax.plot(mid, med, color=SURFACE, lw=4.5, solid_capstyle="round")
    line, = ax.plot(mid, med, color=TREND, lw=2, solid_capstyle="round", label="median of y at each x")
    if lx:
        ax.set_xscale("log")
    if ly:
        ax.set_yscale("log")
    if is_count(x):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if is_count(y):
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(ex[0], ex[-1]); ax.set_ylim(ey[0], ey[-1])
    ax.set_xlabel(xlabel + (", log scale" if lx else ""), color=INK, fontsize=9)
    ax.set_ylabel(ylabel + (", log scale" if ly else ""), color=INK, fontsize=9)
    style_axis(ax)
    if note:
        ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK,
                bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.35"))
    return im, ex, ey, (x, y), line


# ----------------------------------------- UMAP rasters ---------------------------------------- #
class Raster:
    """Bins UMAP coordinates on a square pixel grid shared by every panel of a run."""

    def __init__(self, u1: np.ndarray, u2: np.ndarray, n=560, pad=0.03):
        lo1, hi1 = np.percentile(u1, [0.02, 99.98]); lo2, hi2 = np.percentile(u2, [0.02, 99.98])
        pixel = max(hi1 - lo1, hi2 - lo2) * (1 + 2 * pad) / n            # square pixels, box fitted to the data
        n1 = int(np.ceil((hi1 - lo1) * (1 + 2 * pad) / pixel)); n2 = int(np.ceil((hi2 - lo2) * (1 + 2 * pad) / pixel))
        c1, c2 = (lo1 + hi1) / 2, (lo2 + hi2) / 2
        self.e1 = c1 + (np.arange(n1 + 1) - n1 / 2) * pixel
        self.e2 = c2 + (np.arange(n2 + 1) - n2 / 2) * pixel
        self.extent = (self.e1[0], self.e1[-1], self.e2[0], self.e2[-1])
        self.u1, self.u2 = u1, u2

    def count(self, mask=None) -> np.ndarray:
        u1, u2 = (self.u1, self.u2) if mask is None else (self.u1[mask], self.u2[mask])
        return np.histogram2d(u1, u2, bins=[self.e1, self.e2])[0].T

    def mean(self, values: np.ndarray, min_cells=3) -> np.ndarray:
        ok = np.isfinite(values)
        n = np.histogram2d(self.u1[ok], self.u2[ok], bins=[self.e1, self.e2])[0].T
        s = np.histogram2d(self.u1[ok], self.u2[ok], bins=[self.e1, self.e2], weights=values[ok])[0].T
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / n
        return np.ma.masked_where(n < min_cells, m)

    def show(self, ax, image, **kw):
        im = ax.imshow(image, origin="lower", extent=self.extent, interpolation="nearest", aspect="equal", **kw)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        return im
