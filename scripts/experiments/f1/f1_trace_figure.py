#!/usr/bin/env python3
"""Cycle F1, test 2 figure: example cell traces with the peaks the 25-frame rule keeps and drops.

    python f1_trace_figure.py --well-dir <.../Well_C3> --peaks <dir with peaks_burst*.parquet>
                              --out trace_examples.png [--bursts 43,22,60,57,48,28]

Two cells per field, chosen by rule (not by eye): left, the spiking cell with the most dropped
peaks >= 3.7 sigma at 5-14 ms from a kept peak; right, the cell at the median of that count
among cells with at least 20 kept peaks. Each panel is the 300 ms window holding the most
dropped peaks. The trace is ``x - medfilt(x, 32)`` in robust sigma.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
from pyali.extract import detect_peaks                                    # noqa: E402
from pyali.results import load_results                                    # noqa: E402

INK, MUTED = "#1f1f1f", "#6b6b6b"
KEPT = dict(color="#257de0", marker="o", label="kept by the 25-frame rule")
DROPPED = [("1-4 ms", 1, 3, dict(color="#f47230", marker="v")),
           ("5-9 ms", 4, 7, dict(color="#00b894", marker="s")),
           ("10-14 ms", 8, 11, dict(color="#f2a600", marker="D")),
           ("15-30 ms", 12, 10 ** 9, dict(color="#ee7fac", marker="^"))]
WIN = 240                                                                 # frames (300 ms)


def choose(peaks):
    d = peaks[peaks.source == "spiking"]
    g = d.groupby("cell_row")
    n_kept = g.kept.sum()
    burst_like = d[(~d.kept) & (d.z_r >= 3.7) & d.gap.between(4, 11)].groupby("cell_row").size()
    burst_like = burst_like.reindex(n_kept.index, fill_value=0)
    ok = n_kept[n_kept >= 20].index
    top = int(burst_like.loc[ok].idxmax())
    ranked = burst_like.loc[ok].sort_values(kind="stable")
    typical = int(ranked.index[len(ranked) // 2])
    return top, typical


def window(pk):
    """Start frame of the WIN-frame window with the most dropped peaks (kept peaks break ties)."""
    f = pk.frame.to_numpy()
    w = np.where(pk.kept.to_numpy(), 1, 100)
    best, start = -1, int(max(0, f.min() - 20)) if len(f) else 0
    for s in f:
        score = w[(f >= s - 20) & (f < s - 20 + WIN)].sum()
        if score > best:
            best, start = score, int(max(0, s - 20))
    return start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--well-dir", required=True)
    ap.add_argument("--peaks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bursts", default="43,22,60,57,48,28")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    bursts = [int(b) for b in a.bursts.split(",")]
    fig, axes = plt.subplots(len(bursts), 2, figsize=(15, 2.5 * len(bursts)), dpi=160, squeeze=False)
    for r, burst in enumerate(bursts):
        fov = glob.glob(os.path.join(a.well_dir, f"*__burst{burst}"))[0]
        R = load_results(fov)
        peaks = pd.read_parquet(os.path.join(a.peaks, f"peaks_burst{burst}.parquet"))
        sp = R.spikes[R.spikes.cell_row >= 0]
        for c, (row, kind) in enumerate(zip(choose(peaks), ("most dropped peaks at 5–14 ms", "median cell"))):
            ax = axes[r, c]
            x = R.traces[row].astype(np.float64)
            _, _, diag = detect_peaks(-x, 32, 16, 4.0)
            dF = diag["dF"]
            core = dF[16:-16]
            sig = 1.4826 * float(np.median(np.abs(core - np.median(core))))
            pk = peaks[peaks.cell_row == row]
            s = window(pk)
            t = np.arange(s, min(s + WIN, len(dF)))
            ms = (t - s) * 1.25
            ax.plot(ms, dF[t] / sig, color=INK, lw=0.9)
            ax.axhline(diag["threshold"] / sig, color=MUTED, lw=0.8, ls=(0, (4, 3)))
            ax.axhline(3.7, color=MUTED, lw=0.8, ls=(0, (1, 2)))
            inw = pk[(pk.frame >= t[0]) & (pk.frame <= t[-1])]
            k = inw[inw.kept]
            ax.plot((k.frame - s) * 1.25, k.amp / sig, ls="none", ms=6.5, mec="white", mew=0.8,
                    color=KEPT["color"], marker=KEPT["marker"], zorder=3)
            for _name, lo, hi, st in DROPPED:
                d = inw[(~inw.kept) & inw.gap.between(lo, hi)]
                ax.plot((d.frame - s) * 1.25, d.amp / sig, ls="none", ms=7, mec="white", mew=0.8, zorder=4, **st)
            pf = sp.frame.to_numpy()[sp.cell_row.to_numpy() == row]
            pf = pf[(pf >= t[0]) & (pf <= t[-1])]
            top = max(8.0, float(np.nanmax(dF[t] / sig)) * 1.18)
            ax.vlines((pf - s) * 1.25, top * 0.93, top, color=INK, lw=1.2)
            ax.set_ylim(min(-4.0, float(np.nanmin(dF[t] / sig)) * 1.1), top)
            ax.set_xlim(0, WIN * 1.25)
            cell = R.cells.cell_id.iloc[row]
            ax.set_title(f"{cell}  ({kind}; window starts at frame {s})", fontsize=8.5, loc="left", color=INK)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8, colors=MUTED)
            if c == 0:
                ax.set_ylabel("height (robust σ)", fontsize=8.5, color=INK)
            if r == len(bursts) - 1:
                ax.set_xlabel("time in window (ms)", fontsize=8.5, color=INK)
    handles = [Line2D([], [], ls="none", ms=7, **{k: v for k, v in KEPT.items()})]
    handles += [Line2D([], [], ls="none", ms=7, label=f"dropped, {n} from a kept peak", **st) for n, _, _, st in DROPPED]
    handles += [Line2D([], [], color=INK, lw=1.2, marker="|", ms=9, ls="none", label="pyali spike table (this cell)"),
                Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="threshold (4 × mean abs. dev.)"),
                Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1, 2)), label="3.7σ")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.945, bottom=0.04, hspace=0.42, wspace=0.08)
    fig.savefig(a.out)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
