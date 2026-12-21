"""Synthetic field for the pyali.features tests: a recorded-style stimulus, a protocol built from
it, and traces in pyali's convention (negative baseline, spikes upward) with known spikes."""
import numpy as np

from pyali.features.protocol import build_protocol

FPS = 800.0
N_MOVIE = 8399                       # frames in the movie; pyali analyses N_MOVIE - 10
N_FRAMES = N_MOVIE - 10
STEPS = [(799, 1198, 0.25), (1599, 1998, 0.5), (2399, 2798, 0.75), (3199, 3598, 1.0)]   # 0-based first, last, level
RAMPS = [(3999, 5598, 1.0), (5999, 7598, 1.0 / 3.0)]
STD_RANGES = [[201, 601], [1321, 1481], [2881, 3041], [5841, 5993], [7841, 8241]]
FULL_V = 0.35
SPIKE_SHAPE = {-2: 0.25, -1: 0.6, 0: 1.0, 1: 0.6, 2: 0.35, 3: 0.2, 4: 0.1, 5: 0.05}
SPIKE_HEIGHT = 0.06
PLATEAU = 0.05                       # normalized plateau at full stimulus
TAU_MS = 30.0                        # decay after the stimulus ends
TAU_RISE_MS = 10.0                   # rise at stimulus onset
NOISE = 0.003


def stimulus():
    """Per-frame stimulus as :func:`pyali.features.stimulus.frame_stimulus` returns it."""
    cmd = np.zeros(N_MOVIE)
    for a, b, lvl in STEPS:
        cmd[a:b + 1] = lvl * FULL_V
    for a, b, lvl in RAMPS:
        cmd[a:b + 1] = np.linspace(0.0, lvl * FULL_V, b - a + 2)[1:]
    return dict(on=cmd > 0, command_v=cmd, fps=FPS)


def metadata():
    return dict(n_frames_analyzed=N_FRAMES, pyali_git="test",
                params=dict(fps=FPS, std_ranges=STD_RANGES, truncate_last=N_MOVIE - N_FRAMES))


def protocol():
    return build_protocol(stimulus(), metadata())


def subthreshold():
    """Normalized plateau response: follows the stimulus level, exponential decay after each epoch."""
    target = PLATEAU * stimulus()["command_v"][:N_FRAMES] / FULL_V
    k_rise, k_decay = 1.0 - np.exp(-1000.0 / FPS / TAU_RISE_MS), 1.0 - np.exp(-1000.0 / FPS / TAU_MS)
    s = np.zeros(N_FRAMES)
    for t in range(1, N_FRAMES):
        k = k_rise if target[t] > s[t - 1] else k_decay
        s[t] = s[t - 1] + k * (target[t] - s[t - 1])
    return s


def add_spikes(s, frames0, height=SPIKE_HEIGHT):
    for f in frames0:
        for d, w in SPIKE_SHAPE.items():
            if 0 <= f + d < s.size:
                s[f + d] += height * w
    return s


def to_raw(s, f0=-30.0, bleach=0.05, seed=0, noise=NOISE):
    """Normalized signal -> a pyali-style raw trace: ``F0(t) * (1 - s)`` with a bleaching baseline."""
    rng = np.random.default_rng(seed)
    x = np.arange(s.size) / (s.size - 1)
    base = f0 * (1.0 + bleach * np.exp(-3.0 * x))
    return (base * (1.0 - (s + noise * rng.standard_normal(s.size)))).astype(np.float32)


def regular_train(first0, last0, isi):
    return list(range(first0, last0 + 1, isi))


def field():
    """``(cells DataFrame, traces (N, T), truth dict)`` with six cells of known behaviour."""
    import pandas as pd
    truth, rows = {}, []
    # A: regular 20 Hz firing in every epoch, starting 40 frames in (ramps: 400 frames in)
    spk = []
    for a, b, _ in STEPS:
        spk += regular_train(a + 40, b - 20, 40)
    for a, b, _ in RAMPS:
        spk += regular_train(a + 400, b - 20, 40)
    truth["A"] = sorted(spk)
    rows.append(to_raw(add_spikes(subthreshold(), spk), seed=1))
    # B: accelerating firing in step 4 only
    a, b, _ = STEPS[3]
    spk, f, isi = [], a + 30, 60
    while f < b - 10:
        spk.append(f)
        f += isi
        isi = max(34, isi - 4)                  # stays wider than the 31-sample kernel
    truth["B"] = spk
    rows.append(to_raw(add_spikes(subthreshold(), spk), seed=2))
    # C: 25 ms intervals in step 4 with one 200 ms gap
    spk = regular_train(a + 20, a + 120, 20) + regular_train(a + 280, a + 380, 20)
    truth["C"] = spk
    rows.append(to_raw(add_spikes(subthreshold(), spk), seed=3))
    # D: silent, plateau only
    truth["D"] = []
    rows.append(to_raw(subthreshold(), seed=4))
    # E: baseline drifts by far more than the allowed range (a slow ramp the exponential cannot follow)
    drift = 0.6 * np.sin(np.linspace(0, 3 * np.pi, N_FRAMES))
    truth["E"] = None
    rows.append(to_raw(subthreshold() + drift, seed=5))
    # F: all zeros (no baseline to normalize by)
    truth["F"] = None
    rows.append(np.zeros(N_FRAMES, np.float32))
    names = list(truth)
    n = len(names)
    cells = pd.DataFrame(dict(cell_id=[f"T_C{i + 1:04d}" for i in range(n)],
                              experiment_id="synthetic", plate=np.full(n, 1, np.uint16), well="X",
                              fov=np.full(n, 1, np.uint16), fov_id="synthetic_P1_X_F001",
                              fov_index=np.full(n, 1, np.uint32), local_cell_id=np.arange(1, n + 1, dtype=np.uint16),
                              trace_row=np.arange(n, dtype=np.uint32),
                              x_px=np.linspace(5, 50, n).astype(np.float32), y_px=np.linspace(5, 50, n).astype(np.float32),
                              region_id=np.arange(n, dtype=np.uint32), n_spikes=np.zeros(n, np.uint32),
                              source="spiking", weighted_brightness=np.linspace(10, 60, n).astype(np.float32)))
    return cells, np.vstack(rows), truth, names
