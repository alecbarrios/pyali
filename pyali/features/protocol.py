"""One field's protocol, built from its recorded stimulus and its pyali run metadata.

The package takes its protocol from ``make_protocol_double_ramp_800Hz.m``. Here every value
comes from data instead:

==========================  ===================================================================
stimulus epochs and levels  the field's ``output_data.mat`` (:mod:`pyali.features.stimulus`)
baseline windows            ``params.std_ranges`` of the field's ``fov_metadata.json``: the
                            stimulus-off windows pyali itself used (1-based, inclusive)
frame rate                  ``params.fps`` (checked against the camera trigger interval)
frames                      ``n_frames_analyzed`` (the movie's last ``truncate_last`` frames are
                            not in the traces)
==========================  ===================================================================

Epoch names follow the package's scheme (``step_1`` ..., ``ramp_1`` ..., numbered in time order
within each type), so feature column names match. A *blue-off* epoch follows each stimulus epoch
and runs to the frame before the next one (or to the last frame), as in the package's protocol.
All frame numbers are 1-based and inclusive.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Epoch:
    name: str
    type: str                       # 'step' | 'ramp' | 'blue_off'
    start_frame: int                # 1-based, inclusive
    end_frame: int
    level: float = float("nan")     # peak command as a fraction of the recording's largest command
    command_v_start: float = float("nan")
    command_v_max: float = float("nan")
    command_v_end: float = float("nan")


@dataclass
class Protocol:
    fps: float
    n_frames: int
    epochs: List[Epoch]                                  # stimulus and blue-off epochs, time order
    baseline_periods: List[np.ndarray]                   # 1-based frames of each baseline window
    command_frac: np.ndarray = field(default=None, repr=False)   # per frame, fraction of full scale
    full_scale_v: float = float("nan")
    source: dict = field(default_factory=dict)

    @property
    def baseline_frames(self):
        return np.unique(np.concatenate(self.baseline_periods))

    def of_type(self, *types):
        return [e for e in self.epochs if e.type in types]

    @property
    def stim_epochs(self):
        return self.of_type("step", "ramp")

    def epoch_table(self):
        """Rows for ``stimulus_epochs.parquet`` (plain dicts)."""
        return [dict(epoch_name=e.name, epoch_type=e.type, start_frame=e.start_frame, end_frame=e.end_frame,
                     level=e.level, command_v_start=e.command_v_start, command_v_max=e.command_v_max,
                     command_v_end=e.command_v_end) for e in self.epochs]

    def signature(self):
        """Hashable summary used to tell whether two fields were given the same stimulus."""
        return tuple((e.name, e.start_frame, e.end_frame, round(e.level, 3)) for e in self.stim_epochs)


def build_protocol(stim, fov_metadata, fps_tolerance=0.01):
    """Protocol of one field.

    ``stim`` is :func:`pyali.features.stimulus.frame_stimulus` output (``on``, ``command_v``,
    ``fps``). ``fov_metadata`` is the field's ``fov_metadata.json`` as a dict.
    """
    from .stimulus import epochs_from_frames

    params = fov_metadata["params"]
    fps = float(params["fps"])
    n_frames = int(fov_metadata["n_frames_analyzed"])
    if np.isfinite(stim.get("fps", np.nan)) and abs(stim["fps"] - fps) > fps_tolerance * fps:
        raise ValueError(f"frame rate mismatch: pyali metadata {fps:g} Hz, camera triggers {stim['fps']:g} Hz")
    on = np.asarray(stim["on"], bool)
    cmd = np.asarray(stim["command_v"], np.float64)
    if on.size < n_frames:
        raise ValueError(f"recorded stimulus has {on.size} frames, fewer than the {n_frames} analysed")
    full_scale = float(cmd.max())
    if not full_scale > 0:
        raise ValueError("the recorded stimulus command is never above zero")
    on, cmd = on[:n_frames], cmd[:n_frames]

    raw = epochs_from_frames(on, cmd)
    if not raw:
        raise ValueError("no stimulus epoch inside the analysed frames")
    counts = {"step": 0, "ramp": 0}
    stim_epochs = []
    for r in raw:
        counts[r["type"]] += 1
        stim_epochs.append(Epoch(name=f"{r['type']}_{counts[r['type']]}", type=r["type"],
                                 start_frame=r["first"] + 1, end_frame=r["last"] + 1,
                                 level=r["command_v_max"] / full_scale,
                                 command_v_start=r["command_v_start"], command_v_max=r["command_v_max"],
                                 command_v_end=r["command_v_end"]))
    epochs = []
    for i, e in enumerate(stim_epochs):
        epochs.append(e)
        off_start = e.end_frame + 1
        off_end = stim_epochs[i + 1].start_frame - 1 if i + 1 < len(stim_epochs) else n_frames
        if off_end >= off_start:
            epochs.append(Epoch(name=f"blue_off_{i + 1}", type="blue_off", start_frame=off_start,
                                end_frame=off_end, level=0.0))

    periods = []
    for a, b in params["std_ranges"]:
        frames = np.arange(int(a), int(b) + 1)
        frames = frames[(frames >= 1) & (frames <= n_frames)]
        if frames.size:
            periods.append(frames)
    if not periods:
        raise ValueError("no baseline window inside the analysed frames")
    base = np.unique(np.concatenate(periods))
    overlap = int(on[base - 1].sum())
    if overlap:
        raise ValueError(f"{overlap} baseline frames fall inside recorded stimulus epochs")

    return Protocol(fps=fps, n_frames=n_frames, epochs=epochs, baseline_periods=periods,
                    command_frac=cmd / full_scale, full_scale_v=full_scale,
                    source=dict(epochs="output_data.mat (DAQ stimulus command and camera triggers)",
                                baseline="fov_metadata.json params.std_ranges",
                                fps="fov_metadata.json params.fps",
                                n_frames="fov_metadata.json n_frames_analyzed",
                                trigger_fps=float(stim.get("fps", np.nan)),
                                recorded_frames=int(np.asarray(stim["on"]).size),
                                channels=stim.get("channels_used"),
                                illumination_v=stim.get("illumination_v")))


def package_rule_baseline(protocol, pre_first_start=50, pre_onset=50, tail_start_after=600, tail_end_before=20):
    """Baseline windows by the rule the package's own protocol follows, applied to the recorded
    epochs: from frame ``pre_first_start`` to the frame before the first stimulus, the last
    ``pre_onset`` frames before each later stimulus, and after the last stimulus from
    ``tail_start_after`` frames past its end to ``tail_end_before`` frames before the last frame.

    Used only to report how much the choice of baseline windows matters (the production run uses
    pyali's own windows). Returns a copy of ``protocol`` with these periods."""
    import copy
    stim = protocol.stim_epochs
    periods = [np.arange(pre_first_start, stim[0].start_frame)]
    for e in stim[1:]:
        periods.append(np.arange(e.start_frame - pre_onset, e.start_frame))
    a, b = stim[-1].end_frame + 1 + tail_start_after, protocol.n_frames - tail_end_before
    if b >= a:
        periods.append(np.arange(a, b + 1))
    out = copy.copy(protocol)
    out.baseline_periods = [p for p in periods if p.size]
    out.source = dict(protocol.source, baseline="package rule applied to the recorded epochs")
    return out
