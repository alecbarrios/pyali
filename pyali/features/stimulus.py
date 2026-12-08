"""Optogenetic stimulus per camera frame, read from the acquisition's ``output_data.mat``.

``output_data.mat`` (MATLAB v7.3 = HDF5) is written by the Cokecan rig next to ``frames1.bin``.
``Device_Data`` is a cell array of device structs; the one with ``deviceType == 'DAQ'`` holds the
waveforms the DAQ played at ``global_props.rate`` (100 kHz) in ``buffered_tasks(k).channels``:

* the blue optogenetic stimulus command (analog out ao0), named ``'Red LED 615'`` in the
  443screen2 recordings (a legacy name) and ``'Blue LED 488'`` in the 443screen2-2 recordings;
* ``'White LED'`` (ao1) -- the imaging illumination of the red voltage channel, constant during
  a recording; its level sets the pixel brightness;
* ``'Cam Trigger'`` (digital out) -- one pulse per camera frame (external trigger).

The channel names are arguments (``stim_channel``, ``trigger_channel``,
``illumination_channel``), set per experiment by ``scripts/featurize_plate.py``; the defaults
are the 443screen2 names.

Frame k starts at the k-th rising edge of ``'Cam Trigger'`` and integrates for the camera's
``exposuretime``. For each frame this gives the fraction of the exposure during which the
stimulus command is > 0 and the mean command voltage; a frame is *stimulus-on* when that
fraction is >= 0.5. Epochs are the runs of stimulus-on frames.

This is the recorded protocol of each field: nothing about the stimulus is assumed in code.
(First written as ``tune/shared/burst45_A2_C3_stimulus_metadata/stimulus_from_output_data.py``.)
"""
import numpy as np

STIM_CHANNEL = "Red LED 615"
TRIGGER_CHANNEL = "Cam Trigger"


def _str(ds):
    return "".join(map(chr, np.asarray(ds[()]).ravel())).strip()


def read_daq(mat_path):
    """``(channels {name: samples}, rate_hz, exposure_s)`` from an ``output_data.mat``."""
    import h5py
    with h5py.File(mat_path, "r") as f:
        devices = [f[r] for r in f["Device_Data"][:, 0]]
        dev = {(_str(g["deviceType"]) if "deviceType" in g else ""): g for g in devices}
        daq, cam = dev["DAQ"], dev["Camera"]
        rate = float(daq["global_props"]["rate"][()].ravel()[0])
        exposure_s = float(cam["exposuretime"][()].ravel()[0])
        channels = {}
        for ref in daq["buffered_tasks"]["channels"][()].ravel():           # one entry per task
            g = f[ref]
            if g["name"].dtype == object:                                   # several channels in a task
                names = [_str(f[r]) for r in g["name"][()].ravel()]
                data = [f[r][()].ravel() for r in g["data"][()].ravel()]
            else:
                names, data = [_str(g["name"])], [g["data"][()].ravel()]
            channels.update(zip(names, data))
    return channels, rate, exposure_s


def frames_from_channels(channels, rate, exposure_s, stim_channel=STIM_CHANNEL,
                         trigger_channel=TRIGGER_CHANNEL, illumination_channel=None):
    """Per-frame stimulus from DAQ waveforms: dict with ``on`` (bool), ``on_fraction``,
    ``command_v`` (mean command over the exposure), ``fps`` and ``start_sample``.

    ``channels_used`` records the channel names. With ``illumination_channel`` the dict also
    has ``illumination_v``, the median command of the imaging light over the recording; the
    channel must exist. A name that is not in the recording is an error that lists the names
    that are."""
    used = dict(stimulus=stim_channel, trigger=trigger_channel, illumination=illumination_channel)
    for role, name in used.items():
        if name is not None and name not in channels:
            raise KeyError(f"{role} channel {name!r} is not in the recording; it has {sorted(channels)}")
    trig = np.asarray(channels[trigger_channel]) > 0.5
    starts = np.flatnonzero(trig[1:] & ~trig[:-1]) + 1
    if trig[0]:
        starts = np.r_[0, starts]
    stim = np.asarray(channels[stim_channel], dtype=np.float64)
    n = int(round(exposure_s * rate))
    idx = starts[:, None] + np.arange(n)[None, :]
    win = stim[np.minimum(idx, stim.size - 1)]                              # (frames, exposure samples)
    on_fraction = (win > 0).mean(axis=1)
    fps = rate / float(np.median(np.diff(starts))) if starts.size > 1 else float("nan")
    out = dict(on=on_fraction >= 0.5, on_fraction=on_fraction, command_v=win.mean(axis=1),
               fps=fps, start_sample=starts, rate=rate, exposure_s=exposure_s, channels_used=used)
    if illumination_channel is not None:
        out["illumination_v"] = float(np.median(np.asarray(channels[illumination_channel], dtype=np.float64)))
    return out


def frame_stimulus(mat_path, stim_channel=STIM_CHANNEL, trigger_channel=TRIGGER_CHANNEL,
                   illumination_channel=None):
    """Per-frame stimulus of one acquisition (see :func:`frames_from_channels`)."""
    return frames_from_channels(*read_daq(mat_path), stim_channel=stim_channel,
                                trigger_channel=trigger_channel, illumination_channel=illumination_channel)


def epochs_from_frames(on, command_v):
    """Runs of stimulus-on frames as a list of dicts, in time order.

    ``first`` / ``last`` are 0-based frame indices. ``type`` is ``'step'`` when the command is
    flat over the run's interior (peak-to-peak under 1% of its maximum) and ``'ramp'`` otherwise.
    ``command_v_start`` / ``_max`` / ``_end`` are the per-frame mean commands.
    """
    on = np.asarray(on, bool)
    command_v = np.asarray(command_v, np.float64)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2] - 1):
        v = command_v[a:b + 1]
        inner = v[1:-1] if v.size > 2 else v
        kind = "step" if np.ptp(inner) < 0.01 * max(float(v.max()), 1e-12) else "ramp"
        out.append(dict(first=int(a), last=int(b), type=kind, command_v_start=float(v[0]),
                        command_v_max=float(v.max()), command_v_end=float(v[-1])))
    return out
