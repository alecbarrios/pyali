"""pyali.features.stimulus / protocol: the protocol comes from recorded data, not from code."""
import io
import os
import tokenize

import numpy as np
import pytest

from tests import features_synth as fs
from pyali.features import protocol as pr
from pyali.features import stimulus as st

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_frames_from_daq_waveforms():
    """Camera triggers every 10 samples (100 fps at 1 kHz), exposure 8 samples; a step and a ramp."""
    rate, n_frames, period = 1000.0, 60, 10
    n = n_frames * period + 50
    trig = np.zeros(n)
    stim = np.zeros(n)
    starts = 20 + period * np.arange(n_frames)
    for s in starts:
        trig[s:s + 3] = 5.0
    stim[starts[10]:starts[20]] = 0.2                                   # frames 10..19: step
    a, b = starts[30], starts[50]
    stim[a:b] = np.linspace(0.0, 0.4, b - a + 1)[1:]                    # frames 30..49: ramp to 0.4
    stim[starts[55] + 6:starts[55] + 8] = 0.3                           # on for 2 of 8 exposure samples: not "on"
    f = st.frames_from_channels({st.STIM_CHANNEL: stim, st.TRIGGER_CHANNEL: trig}, rate, exposure_s=0.008)
    assert f["fps"] == 100.0 and f["on"].size == n_frames
    assert np.flatnonzero(f["on"]).tolist() == list(range(10, 20)) + list(range(30, 50))
    ep = st.epochs_from_frames(f["on"], f["command_v"])
    assert [(e["first"], e["last"], e["type"]) for e in ep] == [(10, 19, "step"), (30, 49, "ramp")]
    assert ep[0]["command_v_max"] == pytest.approx(0.2)
    assert ep[1]["command_v_max"] == pytest.approx(0.4, rel=0.05)      # mean over the last exposure of the ramp
    assert f["channels_used"] == dict(stimulus=st.STIM_CHANNEL, trigger=st.TRIGGER_CHANNEL, illumination=None)
    assert "illumination_v" not in f

    # the channel names of another experiment (443screen2-2), with the imaging illumination
    named = {"Blue LED 488": stim, "Cam Trigger": trig, "White LED": np.full(n, 1.4)}
    g = st.frames_from_channels(named, rate, exposure_s=0.008, stim_channel="Blue LED 488",
                                illumination_channel="White LED")
    assert np.array_equal(g["on"], f["on"]) and np.array_equal(g["command_v"], f["command_v"])
    assert g["illumination_v"] == pytest.approx(1.4) and g["channels_used"]["illumination"] == "White LED"
    with pytest.raises(KeyError, match="Red LED 615.*Blue LED 488"):   # the old name on a new recording
        st.frames_from_channels(named, rate, exposure_s=0.008)
    with pytest.raises(KeyError, match="illumination channel 'Red light'"):
        st.frames_from_channels(named, rate, exposure_s=0.008, stim_channel="Blue LED 488",
                                illumination_channel="Red light")
    assert ep[1]["command_v_start"] < 0.03


def test_protocol_is_built_from_the_recording_and_the_run_metadata():
    p = fs.protocol()
    assert (p.fps, p.n_frames) == (fs.FPS, fs.N_FRAMES)
    stim = p.stim_epochs
    assert [e.name for e in stim] == ["step_1", "step_2", "step_3", "step_4", "ramp_1", "ramp_2"]
    for e, (a, b, lvl) in zip(stim, fs.STEPS + fs.RAMPS):
        assert (e.start_frame, e.end_frame) == (a + 1, b + 1) and e.level == pytest.approx(lvl, rel=1e-3)
    offs = p.of_type("blue_off")
    assert len(offs) == 6 and offs[-1].end_frame == fs.N_FRAMES
    for e, o in zip(stim, offs):                                        # each blue-off follows its stimulus
        assert o.start_frame == e.end_frame + 1
    assert offs[0].end_frame == stim[1].start_frame - 1
    assert [[int(b[0]), int(b[-1])] for b in p.baseline_periods] == fs.STD_RANGES
    assert p.command_frac.size == fs.N_FRAMES and p.command_frac.max() == pytest.approx(1.0)
    assert p.full_scale_v == pytest.approx(fs.FULL_V)
    assert "output_data.mat" in p.source["epochs"] and "std_ranges" in p.source["baseline"]


def test_protocol_follows_a_different_recording():
    """Nothing is assumed: shift the stimulus by 100 frames and drop the last ramp."""
    s = fs.stimulus()
    cmd = np.roll(s["command_v"], 100)
    cmd[fs.RAMPS[1][0] + 100:] = 0.0
    meta = fs.metadata()
    meta["params"]["std_ranges"] = [[301, 701], [8000, 8200]]
    p = pr.build_protocol(dict(on=cmd > 0, command_v=cmd, fps=fs.FPS), meta)
    assert [e.name for e in p.stim_epochs] == ["step_1", "step_2", "step_3", "step_4", "ramp_1"]
    assert p.stim_epochs[0].start_frame == fs.STEPS[0][0] + 101
    assert len(p.of_type("blue_off")) == 5 and len(p.baseline_periods) == 2


def test_protocol_rejects_inconsistent_inputs():
    s, meta = fs.stimulus(), fs.metadata()
    bad = dict(meta, params=dict(meta["params"], std_ranges=[[700, 900]]))          # overlaps step 1
    with pytest.raises(ValueError, match="baseline frames fall inside"):
        pr.build_protocol(s, bad)
    with pytest.raises(ValueError, match="frame rate mismatch"):
        pr.build_protocol(dict(s, fps=500.0), meta)
    with pytest.raises(ValueError, match="fewer than"):
        pr.build_protocol(dict(on=s["on"][:4000], command_v=s["command_v"][:4000], fps=fs.FPS), meta)
    with pytest.raises(ValueError, match="never above zero"):
        pr.build_protocol(dict(on=np.zeros(fs.N_MOVIE, bool), command_v=np.zeros(fs.N_MOVIE), fps=fs.FPS), meta)


def test_package_rule_baseline_is_derived_from_the_epochs():
    p = fs.protocol()
    q = pr.package_rule_baseline(p)
    stim = p.stim_epochs
    got = [(int(b[0]), int(b[-1])) for b in q.baseline_periods]
    assert got[0] == (50, stim[0].start_frame - 1)
    assert got[1:6] == [(e.start_frame - 50, e.start_frame - 1) for e in stim[1:]]
    assert got[6] == (stim[-1].end_frame + 601, p.n_frames - 20)
    assert [(int(b[0]), int(b[-1])) for b in p.baseline_periods] != got and p.epochs == q.epochs


# Frame numbers of the 443screen2 protocol and of pyali's baseline windows. None may appear as a
# number in the feature code: they have to come from output_data.mat and fov_metadata.json.
_PROTOCOL_NUMBERS = {
    799, 800, 1198, 1199, 1200, 1598, 1599, 1600, 1998, 1999, 2000, 2398, 2399, 2400, 2798, 2799, 2800,
    3198, 3199, 3200, 3598, 3599, 3600, 3998, 3999, 4000, 5598, 5599, 5600, 5998, 5999, 6000, 7598, 7599, 7600,
    8389, 8390, 8399, 8400, 8408, 201, 601, 1321, 1481, 2881, 3041, 5841, 5993, 7841, 8241, 8200, 8379,
    1550, 2350, 3150, 3950, 5950}


def test_no_protocol_frame_number_is_set_in_code():
    files = [os.path.join(_REPO, "pyali", "features", f) for f in sorted(os.listdir(os.path.join(_REPO, "pyali", "features")))
             if f.endswith(".py")] + [os.path.join(_REPO, "scripts", "featurize_plate.py")]
    assert len(files) >= 9
    hits = []
    for path in files:
        with open(path) as fh:
            for tok in tokenize.generate_tokens(io.StringIO(fh.read()).readline):
                if tok.type == tokenize.NUMBER:
                    try:
                        v = float(tok.string)
                    except ValueError:
                        continue
                    if v in _PROTOCOL_NUMBERS:
                        hits.append(f"{os.path.basename(path)}:{tok.start[0]} {tok.string}")
    assert not hits, f"protocol frame numbers hard-coded: {hits}"


_REF = [("140913_P-4_W-C3_443-2_443screen2_DIV35__burst45", "20260716")]
_MOUNT = os.environ.get("PYALI_S3_MOUNT", "/mnt/s3ab")
_TSV = "AB/pyali/443screen2/tune/shared/burst45_A2_C3_stimulus_metadata/stimulus_epochs.tsv"


@pytest.mark.skipif(not os.path.isfile(os.path.join(_MOUNT, _TSV)), reason="bucket not mounted (set PYALI_S3_MOUNT)")
@pytest.mark.parametrize("fov,day", _REF)
def test_real_recording_reproduces_the_stored_epoch_table(fov, day):
    f = st.frame_stimulus(os.path.join(_MOUNT, "AB", day, fov, "output_data.mat"))
    ep = st.epochs_from_frames(f["on"], f["command_v"])
    with open(os.path.join(_MOUNT, _TSV)) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh][1:]
    assert f["fps"] == pytest.approx(800.0) and len(ep) == len(rows) == 6
    for e, r in zip(ep, rows):
        assert (e["type"], e["first"], e["last"]) == (r[1], int(r[2]), int(r[3]))
        assert e["command_v_max"] == pytest.approx(float(r[10]), abs=2e-4)
