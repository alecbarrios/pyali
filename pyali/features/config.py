"""Analysis settings of the per-cell stage, and the named profiles that change them.

The dataclass defaults are those of Optopatch_analysis 2.7, unchanged: values of
``make_trace_analysis_config_v2.m`` (cited ``C:<line>``), the defaults inside
``traces_extract_features.m`` for the fields that file does not set (``TEF:<line>``), and the
80-frame median filter the package keeps in its protocol struct
(``make_protocol_double_ramp_800Hz.m:97``). Lengths are in frames, as in the package. Nothing here
describes the stimulus or the recording: that is :mod:`pyali.features.protocol`.

Profiles (:data:`PROFILES`, :func:`get_config`):

``package``          the package's settings, nothing changed.
``443screen2_v1``    ``spike_snr_threshold`` 4.5; nothing else differs from the package.
``443screen2-2_v1``  ``spike_snr_threshold`` 4.0; nothing else differs from the package.

A profile names its output folder (:func:`pyali.output_layout.feature_folder`), so a new value of
any setting is a new profile.
"""
import dataclasses
from dataclasses import dataclass, asdict

VERSION = "TraceAnalysis_v2.6_pause_detection"
SOURCE = "Optopatch_analysis 2.7_weighted_brightness (python port, pyali.features)"


@dataclass(frozen=True)
class FeatureConfig:
    """Settings of the per-cell analysis. Lengths are in frames unless the name says otherwise.

    Sources in the package: ``C`` is ``make_trace_analysis_config_v2.m`` and ``TEF`` is
    ``traces_extract_features.m``.

    Attributes:
        profile: name of the profile these settings belong to.
        median_filter_size: window of the moving median that splits a trace into its slow and fast parts.

        exp_model: model of the bleaching fit, ``exp2`` (two exponentials). Source: C:40-54.
        exp_use_exp1_fallback: fit one exponential when the two-exponential fit fails.
        exp_min_fitted_baseline_fraction: smallest fitted baseline, as a fraction of its start, that is accepted.
        exp_max_corrected_fold: largest correction factor that is accepted.

        drift_max_baseline_range: largest range of the corrected baseline across its windows that passes
            QC. Source: C:71-85.
        drift_min_anchor_periods: fewest baseline windows the drift estimate needs.

        snr_step_threshold: step SNR below which a cell is flagged low. Source: C:91-111.
        snr_spike_threshold: spike SNR below which a cell is flagged low.
        snr_extreme_step_threshold: step SNR above which a cell is flagged abnormal.
        snr_extreme_spike_threshold: spike SNR above which a cell is flagged abnormal.
        snr_extreme_noise_std_threshold: noise standard deviation above which a cell is flagged abnormal.
        snr_edge_exclusion_frames: frames left out at each end of the recording when SNR is measured.

        sta_spike_snr_threshold: SNR a spike needs to enter the cell's spike-triggered average. Source: C:117-151.
        sta_min_peak_distance_frames: smallest distance between detected peaks for the average.
        sta_min_spike_interval_frames: a spike closer than this to another is left out of the average.
        sta_edge_start_exclusion_frames: spikes this close to the start are left out of the average.
        sta_edge_end_exclusion_frames: spikes this close to the end are left out of the average.
        sta_extract_pre_frames: frames before a peak in the averaged waveform.
        sta_extract_post_frames: frames after a peak in the averaged waveform.
        sta_kernel_half_width_frames: half width of the matched-filter kernel cut from the average.
        kernel_fallback: kernel of a cell without a spike-triggered average: ``delta`` (one sample, no
            filtering; ``traces_STA_kernel.m:72-73``) or ``field_median`` (the median of the field's
            kernels, each scaled to unit peak).
        kernel_fallback_min_cells: fewest kernels a field needs for ``field_median``; with fewer it is ``delta``.

        onset_smooth_window_frames: smoothing window of the waveform before the onset search. Source: C:136-145.
        onset_search_prepeak_frames: frames before the peak where the onset search ends.
        onset_dvdt_fraction: fraction of the largest slope that marks the onset.
        onset_min_sustain_frames: frames the slope must stay above that fraction.
        onset_d2_refine_radius_frames: radius of the second-derivative refinement of the onset.

        spike_snr_threshold: detection threshold of the filtered trace, in noise standard
            deviations. Source: C:157-224.
        min_peak_distance_frames: smallest distance between detected spikes.
        peak_refine_radius_frames: radius within which a detected peak moves to the trace maximum.
        spike_edge_pre_frames: spikes this close to the start get no waveform measurements.
        spike_edge_post_frames: spikes this close to the end get no waveform measurements.
        spike_extract_pre_frames: frames before a peak in a spike waveform.
        spike_extract_post_frames: frames after a peak in a spike waveform.
        ahp_search_post_frames: frames after a peak searched for the after-hyperpolarization.
        close_spike_fail_frames: a cell with two spikes at most this far apart fails the mixed-trace check.
        downstroke_search_frames: frames after a peak searched for the steepest downstroke. Source: TEF:966.

        pause_min_spikes: fewest spikes an epoch needs for pause detection. Source: C:206-209.
        pause_neighbor_isis: number of neighbouring inter-spike intervals a gap is compared with.
        pause_min_gap_ms: shortest gap that can be a pause, in milliseconds.
        pause_ratio_threshold: a gap this many times its neighbours is a pause.

        ap_count_bin_frames: bin width of the spike-count histogram. Source: TEF:181-236.
        min_aps_for_adaptation_fit: fewest spikes an epoch needs for the adaptation fit.
        min_spikes_for_frequency_fit: fewest spikes an epoch needs for the frequency fit.
        decay_start_offset_frames: frames after an epoch's start where the decay fit begins.
        decay_end_offset_frames: frames after an epoch's start where the decay fit ends.
        decay_tau_hard_max_ms: largest decay time constant tried, in milliseconds.
        decay_tau_grid_points: number of time constants tried.
    """
    profile: str = "package"
    median_filter_size: int = 80

    exp_model: str = "exp2"
    exp_use_exp1_fallback: bool = True
    exp_min_fitted_baseline_fraction: float = 0.05
    exp_max_corrected_fold: float = 50.0

    drift_max_baseline_range: float = 0.15
    drift_min_anchor_periods: int = 3

    snr_step_threshold: float = 4.0
    snr_spike_threshold: float = 8.0
    snr_extreme_step_threshold: float = 100.0
    snr_extreme_spike_threshold: float = 100.0
    snr_extreme_noise_std_threshold: float = 1.0
    snr_edge_exclusion_frames: int = 400

    sta_spike_snr_threshold: float = 8.0
    sta_min_peak_distance_frames: int = 2
    sta_min_spike_interval_frames: int = 10
    sta_edge_start_exclusion_frames: int = 200
    sta_edge_end_exclusion_frames: int = 31
    sta_extract_pre_frames: int = 15
    sta_extract_post_frames: int = 30
    sta_kernel_half_width_frames: int = 15
    kernel_fallback: str = "delta"
    kernel_fallback_min_cells: int = 5

    onset_smooth_window_frames: int = 3
    onset_search_prepeak_frames: int = 3
    onset_dvdt_fraction: float = 0.15
    onset_min_sustain_frames: int = 2
    onset_d2_refine_radius_frames: int = 1

    spike_snr_threshold: float = 6.0
    min_peak_distance_frames: int = 5
    peak_refine_radius_frames: int = 2
    spike_edge_pre_frames: int = 50
    spike_edge_post_frames: int = 101
    spike_extract_pre_frames: int = 20
    spike_extract_post_frames: int = 30
    ahp_search_post_frames: int = 30
    close_spike_fail_frames: int = 5
    downstroke_search_frames: int = 20

    pause_min_spikes: int = 3
    pause_neighbor_isis: int = 3
    pause_min_gap_ms: float = 50.0
    pause_ratio_threshold: float = 3.0

    ap_count_bin_frames: int = 100
    min_aps_for_adaptation_fit: int = 3
    min_spikes_for_frequency_fit: int = 4
    decay_start_offset_frames: int = 10
    decay_end_offset_frames: int = 200
    decay_tau_hard_max_ms: float = 1000.0
    decay_tau_grid_points: int = 192

    def as_dict(self):
        return asdict(self)


PROFILES = {
    "package": {},
    "443screen2_v1": dict(spike_snr_threshold=4.5),
    "443screen2-2_v1": dict(spike_snr_threshold=4.0),
}


def get_config(profile="package", overrides=None):
    """Settings of a named profile, with optional ``{name: value}`` overrides (typed from the
    field). An override makes the profile name ``<profile>+custom`` so outputs cannot be mistaken
    for the plain profile."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
    values = dict(PROFILES[profile], profile=profile)
    if overrides:
        fields = {f.name: f.type for f in dataclasses.fields(FeatureConfig)}
        for name, raw in overrides.items():
            if name not in fields or name == "profile":
                raise ValueError(f"unknown setting {name!r}")
            typ = fields[name]
            if typ is bool:
                if str(raw).lower() not in ("true", "false", "1", "0"):
                    raise ValueError(f"{name}: expected true/false, got {raw!r}")
                values[name] = str(raw).lower() in ("true", "1")
            else:
                values[name] = typ(raw)
        values["profile"] = profile + "+custom"
    cfg = FeatureConfig(**values)
    if cfg.kernel_fallback not in ("delta", "field_median"):
        raise ValueError(f"kernel_fallback must be 'delta' or 'field_median', got {cfg.kernel_fallback!r}")
    return cfg
