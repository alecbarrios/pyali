"""Analysis settings of the Optopatch_analysis 2.7 per-cell stage, unchanged.

Values are those of ``make_trace_analysis_config_v2.m`` (cited ``C:<line>``), the defaults inside
``traces_extract_features.m`` for the fields that file does not set (``TEF:<line>``), and the
80-frame median filter the package keeps in its protocol struct
(``make_protocol_double_ramp_800Hz.m:97``). Lengths are in frames, as in the package. Nothing here
describes the stimulus or the recording: that is :mod:`pyali.features.protocol`.
"""
from dataclasses import dataclass, asdict

VERSION = "TraceAnalysis_v2.6_pause_detection"          # C:33 (the package's own version string)
SOURCE = "Optopatch_analysis 2.7_weighted_brightness (python port, pyali.features)"


@dataclass(frozen=True)
class FeatureConfig:
    median_filter_size: int = 80                 # moving-median window, low/high-pass split

    # exponential (bleaching) correction -- C:40-54
    exp_model: str = "exp2"
    exp_use_exp1_fallback: bool = True
    exp_min_fitted_baseline_fraction: float = 0.05
    exp_max_corrected_fold: float = 50.0

    # residual baseline drift -- C:71-85
    drift_max_baseline_range: float = 0.15
    drift_min_anchor_periods: int = 3

    # SNR QC -- C:91-111
    snr_step_threshold: float = 4.0
    snr_spike_threshold: float = 8.0
    snr_extreme_step_threshold: float = 100.0
    snr_extreme_spike_threshold: float = 100.0
    snr_extreme_noise_std_threshold: float = 1.0
    snr_edge_exclusion_frames: int = 400

    # spike-triggered-average kernel -- C:117-151
    sta_spike_snr_threshold: float = 8.0
    sta_min_peak_distance_frames: int = 2
    sta_min_spike_interval_frames: int = 10
    sta_edge_start_exclusion_frames: int = 200
    sta_edge_end_exclusion_frames: int = 31
    sta_extract_pre_frames: int = 15
    sta_extract_post_frames: int = 30
    sta_kernel_half_width_frames: int = 15

    # AP onset -- C:136-145
    onset_smooth_window_frames: int = 3
    onset_search_prepeak_frames: int = 3
    onset_dvdt_fraction: float = 0.15
    onset_min_sustain_frames: int = 2
    onset_d2_refine_radius_frames: int = 1

    # spike detection and per-spike measurements -- C:157-224
    spike_snr_threshold: float = 6.0
    min_peak_distance_frames: int = 5
    peak_refine_radius_frames: int = 2
    spike_edge_pre_frames: int = 50
    spike_edge_post_frames: int = 101
    spike_extract_pre_frames: int = 20
    spike_extract_post_frames: int = 30
    ahp_search_post_frames: int = 30
    close_spike_fail_frames: int = 5
    downstroke_search_frames: int = 20           # TEF:966 (literal in the package)

    # firing pauses -- C:206-209
    pause_min_spikes: int = 3
    pause_neighbor_isis: int = 3
    pause_min_gap_ms: float = 50.0
    pause_ratio_threshold: float = 3.0

    # defaults set inside traces_extract_features.m -- TEF:181-236
    ap_count_bin_frames: int = 100
    min_aps_for_adaptation_fit: int = 3
    min_spikes_for_frequency_fit: int = 4
    decay_start_offset_frames: int = 10
    decay_end_offset_frames: int = 200
    decay_tau_hard_max_ms: float = 1000.0
    decay_tau_grid_points: int = 192

    def as_dict(self):
        return asdict(self)
