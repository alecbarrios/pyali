# Per-cell features (`pyali.features`): dictionary

One row of features per cell, computed from a field's pyali traces. The code is a Python port of the
per-cell stage of the MATLAB package *Optopatch_analysis 2.7 (weighted_brightness)*. Citations are to
that package: **E** = `analysis_manuscript_V2.7_weighted_brightness.m`, **TEF** =
`traces_extract_features.m`, **C** = `make_trace_analysis_config_v2.m`.

No MATLAB output exists for these traces, so the port could not be compared with MATLAB. It is checked
against synthetic traces with known spikes (`tests/test_features_*.py`) and against real data
(`scripts/experiments/g1/`).

Run: `python scripts/featurize_plate.py --inventory <inventory.csv> --plate 3 --profile <name> --out <feature folder> --work <scratch>`.

## 0. Settings profiles

`--profile` is required. The profile and every setting are written to each well's
`analysis_metadata.json`.

| profile | what it changes from the package | where it was run |
|---|---|---|
| `package` | nothing | 443screen2 plate 3: `plate_3/raw/TraceAnalysis/` |
| `443screen2_v1` | spike detection threshold 4.5σ instead of 6σ | 443screen2 plate 3: `plate_3/raw/TraceAnalysis_443screen2_v1/` |

- A later change gets a new profile name and its own folder; earlier runs are kept for comparison.
- `--set NAME=VALUE` overrides one setting; the run is then recorded as `<profile>+custom`.
- Evidence behind `443screen2_v1` (cycle G2, plate 3): at 4.5σ about 1% of called spikes are expected
  from noise (0.1% at 6σ, about 10% at 3.5σ), and 94% of cells have a spike instead of 78%.
- `scripts/qc_features.py` draws the detection for one field under a given profile (cells across the
  quartiles of spike SNR, spike-triggered images, detection signal with the threshold lines).

## 1. Where each input comes from

Nothing about the stimulus or the recording is set in code (a test enforces it).

| input | source |
|---|---|
| stimulus epochs (first and last frame, step or ramp) and the command level in every frame | the field's own `output_data.mat`: the DAQ's stimulus command and camera triggers (`pyali/features/stimulus.py`) |
| stimulus level | command voltage ÷ the largest command voltage in that recording |
| epoch names | `step_1`…, `ramp_1`…, numbered in time order within each type; a `blue_off_k` epoch follows stimulus epoch k up to the next one |
| baseline (stimulus-off) windows | `params.std_ranges` in the field's `fov_metadata.json`, the windows pyali itself used |
| frame rate, frames | `params.fps` and `n_frames_analyzed` in `fov_metadata.json`; the rate is checked against the trigger interval |
| traces, cells | `signals.h5` `/traces/raw` (spikes positive, baseline negative) and `cells.parquet` |

The protocol each field was analysed with is written to `stimulus_epochs.parquet`. For 443screen2 plate
3, all 672 fields have the same recording: steps at frames 800–1199, 1600–1999, 2400–2799, 3200–3599 at
25, 50, 75 and 100%, and ramps at 4000–5599 (to 100%) and 6000–7599 (to 33%).

## 2. Processing, in order

| step | what happens | source |
|---|---|---|
| bleaching correction | 80-frame moving median; `a·exp(b·x) + c·exp(d·x)` fitted to it over the baseline windows (x = normalised time); trace ÷ fit. Single exponential if the double one is rejected (non-finite, changes sign, or within 5% of zero relative to the baseline). The cell fails if the corrected trace exceeds 50 × its baseline level | `traces_exp_corr.m`; C:40-54 |
| normalization | `(b − x) / b`, b = mean over the baseline windows. Baseline ≈ 0, depolarisation positive, units −ΔF/F0 | `traces_flip_norm.m:34-42` |
| residual drift | a line through the medians of the baseline windows is subtracted. The cell fails if those medians span 0.15 or more | `traces_residual_drift_corr.m`; C:71-85 |
| low and high pass | low pass = 80-frame moving median; high pass = trace − low pass | `traces_SNR_filter.m:175-182` |
| SNR | noise = std of the high pass over the baseline windows; `SNR_step`, `SNR_spike` = largest low-pass / high-pass value (400 frames excluded at each end) ÷ noise | `traces_SNR_filter.m:190-241` |
| spike kernel | spikes of at least 8 × noise on the high pass, not within 10 frames of another; their mean waveform, 31 samples. A cell with none keeps a one-sample kernel | `traces_STA_kernel.m`; C:117-151 |
| spike detection | high pass correlated with the kernel; threshold 6 × the std of that over the baseline windows; peaks more than 5 frames apart; each moved to the high-pass maximum within ±2 frames | TEF:339-376, 675-735; C:157-164 |
| spike shape | per spike, on the normalized trace from −20 to +30 frames: onset (first sustained rise within 3 frames before the peak), height, widths, after-hyperpolarization, strokes. Spikes within 50 frames of the start or 101 of the end are counted but not measured | `detect_AP_onset.m`; TEF:792-994 |

## 3. `features.parquet`: 280 columns

The columns of every table, with their types and order, are declared in `pyali/features/table_schema.py`; a well
that deviates is not published. The count of 280 is for a recording of 8,389 frames with four steps and two ramps.

`cell_id`, `VMAP_ratio`, `weighted_brightness`, the package's 273 features, and 4 added columns.
`<e>` is one of `step_1`, `step_2`, `step_3`, `step_4`, `ramp_1`, `ramp_2`. "nm" = normalized units
(−ΔF/F0). A value is missing when it cannot be computed; a count is missing only for a cell with
`qc_analysis_fail`.

| columns | n | definition | units | source |
|---|---|---|---|---|
| `cell_id` | 1 | pyali cell identifier | | E:879 |
| `VMAP_ratio` | 1 | always missing: its reference frames (after the stimulus protocol) are not in these movies | | E:882 |
| `weighted_brightness` | 1 | copied from `cells.parquet` | a.u. | E:885-898 |
| `AP_count_bin_001` … `_084` | 84 | spikes in frames 100(k−1)+1 … 100k (the last bin ends at the last frame) | count | TEF:328-334, 1241 |
| `AP_n_spikes` | 1 | all detected spikes | count | TEF:1031 |
| `AP_width20_median_ms`, `AP_width50_median_ms`, `AP_width80_median_ms` | 3 | median over spikes of the width at 20 / 50 / 80% of the onset-to-peak height (crossings by linear interpolation) | ms | TEF:1043-1045, 1544-1623 |
| `AP_width50_std_ms`, `AP_width50_CV` | 2 | spread of the half-height width (needs 2 spikes) | ms; ratio | TEF:1046-1047 |
| `AP_width50_rise_median_ms`, `AP_width50_fall_median_ms` | 2 | rising crossing to peak; peak to falling crossing | ms | TEF:1048-1049 |
| `AP_height_median`, `AP_height_CV` | 2 | peak − onset | nm; ratio | TEF:1051-1052 |
| `AP_AHP_median` | 1 | lowest value in the 30 frames after the peak (or up to the next spike) − onset | nm | TEF:878-941, 1053 |
| `AP_AHP_delay_median_ms` | 1 | time from peak to that lowest value | ms | TEF:1054 |
| `AP_upstroke_median`, `AP_downstroke_median` | 2 | steepest rise from onset to peak; steepest fall in the 20 frames after | nm/ms | TEF:951-972 |
| `AP_STA_width_ms`, `AP_STA_height`, `AP_STA_upstroke`, `AP_STA_downstroke` | 4 | the same measures on the cell's median spike waveform | ms; nm; nm/ms | TEF:1060-1163 |
| `AP_STA_AHP` | 1 | after-hyperpolarization of the median waveform of spikes with no other spike in the next 30 frames | nm | TEF:1084-1128 |
| `AP_<prop>_slope_<e>_…`, `AP_<prop>_intercept_<e>…` | 96 | line fitted to a spike property against spike time since epoch start (needs 3 spikes). Properties: `height`, `width20`, `width50`, `width80`, `width50_rise`, `width50_fall`, `AHP_delay`, `AHP_depth`. Suffixes: slope `_per_ms` (height, AHP depth) or `_ms_per_ms`; intercept none or `_ms` | per ms | TEF:1173-1235, 1628-1691 |
| `first_spike_delay_<e>_ms`, `last_spike_delay_<e>_ms` | 12 | first / last spike in the epoch, time since its start | ms | TEF:1328-1333 |
| `first_second_ISI_<e>_ms`, `penultimate_last_ISI_<e>_ms` | 12 | first / last inter-spike interval in the epoch (needs 2 spikes) | ms | TEF:1335-1338 |
| `max_spike_rate_<e>_Hz` | 6 | frame rate ÷ shortest interval | Hz | TEF:1339 |
| `frequency_time_slope_<e>_Hz_per_s`, `frequency_time_intercept_<e>_Hz` | 12 | line fitted to instantaneous rate against interval midpoint (needs 4 spikes) | Hz/s; Hz | TEF:1344-1355 |
| `pause_count_<e>`, `pause_max_gap_<e>_ms`, `pause_max_ratio_<e>` | 18 | pauses in the epoch: an interval of at least 50 ms that is at least 3 × the median of up to 3 intervals on each side. Needs 3 spikes; 0 when none | count; ms; ratio | TEF:1278-1326, 1974-2099; C:206-209 |
| `step_height_step_k` | 4 | median of the low pass over the step | nm | TEF:383-390 |
| `ramp_area_ramp_k` | 2 | area under the low pass over the ramp | nm × frames | TEF:392-399 |
| `rheobase_frame_ramp_k` | 2 | frame of the first spike in the ramp (1-based, absolute) | frame | TEF:1252-1261 |
| `decay_tau_<e>_ms` | 6 | time constant of `a·exp(−t/τ) + c` fitted to the low pass from 10 to 200 frames after the stimulus ends. Missing at the ends of the search range (1.25 ms to 1 s) | ms | TEF:286-321, 618-656, 1695-1907 |
| `rheobase_ms_ramp_k` **(added)** | 2 | time from ramp start to the first spike | ms | not in the package |
| `rheobase_stim_frac_ramp_k` **(added)** | 2 | recorded stimulus level in the frame of that spike, as a fraction of the recording's largest command | fraction | not in the package |

## 4. The other files (per well)

| file | row | columns |
|---|---|---|
| `cells_analysis.parquet` | cell | the `cells.parquet` columns (pyali's own spike count renamed `n_spikes_pyali`); `analysis_row`, `well_analysis_row`; `SNR_step`, `SNR_spike`, `noise_std`, `exp_fit_rmse`, `normalization_baseline`, `residual_drift_range`, `residual_drift_slope_per_sec`, `residual_drift_r2`, `residual_drift_post_range`; `STA_*` (kernel availability, spike counts, onset); `kernel_source` (`own`, or `none` = no filtering; runs from cycle G2 on); onset and after-hyperpolarization counters; the `qc_*` flags; `n_spikes`, `spike_start_idx`, `spike_end_idx` (rows of this cell in `spike_events.parquet`) |
| `spike_events.parquet` | spike | `cell_id`, `spike_index`, `spike_frames`, `onset_frames` (−1 = none), `width20/50/80_frames` and their `_rise_`/`_fall_` parts, `height`, `AHP`, `AHP_delay_frames` (−1 = none), `upstroke`, `downstroke`, `event_row` |
| `spike_waveforms.h5` | spike | `/waveforms`: the normalized trace from −20 to +30 frames around each spike, in `event_row` order; all NaN for a spike too close to the ends |
| `pause_cell_epochs.parquet`, `pause_events.parquet` | cell × epoch; pause | spike count, whether pauses could be evaluated, pause count; start and restart spike frames, gap, ratio |
| `processed_signals.h5` | | `/traces/normalized`, cells in `analysis_row` order |
| `stimulus_epochs.parquet` | field × epoch | recorded epochs and levels (not in the package) |
| `analysis_metadata.json` | | commit, settings, sources, per-field summaries (the package writes `.mat`) |

`qc_pass` = no bleaching-fit, normalization or drift failure, SNR not abnormal, input valid (E:824).
"Abnormal SNR" = step SNR over 1.5 × spike SNR, either SNR over 100, noise over 1, or not computable
(E:651). `qc_low_step_SNR` (under 4) and `qc_low_spike_SNR` (under 8) are reported but are not part of
`qc_pass`. `qc_mixed_trace` marks a cell with two spikes 5 frames apart or less.

**Conventions kept from the package.** Frame numbers (`spike_frames`, `onset_frames`,
`rheobase_frame_*`, pause frames, epoch frames) are 1-based; pyali's own `spikes.parquet` is 0-based.
`analysis_row`, `spike_index`, `event_row`, `spike_start_idx` and `spike_end_idx` are 1-based. HDF5
datasets are laid out as MATLAB writes them: h5py shape `(frames, cells)` and `(samples, events)`.

## 5. Differences from the package

1. **Protocol from data** (section 1). The package's protocol file has different stimulus levels for
   this screen (step 2 at 55%, the two ramps swapped). Its 273 features use frames only.
2. **Baseline windows are pyali's five**, not the package's seven (the 750 frames before the first
   step, the last 50 frames before each later stimulus, and a window near the end). This moves results:
   on six fields, 89% of the spikes found with pyali's windows are also found with the package's rule.
3. **Frames.** The traces have the movie's frames minus pyali's `truncate_last`. The package expects
   the full count; nothing it computes needs the missing frames except `VMAP_ratio`.
4. **Curve fit.** MATLAB's `fit(...,'exp2')` is replaced by a grid start plus Levenberg-Marquardt on the
   same model. Fits agree where the minimum is unique; MATLAB's start-point heuristic is not reproduced.
5. **Field by field.** The package loads a whole well and loses it if one field fails.
6. **Missing counts.** The package writes 0 spikes for cells whose input is invalid; here those are missing.
7. **Added:** the four rheobase columns, `n_spikes_pyali`, `stimulus_epochs.parquet`, JSON metadata.
8. **Not written:** `analysis_v2.mat`, `analysis_metadata.mat`, `spike_schema.mat`.

## 6. Things to know when using the features

- **At the package's 6σ the detector is conservative.** Against pyali's own peak detector on the same
  traces (plate 3 well C3), it finds 99% or more of peaks above 8 robust σ, 93% at 6–7σ and 56% at
  5–6σ. At 4.5σ (profile `443screen2_v1`) it finds 96% at 5–6σ and 82% at 4.5–5σ.
- **Cells with no kernel of their own** (60% of cells) are thresholded on the unfiltered high pass.
  An optional setting, `kernel_fallback=field_median`, filters them with the median of the field's
  kernels. It was tried and not adopted: 27% more spikes at a similar noise share, but 8% of the
  strongest peaks in those cells were lost.
- **Spikes right after a stimulus ends.** In the five frames after each stimulus ends there are 1.4×
  (6σ) to 1.6× (4.5σ) as many spikes as the preceding rate predicts, about 0.5% of all spikes; the
  first frames after onset are nearly empty. An abrupt fluorescence change when the stimulus light
  switches would explain both; that is not verified. Per-epoch features are largely unaffected;
  `AP_n_spikes` and the count bin holding each offset are.
- **One MATLAB detail is taken from documentation only:** the width of the 3-frame Gaussian used
  before the onset search (standard deviation = one fifth of the window). It affects where the onset is
  placed, and through it height and widths.
- **Regular high-rate trains with very large spikes** can leave side lobes in a cell's kernel (spikes
  12–15 frames apart pass the isolation rule), which then produce extra detections beside each spike.
  This appeared on a synthetic cell at 30σ and is a property of the package's method.
- **Results are reproducible bit for bit.** The code runs its math library on one thread; with several,
  a few cells per field shift at the 1e-6 level through the bleaching fit.
