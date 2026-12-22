# configs

One JSON file per experiment. It is the only input of `scripts/run_dates.py` and lists every
setting of a run: extraction, then per-cell features.

```bash
python inventory/make_inventory.py $AB/20261203 $AB/20261205 $AB/20261206   # once per date
python scripts/run_dates.py configs/443screen2-2.json --plan                # show the plan, touch nothing
python scripts/run_dates.py configs/443screen2-2.json                       # run the config's dates
python scripts/run_dates.py configs/443screen2-2.json 20261205              # run only these dates
python scripts/run_dates.py configs/443screen2-2.json --stage extract       # extraction only
python scripts/run_dates.py configs/443screen2-2.json --stage features      # features only
python scripts/run_dates.py configs/443screen2-2.json --verify-only         # check completeness only
```

Stage `extract`: `run_dates.py` (dates, config) → `run_plate.py` (one plate) → `run_corpus.py`
(one well) → `run_pyali.py` (one video) → `pyali.pipeline.process_fov`.

Stage `features` starts only when every plate of the run is complete: `inventory_outputs.py`
(master inventory of the outputs) → `featurize_plate.py` (one plate) → `inventory_outputs.py`
again, and the master inventory is uploaded to `<out_root>/inventory/`.

Re-running resumes both stages.

## 1. Run settings (top level of the config)

| key | controls | `443screen2-2.json` |
| --- | --- | --- |
| `experiment_id` | id in `fov_id` / `cell_id`; only inventory rows with this `batch` run | `443screen2-2` |
| `date_root` | folder holding the date folders and their `inventory.csv` | `/home/jovyan/spatial-technology-platform/AB` |
| `s3_date_root` | the same folder as an `s3://` address (for the master inventory's paths) | `s3://spatial-technology-platform/AB` |
| `dates` | date folders to run when none are given on the command line | `20261203`, `20261205`, `20261206` |
| `fov_types` | kinds of video to run: `burst`, `test` | both |
| `test_fov_start` | FOV number of a well's first test video (tests have no burst number) | 901 |
| `mount` | bucket and folder of the read-only Mountpoint mount. The run mounts it (`sudo mount-s3 --read-only`) when it is not mounted; `null` = no mount handling | `spatial-technology-platform` at `/mnt/s3ab` |
| `src_root` | where the movies are read from; inventory paths are re-rooted here from the date folder on. `null` = the inventory paths as written | `/mnt/s3ab/AB` |
| `out_root` | outputs go to `<out_root>/plate_<N>/<variant>/Well_<well>/<folder>/` | `s3://spatial-technology-platform/AB/pyali/443screen2-2/analysis_outputs` |
| `variant` | version of the movies: `raw` or `denoised-cellmincer` | `raw` |
| `scratch` | local scratch; a video's outputs stay here until uploaded and checked | `/home/jovyan/pyali_scratch` |
| `profile` | parameter profile (`run_pyali.py --profile`) | `443screen2-2` |
| `workers` | videos processed at once | 8 |
| `threads` | CPUs per video (BLAS threads and region workers) | 8 |
| `max_fov_rss_gb` | a video's process is killed above this memory | 28 |
| `min_avail_gb` | wait to start a video while free RAM is below this | 25 |
| `kill_below_avail_gb` | below this much free RAM the most recently started video is killed; 0 = off | 10 |
| `focus_abs`, `focus_rel` | focus-suspect thresholds of `focus_report.csv` (review only, nothing is excluded) | 3e-4, 1/3 of the well median |
| `run_pyali_args` | extra `run_pyali.py` options for every video, e.g. `["--figures"]` | none |
| `params` | every extraction parameter, see section 2 | the profile's values |
| `features` | the features stage, see section 4 | profile `443screen2-2_v1` |

Fixed by the scripts, not in the config: `run_corpus.py --stagger-s` (2 s between launches),
`--min-free-disk-gb` (40), and the per-video identity, which comes from the date inventory.

### Memory and CPUs

Measured on one mid-well video (P02 A3 burst 28, 2,943 cells) with 8 CPUs: 222 s and a peak of
21.5 GB, reached for a few seconds while the reference image is built; the rest of the run stays
under 12 GB. The machine has 64 CPUs and 261 GB of RAM.

- The run is refused unless `workers × max_fov_rss_gb + min_avail_gb` fits in the machine's RAM,
  so the kill limits alone keep the run inside it: 8 × 28 + 25 = 249 GB.
- While it runs: a video is not started below `min_avail_gb` of free RAM, a video above
  `max_fov_rss_gb` is killed, and below `kill_below_avail_gb` of free RAM the newest video is
  killed. A killed video is recorded as failed and runs again on resume.
- 8 at once uses all 64 CPUs at 8 each; at the measured peak that is about 172 GB. More than 8
  needs fewer `threads` per video.

## 2. Extraction parameters (`params`, the fields of `pyali.params.Params`)

A scalar changed here is passed to every video as `run_pyali.py --set NAME=VALUE`. The frame
ranges and `patch_size` cannot be passed that way: to change them, edit the profile in
`pyali/params.py`. `run_dates.py` stops if a name is misspelled or missing.

| parameter | controls | 443screen2-2 |
| --- | --- | --- |
| `nrow`, `ncol` | frame height, width (px) | 1024, 1024 |
| `read_dtype` | on-disk sample type | `uint8` |
| `fps` | frame rate (Hz) | 800 |
| `truncate_last` | trailing frames dropped (8,389 of 8,399 analysed) | 10 |
| `n_ref` | frames for the correlation reference image | 600 |
| `reference_frames` | frames averaged for the raw reference (segmentation, brightness, focus) | 300 |
| `background_radius` | px; disk opening of the large-scale background; also the soma watershed's opening | 50 |
| `background_sigma` | px; Gaussian smoothing of that background | 40 |
| `disk_radius` | px; disk opening of each time-varying background anchor | 15 |
| `bkg_ranges` | stimulus-off frame windows for the background anchors (1-indexed) | 201–601, 1321–1481, 2881–3041, 5841–5993, 7841–8241 |
| `std_ranges` | stimulus-off frame windows for noise estimates | same as `bkg_ranges` |
| `saturation_clip` | zero values above this (16-bit data); null = off | null |
| `filter_window` | frames; moving-median high-pass of each region patch | 8 |
| `detect_median_window` | frames; median filter of the region trace for spike detection | 32 |
| `detect_edge_frames` | frames zeroed at each end of the detection signal | 16 |
| `threshold_factor` | detection threshold × mean absolute deviation (about 3.2 σ) | 4.0 |
| `min_peak_interval` | frames; the largest spike within this window is kept | 25 |
| `seg_smooth_sigma` | px; Gaussian before the hysteresis threshold | 2.0 |
| `seg_high_sigma`, `seg_low_sigma` | hysteresis seeds / growth at background + n σ | 6.0, 3.0 |
| `seg_min_area` | px; smallest hysteresis object | 15 |
| `ws_tophat_radius` | px; soma-scale top-hat | 3 |
| `ws_bg_sigma` | px; Gaussian on the top-hat's large opening | 20.0 |
| `ws_percentile` | the top (100 − p)% of the soma image is the watershed mask | 95.0 |
| `ws_close_radius` | px; closing of that mask | 2 |
| `ws_h` | h-maxima depth for the watershed markers | 0.03 |
| `max_region_bbox_frac` | drop regions whose bounding box exceeds this fraction of the frame; null = off | 0.01 |
| `patch_size` | px; minimum analysis patch around a region | 27 × 27 |
| `svd_rank` | SVD rank for denoising spike frames before localisation | 10 |
| `com_radius`, `com_n_pixels` | spike centre: up to n pixels within r px of the brightest | 6.0, 25 |
| `spike_merge_distance_px` | same-frame spikes linked within this distance are one event | 8.0 |
| `ali_cluster_factor` | spike-density map bins per pixel | 4 |
| `ali_cluster_threshold` | density below which no cluster forms | 0.15 |
| `ali_flood_margin` | bins around dense areas that the cluster watershed floods; null = whole map | 16 |
| `footprint_radius_px` | footprint = (2r + 1)² window around a cluster's mean spike centre | 6 |
| `whiten_traces` | noise-weighted (GLS) traces instead of least squares | false |
| `whiten_ridge`, `whiten_sigma_floor_pct`, `whiten_isolated_only` | GLS ridge, noise-floor percentile, isolated cells only | 0.001, 5.0, true |
| `trace_rcond` | pseudoinverse cutoff; null = numpy's default | null |
| `trace_chunk_bytes` | memory per chunk of the trace solve | 536870912 (512 MiB) |
| `trace_cond_limit` | above this condition number the solve uses the dense path | 1e12 |

`region_workers` (processes for the per-region work) is not in the config: every video gets
`threads`. Results do not depend on it.

## 3. Where these values have been run

`443screen2-2` is the settings of the 443screen2 raw production run at a 1024 × 1024 frame:
`Params.profile_443screen2` with `ws_percentile = 95`. The pixel size is the same as 443screen2,
so sizes in pixels carry over.

- The 443screen2 raw production run (3,358 videos, 800 × 800, commit `89212e0`) used every value
  above except the frame size, `ws_percentile = 95` included.
- The 443screen2 profile itself has had `ws_percentile = 90` since commit `21ca8c0` (cycle F1);
  that value is not used here.
- One 1024 × 1024 video has been extracted and featurized locally as a check (section 1), at
  `ws_percentile = 90` and 4.5 σ, before these two values were set; no production run has been made.

The stimulus timing carries over (the same six epochs frame for frame, 800 fps, 8,399 frames):
checked in all 30 test videos and two bursts of each of the 25 wells, read from each video's
`output_data.mat`.

## 4. Features stage (`features`)

| key | controls | `443screen2-2.json` |
| --- | --- | --- |
| `profile` | settings profile of `pyali/features/config.py`: `package` (the MATLAB package's values, 6 σ detection), `443screen2_v1` (4.5 σ) or `443screen2-2_v1` (4 σ). It names the output folder (`TraceAnalysis_<profile>`, built by `pyali/output_layout.py`), so earlier runs are kept | `443screen2-2_v1` |
| `jobs` | fields featurized at once (one CPU each) | 56 |
| `baseline` | `pyali` = the extraction's stimulus-off windows; the only value a config accepts | `pyali` |
| `stimulus_channel` | DAQ channel of the blue stimulus command in `output_data.mat` | `Blue LED 488` |
| `illumination_channel` | DAQ channel of the imaging light of the red voltage channel; checked to be in every recording and its level recorded. `null` = not read | `White LED` |
| `trigger_channel` | DAQ channel with one pulse per camera frame | `Cam Trigger` |
| `frames_per_recording` | frames a field must have been analysed with (the inventory's `n_frames_analyzed`). A field with another count is left out of its well: no features are computed for it, its well's `analysis_metadata.json` names it in `fields_left_out`, the master inventory lists it as `left out` and the report lists it under "Fields left out" | 8389 |
| `settings` | every field of `FeatureConfig`; must equal the profile. A different value is a new profile in `pyali/features/config.py`, and with it a new folder | the profile's values |

The 443screen2 recordings name the stimulus channel `Red LED 615`; a recording that lacks the
configured channel fails with the list of channels it has. The stimulus epochs, their levels and
the frame rate of every field come from its own `output_data.mat`.

`settings`, by group (lengths in frames unless the name says otherwise):

| group | settings |
| --- | --- |
| filtering | `median_filter_size` 80 |
| bleaching correction | `exp_model` exp2, `exp_use_exp1_fallback` true, `exp_min_fitted_baseline_fraction` 0.05, `exp_max_corrected_fold` 50 |
| residual drift | `drift_max_baseline_range` 0.15, `drift_min_anchor_periods` 3 |
| SNR quality control | `snr_step_threshold` 4, `snr_spike_threshold` 8, `snr_extreme_step_threshold` 100, `snr_extreme_spike_threshold` 100, `snr_extreme_noise_std_threshold` 1, `snr_edge_exclusion_frames` 400 |
| spike-triggered-average kernel | `sta_spike_snr_threshold` 8, `sta_min_peak_distance_frames` 2, `sta_min_spike_interval_frames` 10, `sta_edge_start_exclusion_frames` 200, `sta_edge_end_exclusion_frames` 31, `sta_extract_pre_frames` 15, `sta_extract_post_frames` 30, `sta_kernel_half_width_frames` 15, `kernel_fallback` delta, `kernel_fallback_min_cells` 5 |
| spike onset | `onset_smooth_window_frames` 3, `onset_search_prepeak_frames` 3, `onset_dvdt_fraction` 0.15, `onset_min_sustain_frames` 2, `onset_d2_refine_radius_frames` 1 |
| spike detection and measurement | `spike_snr_threshold` 4, `min_peak_distance_frames` 5, `peak_refine_radius_frames` 2, `spike_edge_pre_frames` 50, `spike_edge_post_frames` 101, `spike_extract_pre_frames` 20, `spike_extract_post_frames` 30, `ahp_search_post_frames` 30, `close_spike_fail_frames` 5, `downstroke_search_frames` 20 |
| firing pauses | `pause_min_spikes` 3, `pause_neighbor_isis` 3, `pause_min_gap_ms` 50, `pause_ratio_threshold` 3 |
| per-epoch fits | `ap_count_bin_frames` 100, `min_aps_for_adaptation_fit` 3, `min_spikes_for_frequency_fit` 4, `decay_start_offset_frames` 10, `decay_end_offset_frames` 200, `decay_tau_hard_max_ms` 1000, `decay_tau_grid_points` 192 |

Where these have been run: every value except the detection threshold, on 443screen2 plate 3
(672 fields, at 6 σ and at 4.5 σ) and on the one 443screen2-2 check video with the channels above
(at 4.5 σ: 2,943 cells, 137,327 spikes, 2,785 pass QC). A 4 σ threshold has not been run; the
noise share of the detected spikes was measured at about 1% at 4.5 σ (cycle G2) and is expected
to be higher at 4 σ.

## 5. Not driven by this config

- The denoised-movie variant: the features stage reads `plate_<N>/raw/` only.
- Per-field QC sheets (`scripts/qc_features.py`, `scripts/qc_footprints.py`) and the embedding
  and clustering of cycle G3 (`scripts/experiments/g3/`).
- The cell-to-guide mapping (pyreg) and the population stage that depends on it.

## Features of an extracted experiment: `443screen2_features.json`

    python3 scripts/run_release.py features configs/443screen2_features.json --plan    # check and print; changes nothing
    python3 scripts/run_release.py features configs/443screen2_features.json           # run; the same command resumes

The driver runs only from a copy of a release (section "Releases" below), with a config of that release; started any
other way, its preflight fails and nothing starts.

Read by `scripts/run_features.py` through `pyali/features/run_config.py`. Every key below is required, no other key is
accepted, and a value of the wrong type or outside its allowed set stops the run before anything starts. The run does
five steps in order and stops at the first that fails: preflight, acceptance, plates, inventory, report.

| Key | Value | Meaning |
|---|---|---|
| `experiment_id` | `443screen2` | names the master inventory, `<out_root>/inventory/inventory_443screen2.csv` |
| `out_root` | `s3://.../AB/pyali/443screen2/analysis_outputs` | every output path is built from it by `pyali/output_layout.py` |
| `variant` | `raw` | the extraction the features are computed from |
| `mount` | bucket at `/mnt/s3ab` | read-only mount the inputs are read through; the run mounts it when it is not |
| `inventory_src_prefix` | `/home/jovyan/spatial-technology-platform/` | the prefix of the inventory's `src_dir` values that stands for `s3://<bucket>/` |
| `scratch`, `min_free_scratch_gb` | `/home/jovyan/pyali_scratch`, 100 | local scratch (`<scratch>/443screen2_features/`) and the free space a run needs |
| `plates` | `[1, 2, 4, 5]` | plates to featurize, in order; complete wells are skipped |
| `acceptance` | plate 3 well C3 | a published well that is recomputed first; every data file must equal the published one |
| `features.profile` | `443screen2_v1` | settings profile of `pyali/features/config.py`; it names the folder `TraceAnalysis_443screen2_v1` |
| `features.jobs` | 58 | fields featurized at a time |
| `features.baseline` | `pyali` | baseline windows from the extraction's own metadata |
| `features.*_channel` | `Red LED 615`, none, `Cam Trigger` | DAQ channels of the stimulus, the illumination (not read) and the camera trigger |
| `features.frames_per_recording` | 8389 | frames a field must have been analysed with; a field with another count is left out of its well and recorded as such (section 4) |
| `features.settings` | every setting of the profile | must equal the profile; a different value is a new profile, and with it a new folder |

Outputs, per plate: `plate_<N>/raw/TraceAnalysis_443screen2_v1/Well_<well>/` and, in its `_runs/`,
`featurize_run_plate_<N>.json`, `featurize_fields_plate_<N>.csv` and `featurize_plate_<N>.log`. The acceptance record is
`plate_3/raw/TraceAnalysis_443screen2_v1/_runs/acceptance_plate_3_C3_<commit>.json`. The master inventory is replaced
only if it did not change on S3 while it was recomputed; the previous copy goes to `inventory/_backup/`.

A well gets its completion marker only when its tables and arrays match the schema declared in
`pyali/features/table_schema.py`: the same columns, types and order, and sizes that agree with the well's own
metadata. A new column is one line in that module.

The report of the profile is `reports/features_443screen2_v1.md` with its per-well table
`reports/features_443screen2_v1.csv`. It is rebuilt on every run from the master inventory, the wells' metadata and
the run records on S3 (`pyali/features/run_report.py`), and is the record of what is featurized; it is never edited by
hand.

Decisions behind the values: the 4.5 sigma detection threshold of `443screen2_v1` (Alec, 2026-11-30); plates 1, 2, 4
and 5 get the settings plate 3 was featurized with (Alec, 2026-12-21); recordings shorter than 8,389 analysed frames
are left out (Alec, 2026-12-21; two fields: plate 2 well C3 burst 26 with 7,849 frames, plate 5 well C4 burst 22 with
8,285).

## Releases: `release.json`

    python3 scripts/make_release.py "what this release changes"                         # make a release
    python3 scripts/run_release.py features configs/443screen2_features.json [--plan]   # run the newest release

A release is a commit that passed the release gate. `scripts/make_release.py`, run in a clone with nothing uncommitted,
runs the test suite and the check of the generated architecture docs, gives the commit the next tag `release-v<N>`,
pushes the branch and the tag to every remote, and records the release on the bucket. `scripts/run_release.py` takes
the newest release tag of the clone it is in, requires its record on the bucket, clones that commit once to
`<copies>/release-v<N>/pyali` with `release.json` beside it, and starts the driver there. The files of the working
clone are never run, so every machine runs the same code and a later commit cannot change a run that has started.
A config path given to the driver is read from the release copy, so a config change is a release too.

| Key | Value | Meaning |
|---|---|---|
| `records` | `s3://spatial-technology-platform/AB/pyali/releases` | one record per release, `release-v<N>.json`: tag, commit, branch, message, time |
| `copies` | `/home/jovyan/pyali_release` | local directory of the release copies |
| `python` | `/home/jovyan/.venvs/pyali/bin/python` | interpreter that runs the release gate and the drivers |

The settings a run uses are those of the release it runs. Each rule is checked at one place:

| Gate | Where | What it checks |
|---|---|---|
| release | `scripts/make_release.py` | tests (path grammar, repository rules, schemas, configs), generated docs |
| machine | preflight of `scripts/run_features.py` | unchanged release copy, config from the release, mount, CPUs, scratch, inputs; then the acceptance well |
| data | `pyali/features/io.py:write_well`, `scripts/inventory_outputs.py` | a well's tables against the schema before its completion marker; the inventory checks before it replaces the one on S3 |

Both scripts need the standard library only and run with any Python 3. `features` is the only driver started this way so far; `scripts/run_dates.py` is not yet.
