# configs

One JSON file per experiment. It is the only input of `scripts/run_dates.py` and lists every
setting of an extraction run.

```bash
python inventory/make_inventory.py $AB/20261203 $AB/20261205 $AB/20261206   # once per date
python scripts/run_dates.py configs/443screen2-2.json --plan                # show the plan, touch nothing
python scripts/run_dates.py configs/443screen2-2.json                       # run the config's dates
python scripts/run_dates.py configs/443screen2-2.json 20261205              # run only these dates
python scripts/run_dates.py configs/443screen2-2.json --verify-only         # check completeness only
```

Chain: `run_dates.py` (dates, config) → `run_plate.py` (one plate) → `run_corpus.py` (one well) →
`run_pyali.py` (one video) → `pyali.pipeline.process_fov`. Re-running resumes.

## 1. Run settings (top level of the config)

| key | controls | `443screen2-2.json` |
| --- | --- | --- |
| `experiment_id` | id in `fov_id` / `cell_id`; only inventory rows with this `batch` run | `443screen2-2` |
| `date_root` | folder holding the date folders and their `inventory.csv` | `/home/jovyan/spatial-technology-platform/AB` |
| `dates` | date folders to run when none are given on the command line | `20261203`, `20261205`, `20261206` |
| `fov_types` | kinds of video to run: `burst`, `test` | both |
| `test_fov_start` | FOV number of a well's first test video (tests have no burst number) | 901 |
| `src_root` | where the movies are read from; inventory paths are re-rooted here from the date folder on. `null` = the inventory paths as written | `/mnt/s3ab/AB` (Mountpoint, read-only) |
| `out_root` | outputs go to `<out_root>/plate_<N>/<variant>/Well_<well>/<folder>/` | `s3://spatial-technology-platform/AB/pyali/443screen2-2/analysis_outputs` |
| `variant` | version of the movies: `raw` or `denoised-cellmincer` | `raw` |
| `scratch` | local scratch; a video's outputs stay here until uploaded and checked | `/home/jovyan/pyali_scratch` |
| `profile` | parameter profile (`run_pyali.py --profile`) | `443screen2-2` |
| `workers` | videos processed at once | 8 |
| `threads` | CPUs per video (BLAS threads and region workers) | 8 |
| `max_fov_rss_gb` | a video's process is killed above this memory | 40 |
| `min_avail_gb` | wait to start a video while free RAM is below this | 25 |
| `focus_abs`, `focus_rel` | focus-suspect thresholds of `focus_report.csv` (review only, nothing is excluded) | 3e-4, 1/3 of the well median |
| `run_pyali_args` | extra `run_pyali.py` options for every video, e.g. `["--figures"]` | none |
| `params` | every extraction parameter, see section 2 | the profile's values |

Fixed by the scripts, not in the config: `run_corpus.py --stagger-s` (2 s between launches),
`--min-free-disk-gb` (40), and the per-video identity, which comes from the date inventory.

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
| `ws_percentile` | the top (100 − p)% of the soma image is the watershed mask | 90.0 |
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

`443screen2-2` is `Params.profile_443screen2` with a 1024 × 1024 frame; nothing else differs.

- The 443screen2 raw production run (3,358 videos, 800 × 800, commit `89212e0`) used every value
  above except two: the frame size, and `ws_percentile`, which was 95.
- `ws_percentile = 90` has been the committed default since commit `21ca8c0` (decided after cycle
  F1). It has been run on the six plate 3 well C3 test fields of that cycle, not on a production
  run. Set `"ws_percentile": 95.0` in the config to use the production run's value.
- No 1024 × 1024 video has been extracted yet, so time and memory per video are not measured.
  The movie is 8.8 GB against 5.4 GB at 800 × 800, where a video peaked at about 13 GB.

What carries over, and how it was checked: the stimulus timing (the same six epochs frame for
frame, 800 fps, 8,399 frames) in all 30 test videos and two bursts of each of the 25 wells, read
from each video's `output_data.mat`. Sizes in pixels assume the same magnification as 443screen2.

## 4. Later stages

Per-cell features (`scripts/featurize_plate.py`, settings in `pyali/features/config.py`, profiles
`package` and `443screen2_v1`) are a separate run on the extraction outputs and are not driven by
this config. `pyali/features/stimulus.py` reads the stimulus from the DAQ channel `Red LED 615`;
the 443screen2-2 recordings name that channel `Blue LED 488`, so that stage needs the channel name
before it can run on this batch.
