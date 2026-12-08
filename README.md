# pyali

A voltage-imaging waveform-extraction pipeline. Given a raw movie of a field of view, pyali:

1. builds a raw-unit mean reference and removes its illumination-scale background (mask-aware
   opening + normalized Gaussian), plus a correlation-weighted reference for QC,
2. estimates a non-uniform, time-varying background and a rigid motion shift, applied wherever
   pixels are read (the corrected movie is never materialized),
3. segments cells: a noise-calibrated hysteresis mask (seeds at background + 6 sigma grown to
   + 3 sigma, both measured per field) ANDed with a soma watershed that splits touching somata,
4. detects action potentials per region: a 32-frame median of the region's raw trace gives the
   detection signal, thresholded at 4 x its mean absolute deviation (about 3.2 sigma), keeping
   the largest peak within any 25-frame window,
5. localizes each spike to sub-pixel precision (rank-10 SVD of the region's spike frames, then an
   intensity^2-weighted centre of mass),
6. assigns spikes to cells across the whole field: same-frame spikes within 8 px are merged, and
   the survivors are clustered on a spike-density map (one cluster = one cell),
7. builds one footprint per cluster from that cluster's own spike frames (13 x 13 px), with a
   max-projection fallback for regions that have no cluster, and
8. recovers per-cell temporal traces by a joint least-squares solve over all footprints.

A plain-language description, a one-slide flowchart and answers to common questions are in
[`docs/pipeline/`](docs/pipeline/pipeline_overview.md).

Arrays are row-major C-order; movies are `[T, H, W]` and stay in their acquisition dtype (uint8
or uint16).

## Install

```bash
python3.9 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` is fully pinned for Python 3.9.7. The extraction itself uses numpy, scipy,
scikit-image, h5py, pandas, pyarrow and threadpoolctl (installed with scikit-learn); matplotlib and
plotly are for the figures.

## Analyze a movie

Point the CLI at a folder containing `frames1.bin` (plus the usual sidecars
`output_data.mat`, `frames1_dropped_frames.txt`, `frames1_ROI_mean_stdev.txt`). Frame
dimensions are auto-detected; `--figures` also saves the result plots.

```bash
python scripts/run_pyali.py "/path/to/your/video_dir" --figures
```

Writes to `/path/to/your/video_dir/analysis/` (the layout is defined in `pyali/results.py`,
the only writer and loader of these files):

- `cells.parquet` (+ `cells.csv` for eyeballing) — one row per cell:
  `cell_id` = `<fov_id>_C####`, `experiment_id`, `plate`, `well`, `fov`, `fov_id` =
  `<experiment>_P<plate:02d>_<well>_F<fov:03d>`, `fov_index` (position in a corpus run; 0 when
  unknown), `local_cell_id` (1..N), `trace_row` (0-based row in `signals.h5`), `x_px`/`y_px`
  (footprint centre, 1-indexed), `region_id` (segmentation region), `n_spikes` (APs assigned
  to the cell), `source` (`spiking` for a spike-cluster footprint; `no_ap` / `no_com` /
  `unclustered` for a region that fell back to one max-projection footprint because no AP was
  detected / no centroid survived the mask / none of its spikes reached a cluster),
  `weighted_brightness` (footprint-weighted mean of the brightness reference; NaN when the cell
  has no positive weight)
- `spikes.parquet` — one row per localized AP: `region_id`, `frame` (0-based), `row`/`col`
  (centre of mass, 1-indexed), `amplitude`, `cell_row` (-1 = not assigned to a cell), `peak_df`
  (coarse amplitude used to resolve same-frame duplicates), `kept` (survived the same-frame
  merge), `cluster` (spike-density cluster, 0 = none)
- `signals.h5` — `/traces/raw` float32 `[T, N]` on disk (gzip; MATLAB/Octave read it as
  `[N, T]`), `/footprints/{values,pixel,offsets}` (sparse COO per cell, C-order pixel index
  `row * W + col`), `/images/{reference,binary_map,brightness_reference}` (the last is the raw-
  unit mean of the first 300 frames minus its large-scale background: the segmentation input and
  the `x` in `weighted_brightness`), and attributes `height`, `width`, `n_frames`, `fps`, `fov_id`,
  `pyali_git`, `schema_version`
- `fov_metadata.json` — acquisition metadata, `identity`, the `focus_score` QC (variance of the
  Laplacian of the 300-frame mean over its squared mean; sharp 800x800 fields of this preparation
  score ~1e-3 to 3.5e-3, a defocused one ~1e-4 or less; also in the `signals.h5` attributes and
  the corpus manifest), every `Params` field under `params`,
  per-stage wall seconds under `timing_s`, cell counts by `source`, the git commit

Identity defaults come from the directory name (`P-4` → plate 4, `W-A2` → well, `burstN` → fov,
the batch token → experiment id); override with `--experiment-id --plate --well --fov --fov-index`,
e.g. `--plate 5` for the 20260715 folders that are named `P-1` but are plate 5.
- with `--figures`: `detected_regions.png`, `coms.png`, `cell_traces.png`,
  `center_of_cell_regions.png`, and **`cell_traces.html`** — an interactive plot
  (zoom/pan, hover for values, click a legend entry to hide/isolate a trace)

Read a result directory back with `pyali.results.load_results`:

```python
from pyali.results import load_results
r = load_results("/path/to/your/video_dir/analysis")
r.traces            # (N, T) float32, spikes positive
r.centers           # (N, 2) [row, col], 1-indexed
r.cells, r.spikes   # DataFrames
r.footprints.plane(k)   # dense (H, W) footprint of cell k; .dense() rebuilds the (H, W, N) array
```

`ALI_Result.mat` / `ALI_Int_Result.mat` are no longer written; `pyali.io.load_v73` stays for
reading archived runs.

An 800x800, 8,399-frame field takes about 2.3 minutes with 8 CPUs and peaks at about 13 GB of
RAM; progress is printed per stage.

## Analyze a corpus

Three scripts, one contract: an **inventory CSV** with one row per FOV directory.

```bash
# 1. inventory a dataset (any mounted root; nothing dataset-specific is hard-coded)
python scripts/build_inventory.py --root /mnt/stp/20260716 --experiment-id 443screen2 \
    --wells A2 C3 --out inv_20260716.csv --focus-dims 800 800
#    --focus-dims scores each movie's focus from its first 300 frames (column `focus`; ~1e-4 or
#    less = defocused) and lists the fields below a third of the dataset median
#    plate relabels are a flag, e.g. the 20260715 folders named P-1 that are plate 5:
python scripts/build_inventory.py --root /mnt/stp/20260715 --plate-map 20260715:P-1=5 \
    --experiment-id 443screen2 --out inv_20260715.csv

# 2. gate, then run one run_id (= P<plate>_<well>)
python scripts/run_corpus.py --inventory inv_20260716.csv --run-id P4_A2 \
    --s3-prefix s3://spatial-technology-platform/AB/pyali-443screen2 --expected-n 84 --dry-run
python scripts/run_corpus.py --inventory inv_20260716.csv --run-id P4_A2 \
    --s3-prefix s3://spatial-technology-platform/AB/pyali-443screen2 --expected-n 84 --workers 8
```

`build_inventory.py` walks the root for directories holding `frames1.bin`, parses plate / well /
burst / batch from each name (`pyali.metadata`), reads the acquisition sidecar
(`frames1_dropped_frames.txt`) and marks zero-byte, partial, aborted or unparseable movies as
excluded with a reason; excluded rows stay in the file so numbering is stable.

`run_corpus.py` runs each included FOV as its own `scripts/run_pyali.py` subprocess (which owns
profile, bit-depth and frame-range logic) in a thread pool: wait for RAM and scratch disk, run with
an RSS watchdog, upload the output directory to
`<s3_prefix>/Plate_<plate>/Well_<well>/<fov_name>/`, read the `cells.parquet` marker back from S3,
then delete the local copy. FOVs already carrying the marker are skipped on re-run. The run's
`manifest.jsonl` (one record per FOV: ids, timings, peak RSS, cell counts, errors), `fov_index.csv`
and per-FOV logs are archived to `<s3_prefix>/_runs/<run_id>/`. Use `--src-root` to re-root the
inventory's paths when the mount it was built on is absent, and put run_pyali options after `--`.

The per-FOV unit is `run_pyali.py`, so a Snakefile (one rule per inventory row) can replace
`run_corpus.py` for a cluster run without touching the pipeline.

`scripts/run_plate.py` runs a whole plate: one `run_corpus.py` per well, then a check that every
included FOV is present.

```bash
python scripts/run_plate.py --inventory inventory_443screen2.csv --plate 3 --variant raw \
    --out-root s3://spatial-technology-platform/AB/pyali/443screen2/analysis_outputs \
    --src-root /mnt/s3ab/AB --profile 443screen2 --workers 8 --threads 8
```

`scripts/run_dates.py` runs whole acquisition dates from one config file: it reads each date's
`inventory.csv` (written by `inventory/make_inventory.py`), builds the run inventory, runs
`run_plate.py` for every plate found and then the per-cell features (`featurize_plate.py`). It
mounts the bucket when needed and refuses a run whose memory limits do not fit the machine. Every
run setting, every `Params` field, every feature setting and the DAQ channel names are in the
config; [`configs/README.md`](configs/README.md) lists them.

```bash
python inventory/make_inventory.py $AB/20261203 $AB/20261205 $AB/20261206
python scripts/run_dates.py configs/443screen2-2.json --plan        # what would run
python scripts/run_dates.py configs/443screen2-2.json 20261205      # run one date
```

`--variant` (`raw` or `denoised-cellmincer`) names the version of the movies and is part of the
output path: a FOV lands at `<out-root>/plate_<N>/<variant>/Well_<well>/<fov_name>/`, and the run
records (`plate_summary.json`, `inventory_plate_<N>.csv`, `focus_report.csv`, per-well manifests
and logs) at `<out-root>/plate_<N>/<variant>/_runs/`. `--src-root` re-roots the inventory's paths,
for example onto a Mountpoint mount. Focus flags are for review only; nothing is excluded on them.

## Python API

```python
from pyali.pipeline import process_fov
from pyali.params import Params

# a profile bundles frame size, dtype and the stimulus-off frame ranges of one acquisition
p = Params.profile_443screen2()            # or Params(nrow=312, ncol=1200) for the 6GP002 defaults
out = process_fov("/path/to/video_dir", out_dir="/path/to/analysis", p=p, make_figures=True)
footprints, traces = out["footprints"], out["cell_traces"]     # SparseFootprints, (N, T)
```

`Params` holds all tunables (frame size, frame rate, background/baseline ranges, segmentation
thresholds, AP threshold and minimum interval, spike merge and clustering, footprint size, etc.).
The background and baseline frame ranges are acquisition-specific — set `Params.bkg_ranges` /
`Params.std_ranges` for your protocol.

## Benchmarking a pipeline change (SNR)

`snr_analysis/` is a harness for testing whether a change to the pipeline actually improves the
signal-to-noise ratio of the extracted waveforms, by comparing two runs on the same movie
(see [`snr_analysis/README.md`](snr_analysis/README.md)). Run the pipeline two ways, then:

```bash
python snr_analysis/snr/snr_compare.py RUN_A_DIR RUN_B_DIR --label-a new --label-b baseline --out report
```

It reports per-cell high-frequency noise floor, spike SNR, spectral HF-SNR, and cross-run
correlation/coherence, so an improvement is a measurable drop in noise floor and rise in spike
SNR — not just a changed output.

### Optional: whitened GLS trace extraction

`--whiten-traces` swaps the default unweighted pseudoinverse for a noise-weighted
(generalized-least-squares) trace extractor (`Params.whiten_traces`, off by default):

```bash
python scripts/run_pyali.py "/path/to/video_dir" --whiten-traces
```

This is an opt-in experiment — on shot-noise-limited data the benchmark above shows it does not
improve SNR (the bright signal pixels are also the noisiest, so inverse-variance weighting
discards signal); it is left in as a worked example of the benchmarking workflow. Default off
reproduces the standard pseudoinverse exactly.

## Helper: recover a movie's frame dimensions

`scripts/find_video_dims.py` recovers `(nrow, ncol)` from a headerless `.bin` by choosing the
factor pair of the pixels-per-frame that maximizes adjacent-pixel correlation. Pixels-per-frame
is auto-detected from the sidecar `.txt`:

```bash
python scripts/find_video_dims.py FRAMES.bin
```

## Memory and telemetry

The movie stays in its acquisition dtype (uint8: 5.4 GB for 800x800x8399); the adaptive
background and rigid motion corrections are estimated once and applied in float64 wherever pixels
are read (`pyali.movie.CorrectedMovie`), footprints are packed sparse as they are produced, and the
trace solve works on the footprint pixel union (`pyali.traces`). Every stage runs under
`pyali.telemetry.StageMeter`: `fov_metadata.json` records per-stage wall seconds (`timing_s`), CPU
seconds (`cpu_s`, so `cpu_s / wall_s` is the stage's effective parallelism), RSS start / end / peak
(`memory_gb`), `peak_rss_gb`, and `peak_mem_gb` (which also counts the region worker pool and is
what to budget per concurrent field).

## Architecture

`scripts/arch_graph.py` derives the module / function / dataflow graph from the source with the
standard-library `ast` module and renders two figures: the core voltage-extraction dataflow through
`process_fov`, and the post-hoc QC pass as script → file → script. Outputs live in
`docs/architecture/` (`architecture.html` is the self-contained page; the figures are also written as
standalone SVG and as Mermaid text, and `arch.json` is the full graph). They are committed, so
`--check` fails when they no longer match the source.

```bash
python scripts/arch_graph.py            # regenerate docs/architecture/
python scripts/arch_graph.py --check    # exit 1 if the committed outputs are stale
```

## References

This algorithm is modeled after the voltage extraction pipelines in Zhang, J., Gong, D., Barrios, A., et al. 2026 (unpublished), and Chen, TW, et al. Nature Methods (2025). 
