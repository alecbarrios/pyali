# pyali voltage-analysis pipeline: overview

What pyali does to one field of view, from the raw movie to one trace per cell. Written from the
source at commit `89212e0` (the commit of the 443screen2 raw run) and checked against that run's
logs. Questions about individual steps are answered in [pipeline_faq.md](pipeline_faq.md).

## Flowchart

![pyali pipeline](pipeline_flowchart.png)

Slide-ready files in this folder:

| file | use |
|---|---|
| `pipeline_flowchart.png` | one row, 8000 × 1399 px, for the width of a slide |
| `pipeline_flowchart_two_rows.png` | two rows, 5600 × 3358 px, larger text |
| `pipeline_flowchart.svg` | vector version of the one-row chart |
| `pipeline_flowchart.mmd`, `pipeline_flowchart_two_rows.mmd` | Mermaid source |

Both PNGs are under Google Slides' 25-megapixel image limit. To re-render after editing the source:

```bash
npm install @mermaid-js/mermaid-cli
npx mmdc -c mermaid_config.json -i pipeline_flowchart.mmd -o pipeline_flowchart.png -b white --size 8000
```

Colours: blue = spatial path (where cells are), yellow = temporal path (cleaning the movie),
green = spike-based steps. The thick box is the step that defines a cell.

## Where the numbers in the chart come from

They are **medians per field over all 3,358 fields** of the 443screen2 raw run (5 plates, 40
wells), read from each field's own log line. They are not averages.

| quantity | log line | median | mean | 10th–90th percentile | total |
|---|---|---|---|---|---|
| regions | `segmented N regions` | 1,100 | 1,019 | 396–1,295 | 3,420,502 |
| localized spikes | `spikes: N localized` | 34,328 | 29,697 | 4,514–44,143 | 99,721,821 |
| spikes after the same-frame merge | `N after the same-frame merge` | 33,204 | 28,753 | 4,473–42,604 | 96,550,962 |
| spikes in a cluster | `N in M density clusters` | 29,758 | 25,355 | 1,665–39,871 | 85,142,542 |
| clusters (spiking cells) | same line | 1,163 | 1,010 | 169–1,363 | 3,393,055 |
| cells (all footprints) | `trace extraction (pinv) for N footprints` | 1,204 | 1,098 | 408–1,385 | 3,688,424 |

Means are lower than medians because edge-of-well and out-of-focus fields have few cells.
The logs are in `plate_<N>/raw/_runs/<run_id>/logs/` under the run's `analysis_outputs` folder.

## The pipeline

**Frame size and bit depth.** For 443screen2 the profile fixes them: 800 × 800 px, 8-bit, 800 Hz,
8,399 frames, of which the last 10 are dropped. Without a profile, bytes per frame are read from
the acquisition sidecar file, every factor pair (H, W) is scored by the correlation between
adjacent pixels, and bit depth comes from a byte-plane test.

**Spatial path (where are the cells).**
- *Reference image.* The mean of the first 300 raw frames. Its illumination background is
  estimated with a morphological opening (disk of radius 50 px) followed by a Gaussian (σ = 40 px)
  and subtracted, giving the corrected image.
- *Segmentation* is the AND of two masks, split into connected regions (median 1,100 per field).
  - Signal mask: on the lightly smoothed corrected image, measure the field's own background
    level and noise σ. Keep pixels above background + 3σ that connect to a pixel above
    background + 6σ.
  - Soma mask: a soma-scale top-hat of the mean image, its top 5% of pixels, cut between
    neighbouring peaks by a watershed. (The raw run used the top 5%. The default for later
    runs is the top 10%, `ws_percentile=90`; see the FAQ, section 3.)
- *Region filter.* A region whose bounding box covers more than 1% of the frame is dropped (the
  dark band between wells).

**Temporal path (clean the movie).**
- *Background.* For each of the 5 stimulus-off windows, the mean frame is opened with a 29 px
  octagon. The background at any frame is the linear interpolation between these 5 images.
- *Rigid motion.* A per-frame (x, y) shift is solved by least squares against the spatial
  gradients of the mean image, and gradient × shift is subtracted. Shifts were 0.1–0.3 px.
- *Applied on read.* The corrected movie is never written out. The 8-bit movie stays in memory
  (5.4 GB) and the corrections are applied to the pixels and frames each step reads.
- *High-pass.* A per-pixel 8-frame moving median, sign-flipped so spikes are positive, computed
  only at the frames where spikes were detected.

**Spike detection per region.**
- The region's pixels are summed per frame and subtracted from a 32-frame moving median.
- Noise is the mean absolute deviation of that signal. Peaks above 4× it (about 3.2σ) are spikes.
- Within any 25 frames (31 ms) only the largest peak is kept.

**Spike localization.**
- The high-passed frame at each spike is taken, and all of a region's spike frames are denoised
  together with a rank-10 SVD.
- Up to 25 pixels are grown from the brightest pixel (within 6 px of it), and their
  intensity²-weighted centroid is the spike's sub-pixel position.

**Spike assignment across the whole field.**
- Spikes in the same frame within 8 px of each other are one event seen by two neighbouring
  regions; the stronger is kept (3.2% removed).
- All remaining spike positions are binned at ¼-pixel resolution, smoothed and thresholded. Each
  peak of this spike-density map is one cell; a watershed divides adjacent peaks.
- This step separates two cells that share a region and rejoins a cell split across two regions.

**Footprints.** For each cluster, the high-passed frames at its spikes are averaged over a
13 × 13 px window centred on the cluster's mean spike position, with negatives set to zero. A
region with no spike cluster keeps a max-projection footprint and is labelled `unclustered`,
`no_ap` or `no_com` (8% of cells in the run).

**Unmixing.** All footprints are stacked into a matrix F (pixels × cells) and the corrected movie
is solved for all cells jointly by least squares, one value per cell per frame. Traces come from
the corrected movie, not the high-passed one, so slow dynamics are kept.

**Outputs per field.** `cells.parquet` (position, spike count, brightness, source),
`spikes.parquet` (every localized spike), `signals.h5` (traces, footprints, images) and
`fov_metadata.json` (all parameters, timings and a focus score for QC).

## Glossary

| term | meaning |
|---|---|
| region | one connected blob of the segmentation mask; a candidate soma core, median about 26 px |
| bounding box | the smallest upright rectangle that contains a region |
| patch | the rectangle of movie read for a region: at least 27 × 27 px, grown to cover the bounding box |
| spike | one detected event in one region: a frame number plus a sub-pixel position |
| cluster | a group of spike positions that form one peak of the spike-density map; one cluster is one cell |
| footprint | a cell's weight image (13 × 13 px for a cluster), used to unmix its trace |
| cell | one row of the output: a cluster, or a region that fell back to a max-projection footprint |
