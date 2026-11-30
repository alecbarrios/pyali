# pyali pipeline: questions and answers

Answers are from the source at commit `89212e0` and the logs of the 443screen2 raw run (3,358
fields). Function names are given so each answer can be checked. See
[pipeline_overview.md](pipeline_overview.md) for the pipeline in order and a glossary.

## 1. The 50 px opening and the 40 px Gaussian

Code: `preprocess.large_scale_background(reference_raw, radius=50, sigma=40)`.

- **What an opening does to pixel values.** Two passes with a disk of radius 50 px (101 px across):
  1. Erosion: each pixel becomes the minimum value inside the disk centred on it.
  2. Dilation: each pixel becomes the maximum of those minima inside the disk.
- **Effect.** A bright feature survives only if the whole disk fits inside it. Anything narrower
  than about 101 px (every cell) is flattened to the level of its surroundings. What remains is
  the slowly varying illumination.
- **It is not zeroing and it is not about rapid changes.** The opening output is the background
  estimate. It is subtracted from the mean image: `corrected = mean − background`. Cells are what
  is left.
- **The Gaussian.** Yes, it is a sliding average, but weighted by a bell curve and not a flat
  box. The kernel is 161 px wide (cut at 2σ), with weights falling off from the centre. It is
  applied to the background estimate only, to remove the disk-shaped steps the opening leaves. It
  does not smooth the cells.

## 2. The signal mask

Code: `segmentation.hysteresis_mask(reference_corrected, smooth_sigma=2, high_sigma=6, low_sigma=3, min_area=15)`.

- **Why smooth again.** The 40 px Gaussian smoothed the background estimate, not the image. The
  corrected image still has full pixel noise. A small Gaussian (σ = 2 px, 9 × 9 kernel) reduces it
  before thresholding.
- **Why measure background again.** The opening is a minimum-based estimate, so empty areas of
  the corrected image sit slightly above zero, not at zero (median 5.3 counts in the run). The
  thresholds also need the noise level, which the opening does not give.
- **What the histogram is for.** Most pixels are empty background, so the tallest bin of a
  256-bin histogram of pixel values is the background level.
- **Noise.** Take only the pixels at or below that level (cells add brightness, so they cannot
  be there). Noise σ = 1.4826 × the median of |value − background level| over those pixels. It is
  in intensity units (median 2.0 counts).
- **Seed.** A pixel at least 6 noise units above background (median threshold 17.1 counts). These
  are pixels that are certainly cell.
- **Grow.** Not a window. Mark every pixel at least 3 noise units above background (median 11.2
  counts), group touching pixels (8-connected) into blobs, and keep a blob only if it contains at
  least one seed. A blob extends as far as contiguous pixels stay above 3σ. Blobs under 15 px are
  removed.
- **Result in the run.** Median 194,000 px, 30% of the frame.

## 3. The soma mask

Code: `segmentation.soma_watershed_mask(reference_raw, tophat_radius=3, background_radius=50, bg_sigma=20, percentile=95, close_radius=2, h=0.03)`.

The values and numbers in this section are those of the 443screen2 raw run (`percentile=95`,
the top 5%). **The default is now `ws_percentile=90`, the top 10%**, for runs made after cycle
F1; `--set ws_percentile=95` reproduces the raw run.

- **Soma scale.** The top-hat element is a 7 px octagon. The regions that result are soma cores,
  median about 26 px in area (about 5–6 px across).
- **Top-hat is not a percentile ranking.** It is `image − opening(image, 7 px octagon)`: what
  remains after removing everything wider than 7 px. It measures how much a pixel stands out from
  its immediate surroundings (local contrast), not absolute brightness.
- **The 95th percentile** is taken on that local-contrast image, so the mask is the 5% of pixels
  that stand out most locally (32,000 px per frame), not the 5% brightest pixels.
- **Watershed.** Markers are the local peaks of the contrast image that rise at least 0.03 (on a
  0–1 scale) above their surroundings. Each marker floods outward at equal speed, and the lines
  where two floods meet are removed from the mask. The cut falls midway between two neighbouring
  peaks. It does not follow the intensity valley, and noise thresholds play no part here; they
  enter through the AND with the signal mask.
- **Is 5% too strict?** It is a real limitation.
  - The mask only has to put one small region on each cell so its spikes are detected. The
    cell's shape comes later from its spikes, so the mask does not need to cover the soma.
  - But a cell with no pixel in the top 5% gets no region and is never detected. Dim cells have
    lower local contrast, so they are the ones at risk.
  - In the run the soma mask is the limiting mask: 194,000 px pass the signal threshold but only
    29,100 px end up in regions. That does not show cells are missed (the signal mask also covers
    neurites and halos), and the run cannot tell how many are.
  - Tested in cycle F1 on six fields of plate 3 well C3 (`scripts/experiments/f1/`). The top 10%
    gave 48–69% more cells. Cells with at least five spikes of 5σ or more rose by 13–28% on
    sharp fields and 7–9% on soft ones, where most added cells are noise, so a per-cell quality
    filter is needed downstream. The top 15% added fewer active cells per added cell and made
    the trace solve poorly conditioned on soft fields. The default was changed to the top 10%.

## 4. Region and bounding box

- **Region.** One connected blob of the final mask (signal mask AND soma mask). It is a candidate
  soma core and the unit in which spikes are detected.
- **Bounding box.** The smallest upright rectangle containing a region. It sizes the patch of
  movie read for that region (at least 27 × 27 px) and is used to reject artefacts (box over 1%
  of the frame).

## 5. The second opening (15 px)

Code: `preprocess.background_samples(raw, bkg_ranges, disk_radius=15)`.

- **Different job, different input.** The 50 px opening acts once on one still image, to flatten
  illumination for segmentation. The 15 px opening acts on the mean frame of each of the 5
  stimulus-off windows, to estimate the background that changes over time (bleaching, drift) and
  is subtracted from the movie.
- **Size.** The element is a 29 px octagon, against soma cores of 5–7 px and footprints of 13 px,
  so single somata are excluded from the background.
- **Where it is too close.** A clump of touching cells wider than 29 px is partly treated as
  background, so part of its baseline is subtracted. This changes the baseline level of those
  traces, not their spikes: the background varies only between 5 time points, and spikes are
  detected on fast deviations.

## 6. How the moving median knows the spike frames

Yes, it runs after detection. In `extract.region_spikes`:
1. Spikes are detected on the region's one-dimensional trace (32-frame median).
2. The detected frame numbers are passed to `filtered_frames`, which computes the per-pixel
   8-frame moving median only at those frames, reading 4 frames before and 3 after each.

Footprints use the same call at each cluster's spike frames. Only fallback regions filter their
whole patch.

## 7. The 31 ms minimum interval

Code: `extract.dedup_close_peaks(region_AP, min_interval=25)`, inherited from Mini ALI V2.2.

- **What it does.** Within any 25 frames (31 ms) in one region, only the largest peak is kept.
  The spike table therefore cannot exceed about 32 spikes per second per region.
- **Yes, this drops real spikes.** The assumption is false for bursts.
- **Measured on one field** (plate 4, A2, burst 41; 1,471 regions), with the pipeline's own
  detection code:

  | | peaks | share of detected |
  |---|---|---|
  | detected above threshold | 60,008 | 100% |
  | kept | 50,065 | 83.4% |
  | dropped, 1–4 frames from a kept peak (probably the same spike) | 4,366 | 7.3% |
  | dropped, 5–24 frames (6–30 ms) from a kept peak | 5,577 | 9.3% |

  Of the 5,577, 5,423 are at least half the height of the peak that replaced them. Not all are
  real spikes (the threshold is about 3.2σ), but most are plausible separate spikes.
- **What is and is not affected.**
  - Affected: `spikes.parquet`, `n_spikes`, and any firing rate or burst measure taken from them.
    One region can hold two cells, so one cell's spike can also suppress the other's.
  - Not affected: the traces. They are unmixed at every frame, so every spike is still in
    `/traces/raw` and can be re-detected there without this rule.
  - Footprints and clusters use fewer frames but are otherwise unchanged.

## 8. Spike localization

Code: `extract.com_via_svd`, `svd_denoise_frames`, `region_grow_brightest`, `_weighted_com`.

- **Which frame.** One frame per spike: the frame where the region's detection signal peaks.
  Thirty spikes give thirty frames.
- **Input values.** The high-passed patch at those frames (moving median − pixel), so a pixel is
  positive where it dipped during the spike. The patch is the whole rectangle (at least
  27 × 27 px), not yet cropped to the region.
- **What the rank-10 SVD does.** The frames are arranged as a matrix, pixels × spikes. The SVD
  rewrites it as a sum of spatial patterns ordered by how much of the data they explain. Keeping
  the top 10 rebuilds each spike frame from the 10 patterns most shared across that region's
  spikes.
  - Signal: what repeats from spike to spike, because a cell's spike image looks the same each time.
  - Noise: pixel noise, which differs on every frame and is spread over the discarded patterns.
  - A region with 10 or fewer spikes is not denoised at all (the code keeps every pattern).
- **Grow.** Not a 5 × 5 box. After masking to the region's pixels, start at the brightest pixel.
  Repeatedly add the brightest pixel among the neighbours (up, down, left, right) of pixels
  already added, staying within 6 px of the start, up to 25 pixels.
- **Weights.** Yes: each picked pixel's weight is its denoised value at that spike's frame,
  squared (negatives count as zero). Position = Σ weight × coordinate / Σ weight.
- **Sub-pixel.** Yes, the centroid falls between pixels, for example row 130.4, column 121.2. It
  is stored that way in `spikes.parquet`. A spike is discarded if its rounded position falls
  outside the region.

## 9. The 3% removed by the merge

Code: `assign.merge_close_spikes_keep_max(spikes, dist=8)`.

It is double detection, not coincidence. One action potential can cross threshold in two
neighbouring regions. When two spikes have the identical frame number and positions within 8 px,
they are treated as one event and the one with the larger amplitude is kept. In the run this
removed 3,170,859 of 99,721,821 localized spikes (3.2%).

## 10. Clustering

Code: `assign.ali_clustering(positions, factor=4, threshold=0.15)`.

- **It is purely spatial.** Time and pixel intensity are not used. The only input is the
  (row, column) position of every surviving spike in the field.
- **Bin.** Count spikes on a grid 4 times finer than the pixels (0.25 px bins).
- **Smooth.** Blur that count image with a Gaussian of σ = 2 bins (0.5 px). The result is a
  spike-density map: high where many spikes landed close together.
- **Threshold.** 0.15, in units of smoothed spike count per bin. One spike alone peaks at 0.042,
  so it takes about four spikes in the same spot to exceed it.
- **Density peak.** A local maximum of that map: the centre of one cell's cloud of spike positions.
- **Watershed.** Spatial, on the density map. Each peak floods outward and the meeting lines
  divide two adjacent clouds. Every above-threshold bin gets the label of its peak, and each spike
  takes the label of the bin it sits in. It decides which spikes belong to which cell, not which
  pixels belong to a spike.

## 11. Is a spike half a pixel away thrown out?

No. Half a pixel is not a membership radius.

- **Forming a cell** needs about four spikes within roughly half a pixel, so that the density
  exceeds the threshold somewhere.
- **Belonging to a cell.** A spike belongs if the density where it landed is above threshold. A
  cluster covers the whole contiguous above-threshold area. That area reaches beyond the spikes
  that form it: about 0.7 px for a tight group of 10 spikes, and 1 px for 30 or more, which is as
  far as the smoothing kernel reaches (calculated from the kernel and threshold).
- **What is left unassigned.** A stray spike that lands further out, where the density is below
  threshold, or exactly on a dividing line. It keeps its row in `spikes.parquet` with
  `cell_row = −1` and is not counted in `n_spikes`. In the run 11.8% of merged spikes were
  unassigned.
- **Why not assign it by region.** A region can hold two cells and a cell can span two regions,
  so the region does not say which cell fired. Position does. Detection is deliberately
  permissive (about 3.2σ), so many stray spikes are noise crossings.
- **Cost.** A real spike that localizes poorly is not counted for its cell. The trace is unaffected.

## 12. The least-squares solve

Code: `traces.pinv_traces`.

- **The model.** Each movie frame is treated as a sum of every cell's footprint times that cell's
  value in that frame. Least squares finds the values that make the summed footprints match the
  frame as closely as possible, for all cells at once. Solving jointly is what separates cells
  whose footprints overlap.
- **FᵀF and the pseudoinverse give the same answer.** `pinv(F) × frame` and
  `(FᵀF)⁻¹ Fᵀ × frame` are the same solution. F is 640,000 pixels × 1,200 cells; FᵀF is
  1,200 × 1,200 (the overlaps between footprints), which is far smaller and faster.
- **Safeguard.** The code applies the same cut-off as the pseudoinverse and falls back to it if
  FᵀF is badly conditioned. All 3,358 fields used FᵀF, with no direction dropped. Tests check it
  against the dense pseudoinverse to rounding error.
- **No effect on which cells are found.** Cells are fixed by clustering before this step. The
  solve only computes their traces.
