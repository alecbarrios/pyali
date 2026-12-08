# inventory

One CSV row per raw voltage video (`frames1.bin`) of an acquisition date, written as
`<date>/inventory.csv` inside the date folder.

```bash
AB=/home/jovyan/spatial-technology-platform/AB
python inventory/make_inventory.py $AB/20261203 $AB/20261205 $AB/20261206
```

Re-running replaces `inventory.csv`; nothing else in the date folder is touched. Needs only
`numpy` and `scipy` (already in `requirements.txt`).

## What it expects

```
<date>/<timestamp>_<plate>_<well>_<condition>_<DIVn>_<batch>_<fovID>/frames1.bin
<date>/<plate>_<well>_positions.fig        optional, one per plate/well
```

This is the same folder pyali analyses: `scripts/run_pyali.py` takes the folder that holds
`frames1.bin` and its sidecars (`output_data.mat`, `frames1_dropped_frames.txt`,
`frames1_ROI_mean_stdev.txt`). `fovID` is `test` or `burstN`. Folders without a `frames1.bin`
(for example `Snaps/`) are ignored.

## Columns

| column | meaning |
| --- | --- |
| `date` | name of the date folder |
| `folder` | name of the video folder |
| `timestamp` | `HHMMSS` at the start of the folder name |
| `plate`, `well` | `P02`, `A3` |
| `condition` | the token(s) between well and `DIVn`: `443`, `443-30k`, `WT` |
| `days_in_vitro` | the number in `DIVn` |
| `batch` | `443screen2-2` |
| `fov_id` | `test` or `burstN` |
| `burst` | `N` for a burst, blank for a test |
| `frames1_bin` | absolute path of the video |
| `size_bytes` | size of `frames1.bin` |
| `positions_fig` | absolute path of the well's `.fig`, blank if there is none |
| `nominal_x`, `nominal_y` | planned stage position of the burst from the `.fig`; blank for tests and for wells without a `.fig` |
| `include` | `True` unless a correction takes the video out of the analysis |
| `note` | blank unless something is off or corrected |

Rows are sorted by folder name, which is acquisition order within a date.

`note` flags: a folder name that does not follow the convention (the fields that cannot be read
stay blank), a `frames1.bin` whose size differs from the usual size of that date (an aborted or
empty acquisition), a plate/well/burst acquired a second time, and a burst with no position in
the `.fig`.

## Corrections

`corrections.csv` holds what the folder names get wrong, one line per value:

```
date,folder,column,value,reason
20261203,102442test,well,A1,folder name has no plate or well
20261203,173040_P01_C2_443-30k_DIV34_443screen2-2__burst1,include,False,aborted acquisition
```

`column` is one of `plate, well, condition, days_in_vitro, batch, fov_id, burst, include`. The
file is applied on every run, the folder on disk is not renamed, and each corrected row says what
was corrected and why in `note`. `include = False` keeps the row and marks it as not to be
analysed; `scripts/run_dates.py` skips it. A folder that has been renamed on disk needs no line
here (three test folders were renamed on 2026-12-08: P01 C3 `443-30k` to `443`, twice, and P02 B4
`443` to `WT`).

## Positions from the `.fig`

Each `<plate>_<well>_positions.fig` is the planned path through the well: one point per FOV in
acquisition order, so point `N` is `burstN`. `fig_positions.py` reads it without MATLAB. Checked
on 20261205 and 20261206: for bursts 1, 17, 38 and 56 of all 16 wells the nominal position is
within 0.2 stage units of the position recorded in that burst's `output_data.mat`.

## Files

- `make_inventory.py`: the driver (`parse_folder_name`, `find_videos`, `find_position_figs`,
  `read_corrections`, `apply_corrections`, `build_inventory`, `write_inventory`, `inventory_date`).
- `corrections.csv`: the corrections above.
- `fig_positions.py`: `read_fig_positions(fig)` gives `[(x, y), ...]` in acquisition order.
- `test_make_inventory.py`: `python -m pytest inventory/ -q`.
