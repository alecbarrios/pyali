#!/usr/bin/env python3
"""Inventory the voltage videos of an acquisition date: one CSV row per ``frames1.bin``.

Expected layout (one date folder per acquisition day)::

    <date>/<timestamp>_<plate>_<well>_<condition>_<DIVn>_<batch>_<fovID>/frames1.bin
    <date>/<plate>_<well>_positions.fig            optional, one per plate/well

    20261205/144301_P02_A3_443_DIV36_443screen2-2__burst1/frames1.bin
    20261205/135547_P02_A3_443_DIV36_443screen2-2_test/frames1.bin
    20261205/P02_A3_positions.fig

``fovID`` is ``test`` or ``burstN``. Each date folder gets one ``inventory.csv``, written into
the date folder itself::

    python inventory/make_inventory.py /path/to/AB/20261203 /path/to/AB/20261205

Columns: ``date, folder, timestamp, plate, well, condition, days_in_vitro, batch, fov_id,
burst, frames1_bin, size_bytes, positions_fig, nominal_x, nominal_y, include, note``.
``frames1_bin`` is the absolute path. ``nominal_x`` / ``nominal_y`` are the planned stage
coordinates of a burst, read from the well's ``.fig`` (see ``fig_positions.py``); they are blank
for ``test`` videos and for wells without a ``.fig``. ``include`` is ``True`` unless a correction
excludes the video from analysis. ``note`` is blank unless something is off (see the README).

``corrections.csv`` (next to this script) holds what the folder names get wrong: one line per
value to replace, ``date, folder, column, value, reason``. It is applied on every run.
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_positions import read_fig_positions                              # noqa: E402

MOVIE = "frames1.bin"
INVENTORY = "inventory.csv"
CORRECTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrections.csv")
COLUMNS = ["date", "folder", "timestamp", "plate", "well", "condition", "days_in_vitro", "batch",
           "fov_id", "burst", "frames1_bin", "size_bytes", "positions_fig", "nominal_x",
           "nominal_y", "include", "note"]
CORRECTABLE = ["plate", "well", "condition", "days_in_vitro", "batch", "fov_id", "burst", "include"]

FOLDER_NAME = re.compile(r"^(?P<timestamp>\d{6})_(?P<plate>P\d+)_(?P<well>[A-H]\d+)"
                         r"_(?P<condition>.+)_DIV(?P<days_in_vitro>\d+)_(?P<batch>[^_]+)"
                         r"_+(?P<fov_id>test|burst\d+)$")
FIG_NAME = re.compile(r"^(?P<plate>P\d+)_(?P<well>[A-H]\d+)_.*\.fig$")


def parse_folder_name(folder):
    """Split a video folder name into its fields.

    ``144301_P02_A3_443_DIV36_443screen2-2__burst1`` gives timestamp ``144301``, plate ``P02``,
    well ``A3``, condition ``443``, days_in_vitro ``36``, batch ``443screen2-2``, fov_id
    ``burst1`` and burst ``1`` (blank for ``test``). A name that does not follow the convention
    keeps whatever can still be read (leading timestamp, trailing fov id) and gets a ``note``.
    """
    row = dict.fromkeys(["timestamp", "plate", "well", "condition", "days_in_vitro", "batch",
                         "fov_id", "burst", "note"], "")
    m = FOLDER_NAME.match(folder)
    if m:
        row.update(m.groupdict())
        row["days_in_vitro"] = int(row["days_in_vitro"])
    else:
        row["note"] = "folder name does not follow the convention"
        t = re.match(r"\d{6}", folder)
        f = re.search(r"(test|burst\d+)$", folder)
        row["timestamp"] = t.group(0) if t else ""
        row["fov_id"] = f.group(1) if f else ""
    if row["fov_id"].startswith("burst"):
        row["burst"] = int(row["fov_id"][5:])
    return row


def find_videos(date_dir):
    """Folders directly inside ``date_dir`` that hold a ``frames1.bin``, sorted by name."""
    return sorted(e.name for e in os.scandir(date_dir)
                  if e.is_dir() and os.path.isfile(os.path.join(e.path, MOVIE)))


def find_position_figs(date_dir):
    """``{(plate, well): path}`` for every ``<plate>_<well>_*.fig`` directly inside ``date_dir``."""
    figs = {}
    for name in sorted(os.listdir(date_dir)):
        m = FIG_NAME.match(name)
        if m:
            figs[(m.group("plate"), m.group("well"))] = os.path.join(date_dir, name)
    return figs


def add_note(row, text):
    row["note"] = f"{row['note']}; {text}" if row["note"] else text


def read_corrections(path=CORRECTIONS):
    """Rows of ``corrections.csv`` (``date, folder, column, value, reason``); ``[]`` if absent."""
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        corrections = list(csv.DictReader(f))
    for c in corrections:
        if c["column"] not in CORRECTABLE:
            raise ValueError(f"{path}: column {c['column']!r} cannot be corrected; use one of {CORRECTABLE}")
    return corrections


def apply_corrections(rows, corrections):
    """Replace the corrected values in ``rows`` and say so in each row's ``note``.

    ``include = False`` takes a video out of the analysis; the reason becomes its note.
    A correction for a folder that is not in ``rows`` (same date) is reported, not ignored.
    """
    by_folder = {(r["date"], r["folder"]): r for r in rows}
    dates = {r["date"] for r in rows}
    changed = {}
    for c in corrections:
        row = by_folder.get((c["date"], c["folder"]))
        if row is None:
            if c["date"] in dates:
                print(f"  WARNING correction for a folder that is not there: {c['date']}/{c['folder']}")
            continue
        column, value = c["column"], c["value"].strip()
        if column == "include":
            row["include"] = value.lower() not in ("false", "no", "0")
            add_note(row, ("included: " if row["include"] else "excluded: ") + c["reason"])
            continue
        row[column] = int(value) if column in ("days_in_vitro", "burst") and value else value
        changed.setdefault((c["date"], c["folder"], c["reason"]), []).append(column)
    for (date, folder, reason), columns in changed.items():
        add_note(by_folder[(date, folder)], f"{', '.join(columns)} corrected: {reason}")


def build_inventory(date_dir, corrections=None):
    """Inventory rows (dicts keyed by ``COLUMNS``) for one date folder, in acquisition order.

    ``corrections`` defaults to the rows of ``corrections.csv``; pass ``[]`` for none.
    """
    date_dir = os.path.abspath(date_dir)
    date = os.path.basename(date_dir)

    rows = []
    for folder in find_videos(date_dir):
        path = os.path.join(date_dir, folder, MOVIE)
        row = dict(date=date, folder=folder, frames1_bin=path, size_bytes=os.path.getsize(path),
                   positions_fig="", nominal_x="", nominal_y="", include=True)
        row.update(parse_folder_name(folder))
        rows.append(row)
    apply_corrections(rows, read_corrections() if corrections is None else corrections)

    sizes = [r["size_bytes"] for r in rows]
    usual_size = max(set(sizes), key=sizes.count) if sizes else 0
    for r in rows:                                   # an aborted or empty acquisition
        if r["size_bytes"] != usual_size:
            add_note(r, f"frames1.bin size differs from the usual {usual_size} bytes")

    for (plate, well), fig in find_position_figs(date_dir).items():
        well_rows = [r for r in rows if (r["plate"], r["well"]) == (plate, well)]
        try:
            positions = read_fig_positions(fig)
        except Exception as e:                       # an unreadable figure must not stop the inventory
            print(f"  WARNING {os.path.basename(fig)}: positions not read ({e})")
            positions = []
        for r in well_rows:
            r["positions_fig"] = fig
            if r["burst"] == "":
                continue
            if 1 <= r["burst"] <= len(positions):
                r["nominal_x"], r["nominal_y"] = positions[r["burst"] - 1]
            else:
                add_note(r, f"no position for this burst in the .fig ({len(positions)} positions)")

    seen = {}
    for r in rows:                                   # the same plate/well/burst acquired twice
        if r["burst"] != "" and r["plate"]:
            key = (r["plate"], r["well"], r["burst"])
            if key in seen:
                add_note(r, f"same plate/well/burst as {seen[key]}")
            seen.setdefault(key, r["folder"])
    return rows


def write_inventory(rows, out_csv):
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def inventory_date(date_dir, corrections=None):
    """Build ``<date_dir>/inventory.csv`` and print a one-line-per-well summary. Returns the rows."""
    rows = build_inventory(date_dir, corrections)
    out_csv = os.path.join(os.path.abspath(date_dir), INVENTORY)
    write_inventory(rows, out_csv)
    print(f"{out_csv}: {len(rows)} videos")
    wells = {}
    for r in rows:
        wells.setdefault((r["plate"], r["well"], r["condition"]), []).append(r)
    for (plate, well, condition), rs in sorted(wells.items()):
        n_burst = sum(r["burst"] != "" for r in rs)
        n_pos = sum(r["nominal_x"] != "" for r in rs)
        print(f"  {plate or '?':<4} {well or '?':<3} {condition:<10} burst={n_burst:<3} "
              f"test={len(rs) - n_burst:<2} with_position={n_pos:<3} "
              f"excluded={sum(not r['include'] for r in rs)}")
    for r in rows:
        if r["note"]:
            print(f"  NOTE {r['folder']}: {r['note']}")
    return rows


def main(argv=None):
    date_dirs = sys.argv[1:] if argv is None else argv
    if not date_dirs or date_dirs[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if date_dirs else 2
    for date_dir in date_dirs:
        inventory_date(date_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
