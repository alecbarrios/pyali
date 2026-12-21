#!/usr/bin/env python3
"""Add the raw-file paths and the pyali raw-run outputs to the 443screen2 inventory.

    python scripts/inventory_outputs.py \\
        --inventory s3://<bucket>/AB/pyali/443screen2/analysis_outputs/inventory/inventory_443screen2.csv \\
        --out-root  s3://<bucket>/AB/pyali/443screen2/analysis_outputs \\
        --out /tmp/inv/inventory_443screen2.csv

The inventory (``build_inventory.py``) lists the raw folders only. This script keeps every
existing column and row as it is and appends, per row:

* ``raw_s3_dir, raw_frames_bin, raw_dropped_frames_txt, raw_output_data_mat`` -- the raw folder
  and its files as ``s3://`` paths (a file column is blank where the object does not exist);
* ``fov, fov_index, fov_id`` -- the identity written in the outputs, from each well's
  ``_runs/<run_id>/fov_index.csv`` (``fov`` is the burst number; ``fov_index`` counts every row
  of the well, excluded ones too);
* ``pyali_status`` (``done`` / ``not run (excluded)`` / ``MISSING`` / ``INCOMPLETE``),
  ``out_s3_dir`` and one column per output file (``out_cells_parquet`` ...), for
  ``<out-root>/plate_<N>/raw/Well_<well>/<fov_name>/``;
* ``pyali_git, profile, ws_percentile, n_frames_analyzed, n_cells`` from ``fov_metadata.json``;
* ``focus_well_median, suspect_defocus`` from ``_runs/focus_report.csv``, which also fills the
  inventory's own ``focus`` column;
* ``features_status`` (``done`` / ``left out`` / ``not run``), ``features_s3_dir`` and one column per feature
  file (``features_parquet`` ...), for the per-cell features of ``scripts/featurize_plate.py`` in
  ``<out-root>/plate_<N>/raw/TraceAnalysis/Well_<well>/``. These files hold a whole well, so a
  well's rows share the same paths; a row is ``done`` when its well is complete and the well's
  ``analysis_metadata.json`` lists the field, and ``left out`` (its other feature columns blank)
  when that file names the field in ``fields_left_out``. ``features_git`` is the commit that made them and
  ``features_profile`` the settings profile (``package`` = the MATLAB package's settings).
  A second feature run kept next to the first, in ``TraceAnalysis_<name>/``, gets the same set
  of columns under the prefix ``features_<name>_`` (e.g. ``features_443screen2_v1_parquet``).

Everything is read from S3 listings and the run's own records (``aws s3 ls`` / ``aws s3 cp``),
so each path written is one that exists. Columns this script owns are recomputed, so it can be
re-run on its own output. It writes ``--out`` and uploads nothing: check the printed summary,
then copy the file to S3 yourself. Exit status 1 when a check fails.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyali import output_layout
from pyali.output_layout import (EXTRACTION_METADATA, FEATURE_COMPLETE_MARKER, FEATURE_METADATA, FOV_INDEX,
                                 PACKAGE_PROFILE, PlateOutputs)
from pyali.output_layout import INVENTORY_FEATURES_DONE as FEATURES_DONE
from pyali.output_layout import INVENTORY_FEATURES_INCOMPLETE as FEATURES_INCOMPLETE
from pyali.output_layout import INVENTORY_FEATURES_LEFT_OUT as FEATURES_LEFT_OUT
from pyali.output_layout import INVENTORY_FEATURES_NOT_RUN as FEATURES_NOT_RUN

RAW_FILES = (("raw_frames_bin", "frames1.bin"), ("raw_dropped_frames_txt", "frames1_dropped_frames.txt"),
             ("raw_output_data_mat", "output_data.mat"))
OUT_FILES = (("out_cells_parquet", "cells.parquet"), ("out_cells_csv", "cells.csv"),
             ("out_spikes_parquet", "spikes.parquet"), ("out_signals_h5", "signals.h5"),
             ("out_fov_metadata_json", "fov_metadata.json"))
META_COLS = ("pyali_git", "profile", "ws_percentile", "n_frames_analyzed", "n_cells")
FEATURE_FILES = (("parquet", "features.parquet"), ("cells_analysis_parquet", "cells_analysis.parquet"),
                 ("spike_events_parquet", "spike_events.parquet"), ("spike_waveforms_h5", "spike_waveforms.h5"),
                 ("pause_cell_epochs_parquet", "pause_cell_epochs.parquet"),
                 ("pause_events_parquet", "pause_events.parquet"), ("processed_signals_h5", "processed_signals.h5"),
                 ("stimulus_epochs_parquet", "stimulus_epochs.parquet"), ("metadata_json", "analysis_metadata.json"))
FEATURE_DIR = output_layout.feature_folder(PACKAGE_PROFILE)
BASE_COLS = (["raw_s3_dir"] + [c for c, _ in RAW_FILES] + ["fov", "fov_index", "fov_id", "pyali_status", "out_s3_dir"]
             + [c for c, _ in OUT_FILES] + list(META_COLS) + ["focus_well_median", "suspect_defocus"])


def feature_prefix(folder):
    """Column prefix of a feature folder: ``features`` for ``TraceAnalysis``, ``features_<name>``
    for ``TraceAnalysis_<name>``."""
    return output_layout.inventory_feature_column_prefix(output_layout.feature_profile(folder))


def feature_cols(folder=FEATURE_DIR):
    p = feature_prefix(folder)
    return [f"{p}_status", f"{p}_s3_dir"] + [f"{p}_{c}" for c, _ in FEATURE_FILES] + [f"{p}_git", f"{p}_profile"]


def feature_folders(outs, out_key):
    """Feature folders present in the listing: the package profile's folder first (always listed,
    so its columns exist even before any feature run), then the other profiles' folders."""
    found = {output_layout.feature_folder(o.profile) for o in parsed_outputs(outs, out_key).values()
             if o.kind == "feature_file" and o.variant == VARIANT}
    return [FEATURE_DIR] + sorted(found - {FEATURE_DIR})


def parsed_outputs(outs, out_key):
    """``{key: ParsedOutput}`` for the keys of ``outs`` that are in the output layout."""
    parsed = {k: output_layout.parse_output_key(k[len(out_key):]) for k in outs if k.startswith(out_key)}
    return {k: o for k, o in parsed.items() if o is not None}


FEATURE_COLS = feature_cols()
NEW_COLS = BASE_COLS + FEATURE_COLS
VARIANT = "raw"


def sh(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}\n{r.stderr}")
    return r.stdout


def s3_listing(prefix):
    """``{key: bytes}`` for every object under an ``s3://bucket/prefix/`` (keys without the bucket)."""
    out = {}
    for line in sh(["aws", "s3", "ls", "--recursive", prefix.rstrip("/") + "/"]).splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            out[parts[3]] = int(parts[2])
    return out


def add_columns(inv, raw, outs, fov_index, meta, focus, bucket, mount_prefix, out_key, feature_meta=None):
    """The inventory with ``NEW_COLS`` appended (and ``focus`` filled). All inputs are plain
    data, so this is testable without S3. Rows of a well that share a folder name are matched to
    ``fov_index`` by ``include`` and then by their order within the well.

    ``inv``: the inventory, every column a string. ``raw`` / ``outs``: ``{key: bytes}`` listings.
    ``fov_index``: the wells' ``fov_index.csv`` rows with a ``run_id`` column. ``meta``:
    ``{(plate, well, fov_name): fov_metadata dict}``. ``focus``: the plates' ``focus_report.csv``
    rows with a ``plate`` column. ``out_key``: key prefix of the outputs root, ending in ``/``.
    ``feature_meta``: ``{(folder, plate, well): analysis_metadata dict}`` of the wells that have
    features, ``folder`` being ``TraceAnalysis`` or ``TraceAnalysis_<name>``."""
    bk = f"s3://{bucket}/"
    orig_cols = [c for c in inv.columns if c not in BASE_COLS and not c.startswith("features_")]
    m = inv[orig_cols].copy()
    if not m.src_dir.str.startswith(mount_prefix).all():
        raise SystemExit(f"every src_dir must start with {mount_prefix}")
    key = m.src_dir.str.replace(mount_prefix, "", regex=False)
    m["raw_s3_dir"] = bk + key + "/"
    for col, f in RAW_FILES:
        m[col] = [bk + k + "/" + f if (k + "/" + f) in raw else "" for k in key]

    keys = ["run_id", "fov_name", "include"]
    fi = fov_index[keys + ["fov", "fov_index", "fov_id"]].copy()
    fi = fi.assign(_i=fi.fov_index.astype(int)).sort_values(["run_id", "_i"]).drop(columns=["_i"]).reset_index(drop=True)
    fi["_n"] = fi.groupby(keys).cumcount()
    m["_n"] = m.groupby(keys).cumcount()
    n = len(m)
    m = m.merge(fi, on=keys + ["_n"], how="left", validate="1:1").fillna("").drop(columns=["_n"])
    assert len(m) == n

    rows = []
    for r in m.itertuples():
        md = meta.get((r.plate, r.well, r.fov_name)) if r.include == "True" else None
        d = {c: "" for c in ["out_s3_dir"] + [c for c, _ in OUT_FILES] + list(META_COLS)}
        if md is None:
            d["pyali_status"] = "not run (excluded)" if r.include != "True" else "MISSING"
        else:
            od = PlateOutputs(out_key, r.plate, VARIANT).field_directory(r.well, r.fov_name) + "/"
            complete = all(outs.get(od + f, 0) > 0 for _, f in OUT_FILES)
            d["pyali_status"] = "done" if complete else "INCOMPLETE"
            d["out_s3_dir"] = bk + od
            for col, f in OUT_FILES:
                d[col] = bk + od + f if (od + f) in outs else ""
            d["pyali_git"], d["profile"] = md["pyali_git"], md["profile"]
            d["ws_percentile"] = "%g" % md["params"]["ws_percentile"]
            d["n_frames_analyzed"], d["n_cells"] = str(md["n_frames_analyzed"]), str(md["n_cells"])
        rows.append(d)
    for c in rows[0]:
        m[c] = [d[c] for d in rows]

    fr = focus.rename(columns={"focus": "_focus", "well_median": "focus_well_median"})
    fr = fr[["plate", "well", "fov_name", "_focus", "focus_well_median", "suspect_defocus"]]
    m = m.merge(fr, on=["plate", "well", "fov_name"], how="left", validate="m:1").fillna("")
    assert len(m) == n
    for c in ("_focus", "focus_well_median", "suspect_defocus"):
        m.loc[m.include != "True", c] = ""
    m["focus"] = m["_focus"]

    feature_meta = feature_meta or {}
    folders = feature_folders(outs, out_key)
    for folder in folders:
        p = feature_prefix(folder)
        profile = output_layout.feature_profile(folder)
        cols = feature_cols(folder)
        frows = []
        for r in m.itertuples():
            d = {c: "" for c in cols}
            d[f"{p}_status"] = FEATURES_NOT_RUN
            fm = feature_meta.get((folder, r.plate, r.well))
            wd = PlateOutputs(out_key, r.plate, VARIANT).features(profile).well_directory(r.well) + "/"
            well_complete = fm is not None and r.include == "True" and outs.get(wd + FEATURE_COMPLETE_MARKER, 0) > 0
            if well_complete and r.fov_name in {f["fov_name"] for f in fm.get("fields_left_out", [])}:
                d[f"{p}_status"] = FEATURES_LEFT_OUT
            elif well_complete and r.fov_name in {f["fov_name"] for f in fm.get("fields", [])}:
                d[f"{p}_status"] = (FEATURES_DONE if all(outs.get(wd + f, 0) > 0 for _, f in FEATURE_FILES)
                                    else FEATURES_INCOMPLETE)
                d[f"{p}_s3_dir"] = bk + wd
                for c, f in FEATURE_FILES:
                    d[f"{p}_{c}"] = bk + wd + f if (wd + f) in outs else ""
                d[f"{p}_git"] = fm.get("pyali_features_git", "")
                d[f"{p}_profile"] = fm.get("profile", PACKAGE_PROFILE)
            frows.append(d)
        for c in cols:
            m[c] = [d[c] for d in frows]
    return m[orig_cols + BASE_COLS + [c for folder in folders for c in feature_cols(folder)]]


def check(inv, master, raw, outs, meta, bucket, mount_prefix, out_key, feature_meta=None):
    """Print the summary; return the number of failed checks."""
    bk = f"s3://{bucket}/"
    bad = 0

    def line(text, ok=True):
        nonlocal bad
        bad += not ok
        print(("  " if ok else "  FAILED: ") + text)

    orig = [c for c in inv.columns if c not in BASE_COLS and not c.startswith("features_")]
    changed = {c: int((master[c].values != inv[c].values).sum()) for c in orig}
    changed = {c: n for c, n in changed.items() if n}
    line(f"rows {len(master)}, columns {len(master.columns)}; existing columns changed: {changed or 'none'}",
         len(master) == len(inv) and set(changed) <= {"focus"})
    st = master.pyali_status.value_counts().to_dict()
    line(f"pyali_status: {st}", not ({"MISSING", "INCOMPLETE"} & set(st)))
    inc = master.include == "True"
    line(f"included rows done: {int((inc & (master.pyali_status == 'done')).sum())} of {int(inc.sum())}; "
         f"excluded rows with outputs: {int((~inc & (master.out_s3_dir != '')).sum())}",
         bool(((master.pyali_status == "done") == inc).all()))
    known = {bk + k for k in raw} | {bk + k for k in outs}
    folders = feature_folders(outs, out_key)
    fcols = [f"{feature_prefix(fd)}_{c}" for fd in folders for c, _ in FEATURE_FILES]
    cols = [c for c, _ in RAW_FILES] + [c for c, _ in OUT_FILES] + fcols
    vals = [v for c in cols for v in master[c] if v]
    missing = sum(v not in known for v in vals)
    line(f"file paths written: {len(vals)}; not on S3: {missing}", missing == 0)
    parsed = parsed_outputs(outs, out_key)
    well_objs = {bk + k for k, o in parsed.items() if o.kind == "extraction_file" and o.variant == VARIANT}
    listed = set(master[[c for c, _ in OUT_FILES]].values.ravel())
    line(f"extraction objects of variant {VARIANT}: {len(well_objs)}; in the inventory: {len(well_objs & listed)}",
         well_objs <= listed)
    frames = {bk + k for k in raw if k.endswith("/frames1.bin")}
    line(f"frames1.bin objects in the listed day folders: {len(frames)}; in the inventory: "
         f"{len(frames & set(master.raw_frames_bin))}", frames <= set(master.raw_frames_bin))
    sizes = [str(raw.get(u[len(bk):], -1)) for u in master.raw_frames_bin]
    n_ok = sum(a == b for a, b in zip(sizes, master.bin_bytes))
    line(f"bin_bytes equals the S3 size: {n_ok} of {len(master)}", n_ok == len(master))
    done = master[master.pyali_status == "done"]
    n_ok = 0
    for r in done.itertuples():
        md = meta[(r.plate, r.well, r.fov_name)]
        ident = md["identity"]
        n_ok += (os.path.basename(md["fov_dir"].rstrip("/")) == r.fov_name
                 and md["fov_dir"].endswith(r.src_dir[len(mount_prefix):].split("/", 1)[1])
                 and (str(ident["plate"]), ident["well"], str(ident["fov"]), str(ident["fov_index"]), ident["batch"])
                 == (r.plate, r.well, r.fov, r.fov_index, r.batch))
    line(f"metadata source folder and identity match the row: {n_ok} of {len(done)}", n_ok == len(done))
    line(f"commit: {done.pyali_git.str[:7].value_counts().to_dict()}; ws_percentile: "
         f"{done.ws_percentile.value_counts().to_dict()}; frames analysed: {done.n_frames_analyzed.value_counts().to_dict()}")
    line(f"fov equals burst: {int((done.fov == done.burst).sum())} of {len(done)}; fov_id unique: "
         f"{done.fov_id.nunique() == len(done)}", bool((done.fov == done.burst).all()) and done.fov_id.nunique() == len(done))
    line(f"focus filled: {int((master.focus != '').sum())}; suspect_defocus: {master.suspect_defocus.value_counts().to_dict()}")
    for folder in folders:
        p = feature_prefix(folder)
        fst = master[f"{p}_status"].value_counts().to_dict()
        prof = sorted(set(master[f"{p}_profile"]) - {""})
        line(f"{folder}: status {fst}; profile {prof}; commit {sorted({g[:7] for g in master[f'{p}_git'] if g})}",
             FEATURES_INCOMPLETE not in fst)
    for (folder, plate, well), fm in sorted((feature_meta or {}).items()):
        p = feature_prefix(folder)
        rows = master[(master.plate == plate) & (master.well == well)]
        fdone = rows[rows[f"{p}_status"] == FEATURES_DONE]
        n_left_out = int((rows[f"{p}_status"] == FEATURES_LEFT_OUT).sum())
        n_cells = int(fdone.n_cells.astype(int).sum()) if len(fdone) else 0
        ok = (len(fdone) + n_left_out == int((rows.pyali_status == "done").sum())
              and len(fdone) == int(fm.get("n_fovs", -1)) and n_left_out == len(fm.get("fields_left_out", []))
              and n_cells == int(fm.get("n_cells", -1)))
        line(f"{folder} plate {plate} well {well}: {len(fdone)} fields, {n_left_out} left out, {n_cells} cells "
             f"(metadata: {fm.get('n_fovs')} fields, {len(fm.get('fields_left_out', []))} left out, "
             f"{fm.get('n_cells')} cells)", ok)
    feat_objs = {bk + k for k, o in parsed.items() if o.kind == "feature_file" and o.variant == VARIANT
                 and o.file != FEATURE_COMPLETE_MARKER}
    flisted = set(master[fcols].values.ravel())
    line(f"feature objects of variant {VARIANT}: {len(feat_objs)}; in the inventory: "
         f"{len(feat_objs & flisted)}", feat_objs <= flisted)
    outside = sorted(k for k in outs if k not in parsed)
    line(f"objects outside the output layout (pyali.output_layout): {len(outside)} {outside[:5]}", not outside)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True, help="the inventory CSV (local path or s3:// URI)")
    ap.add_argument("--out-root", required=True, help="s3:// URI of the analysis_outputs root")
    ap.add_argument("--out", required=True, help="local path of the CSV to write")
    ap.add_argument("--mount-prefix", default="/home/jovyan/spatial-technology-platform/",
                    help="the local mount prefix that src_dir values start with; it stands for s3://<bucket>/")
    ap.add_argument("--work", default=None, help="folder for downloaded records (default: a temporary one)")
    a = ap.parse_args(argv)
    import pandas as pd

    if not a.out_root.startswith("s3://"):
        ap.error("--out-root must be an s3:// URI")
    bucket, _, out_key = a.out_root[5:].rstrip("/").partition("/")
    out_key += "/"
    work = a.work or tempfile.mkdtemp(prefix="inventory_outputs_")
    os.makedirs(work, exist_ok=True)
    inv_path = a.inventory
    if inv_path.startswith("s3://"):
        inv_path = os.path.join(work, "inventory_in.csv")
        sh(["aws", "s3", "cp", a.inventory, inv_path, "--only-show-errors"])
    inv = pd.read_csv(inv_path, dtype=str, keep_default_na=False)

    key = inv.src_dir.str.replace(a.mount_prefix, "", regex=False)
    day_prefixes = sorted({"/".join(k.split("/")[:2]) for k in key})
    raw = {}
    for p in day_prefixes:
        raw.update(s3_listing(f"s3://{bucket}/{p}"))
    plates = sorted(p for p in inv.plate.unique() if p not in ("", "0"))
    outs, fi, fr, meta, feature_meta = {}, [], [], {}, {}
    for p in plates:
        published = PlateOutputs(a.out_root, p, VARIANT)
        mirror = PlateOutputs(work, p, VARIANT)
        outs.update(s3_listing(published.directory()))
        any_value = PlateOutputs("", p, VARIANT)
        records = [any_value.extraction_file("*", "*", EXTRACTION_METADATA), any_value.focus_report(),
                   any_value.well_run_record("*", FOV_INDEX)]
        includes = [output_layout.relative_key(any_value.directory(), r) for r in records]
        includes.append(output_layout.feature_folder(PACKAGE_PROFILE) + "*/" + output_layout.relative_key(
            any_value.features(PACKAGE_PROFILE).directory(),
            any_value.features(PACKAGE_PROFILE).well_file("*", FEATURE_METADATA)))
        sh(["aws", "s3", "cp", published.directory() + "/", mirror.directory(), "--recursive", "--only-show-errors",
            "--exclude", "*"] + [x for pattern in includes for x in ("--include", pattern)])
        fr.append(pd.read_csv(mirror.focus_report(), dtype=str, keep_default_na=False).assign(plate=p))
        for f in sorted(glob.glob(os.path.join(mirror.directory(), "**", "*"), recursive=True)):
            o = output_layout.parse_output_key(output_layout.relative_key(work, f)) if os.path.isfile(f) else None
            if o is None:
                continue
            if o.kind == "feature_file" and o.file == FEATURE_METADATA:
                with open(f) as fh:
                    feature_meta[(output_layout.feature_folder(o.profile), p, o.well)] = json.load(fh)
            elif o.kind == "well_run_record" and o.file == FOV_INDEX:
                fi.append(pd.read_csv(f, dtype=str, keep_default_na=False).assign(run_id=o.run_id))
            elif o.kind == "extraction_file" and o.file == EXTRACTION_METADATA:
                with open(f) as fh:
                    meta[(p, o.well, o.field)] = json.load(fh)
    print(f"[inventory] {len(inv)} rows, plates {plates}; {len(raw)} raw objects, {len(outs)} output objects, "
          f"{len(meta)} metadata files, {len(feature_meta)} wells with features")

    master = add_columns(inv, raw, outs, pd.concat(fi), meta, pd.concat(fr), bucket, a.mount_prefix, out_key,
                         feature_meta)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    master.to_csv(a.out, index=False, lineterminator="\n")
    back = pd.read_csv(a.out, dtype=str, keep_default_na=False)
    bad = check(inv, back, raw, outs, meta, bucket, a.mount_prefix, out_key, feature_meta)
    print(f"[inventory] wrote {a.out}" + (f"; {bad} check(s) FAILED" if bad else "; all checks passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
