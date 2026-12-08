#!/usr/bin/env python3
"""Extract every video of the chosen acquisition dates, driven by one config file.

    python scripts/run_dates.py configs/443screen2-2.json --plan          # show the plan, touch nothing
    python scripts/run_dates.py configs/443screen2-2.json                 # run the dates in the config
    python scripts/run_dates.py configs/443screen2-2.json 20261205        # run only these dates

Each date folder must hold the ``inventory.csv`` written by ``inventory/make_inventory.py``. This
script turns those rows into the run inventory that ``scripts/run_plate.py`` reads and then runs
the plates one after another: ``run_plate.py`` runs one ``run_corpus.py`` per well, which runs
one ``run_pyali.py`` per video, uploads its outputs and checks them. A video lands at
``<out_root>/plate_<N>/<variant>/Well_<well>/<folder>/``. Re-running resumes: videos whose
outputs are already there are skipped.

Which videos run: rows with ``include = True`` whose kind (``burst`` / ``test``) is listed in the
config's ``fov_types`` and whose ``batch`` is the config's ``experiment_id``. Everything else is
listed in the plan with its reason.

Identity: ``experiment_id`` is the inventory's ``batch`` (``443screen2-2``), the cell-line label
that pyali calls ``batch`` is the inventory's ``condition`` (``443``, ``443-30k``, ``WT``), and
``fov`` is the burst number. A test video has no burst number, so the tests of a well are
numbered from ``test_fov_start`` (901, 902, ...) in time order.

Settings: ``params`` in the config lists every ``pyali.params.Params`` field. A scalar that
differs from the profile is passed to ``run_pyali.py`` as ``--set NAME=VALUE``; the frame ranges
and ``patch_size`` cannot be passed that way and must equal the profile (edit the profile to
change them). A misspelled or missing name is an error, so the config cannot drift from the code.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import run_plate                                                          # noqa: E402
import run_pyali                                                          # noqa: E402

DATE_INVENTORY = "inventory.csv"
RUN_COLUMNS = ["run_id", "fov_name", "day", "plate", "plate_token", "well", "batch", "burst",
               "src_dir", "bin_bytes", "include", "exclude_reason"]
MANAGED_PARAMS = {"region_workers"}          # set per video from the config's `threads`
REQUIRED = ["experiment_id", "date_root", "dates", "fov_types", "test_fov_start", "src_root",
            "out_root", "variant", "scratch", "profile", "workers", "threads", "max_fov_rss_gb",
            "min_avail_gb", "focus_abs", "focus_rel", "run_pyali_args", "params"]


def load_config(path):
    with open(path) as f:
        config = json.load(f)
    missing = [k for k in REQUIRED if k not in config]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return config


def read_date_inventory(config, date):
    """Rows of ``<date>/inventory.csv``; ``date`` is a folder name under ``date_root`` or a path."""
    date_dir = date if os.path.isabs(date) else os.path.join(config["date_root"], date)
    path = os.path.join(date_dir, DATE_INVENTORY)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found; run: python inventory/make_inventory.py {date_dir}")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_rows(config, dates):
    """The run inventory (``RUN_COLUMNS``) for ``dates``: one row per video, included or not."""
    rows = []
    n_tests = {}
    for date in dates:
        for r in read_date_inventory(config, date):
            kind = "burst" if r["burst"] else "test"
            plate = int(re.sub(r"\D", "", r["plate"]) or 0)
            if kind == "burst":
                fov = int(r["burst"])
            else:                                    # tests of a well: 901, 902, ... in time order
                n_tests[(plate, r["well"])] = n_tests.get((plate, r["well"]), 0) + 1
                fov = config["test_fov_start"] + n_tests[(plate, r["well"])] - 1
            if r["include"].strip().lower() != "true":
                reason = r["note"] or "excluded in the date inventory"
            elif not plate or not r["well"]:
                reason = "no plate or well in the date inventory"
            elif r["batch"] != config["experiment_id"]:
                reason = f"batch {r['batch']!r} is not {config['experiment_id']!r}"
            elif kind not in config["fov_types"]:
                reason = f"{kind} videos are not selected (fov_types)"
            else:
                reason = ""
            rows.append(dict(run_id=f"P{plate}_{r['well']}", fov_name=r["folder"], day=r["date"],
                             plate=plate, plate_token=r["plate"], well=r["well"],
                             batch=r["condition"], burst=fov,
                             src_dir=os.path.dirname(r["frames1_bin"]), bin_bytes=r["size_bytes"],
                             include=reason == "", exclude_reason=reason))
    seen = {}
    for r in rows:
        if r["include"]:
            key = (r["plate"], r["well"], r["burst"])
            if key in seen:
                raise ValueError(f"plate {key[0]} well {key[1]} fov {key[2]} is included twice: {seen[key]} "
                                 f"and {r['fov_name']}; exclude one in inventory/corrections.csv")
            seen[key] = r["fov_name"]
    return rows


def param_overrides(config):
    """``["name=value", ...]`` for the config ``params`` that differ from the profile."""
    import dataclasses
    profile = run_pyali._PROFILES[config["profile"]]()
    fields = {f.name for f in dataclasses.fields(profile)} - MANAGED_PARAMS
    given = set(config["params"])
    if given != fields:
        raise ValueError(f"config params do not match pyali.params.Params: unknown {sorted(given - fields)}, "
                         f"missing {sorted(fields - given)}")
    overrides = []
    for name, value in config["params"].items():
        current = getattr(profile, name)
        if isinstance(current, (list, tuple)):
            if json.loads(json.dumps(current)) != value:
                raise ValueError(f"params.{name} differs from profile {config['profile']} and cannot be passed "
                                 f"with --set; change the profile in pyali/params.py")
        elif value != current:
            overrides.append(f"{name}={'none' if value is None else str(value).lower() if isinstance(value, bool) else value}")
    run_pyali.apply_overrides(profile, overrides)        # raises on a value of the wrong type
    return overrides


def plate_command(config, plate, inventory_csv, overrides, verify_only=False):
    """The ``run_plate.py`` arguments for one plate."""
    args = ["--inventory", inventory_csv, "--plate", str(plate), "--variant", config["variant"],
            "--out-root", config["out_root"], "--profile", config["profile"],
            "--experiment-id", config["experiment_id"],
            "--workers", str(config["workers"]), "--threads", str(config["threads"]),
            "--scratch", config["scratch"], "--max-fov-rss-gb", str(config["max_fov_rss_gb"]),
            "--min-avail-gb", str(config["min_avail_gb"]),
            "--focus-abs", str(config["focus_abs"]), "--focus-rel", str(config["focus_rel"])]
    if config["src_root"]:
        args += ["--src-root", config["src_root"]]
    if verify_only:
        args.append("--verify-only")
    extra = [x for o in overrides for x in ("--set", o)] + list(config["run_pyali_args"])
    return args + (["--"] + extra if extra else [])


def print_plan(config, rows, overrides):
    print(f"experiment {config['experiment_id']}, profile {config['profile']}, "
          f"overrides {overrides or 'none (config params equal the profile)'}")
    print(f"outputs -> {config['out_root']}/plate_<N>/{config['variant']}/Well_<well>/<folder>/")
    wells = {}
    for r in rows:
        wells.setdefault((r["day"], r["plate"], r["well"]), []).append(r)
    for (day, plate, well), rs in sorted(wells.items()):
        inc = [r for r in rs if r["include"]]
        n_test = sum(r["burst"] >= config["test_fov_start"] for r in inc)
        print(f"  {day} plate {plate} well {well or '?':<3} run: {len(inc) - n_test} burst + {n_test} test"
              f"   not run: {len(rs) - len(inc)}")
    for r in rows:
        if not r["include"]:
            print(f"  NOT RUN {r['day']}/{r['fov_name']}: {r['exclude_reason']}")
    print(f"total: {sum(r['include'] for r in rows)} videos to run, {sum(not r['include'] for r in rows)} not run")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="JSON config, e.g. configs/443screen2-2.json")
    ap.add_argument("dates", nargs="*", help="date folders to run (default: the config's `dates`)")
    ap.add_argument("--plan", action="store_true", help="print what would run; write and run nothing")
    ap.add_argument("--verify-only", action="store_true", help="skip running; check each plate is complete")
    a = ap.parse_args(argv)

    config = load_config(a.config)
    rows = run_rows(config, a.dates or config["dates"])
    overrides = param_overrides(config)
    plates = sorted({r["plate"] for r in rows if r["include"]})
    inventory_csv = os.path.join(config["scratch"], f"run_inventory_{config['experiment_id']}.csv")
    print_plan(config, rows, overrides)
    for plate in plates:
        print(f"plate {plate}: run_plate.py {' '.join(plate_command(config, plate, inventory_csv, overrides, a.verify_only))}")
    if a.plan:
        return 0

    if config["src_root"] and not os.path.isdir(config["src_root"]):
        print(f"src_root {config['src_root']} is not there (for the Mountpoint mount: sudo mkdir -p /mnt/s3ab && "
              f"sudo mount-s3 --read-only --allow-other spatial-technology-platform /mnt/s3ab)")
        return 2
    if not shutil.which("aws"):
        print("the aws command is needed to upload and check the outputs")
        return 2
    os.makedirs(config["scratch"], exist_ok=True)
    with open(inventory_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for plate in plates:                              # one plate at a time; stop at the first incomplete one
        rc = run_plate.main(plate_command(config, plate, inventory_csv, overrides, a.verify_only))
        if rc != 0:
            print(f"plate {plate} is not complete (exit {rc}); run the same command again to resume")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
