#!/usr/bin/env python3
"""Extract and featurize every video of the chosen acquisition dates, driven by one config file.

    python scripts/run_dates.py configs/443screen2-2.json --plan            # show the plan, touch nothing
    python scripts/run_dates.py configs/443screen2-2.json                   # run the dates in the config
    python scripts/run_dates.py configs/443screen2-2.json 20261205          # run only these dates
    python scripts/run_dates.py configs/443screen2-2.json --stage extract   # one stage only

Each date folder must hold the ``inventory.csv`` written by ``inventory/make_inventory.py``.

Stage ``extract``: the date inventories become the run inventory that ``scripts/run_plate.py``
reads, and the plates run one after another. ``run_plate.py`` runs one ``run_corpus.py`` per well,
which runs one ``run_pyali.py`` per video, uploads its outputs and checks them. A video lands at
``<out_root>/plate_<N>/<variant>/Well_<well>/<folder>/``.

Stage ``features`` (starts only when every plate is complete): ``scripts/inventory_outputs.py``
writes the master inventory of the outputs, ``scripts/featurize_plate.py`` computes the per-cell
features of each plate into ``<out_root>/plate_<N>/<variant>/<features.folder>/Well_<well>/``, and
the master inventory is written again with the feature files and uploaded to
``<out_root>/inventory/``.

Re-running resumes both stages: videos and wells that are already done are skipped.

Which videos run: rows with ``include = True`` whose kind (``burst`` / ``test``) is listed in the
config's ``fov_types`` and whose ``batch`` is the config's ``experiment_id``. Everything else is
listed in the plan with its reason.

Identity: ``experiment_id`` is the inventory's ``batch`` (``443screen2-2``), the cell-line label
that pyali calls ``batch`` is the inventory's ``condition`` (``443``, ``443-30k``, ``WT``), and
``fov`` is the burst number. A test video has no burst number, so the tests of a well are
numbered from ``test_fov_start`` (901, 902, ...) in time order.

Settings: ``params`` lists every ``pyali.params.Params`` field and ``features.settings`` every
``pyali.features.config.FeatureConfig`` field. A scalar that differs from the profile is passed
on as ``--set NAME=VALUE``; the frame ranges and ``patch_size`` cannot be passed that way and must
equal the profile. A misspelled or missing name is an error, so the config cannot drift from the
code.

Memory: the run is refused unless ``workers x max_fov_rss_gb + min_avail_gb`` fits in the
machine's RAM. While it runs, a video is not started below ``min_avail_gb`` of free RAM, a video
above ``max_fov_rss_gb`` is killed, and below ``kill_below_avail_gb`` of free RAM the most recently
started video is killed (``run_corpus.py``). A killed video runs again on resume.

Mount: with ``mount`` set, the bucket is mounted read-only with Mountpoint when it is not
already (``sudo mount-s3``); the movies and, for the features, the outputs are read through it.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import run_plate                                                          # noqa: E402
import run_pyali                                                          # noqa: E402

DATE_INVENTORY = "inventory.csv"
RUN_COLUMNS = ["run_id", "fov_name", "day", "plate", "plate_token", "well", "batch", "burst",
               "src_dir", "bin_bytes", "include", "exclude_reason", "focus"]
MANAGED_PARAMS = {"region_workers"}          # set per video from the config's `threads`
REQUIRED = ["experiment_id", "date_root", "s3_date_root", "dates", "fov_types", "test_fov_start",
            "mount", "src_root", "out_root", "variant", "scratch", "profile", "workers", "threads",
            "max_fov_rss_gb", "min_avail_gb", "kill_below_avail_gb", "focus_abs", "focus_rel",
            "run_pyali_args", "params", "features"]
REQUIRED_FEATURES = ["profile", "folder", "jobs", "baseline", "stimulus_channel",
                     "illumination_channel", "trigger_channel", "settings"]


def load_config(path):
    with open(path) as f:
        config = json.load(f)
    missing = [k for k in REQUIRED if k not in config]
    missing += [f"features.{k}" for k in REQUIRED_FEATURES if k not in config.get("features", {})]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return config


# --------------------------------------------------------------------------- #
# date inventories -> run inventory
# --------------------------------------------------------------------------- #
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
                             include=reason == "", exclude_reason=reason, focus=""))
    seen = {}
    for r in rows:
        if r["include"]:
            key = (r["plate"], r["well"], r["burst"])
            if key in seen:
                raise ValueError(f"plate {key[0]} well {key[1]} fov {key[2]} is included twice: {seen[key]} "
                                 f"and {r['fov_name']}; exclude one in inventory/corrections.csv")
            seen[key] = r["fov_name"]
    return rows


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
def _as_arg(value):
    return "none" if value is None else str(value).lower() if isinstance(value, bool) else str(value)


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
            overrides.append(f"{name}={_as_arg(value)}")
    run_pyali.apply_overrides(profile, overrides)        # raises on a value of the wrong type
    return overrides


def feature_overrides(config):
    """``["name=value", ...]`` for the ``features.settings`` that differ from the features profile."""
    from pyali.features.config import get_config
    feat = config["features"]
    current = get_config(feat["profile"]).as_dict()
    current.pop("profile")
    given = set(feat["settings"])
    if given != set(current):
        raise ValueError(f"features.settings do not match pyali.features.config.FeatureConfig: unknown "
                         f"{sorted(given - set(current))}, missing {sorted(set(current) - given)}")
    overrides = [f"{name}={_as_arg(value)}" for name, value in feat["settings"].items() if value != current[name]]
    get_config(feat["profile"], dict(o.split("=", 1) for o in overrides))      # raises on a bad value
    return overrides


# --------------------------------------------------------------------------- #
# machine: memory budget and the mount
# --------------------------------------------------------------------------- #
def total_ram_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1e6
    return float("inf")


def memory_budget(config, total_gb=None):
    """``(needed_gb, total_gb, ok)``: every video at its kill limit plus the free-RAM reserve."""
    total_gb = total_ram_gb() if total_gb is None else total_gb
    needed = config["workers"] * config["max_fov_rss_gb"] + config["min_avail_gb"]
    return needed, total_gb, needed <= total_gb and config["max_fov_rss_gb"] > 0


def ensure_mount(config, run=subprocess.run):
    """Mount ``mount.bucket`` read-only at ``mount.path`` unless it is mounted. True when it is."""
    mount = config["mount"]
    if not mount or os.path.ismount(mount["path"]):
        return True
    run(["sudo", "-n", "mkdir", "-p", mount["path"]])
    run(["sudo", "-n", "mount-s3", "--read-only", "--allow-other", mount["bucket"], mount["path"]])
    return os.path.ismount(mount["path"])


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def plate_command(config, plate, inventory_csv, overrides, verify_only=False):
    """The ``run_plate.py`` arguments for one plate."""
    args = ["--inventory", inventory_csv, "--plate", str(plate), "--variant", config["variant"],
            "--out-root", config["out_root"], "--profile", config["profile"],
            "--experiment-id", config["experiment_id"],
            "--workers", str(config["workers"]), "--threads", str(config["threads"]),
            "--scratch", config["scratch"], "--max-fov-rss-gb", str(config["max_fov_rss_gb"]),
            "--min-avail-gb", str(config["min_avail_gb"]),
            "--kill-below-avail-gb", str(config["kill_below_avail_gb"]),
            "--focus-abs", str(config["focus_abs"]), "--focus-rel", str(config["focus_rel"])]
    if config["src_root"]:
        args += ["--src-root", config["src_root"]]
    if verify_only:
        args.append("--verify-only")
    extra = [x for o in overrides for x in ("--set", o)] + list(config["run_pyali_args"])
    return args + (["--"] + extra if extra else [])


def master_inventory_path(config, dates):
    name = f"inventory_{config['experiment_id']}_{'_'.join(os.path.basename(d.rstrip('/')) for d in dates)}.csv"
    return os.path.join(config["scratch"], name)


def inventory_outputs_command(config, inventory_csv, master_csv):
    """``inventory_outputs.py``: the run inventory plus the output (and feature) files on S3."""
    bucket, _, key = config["s3_date_root"][5:].rstrip("/").partition("/")
    date_root = config["date_root"].rstrip("/")
    if not config["s3_date_root"].startswith("s3://") or not date_root.endswith("/" + key):
        raise ValueError(f"date_root {date_root} does not end with the key of s3_date_root ({key})")
    return [os.path.join(_HERE, "inventory_outputs.py"), "--inventory", inventory_csv,
            "--out-root", config["out_root"], "--out", master_csv,
            "--mount-prefix", date_root[:-len(key)]]


def featurize_command(config, plate, master_csv, overrides):
    """``featurize_plate.py`` for one plate."""
    feat = config["features"]
    cmd = [os.path.join(_HERE, "featurize_plate.py"), "--inventory", master_csv, "--plate", str(plate),
           "--out", f"{config['out_root'].rstrip('/')}/plate_{plate}/{config['variant']}/{feat['folder']}",
           "--work", os.path.join(config["scratch"], "features", f"plate_{plate}"),
           "--jobs", str(feat["jobs"]), "--baseline", feat["baseline"], "--profile", feat["profile"],
           "--stimulus-channel", feat["stimulus_channel"], "--trigger-channel", feat["trigger_channel"]]
    if feat["illumination_channel"]:
        cmd += ["--illumination-channel", feat["illumination_channel"]]
    if config["mount"]:
        cmd += ["--s3-mount", config["mount"]["path"]]
    return cmd + [x for o in overrides for x in ("--set", o)]


def print_plan(config, rows, overrides, f_overrides, stages):
    feat = config["features"]
    print(f"experiment {config['experiment_id']}, stages {stages}")
    print(f"extract: profile {config['profile']}, overrides {overrides or 'none (config params equal the profile)'}")
    print(f"  outputs -> {config['out_root']}/plate_<N>/{config['variant']}/Well_<well>/<folder>/")
    needed, total, ok = memory_budget(config)
    print(f"  memory: {config['workers']} videos x {config['max_fov_rss_gb']:g} GB limit + {config['min_avail_gb']:g} GB "
          f"reserve = {needed:g} GB of {total:.0f} GB" + ("" if ok else "  -> TOO MUCH, the run would be refused"))
    cpus = os.cpu_count() or 0
    print(f"  cpus: {config['workers']} videos x {config['threads']} = {config['workers'] * config['threads']} of {cpus}"
          + ("" if config["workers"] * config["threads"] <= cpus else "  -> more than the machine has"))
    if config["mount"]:
        state = "mounted" if os.path.ismount(config["mount"]["path"]) else "not mounted; the run mounts it"
        print(f"  mount: {config['mount']['bucket']} at {config['mount']['path']} ({state})")
    print(f"features: profile {feat['profile']}, overrides {f_overrides or 'none'}, stimulus channel "
          f"{feat['stimulus_channel']!r}, illumination channel {feat['illumination_channel']!r}, trigger channel "
          f"{feat['trigger_channel']!r} -> plate_<N>/{config['variant']}/{feat['folder']}/")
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


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def run_script(cmd):
    """Run one of the stage scripts with this interpreter; returns its exit code."""
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run([sys.executable] + cmd).returncode


def upload(path, dest):
    return subprocess.run(["aws", "s3", "cp", path, dest, "--only-show-errors"]).returncode


def run_features(config, plates, inventory_csv, master_csv, f_overrides):
    """Master inventory -> features of each plate -> master inventory with the feature files."""
    if config["variant"] != "raw":
        print("the features stage reads plate_<N>/raw/ only (scripts/inventory_outputs.py)")
        return 2
    if run_script(inventory_outputs_command(config, inventory_csv, master_csv)) != 0:
        print("the extraction outputs are not complete; the features stage did not start")
        return 1
    failed = [p for p in plates if run_script(featurize_command(config, p, master_csv, f_overrides)) != 0]
    rc = run_script(inventory_outputs_command(config, inventory_csv, master_csv))
    dest = f"{config['out_root'].rstrip('/')}/inventory/{os.path.basename(master_csv)}"
    if upload(master_csv, dest) != 0:
        print(f"could not upload {master_csv} to {dest}")
        return 1
    print(f"master inventory -> {dest}")
    if failed:
        print(f"features failed on plate(s) {failed}; run the same command again to resume")
    return 1 if failed or rc != 0 else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="JSON config, e.g. configs/443screen2-2.json")
    ap.add_argument("dates", nargs="*", help="date folders to run (default: the config's `dates`)")
    ap.add_argument("--stage", choices=["all", "extract", "features"], default="all",
                    help="all (default): extract, then features once every plate is complete")
    ap.add_argument("--plan", action="store_true", help="print what would run; write and run nothing")
    ap.add_argument("--verify-only", action="store_true",
                    help="extract stage: skip running, check each plate is complete")
    a = ap.parse_args(argv)

    config = load_config(a.config)
    dates = a.dates or config["dates"]
    stages = ["extract", "features"] if a.stage == "all" else [a.stage]
    rows = run_rows(config, dates)
    overrides = param_overrides(config)
    f_overrides = feature_overrides(config)
    plates = sorted({r["plate"] for r in rows if r["include"]})
    inventory_csv = os.path.join(config["scratch"], f"run_inventory_{config['experiment_id']}.csv")
    master_csv = master_inventory_path(config, dates)
    print_plan(config, rows, overrides, f_overrides, stages)
    for plate in plates:
        if "extract" in stages:
            print(f"plate {plate}: run_plate.py {' '.join(plate_command(config, plate, inventory_csv, overrides, a.verify_only))}")
        if "features" in stages:
            print(f"plate {plate}: {' '.join(featurize_command(config, plate, master_csv, f_overrides))}")
    if a.plan:
        return 0

    needed, total, ok = memory_budget(config)
    if "extract" in stages and not ok:
        print(f"refusing to run: {config['workers']} videos x {config['max_fov_rss_gb']:g} GB + {config['min_avail_gb']:g} GB "
              f"reserve = {needed:g} GB, the machine has {total:.0f} GB. Lower workers or max_fov_rss_gb.")
        return 2
    if not ensure_mount(config):
        print(f"could not mount {config['mount']['bucket']} at {config['mount']['path']} (sudo mount-s3)")
        return 2
    if config["src_root"] and not os.path.isdir(config["src_root"]):
        print(f"src_root {config['src_root']} is not there")
        return 2
    if not shutil.which("aws"):
        print("the aws command is needed to upload and check the outputs")
        return 2
    os.makedirs(config["scratch"], exist_ok=True)
    with open(inventory_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    if "extract" in stages:
        for plate in plates:                          # one plate at a time; stop at the first incomplete one
            rc = run_plate.main(plate_command(config, plate, inventory_csv, overrides, a.verify_only))
            if rc != 0:
                print(f"plate {plate} is not complete (exit {rc}); run the same command again to resume")
                return rc
    if "features" in stages and not a.verify_only:
        return run_features(config, plates, inventory_csv, master_csv, f_overrides)
    return 0


if __name__ == "__main__":
    sys.exit(main())
