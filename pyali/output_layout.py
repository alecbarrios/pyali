"""Builds and parses every path under an experiment's ``analysis_outputs`` root.

Callers pass values (root, plate, variant, well, field, profile) and never join path fragments
themselves. :func:`parse_output_key` is the inverse of the builders: a key it does not recognise
is not part of the layout.

Layout::

    inventory/<inventory file>
    inventory/_backup/<inventory stem>_<utc stamp>.csv
    plate_<plate>/<variant>/Well_<well>/<field>/<extraction file>
    plate_<plate>/<variant>/_runs/<plate record>
    plate_<plate>/<variant>/_runs/<run id>/<well run record>
    plate_<plate>/<variant>/_runs/<run id>/logs/<name>.log
    plate_<plate>/<variant>/<feature folder>/Well_<well>/<feature file>
    plate_<plate>/<variant>/<feature folder>/_runs/<feature record>
    reports/features_<profile>.md
    reports/features_<profile>.csv
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

VARIANTS = ("raw", "denoised-cellmincer")

EXTRACTION_FILES = ("cells.parquet", "cells.csv", "spikes.parquet", "signals.h5", "fov_metadata.json")
EXTRACTION_METADATA = "fov_metadata.json"

PLATE_SUMMARY = "plate_summary.json"
FOCUS_REPORT = "focus_report.csv"
WELL_RUN_RECORDS = ("manifest.jsonl", "fov_index.csv")
FOV_INDEX = "fov_index.csv"

FEATURE_COMPLETE_MARKER = "analysis_complete.txt"
FEATURE_METADATA = "analysis_metadata.json"
FEATURE_WELL_FILES = ("features.parquet", "cells_analysis.parquet", "spike_events.parquet", "spike_waveforms.h5",
                      "pause_cell_epochs.parquet", "pause_events.parquet", "processed_signals.h5",
                      "stimulus_epochs.parquet", FEATURE_METADATA, FEATURE_COMPLETE_MARKER)

FEATURE_FOLDER_STEM = "TraceAnalysis"
PACKAGE_PROFILE = "package"

INVENTORY_DIRECTORY = "inventory"
INVENTORY_BACKUP_DIRECTORY = "_backup"
RUNS_DIRECTORY = "_runs"
REPORTS_DIRECTORY = "reports"
LOGS_DIRECTORY = "logs"

INVENTORY_FEATURES_DONE = "done"
INVENTORY_FEATURES_LEFT_OUT = "left out"
INVENTORY_FEATURES_NOT_RUN = "not run"
INVENTORY_FEATURES_INCOMPLETE = "INCOMPLETE"

_PLATE = r"plate_(?P<plate>\d+)"
_VARIANT = r"(?P<variant>" + "|".join(re.escape(v) for v in VARIANTS) + ")"
_WELL = r"Well_(?P<well>[A-Z]\d+)"
_PROFILE = r"[A-Za-z0-9][A-Za-z0-9.-]*(?:_[A-Za-z0-9.-]+)*"
_FEATURE_FOLDER = r"(?P<feature_folder>" + FEATURE_FOLDER_STEM + r"(?:_" + _PROFILE + r")?)"
_WELLS_SUFFIX = r"(?:_(?P<wells>[A-Z]\d+(?:-[A-Z]\d+)*))?"
_COMMIT = r"(?P<commit>[0-9a-f]{12})"


def _alternatives(names: Sequence[str]) -> str:
    return "(?P<file>" + "|".join(re.escape(n) for n in names) + ")"


_PLATE_VARIANT = _PLATE + "/" + _VARIANT + "/"
_FEATURE_RUNS = _PLATE_VARIANT + _FEATURE_FOLDER + "/" + RUNS_DIRECTORY + "/"
_GRAMMAR = (
    ("inventory", INVENTORY_DIRECTORY + r"/(?P<file>inventory_[^/]+\.csv)"),
    ("inventory_backup", INVENTORY_DIRECTORY + "/" + INVENTORY_BACKUP_DIRECTORY
     + r"/(?P<file>inventory_[^/]+_(?P<stamp>\d{8}T\d{6}Z)\.csv)"),
    ("extraction_file", _PLATE_VARIANT + _WELL + r"/(?P<field>[^/]+)/" + _alternatives(EXTRACTION_FILES)),
    ("plate_record", _PLATE_VARIANT + RUNS_DIRECTORY + "/"
     + r"(?P<file>" + re.escape(PLATE_SUMMARY) + "|" + re.escape(FOCUS_REPORT) + r"|inventory_plate_\d+\.csv)"),
    ("well_run_record", _PLATE_VARIANT + RUNS_DIRECTORY + r"/(?P<run_id>[^/]+)/" + _alternatives(WELL_RUN_RECORDS)),
    ("well_run_log", _PLATE_VARIANT + RUNS_DIRECTORY + r"/(?P<run_id>[^/]+)/" + LOGS_DIRECTORY
     + r"/(?P<file>[^/]+\.log)"),
    ("feature_file", _PLATE_VARIANT + _FEATURE_FOLDER + "/" + _WELL + "/" + _alternatives(FEATURE_WELL_FILES)),
    ("feature_run_record", _FEATURE_RUNS + r"(?P<file>featurize_run_plate_\d+" + _WELLS_SUFFIX + r"\.json)"),
    ("feature_fields_record", _FEATURE_RUNS + r"(?P<file>featurize_fields_plate_\d+" + _WELLS_SUFFIX + r"\.csv)"),
    ("feature_log", _FEATURE_RUNS + r"(?P<file>featurize_plate_\d+" + _WELLS_SUFFIX + r"\.log)"),
    ("feature_acceptance_record", _FEATURE_RUNS + r"(?P<file>acceptance_plate_\d+_(?P<well>[A-Z]\d+)_" + _COMMIT + r"\.json)"),
    ("features_report", REPORTS_DIRECTORY + r"/(?P<file>features_(?P<profile>" + _PROFILE + r")\.md)"),
    ("features_report_wells", REPORTS_DIRECTORY + r"/(?P<file>features_(?P<profile>" + _PROFILE + r")\.csv)"),
)
_COMPILED = tuple((kind, re.compile(pattern + r"\Z")) for kind, pattern in _GRAMMAR)
OUTPUT_KINDS = tuple(kind for kind, _ in _GRAMMAR)


def feature_folder(profile: str) -> str:
    """Folder of a feature run: the stem alone for the package profile, else ``<stem>_<profile>``."""
    return FEATURE_FOLDER_STEM if profile == PACKAGE_PROFILE else f"{FEATURE_FOLDER_STEM}_{profile}"


def feature_profile(folder: str) -> str:
    """Inverse of :func:`feature_folder`."""
    if folder == FEATURE_FOLDER_STEM:
        return PACKAGE_PROFILE
    if not folder.startswith(FEATURE_FOLDER_STEM + "_"):
        raise ValueError(f"{folder!r} is not a feature folder")
    return folder[len(FEATURE_FOLDER_STEM) + 1:]


def inventory_feature_column_prefix(profile: str) -> str:
    """Prefix of the master inventory's columns for a feature run of ``profile``."""
    return "features" if profile == PACKAGE_PROFILE else f"features_{profile}"


def join(root: str, *parts: str) -> str:
    """``root`` and ``parts`` joined with ``/``; works for ``s3://`` URIs and local directories."""
    return "/".join([root.rstrip("/")] + [p.strip("/") for p in parts if p])


def split_s3_uri(uri: str) -> Tuple[str, str]:
    """``s3://bucket/key`` -> ``(bucket, key)``."""
    if not uri.startswith("s3://"):
        raise ValueError(f"{uri!r} is not an s3:// URI")
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def is_s3_uri(path: str) -> bool:
    return path.startswith("s3://")


def through_mount(path: str, bucket_mount: str) -> str:
    """``s3://bucket/key`` -> ``<bucket_mount>/key``; a local path is returned unchanged."""
    if not is_s3_uri(path):
        return path
    return posixpath.join(bucket_mount, split_s3_uri(path)[1])


def inventory_file(experiment_id: str, dates: Sequence[str] = ()) -> str:
    """File name of an experiment's master inventory."""
    return "_".join(["inventory", experiment_id, *dates]) + ".csv"


def inventory_path(root: str, file_name: str) -> str:
    return join(root, INVENTORY_DIRECTORY, file_name)


def inventory_backup_path(root: str, file_name: str, utc_stamp: str) -> str:
    """Path of the copy of an inventory taken at ``utc_stamp`` (``YYYYMMDDTHHMMSSZ``)."""
    stem = file_name[:-len(".csv")]
    return join(root, INVENTORY_DIRECTORY, INVENTORY_BACKUP_DIRECTORY, f"{stem}_{utc_stamp}.csv")


def features_report_path(root: str, profile: str) -> str:
    """Path of the report of an experiment's feature runs of ``profile``."""
    return join(root, REPORTS_DIRECTORY, f"features_{profile}.md")


def features_report_wells_path(root: str, profile: str) -> str:
    """Path of the per-well table of the report of ``profile``."""
    return join(root, REPORTS_DIRECTORY, f"features_{profile}.csv")


def _wells_tag(plate: Union[int, str], wells: Sequence[str]) -> str:
    return f"plate_{plate}" + (f"_{'-'.join(sorted(wells))}" if wells else "")


@dataclass(frozen=True)
class PlateOutputs:
    """The outputs of one plate and variant.

    Attributes:
        root: the ``analysis_outputs`` root, an ``s3://`` URI or a local directory.
        plate: plate number.
        variant: one of :data:`VARIANTS`.
    """
    root: str
    plate: Union[int, str]
    variant: str

    def directory(self) -> str:
        return join(self.root, f"plate_{self.plate}", self.variant)

    def well_directory(self, well: str) -> str:
        return join(self.directory(), f"Well_{well}")

    def field_directory(self, well: str, field: str) -> str:
        return join(self.well_directory(well), field)

    def extraction_file(self, well: str, field: str, file_name: str) -> str:
        return join(self.field_directory(well, field), file_name)

    def runs_directory(self) -> str:
        return join(self.directory(), RUNS_DIRECTORY)

    def plate_summary(self) -> str:
        return join(self.runs_directory(), PLATE_SUMMARY)

    def focus_report(self) -> str:
        return join(self.runs_directory(), FOCUS_REPORT)

    def plate_inventory(self) -> str:
        return join(self.runs_directory(), f"inventory_plate_{self.plate}.csv")

    def well_run_directory(self, run_id: str) -> str:
        return join(self.runs_directory(), run_id)

    def well_run_record(self, run_id: str, file_name: str) -> str:
        return join(self.well_run_directory(run_id), file_name)

    def well_run_log(self, run_id: str, log_name: str) -> str:
        return join(self.well_run_directory(run_id), LOGS_DIRECTORY, log_name)

    def features(self, profile: str) -> "FeatureOutputs":
        return FeatureOutputs(self, profile)


@dataclass(frozen=True)
class FeatureOutputs:
    """The per-cell feature outputs of one plate, variant and settings profile.

    Attributes:
        plate_outputs: the plate and variant the features belong to.
        profile: name of the feature settings profile; it names the folder.
    """
    plate_outputs: PlateOutputs
    profile: str

    def directory(self) -> str:
        return join(self.plate_outputs.directory(), feature_folder(self.profile))

    def well_directory(self, well: str) -> str:
        return join(self.directory(), f"Well_{well}")

    def well_file(self, well: str, file_name: str) -> str:
        return join(self.well_directory(well), file_name)

    def records_directory(self) -> str:
        return join(self.directory(), RUNS_DIRECTORY)

    def run_record(self, wells: Sequence[str] = ()) -> str:
        """Record of a run; ``wells`` is given only when the run was limited to those wells."""
        return join(self.records_directory(), f"featurize_run_{_wells_tag(self.plate_outputs.plate, wells)}.json")

    def fields_record(self, wells: Sequence[str] = ()) -> str:
        return join(self.records_directory(), f"featurize_fields_{_wells_tag(self.plate_outputs.plate, wells)}.csv")

    def log(self, wells: Sequence[str] = ()) -> str:
        return join(self.records_directory(), f"featurize_{_wells_tag(self.plate_outputs.plate, wells)}.log")

    def acceptance_record(self, well: str, commit: str) -> str:
        """Record of the comparison of ``well``, recomputed at ``commit``, with the published well."""
        return join(self.records_directory(),
                    f"acceptance_plate_{self.plate_outputs.plate}_{well}_{commit[:12]}.json")


@dataclass(frozen=True)
class ParsedOutput:
    """What a key under the root is.

    Attributes:
        kind: one of :data:`OUTPUT_KINDS`.
        file: the last path component.
        plate, variant, well, field, run_id: the coordinates the kind has; ``None`` otherwise.
        profile: the feature settings profile, for the feature kinds.
        wells: the wells a feature record is limited to; empty for a whole plate.
        commit: the first 12 characters of the commit, for an acceptance record.
        stamp: the UTC stamp of an inventory backup.
    """
    kind: str
    file: str
    plate: Optional[str] = None
    variant: Optional[str] = None
    well: Optional[str] = None
    field: Optional[str] = None
    run_id: Optional[str] = None
    profile: Optional[str] = None
    wells: Tuple[str, ...] = ()
    commit: Optional[str] = None
    stamp: Optional[str] = None


def parse_output_key(key: str) -> Optional[ParsedOutput]:
    """The meaning of ``key`` (a path relative to the root), or ``None`` when it is not in the layout."""
    for kind, pattern in _COMPILED:
        m = pattern.match(key)
        if m is None:
            continue
        g = m.groupdict()
        folder = g.pop("feature_folder", None)
        wells = g.pop("wells", None)
        profile = g.pop("profile", None)
        return ParsedOutput(kind=kind, profile=feature_profile(folder) if folder else profile,
                            wells=tuple(wells.split("-")) if wells else (), **g)
    return None


def relative_key(root: str, path: str) -> str:
    """``path`` relative to ``root``; both are ``s3://`` URIs or both local."""
    prefix = root.rstrip("/") + "/"
    if not path.startswith(prefix):
        raise ValueError(f"{path!r} is not under {root!r}")
    return path[len(prefix):]
