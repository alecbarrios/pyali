"""The report of an experiment's feature runs of one profile, built from published records.

Every function here is pure: the master inventory, the wells' metadata, the plates' run records
and the acceptance records come in as plain data, and the report comes out as text and table
rows. The same inputs give the same report.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pyali import output_layout
from pyali.features.config import get_config
from pyali.output_layout import INVENTORY_FEATURES_DONE as FEATURES_DONE
from pyali.output_layout import INVENTORY_FEATURES_LEFT_OUT as FEATURES_LEFT_OUT
from pyali.output_layout import PACKAGE_PROFILE

QC_COUNTS = ("n_exp_fit_fail", "n_normalization_fail", "n_residual_drift_fail", "n_abnormal_snr", "n_low_step_snr",
             "n_low_spike_snr", "n_no_detected_spike", "n_mixed_trace", "n_analysis_fail")
FEATURIZED, WRITTEN_NOT_INVENTORIED, NOT_FEATURIZED = "featurized", "written, not in the inventory", "not featurized"
WELL_TABLE_COLUMNS = ("plate", "well", "state", "fields_extracted", "fields_featurized", "fields_left_out", "rows_excluded",
                      "focus_suspects", "cells", "spikes", "cells_passing_qc", "share_passing_qc",
                      "stimulus_protocols", "features_commit", "extraction_commits") + QC_COUNTS


@dataclass(frozen=True)
class WellReport:
    """What is published for one well.

    Attributes:
        plate: plate number as written in the inventory.
        well: well name.
        fields_extracted: inventory rows of the well with extraction outputs.
        fields_featurized: of those, rows the inventory lists as featurized with this profile.
        fields_left_out: of those, rows the inventory lists as left out of this profile's features.
        left_out_fields: ``(field name, frames analysed)`` of each field the well's metadata names as left out.
        frames_per_recording: frames a field of the well had to be analysed with; ``None`` when
            the well has no features or its metadata does not record the value.
        rows_excluded: inventory rows of the well that were not extracted.
        focus_suspects: extracted fields flagged as possibly out of focus.
        cells: cells in the well's feature tables; ``None`` when the well has no features.
        spikes: detected spikes; ``None`` when the well has no features.
        cells_passing_qc: cells passing QC; ``None`` when the well has no features.
        stimulus_protocols: distinct stimulus protocols among the well's fields.
        features_commit: commit that wrote the well's features; empty when it has none.
        extraction_commits: commits that wrote the well's extraction outputs.
        qc_counts: each count of :data:`QC_COUNTS` summed over the well's fields.
    """
    plate: str
    well: str
    fields_extracted: int
    fields_featurized: int
    fields_left_out: int
    left_out_fields: Tuple[Tuple[str, int], ...]
    frames_per_recording: Optional[int]
    rows_excluded: int
    focus_suspects: int
    cells: Optional[int]
    spikes: Optional[int]
    cells_passing_qc: Optional[int]
    stimulus_protocols: Optional[int]
    features_commit: str
    extraction_commits: Tuple[str, ...]
    qc_counts: Mapping[str, int]

    def complete(self) -> bool:
        """True when the well has features and the inventory lists every extracted field as featurized or left out."""
        return self.cells is not None and self.fields_featurized + self.fields_left_out == self.fields_extracted

    def state(self) -> str:
        """:data:`FEATURIZED`, :data:`WRITTEN_NOT_INVENTORIED` or :data:`NOT_FEATURIZED`."""
        if self.complete():
            return FEATURIZED
        return WRITTEN_NOT_INVENTORIED if self.cells is not None else NOT_FEATURIZED

    def share_passing_qc(self) -> Optional[float]:
        return self.cells_passing_qc / self.cells if self.cells else None


def well_reports(inventory_rows: Sequence[Mapping[str, str]], well_metadata: Mapping[Tuple[str, str], Mapping[str, Any]],
                 profile: str) -> List[WellReport]:
    """One :class:`WellReport` per well that has extracted fields, in (plate, well) order.

    Args:
        inventory_rows: rows of the master inventory.
        well_metadata: ``{(plate, well): analysis metadata}`` of the wells that have features of ``profile``.
        profile: the feature settings profile.
    """
    status_column = output_layout.inventory_feature_column_prefix(profile) + "_status"
    by_well: Dict[Tuple[str, str], List[Mapping[str, str]]] = {}
    for row in inventory_rows:
        by_well.setdefault((row["plate"], row["well"]), []).append(row)
    reports = []
    for (plate, well), rows in by_well.items():
        extracted = [r for r in rows if r["pyali_status"] == "done"]
        if not extracted:
            continue
        metadata = well_metadata.get((plate, well))
        fields = metadata.get("fields", []) if metadata else []
        reports.append(WellReport(
            plate=plate, well=well, fields_extracted=len(extracted),
            fields_featurized=sum(r.get(status_column) == FEATURES_DONE for r in extracted),
            fields_left_out=sum(r.get(status_column) == FEATURES_LEFT_OUT for r in extracted),
            left_out_fields=tuple((f["fov_name"], f["n_frames_analyzed"])
                                  for f in (metadata.get("fields_left_out", []) if metadata else [])),
            frames_per_recording=metadata.get("frames_per_recording") if metadata else None,
            rows_excluded=len(rows) - len(extracted),
            focus_suspects=sum(r.get("suspect_defocus") == "True" for r in extracted),
            cells=metadata["n_cells"] if metadata else None,
            spikes=metadata["n_spikes"] if metadata else None,
            cells_passing_qc=metadata["n_qc_pass"] if metadata else None,
            stimulus_protocols=metadata["n_distinct_stimulus_protocols"] if metadata else None,
            features_commit=metadata.get("pyali_features_git", "") if metadata else "",
            extraction_commits=tuple(sorted({r["pyali_git"] for r in extracted})),
            qc_counts={name: sum(f["summary"].get(name, 0) for f in fields) for name in QC_COUNTS}))
    return sorted(reports, key=lambda w: (int(w.plate), w.well))


def well_table_rows(wells: Sequence[WellReport]) -> List[Dict[str, Any]]:
    """The per-well table of the report, one dict per well with the keys :data:`WELL_TABLE_COLUMNS`."""
    rows = []
    for w in wells:
        share = w.share_passing_qc()
        row = dict(plate=w.plate, well=w.well, state=w.state(), fields_extracted=w.fields_extracted,
                   fields_featurized=w.fields_featurized, fields_left_out=w.fields_left_out,
                   rows_excluded=w.rows_excluded,
                   focus_suspects=w.focus_suspects, cells=_blank(w.cells), spikes=_blank(w.spikes),
                   cells_passing_qc=_blank(w.cells_passing_qc), share_passing_qc="" if share is None else f"{share:.4f}",
                   stimulus_protocols=_blank(w.stimulus_protocols), features_commit=w.features_commit,
                   extraction_commits=" ".join(w.extraction_commits))
        row.update({name: w.qc_counts[name] if w.cells is not None else "" for name in QC_COUNTS})
        rows.append(row)
    return rows


def profile_differences(profile: str) -> Dict[str, Tuple[Any, Any]]:
    """``{setting: (package value, profile value)}`` for the settings ``profile`` changes."""
    package, chosen = get_config(PACKAGE_PROFILE).as_dict(), get_config(profile).as_dict()
    return {name: (package[name], chosen[name]) for name in package if name != "profile" and package[name] != chosen[name]}


def _blank(value: Optional[int]) -> Any:
    return "" if value is None else value


def _count(value: Optional[int]) -> str:
    return "" if value is None else f"{value:,}"


def _share(part: Optional[int], whole: Optional[int]) -> str:
    return f"{100 * part / whole:.1f}%" if part is not None and whole else ""


def _short(commit: str) -> str:
    return commit[:7] + ("-dirty" if commit.endswith("-dirty") else "")


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def _sum(values: Sequence[Optional[int]]) -> Optional[int]:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def render_report(experiment_id: str, out_root: str, variant: str, profile: str, config_sha256: str,
                  generator_release: str, generator_commit: str,
                  wells: Sequence[WellReport], plate_runs: Mapping[str, Mapping[str, Any]],
                  acceptance_records: Sequence[Mapping[str, Any]]) -> str:
    """The report as Markdown.

    Args:
        experiment_id: experiment name.
        out_root: the experiment's ``analysis_outputs`` root.
        variant: extraction variant the features were computed from.
        profile: the feature settings profile.
        config_sha256: hash of the features run config that asked for the report.
        generator_release: tag of the release that built the report.
        generator_commit: commit of that release.
        wells: the per-well state (:func:`well_reports`).
        plate_runs: ``{plate: run record}`` of the plates that have a whole-plate run record.
        acceptance_records: the acceptance records published for ``profile``.

    Returns:
        The report. Totals count featurized wells only.
    """
    plates = sorted({w.plate for w in wells}, key=int)
    featurized = [w for w in wells if w.complete()]
    complete_wells = len(featurized)
    lines = [f"# Features of {experiment_id}, profile `{profile}`", "",
             f"Built by `scripts/run_features.py` of release `{generator_release}` (commit `{_short(generator_commit)}`, "
             f"config `{config_sha256[:12]}`) "
             "from the master inventory, the wells' metadata files and the run records on S3. "
             "It is rebuilt on every run and is never edited by hand.", "",
             f"**{complete_wells} of {len(wells)} wells are featurized**: "
             f"{sum(w.fields_featurized for w in featurized):,} of {sum(w.fields_extracted for w in wells):,} extracted fields, "
             f"{_count(_sum([w.cells for w in featurized]) or 0)} cells, "
             f"{_count(_sum([w.spikes for w in featurized]) or 0)} spikes. "
             f"{sum(w.fields_left_out for w in featurized):,} extracted fields of featurized wells were left out.", "",
             "## Plates", ""]
    plate_rows = []
    for plate in plates:
        of_plate = [w for w in wells if w.plate == plate]
        done = [w for w in of_plate if w.complete()]
        cells, passing = _sum([w.cells for w in done]), _sum([w.cells_passing_qc for w in done])
        run = plate_runs.get(plate, {})
        plate_rows.append([plate, f"{len(done)} of {len(of_plate)}",
                           f"{sum(w.fields_featurized for w in done):,} of {sum(w.fields_extracted for w in of_plate):,}",
                           sum(w.fields_left_out for w in done), _count(cells), _count(_sum([w.spikes for w in done])), _share(passing, cells),
                           sum(w.focus_suspects for w in of_plate),
                           " ".join(sorted({_short(w.features_commit) for w in done})),
                           run.get("finished", ""), run.get("minutes", "")])
    lines += _table(["Plate", "Wells featurized", "Fields featurized", "Fields left out", "Cells", "Spikes", "Pass QC",
                     "Focus suspects", "Features commit", "Last run finished (UTC)", "Last run minutes"], plate_rows)
    lines += ["", "## Wells", ""]
    lines += _table(["Plate", "Well", "State", "Fields featurized", "Fields left out", "Cells", "Spikes", "Pass QC",
                     "Focus suspects", "Stimulus protocols", "Features commit"],
                    [[w.plate, w.well, w.state(), f"{w.fields_featurized} of {w.fields_extracted}", w.fields_left_out,
                      _count(w.cells), _count(w.spikes),
                      _share(w.cells_passing_qc, w.cells), w.focus_suspects, _blank(w.stimulus_protocols),
                      _short(w.features_commit)] for w in wells])
    unfinished = [w for w in wells if not w.complete()]
    if unfinished:
        errors = {(plate, well): error for plate, run in plate_runs.items()
                  for well, error in run.get("assembly_errors", {}).items()}
        lines += ["", "Wells that are not featurized:", ""]
        lines += _table(["Plate", "Well", "State", "Recorded error"],
                        [[w.plate, w.well, w.state(), errors.get((w.plate, w.well), "")] for w in unfinished])
    left_out = [(w, name, frames) for w in wells for name, frames in w.left_out_fields]
    if left_out:
        lines += ["", "## Fields left out", "",
                  "A field analysed with another frame count than the run's `frames_per_recording` is not featurized; "
                  "its cells are in none of its well's feature tables. Its extraction outputs are unchanged.", ""]
        lines += _table(["Plate", "Well", "Field", "Frames analysed", "Frames required"],
                        [[w.plate, w.well, f"`{name}`", f"{frames:,}", f"{w.frames_per_recording:,}"]
                         for w, name, frames in left_out])
    lines += ["", "## QC flags per plate", "",
              "Cells of featurized wells counted under each flag; one cell can carry several.", ""]
    lines += _table(["Plate"] + [name[2:] for name in QC_COUNTS],
                    [[plate] + [f"{sum(w.qc_counts[name] for w in featurized if w.plate == plate):,}"
                                for name in QC_COUNTS] for plate in plates])
    differences = profile_differences(profile)
    lines += ["", "## Settings", "",
              f"Profile `{profile}` of `pyali/features/config.py`. " + (
                  "It differs from the package profile in: " + ", ".join(
                      f"`{name}` {new} (package {old})" for name, (old, new) in sorted(differences.items())) + "."
                  if differences else "It equals the package profile."),
              "", "## Acceptance", ""]
    if acceptance_records:
        lines += _table(["Plate", "Well", "Recomputed at", "Published at", "Result", "Files equal", "Compared (UTC)"],
                        [[r["plate"], r["well"], _short(r["commit"]), _short(r["published_commit"]),
                          "passed" if r["passed"] else "FAILED",
                          f"{sum(f['equal'] for f in r['files'])} of {len(r['files'])}", r["compared_utc"]]
                         for r in sorted(acceptance_records, key=lambda r: r["compared_utc"])])
    else:
        lines.append("No acceptance record is published for this profile.")
    lines += ["", "## Last run of each plate", "",
              "A run computes only the wells that are not complete yet, so a plate finished over several runs shows "
              "the fields of its last run here. The fields a plate has in total are in the Plates table.", ""]
    lines += _table(["Plate", "Started (UTC)", "Finished (UTC)", "Minutes", "Fields at a time", "Fields in that run",
                     "Fields failed in that run", "Commit"],
                    [[plate, run["started"], run["finished"], run["minutes"], run["jobs"], run["n_fields"], run["n_failed"],
                      _short(run["pyali_features_git"])] for plate, run in sorted(plate_runs.items(), key=lambda i: int(i[0]))])
    failed = [(plate, f["fov_name"], f["error"]) for plate, run in sorted(plate_runs.items(), key=lambda i: int(i[0]))
              for f in run.get("failed", [])]
    if failed:
        lines += ["", "Fields that failed in the last run of their plate:", ""]
        lines += _table(["Plate", "Field", "Error"], failed)
    extraction = sorted({c for w in wells for c in w.extraction_commits})
    lines += ["", "## Inputs", "",
              f"Extraction outputs of variant `{variant}`, written by commit(s) "
              + ", ".join(f"`{_short(c)}`" for c in extraction) + ". "
              f"Fields and their status come from `{output_layout.inventory_path(out_root, output_layout.inventory_file(experiment_id))}`. "
              f"{sum(w.rows_excluded for w in wells)} inventory rows of these wells were excluded from extraction.",
              "", "## Where the outputs are", ""]
    lines += _table(["Plate", "Feature folder"],
                    [[plate, f"`{output_layout.PlateOutputs(out_root, plate, variant).features(profile).directory()}/`"]
                     for plate in plates])
    lines += ["", f"The per-well table of this report is `{output_layout.features_report_wells_path(out_root, profile)}`.", ""]
    return "\n".join(lines)
