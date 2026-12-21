"""Rules every source file follows, checked on the source text.

Each rule has a list of the files that do not follow it yet. A listed file that now follows the
rule must be taken off its list, so the lists only shrink.
"""
import ast
import io
import os
import re
import tokenize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT_MODULE = "pyali/output_layout.py"
LAYOUT_LITERAL = re.compile(
    r"Well_|plate_$|plate_[<\d*\[{]|TraceAnalysis|(^|/)_runs(/|$)|analysis_complete\.txt|featurize_(run|fields)_"
    r"|plate_summary\.json|focus_report\.csv|inventory_plate_")
LITERALS_THAT_ARE_NOT_PATHS = {"pyali/features/config.py": {"TraceAnalysis_v2.6_pause_detection"}}
DECISION_IN_DOCSTRING = re.compile(r"\b20\d\d-\d\d-\d\d\b|\bdecision\b|\bdecided\b", re.IGNORECASE)

PATHS_BUILT_OUTSIDE_THE_LAYOUT_MODULE = {
    "scripts/experiments/f1/f1_grid.py",
    "scripts/experiments/g1/g1_pilot_report.py",
    "scripts/experiments/g2/g2_pilot.py",
    "scripts/experiments/g2/g2_qc_sheets.py",
    "scripts/experiments/g3/g3_embed.py",
    "scripts/experiments/g3/g3_figures.py",
    "scripts/experiments/g3/g3_matrix.py",
    "scripts/experiments/g3/g3_pairs.py",
    "scripts/run_corpus.py",
    "scripts/run_plate.py",
}
FILES_WITH_COMMENTS = {
    "pyali/__init__.py",
    "pyali/_h5read.py",
    "pyali/assign.py",
    "pyali/extract.py",
    "pyali/features/config.py",
    "pyali/features/io.py",
    "pyali/features/matlab_compat.py",
    "pyali/features/pipeline.py",
    "pyali/features/preprocess.py",
    "pyali/features/protocol.py",
    "pyali/features/qc.py",
    "pyali/features/spikes.py",
    "pyali/features/stimulus.py",
    "pyali/features/table.py",
    "pyali/figures.py",
    "pyali/io.py",
    "pyali/metadata.py",
    "pyali/metrics.py",
    "pyali/movie.py",
    "pyali/params.py",
    "pyali/pipeline.py",
    "pyali/preprocess.py",
    "pyali/registration/__init__.py",
    "pyali/registration/benchmark_demix.py",
    "pyali/registration/coordinates.py",
    "pyali/registration/demix.py",
    "pyali/registration/io.py",
    "pyali/registration/mosaic.py",
    "pyali/registration/phasecorr.py",
    "pyali/registration/register.py",
    "pyali/registration/viz.py",
    "pyali/results.py",
    "pyali/segmentation.py",
    "pyali/telemetry.py",
    "pyali/traces.py",
    "pyali/utils.py",
    "scripts/arch_graph.py",
    "scripts/build_inventory.py",
    "scripts/build_manifest.py",
    "scripts/cell_profile_to_corpus.py",
    "scripts/dev_smoke_registration.py",
    "scripts/experiments/d2/lumping.py",
    "scripts/experiments/d2/oracle_compare.py",
    "scripts/experiments/e1/e1_ab.py",
    "scripts/experiments/e1/e1_table.py",
    "scripts/experiments/f1/f1_grid.py",
    "scripts/experiments/f1/f1_seg_report.py",
    "scripts/experiments/f1/f1_trace_figure.py",
    "scripts/experiments/f1/f1_trace_spikes.py",
    "scripts/experiments/g1/g1_pilot_report.py",
    "scripts/experiments/g2/g2_pilot.py",
    "scripts/experiments/g2/g2_qc_sheets.py",
    "scripts/experiments/g3/g3_embed.py",
    "scripts/experiments/g3/g3_figures.py",
    "scripts/experiments/g3/g3_pairs.py",
    "scripts/experiments/g3/g3_plot.py",
    "scripts/find_video_dims.py",
    "scripts/qc_compare.py",
    "scripts/qc_features.py",
    "scripts/qc_footprints.py",
    "scripts/rename_to_convention.py",
    "scripts/representative_traces.py",
    "scripts/review_ledger.py",
    "scripts/run_corpus.py",
    "scripts/run_plate.py",
    "scripts/run_pyali.py",
    "scripts/snr_aggregate.py",
    "scripts/snr_corpus.py",
    "scripts/snr_figures.py",
    "scripts/snr_sta.py",
    "scripts/snr_sta_figures.py",
    "scripts/snr_sta_variance.py",
    "tests/features_synth.py",
    "tests/real_fov.py",
    "tests/reference_dense.py",
    "tests/reference_extract.py",
    "tests/synthetic.py",
    "tests/test_build_inventory.py",
    "tests/test_cycle_a.py",
    "tests/test_cycle_b2.py",
    "tests/test_cycle_c1.py",
    "tests/test_cycle_d1.py",
    "tests/test_cycle_d2.py",
    "tests/test_cycle_e2.py",
    "tests/test_extract_oracle.py",
    "tests/test_features_compat.py",
    "tests/test_features_profiles_qc.py",
    "tests/test_features_protocol.py",
    "tests/test_features_synthetic.py",
    "tests/test_focus.py",
    "tests/test_g3_matrix.py",
    "tests/test_movie.py",
    "tests/test_qc_footprints.py",
    "tests/test_readers.py",
    "tests/test_real_fov.py",
    "tests/test_results.py",
    "tests/test_run_corpus.py",
    "tests/test_run_plate.py",
    "tests/test_run_pyali_set.py",
    "tests/test_telemetry.py",
    "tests/test_traces.py",
}
DOCSTRINGS_WITH_DECISIONS = {
    "pyali/params.py",
    "pyali/registration/register.py",
    "scripts/experiments/g3/g3_matrix.py",
    "scripts/experiments/g3/g3_pairs.py",
    "scripts/snr_figures.py",
}


def _sources(*directories):
    for directory in directories:
        for folder, _, names in os.walk(os.path.join(REPO, directory)):
            for name in sorted(names):
                if name.endswith(".py"):
                    path = os.path.join(folder, name)
                    with open(path) as f:
                        yield os.path.relpath(path, REPO), f.read()


def _docstrings(tree):
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return [node.body[0].value for node in ast.walk(tree)
            if isinstance(node, owners) and node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)]


def _string_literals_outside_docstrings(tree):
    docstrings = {id(node) for node in _docstrings(tree)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings]


def _comments(source):
    return [token for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT and not (token.start[0] == 1 and token.string.startswith("#!"))
            and "http://" not in token.string and "https://" not in token.string]


def _assert_only_the_listed_files(found, listed, rule):
    new = sorted(set(found) - listed)
    fixed = sorted(listed - set(found))
    assert not new, f"{rule}: {new}"
    assert not fixed, f"{rule}: these files now follow the rule, take them off the list: {fixed}"


def test_output_paths_are_built_only_by_the_layout_module():
    found = []
    for path, source in _sources("pyali", "scripts"):
        literals = [s for s in _string_literals_outside_docstrings(ast.parse(source))
                    if LAYOUT_LITERAL.search(s) and s not in LITERALS_THAT_ARE_NOT_PATHS.get(path, ())]
        if literals and path != LAYOUT_MODULE:
            found.append(path)
    _assert_only_the_listed_files(found, PATHS_BUILT_OUTSIDE_THE_LAYOUT_MODULE,
                                  f"output paths are built only by {LAYOUT_MODULE}")


def test_the_layout_literal_rule_catches_a_formatted_path():
    for source in ('p = f"{root}/plate_{plate}/raw"', 'p = os.path.join(d, "Well_" + well)', 'p = out + "/_runs/x.json"',
                   'p = "TraceAnalysis_" + profile'):
        assert any(LAYOUT_LITERAL.search(s) for s in _string_literals_outside_docstrings(ast.parse(source))), source
    for source in ('columns = ["plate_token", "n_runs"]', 'x = "plate"'):
        assert not any(LAYOUT_LITERAL.search(s) for s in _string_literals_outside_docstrings(ast.parse(source))), source


def test_code_has_no_comments_except_urls():
    found = [path for path, source in _sources("pyali", "scripts", "tests") if _comments(source)]
    _assert_only_the_listed_files(found, FILES_WITH_COMMENTS, "a comment is allowed only when it holds a URL")


def test_the_comment_rule_keeps_shebangs_and_urls():
    assert _comments("#!/usr/bin/env python3\nx = 1\n") == []
    assert _comments("x = 1  # https://example.org/why\n") == []
    assert len(_comments("x = 1  # one\n# two\n")) == 2


def test_docstrings_do_not_record_decisions_or_dates():
    found = [path for path, source in _sources("pyali", "scripts", "tests")
             if any(DECISION_IN_DOCSTRING.search(node.value) for node in _docstrings(ast.parse(source)))]
    _assert_only_the_listed_files(found, DOCSTRINGS_WITH_DECISIONS,
                                  "a docstring describes the code, not a decision or its date")
