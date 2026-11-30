"""Per-cell electrophysiology features from pyali traces.

A Python port of the per-cell stage of the MATLAB package *Optopatch_analysis 2.7
(weighted_brightness)*: ``analysis_manuscript_V2.7_weighted_brightness.m`` and the functions it
calls. Docstrings cite the MATLAB file and line each step was ported from; ``E`` is the entry
script and ``TEF`` is ``traces_extract_features.m``.

What comes from where:

* the **analysis settings** (filter lengths, thresholds, QC limits) are the package's, unchanged
  (:mod:`pyali.features.config`);
* the **protocol** (stimulus epochs and levels, baseline windows, frame rate, frame count) is
  built per field from recorded data and pyali's own run metadata, never from constants
  (:mod:`pyali.features.stimulus`, :mod:`pyali.features.protocol`).

Frame numbers named ``*_frame`` are 1-based, as in the package and in its output tables; arrays
are indexed with ``frame - 1``.
"""
