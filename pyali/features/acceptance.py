"""Compares a recomputed feature well with the published one, file by file."""
from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np

from pyali.output_layout import FEATURE_COMPLETE_MARKER, FEATURE_METADATA, FEATURE_WELL_FILES

COMPARED_FILES = tuple(f for f in FEATURE_WELL_FILES if f not in (FEATURE_METADATA, FEATURE_COMPLETE_MARKER))


def compare_tables(recomputed_path: str, published_path: str) -> Dict[str, Any]:
    """Compares two parquet tables.

    Returns:
        ``equal`` and, when not equal, ``detail`` naming the first difference found.
    """
    import pandas as pd
    recomputed, published = pd.read_parquet(recomputed_path), pd.read_parquet(published_path)
    if list(recomputed.columns) != list(published.columns):
        return dict(equal=False, detail=f"columns only recomputed {sorted(set(recomputed.columns) - set(published.columns))}, "
                                        f"only published {sorted(set(published.columns) - set(recomputed.columns))}")
    if len(recomputed) != len(published):
        return dict(equal=False, detail=f"rows recomputed {len(recomputed)}, published {len(published)}")
    differing = [c for c in recomputed.columns if not recomputed[c].equals(published[c])]
    if differing:
        return dict(equal=False, detail=f"{len(differing)} columns differ: {differing[:8]}")
    return dict(equal=True, rows=len(recomputed), columns=len(recomputed.columns))


def compare_arrays(recomputed_path: str, published_path: str) -> Dict[str, Any]:
    """Compares every dataset of two HDF5 files.

    Returns:
        ``equal`` and, when not equal, ``detail`` naming the datasets that differ.
    """
    import h5py

    def dataset_names(handle):
        names = []
        handle.visititems(lambda name, item: names.append(name) if isinstance(item, h5py.Dataset) else None)
        return sorted(names)

    with h5py.File(recomputed_path, "r") as recomputed, h5py.File(published_path, "r") as published:
        names = dataset_names(recomputed)
        if names != dataset_names(published):
            return dict(equal=False, detail=f"datasets recomputed {names}, published {dataset_names(published)}")
        differing = []
        for name in names:
            a, b = recomputed[name], published[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                differing.append(f"{name}: {a.shape} {a.dtype} against {b.shape} {b.dtype}")
            elif not np.array_equal(a[()], b[()], equal_nan=a.dtype.kind == "f"):
                differing.append(name)
        if differing:
            return dict(equal=False, detail=f"datasets differ: {differing[:8]}")
        return dict(equal=True, datasets=len(names))


def compare_wells(recomputed_directory: str, published_directory: str) -> List[Dict[str, Any]]:
    """Compares the data files of two feature wells.

    Args:
        recomputed_directory: well directory written by this code.
        published_directory: the published well directory, readable as local files.

    Returns:
        One row per file of :data:`COMPARED_FILES`: ``file``, ``equal`` and the comparison's details.
    """
    rows = []
    for file_name in COMPARED_FILES:
        recomputed = os.path.join(recomputed_directory, file_name)
        published = os.path.join(published_directory, file_name)
        missing = [p for p in (recomputed, published) if not os.path.isfile(p)]
        if missing:
            result = dict(equal=False, detail=f"missing {missing}")
        elif file_name.endswith(".parquet"):
            result = compare_tables(recomputed, published)
        else:
            result = compare_arrays(recomputed, published)
        rows.append(dict(file=file_name, **result))
    return rows
