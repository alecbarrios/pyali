"""pyali.features.acceptance: a recomputed well equals the published one only when every data file does."""
import os

import h5py
import numpy as np
import pandas as pd

from pyali.features import acceptance
from pyali.output_layout import FEATURE_COMPLETE_MARKER, FEATURE_METADATA, FEATURE_WELL_FILES


def _write_well(directory, scale=1.0, extra_column=False):
    os.makedirs(directory)
    for file_name in acceptance.COMPARED_FILES:
        path = os.path.join(directory, file_name)
        if file_name.endswith(".parquet"):
            table = pd.DataFrame(dict(cell_id=["a", "b"], value=[1.0 * scale, np.nan]))
            if extra_column:
                table["extra"] = 0
            table.to_parquet(path, index=False)
        else:
            with h5py.File(path, "w") as f:
                f.create_dataset("traces/normalized", data=np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32) * scale)


def test_compared_files_are_the_data_files_of_a_well():
    assert set(acceptance.COMPARED_FILES) == set(FEATURE_WELL_FILES) - {FEATURE_METADATA, FEATURE_COMPLETE_MARKER}


def test_equal_wells_compare_equal_with_nan_in_place(tmp_path):
    _write_well(str(tmp_path / "a"))
    _write_well(str(tmp_path / "b"))
    rows = acceptance.compare_wells(str(tmp_path / "a"), str(tmp_path / "b"))
    assert [r["file"] for r in rows] == list(acceptance.COMPARED_FILES) and all(r["equal"] for r in rows)


def test_a_changed_value_a_changed_column_and_a_missing_file_are_differences(tmp_path):
    _write_well(str(tmp_path / "published"))
    _write_well(str(tmp_path / "scaled"), scale=1.0000001)
    rows = acceptance.compare_wells(str(tmp_path / "scaled"), str(tmp_path / "published"))
    assert not any(r["equal"] for r in rows)
    assert "value" in next(r for r in rows if r["file"] == "features.parquet")["detail"]
    _write_well(str(tmp_path / "wider"), extra_column=True)
    rows = acceptance.compare_wells(str(tmp_path / "wider"), str(tmp_path / "published"))
    assert "extra" in next(r for r in rows if r["file"] == "features.parquet")["detail"]
    os.remove(tmp_path / "published" / "processed_signals.h5")
    rows = acceptance.compare_wells(str(tmp_path / "wider"), str(tmp_path / "published"))
    assert "missing" in next(r for r in rows if r["file"] == "processed_signals.h5")["detail"]
