"""``scripts/run_pyali.py --set NAME=VALUE``: typed overrides of ``Params`` fields.

Run: ``/home/jovyan/.venvs/pyali/bin/python -m pytest tests/test_run_pyali_set.py -q``
"""
import os
import sys

import pytest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)
import run_pyali as rp                                                    # noqa: E402
from pyali.params import Params                                           # noqa: E402


def test_values_take_the_field_type():
    p = Params.profile_443screen2()
    done = rp.apply_overrides(p, ["ws_percentile=90", "min_peak_interval=8", "threshold_factor=4.64",
                                  "whiten_traces=true", "max_region_bbox_frac=none"])
    assert p.ws_percentile == 90.0 and isinstance(p.ws_percentile, float)
    assert p.min_peak_interval == 8 and isinstance(p.min_peak_interval, int)
    assert p.threshold_factor == 4.64
    assert p.whiten_traces is True
    assert p.max_region_bbox_frac is None
    assert done == dict(ws_percentile=90.0, min_peak_interval=8, threshold_factor=4.64,
                        whiten_traces=True, max_region_bbox_frac=None)


def test_no_overrides_leaves_the_profile_untouched():
    p = Params.profile_443screen2()
    assert rp.apply_overrides(p, []) == {}
    assert p == Params.profile_443screen2()


@pytest.mark.parametrize("item", [
    "ws_percentil=90",            # unknown name
    "ws_percentile",              # no value
    "ws_percentile=",             # empty value
    "min_peak_interval=8.5",      # not an int
    "ws_percentile=none",         # not Optional
    "whiten_traces=maybe",        # not a bool
    "bkg_ranges=1",               # list field
    "patch_size=27",              # tuple field
])
def test_bad_overrides_are_errors(item):
    with pytest.raises(ValueError):
        rp.apply_overrides(Params.profile_443screen2(), [item])
