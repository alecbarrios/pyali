"""pyali.features.matlab_compat: each function against hand-computed MATLAB behaviour."""
import numpy as np
import pytest

from pyali.features import matlab_compat as mc


def _movmedian_ref(x, k):
    """The documented rule, written independently: window i-floor(k/2) .. i+ceil(k/2)-1, shrunk at
    the ends, NaN left out."""
    x = np.asarray(x, float)
    out = np.full(x.size, np.nan)
    for i in range(x.size):
        seg = x[max(0, i - k // 2):min(x.size, i + (k + 1) // 2)]
        seg = seg[~np.isnan(seg)]
        if seg.size:
            out[i] = np.median(seg)
    return out


def test_movmedian_even_window_by_hand():
    # k = 4: two samples back, the sample, one forward; ends shrink
    got = mc.movmedian(np.arange(10.0), 4)
    assert got.tolist() == [0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.0]


@pytest.mark.parametrize("k", [80, 5, 4, 3])
def test_movmedian_matches_the_rule(k):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 300))
    got = mc.movmedian(X, k)
    for r in range(5):
        np.testing.assert_allclose(got[r], _movmedian_ref(X[r], k), rtol=0, atol=1e-12)


def test_movmedian_nan_rows_and_short_rows():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3, 200)).astype(np.float32)
    X[1] = np.nan
    X[2, 50:60] = np.nan
    got = mc.movmedian(X, 80)
    assert got.dtype == np.float32 and np.isnan(got[1]).all()
    np.testing.assert_allclose(got[2], _movmedian_ref(X[2], 80), atol=1e-6)
    short = rng.standard_normal(30)
    np.testing.assert_allclose(mc.movmedian(short, 80), _movmedian_ref(short, 80), atol=1e-12)


def test_findpeaks_local_maxima_rules():
    x = np.array([5, 1, 3, 3, 3, 1, 2, 9.0])           # ends are not peaks; flat top -> first sample
    assert mc.findpeaks(x).tolist() == [2]
    assert mc.findpeaks(x, min_height=3).tolist() == []                 # strict: x > h
    assert mc.findpeaks(x, min_height=2.9).tolist() == [2]


def test_findpeaks_min_distance_tallest_first_inclusive():
    x = np.zeros(40)
    x[10], x[15], x[17], x[30], x[36] = 5, 4, 3, 2, 2
    # 10 removes 15 (5 apart, inclusive); 17 survives (7 from 10; the removed 15 removes nothing);
    # 30 and 36 are 6 apart, so both stay
    assert mc.findpeaks(x, min_distance=5).tolist() == [10, 17, 30, 36]
    x[35] = 2.0
    x[36] = 0.0
    assert mc.findpeaks(x, min_distance=5).tolist() == [10, 17, 30]      # tie: the earlier one wins
    assert mc.findpeaks(x, min_height=3.5, min_distance=5).tolist() == [10]   # 15 passes the height, then is removed


def test_imfilter_is_correlation_with_zero_padding():
    x = np.zeros(11)
    x[5] = 1.0
    out = mc.imfilter_row(x, [1.0, 2.0, 3.0])
    assert (out[4], out[5], out[6]) == (3.0, 2.0, 1.0) and out.sum() == 6.0
    edge = mc.imfilter_row(np.ones(4), [1.0, 1.0, 1.0])
    assert edge.tolist() == [2.0, 3.0, 3.0, 2.0]


def test_smoothdata_gaussian_window_3():
    e = np.exp(-0.5 * (1 / 0.6) ** 2)                                    # sigma = window / 5
    x = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    got = mc.smoothdata_gaussian(x, 3)
    np.testing.assert_allclose(got, [0, e / (1 + 2 * e), 1 / (1 + 2 * e), e / (1 + 2 * e), 0], atol=1e-12)
    np.testing.assert_allclose(mc.smoothdata_gaussian([1.0, 0.0, 0.0], 3), [1 / (1 + e), e / (1 + 2 * e), 0], atol=1e-12)
    np.testing.assert_allclose(mc.smoothdata_gaussian(np.full(7, 2.5), 3), 2.5)


def test_exponential_fits_recover_noise_free_curves():
    x = np.linspace(0, 1, 400)
    Y1 = np.vstack([-30 * np.exp(-0.2 * x), 12 * np.exp(0.5 * x)])
    P, sse = mc.fit_exp1_batch(x, Y1)
    np.testing.assert_allclose(mc.exp_eval(P, x), Y1, rtol=1e-6)
    np.testing.assert_allclose(P, [[-30, -0.2], [12, 0.5]], rtol=1e-5)
    Y2 = np.vstack([-30 * np.exp(-0.05 * x) - 3 * np.exp(-6 * x), -20 * np.exp(-0.3 * x) - 5 * np.exp(-15 * x)])
    P, sse = mc.fit_exp2_batch(x, Y2)
    np.testing.assert_allclose(mc.exp_eval(P, x), Y2, rtol=1e-5)
    assert np.all(sse < 1e-6)


def test_exp2_on_gapped_baseline_follows_the_trend():
    """Fitted on baseline windows only, as in the pipeline, with noise."""
    rng = np.random.default_rng(3)
    x_all = np.linspace(0, 1, 2000)
    truth = -30 * (1 + 0.05 * np.exp(-3 * x_all))
    idx = np.r_[50:150, 320:360, 700:740, 1400:1440, 1880:1980]
    y = truth[idx] + 0.02 * rng.standard_normal(idx.size)
    P, _ = mc.fit_exp2_batch(x_all[idx], y[None, :])
    assert np.max(np.abs(mc.exp_eval(P, x_all)[0] - truth)) < 0.05


def test_nanstd_sample():
    assert mc.nanstd_sample([1.0, 2.0, 3.0, np.nan]) == pytest.approx(1.0)
    assert mc.nanstd_sample([4.0]) == 0.0
    assert np.isnan(mc.nanstd_sample([np.nan, np.nan]))
    np.testing.assert_allclose(mc.nanstd_sample(np.array([[1.0, 3.0], [np.nan, np.nan]]), axis=1)[0], np.sqrt(2.0))
