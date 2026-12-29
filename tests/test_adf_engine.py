# Rolling ADF: numpy engine vs statsmodels adfuller (H6 step 2).
import contextlib
import io
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

import support  # noqa: F401  (network guard, sys.path)
import config
from analytics import stationarity as st
from statsmodels.tsa.stattools import adfuller

WINDOWS = (120, 180, 252)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def synthetic(n=420, seed=0):
    """Residual-like series (decimal yield units): AR(1) 0.9, 0.98, random walk."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, phi in (('ar90', 0.9), ('ar98', 0.98), ('rw', 1.0)):
        e = rng.normal(0, 1e-4, n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        out[name] = pd.Series(x, index=pd.bdate_range('2024-01-02', periods=n))
    return out


def aic_gaps(series, window):
    """statsmodels' own AIC values: best-vs-second gap for each rolling window."""
    gaps = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(window, len(series) + 1):
            r = adfuller(series.iloc[i - window:i], autolag='AIC', store=True, regresults=True)
            a = sorted(v.aic for v in r[-1].autolag_results.values())
            gaps.append(a[1] - a[0])
    return np.array(gaps)


class EnginesAgree(unittest.TestCase):
    def test_sample_lags_gates_and_pvalues(self):
        n_calls = 0
        for name, s in synthetic().items():
            for w in WINDOWS:
                p0, l0 = st._rolling_adf_statsmodels(s, w)
                p1, l1, fb = st._rolling_adf_numpy(s, w)
                n_calls += len(p0)
                with self.subTest(series=name, window=w):
                    np.testing.assert_array_equal(l1, l0)
                    np.testing.assert_array_equal(p1 < config.ADF_THRESHOLD, p0 < config.ADF_THRESHOLD)
                    self.assertLessEqual(float(np.max(np.abs(p1 - p0))), 1e-10)
                    self.assertFalse(fb.any())
        self.assertGreater(n_calls, 1000)

    def test_compute_rolling_adf_same_frames_both_engines(self):
        s = synthetic(n=300)['ar90']
        R = pd.DataFrame({t: s * (1 + 0.1 * k) for k, t in enumerate(config.TENORS)})
        a, da = quiet(st.compute_rolling_adf, R, windows=[120], engine='statsmodels', return_details=True)
        b, db = quiet(st.compute_rolling_adf, R, windows=[120], engine='numpy', return_details=True)
        self.assertTrue(a[120].index.equals(b[120].index))
        self.assertEqual(list(a[120].columns), list(config.TENORS))
        self.assertLessEqual(float((a[120] - b[120]).abs().max().max()), 1e-10)
        pd.testing.assert_frame_equal(da[120]['lags'], db[120]['lags'])
        self.assertEqual(a[120].index[0], R.index[119])

    def test_default_engine_read_from_config_at_call_time(self):
        s = synthetic(n=200)['ar90']
        R = pd.DataFrame({t: s for t in config.TENORS})
        with mock.patch.object(config, 'ADF_ENGINE', 'statsmodels'):
            a = quiet(st.compute_rolling_adf, R, windows=[120])
        old = {t: pd.Series(st._rolling_adf_statsmodels(s, 120)[0], index=s.index[119:])
               for t in config.TENORS}
        pd.testing.assert_frame_equal(a[120], pd.DataFrame(old))


class Fallbacks(unittest.TestCase):
    def test_every_window_tie_falls_back_bit_identical(self):
        s = synthetic(n=260)['ar98']
        with mock.patch.object(st, 'ADF_NUMPY_AIC_TIE_TOL', np.inf):
            p1, l1, fb = st._rolling_adf_numpy(s, 120)
        p0, l0 = st._rolling_adf_statsmodels(s, 120)
        self.assertTrue(fb.all())
        np.testing.assert_array_equal(p1, p0)
        np.testing.assert_array_equal(l1, l0)

    def test_near_tie_threshold_selects_exactly_those_windows(self):
        s = synthetic(n=300, seed=3)['ar90']
        w = 120
        gaps = aic_gaps(s, w)
        g = np.sort(gaps)
        tol = (g[2] + g[3]) / 2                     # the three closest calls are "ties"
        with mock.patch.object(st, 'ADF_NUMPY_AIC_TIE_TOL', tol):
            p1, l1, fb = st._rolling_adf_numpy(s, w)
        np.testing.assert_array_equal(fb, gaps <= tol)
        self.assertEqual(int(fb.sum()), 3)
        p0, l0 = st._rolling_adf_statsmodels(s, w)
        np.testing.assert_array_equal(p1[fb], p0[fb])          # fallbacks: the old call itself
        np.testing.assert_array_equal(l1, l0)

    def test_default_tie_tolerance(self):
        self.assertEqual(st.ADF_NUMPY_AIC_TIE_TOL, 1e-9)

    def test_constant_and_degenerate_windows(self):
        rng = np.random.default_rng(1)
        x = np.r_[np.full(130, 0.001), rng.normal(0, 1e-4, 30)]   # constant, then partly constant
        s = pd.Series(x)
        p1, l1, fb = st._rolling_adf_numpy(s, 120)
        p0, l0 = st._rolling_adf_statsmodels(s, 120)
        self.assertTrue(fb[:11].all())                            # fully constant windows
        self.assertTrue(np.isnan(p0[:11]).all())                  # adfuller raises → NaN, as before
        self.assertTrue(fb.any() and not fb.all())
        np.testing.assert_array_equal(p1[fb], p0[fb])             # fallbacks: the old call itself
        np.testing.assert_array_equal(l1, l0)
        self.assertLessEqual(float(np.nanmax(np.abs(p1 - p0))), 1e-10)

    def test_non_finite_values_fall_back(self):
        s = synthetic(n=200)['ar90'].copy()
        s.iloc[150] = np.inf
        p1, l1, fb = st._rolling_adf_numpy(s, 120)
        p0, l0 = st._rolling_adf_statsmodels(s, 120)
        self.assertTrue(fb[31:].all())                            # windows containing the inf
        self.assertFalse(fb[:31].any())
        np.testing.assert_array_equal(p1[fb], p0[fb])
        self.assertLessEqual(float(np.nanmax(np.abs(p1 - p0))), 1e-10)

    def test_series_shorter_than_window(self):
        s = synthetic(n=100)['ar90']
        p1, l1, fb = st._rolling_adf_numpy(s, 120)
        p0, l0 = st._rolling_adf_statsmodels(s, 120)
        self.assertEqual((len(p1), len(p0)), (0, 0))


class Config(unittest.TestCase):
    def test_engine_validated(self):
        self.assertEqual(config.ADF_ENGINE, 'numpy')
        with mock.patch.object(config, 'ADF_ENGINE', 'scipy'):
            with self.assertRaisesRegex(ValueError, 'ADF_ENGINE'):
                config.config_validate()
        with self.assertRaises(ValueError):
            st.compute_rolling_adf(pd.DataFrame({t: [0.0] * 5 for t in config.TENORS}),
                                   windows=[120], engine='scipy')


if __name__ == '__main__':
    unittest.main()
