# Rolling ACF horizons: the 252-residual window starts at the first valid
# residual, not at the first rates date (PCA warm-up rows are NaN).
import contextlib
import io
import unittest
import warnings

import numpy as np
import pandas as pd

import support  # noqa: F401  (network guard, sys.path)
from analytics import stationarity as st
from statsmodels.tsa.stattools import acf

WINDOW = 252
WARMUP = 60          # leading NaN rows, as the PCA leaves them
N = WARMUP + WINDOW + 120


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def residuals(n=N, warmup=WARMUP, seed=1, late=None):
    """Residual-like AR(1) columns with `warmup` NaN rows at the top.
    `late` = {tenor: extra NaN rows} starts that tenor later."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2006-01-02', periods=n)
    cols = {}
    for name, phi in (('2Yr', 0.9), ('10Yr', 0.95), ('30Yr', 0.97)):
        x = np.zeros(n)
        e = rng.normal(0, 1e-4, n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        start = warmup + (late or {}).get(name, 0)
        x[:start] = np.nan
        cols[name] = x
    return pd.DataFrame(cols, index=idx)


def old_horizons(R, window=WINDOW, max_lags=60):
    """The pre-fix rule (window counted from row 0, >= window//2 residuals)."""
    out = pd.DataFrame(index=R.index, columns=R.columns, dtype=float)
    ci_mult = 1.96
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(window, len(R)):
            win = R.iloc[i - window:i]
            for t in R.columns:
                s = win[t].dropna()
                if len(s) < window // 2:
                    out.loc[R.index[i], t] = 20
                    continue
                ci = ci_mult / np.sqrt(len(s))
                a = acf(s, nlags=max_lags, fft=True)
                fc = next((lag for lag in range(1, len(a)) if a[lag] < ci), None)
                out.loc[R.index[i], t] = fc if fc is not None else 20
    return out


def new_horizons(R):
    return quiet(st.compute_rolling_acf_horizons, R, window=WINDOW,
                 tenors=list(R.columns))


class FullWindowOnly(unittest.TestCase):
    def test_no_horizon_before_first_full_window(self):
        R = residuals()
        H = new_horizons(R)
        first_full = R.index[WARMUP + WINDOW]
        self.assertTrue(H.loc[:first_full].iloc[:-1].isna().all().all())
        self.assertTrue(H.loc[first_full].notna().all())
        self.assertEqual(H.dropna().index[0], first_full)

    def test_old_rule_did_use_short_windows(self):
        # Guard on the fixture: the old rule produced values before the
        # first full window, so the test above is not vacuous.
        R = residuals()
        old = old_horizons(R)
        self.assertEqual(old.dropna().index[0], R.index[WINDOW])
        self.assertLess(R.index[WINDOW], R.index[WARMUP + WINDOW])

    def test_values_from_first_full_window_match_old(self):
        R = residuals()
        H, old = new_horizons(R), old_horizons(R)
        first_full = R.index[WARMUP + WINDOW]
        pd.testing.assert_frame_equal(H.loc[first_full:], old.loc[first_full:])

    def test_window_counted_per_tenor(self):
        R = residuals(n=N + 40, late={'30Yr': 30})
        H, old = new_horizons(R), old_horizons(R)
        for t, extra in (('2Yr', 0), ('10Yr', 0), ('30Yr', 30)):
            first_full = R.index[WARMUP + extra + WINDOW]
            self.assertEqual(H[t].first_valid_index(), first_full, t)
            pd.testing.assert_series_equal(H[t].loc[first_full:], old[t].loc[first_full:])

    def test_no_full_window_anywhere(self):
        R = residuals(n=WARMUP + WINDOW)      # last row still short of a full window
        H = new_horizons(R)
        self.assertTrue(H.isna().all().all())
        self.assertEqual(list(H.columns), list(R.columns))


if __name__ == '__main__':
    unittest.main()
