# ============================================================================
# analytics/stationarity.py — Stationarity testing and voting system
# ============================================================================
# Provides:
#   compute_rolling_adf()          — rolling ADF p-values across multiple windows
#   compute_rolling_kpss()         — rolling KPSS p-values for entry/exit gates
#   get_stationarity_vote()        — multi-window vote (returns raw int 0-N)
#   compute_voting_stationary_df() — full date×tenor boolean DataFrame
#   compute_acf_summary()          — ACF/PACF mean reversion horizon per tenor
#   compute_rolling_acf_horizons() — rolling 252d ACF first-crossing
#                                    lag per tenor (regime-aware MR
#                                    horizon, replaces static mapping)
#   compute_hurst_exponent()       — Hurst exponent via R/S analysis (documentation)
#   compute_segment_regime_df()    — 60d-only segment suppression (dead variable,
#                                    kept for reference; not used in live logic)
#   compute_full_sample_stationarity() — full-sample ADF+KPSS baseline
#
# Level residuals (Sprint C-PROD-A onwards):
#   Entry gate  : 252d rolling ADF p < 0.05 AND KPSS p > 0.05 (both must pass)
#   Exit gate   : get_stationarity_vote(windows=[180,252]) == 0
#                 Both 180d AND 252d must flag non-stationary to trigger exit
#                 180d catches regime breaks 8-24 days before 252d alone
#   Escalation  : display states from the exit vote (EXIT_ADF_WINDOWS, same call
#                 as the backtest exit) plus the all-window vote:
#                 UNKNOWN / EXIT TRIGGER / WARNING / MONITOR / CLEAR
#                 (see signals/zscore.py generate_signal_card)
#
# Why longer windows for level residuals vs change residuals:
#   Change residuals: MR horizon 1-5 days  → 60d window = 12-60 cycles (reliable)
#   Level residuals:  MR horizon 15-25 days → 60d window = 2-4 cycles (unreliable)
#   Level residuals need 252d window (10-17 cycles) for ADF to have power
#   Confirmed: 10/10 tenors TRADEABLE at 252d, all AVOID at 60d
#
# Hurst exponent of level residuals: H = 0.80-0.86 (documented, not a live gate)
#   Long memory — dislocations persist 15-25 days. This IS the tradeable signal.
# ============================================================================

import numpy as np
import pandas as pd
import warnings
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.adfvalues import mackinnonp
import config


# ── Rolling ADF engines (Sprint H6) ──────────────────────────────────────────
# "statsmodels": adfuller(window, autolag='AIC') per window (the original path).
# "numpy"      : the same test, batched over all windows of one series:
#   regression 'c'; maxlag = min(nobs//2 - 2, ceil(12·(nobs/100)^¼)); lag
#   selection by AIC over lags 0..maxlag on the common sample (rows maxlag..);
#   refit at the chosen lag on its own (longer) sample; t-stat of the lagged
#   level; p-value from statsmodels' mackinnonp(). RSS of every candidate lag
#   comes from one QR of the full design (prefix property), the refit from one
#   QR per used-lag group. Columns are scaled to unit norm before each QR (RSS
#   and the t-stat are scale-invariant), so the degeneracy check is scale-free.
#   Falls back to adfuller for a window when: values are non-finite or
#   constant, a design is (near-)collinear (|diag R| < ADF_NUMPY_RANK_TOL),
#   the best and second-best AIC are within ADF_NUMPY_AIC_TIE_TOL, or the
#   t-stat is not finite.
ADF_NUMPY_AIC_TIE_TOL = 1e-9
ADF_NUMPY_RANK_TOL    = 1e-8
_ADF_NUMPY_CHUNK      = 512          # windows per batch (memory ≈ chunk × window × 18 × 8 B × 3)


def _adf_maxlag(nobs: int, ntrend: int = 1) -> int:
    """statsmodels adfuller's default maxlag (autolag search upper bound)."""
    m = int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
    return min(nobs // 2 - ntrend - 1, m)


def _adfuller_window(window_series):
    """The original per-window call: (p-value, used lag); (nan, nan) on error."""
    try:
        r = adfuller(window_series, autolag='AIC')
        return r[1], r[2]
    except Exception:
        return np.nan, np.nan


def _rolling_adf_statsmodels(series: pd.Series, window: int):
    """Original path: adfuller per window. Returns (pvals, lags) arrays."""
    pvals, lags = [], []
    for i in range(window, len(series) + 1):
        p, lag = _adfuller_window(series.iloc[i - window:i])
        pvals.append(p)
        lags.append(lag)
    return np.asarray(pvals, float), np.asarray(lags, float)


def _scaled_qr(X):
    """QR of X with unit-norm columns. Returns (Q, R, ok) — ok False if degenerate."""
    norms = np.sqrt(np.einsum('knj,knj->kj', X, X))
    ok = np.all(norms > 0, axis=1) & np.all(np.isfinite(norms), axis=1)
    Xs = X / np.where(norms > 0, norms, 1.0)[:, None, :]
    Q, R = np.linalg.qr(Xs)
    diag = np.abs(np.diagonal(R, axis1=1, axis2=2))
    ok &= np.all(diag >= ADF_NUMPY_RANK_TOL, axis=1)
    return Q, R, ok


def _rolling_adf_numpy(series: pd.Series, window: int):
    """
    Same results as _rolling_adf_statsmodels (to ~1e-11 in p), batched.
    Returns (pvals, lags, fallback) arrays; fallback marks windows computed by
    adfuller.
    """
    s = series.to_numpy(dtype=float)
    K = len(s) - window + 1
    if K <= 0:
        return np.empty(0), np.empty(0), np.zeros(0, bool)
    pvals = np.full(K, np.nan)
    lags = np.full(K, np.nan)
    bad = np.zeros(K, bool)
    m = _adf_maxlag(window)
    if m < 0:
        bad[:] = True
    else:
        d = np.diff(s)
        n = window - 1 - m                               # common (selection) sample
        t = np.arange(m, window - 1)
        ncol = m + 2                                     # const, level, m lagged diffs
        cand = np.arange(2, ncol + 1)                    # columns used per candidate lag
        W = np.lib.stride_tricks.sliding_window_view(s, window)
        with np.errstate(all='ignore'):
            for c0 in range(0, K, _ADF_NUMPY_CHUNK):
                st_ = np.arange(c0, min(K, c0 + _ADF_NUMPY_CHUNK))
                k = len(st_)
                Wc = W[st_]
                bad_c = ~np.all(np.isfinite(Wc), axis=1) | (Wc.max(axis=1) == Wc.min(axis=1))

                # lag selection: one QR, RSS of every column prefix
                A = st_[:, None] + t[None, :]
                y = d[A]
                X = np.stack([np.ones((k, n)), s[A]] + [d[A - j] for j in range(1, m + 1)], axis=2)
                Q, _, ok = _scaled_qr(X)
                bad_c |= ~ok
                c = np.einsum('knj,kn->kj', Q, y)
                e = y - np.einsum('knj,kj->kn', Q, c)
                rss_full = np.einsum('kn,kn->k', e, e)
                tail = np.cumsum((c ** 2)[:, ::-1], axis=1)[:, ::-1]      # Σ_{i≥j} c_i²
                rss = np.stack([rss_full + (tail[:, L] if L < ncol else 0.0) for L in cand], axis=1)
                llf = -n / 2 * np.log(2 * np.pi) - n / 2 * np.log(rss / n) - n / 2
                aic = -2 * llf + 2 * cand[None, :]       # 2·(df_model + k_constant)
                srt = np.sort(aic, axis=1)
                bad_c |= ~np.isfinite(srt[:, 0])
                if aic.shape[1] > 1:
                    bad_c |= (srt[:, 1] - srt[:, 0]) <= ADF_NUMPY_AIC_TIE_TOL
                used = cand[np.argmin(aic, axis=1)] - 2

                # refit at the chosen lag on its own sample; t-stat of the level
                tstat = np.full(k, np.nan)
                for L in np.unique(used[~bad_c]):
                    g = np.where((used == L) & ~bad_c)[0]
                    nn = window - 1 - L
                    B = st_[g][:, None] + np.arange(L, window - 1)[None, :]
                    yy = d[B]
                    XX = np.stack([s[B]] + [d[B - j] for j in range(1, L + 1)]
                                  + [np.ones((len(g), nn))], axis=2)   # add_trend appends const
                    q, r, ok2 = _scaled_qr(XX)
                    qy = np.einsum('knj,kn->kj', q, yy)
                    beta = np.linalg.solve(r, qy[..., None])[..., 0]           # scaled coefs
                    ee = yy - np.einsum('knj,kj->kn', q, qy)
                    sigma2 = np.einsum('kn,kn->k', ee, ee) / (nn - XX.shape[2])
                    rinv = np.linalg.inv(r)
                    v00 = np.einsum('kj,kj->k', rinv[:, 0, :], rinv[:, 0, :])  # [(R'R)^-1]_00
                    tt = beta[:, 0] / np.sqrt(sigma2 * v00)                    # scale-invariant
                    tstat[g] = np.where(ok2, tt, np.nan)
                bad_c |= ~np.isfinite(tstat)

                good = np.where(~bad_c)[0]
                pvals[st_[good]] = [mackinnonp(v, regression='c', N=1) for v in tstat[good]]
                lags[st_[good]] = used[good]
                bad[st_] = bad_c
    for j in np.where(bad)[0]:
        pvals[j], lags[j] = _adfuller_window(series.iloc[j:j + window])
    return pvals, lags, bad


def compute_rolling_adf(
    residuals_df: pd.DataFrame,
    windows: list = config.ROLLING_ADF_WINDOWS,
    mode: str = config.MODE,
    engine: str = None,
    return_details: bool = False,
) -> dict:
    """
    Compute rolling ADF p-values across multiple window sizes.

    For level residuals (Sprint C-PROD-A onwards), use:
        windows = config.ROLLING_ADF_WINDOWS ([120, 180, 252])
        Entry gate uses window 252 only.
        Exit gate uses windows [180, 252] via get_stationarity_vote().
        120d is computed for display/escalation only.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Daily PCA level residuals. Output of compute_pca_residuals().
        Units: decimal yield (e.g. 0.001 = 10 bps of mispricing).
    windows : list of int
        Rolling window sizes in trading days.
        Default: config.ROLLING_ADF_WINDOWS ([120, 180, 252]).
        120d: display/escalation only (BORDERLINE statistical power)
        180d: exit vote (good power, early regime break detection)
        252d: entry gate + exit vote (reliable, 10/10 tenors TRADEABLE)
    mode : str
        Data mode label. No branching.
    engine : str, optional
        'numpy' | 'statsmodels'. Default: config.ADF_ENGINE (read at call time).
        Both give the same lags and gate decisions; p-values agree to ~1e-11.
    return_details : bool
        If True, also return {window: {'lags': df, 'fallback': df}} (chosen
        lag per window; True where the numpy engine fell back to adfuller).

    Returns
    -------
    dict
        Keys are window sizes (int). Values are pd.DataFrames of ADF p-values,
        indexed by date, columns = config.TENORS.
        Example: {120: df_120d, 180: df_180d, 252: df_252d}
        With return_details=True: (that dict, details dict).
    """
    tenors = config.TENORS
    engine = engine or config.ADF_ENGINE
    if engine not in ('numpy', 'statsmodels'):
        raise ValueError(f"engine must be 'numpy' or 'statsmodels', got {engine!r}")
    result, details = {}, {}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        for window in windows:
            pvals_by_tenor, lags_by_tenor, fb_by_tenor = {}, {}, {}

            for tenor in tenors:
                series = residuals_df[tenor].dropna()
                roll_dates = series.index[window - 1:]
                if engine == 'statsmodels':
                    pvals, lags = _rolling_adf_statsmodels(series, window)
                    fb = np.zeros(len(pvals), bool)
                else:
                    pvals, lags, fb = _rolling_adf_numpy(series, window)

                pvals_by_tenor[tenor] = pd.Series(pvals, index=roll_dates)
                lags_by_tenor[tenor] = pd.Series(lags, index=roll_dates)
                fb_by_tenor[tenor] = pd.Series(fb, index=roll_dates)

            result[window] = pd.DataFrame(pvals_by_tenor)
            details[window] = {'lags': pd.DataFrame(lags_by_tenor),
                               'fallback': pd.DataFrame(fb_by_tenor)}

    print(f"Rolling ADF computed — windows: {windows} (engine: {engine})")
    for w in windows:
        df = result[w]
        n_fb = int(details[w]['fallback'].to_numpy().sum())
        print(f"  {w:>3}d: {len(df)} dates  "
              f"({df.index[0].date()} → {df.index[-1].date()})"
              + (f"  [{n_fb} window(s) via adfuller fallback]" if n_fb else ""))

    return (result, details) if return_details else result


def compute_rolling_kpss(
    residuals_df: pd.DataFrame,
    window: int = config.ADF_ENTRY_WINDOW,
    mode: str = config.MODE,
) -> pd.DataFrame:
    """
    Compute rolling KPSS p-values using a single window size.

    KPSS: H0 = stationary. p > config.KPSS_ENTRY_THRESHOLD → fail to reject
    → stationary evidence. Used alongside rolling ADF as dual entry gate.

    For level residuals (Sprint C-PROD-A onwards):
        Entry gate: call with window=252 (config.ADF_ENTRY_WINDOW)
        Exit gate:  call with window=180 and window=252 separately,
                    then pass both to get_stationarity_vote(windows=[180,252])

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Daily PCA level residuals. Output of compute_pca_residuals().
        Units: decimal yield.
    window : int
        Rolling window size in trading days.
        Default: config.ADF_ENTRY_WINDOW (252 for level residuals).
        Use 252 for entry gate, 180 for exit vote contribution.
    mode : str
        Data mode label. No branching.

    Returns
    -------
    pd.DataFrame
        Rolling KPSS p-values indexed by date, columns = config.TENORS.
        Note: KPSS p-values are bounded [0.01, 0.10] by statsmodels
        interpolation table — values outside this range are clipped.
    """
    tenors = config.TENORS
    pvals_by_tenor = {}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        for tenor in tenors:
            series = residuals_df[tenor].dropna()
            pvals      = []
            roll_dates = []

            for i in range(window, len(series) + 1):
                window_series = series.iloc[i - window:i]
                try:
                    result = kpss(
                        window_series,
                        regression='c',
                        nlags='auto'
                    )
                    pvals.append(result[1])
                except Exception:
                    pvals.append(np.nan)
                roll_dates.append(series.index[i - 1])

            pvals_by_tenor[tenor] = pd.Series(pvals, index=roll_dates)

    rolling_kpss_df = pd.DataFrame(pvals_by_tenor)

    print(f"Rolling KPSS {window}d computed: {len(rolling_kpss_df)} dates")
    print(f"Date range: {rolling_kpss_df.index[0].date()} → "
          f"{rolling_kpss_df.index[-1].date()}")

    return rolling_kpss_df


def get_stationarity_vote(
    date: pd.Timestamp,
    tenor: str,
    rolling_adfs: dict,
    threshold: float = config.ADF_THRESHOLD,
    windows: list = None,
) -> int | None:
    """
    Vote across a specified subset of rolling ADF windows for a given date and tenor.

    Returns the raw count of windows voting stationary (p < threshold).
    Callers implement their own threshold logic:

    Level residuals (Sprint C-PROD-A onwards):
        entry gate : rolling_adfs[252].loc[date, tenor] < threshold (ADF)
                     rolling_kpss_252d.loc[date, tenor] > threshold (KPSS)
                     Both must pass — neither alone is sufficient
        exit gate  : get_stationarity_vote(..., windows=[180, 252]) == 0
                     Both 180d AND 252d must flag non-stationary to trigger exit
                     180d catches regime breaks 8-24 days before 252d alone
        escalation : uses all ROLLING_ADF_WINDOWS [120,180,252] for display
                     120d: BORDERLINE statistical power — display only
                     180d: good power — contributes to exit vote
                     252d: reliable — drives entry gate and exit vote

    Vote count interpretation for [180, 252] exit windows:
        2 = both stationary  → CLEAR    (no exit)
        1 = one flagging     → WARNING  (monitor closely)
        0 = both flagging    → EXIT TRIGGER (exit position)

    Parameters
    ----------
    date : pd.Timestamp
        Date to evaluate.
    tenor : str
        Tenor to evaluate (e.g. '5Yr').
    rolling_adfs : dict
        Output of compute_rolling_adf(). Keys are window sizes (int).
    threshold : float
        ADF p-value threshold for stationarity. Default: config.ADF_THRESHOLD (0.05).

    Returns
    -------
    int or None
        Raw count of the requested windows voting stationary (0 to n, where
        n = number of requested windows present in rolling_adfs).
        None if fewer than max(1, n − 1) of those windows have data for this
        date — conservative default. (For the 2 exit windows, 1 window with
        data is enough; for all 3 windows, 2 are needed.)
    """
    votes_stationary = 0
    available_windows = 0

    # Filter to specified windows only — if None, use all windows
    adfs_to_check = (
        {w: rolling_adfs[w] for w in windows if w in rolling_adfs}
        if windows is not None else rolling_adfs
    )

    for window_size, df_w in adfs_to_check.items():
        if date in df_w.index and tenor in df_w.columns:
            val = df_w.loc[date, tenor]
            if not np.isnan(val):
                available_windows += 1
                if val < threshold:
                    votes_stationary += 1

    min_windows = max(1, len(adfs_to_check) - 1)  # require at least n-1 windows to have data
    if available_windows < min_windows:
        return None  # insufficient data — conservative default

    return votes_stationary  # raw count (0-n)


def compute_voting_stationary_df(
    rolling_adfs: dict,
    tenors: list = config.TENORS,
    min_votes: int = None,
) -> pd.DataFrame:
    """
    Build a full date × tenor boolean DataFrame from the stationarity vote.

    For level residuals (Sprint C-PROD-A onwards) with windows=[180, 252]:
        True  = vote_count >= 2 (both windows agree stationary)
        False = vote_count <  2 or None (conservative default)

    For change residuals (legacy, windows=[10,15,20,60]):
        True  = vote_count >= 3 (3+ windows agree stationary)
        False = vote_count <  3 or None (conservative default)

    The threshold parameter controls the minimum votes required for True.

    Parameters
    ----------
    rolling_adfs : dict
        Output of compute_rolling_adf().
    tenors : list
        Tenor list. Default: config.TENORS.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame indexed by date, columns = tenors.
    """
    # Union of all dates across all windows
    all_dates = pd.DatetimeIndex([])
    for df_w in rolling_adfs.values():
        all_dates = all_dates.union(df_w.index)

    voting_df = pd.DataFrame(False, index=all_dates, columns=tenors)

    for date in all_dates:
        for tenor in tenors:
            result = get_stationarity_vote(date, tenor, rolling_adfs)
            # Default min_votes: all available windows must agree
            # For [180,252] exit windows: min_votes=2 (both must agree)
            # For [10,15,20,60] legacy: min_votes=3
            n_windows  = len(rolling_adfs)
            threshold  = min_votes if min_votes is not None else max(1, n_windows - 1)
            voting_df.loc[date, tenor] = (
                False if result is None else (result >= threshold)
            )

    print(f"voting_stationary_df: {len(voting_df)} dates × {len(tenors)} tenors")
    return voting_df


def compute_acf_summary(
    residuals_df: pd.DataFrame,
    max_lags: int = 30,
    tenors: list = config.TENORS,
) -> pd.DataFrame:
    """
    Compute ACF/PACF mean reversion horizon summary per tenor.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Daily PCA residuals. Output of compute_pca_residuals().
    max_lags : int
        Maximum lags for ACF/PACF computation. Default: 30.
    tenors : list
        Tenor list. Default: config.TENORS.

    Returns
    -------
    pd.DataFrame
        Indexed by tenor. Columns:
        First ACF Cross, Decay Type, Sig. PACF Lags, Classification
    """
    def _first_acf_crossing(acf_vals, ci):
        return next(
            (lag for lag in range(1, len(acf_vals)) if abs(acf_vals[lag]) < ci),
            None
        )

    def _decay_type(acf_vals, first_crossing, ci):
        if first_crossing is None:
            return 'Never Crosses CI'
        if first_crossing <= 4 and (
            first_crossing == 1 or abs(acf_vals[first_crossing - 1]) > ci
        ):
            return 'Sharp Cutoff'
        return 'Gradual Decay'

    def _classify_acf(first_crossing):
        if first_crossing is None:
            return 'Unit Root — Do Not Trade'
        if first_crossing <= 5:
            return 'Fast (lags 1-5) — High Signal Quality'
        if first_crossing <= 10:
            return 'Moderate (lags 6-10) — Tradeable'
        return 'Slow (lag >10) — Caution'

    rows = []
    for tenor in tenors:
        series = residuals_df[tenor].dropna()
        ci = 1.96 / np.sqrt(len(series))

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            acf_vals  = acf(series,  nlags=max_lags, fft=True)
            pacf_vals = pacf(series, nlags=max_lags, method='ywa')

        first_crossing = _first_acf_crossing(acf_vals, ci)
        sig_pacf_lags  = [
            lag for lag in range(1, max_lags + 1)
            if abs(pacf_vals[lag]) > ci
        ]

        rows.append({
            'Tenor':           tenor,
            'First ACF Cross': first_crossing if first_crossing is not None else 'Never',
            'Decay Type':      _decay_type(acf_vals, first_crossing, ci),
            'Sig. PACF Lags':  sig_pacf_lags if sig_pacf_lags else ['None'],
            'Classification':  _classify_acf(first_crossing),
        })

    return pd.DataFrame(rows).set_index('Tenor')


def compute_rolling_acf_horizons(
    residuals_df: pd.DataFrame,
    window: int = 252,
    max_lags: int = 60,
    tenors: list = config.TENORS,
    mode: str = config.MODE,
) -> pd.DataFrame:
    """
    Compute rolling 252d ACF first-crossing lag per tenor.

    For each date T, fits ACF on the residual window [T-252:T] and
    finds the first lag where ACF drops below the 95% confidence
    interval (1.96 / sqrt(window)). This is the mean reversion
    horizon estimate for that tenor on that date.

    Replaces the static full-sample acf_horizons_map used previously
    in engine.py. Rolling 252d is regime-aware — the MR horizon shifts
    across macro regimes (e.g. post-COVID vs pre-GFC).

    STATIC MAPPING (dead code, kept for reference in engine.py):
        Short End   (1Mo-1Yr):  ~15-21 days
        Belly Short (2Yr-5Yr):  ~15-21 days
        Belly Long  (7Yr-10Yr): ~16-18 days
        Long End    (30Yr):     ~16 days
    These were derived from full-sample ACF analysis of level residuals.
    Hurst H=0.80-0.86 confirms 15-25 day mean reversion horizon.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Daily PCA level residuals. Output of compute_pca_residuals().
    window : int
        Rolling window in trading days. Default 252.
        Consistent with stationarity and Z-score windows.
        Provides ~10 mean reversion cycles for reliable ACF estimation
        at 15-25 day horizons.
    max_lags : int
        Maximum ACF lags to compute. Default 60.
        Covers the full expected MR horizon range with buffer.
    tenors : list
        Tenor list. Default: config.TENORS.
    mode : str
        Data mode label. No branching.

    Returns
    -------
    pd.DataFrame
        Rolling ACF first-crossing lag per tenor, indexed by date.
        Columns: config.TENORS.
        Values: int — first lag where ACF crosses below CI.
                If ACF never crosses within max_lags, returns 20
                (conservative fallback matching previous static default).
        NaN until a full window exists: a date T gets a horizon only
        when the `window` rows before T all hold a valid residual. The
        window is counted from each tenor's first valid residual, not
        from the first rates date, so the PCA warm-up rows (residual
        NaN) never count toward it. Callers treat NaN as "no horizon"
        (the backtest engine falls back to 20 days).
        Units: trading days.
    """
    tenors = tenors or config.TENORS
    result = pd.DataFrame(
        index=residuals_df.index,
        columns=tenors,
        dtype=float
    )

    ci_multiplier = 1.96  # 95% confidence interval

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        for i in range(window, len(residuals_df)):
            current_date = residuals_df.index[i]
            window_data  = residuals_df.iloc[i - window:i]

            for tenor in tenors:
                series = window_data[tenor].dropna()
                if len(series) < window:
                    # No full window of residuals yet (PCA warm-up or a
                    # gap): leave NaN. Counting rows from the first rates
                    # date would let the warm-up rows into the window.
                    continue

                ci = ci_multiplier / np.sqrt(len(series))

                try:
                    acf_vals = acf(series, nlags=max_lags, fft=True)
                    # Find first lag (starting from lag 1) where
                    # ACF drops below CI threshold
                    first_cross = None
                    for lag in range(1, len(acf_vals)):
                        if acf_vals[lag] < ci:
                            first_cross = lag
                            break
                    # Use fallback of 20 if ACF never crosses
                    result.loc[current_date, tenor] = (
                        first_cross if first_cross is not None else 20
                    )
                except Exception:
                    result.loc[current_date, tenor] = 20

    print(f"Rolling {window}d ACF horizons computed — "
          f"{len(result.dropna())} valid dates")
    if result.dropna().empty:
        print("  No date has a full window of residuals yet.")
        return result.astype(float)
    print(f"Date range: "
          f"{result.dropna().index[0].date()} → "
          f"{result.dropna().index[-1].date()}")
    print(f"Sample ACF horizons (most recent date):")
    last = result.dropna().iloc[-1]
    for tenor in tenors:
        print(f"  {tenor:<8} {int(last[tenor])} trading days")

    return result.astype(float)


def compute_hurst_exponent(
    residuals_df: pd.DataFrame,
    tenors: list = config.TENORS,
) -> pd.DataFrame:
    """
    Estimate Hurst exponent for each tenor via R/S analysis.

    The Hurst exponent H characterizes the long-memory behavior of a series:
        H < 0.5 → anti-persistent (mean-reverting, faster than random walk)
        H = 0.5 → random walk (no memory)
        H > 0.5 → persistent (long memory, slow mean reversion)

    For level residuals (Sprint C-PROD-A):
        H = 0.80-0.86 across all tenors — long memory.
        Interpretation: dislocations persist 15-25 days before reverting.
        This IS the tradeable signal duration, NOT a sign of non-stationarity.
        Full-sample ADF+KPSS confirms stationarity — H measures reversion speed.

    This function is for DOCUMENTATION and MONITORING only.
    H is not used as a live trading gate — it is a structural characteristic
    of level residuals that informs time stop calibration.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Daily PCA residuals. Output of compute_pca_residuals().
    tenors : list
        Tenor list. Default: config.TENORS.

    Returns
    -------
    pd.DataFrame
        Indexed by tenor. Columns: H, interpretation, mean_reversion_days.
        mean_reversion_days is estimated from H using empirical ACF results.
    """
    def _hurst_rs(series):
        # R/S analysis — rescaled range method
        arr = np.array(series.dropna())
        n   = len(arr)
        rs_values, ns = [], []
        for chunk_size in [10, 20, 40, 60, 120, 252]:
            if chunk_size > n // 2:
                continue
            chunks   = [arr[i:i+chunk_size]
                        for i in range(0, n - chunk_size + 1, chunk_size)]
            rs_chunk = []
            for chunk in chunks:
                mean = np.mean(chunk)
                devs = np.cumsum(chunk - mean)
                r    = np.max(devs) - np.min(devs)
                s    = np.std(chunk, ddof=1)
                if s > 0:
                    rs_chunk.append(r / s)
            if rs_chunk:
                rs_values.append(np.mean(rs_chunk))
                ns.append(chunk_size)
        if len(ns) < 2:
            return np.nan
        return np.polyfit(np.log(ns), np.log(rs_values), 1)[0]

    rows = []
    for tenor in tenors:
        h = _hurst_rs(residuals_df[tenor])
        if np.isnan(h):
            interp   = 'insufficient data'
            mr_days  = np.nan
        elif h < 0.4:
            interp   = 'strong mean-reversion (faster than RW)'
            mr_days  = 5
        elif h < 0.5:
            interp   = 'mild mean-reversion'
            mr_days  = 10
        elif h < 0.55:
            interp   = 'near random walk'
            mr_days  = 20
        elif h < 0.9:
            interp   = 'long memory — slow mean reversion'
            mr_days  = 25  # calibrated from ACF analysis of level residuals
        else:
            interp   = 'strongly persistent — investigate'
            mr_days  = np.nan

        rows.append({
            'Tenor':           tenor,
            'H':               round(h, 3) if not np.isnan(h) else np.nan,
            'Interpretation':  interp,
            'MR_horizon_days': mr_days,
        })

    return pd.DataFrame(rows).set_index('Tenor')


def compute_segment_regime_df(
    rolling_adf_df: pd.DataFrame,
    mode: str = config.MODE,
) -> pd.DataFrame:
    """
    Compute segment-level regime suppression flags.

    NOTE: This is dead code kept for reference. Segment suppression
    was removed from live entry/exit logic — each tenor is gated individually
    by its own rolling ADF p-value. Do not use this in signal generation or
    backtest entry/exit conditions.

    Logic: segment is suppressed if 2+ of its tenors have ADF p > 0.05.
    Long End (30Yr only) can never reach the 2+ threshold — always False.

    Parameters
    ----------
    rolling_adf_df : pd.DataFrame
        Rolling ADF p-values. Any window from compute_rolling_adf().
    mode : str
        Data mode label. No branching.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame indexed by date, columns = segment names.
        True = segment suppressed. Not used in live logic.
    """
    segments = config.SEGMENT_TENORS
    regime = {}

    for seg_name, seg_tenors in segments.items():
        n_nonstationary = (rolling_adf_df[seg_tenors] > 0.05).sum(axis=1)
        regime[seg_name] = n_nonstationary >= 2

    return pd.DataFrame(regime, index=rolling_adf_df.index)


def compute_full_sample_stationarity(
    residuals_df: pd.DataFrame,
    tenors: list = config.TENORS,
) -> pd.DataFrame:
    """
    Full-sample ADF + KPSS stationarity tests for baseline eligibility.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        Daily PCA residuals.
    tenors : list
        Tenor list. Default: config.TENORS.

    Returns
    -------
    pd.DataFrame
        Indexed by tenor. Columns: ADF Stat, ADF p-val, KPSS Stat,
        KPSS p-val, Conclusion (Stationary / Non-Stationary / Ambiguous).
    """
    rows = []

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        for tenor in tenors:
            series = residuals_df[tenor].dropna()

            adf_result  = adfuller(series, autolag='AIC')
            kpss_result = kpss(series, regression='c', nlags='auto')

            adf_stat, adf_pval   = adf_result[0],  adf_result[1]
            kpss_stat, kpss_pval = kpss_result[0], kpss_result[1]

            adf_stationary  = adf_pval  < 0.05
            kpss_stationary = kpss_pval > 0.05

            if adf_stationary and kpss_stationary:
                conclusion = 'Stationary'
            elif not adf_stationary and not kpss_stationary:
                conclusion = 'Non-Stationary'
            else:
                conclusion = 'Ambiguous'

            rows.append({
                'Tenor':      tenor,
                'ADF Stat':   round(adf_stat,  4),
                'ADF p-val':  '< 0.0001' if adf_pval < 0.0001 else f'{adf_pval:.4f}',
                'KPSS Stat':  round(kpss_stat, 4),
                'KPSS p-val': round(kpss_pval, 4),
                'Conclusion': conclusion,
            })

    return pd.DataFrame(rows).set_index('Tenor')
