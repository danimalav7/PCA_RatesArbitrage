# ============================================================================
# data/fetch_rates.py — Treasury yield curve data fetcher
# ============================================================================
# Fetches EOD Treasury rates from Federal Reserve via OpenBB.
# Falls back to direct FRED CSV download when OpenBB fixedincome extension
# is not available (e.g. CLI environments without the federal_reserve provider).
#
# Recent dates FRED has not yet published are gap-filled from the
# Treasury.gov Daily Par Yield Curve — see fill_recent_gaps() (Sprint H1).
#
# Intraday feed (IBKR) is handled in data/ibkr_feed.py — deferred to Sprint 4.
# ============================================================================

import datetime as dt
import http.client
import io
import logging
import time
from zoneinfo import ZoneInfo

import numpy as np
import requests
import urllib3
import pandas as pd

import config

logger = logging.getLogger(__name__)


# ── FRED direct fallback ──────────────────────────────────────────────────────
_FRED_SERIES = {
    '1Mo':  'DGS1MO',
    '3Mo':  'DGS3MO',
    '6Mo':  'DGS6MO',
    '1Yr':  'DGS1',
    '2Yr':  'DGS2',
    '3Yr':  'DGS3',
    '5Yr':  'DGS5',
    '7Yr':  'DGS7',
    '10Yr': 'DGS10',
    '30Yr': 'DGS30',
    'FedFunds': 'DFF',
}
_FRED_BASE = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id='
_FRED_API_URL = 'https://api.stlouisfed.org/fred/series/observations'


class FredFetchError(RuntimeError):
    """FRED could not be fetched (HTTP/network error after all retries, or an
    unusable response). Messages never contain the API key."""


# ── FRED request hardening (Sprint H3) ───────────────────────────────────────
# What is requested is unchanged (same series); only how: one Session (default
# requests User-Agent since Sprint H4), retries on 403/429/5xx/connection
# errors, pacing between series, optional official API when FRED_API_KEY is set.
#
# Circuit breaker (Sprint H4): once one series fails after all retries, FRED is
# skipped for the rest of the run (process): every later FRED request raises
# FredFetchError at once, with no network call. One WARNING is logged when it
# trips; callers fall back to cache + Treasury (or raise RatesUnavailableError
# with no cache). reset_fred_circuit() re-arms it (tests).
_fred_session = None
_fred_circuit_error = None        # FredFetchError message once tripped, else None


def reset_fred_circuit() -> None:
    global _fred_circuit_error
    _fred_circuit_error = None


def fred_circuit_open() -> bool:
    return _fred_circuit_error is not None


def _trip_fred_circuit(msg: str) -> FredFetchError:
    """Open the circuit breaker (one WARNING) and return the error to raise."""
    global _fred_circuit_error
    _fred_circuit_error = msg
    logger.warning("%s — circuit breaker open: skipping all remaining FRED series "
                   "for this run", msg)
    return FredFetchError(msg)


def _get_fred_session() -> requests.Session:
    global _fred_session
    if _fred_session is None:
        _fred_session = requests.Session()
        # No environment-derived request state: trust_env=False stops requests
        # from reading ~/.netrc (Authorization header) and *_PROXY / CA-bundle
        # env vars. Default headers are left as requests sets them (default
        # User-Agent); nothing is added.
        _fred_session.trust_env = False
    return _fred_session


class RequestDeadlineError(requests.Timeout):
    """A request exceeded its total wall-clock deadline (e.g. a slow trickle).
    Subclass of requests.Timeout, so callers treat it as a failed attempt."""


def _get_bounded(get, url, params, timeout, deadline_s, label):
    """
    GET with a total wall-clock deadline that also caps a slow trickle.

    `timeout` (connect / per-read) only fires when NO data arrives for that
    long, so a server sending a few bytes at a time could keep a request open
    indefinitely. Here the body is streamed with read1() (returns after a
    single socket read, i.e. as soon as any data arrives) and the deadline is
    checked between reads; worst case ≈ deadline_s + timeout. Raises
    RequestDeadlineError (a requests.Timeout) on expiry; read errors are
    re-raised as requests.ConnectionError / requests.Timeout. Non-200 bodies
    are not read. Accept-Encoding: identity keeps read1() byte-exact.
    """
    t0 = time.monotonic()
    resp = get(url, params=params, timeout=timeout, stream=True,
               headers={'Accept-Encoding': 'identity'})
    raw = getattr(resp, 'raw', None)
    if resp.status_code != 200 or raw is None or not hasattr(raw, 'read1'):
        if raw is not None and hasattr(raw, 'read1'):
            resp._content = b''
            resp.close()
        return resp
    chunks, n = [], 0
    try:
        while True:
            elapsed = time.monotonic() - t0
            if elapsed > deadline_s:
                raise RequestDeadlineError(
                    f"{label}: exceeded total deadline {deadline_s}s "
                    f"({n} bytes in {elapsed:.0f}s)")
            try:
                chunk = raw.read1(65536)
            except urllib3.exceptions.ReadTimeoutError as e:
                raise requests.Timeout(f"read timeout: {e}") from None
            except (urllib3.exceptions.HTTPError, http.client.HTTPException, OSError) as e:
                raise requests.ConnectionError(f"{type(e).__name__}: {e}") from None
            if not chunk:
                break
            chunks.append(chunk)
            n += len(chunk)
    finally:
        resp.close()
    resp._content = b''.join(chunks)
    resp._content_consumed = True
    return resp


def _redact(text: str, key) -> str:
    return text.replace(key, '***') if key else text


def _fred_get(url: str, params: dict, series_id: str, api_key=None) -> requests.Response:
    """GET with retries. Retries HTTP 403/429/5xx and connection/timeout errors
    up to config.FRED_MAX_ATTEMPTS attempts, waiting config.FRED_RETRY_WAITS_S.
    Raises FredFetchError (key-free message, no chained exception); a final
    failure trips the circuit breaker, and while it is open this raises at
    once without a request."""
    if _fred_circuit_error is not None:
        raise FredFetchError(f"FRED {series_id}: skipped — circuit breaker open "
                             f"({_fred_circuit_error})")
    session = _get_fred_session()
    attempts = config.FRED_MAX_ATTEMPTS
    last = ''
    for attempt in range(1, attempts + 1):
        retryable = False
        try:
            resp = _get_bounded(session.get, url, params, config.FRED_TIMEOUT_S,
                                config.FRED_REQUEST_DEADLINE_S, f"FRED {series_id}")
            status = resp.status_code
            if status == 200:
                return resp
            last = f"HTTP {status}"
            retryable = status in config.FRED_RETRY_STATUS or 500 <= status < 600
        except (requests.ConnectionError, requests.Timeout) as e:
            last = f"{type(e).__name__}: {_redact(str(e), api_key)}"
            retryable = True
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {_redact(str(e), api_key)}"
        if not retryable or attempt == attempts:
            break
        wait = config.FRED_RETRY_WAITS_S[attempt - 1]
        logger.info("FRED %s: attempt %d/%d failed (%s) — retrying in %ss",
                    series_id, attempt, attempts, last, wait)
        time.sleep(wait)
    raise _trip_fred_circuit(
        f"FRED {series_id}: failed after {attempt} attempt(s) — last error: {last}")


def _fetch_fred_series(series_id: str, start_date: str, end_date: str) -> pd.Series:
    """One FRED series as a decimal Series indexed by Date. Uses the official
    API (api.stlouisfed.org, JSON) if env FRED_API_KEY is set, else
    fredgraph.csv with cosd=. Both return the same shape."""
    import os
    api_key = os.environ.get('FRED_API_KEY') or None
    if api_key:
        params = {'series_id': series_id, 'api_key': api_key, 'file_type': 'json'}
        if start_date:
            params['observation_start'] = pd.Timestamp(start_date).strftime('%Y-%m-%d')
        resp = _fred_get(_FRED_API_URL, params, series_id, api_key)
        try:
            obs = resp.json()['observations']
        except (ValueError, KeyError, TypeError):
            raise _trip_fred_circuit(f"FRED {series_id}: API response is not valid "
                                     f"observations JSON") from None
        df = pd.DataFrame(obs, columns=['date', 'value']).rename(columns={'date': 'Date'})
    else:
        params = {'cosd': pd.Timestamp(start_date).strftime('%Y-%m-%d')} if start_date else None
        resp = _fred_get(_FRED_BASE + series_id, params, series_id)
        try:
            df = pd.read_csv(io.StringIO(resp.text))
        except Exception:
            df = pd.DataFrame()
        if df.shape[1] != 2 or not str(df.columns[0]).lower().endswith('date'):
            # e.g. a CDN block page served with HTTP 200
            raise _trip_fred_circuit(f"FRED {series_id}: response is not a FRED CSV "
                                     f"(content-type {resp.headers.get('content-type')})")
        df.columns = ['Date', 'value']
    df['Date']  = pd.to_datetime(df['Date'])
    df['value'] = pd.to_numeric(df['value'], errors='coerce') / 100.0  # pct → decimal
    df = df.set_index('Date')['value'].sort_index()
    if start_date:
        df = df.loc[pd.Timestamp(start_date):]
    if end_date:
        df = df.loc[:pd.Timestamp(end_date)]
    return df


def _fetch_rates_fred(start_date: str, end_date: str) -> pd.DataFrame:
    frames = {}
    for i, (tenor, series_id) in enumerate(_FRED_SERIES.items()):
        if i:
            time.sleep(config.FRED_SERIES_GAP_S)       # pace series requests
        frames[tenor] = _fetch_fred_series(series_id, start_date, end_date)
    df = pd.DataFrame(frames).dropna(how='all')
    df = df.reset_index().rename(columns={'index': 'Date'})
    # SOFR: not yet fetched from FRED — placeholder NaN column.
    # Add SOFR fetch here when needed (FRED series: SOFR).
    df['SOFR'] = float('nan')
    # Forward fill FedFunds and SOFR for holidays and weekends where
    # FRED does not publish values (e.g. Fed Funds not published on
    # bank holidays). Use previous business day's value.
    # limit_area='inside' (Sprint H2): only gaps BETWEEN published values are
    # filled here. Trailing NaNs after the last published value (EFFR/SOFR for
    # day T publish the next morning) are filled by fill_recent_gaps(), limited
    # to config.MAX_RATE_FFILL_BDAYS business days.
    df['FedFunds'] = df['FedFunds'].ffill(limit_area='inside')
    df['SOFR']     = df['SOFR'].ffill(limit_area='inside')
    cols = ['Date', 'FedFunds', 'SOFR',
            '1Mo', '3Mo', '6Mo', '1Yr', '2Yr', '3Yr', '5Yr', '7Yr', '10Yr', '30Yr']
    df = df[cols].sort_values('Date').reset_index(drop=True)
    # Rows are dropped only when the curve is missing (no 1Mo), never because
    # FedFunds/SOFR lag. Published FedFunds values on dates FRED has no curve
    # for yet are kept (last ~120 days) so fill_recent_gaps() can attach them
    # to Treasury-sourced rows. Stored as a plain dict to keep attrs cheap.
    recent = df.loc[df['Date'] >= df['Date'].max() - pd.Timedelta(days=120)]
    raw_rates = {
        col: {d: v for d, v in zip(recent['Date'], recent[col]) if pd.notna(v)}
        for col in ('FedFunds', 'SOFR')
    }
    df = df.dropna(subset=['1Mo'])
    df.attrs['fred_raw_rates'] = raw_rates
    return df


def FetchRates(
    start_date: str = None,
    end_date: str = None,
    mode: str = 'EOD'
) -> pd.DataFrame:
    """
    Fetch Treasury yield curve data from Federal Reserve via OpenBB.

    Parameters
    ----------
    start_date : str, optional
        Start date in 'YYYY-MM-DD' format (None = full FRED history; the
        pipeline passes config.RATES_START_DATE).
    end_date : str, optional
        End date in 'YYYY-MM-DD' format. Defaults to today.
    mode : str
        Data mode — 'EOD', 'intraday', or '5day'.
        Only 'EOD' is implemented; intraday deferred to Sprint 4.

    Returns
    -------
    pd.DataFrame
        Columns: Date, FedFunds, SOFR, 1Mo, 3Mo, 6Mo, 1Yr, 2Yr, 3Yr,
                 5Yr, 7Yr, 10Yr, 30Yr
        Sorted ascending by Date. Weekends and holidays dropped.
        SOFR forward-filled for missing days.

    Raises
    ------
    NotImplementedError
        If mode is not 'EOD'.
    ValueError
        If the fetched DataFrame is empty.
    """
    if mode != 'EOD':
        raise NotImplementedError(
            f"mode='{mode}' is not yet implemented. "
            f"Intraday feed via IBKR is deferred to Sprint 4. "
            f"Use mode='EOD' for now."
        )

    # Default dates
    if end_date is None:
        end_date = dt.datetime.today().strftime('%Y-%m-%d')

    # ── OpenBB (commented out — FRED is the active data source) ──────────────
    # OpenBB code retained for reference. To re-enable, uncomment the block
    # below and comment out the _fetch_rates_fred() call.
    # Note: OpenBB requires the fixedincome extension and federal_reserve
    # provider to be installed and configured.
    # See live trading task log — replace with Bloomberg/Refinitiv in production.
    #
    # rates_data = None
    # try:
    #     from openbb import obb
    #     if not hasattr(obb, 'fixedincome'):
    #         raise ImportError("openbb fixedincome extension not loaded")
    #
    #     treasury_data = obb.fixedincome.government.treasury_rates(
    #         start_date=start_date,
    #         end_date=end_date,
    #         provider='federal_reserve'
    #     ).to_df()
    #
    #     fed_funds = obb.fixedincome.rate.effr(
    #         start_date=start_date,
    #         end_date=end_date,
    #         provider='federal_reserve'
    #     ).to_df()[['rate']].rename(columns={'rate': 'FedFunds'})
    #
    #     sofr_data = obb.fixedincome.rate.sofr(
    #         start_date=start_date,
    #         end_date=end_date,
    #         provider='federal_reserve'
    #     ).to_df()[['rate']].rename(columns={'rate': 'SOFR'})
    #
    #     rates_data = treasury_data.join([fed_funds, sofr_data], how='outer')
    #     rates_data = rates_data.rename_axis('Date').reset_index()
    #     rates_data.rename(columns={
    #         'month_1': '1Mo', 'month_2': '2Mo', 'month_3': '3Mo', 'month_6': '6Mo',
    #         'year_1':  '1Yr', 'year_2':  '2Yr', 'year_3':  '3Yr',
    #         'year_5':  '5Yr', 'year_7':  '7Yr', 'year_10': '10Yr', 'year_30': '30Yr'
    #     }, inplace=True)
    #     cols = ['Date', 'FedFunds', 'SOFR',
    #             '1Mo', '3Mo', '6Mo', '1Yr', '2Yr', '3Yr', '5Yr', '7Yr', '10Yr', '30Yr']
    #     rates_data = rates_data[cols].sort_values('Date').reset_index(drop=True)
    #     rates_data = rates_data.dropna(subset=['1Mo'])   # curve missing only — never drop on FedFunds/SOFR lag
    #     rates_data['SOFR'] = rates_data['SOFR'].ffill()
    #     print("  [FetchRates] source: OpenBB / federal_reserve")
    #
    # except Exception as obb_err:
    #     print(f"  [FetchRates] OpenBB unavailable ({obb_err}); using FRED direct CSV")
    #     rates_data = _fetch_rates_fred(start_date, end_date)
    #     print("  [FetchRates] source: FRED direct CSV")

    # ── FRED direct CSV (active data source) ─────────────────────────────────
    rates_data = _fetch_rates_fred(start_date, end_date)
    print("  [FetchRates] source: FRED direct CSV")

    # ── Validate ──────────────────────────────────────────────────────────────
    if rates_data is None or rates_data.empty:
        raise ValueError(
            f"FetchRates returned empty DataFrame for "
            f"start_date={start_date}, end_date={end_date}, mode={mode}"
        )

    return rates_data


# ============================================================================
# Treasury.gov gap-fill (Sprint H1)
# ============================================================================
# FRED stays the primary source. FRED republishes the Treasury par yield curve
# (DGS* series) with a lag of about one business day, so the most recent
# date(s) are often missing at EOD run time. fill_recent_gaps() fills ONLY the
# missing dates/cells from the Treasury.gov Daily Par Yield Curve CSV.
#
# A non-NaN FRED value is never overwritten. Since Sprint H3 the result is
# persisted by data/rates_cache.py: cached 'treasury' cells are kept (Treasury
# yields are final, validated against FRED once it publishes); 'ffill' cells
# are replaced as soon as FRED has a real value.
# ============================================================================

_ET = ZoneInfo('America/New_York')


class StaleDataError(RuntimeError):
    """Raised by fill_recent_gaps() when data is stale and action is 'abort'."""


def _bond_market_holidays(start, end) -> np.ndarray:
    """US federal holidays + Good Friday, as datetime64[D] for np.busday_*.

    Approximates the SIFMA bond-market calendar. It is used only to decide
    which date is EXPECTED to be the latest (staleness guard); it is never
    used to drop data — any weekday Treasury publishes is accepted.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar, GoodFriday
    hol = USFederalHolidayCalendar().holidays(start, end).union(
        GoodFriday.dates(start, end)
    )
    return hol.values.astype('datetime64[D]')


def expected_last_business_day(now=None, end_date=None) -> pd.Timestamp:
    """
    Last business day whose Treasury curve should already be published.

    Last business day on or before today (np.busday_offset, roll='backward').
    If run before config.TREASURY_PUBLISH_HOUR_ET (16:00 ET) on a business
    day, the prior business day is used instead. If end_date is given, the
    result is capped at the last business day on or before end_date.

    Parameters
    ----------
    now : datetime, optional
        Override for the current time (tests). Naive values are taken as ET.
    end_date : str or Timestamp, optional
        Pipeline end date, if the run is not up to today.
    """
    if now is None:
        now_et = dt.datetime.now(_ET)
    elif now.tzinfo is None:
        now_et = now.replace(tzinfo=_ET)
    else:
        now_et = now.astimezone(_ET)

    first_year = now_et.year - 1
    if end_date is not None:
        first_year = min(first_year, pd.Timestamp(end_date).year - 1)
    hol = _bond_market_holidays(f'{first_year}-01-01', f'{now_et.year + 1}-12-31')

    today = np.datetime64(now_et.date(), 'D')
    expected = np.busday_offset(today, 0, roll='backward', holidays=hol)
    if expected == today and now_et.hour < config.TREASURY_PUBLISH_HOUR_ET:
        expected = np.busday_offset(today, -1, roll='backward', holidays=hol)

    if end_date is not None:
        cap = np.busday_offset(
            np.datetime64(pd.Timestamp(end_date).date(), 'D'), 0,
            roll='backward', holidays=hol,
        )
        expected = min(expected, cap)
    return pd.Timestamp(expected)


def _download_treasury_year(year: int):
    """Download one calendar year of the Treasury par curve CSV.

    TREASURY_MAX_ATTEMPTS attempts, TREASURY_TIMEOUT_S timeout each,
    exponential backoff (2s, 4s, ...). Returns the raw DataFrame, or None.
    """
    url = config.TREASURY_CSV_URL_TEMPLATE.format(year=year)
    n = config.TREASURY_MAX_ATTEMPTS
    for attempt in range(1, n + 1):
        try:
            resp = _get_bounded(requests.get, url, None, config.TREASURY_TIMEOUT_S,
                                config.TREASURY_REQUEST_DEADLINE_S, f"Treasury CSV {year}")
            resp.raise_for_status()
            raw = pd.read_csv(io.StringIO(resp.text))
            # Guard against HTML error pages served with HTTP 200
            needed = ['Date'] + list(config.TREASURY_TENOR_MAP)
            absent = [c for c in needed if c not in raw.columns]
            if absent:
                raise ValueError(f"unexpected CSV format — missing columns {absent}")
            return raw
        except Exception as e:
            logger.warning("Treasury CSV %d: attempt %d/%d failed: %s",
                           year, attempt, n, e)
            if attempt < n:
                time.sleep(2 ** attempt)
    return None


def fetch_treasury_gap(missing_dates, years=None) -> pd.DataFrame:
    """
    Fetch Treasury.gov Daily Par Yield Curve rows for the requested dates.

    Parameters
    ----------
    missing_dates : iterable of date-like
        Dates to return.
    years : iterable of int, optional
        Calendar years to download. Default: the years of missing_dates
        (two years when the dates span New Year).

    Returns
    -------
    pd.DataFrame
        Index: Date (DatetimeIndex). Columns: config.TENORS order
        (1Mo ... 30Yr), DECIMAL units (same as FRED: 0.0447 = 4.47%).
        Only rows for requested dates that Treasury published. Columns
        1.5 Month, 2 Mo, 4 Mo, 20 Yr are dropped. Never raises: on any
        failure a warning is logged and an empty frame is returned.
    """
    tenors = list(config.TREASURY_TENOR_MAP.values())
    empty = pd.DataFrame(
        columns=tenors, index=pd.DatetimeIndex([], name='Date'), dtype=float
    )
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(list(missing_dates))).normalize().unique()
        if len(dates) == 0:
            return empty
        if years is None:
            years = sorted(set(dates.year))

        frames = []
        for year in years:
            raw = _download_treasury_year(int(year))
            if raw is None:
                logger.warning("Treasury CSV %d unavailable — skipping year", year)
                continue
            frames.append(raw)
        if not frames:
            return empty

        raw = pd.concat(frames, ignore_index=True)
        raw['Date'] = pd.to_datetime(raw['Date'], format='%m/%d/%Y')
        out = (
            raw.set_index('Date')[list(config.TREASURY_TENOR_MAP)]
               .rename(columns=config.TREASURY_TENOR_MAP)
               .apply(pd.to_numeric, errors='coerce')
            / 100.0                                          # pct → decimal
        )
        out = out[~out.index.duplicated(keep='last')].sort_index()
        out = out[[t for t in config.TENORS if t in out.columns]]
        return out.loc[out.index.isin(dates)]
    except Exception as e:
        logger.warning("fetch_treasury_gap failed: %s", e)
        return empty


def _overlap_check(fred_df: pd.DataFrame, tre: pd.DataFrame, alert_fn) -> None:
    """Compare Treasury vs FRED on the last OVERLAP_CHECK_DAYS common dates.

    Any |diff| > OVERLAP_TOLERANCE (0.5 bp) → WARNING + alert. Never aborts.
    """
    fred = fred_df.set_index('Date')[config.TENORS]
    common = [d for d in fred.index if d in tre.index][-config.OVERLAP_CHECK_DAYS:]
    if not common:
        logger.warning("Overlap check: no dates present in both FRED and "
                       "Treasury — check skipped")
        return

    diff = (tre.loc[common, config.TENORS] - fred.loc[common]).abs()
    max_bp = float(np.nanmax(diff.values)) * config.YIELD_TO_BPS_SCALAR \
        if diff.notna().any().any() else float('nan')
    # stack() then filter: in pandas 3, stack() keeps NaN, so masking first
    # would turn every within-tolerance cell into a NaN "breach".
    cells = diff.stack()
    breaches = cells[cells > config.OVERLAP_TOLERANCE]
    dates_str = ', '.join(d.strftime('%Y-%m-%d') for d in common)

    if breaches.empty:
        logger.info("Overlap check passed (%s): max |Treasury − FRED| = %.2f bp",
                    dates_str, max_bp)
        return

    lines = [
        f"  {d.strftime('%Y-%m-%d')} {t:<5} FRED={fred.at[d, t]:.4%} "
        f"Treasury={tre.at[d, t]:.4%} diff={v * config.YIELD_TO_BPS_SCALAR:.2f} bp"
        for (d, t), v in breaches.items()
    ]
    body = (f"Treasury vs FRED differ by more than "
            f"{config.OVERLAP_TOLERANCE * config.YIELD_TO_BPS_SCALAR:.1f} bp "
            f"on overlap dates ({dates_str}):\n" + '\n'.join(lines) +
            "\n\nGap-filled values may not match FRED. Run continues.")
    logger.warning("Overlap check FAILED — %d cell(s) differ > tolerance:\n%s",
                   len(breaches), '\n'.join(lines))
    alert_fn(subject="DATA WARNING — Treasury/FRED overlap mismatch", body=body)


def _merge_window(fred_df: pd.DataFrame, tre: pd.DataFrame,
                  window_start: pd.Timestamp, raw_rates: dict):
    """
    Per-cell merge of FRED and Treasury for dates >= window_start.

    Rows before window_start are returned untouched. Inside the window:
      1. FRED first — a non-NaN FRED value is never overwritten.
      2. Treasury second — every NaN FRED tenor is filled from Treasury.
      3. Trading day = FRED OR Treasury has a curve for the date. Weekdays in
         neither source are not created.
      4. Single-tenor ffill (last resort) from the previous trading date, only
         if that value is real (FRED/Treasury, not itself ffilled) and at most
         MAX_FFILL_TENORS_PER_DATE tenors on the date need it.
      5. Otherwise the date is treated as missing: not created, or — for a FRED
         row — removed, so the staleness guard sees it. A whole curve is never
         forward-filled.
    FedFunds/SOFR are taken from FRED; on Treasury-only dates, from FRED's
    published values for that date if any (raw_rates), else left NaN for
    _fill_rates().

    Returns (df, treasury_cells, ffilled_cells, dropped_dates).
    """
    tenors = config.TENORS
    max_ff = config.MAX_FFILL_TENORS_PER_DATE
    in_win = fred_df['Date'] >= window_start
    base, win = fred_df.loc[~in_win], fred_df.loc[in_win]

    fred_rows = {d: (label, row) for label, d, row in
                 zip(win.index, win['Date'], win.to_dict('records'))}
    tre_win = tre.loc[tre.index >= window_start] if len(tre) else tre
    trading = sorted(set(fred_rows) | set(tre_win.index))           # rule 3

    # previous trading date's values: value if real, None if NaN/ffilled
    prev_real = {t: None for t in tenors}
    if len(base):
        last = base.iloc[-1]
        prev_real = {t: (last[t] if pd.notna(last[t]) else None) for t in tenors}

    treasury_cells, ffilled_cells, dropped = {}, {}, []
    kept = []                                                        # (label|None, row)
    for d in trading:
        label, row = fred_rows.get(d, (None, None))
        if row is None:
            row = {'Date': d, 'FedFunds': raw_rates.get('FedFunds', {}).get(d, np.nan),
                   'SOFR': raw_rates.get('SOFR', {}).get(d, np.nan),
                   **{t: np.nan for t in tenors}}
        else:
            row = dict(row)

        # rule 2: Treasury fills NaN FRED cells only
        from_tre = []
        if d in tre_win.index:
            for t in tenors:
                if pd.isna(row[t]) and pd.notna(tre_win.at[d, t]):
                    row[t] = float(tre_win.at[d, t])
                    from_tre.append(t)

        missing = [t for t in tenors if pd.isna(row[t])]
        src = 'FRED' if label is not None else 'Treasury'
        if len(missing) > max_ff:                                    # rule 5
            logger.warning("Gap-fill: %s (%s row) still missing %d tenors %s after "
                           "Treasury (> MAX_FFILL_TENORS_PER_DATE=%d) — date treated "
                           "as missing, whole curve NOT forward-filled",
                           d.date(), src, len(missing), missing, max_ff)
            dropped.append(d)
            continue
        not_real = [t for t in missing if prev_real[t] is None]
        if not_real:                                                 # rule 4 precondition
            logger.warning("Gap-fill: %s missing %s; previous trading date value for "
                           "%s is not real (NaN or itself ffilled) — date treated as "
                           "missing", d.date(), missing, not_real)
            dropped.append(d)
            continue
        for t in missing:                                            # rule 4
            row[t] = prev_real[t]
            logger.warning("Gap-fill: %s %s missing in FRED and Treasury — "
                           "forward-filled 1 day from previous trading date (%.4f)",
                           d.date(), t, row[t])
        if missing:
            ffilled_cells[d] = missing
        if from_tre:
            treasury_cells[d] = from_tre
            if label is None:
                logger.info("Gap-fill: added %s from Treasury — tenors: %s",
                            d.date(), ', '.join(from_tre))
            else:
                logger.info("Gap-fill: %s FRED NaN tenors filled from Treasury: %s",
                            d.date(), ', '.join(from_tre))
        prev_real = {t: (None if t in missing else row[t]) for t in tenors}
        kept.append((label, row))

    # Assemble: base rows untouched; kept FRED rows keep their index labels;
    # new rows continue the integer index.
    next_label = (fred_df.index.max() + 1) if len(fred_df) else 0
    labels, records = [], []
    for label, row in kept:
        if label is None:
            label, next_label = next_label, next_label + 1
        labels.append(label)
        records.append({c: row[c] for c in fred_df.columns})
    win_out = pd.DataFrame(records, index=labels, columns=fred_df.columns)
    if len(win_out):
        win_out['Date'] = win_out['Date'].astype(fred_df['Date'].dtype)
        for c in fred_df.columns:
            if c != 'Date':
                win_out[c] = win_out[c].astype(fred_df[c].dtype)
    out = pd.concat([base, win_out]) if len(win_out) else base.copy()
    return out.sort_values('Date'), treasury_cells, ffilled_cells, dropped


def _fill_rates(df: pd.DataFrame, window_start: pd.Timestamp, hol) -> dict:
    """
    Rule 6: forward-fill FedFunds/SOFR at most MAX_RATE_FFILL_BDAYS business
    days beyond their last published value, inside the window only (in place).
    Returns {'FedFunds': ['YYYY-MM-DD', ...], 'SOFR': [...]}.
    """
    limit = config.MAX_RATE_FFILL_BDAYS
    filled = {}
    left_nan = {}                       # col -> [dates left NaN ('missing')]
    win_labels = df.index[df['Date'] >= window_start]
    for col in ('FedFunds', 'SOFR'):
        filled[col] = []
        left_nan[col] = []
        if df[col].isna().all():
            logger.info("Rates fill: %s has no published values (placeholder "
                        "column) — not filled", col)
            continue
        before = df.loc[(df['Date'] < window_start) & df[col].notna()]
        last_val = before[col].iloc[-1] if len(before) else None
        last_date = before['Date'].iloc[-1] if len(before) else None
        for lab in win_labels:
            d, v = df.at[lab, 'Date'], df.at[lab, col]
            if pd.notna(v):
                last_val, last_date = v, d
                continue
            if last_date is None:
                left_nan[col].append(d)
                logger.debug("Rates fill: %s %s NaN and no earlier published "
                             "value — left NaN", d.date(), col)
                continue
            gap = int(np.busday_count(last_date.date(), d.date(), holidays=hol))
            if gap <= limit:
                df.at[lab, col] = last_val
                filled[col].append(d.strftime('%Y-%m-%d'))
                logger.debug("Rates fill: %s %s forward-filled from %s (%d business "
                             "day(s) beyond last published, limit %d) = %.4f",
                             d.date(), col, last_date.date(), gap, limit, last_val)
            else:
                left_nan[col].append(d)
                logger.debug("Rates fill: %s %s NaN — %d business days beyond last "
                             "published %s exceeds MAX_RATE_FFILL_BDAYS=%d; left NaN",
                             d.date(), col, gap, last_date.date(), limit)

    # One summary line per run (per-date detail at DEBUG): WARNING if any date
    # was left NaN ('missing'), else INFO.
    parts = []
    for col in filled:
        nf, nm = len(filled[col]), len(left_nan[col])
        if nf + nm == 0:
            continue
        ds = sorted([pd.Timestamp(x) for x in filled[col]] + left_nan[col])
        parts.append(f"{col}: {nf + nm} date(s) {ds[0].date()} → {ds[-1].date()} — "
                     f"{nf} forward-filled (≤ {limit} bdays), {nm} left NaN ('missing')")
    if parts:
        any_missing = any(left_nan.values())
        (logger.warning if any_missing else logger.info)(
            "Rates fill (MAX_RATE_FFILL_BDAYS=%d): %s", limit, '; '.join(parts))
    return filled


def gapfill_window(data_last: pd.Timestamp, end_date=None, now=None):
    """
    (expected_last, window_start, holidays) used by fill_recent_gaps().

    window_start = GAPFILL_LOOKBACK_BDAYS business days ending at expected_last,
    moved back to data_last + 1 day if the data ends earlier.
    """
    expected_last = expected_last_business_day(now=now, end_date=end_date)
    data_last = pd.Timestamp(data_last)
    hol = _bond_market_holidays(f'{min(data_last.year, expected_last.year) - 1}-01-01',
                                f'{expected_last.year + 1}-12-31')
    window_start = pd.Timestamp(np.busday_offset(
        np.datetime64(expected_last.date(), 'D'),
        -(config.GAPFILL_LOOKBACK_BDAYS - 1), roll='backward', holidays=hol))
    window_start = min(window_start, data_last + pd.Timedelta(days=1))
    return expected_last, window_start, hol


def fill_recent_gaps(
    rates_df: pd.DataFrame,
    end_date=None,
    stale_data_action: str = None,
    alert_fn=None,
    now=None,
) -> pd.DataFrame:
    """
    FRED → Treasury → limited ffill, per cell, over the recent window.

    Window = config.GAPFILL_LOOKBACK_BDAYS business days ending at
    expected_last (expected_last_business_day: last business day, prior
    business day if before 16:00 ET), extended back to FRED's last date + 1
    if FRED is further behind. Rows before the window are never modified.

    Rules (see _merge_window / _fill_rates):
      1. FRED first: non-NaN FRED values are never overwritten.
      2. Treasury second: every NaN FRED tenor in the window is filled.
      3. Trading day = FRED or Treasury has a curve; others are not created.
      4. Single-tenor 1-day ffill from a real previous value, at most
         MAX_FFILL_TENORS_PER_DATE tenors per date → WARNING per cell + alert,
         attrs['ffilled_cells'].
      5. Never ffill a whole curve: more missing tenors → date treated as
         missing (staleness guard handles it).
      6. FedFunds/SOFR ffill ≤ MAX_RATE_FFILL_BDAYS business days beyond last
         published value → attrs['ffilled_rates']; beyond → NaN + WARNING.

    Treasury is downloaded only if the window has a non-holiday weekday absent
    from FRED, or a NaN tenor in a FRED row; otherwise no network call.
    Overlap check (Treasury vs FRED, last OVERLAP_CHECK_DAYS common dates,
    > 0.5 bp → WARNING + alert) as in Sprint H1. Staleness guard: 'abort'
    retries STALE_RETRY_ATTEMPTS × STALE_RETRY_WAIT_S, then alert + ERROR +
    StaleDataError; 'warn' skips the retries, logs ERROR + alert, continues.
    FRED rows removed by rule 5 → WARNING + one alert.

    Non-NaN input values (FRED, or cached cells when called from
    data/rates_cache.py) are never overwritten.

    attrs on the result:
      source_treasury_dates : [Timestamp]       dates with ≥1 Treasury cell
      source_treasury_cells : {'YYYY-MM-DD': [tenors]}
      ffilled_cells         : {'YYYY-MM-DD': [tenors]}   rule 4
      ffilled_rates         : {'FedFunds': [dates], 'SOFR': [dates]}  rule 6
    """
    action = stale_data_action or config.STALE_DATA_ACTION
    if action not in ('warn', 'abort'):
        raise ValueError(f"stale_data_action must be 'warn' or 'abort', got {action!r}")
    if alert_fn is None:
        from utils.pipeline import send_alert as alert_fn   # lazy: avoids import cycle

    raw_rates = rates_df.attrs.get('fred_raw_rates', {}) or {}
    fred_df = rates_df.copy()
    fred_df.attrs = {}
    fred_df['Date'] = pd.to_datetime(fred_df['Date'])
    tenors = config.TENORS

    fred_last = pd.Timestamp(fred_df['Date'].max())
    expected_last, window_start, hol = gapfill_window(fred_last, end_date=end_date, now=now)

    win = fred_df.loc[fred_df['Date'] >= window_start]
    fred_dates = set(win['Date'])
    weekdays = list(pd.bdate_range(window_start, expected_last))
    hol_set = set(pd.DatetimeIndex(hol.astype('datetime64[ns]')))
    absent = [d for d in weekdays if d not in fred_dates and d not in hol_set]
    nan_cells = {d.strftime('%Y-%m-%d'): [t for t in tenors if pd.isna(r[t])]
                 for d, r in zip(win['Date'], win.to_dict('records'))
                 if any(pd.isna(r[t]) for t in tenors)}

    logger.info("Gap-fill: window %s → %s (%d bdays); FRED last date %s; "
                "weekdays absent from FRED (excl. holidays): %s; FRED NaN cells: %s",
                window_start.date(), expected_last.date(),
                config.GAPFILL_LOOKBACK_BDAYS, fred_last.date(),
                [d.strftime('%Y-%m-%d') for d in absent] or 'none',
                nan_cells or 'none')

    tre = pd.DataFrame(columns=tenors, index=pd.DatetimeIndex([], name='Date'), dtype=float)
    if absent or nan_cells:
        tre = fetch_treasury_gap(weekdays)
        if tre.empty:
            logger.warning("Gap-fill: Treasury returned no data")
        else:
            _overlap_check(fred_df, tre, alert_fn)
    else:
        logger.info("Gap-fill: no gaps — no Treasury call")

    df, tre_cells, ff_cells, dropped = _merge_window(fred_df, tre, window_start, raw_rates)

    # ── Staleness guard ───────────────────────────────────────────────────────
    # Retries (STALE_RETRY_ATTEMPTS × STALE_RETRY_WAIT_S) only in 'abort' mode;
    # 'warn' (historical runs) logs the ERROR + alert immediately, no waits.
    current_last = pd.Timestamp(df['Date'].max())
    attempt = 0
    max_attempts = config.STALE_RETRY_ATTEMPTS if action == 'abort' else 0
    while current_last < expected_last and attempt < max_attempts:
        attempt += 1
        logger.warning("Stale data: last date %s < expected %s — retrying "
                       "Treasury in %ds (%d/%d)", current_last.date(),
                       expected_last.date(), config.STALE_RETRY_WAIT_S,
                       attempt, config.STALE_RETRY_ATTEMPTS)
        time.sleep(config.STALE_RETRY_WAIT_S)
        retry = fetch_treasury_gap(pd.bdate_range(current_last + pd.Timedelta(days=1),
                                                  expected_last))
        if not retry.empty:
            tre = retry.combine_first(tre) if len(tre) else retry
            df, tre_cells, ff_cells, dropped = _merge_window(
                fred_df, tre, window_start, raw_rates)
        current_last = pd.Timestamp(df['Date'].max())

    if current_last < expected_last:
        msg = (f"Rates data is STALE: last available date {current_last.date()} "
               f"is before the expected last business day {expected_last.date()} "
               f"(FRED last date {fred_last.date()}; Treasury gap-fill and "
               f"{attempt} retries did not supply a usable curve"
               + (f"; dates treated as missing: "
                  f"{', '.join(d.strftime('%Y-%m-%d') for d in dropped)}" if dropped else "")
               + f"). stale_data_action='{action}'.")
        logger.error(msg)
        alert_fn(subject="STALE DATA — rates not up to date", body=msg)
        if action == 'abort':
            raise StaleDataError(msg)
        logger.warning("Continuing with stale data (stale_data_action='warn')")

    # Rule 5 removed FRED rows: WARNING already logged per date in _merge_window;
    # alert once here (after the final merge, not per retry).
    removed_fred = sorted(d for d in dropped if d in fred_dates)
    if removed_fred:
        lines = [f"  {d.date()}" for d in removed_fred]
        logger.warning("Gap-fill: %d FRED row(s) removed — curve incomplete after "
                       "Treasury and limited ffill: %s", len(removed_fred),
                       ', '.join(str(d.date()) for d in removed_fred))
        alert_fn(subject="DATA WARNING — FRED row(s) removed (incomplete curve)",
                 body="FRED rows in the gap-fill window still missing more than "
                      f"MAX_FFILL_TENORS_PER_DATE={config.MAX_FFILL_TENORS_PER_DATE} "
                      "tenors (or a missing tenor with no real previous value) after "
                      "Treasury fill; treated as missing:\n" + '\n'.join(lines))

    if ff_cells:
        lines = [f"  {d.date()}: {', '.join(ts)}" for d, ts in sorted(ff_cells.items())]
        alert_fn(subject="DATA WARNING — tenor(s) forward-filled",
                 body="Missing in both FRED and Treasury; forward-filled 1 day from "
                      "the previous trading date:\n" + '\n'.join(lines))

    # ── Rule 6: FedFunds / SOFR limited ffill ─────────────────────────────────
    ffilled_rates = _fill_rates(df, window_start, hol)

    df.attrs['source_treasury_dates'] = sorted(tre_cells)
    df.attrs['source_treasury_cells'] = {
        d.strftime('%Y-%m-%d'): ts for d, ts in sorted(tre_cells.items())}
    df.attrs['ffilled_cells'] = {
        d.strftime('%Y-%m-%d'): ts for d, ts in sorted(ff_cells.items())}
    df.attrs['ffilled_rates'] = ffilled_rates
    logger.info("Gap-fill complete: last date %s | Treasury dates: %s | "
                "ffilled cells: %s | ffilled rates: %s",
                current_last.date(),
                ', '.join(df.attrs['source_treasury_cells']) or 'none',
                df.attrs['ffilled_cells'] or 'none',
                {k: v for k, v in ffilled_rates.items() if v} or 'none')
    return df
