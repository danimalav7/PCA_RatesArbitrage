# ============================================================================
# data/fetch_rates.py — Treasury yield curve data fetcher
# ============================================================================
# EOD rates sources (Sprint H5): Treasury.gov Daily Par Yield Curve CSV for
# the 10 tenors and NY Fed EFFR for FedFunds are primary; FRED (DGS*, DFF) is
# the fallback for cells they cannot supply and the cross-check for Treasury.
# See assemble_rates() / apply_window_rules(); persisted by data/rates_cache.py.
# FetchRates() (FRED only) is kept for reference / non-pipeline use.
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
    # day T publish the next morning) are filled by the H2 window rules,
    # limited to config.MAX_RATE_FFILL_BDAYS business days.
    df['FedFunds'] = df['FedFunds'].ffill(limit_area='inside')
    df['SOFR']     = df['SOFR'].ffill(limit_area='inside')
    cols = ['Date', 'FedFunds', 'SOFR',
            '1Mo', '3Mo', '6Mo', '1Yr', '2Yr', '3Yr', '5Yr', '7Yr', '10Yr', '30Yr']
    df = df[cols].sort_values('Date').reset_index(drop=True)
    # Rows are dropped only when the curve is missing (no 1Mo), never because
    # FedFunds/SOFR lag. Published FedFunds values on dates FRED has no curve
    # for yet are kept (last ~120 days) in attrs['fred_raw_rates'] (legacy
    # FetchRates() output). Stored as a plain dict to keep attrs cheap.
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
# Source order (Sprint H5)
# ============================================================================
#   10 tenors : Treasury.gov Daily Par Yield Curve CSV (primary) → FRED DGS*
#               only for dates/cells Treasury cannot supply.
#   FedFunds  : NY Fed EFFR (Markets Data API, primary) → FRED DFF fallback.
#   Then the H2 window rules: single-tenor 1-day ffill (≤ MAX_FFILL_TENORS_PER_DATE),
#   never a whole curve; FedFunds/SOFR ffill ≤ MAX_RATE_FFILL_BDAYS; staleness
#   guard (Treasury re-tried).
# A day is a trading day if Treasury or FRED has a curve for it. Treasury is
# cross-checked against FRED on every date both have in this run's FRED fetch:
# > OVERLAP_TOLERANCE → Treasury kept, one WARNING + one alert.
# Cell labels: 'treasury' | 'nyfed' | 'fred' | 'ffill' | 'missing' (NaN),
# persisted by data/rates_cache.py (H3 cache rules).
# ============================================================================

_ET = ZoneInfo('America/New_York')


class StaleDataError(RuntimeError):
    """Raised by apply_window_rules() when data is stale and action is 'abort'."""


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
    If run before config.TREASURY_PUBLISH_HOUR_ET (18:00 ET) on a business
    day, the prior business day is used instead (assemble_rates() still uses
    today's curve if Treasury has already posted it: see early_today()). If
    end_date is given, the result is capped at the last business day on or
    before end_date.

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


def early_today(now=None, end_date=None):
    """
    Today (ET) if it is a business day, the run is before
    config.TREASURY_PUBLISH_HOUR_ET and end_date (if given) does not exclude
    it — i.e. a date whose Treasury curve is not expected yet but is used if
    already posted. Otherwise None.
    """
    if now is None:
        now_et = dt.datetime.now(_ET)
    elif now.tzinfo is None:
        now_et = now.replace(tzinfo=_ET)
    else:
        now_et = now.astimezone(_ET)
    if now_et.hour >= config.TREASURY_PUBLISH_HOUR_ET:
        return None
    today = pd.Timestamp(now_et.date())
    if end_date is not None and pd.Timestamp(end_date) < today:
        return None
    hol = _bond_market_holidays(f'{today.year}-01-01', f'{today.year}-12-31')
    if not np.is_busday(np.datetime64(today.date(), 'D'), holidays=hol):
        return None
    return today


# ── Treasury.gov Daily Par Yield Curve CSV ───────────────────────────────────
_treasury_memo = {}      # year → raw CSV DataFrame | None, for one get_rates() call
_treasury_session = None


def _get_treasury_session() -> requests.Session:
    global _treasury_session
    if _treasury_session is None:
        _treasury_session = requests.Session()
        _treasury_session.trust_env = False   # no .netrc / proxy env; default headers
    return _treasury_session


def reset_treasury_memo() -> None:
    _treasury_memo.clear()


def _download_treasury_year(year: int):
    """Download one calendar year of the Treasury par curve CSV.

    TREASURY_MAX_ATTEMPTS attempts, TREASURY_TIMEOUT_S timeout and
    TREASURY_REQUEST_DEADLINE_S total deadline each, exponential backoff
    (2s, 4s, ...). Returns the raw DataFrame, or None. A tenor column absent
    from a year (no '30 Yr' before 2006: no 30-year was issued 2002-02-18 →
    2006-02-08) is not an error: those cells come from FRED.
    """
    url = config.TREASURY_CSV_URL_TEMPLATE.format(year=year)
    n = config.TREASURY_MAX_ATTEMPTS
    for attempt in range(1, n + 1):
        try:
            resp = _get_bounded(_get_treasury_session().get, url, None, config.TREASURY_TIMEOUT_S,
                                config.TREASURY_REQUEST_DEADLINE_S, f"Treasury CSV {year}")
            resp.raise_for_status()
            raw = pd.read_csv(io.StringIO(resp.text))
            # Guard against HTML error pages served with HTTP 200
            present = [c for c in config.TREASURY_TENOR_MAP if c in raw.columns]
            if 'Date' not in raw.columns or not present:
                raise ValueError(f"unexpected CSV format — columns {list(raw.columns)[:6]}")
            absent = [c for c in config.TREASURY_TENOR_MAP if c not in raw.columns]
            if absent:
                logger.info("Treasury CSV %d: no %s column (not published that year) "
                            "— FRED fallback for those cells", year, ', '.join(absent))
            return raw
        except Exception as e:
            logger.warning("Treasury CSV %d: attempt %d/%d failed: %s",
                           year, attempt, n, e)
            if attempt < n:
                time.sleep(2 ** attempt)
    return None


def _treasury_years(years, refresh: bool = False):
    """
    Treasury par curve for the given calendar years, DECIMAL, columns
    config.TENORS, indexed by Date; rows with no value at all are dropped
    (e.g. 2010-10-11, published empty). Downloads are paced
    TREASURY_YEAR_GAP_S apart and memoized for this get_rates() call
    (refresh=True re-downloads). Circuit breaker: once a year fails all
    attempts, the remaining years of this call are not tried.
    Returns (frame, failed_years). Never raises.
    """
    frames, failed, downloaded, tripped = [], [], 0, False
    for y in sorted({int(y) for y in years}):
        if y in _treasury_memo and not refresh:
            raw = _treasury_memo[y]
        elif tripped:
            raw = None
        else:
            if downloaded:
                time.sleep(config.TREASURY_YEAR_GAP_S)
            raw = _download_treasury_year(y)
            downloaded += 1
            _treasury_memo[y] = raw
            tripped = raw is None
        if raw is None:
            failed.append(y)
        else:
            frames.append(raw)
    if failed:
        logger.warning("Treasury CSV unavailable for year(s) %s%s — FRED fallback for "
                       "those dates", failed,
                       " (years after the first failure not tried: circuit breaker)"
                       if len(failed) > 1 else "")
    empty = pd.DataFrame(columns=list(config.TENORS), dtype=float,
                         index=pd.DatetimeIndex([], name='Date'))
    if not frames:
        return empty, failed
    try:
        cols = list(config.TREASURY_TENOR_MAP)
        parts = []
        for raw in frames:
            r = raw.copy()
            for c in cols:
                if c not in r.columns:
                    r[c] = np.nan
            r['Date'] = pd.to_datetime(r['Date'], format='%m/%d/%Y')
            parts.append(r[['Date'] + cols])
        out = (pd.concat(parts, ignore_index=True).set_index('Date')[cols]
                 .rename(columns=config.TREASURY_TENOR_MAP)
                 .apply(pd.to_numeric, errors='coerce') / 100.0)    # pct → decimal
        out = out[~out.index.duplicated(keep='last')].sort_index()
        out = out[list(config.TENORS)].dropna(how='all')
        out.index.name = 'Date'
        return out, failed
    except Exception as e:
        logger.warning("Treasury CSV parse failed: %s — treated as unavailable", e)
        return empty, sorted({int(y) for y in years})


def fetch_treasury_range(start, end, refresh: bool = False):
    """Treasury curve for start..end (decimal). Returns (frame, failed_years)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    tre, failed = _treasury_years(range(start.year, end.year + 1), refresh=refresh)
    return tre.loc[(tre.index >= start) & (tre.index <= end)], failed


def fetch_treasury_gap(missing_dates, years=None) -> pd.DataFrame:
    """
    Treasury rows for the requested dates (staleness retries): always
    re-downloads (the current year's CSV may have been updated). DECIMAL,
    columns config.TENORS. Never raises; empty frame on failure.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(list(missing_dates))).normalize().unique()
    if len(dates) == 0:
        return pd.DataFrame(columns=list(config.TENORS), dtype=float,
                            index=pd.DatetimeIndex([], name='Date'))
    tre, _ = _treasury_years(years if years is not None else sorted(set(dates.year)),
                             refresh=True)
    return tre.loc[tre.index.isin(dates)]


# ── NY Fed EFFR (FedFunds primary) ───────────────────────────────────────────
class NyFedFetchError(RuntimeError):
    """NY Fed EFFR could not be fetched (after all retries) or was unusable."""


_nyfed_session = None
_nyfed_circuit_error = None       # message once tripped (rest of the run skipped)


def reset_nyfed_circuit() -> None:
    global _nyfed_circuit_error
    _nyfed_circuit_error = None


def nyfed_circuit_open() -> bool:
    return _nyfed_circuit_error is not None


def _trip_nyfed_circuit(msg: str) -> NyFedFetchError:
    global _nyfed_circuit_error
    _nyfed_circuit_error = msg
    logger.warning("%s — circuit breaker open: NY Fed skipped for this run "
                   "(FedFunds from FRED DFF)", msg)
    return NyFedFetchError(msg)


def _get_nyfed_session() -> requests.Session:
    global _nyfed_session
    if _nyfed_session is None:
        _nyfed_session = requests.Session()
        _nyfed_session.trust_env = False      # no .netrc / proxy env; default headers
    return _nyfed_session


def fetch_effr_nyfed(start, end) -> pd.Series:
    """
    EFFR (decimal, 0.0414 = 4.14%) indexed by effective date, start..end
    inclusive, from the NY Fed Markets Data API
    (/api/rates/unsecured/effr/search.json?startDate=&endDate=, yyyy-MM-dd;
    field refRates[].effectiveDate / percentRate). Retries HTTP 403/429/5xx and
    connection/timeout/deadline errors (NYFED_MAX_ATTEMPTS, NYFED_RETRY_WAITS_S);
    a final failure trips the circuit breaker. Raises NyFedFetchError.
    """
    if _nyfed_circuit_error is not None:
        raise NyFedFetchError(f"NY Fed EFFR: skipped — circuit breaker open "
                              f"({_nyfed_circuit_error})")
    params = {'startDate': pd.Timestamp(start).strftime('%Y-%m-%d'),
              'endDate': pd.Timestamp(end).strftime('%Y-%m-%d')}
    session = _get_nyfed_session()
    attempts, last = config.NYFED_MAX_ATTEMPTS, ''
    for attempt in range(1, attempts + 1):
        retryable, resp = False, None
        try:
            resp = _get_bounded(session.get, config.NYFED_EFFR_URL, params,
                                config.NYFED_TIMEOUT_S, config.NYFED_REQUEST_DEADLINE_S,
                                "NY Fed EFFR")
            if resp.status_code == 200:
                break
            last = f"HTTP {resp.status_code}"
            retryable = (resp.status_code in config.NYFED_RETRY_STATUS
                         or 500 <= resp.status_code < 600)
        except (requests.ConnectionError, requests.Timeout) as e:
            last, retryable = f"{type(e).__name__}: {e}", True
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        resp = None
        if not retryable or attempt == attempts:
            raise _trip_nyfed_circuit(
                f"NY Fed EFFR: failed after {attempt} attempt(s) — last error: {last}")
        wait = config.NYFED_RETRY_WAITS_S[attempt - 1]
        logger.info("NY Fed EFFR: attempt %d/%d failed (%s) — retrying in %ss",
                    attempt, attempts, last, wait)
        time.sleep(wait)
    try:
        recs = resp.json()['refRates']
        rows = [(r['effectiveDate'], r['percentRate'] if 'percentRate' in r else r['percent'])
                for r in recs if str(r.get('type', 'EFFR')).upper() == 'EFFR']
        s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows]),
                      dtype=float)
    except (ValueError, KeyError, TypeError) as e:
        raise _trip_nyfed_circuit(f"NY Fed EFFR: response is not valid refRates JSON "
                                  f"({type(e).__name__})") from None
    s = (s / 100.0).dropna()                                    # pct → decimal
    s = s[~s.index.duplicated(keep='last')].sort_index()
    s.index.name = 'Date'
    return s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]


# ── FRED fallback + cross-check ──────────────────────────────────────────────
def _fetch_fred_fallback(starts: dict, end) -> dict:
    """{column: Series (decimal)} for the FRED series in `starts` ({column:
    start Timestamp}), each fetched from its own start. Stops at the first
    series that fails (FRED circuit breaker); returns what was fetched."""
    out = {}
    for i, (col, start) in enumerate(starts.items()):
        if fred_circuit_open():
            break
        if i:
            time.sleep(config.FRED_SERIES_GAP_S)
        try:
            out[col] = _fetch_fred_series(_FRED_SERIES[col], pd.Timestamp(start).strftime('%Y-%m-%d'),
                                          pd.Timestamp(end).strftime('%Y-%m-%d')).dropna()
        except FredFetchError:
            break                      # WARNING logged once when the breaker tripped
    return out


def _cross_check(tre: pd.DataFrame, fred: dict, alert_fn) -> None:
    """Treasury vs FRED on every date both have (this run's FRED fetch).
    Any tenor |diff| > OVERLAP_TOLERANCE → Treasury kept, ONE WARNING + ONE
    alert listing date, tenor and size. FRED unavailable → one INFO line."""
    tenors = [t for t in config.TENORS if t in fred]
    if not tenors:
        logger.info("Cross-check Treasury vs FRED skipped — FRED unavailable this run")
        return
    tol, scale = config.OVERLAP_TOLERANCE, config.YIELD_TO_BPS_SCALAR
    breaches, n, max_d, dates = [], 0, 0.0, set()
    for t in tenors:
        common = tre.index.intersection(fred[t].index)
        a, b = tre.loc[common, t], fred[t].loc[common]
        keep = a.notna() & b.notna()
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        n += len(a)
        dates.update(a.index)
        d = (a - b).abs()
        max_d = max(max_d, float(d.max()))
        breaches += [(i, t, a[i], b[i], d[i]) for i in d.index[d > tol]]
    if not n:
        logger.info("Cross-check Treasury vs FRED: no common cells this run (FRED "
                    "series fetched: %s)", ', '.join(fred) or 'none')
        return
    span = f"{min(dates).date()} → {max(dates).date()}"
    if not breaches:
        logger.info("Cross-check Treasury vs FRED: %d cell(s) on %d date(s) (%s), "
                    "max |diff| = %.2f bp — OK", n, len(dates), span, max_d * scale)
        return
    breaches.sort()
    lines = [f"  {d.date()} {t:<5} Treasury={tv:.4%} FRED={fv:.4%} diff={x * scale:.2f} bp"
             for d, t, tv, fv, x in breaches]
    shown = lines[:20] + ([f"  … (+{len(lines) - 20} more)"] if len(lines) > 20 else [])
    logger.warning("Cross-check Treasury vs FRED: %d of %d cell(s) differ by > %.1f bp "
                   "(%s) — Treasury values kept:\n%s", len(breaches), n, tol * scale,
                   span, '\n'.join(shown))
    alert_fn(subject="DATA WARNING — Treasury vs FRED mismatch",
             body=f"Treasury and FRED differ by more than {tol * scale:.1f} bp on "
                  f"{len(breaches)} cell(s) ({span}). Treasury values kept; the run "
                  f"continues.\n" + '\n'.join(lines))


def assemble_rates(start, end_date=None, now=None, alert_fn=None, fred_from=None):
    """
    Per-cell assembly of the rates history for start → expected last business
    day: tenors Treasury → FRED, FedFunds NY Fed → FRED DFF. Trading days =
    Treasury dates ∪ FRED curve dates (DGS1MO published) in the fetched range.

    FRED series are fetched from the earliest date the primary sources cannot
    supply, and never later than `fred_from` (the cross-check range; default:
    the GAPFILL_LOOKBACK_BDAYS window). Cells no source supplies stay NaN
    (label None) for apply_window_rules().

    Returns (df, labels, info): df has columns Date, FedFunds, SOFR, tenors
    (decimal); labels is Date-indexed, values 'treasury' | 'nyfed' | 'fred' |
    None; info = {'expected_last', 'treasury_failed_years', 'nyfed_ok',
    'fred_series', 'last_fetched'} (last_fetched = today if Treasury posted
    today's curve before the cutoff, else expected_last).
    """
    if alert_fn is None:
        from utils.pipeline import send_alert as alert_fn   # lazy: avoids import cycle
    tenors, vals = list(config.TENORS), ['FedFunds', 'SOFR'] + list(config.TENORS)
    expected_last, gap_start, _ = gapfill_window(
        expected_last_business_day(now=now, end_date=end_date), end_date=end_date, now=now)
    start, end = pd.Timestamp(start), expected_last
    floor = max(start, pd.Timestamp(fred_from) if fred_from is not None else gap_start)
    floor = min(floor, end)

    # Before the publish cutoff today's curve is not expected, but it is used
    # if Treasury has already posted it (FedFunds then comes from rule 6).
    today = early_today(now=now, end_date=end_date)
    tre, failed = fetch_treasury_range(start, today if today is not None else end)
    if today is not None:
        if today in tre.index:
            end = today
            logger.info("Rates: Treasury has posted today's curve (%s) before the "
                        "%02d:00 ET cutoff — included", today.date(),
                        config.TREASURY_PUBLISH_HOUR_ET)
        else:
            tre = tre.loc[tre.index <= end]
            logger.info("Rates: before the %02d:00 ET cutoff and Treasury has not "
                        "posted today's curve (%s) — expected last date %s",
                        config.TREASURY_PUBLISH_HOUR_ET, today.date(), end.date())
    try:
        effr, nyfed_ok = fetch_effr_nyfed(start, end), True
    except NyFedFetchError:
        effr, nyfed_ok = pd.Series(dtype=float, index=pd.DatetimeIndex([])), False

    hole = max(start, pd.Timestamp(f'{min(failed)}-01-01')) if failed else None
    starts = {}
    for t in tenors:
        cand = [floor] + ([hole] if hole is not None else [])
        nan_dates = tre.index[tre[t].isna()] if len(tre) else []
        if len(nan_dates):
            cand.append(nan_dates[0])
        starts[t] = max(start, min(cand))
    no_effr = tre.index[~tre.index.isin(effr.index)]
    cand = [floor] + ([hole] if hole is not None else []) + ([no_effr[0]] if len(no_effr) else [])
    starts['FedFunds'] = start if not nyfed_ok else max(start, min(cand))
    fred = _fetch_fred_fallback(starts, end)

    dates = set(tre.index)
    if '1Mo' in fred:
        f1 = fred['1Mo'].index
        dates |= set(f1[(f1 >= start) & (f1 <= end)])
    idx = pd.DatetimeIndex(sorted(dates), name='Date')
    df = pd.DataFrame(index=idx, columns=vals, dtype=float)
    labels = pd.DataFrame(None, index=idx, columns=vals, dtype=object)

    def put(col, primary, plabel, fallback):
        p = primary.reindex(idx) if primary is not None else pd.Series(np.nan, index=idx)
        f = fallback.reindex(idx) if fallback is not None else pd.Series(np.nan, index=idx)
        df[col] = p.where(p.notna(), f).astype(float)
        labels[col] = np.where(p.notna(), plabel, np.where(f.notna(), 'fred', None))

    for t in tenors:
        put(t, tre[t] if len(tre) else None, 'treasury', fred.get(t))
    put('FedFunds', effr, 'nyfed', fred.get('FedFunds'))
    df['SOFR'] = np.nan                  # placeholder column (not fetched)

    _cross_check(tre, fred, alert_fn)
    n_fred = {c: int(labels[c].eq('fred').sum()) for c in ['FedFunds'] + tenors}
    n_fred = {c: v for c, v in n_fred.items() if v}
    fred_only = idx.difference(tre.index)
    logger.info("Rates sources %s → %s: Treasury %d date(s)%s; NY Fed EFFR %s; FRED "
                "fetched %s; FRED-filled cells: %s; FRED-only dates: %s",
                start.date(), end.date(), len(tre),
                f" (unavailable years {failed})" if failed else "",
                f"{len(effr)} date(s)" if nyfed_ok else "unavailable",
                ', '.join(f"{c} from {pd.Timestamp(starts[c]).date()}" for c in fred) or 'nothing',
                n_fred or 'none',
                [str(d.date()) for d in fred_only[:10]] or 'none')
    out = df.reset_index()
    return out, labels, {'expected_last': expected_last, 'treasury_failed_years': failed,
                         'nyfed_ok': nyfed_ok, 'fred_series': list(fred),
                         'last_fetched': end}


def _merge_window(fred_df: pd.DataFrame, tre: pd.DataFrame,
                  window_start: pd.Timestamp, raw_rates: dict):
    """
    H2 window rules on an assembled frame for dates >= window_start.

    Rows before window_start are returned untouched. Inside the window:
      1. Existing (assembled) values are never overwritten.
      2. `tre` (Treasury staleness-retry rows) fills NaN cells / adds dates.
      3. Trading day = the assembled frame (Treasury ∪ FRED) or `tre` has a
         curve for the date. Weekdays in neither are not created.
      4. Single-tenor ffill (last resort) from the previous trading date, only
         if that value is real (FRED/Treasury, not itself ffilled) and at most
         MAX_FFILL_TENORS_PER_DATE tenors on the date need it.
      5. Otherwise the date is treated as missing: not created, or — for an
         assembled row — removed, so the staleness guard sees it. A whole
         curve is never forward-filled.
    FedFunds/SOFR on new `tre` rows come from raw_rates if given, else NaN
    for _fill_rates().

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
        src = 'assembled' if label is not None else 'Treasury retry'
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
            logger.warning("Gap-fill: %s %s missing in Treasury and FRED — "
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
                logger.info("Gap-fill: %s NaN tenors filled from Treasury retry: %s",
                            d.date(), ', '.join(from_tre))
        prev_real = {t: (None if t in missing else row[t]) for t in tenors}
        kept.append((label, row))

    # Assemble: base rows untouched; kept rows keep their index labels;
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
    (expected_last, window_start, holidays) used by apply_window_rules().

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

def apply_window_rules(df: pd.DataFrame, labels: pd.DataFrame, end_date=None,
                       stale_data_action: str = None, alert_fn=None, now=None,
                       new_after=None):
    """
    H2 rules on the assembled (warm runs: cache-merged) frame, inside the
    window (config.GAPFILL_LOOKBACK_BDAYS business days ending at the expected
    last business day, extended back to new_after + 1 day — the cache's last
    date on a warm run — so every date new this run follows the limits). Rows
    before the window are never modified.
      4. Single-tenor 1-day ffill from a real previous value, at most
         MAX_FFILL_TENORS_PER_DATE tenors per date → WARNING per cell + alert.
      5. Never ffill a whole curve: more missing → date treated as missing.
      6. FedFunds/SOFR ffill ≤ MAX_RATE_FFILL_BDAYS business days; beyond → NaN.
    Staleness guard: 'abort' re-tries Treasury STALE_RETRY_ATTEMPTS ×
    STALE_RETRY_WAIT_S, then alert + ERROR + StaleDataError; 'warn' logs the
    ERROR + alert and continues.

    labels: Date-indexed ('treasury' | 'nyfed' | 'fred' | 'ffill' | None for
    cells still to be derived). Returns (df, source) where source has columns
    Date + value columns and every cell labelled ('missing' ⇔ NaN).
    """
    action = stale_data_action or config.STALE_DATA_ACTION
    if action not in ('warn', 'abort'):
        raise ValueError(f"stale_data_action must be 'warn' or 'abort', got {action!r}")
    if alert_fn is None:
        from utils.pipeline import send_alert as alert_fn   # lazy: avoids import cycle
    vals = ['FedFunds', 'SOFR'] + list(config.TENORS)
    base = df.copy()
    base.attrs = {}
    base['Date'] = pd.to_datetime(base['Date'])
    base = base.sort_values('Date').reset_index(drop=True)
    data_last = pd.Timestamp(base['Date'].max())
    expected_last, window_start, hol = gapfill_window(
        data_last if new_after is None else min(data_last, pd.Timestamp(new_after)),
        end_date=end_date, now=now)
    in_win_dates = set(base.loc[base['Date'] >= window_start, 'Date'])

    tre = pd.DataFrame(columns=list(config.TENORS), dtype=float,
                       index=pd.DatetimeIndex([], name='Date'))
    out, tre_cells, ff_cells, dropped = _merge_window(base, tre, window_start, {})

    # ── Staleness guard ───────────────────────────────────────────────────────
    current_last = pd.Timestamp(out['Date'].max())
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
            out, tre_cells, ff_cells, dropped = _merge_window(base, tre, window_start, {})
        current_last = pd.Timestamp(out['Date'].max())

    if current_last < expected_last:
        msg = (f"Rates data is STALE: last available date {current_last.date()} "
               f"is before the expected last business day {expected_last.date()} "
               f"(Treasury, FRED and {attempt} Treasury retries did not supply a "
               f"usable curve"
               + (f"; dates treated as missing: "
                  f"{', '.join(d.strftime('%Y-%m-%d') for d in dropped)}" if dropped else "")
               + f"). stale_data_action='{action}'.")
        logger.error(msg)
        alert_fn(subject="STALE DATA — rates not up to date", body=msg)
        if action == 'abort':
            raise StaleDataError(msg)
        logger.warning("Continuing with stale data (stale_data_action='warn')")

    removed = sorted(d for d in dropped if d in in_win_dates)
    if removed:
        lines = [f"  {d.date()}" for d in removed]
        logger.warning("Gap-fill: %d row(s) removed — curve incomplete after "
                       "Treasury, FRED and limited ffill: %s", len(removed),
                       ', '.join(str(d.date()) for d in removed))
        alert_fn(subject="DATA WARNING — row(s) removed (incomplete curve)",
                 body="Rows in the gap-fill window still missing more than "
                      f"MAX_FFILL_TENORS_PER_DATE={config.MAX_FFILL_TENORS_PER_DATE} "
                      "tenors (or a missing tenor with no real previous value) after "
                      "Treasury and FRED; treated as missing:\n" + '\n'.join(lines))
    if ff_cells:
        lines = [f"  {d.date()}: {', '.join(ts)}" for d, ts in sorted(ff_cells.items())]
        alert_fn(subject="DATA WARNING — tenor(s) forward-filled",
                 body="Missing in both Treasury and FRED; forward-filled 1 day from "
                      "the previous trading date:\n" + '\n'.join(lines))

    ffilled_rates = _fill_rates(out, window_start, hol)              # rule 6

    out = out.reset_index(drop=True)
    L = labels.copy()
    L.index = pd.DatetimeIndex(pd.to_datetime(L.index))
    L = L.reindex(pd.DatetimeIndex(out['Date']))[vals].astype(object)
    L = L.where(L.notna(), None)
    for d, ts in tre_cells.items():
        L.loc[d, ts] = 'treasury'
    for d, ts in ff_cells.items():
        L.loc[d, ts] = 'ffill'
    for c, ds in ffilled_rates.items():
        for d in ds:
            L.loc[pd.Timestamp(d), c] = 'ffill'
    V = out.set_index('Date')[vals]
    L = L.mask(V.isna().to_numpy(), 'missing')
    unl = L.isna() & V.notna()
    if unl.any().any():
        c = unl.any()[unl.any()].index[0]
        raise RuntimeError(f"rates assembly: {int(unl.sum().sum())} value cell(s) without a "
                           f"source label (e.g. {c} on {unl.index[unl[c]][0].date()})")
    source = L.reset_index().rename(columns={'index': 'Date'})
    source.columns = ['Date'] + vals
    source.index = out.index

    logger.info("Gap-fill complete: last date %s | Treasury retry dates: %s | "
                "ffilled cells: %s | ffilled rates: %s", current_last.date(),
                ', '.join(d.strftime('%Y-%m-%d') for d in sorted(tre_cells)) or 'none',
                {d.strftime('%Y-%m-%d'): ts for d, ts in sorted(ff_cells.items())} or 'none',
                {k: v for k, v in ffilled_rates.items() if v} or 'none')
    return out, source
