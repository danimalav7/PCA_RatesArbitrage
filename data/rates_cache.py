# ============================================================================
# data/rates_cache.py — Incremental rates history cache (Sprint H3)
# ============================================================================
# Persists the finished rates frame (after the H2 FRED → Treasury → limited
# ffill merge) so a run fetches only what is new or unresolved instead of
# re-downloading RATES_START_DATE → today.
#
# Files (config.RATES_CACHE_DIR, git-ignored):
#   rates_history.parquet         the finished rates frame (same columns as
#                                 FetchRates(): Date, FedFunds, SOFR, tenors)
#   rates_history_source.parquet  same shape; each value cell is 'fred' |
#                                 'treasury' | 'ffill' | 'missing' (the value
#                                 is NaN). Parquet drops DataFrame.attrs, so
#                                 the H2 provenance attrs are rebuilt from it.
#
# Warm-run merge, per cell (see _incremental):
#   'fred'      never overwritten
#   'treasury'  never overwritten (Treasury yields are final); compared with
#               newly fetched FRED on the overlap dates — > 0.5 bp → WARNING +
#               alert (validation only)
#   'ffill'     replaced by the real FRED value as soon as FRED has one;
#               otherwise re-derived under the H2 limits (inside the gap-fill
#               window), so beyond the limits it becomes NaN as in H2
#   'missing'   replaced by the real FRED value as soon as FRED has one
#               (if within RATES_REPAIR_LOOKBACK_BDAYS of the last cached date)
#   new dates   H2 logic (fill_recent_gaps)
# ============================================================================

import datetime as dt
import logging
import os
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
from data.fetch_rates import (
    FetchRates, FredFetchError, _bond_market_holidays,
    _fetch_rates_fred, fill_recent_gaps, gapfill_window,
)

logger = logging.getLogger(__name__)

RATES_FILE  = 'rates_history.parquet'
SOURCE_FILE = 'rates_history_source.parquet'
SRC_LABELS  = ('fred', 'treasury', 'ffill', 'missing')   # 'missing' ⇔ value is NaN
RATE_COLS   = ['FedFunds', 'SOFR']
_DATE_DTYPE = pd.to_datetime(pd.Series(['2000-01-01'])).dtype   # as FetchRates() returns


def _columns():
    return ['Date'] + RATE_COLS + list(config.TENORS)


def _value_cols():
    return RATE_COLS + list(config.TENORS)


_fred_alert_sent = False   # one 'FRED unavailable' alert per run (process)


class RatesUnavailableError(RuntimeError):
    """FRED could not be fetched and no valid cache exists to fall back on."""


# ── Provenance ↔ attrs ───────────────────────────────────────────────────────

def attrs_from_source(source: pd.DataFrame) -> dict:
    """Rebuild the H2 provenance attrs from the source frame."""
    tenors = list(config.TENORS)
    dates = pd.to_datetime(source['Date'])
    tre = source[tenors].eq('treasury')
    ffl = source[tenors].eq('ffill')

    def cells(mask):
        rows = mask.any(axis=1)
        return {d.strftime('%Y-%m-%d'): [t for t in tenors if m[t]]
                for d, m in zip(dates[rows], mask[rows].to_dict('records'))}

    return {
        'source_treasury_dates': list(dates[tre.any(axis=1)]),
        'source_treasury_cells': cells(tre),
        'ffilled_cells': cells(ffl),
        'ffilled_rates': {c: [d.strftime('%Y-%m-%d') for d in dates[source[c].eq('ffill')]]
                          for c in RATE_COLS},
    }


def build_source(df: pd.DataFrame, kept: pd.DataFrame = None, run_attrs: dict = None) -> pd.DataFrame:
    """
    Per-cell provenance for df (row-aligned, same columns).

    Non-NaN cells default to 'fred'; `kept` (indexed by Date, labels or null)
    overrides with labels carried over from the cache; run_attrs (the attrs
    fill_recent_gaps() set this run) marks this run's 'treasury' / 'ffill'
    cells. NaN cells → 'missing'.
    """
    run_attrs = run_attrs or {}
    vals = _value_cols()
    src = pd.DataFrame({'Date': df['Date'].values}, index=df.index)
    for c in vals:
        src[c] = np.where(df[c].notna(), 'fred', 'missing').astype(object)
    if kept is not None and len(kept):
        k = kept.reindex(pd.DatetimeIndex(df['Date']))
        for c in vals:
            kc = k[c].to_numpy(dtype=object)
            has = (pd.notna(kc) & (kc != 'missing')) & df[c].notna().to_numpy()
            src.loc[has, c] = kc[has]
    pos = {d: i for i, d in enumerate(pd.DatetimeIndex(df['Date']))}
    for key, label in (('source_treasury_cells', 'treasury'), ('ffilled_cells', 'ffill')):
        for d, ts in run_attrs.get(key, {}).items():
            i = pos.get(pd.Timestamp(d))
            if i is not None:
                for t in ts:
                    src.iloc[i, src.columns.get_loc(t)] = label
    for c, ds in run_attrs.get('ffilled_rates', {}).items():
        for d in ds:
            i = pos.get(pd.Timestamp(d))
            if i is not None:
                src.iloc[i, src.columns.get_loc(c)] = 'ffill'
    return src


# ── Load / save ──────────────────────────────────────────────────────────────

def _paths(cache_dir=None):
    d = cache_dir or config.RATES_CACHE_DIR
    return d, os.path.join(d, RATES_FILE), os.path.join(d, SOURCE_FILE)


def _invalid(reason: str):
    logger.warning("Rates cache invalid — %s; ignoring cache (full rebuild)", reason)
    return None


def load_cache(cache_dir=None, now=None):
    """
    Return (rates, source) or None (WARNING logged) if the cache is missing or
    invalid. rates.attrs carries the H2 provenance rebuilt from source.
    """
    d, rpath, spath = _paths(cache_dir)
    missing = [os.path.basename(p) for p in (rpath, spath) if not os.path.exists(p)]
    if len(missing) == 2:
        logger.info("Rates cache: none at %s", d)
        return None
    if missing:
        return _invalid(f"file missing: {', '.join(missing)}")
    try:
        rates = pd.read_parquet(rpath)
        source = pd.read_parquet(spath)
    except Exception as e:
        return _invalid(f"unreadable parquet ({type(e).__name__}: {e})")

    cols = _columns()
    for name, f in (('rates', rates), ('source', source)):
        if list(f.columns) != cols:
            return _invalid(f"{name} columns {list(f.columns)} != expected {cols}")
    if rates.empty:
        return _invalid("rates file is empty")
    dates = pd.to_datetime(rates['Date'])
    if dates.duplicated().any():
        dup = dates[dates.duplicated()].dt.strftime('%Y-%m-%d').tolist()[:5]
        return _invalid(f"duplicate Date(s) {dup}")
    if not dates.is_monotonic_increasing:
        return _invalid("Date is not strictly increasing")
    today = (now.astimezone(ZoneInfo('America/New_York')).date()
             if now is not None and now.tzinfo else
             (now.date() if now is not None else
              dt.datetime.now(ZoneInfo('America/New_York')).date()))
    if dates.iloc[-1].date() > today:
        return _invalid(f"last date {dates.iloc[-1].date()} is in the future (today {today})")
    lo, hi = config.RATES_YIELD_BOUNDS
    vals = rates[_value_cols()]
    cells = vals.stack()                    # pandas 3 keeps NaN: filter after stacking
    bad = cells[(cells < lo) | (cells > hi)]
    if len(bad):
        (bd, bc), bv = next(iter(bad.items()))
        return _invalid(f"{len(bad)} value(s) outside [{lo}, {hi}], e.g. "
                        f"{rates.at[bd, 'Date'].date()} {bc}={bv}")
    if vals.isna().all(axis=1).any():
        bd = rates.loc[vals.isna().all(axis=1), 'Date'].iloc[0]
        return _invalid(f"row {bd.date()} is entirely NaN")
    if not rates.index.equals(source.index) or not dates.equals(pd.to_datetime(source['Date'])):
        return _invalid("rates and source files have different indexes/dates")
    labels = source[_value_cols()]
    if (~labels.isin(SRC_LABELS)).any().any():
        return _invalid(f"source has empty labels or labels other than {SRC_LABELS}")
    if (labels.eq('missing') != vals.isna()).any().any():
        return _invalid("source 'missing' labels do not match the NaN rates cells")

    dates = dates.astype(_DATE_DTYPE)          # parquet round-trips as datetime64[ns]
    rates['Date'] = dates
    source['Date'] = dates
    rates.attrs = attrs_from_source(source)
    logger.info("Rates cache: loaded %d dates (%s → %s) from %s",
                len(rates), dates.iloc[0].date(), dates.iloc[-1].date(), d)
    return rates, source


def _atomic_write(df: pd.DataFrame, path: str):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path),
                               prefix='.' + os.path.basename(path) + '.', suffix='.tmp')
    os.close(fd)
    try:
        df.to_parquet(tmp)
        umask = os.umask(0); os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)            # mkstemp creates 0600; use normal perms
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_cache(rates: pd.DataFrame, source: pd.DataFrame, cache_dir=None) -> bool:
    """
    Write rates then source, each atomically (temp file in the same folder +
    os.replace). If the source write fails, the rates file is deleted so the
    pair can never be out of sync. Returns True on success; never raises.
    """
    d, rpath, spath = _paths(cache_dir)
    rates = rates[_columns()].copy()
    rates.attrs = {}
    source = source[_columns()].copy()
    try:
        os.makedirs(d, exist_ok=True)
        _atomic_write(rates, rpath)
    except Exception as e:
        logger.error("Rates cache: write failed for %s (%s) — cache not updated", RATES_FILE, e)
        return False
    try:
        _atomic_write(source, spath)
    except Exception as e:
        logger.error("Rates cache: write failed for %s (%s) — deleting %s so the pair "
                     "stays in sync (next run rebuilds)", SOURCE_FILE, e, RATES_FILE)
        try:
            os.remove(rpath)
        except OSError:
            pass
        return False
    logger.info("Rates cache: saved %d dates (%s → %s) to %s", len(rates),
                rates['Date'].iloc[0].date(), rates['Date'].iloc[-1].date(), d)
    return True


# ── Build paths ──────────────────────────────────────────────────────────────

def _full_build(start_date, end_date, mode, stale_data_action, alert_fn, now, have_cache):
    try:
        fred = FetchRates(start_date=start_date, end_date=end_date, mode=mode)
    except FredFetchError as e:
        raise RatesUnavailableError(
            f"FRED is unavailable ({e}) and there is no valid rates cache to fall back on"
            + (" (--refresh-history requested; existing cache left untouched)" if have_cache else "")
            + ". Cannot build the rates history — retry later or check the network."
        ) from None
    logger.info("Rates cache: full FRED pull %s → %s: %d dates", start_date,
                fred['Date'].iloc[-1].date(), len(fred))
    df = fill_recent_gaps(fred, end_date=end_date, stale_data_action=stale_data_action,
                          alert_fn=alert_fn, now=now)
    df = df.reset_index(drop=True)
    return df, build_source(df, None, df.attrs)


def _incremental(cache, end_date, stale_data_action, alert_fn, now):
    C, S = cache
    vals = _value_cols()
    last = pd.Timestamp(C['Date'].iloc[-1])
    hol = _bond_market_holidays(f'{last.year - 1}-01-01', f'{last.year + 1}-12-31')

    # fetch_start = the earliest of: the earliest 'ffill' / 'missing' (NaN) cell
    # in FedFunds + tenors (not SOFR, an empty placeholder) dated within the last
    # RATES_REPAIR_LOOKBACK_BDAYS business days of the cache, and last cache date
    # − RATES_OVERLAP_BDAYS. The overlap start is always a floor:
    # fredgraph.csv ignores cosd= when it is after the series' last observation
    # and returns the FULL history (~17k rows/series) — the usual case for an
    # 'ffill' FedFunds cell on yesterday's date. The extra overlap dates only
    # validate cached 'treasury' cells (FRED/'treasury' cells are never
    # overwritten). Older unresolved cells no longer move the fetch start.
    overlap_start = pd.Timestamp(np.busday_offset(
        np.datetime64(last.date(), 'D'), -config.RATES_OVERLAP_BDAYS,
        roll='backward', holidays=hol))
    lookback_start = pd.Timestamp(np.busday_offset(
        np.datetime64(last.date(), 'D'), -config.RATES_REPAIR_LOOKBACK_BDAYS,
        roll='backward', holidays=hol))
    repair_cols = ['FedFunds'] + list(config.TENORS)
    unresolved = S[repair_cols].isin(('ffill', 'missing'))
    in_lb = (C['Date'] >= lookback_start).to_numpy()
    recent = unresolved.any(axis=1).to_numpy() & in_lb
    old = unresolved & ~in_lb[:, None]
    if old.any().any():
        cells = old.stack()
        cells = cells[cells]                      # pandas 3 keeps all rows: filter
        names = [f"{C.at[i, 'Date'].date()} {c} ({S.at[i, c]})" for i, c in cells.index]
        logger.warning(
            "Rates cache: %d unresolved 'ffill'/'missing' cell(s) older than "
            "RATES_REPAIR_LOOKBACK_BDAYS=%d (before %s) are no longer re-fetched: %s%s "
            "— run with --refresh-history to repair them",
            len(names), config.RATES_REPAIR_LOOKBACK_BDAYS, lookback_start.date(),
            ', '.join(names[:10]), f" … (+{len(names) - 10} more)" if len(names) > 10 else '')
    earliest = pd.Timestamp(C.loc[recent, 'Date'].min()) if recent.any() else None
    if earliest is not None and earliest < overlap_start:
        fetch_start = earliest
        why = (f"earliest 'ffill'/'missing' cell within "
               f"RATES_REPAIR_LOOKBACK_BDAYS={config.RATES_REPAIR_LOOKBACK_BDAYS}")
    else:
        fetch_start = overlap_start
        why = (f"last cache date − RATES_OVERLAP_BDAYS={config.RATES_OVERLAP_BDAYS}"
               + (f"; earliest 'ffill'/'missing' cell {earliest.date()} is later"
                  if earliest is not None else "; no 'ffill'/'missing' cells in lookback"))

    try:
        F = _fetch_rates_fred(fetch_start.strftime('%Y-%m-%d'), end_date)
        raw = F.attrs.get('fred_raw_rates', {}) or {}
        logger.info("Rates cache: warm start — cache %s → %s (%d dates); FRED fetched "
                    "%s → %s (%s): %d dates", C['Date'].iloc[0].date(), last.date(), len(C),
                    fetch_start.date(), (end_date or 'today'), why, len(F))
    except FredFetchError as e:
        # The WARNING was logged once when the circuit breaker tripped
        # (data/fetch_rates.py); one alert per run.
        global _fred_alert_sent
        logger.info("Rates cache: FRED unavailable (%s) — continuing with the cache "
                    "(last date %s) + Treasury gap-fill", e, last.date())
        if not _fred_alert_sent:
            _fred_alert_sent = True
            alert_fn(subject="DATA WARNING — FRED unavailable, using cache + Treasury",
                     body=f"{e}\n\nFRED skipped this run (circuit breaker: no further "
                          f"FRED requests). Continuing with the cached rates history "
                          f"(last date {last.date()}) and the Treasury.gov gap-fill for "
                          f"later dates (H2 rules).")
        F = pd.DataFrame(columns=_columns())
        raw = {}

    Ci = C.set_index('Date')[vals]
    Si = S.set_index('Date')[vals].astype(object).where(S.set_index('Date')[vals].notna(), None)
    Fi = F.set_index('Date')[vals] if len(F) else pd.DataFrame(columns=vals, dtype=float)
    Fi.index = pd.DatetimeIndex(Fi.index)
    dates = Ci.index.union(Fi.index)
    B = Ci.reindex(dates).astype(float)
    K = Si.reindex(dates)
    K = K.astype(object).where(K.notna(), None)

    tol = config.OVERLAP_TOLERANCE
    mismatches, revisions, replaced = [], 0, []
    for d in Fi.index:
        for c in vals:
            fv, lab = Fi.at[d, c], K.at[d, c]
            if pd.isna(fv):
                continue
            if lab == 'fred':
                if abs(B.at[d, c] - fv) > tol:
                    revisions += 1                       # FRED revision — never overwritten
            elif lab == 'treasury':
                diff = abs(B.at[d, c] - fv)
                if diff > tol:
                    mismatches.append((d, c, B.at[d, c], fv, diff))
            else:                                        # 'ffill', 'missing' or new date
                if lab in ('ffill', 'missing'):
                    replaced.append((d, c, lab))
                B.at[d, c], K.at[d, c] = fv, 'fred'
    # FedFunds/SOFR published by FRED for dates whose curve came from Treasury
    for c in RATE_COLS:
        for d, v in raw.get(c, {}).items():
            d = pd.Timestamp(d)
            if d in B.index and K.at[d, c] != 'fred' and K.at[d, c] != 'treasury':
                if K.at[d, c] in ('ffill', 'missing'):
                    replaced.append((d, c, K.at[d, c]))
                B.at[d, c], K.at[d, c] = v, 'fred'
    if replaced:
        logger.info("Rates cache: %d 'ffill'/'missing' cell(s) replaced by FRED: %s%s",
                    len(replaced),
                    ', '.join(f"{d.date()} {c} ({lab})" for d, c, lab in replaced[:20]),
                    f" … (+{len(replaced) - 20} more)" if len(replaced) > 20 else '')
    if revisions:
        logger.info("Rates cache: %d cached FRED cell(s) differ from today's FRED by > 0.5 bp "
                    "— cached values kept (FRED cells are never overwritten)", revisions)
    if mismatches:
        lines = [f"  {d.date()} {c:<8} cached Treasury={tv:.4%} FRED={fv:.4%} diff={df_*1e4:.2f} bp"
                 for d, c, tv, fv, df_ in mismatches]
        logger.warning("Rates cache: %d cached 'treasury' cell(s) differ from FRED by > 0.5 bp "
                       "(validation only; Treasury values kept):\n%s", len(mismatches), '\n'.join(lines))
        alert_fn(subject="DATA WARNING — cached Treasury vs FRED mismatch",
                 body="Cached Treasury cells differ from newly fetched FRED values by more "
                      "than 0.5 bp (Treasury values kept):\n" + '\n'.join(lines))

    # Unresolved 'ffill' cells inside the gap-fill window are re-derived under the
    # H2 rules (Treasury first, then limited ffill; beyond the limits → NaN).
    # Older 'ffill' cells are outside the window H2 may modify and are kept.
    _, window_start, _ = gapfill_window(dates.max(), end_date=end_date, now=now)
    ff = K.eq('ffill')
    ff.loc[K.index < window_start] = False
    B = B.mask(ff)
    K = K.mask(ff, None)

    base = B.reset_index().rename(columns={'index': 'Date'})
    base = base[_columns()]
    base.attrs['fred_raw_rates'] = raw
    df = fill_recent_gaps(base, end_date=end_date, stale_data_action=stale_data_action,
                          alert_fn=alert_fn, now=now)
    df = df.reset_index(drop=True)
    new_dates = int((df['Date'] > last).sum())
    logger.info("Rates cache: merged — %d new date(s) after %s; last date %s",
                new_dates, last.date(), df['Date'].iloc[-1].date())
    return df, build_source(df, K, df.attrs)


def get_rates(start_date=None, end_date=None, mode='EOD', stale_data_action=None,
              alert_fn=None, cache_mode='use', now=None, cache_dir=None) -> pd.DataFrame:
    """
    Rates history for the pipeline: FetchRates() + fill_recent_gaps(), served
    from the incremental cache.

    cache_mode : 'use' (default) | 'refresh' (full rebuild, then save) |
                 'off' (ignore the cache entirely, never write it).
    The cache always covers config.RATES_START_DATE → today; a run with an
    explicit end_date, or a start_date before RATES_START_DATE, bypasses it.
    Raises StaleDataError ('abort' mode; cache left untouched) and
    RatesUnavailableError (FRED down and no valid cache).
    """
    if cache_mode not in ('use', 'refresh', 'off'):
        raise ValueError(f"cache_mode must be 'use', 'refresh' or 'off', got {cache_mode!r}")
    if mode != 'EOD':
        return FetchRates(start_date=start_date, end_date=end_date, mode=mode)  # raises
    if alert_fn is None:
        from utils.pipeline import send_alert as alert_fn
    start_date = start_date or config.RATES_START_DATE
    bypass = (cache_mode == 'off' or end_date is not None
              or pd.Timestamp(start_date) < pd.Timestamp(config.RATES_START_DATE))
    if bypass and cache_mode != 'off':
        logger.info("Rates cache: bypassed (end_date=%s, start_date=%s)", end_date, start_date)

    cache = None
    if cache_mode == 'use' and not bypass:
        cache = load_cache(cache_dir, now=now)
    if cache is None:
        if cache_mode == 'off':
            logger.info("Rates cache: disabled (--no-cache) — full FRED pull, cache not read or written")
        have_cache = (cache_mode == 'refresh'
                      and os.path.exists(_paths(cache_dir)[1]))
        full_start = start_date if bypass else config.RATES_START_DATE
        df, src = _full_build(full_start, end_date, mode, stale_data_action, alert_fn,
                              now, have_cache)
    else:
        df, src = _incremental(cache, end_date, stale_data_action, alert_fn, now)

    if not bypass:
        save_cache(df, src, cache_dir)
    df = df[_columns()].copy()
    df['Date'] = df['Date'].astype(_DATE_DTYPE)
    df.attrs = attrs_from_source(src)
    if pd.Timestamp(start_date) > pd.Timestamp(df['Date'].iloc[0]):
        keep = (df['Date'] >= pd.Timestamp(start_date)).to_numpy()
        attrs = attrs_from_source(src.loc[keep])
        df = df.loc[keep].reset_index(drop=True)
        df.attrs = attrs
    return df
