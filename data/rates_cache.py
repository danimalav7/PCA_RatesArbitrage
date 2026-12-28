# ============================================================================
# data/rates_cache.py — Incremental rates history cache (Sprint H3)
# ============================================================================
# Persists the finished rates frame (Treasury / NY Fed → FRED → limited ffill,
# Sprint H5 source order; H2 window rules) so a run fetches only what is new or
# unresolved instead of re-downloading RATES_START_DATE → today.
#
# Files (config.RATES_CACHE_DIR, git-ignored):
#   rates_history.parquet         the finished rates frame (same columns as
#                                 FetchRates(): Date, FedFunds, SOFR, tenors)
#   rates_history_source.parquet  same shape; each value cell is 'treasury' |
#                                 'nyfed' | 'fred' | 'ffill' | 'missing' (the
#                                 value is NaN). Parquet drops DataFrame.attrs,
#                                 so the H2 provenance attrs are rebuilt from it.
#                                 Labels/values written before H5 are kept as
#                                 they are (no migration).
#
# Warm-run merge, per cell (see _incremental):
#   'treasury' / 'nyfed' / 'fred'   never overwritten (Treasury vs FRED is
#               cross-checked on the re-fetched dates — > 0.5 bp → WARNING +
#               alert, Treasury kept)
#   'ffill'     replaced by a real value (Treasury / NY Fed, else FRED) as soon
#               as one exists; otherwise re-derived under the H2 limits (inside
#               the gap-fill window), so beyond the limits it becomes NaN
#   'missing'   replaced by a real value as soon as one exists (if within
#               RATES_REPAIR_LOOKBACK_BDAYS of the last cached date)
#   new dates   assemble_rates() + apply_window_rules()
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
    FetchRates, _bond_market_holidays, apply_window_rules, assemble_rates,
    gapfill_window, reset_treasury_memo,
)

logger = logging.getLogger(__name__)

RATES_FILE  = 'rates_history.parquet'
SOURCE_FILE = 'rates_history_source.parquet'
SRC_LABELS  = ('treasury', 'nyfed', 'fred', 'ffill', 'missing')   # 'missing' ⇔ value is NaN
RATE_COLS   = ['FedFunds', 'SOFR']
_DATE_DTYPE = pd.to_datetime(pd.Series(['2000-01-01'])).dtype   # as FetchRates() returns


def _columns():
    return ['Date'] + RATE_COLS + list(config.TENORS)


def _value_cols():
    return RATE_COLS + list(config.TENORS)


class RatesUnavailableError(RuntimeError):
    """The rates sources could not supply a history and no valid cache exists."""


# ── Provenance ↔ attrs ───────────────────────────────────────────────────────

def attrs_from_source(source: pd.DataFrame) -> dict:
    """
    H2 provenance attrs, from the source frame's last GAPFILL_LOOKBACK_BDAYS
    rows only (the rows the H2 rules may still change). Bounded on purpose:
    pandas deep-copies DataFrame.attrs on every operation, and since Sprint H5
    almost every cell is 'treasury', so full-history attrs would slow every
    downstream step. The full per-cell provenance is the source file.
    Keys: source_treasury_dates / source_treasury_cells / source_fred_cells /
    ffilled_cells / ffilled_rates (as in H2; source_fred_cells new in H5).
    """
    tenors = list(config.TENORS)
    source = source.iloc[-config.GAPFILL_LOOKBACK_BDAYS:]
    dates = pd.to_datetime(source['Date'])
    tre = source[tenors].eq('treasury')
    frd = source[tenors].eq('fred')
    ffl = source[tenors].eq('ffill')

    def cells(mask):
        rows = mask.any(axis=1)
        return {d.strftime('%Y-%m-%d'): [t for t in tenors if m[t]]
                for d, m in zip(dates[rows], mask[rows].to_dict('records'))}

    return {
        'source_treasury_dates': list(dates[tre.any(axis=1)]),
        'source_treasury_cells': cells(tre),
        'source_fred_cells': cells(frd),
        'ffilled_cells': cells(ffl),
        'ffilled_rates': {c: [d.strftime('%Y-%m-%d') for d in dates[source[c].eq('ffill')]]
                          for c in RATE_COLS},
    }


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

def _full_build(start_date, end_date, stale_data_action, alert_fn, now, have_cache):
    """Full history: Treasury year by year (paced) + NY Fed EFFR; FRED only
    for cells they cannot supply (+ the recent cross-check)."""
    df, labels, info = assemble_rates(start_date, end_date=end_date, now=now,
                                      alert_fn=alert_fn)
    problems = []
    if df.empty:
        problems.append("no curve from Treasury or FRED")
    elif info['treasury_failed_years'] and not set(config.TENORS) <= set(info['fred_series']):
        problems.append(f"Treasury year(s) {info['treasury_failed_years']} unavailable "
                        f"and FRED could not fill them")
    if not df.empty and not info['nyfed_ok'] and 'FedFunds' not in info['fred_series']:
        problems.append("no FedFunds source (NY Fed and FRED DFF both unavailable)")
    if problems:
        raise RatesUnavailableError(
            "Rates sources unavailable (" + '; '.join(problems) + ") and there is no "
            "valid rates cache to fall back on"
            + (" (--refresh-history requested; existing cache left untouched)" if have_cache else "")
            + ". Cannot build the rates history — retry later or check the network.")
    logger.info("Rates cache: full build %s → %s: %d dates", start_date,
                pd.Timestamp(df['Date'].iloc[-1]).date(), len(df))
    return apply_window_rules(df, labels, end_date=end_date,
                              stale_data_action=stale_data_action, alert_fn=alert_fn, now=now)


def _incremental(cache, end_date, stale_data_action, alert_fn, now):
    C, S = cache
    C = C.copy()
    C.attrs = {}                     # attrs are deep-copied by every pandas op
    vals = _value_cols()
    last = pd.Timestamp(C['Date'].iloc[-1])
    hol = _bond_market_holidays(f'{last.year - 1}-01-01', f'{last.year + 1}-12-31')

    # fetch_start = the earliest of: the earliest 'ffill' / 'missing' (NaN) cell
    # in FedFunds + tenors (not SOFR, an empty placeholder) dated within the last
    # RATES_REPAIR_LOOKBACK_BDAYS business days of the cache, and last cache date
    # − RATES_OVERLAP_BDAYS. The overlap dates are re-fetched (cross-check of
    # Treasury vs FRED, late publications); cached 'treasury' / 'nyfed' / 'fred'
    # cells are never overwritten. Older unresolved cells no longer move the
    # fetch start.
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

    N, NL, info = assemble_rates(fetch_start, end_date=end_date, now=now,
                                 alert_fn=alert_fn, fred_from=fetch_start)
    logger.info("Rates cache: warm start — cache %s → %s (%d dates); fetched %s → %s "
                "(%s): %d dates", C['Date'].iloc[0].date(), last.date(), len(C),
                fetch_start.date(), info['last_fetched'].date(), why, len(N))

    Ci = C.set_index('Date')[vals]
    Si = S.set_index('Date')[vals].astype(object)
    Ni = N.set_index('Date')[vals]
    Ni.index = pd.DatetimeIndex(Ni.index)
    NL.index = pd.DatetimeIndex(NL.index)
    dates = Ci.index.union(Ni.index)
    B = Ci.reindex(dates).astype(float)
    K = Si.reindex(dates)
    K = K.astype(object).where(K.notna(), None)

    tol = config.OVERLAP_TOLERANCE
    differ, replaced = 0, []
    for d in Ni.index:
        for c in vals:
            nv, lab = Ni.at[d, c], K.at[d, c]
            if pd.isna(nv):
                continue
            if lab in ('fred', 'treasury', 'nyfed'):     # never overwritten
                if abs(B.at[d, c] - nv) > tol:
                    differ += 1
                continue
            if lab in ('ffill', 'missing'):
                replaced.append((d, c, lab, NL.at[d, c]))
            B.at[d, c], K.at[d, c] = nv, NL.at[d, c]
    if replaced:
        logger.info("Rates cache: %d 'ffill'/'missing' cell(s) replaced: %s%s",
                    len(replaced),
                    ', '.join(f"{d.date()} {c} ({lab} → {new})" for d, c, lab, new in replaced[:20]),
                    f" … (+{len(replaced) - 20} more)" if len(replaced) > 20 else '')
    if differ:
        logger.info("Rates cache: %d cached cell(s) differ from this run's sources by "
                    "> 0.5 bp — cached values kept (never overwritten)", differ)

    # Unresolved 'ffill' cells inside the gap-fill window are re-derived under the
    # H2 rules (beyond the limits → NaN). Older 'ffill' cells are kept.
    _, window_start, _ = gapfill_window(min(dates.max(), last), end_date=end_date, now=now)
    ff = K.eq('ffill')
    ff.loc[K.index < window_start] = False
    B = B.mask(ff)
    K = K.mask(ff, None)
    K = K.where(B.notna(), None)                 # 'missing' re-derived from NaN

    base = B.reset_index().rename(columns={'index': 'Date'})
    base = base[_columns()]
    df, src = apply_window_rules(base, K, end_date=end_date,
                                 stale_data_action=stale_data_action, alert_fn=alert_fn, now=now,
                                 new_after=last)
    new_dates = int((df['Date'] > last).sum())
    logger.info("Rates cache: merged — %d new date(s) after %s; last date %s",
                new_dates, last.date(), df['Date'].iloc[-1].date())
    return df, src


def get_rates(start_date=None, end_date=None, mode='EOD', stale_data_action=None,
              alert_fn=None, cache_mode='use', now=None, cache_dir=None) -> pd.DataFrame:
    """
    Rates history for the pipeline (Treasury / NY Fed primary, FRED fallback,
    H2 window rules), served from the incremental cache.

    cache_mode : 'use' (default) | 'refresh' (full rebuild, then save) |
                 'off' (ignore the cache entirely, never write it).
    The cache always covers config.RATES_START_DATE → today; a run with an
    explicit end_date, or a start_date before RATES_START_DATE, bypasses it.
    Raises StaleDataError ('abort' mode; cache left untouched) and
    RatesUnavailableError (sources down and no valid cache).
    """
    if cache_mode not in ('use', 'refresh', 'off'):
        raise ValueError(f"cache_mode must be 'use', 'refresh' or 'off', got {cache_mode!r}")
    if mode != 'EOD':
        return FetchRates(start_date=start_date, end_date=end_date, mode=mode)  # raises
    if alert_fn is None:
        from utils.pipeline import send_alert as alert_fn
    reset_treasury_memo()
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
            logger.info("Rates cache: disabled (--no-cache) — full build, cache not read or written")
        have_cache = (cache_mode == 'refresh'
                      and os.path.exists(_paths(cache_dir)[1]))
        full_start = start_date if bypass else config.RATES_START_DATE
        df, src = _full_build(full_start, end_date, stale_data_action, alert_fn,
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
