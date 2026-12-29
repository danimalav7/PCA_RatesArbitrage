# ============================================================================
# tests/support.py — shared helpers: network guard, fixtures, mocked sources
# ============================================================================
# Importing this module installs a DNS guard: any lookup of a non-local host
# raises, so an unmocked request fails loudly instead of going live.
# test_live.py (opt-in, RUN_LIVE_TESTS=1) is the only place that lifts it.
#
# Fixtures (tests/fixtures/, ~88 KB, plain text, no keys or personal data):
#   treasury_2025.csv, treasury_2026.csv  Treasury par curve CSVs as served
#                                          (recorded 2026-12-27, through 12-24)
#   nyfed_effr.csv                         NY Fed EFFR 2025-01-02 → 2026-12-23
#   fred.csv                               FRED DGS*/DFF in percent,
#                                          2025-01-01 → 2026-12-22
# ============================================================================

import datetime as dt
import json
import logging
import os
import shutil
import socket
import sys
import tempfile
import unittest
from unittest import mock
from zoneinfo import ZoneInfo

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import pandas as pd          # noqa: E402
import requests              # noqa: E402

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
ET = ZoneInfo('America/New_York')
NOW = dt.datetime(2026, 12, 23, 18, 0, tzinfo=ET)          # expected last date = 12-23
FAKE_KEY = 'fakeFREDkey0123456789abcdef00000'               # never a real key

# ── network guard ────────────────────────────────────────────────────────────
_real_getaddrinfo = socket.getaddrinfo
LOCAL = {'localhost', '127.0.0.1', '::1'}
BLOCKED = []
LIVE_HOSTS = set()            # filled only by test_live.py


def _guard(host, *a, **k):
    h = host.decode() if isinstance(host, bytes) else host
    if isinstance(h, str) and h not in LOCAL and h not in LIVE_HOSTS:
        BLOCKED.append(h)
        raise OSError(f"TEST GUARD: live request blocked ({h})")
    return _real_getaddrinfo(host, *a, **k)


socket.getaddrinfo = _guard

import config                    # noqa: E402
import data.fetch_rates as fr    # noqa: E402
import data.rates_cache as rc    # noqa: E402

TRE_YEARS = {y: pd.read_csv(os.path.join(FIXTURES, f'treasury_{y}.csv'), dtype=str,
                            keep_default_na=False) for y in (2025, 2026)}
EFFR = pd.read_csv(os.path.join(FIXTURES, 'nyfed_effr.csv'), dtype={'percentRate': float}).to_dict('records')
FRED = pd.read_csv(os.path.join(FIXTURES, 'fred.csv'), index_col=0, parse_dates=True)   # percent


class Resp:
    def __init__(s, status, text='', ctype='text/csv'):
        s.status_code, s.text, s.headers, s.raw = status, text, {'content-type': ctype}, None
        s.content = text.encode()

    def json(s):
        return json.loads(s.text)

    def raise_for_status(s):
        if s.status_code != 200:
            raise requests.HTTPError(f"HTTP {s.status_code}")

    def close(s):
        pass


class World:
    """
    Recorded Treasury / NY Fed / FRED served through the real request code.
    mode per source: 'up' | 'down' (connection dropped) | int HTTP status |
    callable(url, params) -> Resp. asof per source: last date published.
    """

    def __init__(w, asof='2026-12-23'):
        w.asof = {k: pd.Timestamp(asof) for k in ('treasury', 'nyfed', 'fred')}
        w.mode = {'treasury': 'up', 'nyfed': 'up', 'fred': 'up'}
        w.calls = {'treasury': [], 'nyfed': [], 'fred': []}
        w.fred_edit = {}          # (series_id, 'YYYY-MM-DD') -> value in percent
        w.fred_api_used = False

    def serve(w, src, url, params):
        """The normal (recorded) response, bypassing a callable mode."""
        m = w.mode[src]
        w.mode[src] = 'up'
        try:
            return {'treasury': w.treasury_get, 'nyfed': w.nyfed_get, 'fred': w.fred_get}[src](url, params)
        finally:
            w.mode[src] = m

    def _fail(w, src):
        m = w.mode[src]
        if m == 'down':
            raise requests.ConnectionError("('Connection aborted.', RemoteDisconnected("
                                           "'Remote end closed connection without response'))")
        if isinstance(m, int):
            return Resp(m, 'error', 'text/html')
        return None

    def treasury_get(w, url, params=None, timeout=None, **kw):
        w.calls['treasury'].append(url)
        if callable(w.mode['treasury']):
            return w.mode['treasury'](url, params)
        r = w._fail('treasury')
        if r is not None:
            return r
        year = int(url.split('daily-treasury-rates.csv/')[1].split('/')[0])
        raw = TRE_YEARS.get(year)
        if raw is None:
            return Resp(404, 'not found', 'text/html')
        raw = raw[pd.to_datetime(raw['Date'], format='%m/%d/%Y') <= w.asof['treasury']]
        return Resp(200, raw.to_csv(index=False))

    def nyfed_get(w, url, params=None, timeout=None, **kw):
        w.calls['nyfed'].append(dict(params or {}))
        if callable(w.mode['nyfed']):
            return w.mode['nyfed'](url, params)
        r = w._fail('nyfed')
        if r is not None:
            return r
        s = pd.Timestamp(params['startDate'])
        e = min(pd.Timestamp(params['endDate']), w.asof['nyfed'])
        recs = [x for x in EFFR if s <= pd.Timestamp(x['effectiveDate']) <= e]
        return Resp(200, json.dumps({'refRates': recs}), 'application/json')

    def fred_get(w, url, params=None, timeout=None, **kw):
        api = 'api.stlouisfed.org' in url
        sid = params['series_id'] if api else url.split('id=')[-1]
        w.calls['fred'].append(sid)
        w.fred_api_used = api
        if callable(w.mode['fred']):
            return w.mode['fred'](url, params)
        r = w._fail('fred')
        if r is not None:
            return r
        x = FRED[sid].loc[:w.asof['fred']]

        def val(d, v):
            return w.fred_edit.get((sid, d.strftime('%Y-%m-%d')), None if pd.isna(v) else round(v, 4))

        if api:
            if params.get('observation_start'):
                x = x.loc[pd.Timestamp(params['observation_start']):]
            obs = [{'date': d.strftime('%Y-%m-%d'), 'value': '.' if val(d, v) is None else str(val(d, v))}
                   for d, v in x.items()]
            return Resp(200, json.dumps({'observations': obs}), 'application/json')
        if params and params.get('cosd'):
            c = pd.Timestamp(params['cosd'])
            if c <= x.index.max():
                x = x.loc[c:]                     # FRED quirk: cosd past last obs → full history
        lines = [f"{d.date()},{'' if val(d, v) is None else val(d, v)}" for d, v in x.items()]
        return Resp(200, f"observation_date,{sid}\n" + '\n'.join(lines) + '\n')


class _Sess:
    def __init__(s, fn):
        s.fn = fn

    def get(s, *a, **k):
        return s.fn(*a, **k)


class Capture(logging.Handler):
    def __init__(s):
        super().__init__(logging.DEBUG)
        s.recs = []

    def emit(s, r):
        s.recs.append(r)

    def messages(s, level=logging.INFO):
        return [r.getMessage() for r in s.recs if r.levelno >= level]

    def warnings(s):
        return s.messages(logging.WARNING)

    def grep(s, *keys):
        return [m for m in s.messages(logging.DEBUG) if any(k in m for k in keys)]


class SourcesTestCase(unittest.TestCase):
    """
    Base class: all three sources mocked (self.W), sleeps recorded
    (self.sleeps), logs captured (self.log), alerts collected (self.alerts),
    environment free of keys/alert settings, short history (2025-06-02 on).
    """
    START = '2025-06-02'

    def setUp(self):
        self.W = World()
        self.sleeps, self.alerts = [], []
        self.tmp = tempfile.mkdtemp(prefix='pca_tests_')
        env = {k: v for k, v in os.environ.items()
               if k != 'FRED_API_KEY' and not k.startswith('ALERT_') and 'PROXY' not in k.upper()}
        patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(fr, '_treasury_session', _Sess(self.W.treasury_get)),
            mock.patch.object(fr, '_nyfed_session', _Sess(self.W.nyfed_get)),
            mock.patch.object(fr, '_fred_session', _Sess(self.W.fred_get)),
            mock.patch.object(fr.time, 'sleep', self.sleeps.append),
            mock.patch.object(config, 'RATES_START_DATE', self.START),
            mock.patch.object(config, 'FRED_SERIES_GAP_S', 0),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.new_run()
        self.log = Capture()
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(self.log)
        root.setLevel(logging.DEBUG)
        self.addCleanup(root.removeHandler, self.log)
        self.addCleanup(root.setLevel, old_level)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def new_run(self):
        """A new pipeline run: breakers re-armed, Treasury memo cleared."""
        fr.reset_fred_circuit()
        fr.reset_nyfed_circuit()
        fr.reset_treasury_memo()
        self.sleeps.clear()

    def alert(self, subject, body):
        self.alerts.append((subject, body))

    def cache_dir(self, name='cache'):
        return os.path.join(self.tmp, name)

    def run_rates(self, d, now=NOW, **k):
        k.setdefault('stale_data_action', 'warn')
        self.new_run()
        return rc.get_rates(cache_dir=d, alert_fn=self.alert, now=now, **k)

    def labels(self, d):
        return pd.read_parquet(os.path.join(d, rc.SOURCE_FILE)).set_index('Date')

    def file_hashes(self, d):
        import hashlib
        out = {}
        for f in sorted(os.listdir(d)):
            with open(os.path.join(d, f), 'rb') as fh:
                out[f] = hashlib.sha256(fh.read()).hexdigest()
        return out

    def truncate_cache(self, d, drop):
        for f in (rc.RATES_FILE, rc.SOURCE_FILE):
            p = os.path.join(d, f)
            pd.read_parquet(p).iloc[:-drop].to_parquet(p)
