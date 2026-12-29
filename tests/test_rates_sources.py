# Rates data layer: source order (H5), cache (H3), fill rules (H2), staleness,
# publish cutoff, retries / circuit breakers (H4). All network mocked.
import datetime as dt
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from support import (SourcesTestCase, Resp, NOW, ET, TRE_YEARS, BLOCKED,
                     config, fr, rc)

TEN = list(config.TENORS)
D22, D23 = pd.Timestamp('2026-12-22'), pd.Timestamp('2026-12-23')


def tre_value(date, tenor):
    """Fixture Treasury value (decimal) for a date and tenor label ('10Yr')."""
    col = {v: k for k, v in config.TREASURY_TENOR_MAP.items()}[tenor]
    raw = TRE_YEARS[date.year]
    row = raw[raw['Date'] == date.strftime('%m/%d/%Y')]
    return float(row[col].iloc[0]) / 100


class ColdBuild(SourcesTestCase):
    def setUp(self):
        super().setUp()
        self.W.asof.update(nyfed=D22, fred=D22)          # NY Fed / FRED publish T+1

    def test_all_sources_up(self):
        d = self.cache_dir()
        out = self.run_rates(d)
        lab = self.labels(d)
        self.assertEqual(out['Date'].iloc[-1], D23)
        self.assertTrue((lab[TEN] == 'treasury').all().all())
        self.assertTrue((lab.loc[lab.index < D23, 'FedFunds'] == 'nyfed').all())
        self.assertEqual(lab.at[D23, 'FedFunds'], 'ffill')
        self.assertEqual(self.log.warnings(), [])
        self.assertEqual(self.alerts, [])
        o = out.set_index('Date')
        self.assertAlmostEqual(o.at[D22, '10Yr'], tre_value(D22, '10Yr'), places=12)
        self.assertEqual(BLOCKED, [])

    def test_rebuild_requests_treasury_year_by_year_with_pauses(self):
        d = self.cache_dir()
        self.run_rates(d, cache_mode='refresh')
        years = [int(u.split('csv/')[1].split('/')[0]) for u in self.W.calls['treasury']]
        self.assertEqual(years, [2025, 2026])
        self.assertEqual(self.sleeps.count(config.TREASURY_YEAR_GAP_S), 1)
        self.assertEqual(len(self.W.calls['nyfed']), 1)

    def test_treasury_down_builds_from_fred(self):
        self.W.mode['treasury'] = 'down'
        d = self.cache_dir()
        out = self.run_rates(d)
        lab = self.labels(d)
        self.assertTrue((lab[TEN] == 'fred').all().all())
        self.assertEqual(out['Date'].iloc[-1], D22)       # FRED lags a day → stale (warn mode)
        self.assertTrue(any(s.startswith('STALE DATA') for s, _ in self.alerts))

    def test_no_fedfunds_source_and_no_cache_raises(self):
        self.W.mode['nyfed'] = 'down'
        self.W.mode['fred'] = lambda url, p: (Resp(503, 'x') if 'DFF' in url
                                              else self.W.serve('fred', url, p))
        d = self.cache_dir()
        with self.assertRaises(rc.RatesUnavailableError):
            self.run_rates(d)
        self.assertFalse(os.path.isdir(d) and os.listdir(d))

    def test_all_down_no_cache_raises_and_writes_nothing(self):
        for s in self.W.mode:
            self.W.mode[s] = 'down'
        d = self.cache_dir()
        with self.assertRaises(rc.RatesUnavailableError):
            self.run_rates(d)
        self.assertFalse(os.path.isdir(d) and os.listdir(d))

    def test_cache_off_never_writes(self):
        d = self.cache_dir()
        out = self.run_rates(d, cache_mode='off')
        self.assertEqual(out['Date'].iloc[-1], D23)
        self.assertFalse(os.path.exists(d))

    def test_treasury_csv_without_30yr_column_is_accepted(self):
        csv = TRE_YEARS[2025].drop(columns=['30 Yr']).to_csv(index=False)
        self.W.mode['treasury'] = lambda url, p: Resp(200, csv)
        raw = fr._download_treasury_year(2025)
        self.assertIsNotNone(raw)
        self.assertNotIn('30 Yr', raw.columns)

    def test_treasury_html_page_is_rejected(self):
        self.W.mode['treasury'] = lambda url, p: Resp(200, '<html>maintenance</html>', 'text/html')
        self.assertIsNone(fr._download_treasury_year(2026))


class WarmRuns(SourcesTestCase):
    """A cache built with all sources up, then its last 5 rows removed."""

    def setUp(self):
        super().setUp()
        self.W.asof.update(nyfed=D22, fred=D22)
        self.d = self.cache_dir()
        self.ref = self.run_rates(self.d).set_index('Date')
        self.truncate_cache(self.d, 5)
        self.before = self.labels(self.d)
        self.last = self.before.index[-1]
        self.log.recs.clear()
        self.alerts.clear()

    def new_labels(self):
        lab = self.labels(self.d)
        return lab.loc[lab.index > self.last]

    def test_all_up_refills_and_keeps_existing_labels(self):
        out = self.run_rates(self.d).set_index('Date')
        lab = self.labels(self.d)
        self.assertEqual(out.index[-1], D23)
        self.assertEqual(len(lab) - len(self.before), 5)
        pd.testing.assert_frame_equal(lab.loc[self.before.index], self.before)
        np.testing.assert_array_equal(out[TEN].to_numpy(), self.ref[TEN].to_numpy())
        self.assertEqual(self.log.warnings(), [])

    def test_treasury_down_tenors_from_fred(self):
        self.W.mode['treasury'] = 'down'
        self.run_rates(self.d)
        new = self.new_labels()
        self.assertTrue((new[TEN] == 'fred').all().all())
        self.assertEqual(new.index[-1], D22)
        self.assertTrue(any(s.startswith('STALE DATA') for s, _ in self.alerts))

    def test_nyfed_down_fedfunds_from_fred_dff(self):
        self.W.mode['nyfed'] = 'down'
        self.run_rates(self.d)
        new = self.new_labels()
        self.assertTrue((new.loc[new.index <= D22, 'FedFunds'] == 'fred').all())
        self.assertTrue((new[TEN] == 'treasury').all().all())
        self.assertEqual(len([w for w in self.log.warnings() if 'NY Fed' in w]), 1)
        self.assertEqual(self.alerts, [])

    def test_fred_down_skips_cross_check_once(self):
        self.W.mode['fred'] = 'down'
        self.run_rates(self.d)
        self.assertEqual(len(self.log.grep('Cross-check Treasury vs FRED skipped')), 1)
        self.assertEqual(self.alerts, [])
        new = self.new_labels()
        self.assertTrue((new[TEN] == 'treasury').all().all())

    def test_all_down_abort_raises_and_leaves_cache_unchanged(self):
        for s in self.W.mode:
            self.W.mode[s] = 'down'
        h0 = self.file_hashes(self.d)
        with self.assertRaises(fr.StaleDataError):
            self.run_rates(self.d, stale_data_action='abort')
        self.assertEqual(self.file_hashes(self.d), h0)
        self.assertEqual(self.sleeps.count(config.STALE_RETRY_WAIT_S), config.STALE_RETRY_ATTEMPTS)
        self.assertEqual(sum(s.startswith('STALE DATA') for s, _ in self.alerts), 1)

    def test_all_down_warn_continues_on_the_cache(self):
        for s in self.W.mode:
            self.W.mode[s] = 'down'
        out = self.run_rates(self.d, stale_data_action='warn')
        self.assertEqual(out['Date'].iloc[-1], self.last)

    def test_treasury_fred_mismatch_warns_once_and_keeps_treasury(self):
        d = pd.Timestamp('2026-12-18')
        tv = tre_value(d, '10Yr')
        self.W.fred_edit[('DGS10', '2026-12-18')] = round(tv * 100 + 0.008, 4)    # +0.8 bp
        out = self.run_rates(self.d).set_index('Date')
        mism = [w for w in self.log.warnings() if 'Cross-check Treasury vs FRED' in w and 'differ' in w]
        self.assertEqual(len(mism), 1)
        self.assertEqual([s for s, _ in self.alerts], ['DATA WARNING — Treasury vs FRED mismatch'])
        self.assertEqual(out.at[d, '10Yr'], tv)

    def test_small_difference_does_not_warn(self):
        tv = tre_value(pd.Timestamp('2026-12-18'), '10Yr')
        self.W.fred_edit[('DGS10', '2026-12-18')] = round(tv * 100 + 0.004, 4)    # 0.4 bp
        self.run_rates(self.d)
        self.assertEqual(self.log.warnings(), [])
        self.assertEqual(self.alerts, [])

    def test_ffill_fedfunds_replaced_when_nyfed_publishes(self):
        self.run_rates(self.d)
        self.assertEqual(self.labels(self.d).at[D23, 'FedFunds'], 'ffill')
        self.W.asof['nyfed'] = D23
        self.run_rates(self.d, now=dt.datetime(2026, 12, 24, 10, 0, tzinfo=ET))
        self.assertEqual(self.labels(self.d).at[D23, 'FedFunds'], 'nyfed')
        self.assertTrue(self.log.grep("'ffill'/'missing' cell(s) replaced"))

    def test_corrupt_cache_rebuilt_with_warning(self):
        p = os.path.join(self.d, rc.RATES_FILE)
        pd.read_parquet(p).rename(columns={'10Yr': 'TenYr'}).to_parquet(p)
        out = self.run_rates(self.d).set_index('Date')
        self.assertTrue(any('Rates cache' in w and 'invalid' in w.lower() for w in self.log.warnings()))
        np.testing.assert_array_equal(out[TEN].to_numpy(), self.ref[TEN].to_numpy())
        self.assertIsNotNone(rc.load_cache(self.d, now=NOW))

    def test_stale_then_treasury_posts_during_retries(self):
        self.W.asof['treasury'] = D22
        n = {'k': 0}

        def late(url, p):
            n['k'] += 1
            if n['k'] > 1:
                self.W.asof['treasury'] = D23
            return self.W.serve('treasury', url, p)
        self.W.mode['treasury'] = late
        out = self.run_rates(self.d, stale_data_action='abort')
        self.assertEqual(out['Date'].iloc[-1], D23)
        self.assertGreaterEqual(self.sleeps.count(config.STALE_RETRY_WAIT_S), 1)


class PublishCutoff(SourcesTestCase):
    """18:00 ET cutoff (TREASURY_PUBLISH_HOUR_ET), both sides. 12-23 is a Wednesday."""

    def at(self, h, m=0, day=23):
        return dt.datetime(2026, 12, day, h, m, tzinfo=ET)

    def test_boundary(self):
        self.assertEqual(config.TREASURY_PUBLISH_HOUR_ET, 18)
        self.assertEqual(fr.expected_last_business_day(self.at(17, 59)), D22)
        self.assertEqual(fr.early_today(self.at(17, 59)), D23)
        self.assertEqual(fr.expected_last_business_day(self.at(18, 0)), D23)
        self.assertIsNone(fr.early_today(self.at(18, 0)))
        self.assertIsNone(fr.early_today(self.at(10, day=25)))            # holiday
        self.assertIsNone(fr.early_today(self.at(10, day=26)))            # Saturday
        self.assertIsNone(fr.early_today(self.at(10), end_date='2026-12-22'))
        utc = dt.datetime(2026, 12, 23, 22, 59, tzinfo=dt.timezone.utc)   # 17:59 ET
        self.assertEqual(fr.early_today(utc), D23)

    def test_hour_comes_from_config_and_is_validated(self):
        with mock.patch.object(config, 'TREASURY_PUBLISH_HOUR_ET', 16):
            self.assertEqual(fr.expected_last_business_day(self.at(17)), D23)
        with mock.patch.object(config, 'TREASURY_PUBLISH_HOUR_ET', 24):
            with self.assertRaisesRegex(ValueError, 'TREASURY_PUBLISH_HOUR_ET'):
                config.config_validate()

    def test_before_cutoff_not_posted_expects_previous_day(self):
        self.W.asof.update(treasury=D22, nyfed=pd.Timestamp('2026-12-19'), fred=D22)
        d = self.cache_dir()
        out = self.run_rates(d, now=self.at(17, 59), stale_data_action='abort')
        self.assertEqual(out['Date'].iloc[-1], D22)
        self.assertEqual(self.log.grep('retrying'), [])
        self.assertTrue(self.log.grep("has not posted today's curve"))

    def test_before_cutoff_posted_uses_todays_curve(self):
        self.W.asof.update(treasury=D23, nyfed=D22, fred=D22)
        d = self.cache_dir()
        out = self.run_rates(d, now=self.at(10), stale_data_action='abort')
        self.assertEqual(out['Date'].iloc[-1], D23)
        lab = self.labels(d)
        self.assertTrue((lab.loc[D23, TEN] == 'treasury').all())
        self.assertEqual(lab.at[D23, 'FedFunds'], 'ffill')
        self.assertTrue(self.log.grep("has posted today's curve"))

    def test_at_cutoff_not_posted_is_stale(self):
        self.W.asof.update(treasury=D22, nyfed=D22, fred=D22)
        d = self.cache_dir()
        with self.assertRaises(fr.StaleDataError):
            self.run_rates(d, now=self.at(18, 0), stale_data_action='abort')
        self.assertEqual(len(self.log.grep('retrying')), config.STALE_RETRY_ATTEMPTS)


class NyFedFetch(SourcesTestCase):
    def test_retries_then_succeeds(self):
        seq = [503, 503]

        def flaky(url, p):
            return Resp(seq.pop(0), 'err') if seq else self.W.serve('nyfed', url, p)
        self.W.mode['nyfed'] = flaky
        s = fr.fetch_effr_nyfed('2026-12-01', '2026-12-22')
        self.assertEqual(s.index[-1], D22)
        self.assertEqual(self.sleeps, list(config.NYFED_RETRY_WAITS_S[:2]))

    def test_always_failing_trips_breaker(self):
        self.W.mode['nyfed'] = 503
        with self.assertRaises(fr.NyFedFetchError):
            fr.fetch_effr_nyfed('2026-12-01', '2026-12-22')
        self.assertEqual(len(self.W.calls['nyfed']), config.NYFED_MAX_ATTEMPTS)
        self.assertTrue(fr.nyfed_circuit_open())
        with self.assertRaises(fr.NyFedFetchError):
            fr.fetch_effr_nyfed('2026-12-01', '2026-12-22')
        self.assertEqual(len(self.W.calls['nyfed']), config.NYFED_MAX_ATTEMPTS)   # no new calls

    def test_html_page_is_an_error(self):
        self.W.mode['nyfed'] = lambda url, p: Resp(200, '<html>maintenance</html>', 'text/html')
        with self.assertRaises(fr.NyFedFetchError):
            fr.fetch_effr_nyfed('2026-12-01', '2026-12-22')


class FredFetch(SourcesTestCase):
    def test_retry_then_success(self):
        seq, n = [403, 403], []

        def flaky(url, p):
            n.append(url)
            return Resp(seq.pop(0), 'denied') if seq else self.W.serve('fred', url, p)
        self.W.mode['fred'] = flaky
        s = fr._fetch_fred_series('DGS10', '2026-12-01', None)
        self.assertEqual(s.index[-1], D22)
        self.assertEqual(len(n), 3)

    def test_404_is_not_retried(self):
        self.W.mode['fred'] = 404
        with self.assertRaises(fr.FredFetchError):
            fr._fetch_fred_series('DGS10', '2026-12-01', None)
        self.assertEqual(len(self.W.calls['fred']), 1)

    def test_circuit_breaker_skips_later_series(self):
        self.W.mode['fred'] = 403
        with self.assertRaises(fr.FredFetchError):
            fr._fetch_fred_series('DGS1MO', '2026-12-01', None)
        n = len(self.W.calls['fred'])
        self.assertTrue(fr.fred_circuit_open())
        with self.assertRaises(fr.FredFetchError):
            fr._fetch_fred_series('DGS10', '2026-12-01', None)
        self.assertEqual(len(self.W.calls['fred']), n)

    def test_api_path_with_fake_key(self):
        from support import FAKE_KEY
        with mock.patch.dict(os.environ, {'FRED_API_KEY': FAKE_KEY}):
            s = fr._fetch_fred_series('DGS10', '2026-12-01', None)
        self.assertTrue(self.W.fred_api_used)
        self.assertEqual(s.index[-1], D22)


class RequestHygiene(SourcesTestCase):
    """Nothing from the environment (email, .netrc, proxy credentials) reaches a request."""

    def setUp(self):
        super().setUp()
        import requests
        import requests.adapters as ra
        netrc = os.path.join(self.tmp, 'netrc')
        with open(netrc, 'w') as f:
            for host in ('fred.stlouisfed.org', 'api.stlouisfed.org', 'markets.newyorkfed.org',
                         'home.treasury.gov'):
                f.write(f"machine {host} login u password SECRETPW\n")
        os.chmod(netrc, 0o600)
        os.environ.update(ALERT_EMAIL_FROM='someone@example.com', NETRC=netrc,
                          HTTPS_PROXY='http://user:pw@proxy.invalid:9',
                          HTTP_PROXY='http://user:pw@proxy.invalid:9')
        self.sent = []

        def capture(adapter, request, **kw):
            self.sent.append((request.url, dict(request.headers), kw.get('proxies')))
            r = requests.Response()
            r.status_code = 200
            r.request = request
            r._content = self.body
            r.raw = None
            return r
        for p in (mock.patch.object(ra.HTTPAdapter, 'send', capture),
                  mock.patch.object(fr, '_fred_session', None),
                  mock.patch.object(fr, '_nyfed_session', None),
                  mock.patch.object(fr, '_treasury_session', None)):
            p.start()
            self.addCleanup(p.stop)

    def assertClean(self):
        import requests
        self.assertTrue(self.sent)
        url, h, prox = self.sent[-1]
        blob = repr(self.sent)
        self.assertEqual(h.get('User-Agent'), requests.utils.default_user_agent())
        self.assertNotIn('Authorization', h)
        for secret in ('someone@example.com', 'SECRETPW', 'user:pw'):
            self.assertNotIn(secret, blob)

    def test_fred(self):
        self.body = b'observation_date,DGS10\n2026-12-22,4.1\n'
        fr._fetch_fred_series('DGS10', '2026-12-17', None)
        self.assertClean()

    def test_nyfed(self):
        self.body = b'{"refRates": []}'
        fr.fetch_effr_nyfed('2026-12-01', '2026-12-22')
        self.assertClean()

    def test_treasury(self):
        self.body = TRE_YEARS[2026].head(3).to_csv(index=False).encode()
        fr._download_treasury_year(2026)
        self.assertClean()


class EscalationLabels(unittest.TestCase):
    def test_table_matches_spec(self):
        from signals.zscore import escalation_label

        def expected(e, v):                      # written from the spec, not the code
            if e is None or v is None:
                return 'UNKNOWN'
            if e == 0:
                return 'EXIT TRIGGER'
            if e < 2:
                return 'WARNING'
            return 'MONITOR' if v < 3 else 'CLEAR'
        for e in (None, 0, 1, 2):
            for v in (None, 0, 1, 2, 3):
                self.assertEqual(escalation_label(e, v, 2, 3), expected(e, v), (e, v))


if __name__ == '__main__':
    unittest.main()
