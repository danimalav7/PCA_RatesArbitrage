# Opt-in live probe: ONE request per source (Treasury, NY Fed, FRED).
# Skipped unless RUN_LIVE_TESTS=1. Never sets or prints a FRED API key: the
# key is removed from the environment so FRED uses the keyless CSV endpoint.
import datetime as dt
import os
import unittest
from unittest import mock

import support
from support import fr

LIVE = os.environ.get('RUN_LIVE_TESTS') == '1'


@unittest.skipUnless(LIVE, "live probe: set RUN_LIVE_TESTS=1 to run (one request per source)")
class LiveProbe(unittest.TestCase):
    def setUp(self):
        support.LIVE_HOSTS.update({'home.treasury.gov', 'markets.newyorkfed.org',
                                   'fred.stlouisfed.org'})
        self.addCleanup(support.LIVE_HOSTS.clear)
        env = {k: v for k, v in os.environ.items() if k != 'FRED_API_KEY'}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        fr.reset_fred_circuit()
        fr.reset_nyfed_circuit()
        fr.reset_treasury_memo()
        self.start = (dt.date.today() - dt.timedelta(days=10)).isoformat()

    def test_treasury(self):
        raw = fr._download_treasury_year(dt.date.today().year)
        self.assertIsNotNone(raw)
        self.assertIn('Date', raw.columns)

    def test_nyfed(self):
        s = fr.fetch_effr_nyfed(self.start, dt.date.today().isoformat())
        self.assertGreater(len(s), 0)

    def test_fred(self):
        s = fr._fetch_fred_series('DGS10', self.start, None)
        self.assertGreater(len(s), 0)


if __name__ == '__main__':
    unittest.main()
