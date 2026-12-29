# Tests

Run everything (no network; the live probe is skipped) from the repo root:

    .venv/bin/python -m unittest discover -s tests -v

Opt-in live probe, one request per source (Treasury, NY Fed, FRED keyless CSV):

    RUN_LIVE_TESTS=1 .venv/bin/python -m unittest discover -s tests -p test_live.py -v

| File | Covers |
|---|---|
| `test_redaction.py` | API keys never reach the log file, console, tracebacks or alert emails |
| `test_adf_engine.py` | rolling ADF: numpy engine vs statsmodels (lags, gates, p ≤ 1e-10), AIC-tie and degenerate-window fallbacks, `ADF_ENGINE` validation |
| `test_acf_horizons.py` | rolling ACF horizons: none before a full 252-residual window (counted from the first valid residual, per tenor), values from then on equal to the previous rule |
| `test_rates_sources.py` | source order (Treasury / NY Fed → FRED), rates cache, fill rules, staleness, 18:00 ET cutoff, retries and circuit breakers, request hygiene, escalation labels |
| `test_live.py` | opt-in live probe |

`support.py` installs a DNS guard (any non-local host is blocked), mocks the
three sources from `fixtures/` (88 KB of recorded CSV: Treasury 2025–2026, NY Fed
EFFR, FRED DGS*/DFF; no keys or personal data) and removes `FRED_API_KEY` /
`ALERT_*` / proxy variables from the environment for each test. Tests use a
short history (`RATES_START_DATE` = 2025-06-02) and a fake key where one is needed.
