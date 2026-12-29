# Secrets never reach logs, tracebacks or alert emails (H6 step 1).
# A local HTTP server (127.0.0.1) stands in for FRED; the key is fake.
import http.server
import io
import json
import logging
import os
import shutil
import socket
import socketserver
import sys
import tempfile
import threading
import unittest
from unittest import mock

from support import FAKE_KEY, fr, BLOCKED   # installs the network guard
import requests
import utils.pipeline as pipeline
from utils.redact import redact, RedactFilter


class _FredHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if 'series_id=BAD' in self.path:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'server error')
            return
        body = json.dumps({'observations': [{'date': '2026-12-22', 'value': '4.10'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class RedactUnit(unittest.TestCase):
    def test_patterns(self):
        with mock.patch.dict(os.environ, {'FRED_API_KEY': FAKE_KEY}):
            s = (f"GET /x?series_id=DGS10&api_key={FAKE_KEY}&file_type=json "
                 f"{{'api_key': '{FAKE_KEY}'}} bare {FAKE_KEY}")
            out = redact(s)
        self.assertNotIn(FAKE_KEY, out)
        self.assertIn('api_key=REDACTED&file_type=json', out)
        self.assertIn("'api_key': 'REDACTED'", out)
        self.assertEqual(redact(None), None)
        self.assertEqual(redact('nothing secret'), 'nothing secret')


class RedactEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='pca_redact_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.srv = _Server(('127.0.0.1', 0), _FredHandler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        base = f"http://127.0.0.1:{self.srv.server_address[1]}/fred/series/observations"
        root = logging.getLogger()
        saved, level = root.handlers[:], root.level
        root.handlers = []
        self.stderr = io.StringIO()
        self.sent_mail = []
        test = self

        class FakeSMTP:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def starttls(self):
                pass

            def login(self, *a):
                pass

            def sendmail(self, frm, to, msg):
                test.sent_mail.append(msg)

        u3 = logging.getLogger('urllib3')
        patches = [
            mock.patch.dict(os.environ, {'FRED_API_KEY': FAKE_KEY,
                                         'ALERT_EMAIL_FROM': 'from@example.invalid',
                                         'ALERT_EMAIL_TO': 'to@example.invalid',
                                         'ALERT_EMAIL_PASSWORD': 'not-a-password'}),
            mock.patch.object(sys, 'stderr', self.stderr),
            mock.patch.object(fr, '_FRED_API_URL', base),
            mock.patch.object(fr, '_fred_session', None),
            mock.patch.object(fr.time, 'sleep', lambda s: None),
            mock.patch('smtplib.SMTP', FakeSMTP),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        fr.reset_fred_circuit()
        self.addCleanup(fr.reset_fred_circuit)

        def restore():
            for h in root.handlers:
                h.close()
            root.handlers = saved
            root.setLevel(level)
            u3.setLevel(logging.NOTSET)
        self.addCleanup(restore)
        self.log_path = pipeline.setup_logging(log_dir=self.tmp, log_file='t.log')

    def everything_written(self):
        for h in logging.getLogger().handlers:
            h.flush()
        with open(self.log_path, encoding='utf-8') as f:
            text = f.read()
        return text, self.stderr.getvalue(), '\n'.join(self.sent_mail)

    def test_fake_key_appears_nowhere(self):
        log = logging.getLogger('test.redaction')
        self.assertEqual(logging.getLogger('urllib3').level, logging.WARNING)
        for h in logging.getLogger().handlers:
            self.assertTrue(any(isinstance(f, RedactFilter) for f in h.filters))

        # 1. a library re-enables urllib3 DEBUG: its request lines carry the key
        logging.getLogger('urllib3').setLevel(logging.DEBUG)
        s = fr._fetch_fred_series('DGS10', '2026-12-01', None)
        self.assertEqual(len(s), 1)

        # 2. forced request errors, logged with tracebacks
        try:
            fr._fetch_fred_series('BAD', '2026-12-01', None)
        except fr.FredFetchError:
            log.exception("forced FRED failure")
        closed = socket.socket()
        closed.bind(('127.0.0.1', 0))
        port = closed.getsockname()[1]
        closed.close()
        try:
            requests.get(f"http://127.0.0.1:{port}/fred/series/observations",
                         params={'series_id': 'DGS10', 'api_key': FAKE_KEY}, timeout=2)
        except requests.RequestException:
            log.exception("forced connection error")
        try:
            raise RuntimeError(f"wrapped: https://api.stlouisfed.org/x?api_key={FAKE_KEY}")
        except RuntimeError:
            log.error("error with exc_info", exc_info=True)

        # 3. %-args, a params dict, stack info
        log.debug("url %s", f"https://api.stlouisfed.org/x?api_key={FAKE_KEY}&file_type=json")
        log.warning("params %s", {'series_id': 'DGS10', 'api_key': FAKE_KEY})
        log.info("bare key %s", FAKE_KEY, stack_info=True)

        # 4. an alert email whose subject and body carry the key
        pipeline.send_alert(subject=f"subject api_key={FAKE_KEY}",
                            body=f"body https://x/?api_key={FAKE_KEY}\n{FAKE_KEY}")

        text, err, mail = self.everything_written()
        self.assertTrue(self.sent_mail, "alert was not sent through the fake SMTP")
        self.assertIn('api_key=REDACTED', text)
        self.assertIn('Traceback', text)
        self.assertIn('forced connection error', text)
        for where, blob in (('log file', text), ('console', err), ('alert email', mail)):
            self.assertNotIn(FAKE_KEY, blob, f"fake key found in the {where}")
        self.assertEqual(BLOCKED, [])


if __name__ == '__main__':
    unittest.main()
