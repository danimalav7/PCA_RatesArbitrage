# ============================================================================
# utils/redact.py — keep secrets out of logs, exceptions and alert emails
# ============================================================================
# redact(text)      api_key=<value>         → api_key=REDACTED
#                   'api_key': '<value>'    → 'api_key': 'REDACTED'
#                   the literal FRED_API_KEY value (if set), anywhere → REDACTED
# RedactFilter      logging.Filter installed on every handler by
#                   utils.pipeline.setup_logging(): redacts the formatted
#                   message, the exception text / traceback and stack info.
# ============================================================================

import logging
import os
import re

REDACTED = 'REDACTED'
_QUERY = re.compile(r'(?i)(api_key=)[^&\s\'"<>]+')
_MAPPING = re.compile(r'(?i)([\'"]api_key[\'"]\s*:\s*[\'"])[^\'"]+')
_ENV_KEYS = ('FRED_API_KEY',)
_MIN_LITERAL = 8           # never blank short strings that happen to match


def redact(text) -> str:
    """Return text (str() of any object) with API keys replaced by REDACTED."""
    if text is None:
        return text
    s = text if isinstance(text, str) else str(text)
    s = _QUERY.sub(r'\1' + REDACTED, s)
    s = _MAPPING.sub(r'\1' + REDACTED, s)
    for name in _ENV_KEYS:
        val = os.environ.get(name)
        if val and len(val) >= _MIN_LITERAL:
            s = s.replace(val, REDACTED)
    return s


class RedactFilter(logging.Filter):
    """Handler filter: redacts message, args, exception text and stack info in place."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:                       # bad format args: keep raw parts
            msg = f"{record.msg} {record.args}"
        record.msg, record.args = redact(msg), None
        if record.exc_info:
            text = logging.Formatter().formatException(record.exc_info)
            record.exc_text = redact(text)
            record.exc_info = None              # formatters then use exc_text only
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


def install_redaction(logger: logging.Logger = None) -> None:
    """Add one RedactFilter to every handler of `logger` (default: root)."""
    lg = logger or logging.getLogger()
    for h in lg.handlers:
        if not any(isinstance(f, RedactFilter) for f in h.filters):
            h.addFilter(RedactFilter())
