"""Structured (JSON) logging with a request ID on every line.

Why JSON: in production, logs go to a log system (CloudWatch, Cloud Logging, Loki...).
One JSON object per line can be searched and graphed by field, e.g.
    level = "ERROR"   or   event = "rag_answer" AND llm_ms > 30000
Plain text lines can only be grepped.

Why a request ID: one question produces several log lines (request, retrieval, LLM...).
The same request_id on all of them lets you follow ONE request through the logs.
The ID is also returned in the X-Request-ID response header, so a user's bug report
("it failed, request id abc123") leads straight to the right log lines.

Usage:  logger.info("rag_answer", extra={"llm_ms": 1234, "found": True})
        -> {"level": "INFO", "event": "rag_answer", "request_id": "...", "llm_ms": 1234, ...}
"""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime

# A ContextVar is like a global variable, but each request has its own value
# (similar to AsyncLocalStorage in Node.js).
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# Attributes every LogRecord has; anything else was passed by us through `extra=`.
_STANDARD_ATTRS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        entry |= {k: v for k, v in record.__dict__.items() if k not in _STANDARD_ATTRS}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class TextFormatter(logging.Formatter):
    """Readable format for local development (LOG_FORMAT=text)."""

    def format(self, record: logging.LogRecord) -> str:
        extras = {k: v for k, v in record.__dict__.items() if k not in _STANDARD_ATTRS}
        line = (
            f"{record.levelname:<7} [{request_id_var.get()}] {record.name}: {record.getMessage()}"
        )
        if extras:
            line += "  " + " ".join(f"{k}={v}" for k, v in extras.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(level: str, log_format: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if log_format == "json" else TextFormatter())
    handler.set_name("app")
    root = logging.getLogger()
    # Replace only OUR previous handler (no duplicate lines if called twice);
    # keep handlers added by others (pytest's log capture, a cloud log agent...).
    root.handlers = [h for h in root.handlers if h.get_name() != "app"] + [handler]
    root.setLevel(level)
    # Third-party libraries are chatty at INFO; keep only their warnings.
    for noisy in ("httpx", "httpx2", "httpcore", "chromadb", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
