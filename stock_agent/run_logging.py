"""Local diagnostics. Callers pass operational metadata only, never raw payloads."""
import logging
from logging.handlers import RotatingFileHandler
from threading import Lock
from time import perf_counter

logger = logging.getLogger("stock_agent.runs")
logger.addHandler(logging.NullHandler())
logger.propagate = False
_lock = Lock()


def configure(path):
    """Streamlit reruns the entry point for every interaction."""
    with _lock:
        if any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
            return
        handler = RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.info("event=logging_ready")


def event(state, name, *, level=logging.INFO, started=None, **fields):
    if started is not None:
        fields["elapsed_ms"] = round((perf_counter() - started) * 1000)
    logger.log(level, "run=%s ticker=%s mode=%s event=%s %s",
               state.get("run_id", "-"), state.get("ticker", "-"), state.get("mode", "-"),
               name, " ".join(f"{k}={v}" for k, v in fields.items()))
