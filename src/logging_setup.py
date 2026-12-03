"""Logging, plus the row-count audit trail.

Every filtering step in the pipeline goes through `log_filter_step` so that
the drop from the full PUMS file down to the target population can be
reconstructed from the log alone.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from typing import Any

from . import config

_FILTER_TRAIL: list[dict[str, Any]] = []


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging to both console and a timestamped file."""
    config.ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = config.LOG_DIR / f"pipeline_{stamp}.log"

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-14s | %(message)s",
        datefmt="%H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    log = logging.getLogger("pipeline")
    log.info("Logging to %s", log_path)
    return log


def log_filter_step(logger: logging.Logger, step: str, before: int,
                    after: int, rule: str) -> None:
    """Record and log a single filtering step with before/after counts."""
    dropped = before - after
    pct = (dropped / before * 100) if before else 0.0
    _FILTER_TRAIL.append({
        "step": step,
        "rule": rule,
        "rows_before": before,
        "rows_after": after,
        "rows_dropped": dropped,
        "pct_dropped": round(pct, 2),
    })
    logger.info(
        "FILTER | %-28s | %s | before=%7d  after=%7d  dropped=%7d (%.2f%%)",
        step, rule, before, after, dropped, pct,
    )


def get_filter_trail() -> list[dict[str, Any]]:
    """Return a copy of every filter step recorded so far."""
    return list(_FILTER_TRAIL)


def reset_filter_trail() -> None:
    _FILTER_TRAIL.clear()
