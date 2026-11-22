"""Console logging configuration shared by all scripts."""

from __future__ import annotations

import logging as _logging


def get_logger(name: str = "ntn", level: int = _logging.INFO) -> _logging.Logger:
    """Return a logger that prints ``HH:MM:SS level name: message`` to stderr."""
    logger = _logging.getLogger(name)
    if not logger.handlers:
        handler = _logging.StreamHandler()
        handler.setFormatter(
            _logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger
