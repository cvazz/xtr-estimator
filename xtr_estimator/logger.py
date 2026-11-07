"""Logging setup for xtr_estimator.

Configures a handler on the ``xtr_estimator`` *package* logger (not the root
logger), so we don't hijack third-party libraries' logging. Each module keeps
``logger = setup_logger()`` but now gets a **per-module** logger
(``xtr_estimator.<module>``), so log lines are attributed to their source.

Verbosity is controlled centrally:
    - default is "normal" (INFO): curated milestones show, low-level chatter is DEBUG;
    - ``set_verbosity("quiet"|"normal"|"verbose")`` (or a level) changes it at runtime;
    - the ``XTR_LOG_LEVEL`` env var sets the initial level.
"""

import logging
import os
import sys

_PACKAGE = "xtr_estimator"
_configured = False

_NAMED_LEVELS = {
    "quiet": logging.WARNING,
    "normal": logging.INFO,
    "verbose": logging.DEBUG,
}


class CustomFormatter(logging.Formatter):
    grey = "\x1b[38;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    multiline_indent = "  "
    datefmt = "%H:%M:%S"
    fmt = "%(asctime)s: %(name)s: %(levelname)s: %(message)s (%(filename)s:%(lineno)d)"

    FORMATS = {
        logging.DEBUG: grey + fmt + reset,
        logging.INFO: grey + fmt + reset,
        logging.WARNING: yellow + fmt + reset,
        logging.ERROR: red + fmt + reset,
        logging.CRITICAL: bold_red + fmt + reset,
    }

    def format(self, record):
        if record.msg and isinstance(record.msg, str):
            record.msg = record.msg.replace("\n", "\n" + self.multiline_indent)
        return logging.Formatter(self.FORMATS.get(record.levelno), self.datefmt).format(record)


def _resolve_level(level) -> int:
    if isinstance(level, str):
        return _NAMED_LEVELS.get(level.lower(), getattr(logging, level.upper(), logging.INFO))
    return int(level)


def _initial_level() -> int:
    env = os.environ.get("XTR_LOG_LEVEL")
    return _resolve_level(env) if env else logging.INFO


def _configure(level: int) -> logging.Logger:
    """Attach the handler to the package logger once; set the level only on first setup."""
    global _configured
    pkg = logging.getLogger(_PACKAGE)
    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(CustomFormatter())
        pkg.handlers = [handler]
        pkg.propagate = False  # don't double-emit through the root logger
        pkg.setLevel(level)
        _configured = True
    return pkg


def setup_logger(log_level=None) -> logging.Logger:
    """Configure package logging (once) and return a logger named for the caller."""
    _configure(_initial_level() if log_level is None else _resolve_level(log_level))
    caller = sys._getframe(1).f_globals.get("__name__", _PACKAGE)
    return logging.getLogger(caller)


def set_verbosity(level) -> None:
    """Set the package log level: 'quiet'|'normal'|'verbose', or a level name/int."""
    _configure(_initial_level())  # ensure configured
    logging.getLogger(_PACKAGE).setLevel(_resolve_level(level))
