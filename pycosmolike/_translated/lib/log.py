"""CosmoLike's logging: rxi's log.c (log_fatal, log_warn, log_debug, ...; cocoa-cosmolike-core's log.c/src) and the
spdlog calls of the C++ files (spdlog::critical, spdlog::debug, spdlog::info, spdlog::set_level,
spdlog::cfg::load_env_levels).

The part for log.c translates rxi's log.c (its state, level names, and message format), which carries this notice:
Copyright (c) 2017 rxi, under the MIT License, whose permission notice is in this repository's LICENSE.

Stands for both by their C names (README, Conventions: Outside libraries): `log_fatal(fmt, *args)` takes the C's
printf format, `spdlog_critical(fmt, *args)` spdlog's fmt format ({}, {:d}, {:.4e}). Neither stops the program: the
C calls exit itself after log_fatal, and the translation raises SystemExit there.

log.c writes every message (its level starts at LOG_TRACE, and CosmoLike never sets it or makes it quiet) to stderr.
CosmoLike's build defines LOG_USE_COLOR (cocoa_roman_real's interface/MakefileCosmolike, under CLOG, which it sets),
so a message reads "[<date> <time>] [<level>] <file>:<line>: <message>" with log.c's ANSI escape codes: the level in
its color (trace bright blue, debug cyan, info green, warn yellow, error red, fatal magenta), the file and line in
gray. Without the macro (LOG_USE_COLOR = False here), log.c writes "<date> <time> <level> <file>:<line>: <message>",
the level padded to 5 characters, uncolored. The file and line are the Python caller's, where the C prints its own
__FILE__ and __LINE__. A printf length modifier (%ld, %zu, %lu, %lld) is dropped before Python's % formatting, which
otherwise agrees with C's for the conversions used.

spdlog's default logger writes "[<date> <time>.<ms>] [<level>] <message>" for messages at or above its level, info
to start (debug messages are hidden until spdlog_set_level(spdlog_level_debug) or SPDLOG_LEVEL=debug). Here it writes
to stderr, with log.c's messages, so that all diagnostics share one stream and stdout carries only results;
spdlog's default logger writes to stdout, in color on a terminal. {} formats a double
as fmt does (the shortest representation that reads back, "1" for 1.0, not Python's "1.0") and a bool as
"true"/"false"; other format specifications are Python's, which agree with fmt's for those used.
"""

import os
import re
import string
import sys
import time


# ---------------------------------------------------------------------------
# rxi's log.c (log.h: the levels and the macros)
# ---------------------------------------------------------------------------
LOG_TRACE = 0
LOG_DEBUG = 1
LOG_INFO = 2
LOG_WARN = 3
LOG_ERROR = 4
LOG_FATAL = 5

level_names = ["trace", "debug", "info", "warn", "error", "fatal"]

# The C's LOG_USE_COLOR, which CosmoLike's build defines; False writes log.c's uncolored format.
LOG_USE_COLOR = True

level_colors = ["\x1b[94m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[35m"]

# The static state L of log.c: the level (0, LOG_TRACE) and quiet (0), as C's static storage leaves them.
L_level = LOG_TRACE
L_quiet = 0

# A printf conversion with an optional C length modifier, which Python's % does not take.
_printf_length = re.compile(r"%([-+ #0]*(?:\*|\d+)?(?:\.(?:\*|\d+))?)(?:hh|h|ll|l|L|q|j|z|t)([diouxXeEfFgGcs])")


def _printf(fmt: str, args: tuple) -> str:
    """fmt formatted as C's printf would, by Python's %; the format itself if its conversions do not match the
    arguments (where C's behavior is undefined)."""
    fmt = _printf_length.sub(r"%\1\2", fmt)
    try:
        return fmt % args
    except (TypeError, ValueError):
        return fmt


def log_log(level: int, file: str, line: int, fmt: str, *args: object) -> None:
    """Write one message at a level to stderr, as log.c's log_log: "[<date> <time>] [<level>] <file>:<line>: <message>",
    colored, or under LOG_USE_COLOR = False "<date> <time> <level> <file>:<line>: <message>".

    level: LOG_TRACE to LOG_FATAL (below the set level, nothing is written); file, line: where the call is; fmt, args:
    the printf format and its arguments.
    """
    if level < L_level: return
    if not L_quiet:
        buf = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        if LOG_USE_COLOR:
            sys.stderr.write("[%s] [%s%s\x1b[0m]\x1b[0m \x1b[90m%s:%d:\x1b[0m "
                             % (buf, level_colors[level], level_names[level], file, line))
        else:
            sys.stderr.write("%s %-5s %s:%d: " % (buf, level_names[level], file, line))
        sys.stderr.write(_printf(fmt, args))
        sys.stderr.write("\n")
        sys.stderr.flush()


def _caller() -> tuple[str, int]:
    """The file and line of the call to the log_* function (the C's __FILE__ and __LINE__)."""
    frame = sys._getframe(2)
    return frame.f_code.co_filename, frame.f_lineno


def log_trace(fmt: str, *args: object) -> None:
    """A trace message (printf format)."""
    file, line = _caller()
    log_log(LOG_TRACE, file, line, fmt, *args)


def log_debug(fmt: str, *args: object) -> None:
    """A debug message (printf format)."""
    file, line = _caller()
    log_log(LOG_DEBUG, file, line, fmt, *args)


def log_info(fmt: str, *args: object) -> None:
    """An info message (printf format)."""
    file, line = _caller()
    log_log(LOG_INFO, file, line, fmt, *args)


def log_warn(fmt: str, *args: object) -> None:
    """A warning (printf format)."""
    file, line = _caller()
    log_log(LOG_WARN, file, line, fmt, *args)


def log_error(fmt: str, *args: object) -> None:
    """An error message (printf format)."""
    file, line = _caller()
    log_log(LOG_ERROR, file, line, fmt, *args)


def log_fatal(fmt: str, *args: object) -> None:
    """A fatal error's message (printf format). It does not stop the program: the caller does (the C's exit(1), the
    translation's raise SystemExit(1))."""
    file, line = _caller()
    log_log(LOG_FATAL, file, line, fmt, *args)


# ---------------------------------------------------------------------------
# spdlog: the default logger
# ---------------------------------------------------------------------------
spdlog_level_trace = 0
spdlog_level_debug = 1
spdlog_level_info = 2
spdlog_level_warn = 3
spdlog_level_err = 4
spdlog_level_critical = 5
spdlog_level_off = 6

_spdlog_level_names = ["trace", "debug", "info", "warning", "error", "critical", "off"]

# The default logger's level: info, spdlog's default.
_spdlog_level = [spdlog_level_info]


class _fmt_formatter(string.Formatter):
    """str.format with fmt's empty-specification output for doubles and bools."""

    def format_field(self, value: object, format_spec: str) -> str:
        if format_spec == "" and isinstance(value, bool):
            return "true" if value else "false"
        if format_spec == "" and isinstance(value, float):
            text = repr(float(value))
            if text.endswith(".0"): text = text[:-2]
            return text
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
            if format_spec == "" and isinstance(value, (bool, float)):
                return self.format_field(value, format_spec)
        return super().format_field(value, format_spec)


_spdlog_formatter = _fmt_formatter()


def _spdlog_log(level: int, fmt: str, args: tuple) -> None:
    """Write one message of the default logger at a level, if it is at or above the logger's level."""
    if level < _spdlog_level[0] or level == spdlog_level_off: return
    now = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    millis = int((now - int(now)) * 1000)
    sys.stderr.write("[%s.%03d] [%s] %s\n" % (stamp, millis, _spdlog_level_names[level],
                                              _spdlog_formatter.format(fmt, *args)))
    sys.stderr.flush()


def spdlog_trace(fmt: str, *args: object) -> None:
    """A trace message of the default logger (fmt format)."""
    _spdlog_log(spdlog_level_trace, fmt, args)


def spdlog_debug(fmt: str, *args: object) -> None:
    """A debug message of the default logger (fmt format)."""
    _spdlog_log(spdlog_level_debug, fmt, args)


def spdlog_info(fmt: str, *args: object) -> None:
    """An info message of the default logger (fmt format)."""
    _spdlog_log(spdlog_level_info, fmt, args)


def spdlog_warn(fmt: str, *args: object) -> None:
    """A warning of the default logger (fmt format)."""
    _spdlog_log(spdlog_level_warn, fmt, args)


def spdlog_error(fmt: str, *args: object) -> None:
    """An error message of the default logger (fmt format)."""
    _spdlog_log(spdlog_level_err, fmt, args)


def spdlog_critical(fmt: str, *args: object) -> None:
    """A critical message of the default logger (fmt format). It does not stop the program: the caller does."""
    _spdlog_log(spdlog_level_critical, fmt, args)


def spdlog_set_level(log_level: int) -> None:
    """Set the default logger's level (spdlog_level_trace to spdlog_level_off)."""
    _spdlog_level[0] = log_level


def _spdlog_level_from_str(name: str) -> int:
    """spdlog's level::from_str: a level's name ("warn" and "err" too), and off for a name it does not know."""
    if name in _spdlog_level_names: return _spdlog_level_names.index(name)
    if name == "warn": return spdlog_level_warn
    if name == "err": return spdlog_level_err
    return spdlog_level_off


def spdlog_cfg_load_env_levels() -> None:
    """Set the levels from the environment variable SPDLOG_LEVEL, as spdlog::cfg::load_env_levels: a comma-separated
    list of "level" (the default level) and "logger=level" entries (here only the default logger exists, so these
    are ignored); an unknown level name is skipped. Nothing changes if the variable is unset."""
    value = os.environ.get("SPDLOG_LEVEL")
    if value is None: return
    for entry in value.split(","):
        entry = entry.strip().lower()
        if entry == "" or "=" in entry: continue
        level = _spdlog_level_from_str(entry)
        if level == spdlog_level_off and entry != "off": continue
        _spdlog_level[0] = level
