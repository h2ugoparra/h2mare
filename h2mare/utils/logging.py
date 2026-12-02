"""Shared logging configuration for h2mare.

A single rolling file — ``LOGS_DIR/pipeline.log`` — captures every run,
including third-party stdlib logging (cdsapi request status,
copernicusmarine), which is intercepted into loguru. The console keeps
loguru's default ``{name}:{function}:{line}`` location for interactive
debugging; the file records only time, level, and message. When stderr is
not a real terminal (Task Scheduler wrapper, redirected output), the console
sink is dropped — otherwise the redirection would duplicate every line, and
a second writer appending to the sink's file can clobber it on Windows.

Call :func:`configure_logging` once per process. The CLI does this in a
top-level Typer callback so every command logs identically. The call is
idempotent.
"""

from __future__ import annotations

import logging as _stdlib_logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

from loguru import logger

# File format keeps time, level, the variable context, and the message. The
# source location ({name}:{function}:{line}) stays on the console handler only.
# The `var` column is filled by `logger.contextualize(var=...)` around each
# per-variable unit of work (pipeline loop, compiler, converters), so one
# variable's full story greps out of the file; "-" means no variable scope.
LOG_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {extra[var]: <13} | {message}"
)

# Console format: the file's `var` column, plus loguru's source location for
# interactive debugging. Without the column a message on screen would not say
# which variable it belongs to, since messages no longer repeat it themselves.
LOG_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | "
    "<magenta>{extra[var]: <13}</magenta> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

# Third-party loggers that flood the logs at INFO.
_NOISY_LOGGERS = ("urllib3.connectionpool",)

# Third-party messages logged above their worth, as (logger prefix, message
# prefix, level). copernicusmarine announces the dataset version and part on
# every request, and warns whenever a requested box reaches past the dataset's
# outermost cell centres — which a global or edge-of-grid bbox always does, and
# which only means the request is clipped to the data there is.
_DEMOTED_MESSAGES = (
    ("copernicusmarine", "Selected dataset ", "DEBUG"),
    ("copernicusmarine", "Some of your subset selection", "INFO"),
)

# Third-party loggers that print to the console themselves *and* propagate to
# root — once root is intercepted, every record would appear twice. Their own
# handlers are dropped so loguru is the only printer. They are installed at
# import, which the CLI does before configure_logging runs.
_SELF_PRINTING_LOGGERS = ("copernicusmarine", "arcosparse")

_configured = False


def _upper_var(record) -> None:
    """Show var_keys upper-case (`SST`, `H2DS`) wherever the `var` column is."""
    record["extra"]["var"] = str(record["extra"].get("var", "-")).upper()


def _use_var_console() -> None:
    """
    Swap loguru's default console handler for one that shows the `var` column.

    Only the default handler is replaced: if it is already gone, someone set up
    their own console sink (a notebook, a wrapper) and it is left alone.
    """
    try:
        logger.remove(0)
    except ValueError:
        return
    logger.add(sys.stderr, format=LOG_CONSOLE_FORMAT)


def format_duration(seconds: float) -> str:
    """
    Format an elapsed time for a log message: ``42.3s``, ``4m 05s``, ``4h 17m 14s``.

    Under a minute keeps a decimal, since short steps are where it matters;
    above, whole seconds.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def _drop_self_printing_handlers() -> None:
    for name in _SELF_PRINTING_LOGGERS:
        _stdlib_logging.getLogger(name).handlers.clear()


class _InterceptHandler(_stdlib_logging.Handler):
    """
    Route stdlib logging records into loguru, so third-party libraries that
    use ``logging`` (cdsapi, copernicusmarine, …) land in the same sinks —
    and therefore the same file — as h2mare's own messages.
    """

    def emit(self, record: _stdlib_logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        message = record.getMessage()
        for name, prefix, demoted in _DEMOTED_MESSAGES:
            if record.name.startswith(name) and message.startswith(prefix):
                level = demoted
                break

        # Walk back to the caller outside the stdlib logging machinery so
        # loguru reports the real origin, not this handler.
        frame, depth = _stdlib_logging.currentframe(), 2
        while frame and frame.f_code.co_filename == _stdlib_logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, message)


def add_file_logger(
    log_path: str | Path,
    level: str = "INFO",
    *,
    rotation: str = "20 MB",
    retention: str = "180 days",
    filter=None,
) -> int:
    """
    Attach the persistent file sink with the project's file log format.

    Size-based rotation (not daily) suits an infrequently-scheduled pipeline:
    one rolling file, rotated only once it grows large, old segments compressed
    and pruned so disk stays bounded. ``enqueue=True`` makes the sink safe under
    the multiprocessing used during eddies/AVISO processing.

    Args:
        log_path: Destination log file.
        level: Minimum level to record. Defaults to ``"INFO"``.
        rotation: When to roll the current file (loguru rotation spec).
        retention: How long to keep rotated files.

    Returns:
        The loguru handler id (so callers may remove it if needed).
    """
    return logger.add(
        log_path,
        level=level,
        format=LOG_FILE_FORMAT,
        rotation=rotation,
        retention=retention,
        compression="zip",
        enqueue=True,
        backtrace=True,
        diagnose=False,
        filter=filter,
    )


def configure_logging(
    level: Optional[str] = None, *, log_dir: Optional[Path] = None
) -> None:
    """
    Configure h2mare logging once per process (idempotent).

    Adds the rolling ``pipeline.log`` file sink and intercepts stdlib logging
    into loguru so third-party output shares the file. On a real terminal,
    loguru's console handler stays (full ``function:line`` location); when
    stderr is redirected it is removed — the redirection would otherwise
    duplicate every line and risk clobbering the sink's file with a second
    writer. The file level defaults to ``H2MARE_LOG_LEVEL``, else ``INFO``.

    Args:
        level: Override the file log level. Falls back to ``H2MARE_LOG_LEVEL``
            then ``"INFO"``.
        log_dir: Override the log directory. Defaults to ``settings.LOGS_DIR``.
    """
    global _configured
    if _configured:
        return

    # Lazy import: avoids a config import at module load and any import cycle.
    from h2mare.config import get_settings

    level = level or os.getenv("H2MARE_LOG_LEVEL", "INFO")
    log_dir = log_dir or get_settings().LOGS_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    # Default for the file format's `var` column when no contextualize() scope
    # is active.
    logger.configure(extra={"var": "-"}, patcher=_upper_var)

    file_sink_err: OSError | None = None
    try:
        add_file_logger(log_dir / "pipeline.log", level=level)
        file_sink_ok = True
    except OSError as e:
        # E.g. the file is held open by another writer (an old-style wrapper
        # still redirecting into it, or a locking viewer). Don't kill the run
        # over logging — fall back to console only.
        file_sink_ok = False
        file_sink_err = e

    # Drop loguru's default console handler only under redirection AND with a
    # working file sink — when stderr is piped into a file, the console copy
    # would duplicate every line; but if the file sink failed, the redirected
    # console stream is the only record left, so keep it.
    if file_sink_ok and not sys.stderr.isatty():
        try:
            logger.remove(0)  # loguru's default stderr handler
        except ValueError:
            pass
    else:
        _use_var_console()

    if not file_sink_ok:
        logger.warning(
            f"pipeline.log unavailable ({file_sink_err}) — logging to console only."
        )

    # Route stdlib logging through loguru (replacing any handlers libraries
    # installed on the root logger) so it reaches the same file sink.
    _stdlib_logging.basicConfig(
        handlers=[_InterceptHandler()], level=_stdlib_logging.INFO, force=True
    )
    for name in _NOISY_LOGGERS:
        _stdlib_logging.getLogger(name).setLevel(_stdlib_logging.ERROR)
    _drop_self_printing_handlers()

    _configured = True


_extract_configured = False


def configure_extraction_logging(
    level: Optional[str] = None,
    *,
    log_path: Optional[str | Path] = None,
) -> Optional[int]:
    """
    Attach the extraction file sink once per process (idempotent).

    Extractor runs are interactive analysis sessions, not scheduled pipeline
    runs, so they get their own file — ``LOGS_DIR/extractor.log`` by default,
    or *log_path* for a project-specific file (e.g. one per study dataset).
    The sink only receives records logged inside
    ``logger.contextualize(job="extract")`` (``Extractor.run`` wraps itself),
    so pipeline modules used from the same process keep logging to their own
    sinks untouched.

    Returns:
        The loguru handler id on first call, ``None`` when already configured
        or the file could not be opened.
    """
    global _extract_configured
    if _extract_configured:
        return None

    from h2mare.config import get_settings

    level = level or os.getenv("H2MARE_LOG_LEVEL", "INFO")
    path = Path(log_path) if log_path else get_settings().LOGS_DIR / "extractor.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    # Default for the file format's `var` column (configure_logging may not
    # have run in an analysis session).
    logger.configure(extra={"var": "-"}, patcher=_upper_var)
    _use_var_console()

    try:
        sink_id = add_file_logger(
            path,
            level=level,
            filter=lambda record: record["extra"].get("job") == "extract",
        )
    except OSError as e:
        logger.warning(f"{path.name} unavailable ({e}) — console only.")
        _extract_configured = True
        return None

    _extract_configured = True
    return sink_id


def log_time(func):
    """Decorator to log execution time of a function."""

    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time
        logger.info(f"{func.__name__} took {format_duration(elapsed)}")
        return result

    return wrapper
