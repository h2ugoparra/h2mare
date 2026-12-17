"""Tests for utils/logging.py."""

import logging as stdlib_logging
from unittest.mock import patch

from loguru import logger

from h2mare.utils.logging import (
    LOG_FILE_FORMAT,
    _InterceptHandler,
    format_duration,
    log_time,
)


class TestVarContextColumn:
    """The file format carries a `var` column filled by logger.contextualize;
    messages outside any variable scope show '-'."""

    def test_contextualize_fills_var_column(self):
        captured: list[str] = []
        # A no-op patcher: another test's configure_*logging may have left the
        # upper-casing one installed, and this one is about the column alone.
        # (patcher=None would mean "leave it as it is".)
        logger.configure(extra={"var": "-"}, patcher=lambda record: None)
        sink_id = logger.add(captured.append, format=LOG_FILE_FORMAT)
        try:
            logger.info("outside any scope")
            with logger.contextualize(var="sst"):
                logger.info("inside sst scope")
        finally:
            logger.remove(sink_id)

        outside = next(line for line in captured if "outside any scope" in line)
        inside = next(line for line in captured if "inside sst scope" in line)
        assert "| -" in outside
        assert "| sst" in inside


class TestConfigureExtractionLogging:
    def test_routes_only_extract_scoped_records(self, tmp_path):
        from h2mare.utils import logging as hlog

        hlog._extract_configured = False
        sink_id = hlog.configure_extraction_logging(log_path=tmp_path / "extractor.log")
        assert sink_id is not None
        assert hlog.configure_extraction_logging() is None  # idempotent
        try:
            logger.info("outside extract scope")
            with logger.contextualize(job="extract"):
                logger.info("inside extract scope")
            logger.complete()
            text = (tmp_path / "extractor.log").read_text(encoding="utf-8")
        finally:
            logger.remove(sink_id)
            hlog._extract_configured = False

        assert "inside extract scope" in text
        assert "outside extract scope" not in text


class TestInterceptHandler:
    """Stdlib logging records (cdsapi, copernicusmarine, …) must flow into
    loguru so they land in the same pipeline.log file sink."""

    def _stdlib_logger_with_intercept(self, name: str) -> stdlib_logging.Logger:
        lg = stdlib_logging.getLogger(name)
        lg.setLevel(stdlib_logging.INFO)
        lg.handlers = [_InterceptHandler()]
        lg.propagate = False
        return lg

    def test_stdlib_record_reaches_loguru_sink(self):
        captured: list[str] = []
        sink_id = logger.add(captured.append, format="{level}|{message}")
        try:
            lg = self._stdlib_logger_with_intercept("test_intercept_a")
            lg.info("request accepted")
        finally:
            logger.remove(sink_id)

        assert any("INFO|request accepted" in line for line in captured)

    def test_unknown_level_falls_back_to_levelno(self):
        captured: list[str] = []
        sink_id = logger.add(captured.append, format="{message}")
        try:
            lg = self._stdlib_logger_with_intercept("test_intercept_b")
            lg.log(35, "custom level message")  # 35 has no loguru name
        finally:
            logger.remove(sink_id)

        assert any("custom level message" in line for line in captured)

    def test_self_printing_library_emits_once(self, capfd):
        """copernicusmarine ships its own stderr handler *and* propagates, so
        with root intercepted each toolbox line was printed twice."""
        import copernicusmarine  # noqa: F401 — installs its handler at import

        from h2mare.utils.logging import _drop_self_printing_handlers

        lg = stdlib_logging.getLogger("copernicusmarine")
        saved = lg.handlers[:]
        captured: list[str] = []
        sink_id = logger.add(captured.append, format="{message}")
        root = stdlib_logging.getLogger()
        root.addHandler(intercept := _InterceptHandler())
        try:
            _drop_self_printing_handlers()
            lg.info("Selected dataset version")
        finally:
            root.removeHandler(intercept)
            logger.remove(sink_id)
            lg.handlers = saved

        assert sum("Selected dataset version" in line for line in captured) == 1
        assert "Selected dataset version" not in capfd.readouterr().err


class TestLogTime:
    def test_returns_function_result(self):
        @log_time
        def add(a, b):
            return a + b

        assert add(2, 3) == 5

    def test_fast_path_logged(self):
        @log_time
        def fast():
            return "done"

        with patch("h2mare.utils.logging.time.perf_counter", side_effect=[0.0, 1.5]):
            with patch("h2mare.utils.logging.logger.info") as mock_log:
                fast()
        mock_log.assert_called_once()
        assert "took 1.5s" in mock_log.call_args[0][0]

    def test_slow_path_logged_in_minutes(self):
        @log_time
        def slow():
            return "done"

        with patch("h2mare.utils.logging.time.perf_counter", side_effect=[0.0, 125.0]):
            with patch("h2mare.utils.logging.logger.info") as mock_log:
                slow()
        mock_log.assert_called_once()
        assert "took 2m 05s" in mock_log.call_args[0][0]

    def test_kwargs_forwarded(self):
        @log_time
        def greet(name="world"):
            return f"hello {name}"

        assert greet(name="test") == "hello test"


class TestFormatDuration:
    def test_under_a_minute_keeps_a_decimal(self):
        assert format_duration(42.34) == "42.3s"

    def test_minutes(self):
        assert format_duration(245) == "4m 05s"

    def test_hours(self):
        # The eddies NRT download that read "in 15434.5s".
        assert format_duration(15434.5) == "4h 17m 14s"


class TestVarUpperCase:
    def test_var_column_is_upper_case(self):
        from h2mare.utils.logging import _upper_var

        captured: list[str] = []
        logger.configure(extra={"var": "-"}, patcher=_upper_var)
        sink_id = logger.add(captured.append, format=LOG_FILE_FORMAT)
        try:
            with logger.contextualize(var="atm-instante"):
                logger.info("scoped")
        finally:
            logger.remove(sink_id)
            logger.configure(patcher=lambda record: None)

        assert "| ATM-INSTANTE" in next(line for line in captured if "scoped" in line)


class TestDemotedThirdPartyMessages:
    def test_copernicus_subset_warning_becomes_info(self):
        captured: list[str] = []
        sink_id = logger.add(captured.append, format="{level}|{message}")
        lg = stdlib_logging.getLogger("copernicusmarine.test_demote")
        lg.handlers = [_InterceptHandler()]
        lg.propagate = False
        try:
            lg.warning("Some of your subset selection [-90.0, 90.0] exceed it")
            lg.warning("Something else entirely")
        finally:
            logger.remove(sink_id)

        assert any(line.startswith("INFO|Some of your subset") for line in captured)
        assert any(line.startswith("WARNING|Something else") for line in captured)
