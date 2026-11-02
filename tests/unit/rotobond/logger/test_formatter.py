import logging
import pytest

from rotobond.logger.formatter import ColoredFormatter


@pytest.fixture
def color_fmt():
    return ColoredFormatter("%(message)s", use_colors=True)


@pytest.fixture
def no_color_fmt():
    return ColoredFormatter("%(message)s", use_colors=False)


def _make_record(msg, level=logging.INFO):
    return logging.LogRecord(
        name="test",
        level=level,
        pathname="",
        lineno=0,
        msg=msg,
        args=(),
        exc_info=None,
    )


class TestColoredFormatter:
    def test_info_no_color(self, color_fmt):
        record = _make_record("hello", logging.INFO)
        result = color_fmt.format(record)
        assert result == "hello"

    def test_debug_has_color(self, color_fmt):
        record = _make_record("debug", logging.DEBUG)
        result = color_fmt.format(record)
        assert result.startswith("\033[90m")
        assert result.endswith("\033[0m")

    def test_warning_has_color(self, color_fmt):
        record = _make_record("warn", logging.WARNING)
        result = color_fmt.format(record)
        assert result.startswith("\033[33m")

    def test_error_has_color(self, color_fmt):
        record = _make_record("err", logging.ERROR)
        result = color_fmt.format(record)
        assert result.startswith("\033[31m")

    def test_critical_has_color(self, color_fmt):
        record = _make_record("crit", logging.CRITICAL)
        result = color_fmt.format(record)
        assert result.startswith("\033[1;31m")

    def test_no_color_mode(self, no_color_fmt):
        record = _make_record("hello", logging.ERROR)
        result = no_color_fmt.format(record)
        assert result == "hello"
        assert not result.startswith("\033")
