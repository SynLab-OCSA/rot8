"""Tests for rotobond.logger.create_log."""

import logging
from multiprocessing import Queue
from pathlib import Path

import pytest

from rotobond.logger.create_log import create_logger


class TestCreateLogger:
    """Tests for ``create_logger``."""

    def test_basic_creation(self) -> None:
        """Return a named ``logging.Logger``."""
        logger = create_logger("test_basic")
        assert logger.name == "test_basic"
        assert isinstance(logger, logging.Logger)

    def test_with_file_handler(self, tmp_path: Path) -> None:
        """Write records to the requested output file."""
        log_file = tmp_path / "test.log"
        logger = create_logger("test_file", output_file=str(log_file))
        logger.info("hello")
        assert log_file.exists()
        content = log_file.read_text()
        assert "hello" in content

    def test_with_queue_handler(self) -> None:
        """Push records onto the given multiprocessing queue."""
        q: Queue[logging.LogRecord] = Queue()
        logger = create_logger("test_queue", queue=q)
        logger.info("queued msg")
        record = q.get(timeout=1)
        assert record.msg == "queued msg"

    def test_with_console_handler(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Print records to stdout when the console is enabled."""
        logger = create_logger("test_console", use_console=True)
        logger.info("console msg")
        captured = capsys.readouterr()
        assert "console msg" in captured.out

    def test_no_duplicate_handlers(self) -> None:
        """Avoid adding handlers twice for the same logger name."""
        logger = create_logger("test_dedup")
        n_handlers = len(logger.handlers)
        logger2 = create_logger("test_dedup")
        assert len(logger2.handlers) == n_handlers

    def test_propagate_false(self) -> None:
        """Disable propagation to the root logger."""
        logger = create_logger("test_no_prop")
        assert logger.propagate is False

    def test_debug_level(self) -> None:
        """Set the DEBUG level when ``debug`` is True."""
        logger = create_logger("test_debug", debug=True)
        assert logger.level == logging.DEBUG
