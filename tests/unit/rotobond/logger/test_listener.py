"""Tests for rotobond.logger.listener."""

import logging
import threading
from multiprocessing import Queue
from pathlib import Path

from rotobond.logger.listener import log_listener_worker


class TestLogListenerWorker:
    """Tests for ``log_listener_worker``."""

    def test_writes_records_to_file(self, tmp_path: Path) -> None:
        """Write queued records to the log file."""
        log_file = tmp_path / "rotobond.out"
        q: Queue[logging.LogRecord | None] = Queue()

        listener_thread = threading.Thread(
            target=log_listener_worker, args=(q, str(log_file)), daemon=True
        )
        listener_thread.start()

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test message",
            args=(),
            exc_info=None,
        )
        q.put(record)
        q.put(None)
        listener_thread.join(timeout=2)

        assert log_file.exists()
        content = log_file.read_text()
        assert "test message" in content

    def test_none_sentinel_terminates(self) -> None:
        """Stop the worker when ``None`` is queued."""
        q: Queue[logging.LogRecord | None] = Queue()
        listener_thread = threading.Thread(
            target=log_listener_worker, args=(q, "/dev/null"), daemon=True
        )
        listener_thread.start()
        q.put(None)
        listener_thread.join(timeout=2)
        assert not listener_thread.is_alive()

    def test_multiple_records(self, tmp_path: Path) -> None:
        """Write every queued record in order."""
        log_file = tmp_path / "multi.out"
        q: Queue[logging.LogRecord | None] = Queue()

        listener_thread = threading.Thread(
            target=log_listener_worker, args=(q, str(log_file)), daemon=True
        )
        listener_thread.start()

        for i in range(5):
            record = logging.LogRecord(
                name="test", level=logging.INFO, pathname="",
                lineno=0, msg=f"msg_{i}", args=(), exc_info=None,
            )
            q.put(record)

        q.put(None)
        listener_thread.join(timeout=2)

        content = log_file.read_text()
        for i in range(5):
            assert f"msg_{i}" in content
