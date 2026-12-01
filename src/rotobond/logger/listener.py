"""Queue listener that writes log records from worker processes to a file."""

import sys
import logging
from multiprocessing.queues import Queue
from rotobond.logger.create_log import create_logger


def log_listener_worker(log_queue: Queue, filepath: str) -> None:
    """Consume log records from a shared queue and write them to a file.

    Runs in a dedicated thread or process. The loop terminates when a
    ``None`` sentinel is placed on the queue, following the standard
    multiprocessing logging shutdown pattern.

    Args:
        log_queue: Shared :class:`multiprocessing.Queue` from which
            :class:`logging.LogRecord` objects are consumed.
        filepath: Path to the output log file.

    """
    master_logger = create_logger(
        logger_name="ROT8_MASTER",
        output_file=filepath,
        use_console=False,
        debug=False,
        disable_color=False
    )

    while True:
        try:
            record: logging.LogRecord | None = log_queue.get()
            if record is None:
                break
            master_logger.handle(record)
        except Exception:
            import traceback
            sys.stderr.write("CRITICAL ERROR in Log Listener:\n")
            traceback.print_exc(file=sys.stderr)
