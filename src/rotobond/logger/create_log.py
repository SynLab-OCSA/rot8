"""Factory for configured :class:`~rotobond.logger.logger.Logger` instances."""

import logging
import logging.handlers
import sys
from pathlib import Path
from multiprocessing.queues import Queue

from rotobond.logger.logger import Logger
from rotobond.logger.formatter import ColoredFormatter


def create_logger(
    logger_name: str,
    output_file: str | Path | None = None,
    use_console: bool = False,
    queue: Queue | None = None,
    debug: bool = False,
    disable_color: bool = False,
) -> Logger:
    """Create and configure a Logger instance.

    Sets up a :class:`Logger` with a :class:`~logging.handlers.QueueHandler`
    for distributed logging, plus optional file and console handlers.
    File and console handlers use :class:`ColoredFormatter` unless
    ``disable_color`` is True.

    Args:
        logger_name: Name for the logger instance.
        output_file: Path to the output log file. If None,
            no file handler is added.
        use_console: If True, add a :class:`logging.StreamHandler`
            writing to stdout.
        queue: A :class:`multiprocessing.Queue` for
            queue-based logging. If None, no queue handler is added.
        debug: If True, set the log level to DEBUG; otherwise INFO.
        disable_color: If True, skip ANSI color codes in formatters.

    Returns:
        The configured :class:`Logger` instance.

    """
    logger = Logger(logger_name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    logger.propagate = False

    if queue is not None:
        queue_handler = logging.handlers.QueueHandler(queue)
        logger.addHandler(queue_handler)

    if output_file:
        try:
            file_handler = logging.FileHandler(output_file, mode='a')
            file_fmt: str = "%(message)s"

            if disable_color:
                file_formatter = logging.Formatter(file_fmt)
            else:
                file_formatter = ColoredFormatter(file_fmt, use_colors=True)

            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            sys.stderr.write(f"[ERROR] Could not create file handler for {output_file}: {e}\n")

    if use_console:
        stream_handler = logging.StreamHandler(sys.stdout)
        console_fmt: str = "%(message)s"

        if disable_color:
            stream_formatter = logging.Formatter(console_fmt)
        else:
            stream_formatter = ColoredFormatter(console_fmt, use_colors=True)

        stream_handler.setFormatter(stream_formatter)
        logger.addHandler(stream_handler)

    return logger
