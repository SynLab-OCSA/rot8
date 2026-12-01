"""Silence stdout/stderr of noisy C-level libraries at the file-descriptor level."""

import os
import sys
import tempfile
from contextlib import contextmanager
from functools import wraps
from collections.abc import Callable, Iterator
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


@contextmanager
def suppress_stdout_stderr() -> Iterator[None]:
    """Redirect stdout and stderr at the OS level.

    Uses :func:`os.dup2` to redirect the underlying file descriptors to an
    ephemeral temporary file, effectively silencing C-level libraries (such as
    xTB/TBLite) in a thread-safe manner. Python-level buffers are flushed
    before redirection, and the original descriptors are restored on exit.

    Yields:
        Control to the ``with`` block while output is redirected.

    """
    sys.stdout.flush()
    sys.stderr.flush()

    old_stdout_fd = sys.stdout.fileno()
    old_stderr_fd = sys.stderr.fileno()

    saved_stdout_fd = os.dup(old_stdout_fd)
    saved_stderr_fd = os.dup(old_stderr_fd)

    with tempfile.TemporaryFile(mode='w+') as temp_out:
        try:
            os.dup2(temp_out.fileno(), old_stdout_fd)
            os.dup2(temp_out.fileno(), old_stderr_fd)
            yield
        finally:
            os.dup2(saved_stdout_fd, old_stdout_fd)
            os.dup2(saved_stderr_fd, old_stderr_fd)

            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


def silence_calculator(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Suppress stdout/stderr during a function call.

    Useful for wrapping noisy C-level calculators.

    Args:
        func: The function to wrap.

    Returns:
        Wrapped function whose output is suppressed.

    """
    @wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        """Call ``func`` with stdout and stderr silenced."""
        with suppress_stdout_stderr():
            return func(*args, **kwargs)
    return wrapper
