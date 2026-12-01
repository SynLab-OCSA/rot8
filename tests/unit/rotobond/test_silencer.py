"""Tests for rotobond.utils.silencer."""

import sys

from rotobond.utils.silencer import silence_calculator, suppress_stdout_stderr


class TestSuppressStdoutStderr:
    """Tests for the ``suppress_stdout_stderr`` context manager."""

    def test_suppresses_output(self) -> None:
        """Swallow writes to stdout and stderr inside the context."""
        with suppress_stdout_stderr():
            print("you should not see this", file=sys.stdout)
            print("nor this", file=sys.stderr)

    def test_restores_after_exit(self) -> None:
        """Restore stdout after a normal exit."""
        original_stdout_fd = sys.stdout.fileno()
        with suppress_stdout_stderr():
            pass
        assert sys.stdout.fileno() == original_stdout_fd

    def test_restores_on_exception(self) -> None:
        """Restore stdout when the body raises."""
        original_stdout_fd = sys.stdout.fileno()
        try:
            with suppress_stdout_stderr():
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert sys.stdout.fileno() == original_stdout_fd


class TestSilenceCalculator:
    """Tests for the ``silence_calculator`` decorator."""

    def test_decorator_calls_function(self) -> None:
        """Call the wrapped function and return its result."""
        @silence_calculator
        def my_func(a: int, b: int) -> int:
            """Return the sum of the arguments."""
            return a + b

        assert my_func(1, 2) == 3

    def test_decorator_preserves_name(self) -> None:
        """Preserve the wrapped function name."""
        @silence_calculator
        def my_func() -> None:
            """Do nothing."""
            pass

        assert my_func.__name__ == "my_func"

    def test_decorator_suppresses_output(self) -> None:
        """Silence output of the wrapped function and keep its return value."""
        @silence_calculator
        def noisy() -> int:
            """Print to both streams and return 42."""
            print("NOISY STDOUT")
            print("NOISY STDERR", file=sys.stderr)
            return 42

        assert noisy() == 42
