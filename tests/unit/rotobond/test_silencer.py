import sys


from rotobond.utils.silencer import suppress_stdout_stderr, silence_calculator


class TestSuppressStdoutStderr:
    def test_suppresses_output(self):
        with suppress_stdout_stderr():
            print("you should not see this", file=sys.stdout)
            print("nor this", file=sys.stderr)

    def test_restores_after_exit(self):
        original_stdout_fd = sys.stdout.fileno()
        with suppress_stdout_stderr():
            pass
        assert sys.stdout.fileno() == original_stdout_fd

    def test_restores_on_exception(self):
        original_stdout_fd = sys.stdout.fileno()
        try:
            with suppress_stdout_stderr():
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert sys.stdout.fileno() == original_stdout_fd


class TestSilenceCalculator:
    def test_decorator_calls_function(self):
        @silence_calculator
        def my_func(a, b):
            return a + b

        assert my_func(1, 2) == 3

    def test_decorator_preserves_name(self):
        @silence_calculator
        def my_func():
            pass

        assert my_func.__name__ == "my_func"

    def test_decorator_suppresses_output(self):
        @silence_calculator
        def noisy():
            print("NOISY STDOUT")
            print("NOISY STDERR", file=sys.stderr)
            return 42

        assert noisy() == 42
