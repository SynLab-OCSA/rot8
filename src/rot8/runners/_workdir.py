import os
from pathlib import Path
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def work_in_dir(path: str) -> Iterator[None]:
    """Context manager that changes to *path*, creating it if needed, and restores the original cwd on exit.

    Args:
        path (str): Directory to work in.

    Yields:
        None
    """
    cwd = os.getcwd()
    Path(path).mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)
