"""Working-directory helper shared by the rot8 runners."""

import os
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Iterator


@contextmanager
def work_in_dir(path: str) -> Iterator[None]:
    """Change into *path* for the duration of a ``with`` block.

    The directory is created if needed and the original working directory
    is restored on exit, even when the block raises.

    Args:
        path: Directory to work in.

    Yields:
        Nothing; control is handed to the body of the ``with`` block.

    """
    cwd = os.getcwd()
    Path(path).mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)
