"""Check that every module, class and function in the repository has a docstring.

pydocstyle (ruff ``D`` rules) skips private and nested definitions; this test
closes that gap by walking the syntax tree of every Python file under ``src/``
and ``tests/``.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCANNED_DIRS = ("src", "tests")

_Documentable = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _python_files() -> Iterator[Path]:
    """Yield every Python source file under the scanned directories.

    Yields:
        Absolute paths of ``.py`` files, sorted for stable output.
    """
    for dirname in SCANNED_DIRS:
        yield from sorted((REPO_ROOT / dirname).rglob("*.py"))


def _missing_docstrings(path: Path) -> list[str]:
    """List the undocumented module, classes and functions of a file.

    Args:
        path: Absolute path of the Python file to inspect.

    Returns:
        One ``path:line name`` entry per missing docstring, with the path
        relative to the repository root.
    """
    rel = path.relative_to(REPO_ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    missing: list[str] = []
    if ast.get_docstring(tree) is None:
        missing.append(f"{rel}:1 <module>")
    for node in ast.walk(tree):
        if isinstance(node, _Documentable) and ast.get_docstring(node) is None:
            missing.append(f"{rel}:{node.lineno} {node.name}")
    return missing


def test_every_definition_has_a_docstring() -> None:
    """Fail listing every module, class or function lacking a docstring."""
    missing = [entry for path in _python_files() for entry in _missing_docstrings(path)]
    assert not missing, "Missing docstrings:\n" + "\n".join(missing)
