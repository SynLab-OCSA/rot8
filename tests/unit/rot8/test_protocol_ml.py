"""Tests for reading the ML potential from a protocol and reporting CLI mismatches."""

import json
from pathlib import Path
from typing import Any

import pytest

from rot8.core.utils import _protocol_ml_potential, _warn_protocol_mismatch


def _write(tmp_path: Path, step: dict[str, Any]) -> str:
    """Write a single-step protocol file.

    Args:
        tmp_path: Directory receiving ``protocol.json``.
        step: Settings of the only protocol step.

    Returns:
        Path of the written protocol as a string.
    """
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps({"0": step}))
    return str(p)


def test_reads_engine_method_and_task(tmp_path: Path) -> None:
    """Read calculator, functional and task from the first step."""
    path = _write(tmp_path, {"opt": True, "freq": True, "calculator": "tblite",
                             "functional": "GFN2-xTB", "task": "omol"})
    assert _protocol_ml_potential(path) == ("tblite", "GFN2-xTB", "omol")


def test_task_defaults_to_none(tmp_path: Path) -> None:
    """Return None as task when the step does not set one."""
    path = _write(tmp_path, {"opt": True, "calculator": "tblite", "functional": "GFN2-xTB"})
    assert _protocol_ml_potential(path) == ("tblite", "GFN2-xTB", None)


def test_missing_protocol(tmp_path: Path) -> None:
    """Return all None when the protocol file does not exist."""
    assert _protocol_ml_potential(str(tmp_path / "nope.json")) == (None, None, None)


def test_task_mismatch_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    """Print a warning when protocol and CLI tasks differ."""
    _warn_protocol_mismatch("uma", "uma-s-1p1.pt", "uma", "uma-s-1p1.pt", "omol", "omat")
    assert "task='omol' vs CLI: --task='omat'" in capsys.readouterr().out


def test_no_warning_when_equal(capsys: pytest.CaptureFixture[str]) -> None:
    """Print nothing when protocol and CLI settings agree."""
    _warn_protocol_mismatch("uma", "uma-s-1p1.pt", "uma", "uma-s-1p1.pt", None, None)
    assert capsys.readouterr().out == ""
