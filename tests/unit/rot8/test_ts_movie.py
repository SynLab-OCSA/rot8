"""Tests for writing imaginary-mode movies from a TS checkpoint."""

import json
from pathlib import Path
from typing import Any

from rot8.analysis.ts_movie import process_ts_dir


def _conf(num: int, steps: dict[str, Any], active: bool = True) -> dict[str, Any]:
    """Build a minimal two-atom conformer checkpoint entry.

    Args:
        num: Conformer number.
        steps: Per-step energy data keyed by step index.
        active: Whether the conformer is active.

    Returns:
        The conformer as stored in ``checkpoint.json``.
    """
    return {
        "number": num,
        "active": active,
        "atoms": ["H", "H"],
        "last_geometry": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "energies": {"data": steps},
    }


_FREQ_STEP = {"E": -1.0, "Freq": [-100.0, 50.0], "NormalModes": [[[0, 0, 1], [0, 0, -1]]] * 2}


def _write_checkpoint(path: Path, confs: list[dict[str, Any]]) -> None:
    """Write the conformers to ``checkpoint.json`` inside a directory.

    Args:
        path: Directory receiving the checkpoint.
        confs: Conformer entries, keyed by position in the file.
    """
    data = {str(i): c for i, c in enumerate(confs)}
    (path / "checkpoint.json").write_text(json.dumps(data))


class TestProcessTsDir:
    """Tests for process_ts_dir."""

    def test_writes_all_active_by_default(self, tmp_path: Path) -> None:
        """Write one movie per active conformer when none are selected."""
        _write_checkpoint(tmp_path, [_conf(1, {"0": _FREQ_STEP}),
                                     _conf(2, {"0": _FREQ_STEP}),
                                     _conf(3, {"0": _FREQ_STEP}, active=False)])
        assert process_ts_dir(str(tmp_path)) == 2
        assert (tmp_path / "imag_mode_conf_1.xyz").exists()
        assert (tmp_path / "imag_mode_conf_2.xyz").exists()
        assert not (tmp_path / "imag_mode_conf_3.xyz").exists()

    def test_only_selected_conformers_and_stale_removed(self, tmp_path: Path) -> None:
        """Write only selected conformers and remove stale movie files."""
        _write_checkpoint(tmp_path, [_conf(1, {"0": _FREQ_STEP}),
                                     _conf(2, {"0": _FREQ_STEP})])
        stale = tmp_path / "imag_mode_conf_2.xyz"
        stale.write_text("old")

        assert process_ts_dir(str(tmp_path), conf_numbers=[1]) == 1
        assert (tmp_path / "imag_mode_conf_1.xyz").exists()
        assert not stale.exists()

    def test_uses_earlier_step_when_last_has_no_freqs(self, tmp_path: Path) -> None:
        """Fall back to an earlier step when the last one has no frequencies."""
        _write_checkpoint(tmp_path, [_conf(1, {"0": _FREQ_STEP, "1": {"E": -1.1}})])
        assert process_ts_dir(str(tmp_path), conf_numbers=[1]) == 1
        content = (tmp_path / "imag_mode_conf_1.xyz").read_text()
        assert "imag_freq=-100.0" in content
