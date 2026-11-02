import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from rot8.analysis.ts_checker import TSChecker, find_freq_record


def _make_checkpoint(conformers: list, path: Path):
    data = {}
    for i, c in enumerate(conformers):
        data[str(i)] = c
    (path / "checkpoint.json").write_text(json.dumps(data, indent=2))


def _make_conformer(num, atoms, geom, freqs_nm, active=True):
    freqs, normal_modes = freqs_nm
    return {
        "number": num,
        "active": active,
        "atoms": atoms,
        "last_geometry": geom.tolist() if hasattr(geom, "tolist") else geom,
        "energies": {
            "data": {
                "0": {"E": -100.0, "Freq": freqs, "NormalModes": normal_modes.tolist() if hasattr(normal_modes, "tolist") else normal_modes},
            }
        },
    }


class TestTSCheckerInit:
    def test_stores_attributes(self):
        checker = TSChecker("/some/path", [0, 1, 2, 3])
        assert checker.ts_dir == "/some/path"
        assert checker.dihedral == [0, 1, 2, 3]

    def test_default_thresholds(self):
        checker = TSChecker("/x", [0, 1, 2, 3])
        assert checker.IMAG_THRESHOLD == 20.0
        assert checker.TORSIONAL_DEG_THRESHOLD == 3.0
        assert checker.DISPLACEMENT_STEP == 0.4

    def test_zero_torsional_threshold_is_kept(self):
        checker = TSChecker("/x", [0, 1, 2, 3], torsional_threshold=0.0)
        assert checker.torsional_threshold == 0.0

    def test_none_torsional_threshold_uses_default(self):
        checker = TSChecker("/x", [0, 1, 2, 3], torsional_threshold=None)
        assert checker.torsional_threshold == TSChecker.TORSIONAL_DEG_THRESHOLD


class TestFindFreqRecord:
    def test_falls_back_to_latest_step_with_freqs(self):
        conf = {"energies": {"data": {
            "0": {"E": -1.0, "Freq": [-50.0], "NormalModes": [[[0, 0, 1]]]},
            "1": {"E": -1.1, "Freq": [-80.0], "NormalModes": [[[1, 0, 0]]]},
            "2": {"E": -1.2},
        }}}
        assert find_freq_record(conf)["Freq"] == [-80.0]

    def test_none_without_freqs(self):
        conf = {"energies": {"data": {"0": {"E": -1.0, "Freq": []}}}}
        assert find_freq_record(conf) is None


class TestCheckConformer:
    def _make_checker(self, dihedral=None):
        return TSChecker("/fake", dihedral or [0, 1, 2, 3])

    def test_no_imaginary_freq(self):
        n_atoms = 4
        geom = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=float)
        freqs = np.array([100.0, 200.0, 300.0])
        normal_modes = np.ones((3, n_atoms, 3))
        atoms_symbols = ["C", "C", "C", "C"]

        checker = self._make_checker()
        result = checker._check_conformer(geom, normal_modes, freqs, atoms_symbols)
        assert result is not None
        assert result["is_torsional"] is False
        assert result["imag_freq"] == 0.0

    def test_imag_below_threshold(self):
        n_atoms = 4
        geom = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=float)
        freqs = np.array([-10.0, 100.0, 200.0])
        normal_modes = np.ones((3, n_atoms, 3))
        atoms_symbols = ["C", "C", "C", "C"]

        checker = self._make_checker()
        result = checker._check_conformer(geom, normal_modes, freqs, atoms_symbols)
        assert result["is_torsional"] is False
        assert result["imag_freq"] == 0.0

    def test_null_axis_returns_fail_dict(self):
        n_atoms = 4
        geom = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
        freqs = np.array([-100.0, 100.0, 200.0])
        normal_modes = np.ones((3, n_atoms, 3))
        atoms_symbols = ["C", "C", "C", "C"]

        checker = self._make_checker()
        result = checker._check_conformer(geom, normal_modes, freqs, atoms_symbols)
        assert result is not None
        assert result["is_torsional"] is False


class TestRun:
    def test_missing_checkpoint(self, tmp_path):
        checker = TSChecker(str(tmp_path), [0, 1, 2, 3])
        good, bad = checker.run()
        assert good == []
        assert bad == []

    def test_empty_checkpoint(self, tmp_path):
        _make_checkpoint([], tmp_path)
        checker = TSChecker(str(tmp_path), [0, 1, 2, 3])
        good, bad = checker.run()
        assert good == []
        assert bad == []

    def test_single_good_conformer(self, ethanol_atoms, tmp_path):
        n = len(ethanol_atoms)
        geom = ethanol_atoms.positions
        freqs = np.array([-150.0, 100.0, 200.0] + [300.0] * (3 * n - 3))
        normal_modes = np.zeros((3 * n, n, 3))
        normal_modes[0] = np.random.randn(n, 3)  # imaginary mode

        symbols_list = list(ethanol_atoms.symbols)
        conf = _make_conformer(0, symbols_list, geom, (freqs.tolist(), normal_modes))
        _make_checkpoint([conf], tmp_path)

        checker = TSChecker(str(tmp_path), [0, 1, 2, 3])
        good, bad = checker.run()

    def test_inactive_conformer_skipped(self, ethanol_atoms, tmp_path):
        n = len(ethanol_atoms)
        geom = ethanol_atoms.positions
        freqs = np.array([100.0] * (3 * n))
        normal_modes = np.ones((3 * n, n, 3))
        symbols_list = list(ethanol_atoms.symbols)
        conf = _make_conformer(0, symbols_list, geom, (freqs.tolist(), normal_modes), active=False)
        _make_checkpoint([conf], tmp_path)
        checker = TSChecker(str(tmp_path), [0, 1, 2, 3])
        good, bad = checker.run()
        assert good == []
        assert bad == []


class TestDeactivateInCheckpoint:
    def test_deactivates_bad(self, tmp_path):
        confs = [
            _make_conformer(1, ["H", "H"], [[0, 0, 0], [0, 0, 1]], ([100.0], np.ones((1, 2, 3)))),
            _make_conformer(2, ["H", "H"], [[0, 0, 0], [0, 0, 1]], ([100.0], np.ones((1, 2, 3)))),
        ]
        _make_checkpoint(confs, tmp_path)
        TSChecker._deactivate_in_checkpoint(str(tmp_path / "checkpoint.json"), [2])
        # Original checkpoint.json is preserved (unchanged)
        with open(tmp_path / "checkpoint.json") as f:
            orig = json.load(f)
        assert orig["0"]["active"] is True
        assert orig["1"]["active"] is True
        # Filtered data goes to .checkpoint_filtered.json
        with open(tmp_path / ".checkpoint_filtered.json") as f:
            data = json.load(f)
        assert data["0"]["active"] is True
        assert data["1"]["active"] is False


class TestWriteConformerXyz:
    def test_writes_good(self, tmp_path):
        raw = {
            "0": {
                "number": 1, "active": True,
                "atoms": ["H", "H"],
                "last_geometry": [[0, 0, 0], [0, 0, 1]],
                "energies": {"0": {"E": -1.0}},
            },
        }
        out = tmp_path / "good.xyz"
        TSChecker._write_conformer_xyz(str(out), raw, [1])
        assert out.exists()
        content = out.read_text()
        assert "2" in content
        assert "CONFORMER 1" in content


class TestIsFarFromGS:
    def test_invalid_geometry_is_rejected(self):
        logger = MagicMock()
        checker = TSChecker("/fake", [0, 1, 2, 3], logger=logger)
        conf = {"number": 7, "atoms": ["H", "O"], "last_geometry": [[0, 0, 0], [0, 0, 1]]}

        assert checker._is_far_from_gs(conf) is False
        logger.warn.assert_called_once()
