"""Tests for TSChecker, the validator of torsional transition states."""

import json
from pathlib import Path
from typing import Any, TypedDict, Unpack
from unittest.mock import MagicMock

import numpy as np
from ase import Atoms

from rot8.analysis.ts_checker import TSChecker, find_freq_record


def _make_checkpoint(conformers: list[dict[str, Any]], path: Path) -> None:
    """Write the conformers to ``checkpoint.json`` inside a directory.

    Args:
        conformers: Conformer entries, keyed by position in the file.
        path: Directory receiving the checkpoint.
    """
    data = {}
    for i, c in enumerate(conformers):
        data[str(i)] = c
    (path / "checkpoint.json").write_text(json.dumps(data, indent=2))


def _make_conformer(
    num: int,
    atoms: list[str],
    geom: np.ndarray | list[list[float]],
    freqs_nm: tuple[list[float], np.ndarray],
    active: bool = True,
) -> dict[str, Any]:
    """Build a checkpoint conformer with a single frequency step.

    Args:
        num: Conformer number.
        atoms: Chemical symbols.
        geom: Cartesian coordinates.
        freqs_nm: Frequencies and normal modes of the step.
        active: Whether the conformer is active.

    Returns:
        The conformer as stored in ``checkpoint.json``.
    """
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
    """Tests for TSChecker construction."""

    def test_stores_attributes(self) -> None:
        """Store the TS directory and dihedral indices."""
        checker = TSChecker("/some/path", [0, 1, 2, 3])
        assert checker.ts_dir == "/some/path"
        assert checker.dihedral == [0, 1, 2, 3]

    def test_default_thresholds(self) -> None:
        """Expose the default class-level thresholds."""
        checker = TSChecker("/x", [0, 1, 2, 3])
        assert checker.IMAG_THRESHOLD == 20.0
        assert checker.TORSIONAL_DEG_THRESHOLD == 3.0
        assert checker.DISPLACEMENT_STEP == 0.4

    def test_zero_torsional_threshold_is_kept(self) -> None:
        """Keep an explicit zero torsional threshold."""
        checker = TSChecker("/x", [0, 1, 2, 3], torsional_threshold=0.0)
        assert checker.torsional_threshold == 0.0

    def test_none_torsional_threshold_uses_default(self) -> None:
        """Use the default torsional threshold when None is passed."""
        checker = TSChecker("/x", [0, 1, 2, 3], torsional_threshold=None)
        assert checker.torsional_threshold == TSChecker.TORSIONAL_DEG_THRESHOLD


class TestFindFreqRecord:
    """Tests for find_freq_record."""

    def test_falls_back_to_latest_step_with_freqs(self) -> None:
        """Return the latest step that holds frequencies."""
        conf = {"energies": {"data": {
            "0": {"E": -1.0, "Freq": [-50.0], "NormalModes": [[[0, 0, 1]]]},
            "1": {"E": -1.1, "Freq": [-80.0], "NormalModes": [[[1, 0, 0]]]},
            "2": {"E": -1.2},
        }}}
        record = find_freq_record(conf)
        assert record is not None
        assert record["Freq"] == [-80.0]

    def test_none_without_freqs(self) -> None:
        """Return None when no step holds frequencies."""
        conf = {"energies": {"data": {"0": {"E": -1.0, "Freq": []}}}}
        assert find_freq_record(conf) is None


class TestCheckConformer:
    """Tests for TSChecker._check_conformer."""

    def _make_checker(self, dihedral: list[int] | None = None) -> TSChecker:
        """Build a checker on a fake directory.

        Args:
            dihedral: Dihedral indices; defaults to ``[0, 1, 2, 3]``.

        Returns:
            The configured checker.
        """
        return TSChecker("/fake", dihedral or [0, 1, 2, 3])

    def test_no_imaginary_freq(self) -> None:
        """Report a non-torsional result when no frequency is imaginary."""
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

    def test_imag_below_threshold(self) -> None:
        """Ignore imaginary frequencies below the threshold."""
        n_atoms = 4
        geom = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=float)
        freqs = np.array([-10.0, 100.0, 200.0])
        normal_modes = np.ones((3, n_atoms, 3))
        atoms_symbols = ["C", "C", "C", "C"]

        checker = self._make_checker()
        result = checker._check_conformer(geom, normal_modes, freqs, atoms_symbols)
        assert result is not None
        assert result["is_torsional"] is False
        assert result["imag_freq"] == 0.0

    def test_null_axis_returns_fail_dict(self) -> None:
        """Return a failure result when the rotation axis is degenerate."""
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
    """Tests for TSChecker.run."""

    def test_missing_checkpoint(self, tmp_path: Path) -> None:
        """Return empty lists when the checkpoint is missing."""
        checker = TSChecker(str(tmp_path), [0, 1, 2, 3])
        good, bad = checker.run()
        assert good == []
        assert bad == []

    def test_empty_checkpoint(self, tmp_path: Path) -> None:
        """Return empty lists for an empty checkpoint."""
        _make_checkpoint([], tmp_path)
        checker = TSChecker(str(tmp_path), [0, 1, 2, 3])
        good, bad = checker.run()
        assert good == []
        assert bad == []

    def test_single_good_conformer(self, ethanol_atoms: Atoms, tmp_path: Path) -> None:
        """Run without error on a single conformer with one imaginary mode."""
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

    def test_inactive_conformer_skipped(self, ethanol_atoms: Atoms, tmp_path: Path) -> None:
        """Skip inactive conformers."""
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
    """Tests for TSChecker._deactivate_in_checkpoint."""

    def test_deactivates_bad(self, tmp_path: Path) -> None:
        """Write a filtered checkpoint with bad conformers deactivated."""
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
    """Tests for TSChecker._write_conformer_xyz."""

    def test_writes_good(self, tmp_path: Path) -> None:
        """Write the good conformers to an XYZ file."""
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
    """Tests for the ground-state proximity check."""

    def test_invalid_geometry_is_rejected(self) -> None:
        """Reject a conformer whose TS dihedral cannot be computed."""
        checker = TSChecker("/fake", [0, 1, 2, 3], logger=MagicMock())
        conf = {"number": 7, "atoms": ["H", "O"], "last_geometry": [[0, 0, 0], [0, 0, 1]]}

        assert checker._is_far_from_gs(conf) is False
        reason = checker._gs_proximity_reason(conf)
        assert reason is not None
        assert reason.startswith("cannot compute TS dihedral")


# --- criteria: j-k dominance, number of imaginary modes, distance from computed GS ---

BUTANE_DIH = [0, 1, 2, 3]   # C0-C1-C2-C3, j-k = C1-C2
C2_SIDE = [3, 5, 8, 9, 12, 13]   # atoms that rotate about C1-C2
METHYL_C0 = [4, 6, 7]            # H atoms of the C0 methyl (rotor about C0-C1)


def _butane() -> Atoms:
    """Return a trans-butane molecule."""
    from ase.build import molecule
    mol: Atoms = molecule("trans-butane")
    return mol


def _rotation(atoms: Atoms, a: int, b: int, moving: list[int]) -> np.ndarray:
    """Build the displacement of a rigid rotation about a bond.

    Args:
        atoms: Molecule to displace.
        a: Index of the first axis atom.
        b: Index of the second axis atom, also the rotation origin.
        moving: Indices of the atoms that rotate.

    Returns:
        Cartesian displacement of ``moving`` about the a->b axis.
    """
    pos = atoms.positions
    axis = (pos[b] - pos[a]) / np.linalg.norm(pos[b] - pos[a])
    disp: np.ndarray = np.zeros_like(pos)
    for idx in moving:
        disp[idx] = np.cross(axis, pos[idx] - pos[b])
    return disp


def _modes(atoms: Atoms, disp_cart: np.ndarray, n_imag: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Build a spectrum whose first imaginary mode is a given displacement.

    Args:
        atoms: Molecule the modes refer to.
        disp_cart: Cartesian displacement used as the first imaginary mode.
        n_imag: Number of imaginary modes.

    Returns:
        Frequencies and mass-weighted normal modes.
    """
    n = len(atoms)
    freqs = [-150.0] + [-80.0] * (n_imag - 1) + [300.0] * (3 * n - n_imag)
    modes = np.zeros((3 * n, n, 3))
    modes[0] = disp_cart * np.sqrt(atoms.get_masses())[:, None]
    for m in range(1, n_imag):
        modes[m] = np.random.default_rng(m).normal(size=(n, 3))
    return np.array(freqs), modes


class TestTorsionDeltas:
    """Tests for torsion_deltas."""

    def test_jk_value_matches_previous_loop(self) -> None:
        """Match the explicit per-neighbour loop and skip terminal bonds."""
        from ase import Atoms

        from rot8.analysis.ts_checker import torsion_deltas
        from rot8.core.dihedral import _get_neighbors, _signed_diff

        atoms = _butane()
        disp = _rotation(atoms, 1, 2, C2_SIDE) + _rotation(atoms, 1, 0, METHYL_C0)
        mode = disp / np.linalg.norm(disp)
        deltas = torsion_deltas(atoms, mode, TSChecker.DISPLACEMENT_STEP)

        sym = atoms.get_chemical_symbols()
        plus = Atoms(sym, atoms.positions + 0.4 * mode)
        minus = Atoms(sym, atoms.positions - 0.4 * mode)
        old = max(abs(_signed_diff(plus.get_dihedral(nj, 1, 2, nk), minus.get_dihedral(nj, 1, 2, nk)))
                  for nj in _get_neighbors(atoms, 1) if nj != 2
                  for nk in _get_neighbors(atoms, 2) if nk != 1)
        assert np.isclose(deltas[(1, 2)], old)
        assert (0, 4) not in deltas  # terminal bond C-H has no torsion


class _RunOptions(TypedDict, total=False):
    """Optional TSChecker settings forwarded by ``TestNewCriteria._run``."""

    gs_dihedrals: list[float]
    dgs_min: float


class TestNewCriteria:
    """Tests for j-k dominance, imaginary-mode count and GS distance criteria."""

    def test_jk_rotation_is_torsional_and_dominant(self) -> None:
        """Accept a pure j-k rotation as the dominant torsion."""
        atoms = _butane()
        freqs, modes = _modes(atoms, _rotation(atoms, 1, 2, C2_SIDE))
        res = TSChecker("/x", BUTANE_DIH)._check_conformer(
            atoms.positions, modes, freqs, atoms.get_chemical_symbols())
        assert res is not None
        assert res["is_torsional"] is True
        assert res["rank"] == 1
        assert res["dominant_bond"] == "C1-C2"

    def test_other_rotor_dominating_is_rejected(self) -> None:
        """Reject a mode dominated by another rotor unless dominance is optional."""
        atoms = _butane()
        disp = 0.2 * _rotation(atoms, 1, 2, C2_SIDE) + _rotation(atoms, 1, 0, METHYL_C0)
        freqs, modes = _modes(atoms, disp)
        sym = atoms.get_chemical_symbols()

        res = TSChecker("/x", BUTANE_DIH, torsional_threshold=0.0)._check_conformer(
            atoms.positions, modes, freqs, sym)
        assert res is not None
        assert res["is_torsional"] is False
        assert res["rank"] > 1
        assert res["dominant_bond"] == "C0-C1"
        assert "dominated by C0-C1" in res["reason"]

        res = TSChecker("/x", BUTANE_DIH, torsional_threshold=0.0, require_dominant=False
                        )._check_conformer(atoms.positions, modes, freqs, sym)
        assert res is not None
        assert res["is_torsional"] is True

    def test_higher_order_saddle_is_rejected(self) -> None:
        """Reject higher-order saddles unless the limit is disabled."""
        atoms = _butane()
        freqs, modes = _modes(atoms, _rotation(atoms, 1, 2, C2_SIDE), n_imag=2)
        sym = atoms.get_chemical_symbols()

        res = TSChecker("/x", BUTANE_DIH)._check_conformer(atoms.positions, modes, freqs, sym)
        assert res is not None
        assert res["is_torsional"] is False
        assert res["n_imag"] == 2
        for off in (None, 0):
            res = TSChecker("/x", BUTANE_DIH, max_imag=off)._check_conformer(
                atoms.positions, modes, freqs, sym)
            assert res is not None
            assert res["is_torsional"] is True

    def _run(self, tmp_path: Path, **kwargs: Unpack[_RunOptions]) -> tuple[list[int], list[int]]:
        """Run the checker on a single butane TS conformer.

        Args:
            tmp_path: Directory receiving the checkpoint.
            **kwargs: Extra TSChecker options.

        Returns:
            Numbers of the good and bad conformers.
        """
        atoms = _butane()
        freqs, modes = _modes(atoms, _rotation(atoms, 1, 2, C2_SIDE))
        conf = _make_conformer(1, atoms.get_chemical_symbols(), atoms.positions, (freqs.tolist(), modes))
        _make_checkpoint([conf], tmp_path)
        # gs_threshold=-1 disables the idealized references (butane sits at 180 deg)
        return TSChecker(str(tmp_path), BUTANE_DIH, gs_threshold=-1.0, **kwargs).run()

    def test_close_to_computed_gs_is_rejected(self, tmp_path: Path) -> None:
        """Reject a TS close to a computed ground-state dihedral."""
        assert self._run(tmp_path, gs_dihedrals=[175.0]) == ([], [1])

    def test_far_from_computed_gs_is_kept(self, tmp_path: Path) -> None:
        """Keep a TS far from every computed ground-state dihedral."""
        assert self._run(tmp_path, gs_dihedrals=[60.0, 300.0]) == ([1], [])

    def test_dgs_min_zero_disables(self, tmp_path: Path) -> None:
        """Disable the GS distance check when dgs_min is zero."""
        assert self._run(tmp_path, gs_dihedrals=[180.0], dgs_min=0.0) == ([1], [])

    def test_no_gs_dihedrals_disables(self, tmp_path: Path) -> None:
        """Skip the GS distance check when no GS dihedrals are given."""
        assert self._run(tmp_path) == ([1], [])


class TestCollectGsDihedrals:
    """Tests for collect_gs_dihedrals."""

    def test_reads_active_gs_conformers_only(self, tmp_path: Path) -> None:
        """Read dihedrals from active conformers of GS steps only."""
        from rot8.analysis.ts_checker import collect_gs_dihedrals

        atoms = _butane()
        sym, pos = atoms.get_chemical_symbols(), atoms.positions
        confs = [_make_conformer(1, sym, pos, ([], np.zeros((0, 14, 3)))),
                 _make_conformer(2, sym, pos, ([], np.zeros((0, 14, 3))), active=False)]
        for name in ("step_000_GS", "step_001_ang_120_GS"):
            (tmp_path / name).mkdir()
            _make_checkpoint(confs, tmp_path / name)
        (tmp_path / "step_001_ang_120_TS").mkdir()
        _make_checkpoint(confs, tmp_path / "step_001_ang_120_TS")

        dihs = collect_gs_dihedrals(str(tmp_path), BUTANE_DIH)
        assert len(dihs) == 2
        assert all(np.isclose(abs(d - 180.0), 0.0, atol=1e-6) for d in dihs)
