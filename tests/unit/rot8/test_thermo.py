"""Unit tests for the thermochemistry helpers in rot8.analysis.thermo."""

import numpy as np
import pytest

from rot8.analysis.thermo import (
    _compute_molecular_weight,
    _compute_rotational_constants,
    recompute_energy_record,
)


class TestComputeMolecularWeight:
    """Tests for _compute_molecular_weight."""

    def test_h2o(self) -> None:
        """Return the molecular weight of water."""
        mw = _compute_molecular_weight(["O", "H", "H"])
        assert mw == pytest.approx(18.015, rel=1e-3)

    def test_ethanol(self) -> None:
        """Return the molecular weight of ethanol."""
        mw = _compute_molecular_weight(["C", "C", "O", "H", "H", "H", "H", "H", "H"])
        assert mw == pytest.approx(46.068, rel=1e-3)

    def test_single_atom(self) -> None:
        """Return the atomic weight for a single hydrogen atom."""
        mw = _compute_molecular_weight(["H"])
        assert mw == pytest.approx(1.00794, rel=1e-4)


class TestComputeRotationalConstants:
    """Tests for _compute_rotational_constants."""

    def test_h2o(self) -> None:
        """Return three non-negative rotational constants for water."""
        symbols = ["O", "H", "H"]
        geometry = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]
        B = _compute_rotational_constants(symbols, geometry)
        assert len(B) == 3
        assert np.all(B >= 0)

    def test_linear_molecule(self) -> None:
        """Return a zero constant along the bond axis of a linear molecule."""
        symbols = ["H", "H"]
        geometry = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]
        B = _compute_rotational_constants(symbols, geometry)
        assert np.all(B >= 0)
        assert np.sum(B > 0) == 2  # two equal rotational constants for linear molecule
        assert B[0] == 0.0  # rotation along bond axis


class TestRecomputeEnergyRecord:
    """Tests for recompute_energy_record."""

    def test_missing_energy(self) -> None:
        """Return False when the record has no electronic energy."""
        rec = {"Freq": [100.0]}
        conf = {"atoms": ["O", "H", "H"], "last_geometry": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]}
        assert recompute_energy_record(rec, conf) is False

    def test_missing_freq(self) -> None:
        """Return False when the record has no frequencies."""
        rec = {"E": -100.0}
        conf = {"atoms": ["O", "H", "H"]}
        assert recompute_energy_record(rec, conf) is False

    def test_zero_freq(self) -> None:
        """Return False when all frequencies are zero."""
        rec = {"E": -100.0, "Freq": [0.0, 0.0, 0.0]}
        conf = {"atoms": ["O", "H", "H"]}
        assert recompute_energy_record(rec, conf) is False

    def test_missing_symbols(self) -> None:
        """Return False when the conformer has no atomic symbols."""
        rec = {"E": -100.0, "Freq": [100.0]}
        conf: dict[str, object] = {}
        assert recompute_energy_record(rec, conf) is False

    def test_success_with_geometry(self) -> None:
        """Fill thermochemical terms when a geometry is available."""
        rec = {"E": -76.4, "Freq": [1500.0, 1000.0, 500.0]}
        conf = {
            "atoms": ["O", "H", "H"],
            "last_geometry": [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]],
        }
        result = recompute_energy_record(rec, conf, temperature=298.15)
        assert result is True
        assert "zpve" in rec
        assert "H" in rec
        assert "G" in rec
        assert "S" in rec
        assert isinstance(rec["zpve"], float)
        assert isinstance(rec["G"], float)

    def test_with_b_vector(self) -> None:
        """Use a stored rotational-constant vector instead of the geometry."""
        rec = {"E": -76.4, "Freq": [1500.0, 1000.0, 500.0], "B_vec": [10.0, 1.0, 0.5]}
        conf = {"atoms": ["O", "H", "H"]}
        result = recompute_energy_record(rec, conf, temperature=298.15)
        assert result is True
        assert "zpve" in rec

    def test_empty_atoms_list(self) -> None:
        """Return False when the atom list is empty."""
        rec = {"E": -76.4, "Freq": [1500.0]}
        conf: dict[str, list[str]] = {"atoms": []}
        assert recompute_energy_record(rec, conf) is False

    def test_temperature_effect(self) -> None:
        """Produce a different free energy at a different temperature."""
        rec = {"E": -76.4, "Freq": [1500.0, 1000.0, 500.0]}
        conf = {
            "atoms": ["O", "H", "H"],
            "last_geometry": [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]],
        }
        rec1 = dict(rec)
        rec2 = dict(rec)
        recompute_energy_record(rec1, conf, temperature=298.15)
        recompute_energy_record(rec2, conf, temperature=500.0)
        # Higher temperature → larger entropy contribution → lower G
        assert rec2["G"] != rec1["G"]
