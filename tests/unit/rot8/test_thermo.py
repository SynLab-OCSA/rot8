import numpy as np

import pytest

from rot8.analysis.thermo import (
    _compute_molecular_weight,
    _compute_rotational_constants,
    recompute_energy_record,
)


class TestComputeMolecularWeight:
    def test_h2o(self):
        mw = _compute_molecular_weight(["O", "H", "H"])
        assert mw == pytest.approx(18.015, rel=1e-3)

    def test_ethanol(self):
        mw = _compute_molecular_weight(["C", "C", "O", "H", "H", "H", "H", "H", "H"])
        assert mw == pytest.approx(46.068, rel=1e-3)

    def test_single_atom(self):
        mw = _compute_molecular_weight(["H"])
        assert mw == pytest.approx(1.00794, rel=1e-4)


class TestComputeRotationalConstants:
    def test_h2o(self):
        symbols = ["O", "H", "H"]
        geometry = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]
        B = _compute_rotational_constants(symbols, geometry)
        assert len(B) == 3
        assert np.all(B >= 0)

    def test_linear_molecule(self):
        symbols = ["H", "H"]
        geometry = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]
        B = _compute_rotational_constants(symbols, geometry)
        assert np.all(B >= 0)
        assert np.sum(B > 0) == 2  # two equal rotational constants for linear molecule
        assert B[0] == 0.0  # rotation along bond axis


class TestRecomputeEnergyRecord:
    def test_missing_energy(self):
        rec = {"Freq": [100.0]}
        conf = {"atoms": ["O", "H", "H"], "last_geometry": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]}
        assert recompute_energy_record(rec, conf) is False

    def test_missing_freq(self):
        rec = {"E": -100.0}
        conf = {"atoms": ["O", "H", "H"]}
        assert recompute_energy_record(rec, conf) is False

    def test_zero_freq(self):
        rec = {"E": -100.0, "Freq": [0.0, 0.0, 0.0]}
        conf = {"atoms": ["O", "H", "H"]}
        assert recompute_energy_record(rec, conf) is False

    def test_missing_symbols(self):
        rec = {"E": -100.0, "Freq": [100.0]}
        conf = {}
        assert recompute_energy_record(rec, conf) is False

    def test_success_with_geometry(self):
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

    def test_with_b_vector(self):
        rec = {"E": -76.4, "Freq": [1500.0, 1000.0, 500.0], "B_vec": [10.0, 1.0, 0.5]}
        conf = {"atoms": ["O", "H", "H"]}
        result = recompute_energy_record(rec, conf, temperature=298.15)
        assert result is True
        assert "zpve" in rec

    def test_empty_atoms_list(self):
        rec = {"E": -76.4, "Freq": [1500.0]}
        conf = {"atoms": []}
        assert recompute_energy_record(rec, conf) is False

    def test_temperature_effect(self):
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
