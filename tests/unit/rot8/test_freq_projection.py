import json
import os

import numpy as np
import pytest
from ase import units

from ensemble_analyzer.mode_analysis import project_hessian, rigid_body_basis

from rot8.analysis.freq_projection import (
    _HESSIAN_TO_EV,
    is_unprojected,
    reproject_checkpoint,
    reproject_conformer,
    reproject_record,
)
from rot8.analysis.thermo import recompute_energy_record


def _eig_to_cm(w2):
    return _HESSIAN_TO_EV * np.sqrt(np.abs(w2)) * np.sign(w2) / units.invcm


def _legacy_data(atoms, seed=0, imaginary=False):
    """Build a Cartesian Hessian with rigid-body contamination.

    Returns the Cartesian Hessian plus the legacy (3N, unprojected) Freq and
    NormalModes, as old EnAn/ASE would have stored them.
    """
    rng = np.random.default_rng(seed)
    n = len(atoms)
    masses = atoms.get_masses()
    D = rigid_body_basis(masses, atoms.get_positions())
    Q, _ = np.linalg.qr(np.hstack([D, np.eye(3 * n)]))
    B = Q[:, D.shape[1]:3 * n]
    k_int = 3 * n - D.shape[1]

    # internal eigenvalues ~ 300-3000 cm-1, optional imaginary mode ~ -250 cm-1
    target = np.sort(rng.uniform(300, 3000, k_int))
    if imaginary:
        target[0] = -250.0
    w2_int = np.sign(target) * (np.abs(target) * units.invcm / _HESSIAN_TO_EV) ** 2
    R, _ = np.linalg.qr(rng.normal(size=(k_int, k_int)))
    hess_mw = B @ R @ np.diag(w2_int) @ R.T @ B.T

    # spurious rigid-body contributions ~ 5-40 cm-1 (some imaginary)
    rigid = np.array([15.0, -8.0, 25.0, 40.0, -5.0, 30.0])[:D.shape[1]]
    w2_rigid = np.sign(rigid) * (np.abs(rigid) * units.invcm / _HESSIAN_TO_EV) ** 2
    hess_mw += D @ np.diag(w2_rigid) @ D.T

    sqm = np.repeat(np.sqrt(masses), 3)
    hessian = hess_mw * sqm[:, None] * sqm[None, :]

    w2, L = np.linalg.eigh(hess_mw)
    freqs = _eig_to_cm(w2)
    modes = L.T.reshape(3 * n, n, 3)
    return hessian, freqs, modes


def _conf(atoms, energies):
    return {
        "number": 1,
        "active": True,
        "atoms": atoms.get_chemical_symbols(),
        "last_geometry": atoms.get_positions().tolist(),
        "energies": energies,
    }


class TestIsUnprojected:
    def test_legacy_record(self, ethanol_atoms):
        _, freqs, modes = _legacy_data(ethanol_atoms)
        rec = {"Freq": freqs.tolist(), "NormalModes": modes.tolist()}
        assert is_unprojected(rec, len(ethanol_atoms))

    def test_projected_record(self, ethanol_atoms):
        hessian, _, _ = _legacy_data(ethanol_atoms)
        f, m = project_hessian(hessian, ethanol_atoms.get_masses(), ethanol_atoms.get_positions())
        rec = {"Freq": f.tolist(), "NormalModes": m.tolist()}
        assert not is_unprojected(rec, len(ethanol_atoms))

    def test_missing_modes(self):
        assert not is_unprojected({"Freq": [1.0] * 9}, 3)


class TestReprojectRecord:
    @pytest.mark.parametrize("imaginary", [False, True])
    def test_matches_enan_projection(self, ethanol_atoms, imaginary):
        hessian, freqs, modes = _legacy_data(ethanol_atoms, imaginary=imaginary)
        ref_f, _ = project_hessian(hessian, ethanol_atoms.get_masses(),
                                   ethanol_atoms.get_positions())
        rec = {"Freq": freqs.tolist(), "NormalModes": modes.tolist()}
        conf = _conf(ethanol_atoms, {})

        assert reproject_record(rec, conf)
        n = len(ethanol_atoms)
        assert len(rec["Freq"]) == 3 * n - 6
        assert np.shape(rec["NormalModes"]) == (3 * n - 6, n, 3)
        np.testing.assert_allclose(rec["Freq"], ref_f, atol=1e-6)
        # spurious low modes are gone
        assert np.min(np.abs(rec["Freq"])) > 200
        assert (np.array(rec["Freq"]) < 0).sum() == int(imaginary)

    def test_projected_record_untouched(self, ethanol_atoms):
        hessian, _, _ = _legacy_data(ethanol_atoms)
        f, m = project_hessian(hessian, ethanol_atoms.get_masses(), ethanol_atoms.get_positions())
        rec = {"Freq": f.tolist(), "NormalModes": m.tolist()}
        before = json.dumps(rec)
        assert not reproject_record(rec, _conf(ethanol_atoms, {}))
        assert json.dumps(rec) == before

    def test_non_orthonormal_modes_rejected(self, ethanol_atoms, mock_logger):
        _, freqs, modes = _legacy_data(ethanol_atoms)
        rec = {"Freq": freqs.tolist(), "NormalModes": (modes * 2.0).tolist()}
        assert not reproject_record(rec, _conf(ethanol_atoms, {}), logger=mock_logger)
        assert len(rec["Freq"]) == 3 * len(ethanol_atoms)
        mock_logger.warn.assert_called_once()


class TestReprojectConformer:
    def test_recomputes_qrrho_and_propagates_to_sp(self, ethanol_atoms):
        hessian, freqs, modes = _legacy_data(ethanol_atoms)
        E_opt, E_sp = -150.0, -150.2
        legacy = {"E": E_opt, "Freq": freqs.tolist(), "NormalModes": modes.tolist()}
        recompute_energy_record(legacy, _conf(ethanol_atoms, {}))
        old_G_E = legacy["G_E"]
        sp = {"E": E_sp, "G": E_sp + old_G_E, "G_E": old_G_E,
              "zpve": legacy["zpve"], "H": legacy["H"], "S": legacy["S"]}
        conf = _conf(ethanol_atoms, {"data": {"0": legacy, "1": sp}})

        assert reproject_conformer(conf) == 1

        ref_f, _ = project_hessian(hessian, ethanol_atoms.get_masses(),
                                   ethanol_atoms.get_positions())
        ref = {"E": E_opt, "Freq": ref_f.tolist()}
        recompute_energy_record(ref, conf)
        assert legacy["G"] == pytest.approx(ref["G"])
        assert legacy["G"] != pytest.approx(E_opt + old_G_E)
        # SP step inherits the new corrections
        assert sp["G_E"] == pytest.approx(ref["G_E"])
        assert sp["G"] == pytest.approx(E_sp + ref["G_E"])
        assert sp["zpve"] == pytest.approx(ref["zpve"])

    def test_sp_after_other_freq_step_not_overwritten(self, ethanol_atoms):
        hessian, freqs, modes = _legacy_data(ethanol_atoms)
        f, m = project_hessian(hessian, ethanol_atoms.get_masses(), ethanol_atoms.get_positions())
        legacy = {"E": -150.0, "Freq": freqs.tolist(), "NormalModes": modes.tolist()}
        new = {"E": -150.1, "Freq": f.tolist(), "NormalModes": m.tolist(), "G": -150.0}
        sp = {"E": -150.2, "G": -150.15, "G_E": 0.05}
        conf = _conf(ethanol_atoms, {"0": legacy, "1": new, "2": sp})

        assert reproject_conformer(conf) == 1
        assert sp["G"] == -150.15


class TestReprojectCheckpoint:
    def _write(self, tmp_path, atoms, energies):
        path = tmp_path / "checkpoint.json"
        path.write_text(json.dumps({"0": _conf(atoms, energies)}))
        return str(path)

    def test_rewrites_with_backup_and_is_idempotent(self, tmp_path, ethanol_atoms):
        _, freqs, modes = _legacy_data(ethanol_atoms)
        path = self._write(tmp_path, ethanol_atoms, {
            "0": {"E": -150.0, "G": -149.9, "Freq": freqs.tolist(),
                  "NormalModes": modes.tolist()},
        })
        original = open(path).read()

        assert reproject_checkpoint(path) == 1
        assert open(path + ".bak").read() == original
        rec = json.load(open(path))["0"]["energies"]["0"]
        assert len(rec["Freq"]) == 3 * len(ethanol_atoms) - 6
        assert rec["G"] != -149.9

        rewritten = open(path).read()
        assert reproject_checkpoint(path) == 0
        assert open(path).read() == rewritten
        assert open(path + ".bak").read() == original

    def test_projected_checkpoint_not_touched(self, tmp_path, ethanol_atoms):
        hessian, _, _ = _legacy_data(ethanol_atoms)
        f, m = project_hessian(hessian, ethanol_atoms.get_masses(), ethanol_atoms.get_positions())
        path = self._write(tmp_path, ethanol_atoms, {
            "0": {"E": -150.0, "G": -149.9, "Freq": f.tolist(), "NormalModes": m.tolist()},
        })
        mtime = os.path.getmtime(path)
        assert reproject_checkpoint(path) == 0
        assert not os.path.exists(path + ".bak")
        assert os.path.getmtime(path) == mtime
