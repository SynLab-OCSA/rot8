"""Re-projection of legacy (unprojected) vibrational data in rot8 checkpoints.

Older ensemble-analyzer ML vibrations stored all 3N ASE modes, including the six
(five for linear molecules) translations/rotations. These spurious low
frequencies inflate ZPVE and, above all, the qRRHO entropy. Current EnAn
diagonalises the mass-weighted Hessian only in the internal subspace
(``ensemble_analyzer.mode_analysis.project_hessian``).

For records still in the legacy 3N format the Hessian is rebuilt from the
stored frequencies and orthonormal mass-weighted modes, projected with the same
EnAn routine, and the thermochemistry is recomputed.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Any, Optional

import numpy as np
from ase import Atoms, units

from ensemble_analyzer.mode_analysis import project_hessian

from rot8.analysis.report import _parse_checkpoint
from rot8.analysis.thermo import recompute_energy_record

# sqrt(eigenvalue) of a mass-weighted Hessian in eV/(Å² amu) -> eV (same as ASE/EnAn).
_HESSIAN_TO_EV = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
_ORTHO_TOL = 1e-4
_CORRECTION_KEYS = ("zpve", "H", "S", "G_E")


def is_unprojected(rec: dict, n_atoms: int) -> bool:
    """True when a record carries the full 3N ASE modes (legacy, not projected)."""
    freqs = rec.get("Freq")
    modes = rec.get("NormalModes")
    if freqs is None or modes is None or n_atoms == 0:
        return False
    n3 = 3 * n_atoms
    return len(freqs) == n3 and np.shape(modes) == (n3, n_atoms, 3)


def reproject_record(rec: dict, conf: dict, logger: Any = None) -> bool:
    """Replace ``Freq``/``NormalModes`` of a legacy record with projected ones.

    Returns True on success. The record is left untouched when the stored
    modes are not orthonormal (Hessian cannot be rebuilt) or the geometry is
    missing.
    """
    symbols = conf.get("atoms") or []
    geometry = conf.get("last_geometry")
    n = len(symbols)
    if geometry is None or not is_unprojected(rec, n):
        return False

    freqs = np.asarray(rec["Freq"], dtype=float)
    L = np.asarray(rec["NormalModes"], dtype=float).reshape(3 * n, 3 * n)
    if not np.allclose(L @ L.T, np.eye(3 * n), atol=_ORTHO_TOL):
        msg = (f"  Conf {conf.get('number', '?')}: stored normal modes are not "
               "orthonormal, cannot re-project frequencies")
        if logger:
            logger.warn(msg)
        else:
            print(f"[WARN]{msg}")
        return False

    masses = Atoms(symbols=symbols).get_masses()
    w2 = np.sign(freqs) * (np.abs(freqs) * units.invcm / _HESSIAN_TO_EV) ** 2
    hess_mw = L.T @ (w2[:, None] * L)
    sqm = np.repeat(np.sqrt(masses), 3)
    hessian = hess_mw * sqm[:, None] * sqm[None, :]

    new_freqs, new_modes = project_hessian(hessian, masses, np.asarray(geometry, dtype=float))
    rec["Freq"] = new_freqs.tolist()
    rec["NormalModes"] = new_modes.tolist()
    return True


def _is_valid(value: Any) -> bool:
    return value is not None and not np.isnan(value)


def reproject_conformer(conf: dict, logger: Any = None, **thermo_kwargs: Any) -> int:
    """Re-project legacy records of a conformer and recompute their qRRHO.

    Steps without frequencies that inherited thermochemical corrections from a
    re-projected step (EnAn ``copy_thermochemical_corrections``) get the new
    corrections too. Returns the number of re-projected records.
    """
    energies = conf.get("energies", {})
    if "data" in energies:
        energies = energies["data"]

    n_done = 0
    corrections: Optional[dict] = None
    for key in sorted(energies.keys(), key=int):
        rec = energies[key]
        if rec.get("Freq"):
            corrections = None
            if reproject_record(rec, conf, logger=logger):
                n_done += 1
                if recompute_energy_record(rec, conf, **thermo_kwargs):
                    corrections = {k: rec[k] for k in _CORRECTION_KEYS}
        elif corrections is not None and _is_valid(rec.get("G")) and _is_valid(rec.get("E")):
            rec.update(corrections)
            rec["G"] = rec["E"] + corrections["G_E"]
    return n_done


def reproject_checkpoint(ckpt_path: str, logger: Any = None, **thermo_kwargs: Any) -> int:
    """Re-project every legacy record in a checkpoint and rewrite it in place.

    The original file is copied to ``checkpoint.json.bak`` (once) before the
    first rewrite. Checkpoints without legacy records are not touched, so the
    function is idempotent. Returns the number of re-projected records.
    """
    with open(ckpt_path) as f:
        raw = _parse_checkpoint(f.read())

    n_done = sum(reproject_conformer(conf, logger=logger, **thermo_kwargs)
                 for conf in raw.values())
    if n_done == 0:
        return 0

    backup = ckpt_path + ".bak"
    if not os.path.exists(backup):
        shutil.copy2(ckpt_path, backup)
    with open(ckpt_path, "w") as f:
        json.dump(raw, f, indent=4)
    return n_done
