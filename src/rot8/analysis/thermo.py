"""Thermochemistry recomputation for rot8 conformer records."""

from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from ase import Atoms

from ensemble_analyzer.rrho import free_gibbs_energy
from ensemble_analyzer.constants import ROT_CONST_FACTOR


class ThermoKwargs(TypedDict, total=False):
    """Optional thermochemistry settings accepted by :func:`recompute_energy_record`."""

    temperature: float
    pressure: float
    cut_off: float
    alpha: int
    linear: bool
    mult: int


def _compute_molecular_weight(symbols: list[str]) -> float:
    """Compute the molecular weight from element symbols.

    Args:
        symbols: List of element symbols.

    Returns:
        Molecular weight in atomic mass units.

    """
    atoms = Atoms(symbols=symbols)
    return float(atoms.get_masses().sum())


def _compute_rotational_constants(
    symbols: list[str], geometry: list[list[float]],
) -> NDArray[np.float64]:
    """Compute rotational constants (GHz) from element symbols and Cartesian geometry.

    Args:
        symbols: List of element symbols.
        geometry: Nx3 list of atomic positions in Angstrom.

    Returns:
        Array of rotational constants (B_x, B_y, B_z) in GHz.

    """
    atoms = Atoms(symbols=symbols, positions=geometry)
    inertia = atoms.get_moments_of_inertia()
    with np.errstate(divide='ignore'):
        B: NDArray[np.float64] = ROT_CONST_FACTOR / np.array(inertia)
    B[np.isinf(B)] = 0.0
    return B


def recompute_energy_record(
    rec: dict[str, Any],
    conf: dict[str, Any],
    temperature: float = 298.15,
    pressure: float = 101.325,
    cut_off: float = 100.0,
    alpha: int = 4,
    linear: bool = False,
    mult: int = 1,
) -> bool:
    """Recompute thermochemical quantities for a single energy record.

    Uses qRRHO (Grimme's quasi-RRHO) to recompute ZPVE, enthalpy, Gibbs
    free energy, and entropy from the stored SCF energy and frequencies.

    Args:
        rec: Energy record dictionary (modified in-place).
        conf: Conformer record containing atomic symbols and last geometry.
        temperature: Temperature in K.
        pressure: Pressure in kPa.
        cut_off: qRRHO cut-off frequency in cm\u207b\u00b9.
        alpha: qRRHO damping parameter.
        linear: Whether the molecule is linear.
        mult: Spin multiplicity for electronic entropy.

    Returns:
        True if recomputation succeeded, False otherwise.

    """
    E = rec.get("E")
    freq = rec.get("Freq")
    if E is None or not freq or all(f == 0 for f in freq):
        return False

    symbols = conf.get("atoms", [])
    if not symbols:
        return False

    mw = _compute_molecular_weight(symbols)

    B_vec = rec.get("B_vec")
    if B_vec is None:
        geometry = conf.get("last_geometry")
        if geometry is None:
            return False
        B_vec = _compute_rotational_constants(symbols, geometry)
    else:
        B_vec = np.array(B_vec, dtype=float)

    G, zpve, h_corr, S = free_gibbs_energy(
        SCF=E, T=temperature, freq=np.array(freq, dtype=float),
        mw=mw, B=B_vec, m=mult,
        linear=linear, cut_off=cut_off, alpha=alpha, P=pressure,
    )

    rec["zpve"] = float(zpve)
    rec["H"] = float(h_corr)
    rec["G"] = float(G)
    rec["G_E"] = float(G) - float(E)
    rec["S"] = float(S)
    return True
