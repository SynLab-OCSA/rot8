"""Sidecar files holding the energy of each image of a saved reaction path."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ase import Atoms


def energies_file(xyz_path: str | Path) -> Path:
    """Return the sidecar file of a path XYZ (``name.xyz`` -> ``name.energies``).

    Args:
        xyz_path: The path XYZ file.

    Returns:
        The ``.energies`` file next to it.

    """
    return Path(xyz_path).with_suffix(".energies")


def save_path_energies(xyz_path: str | Path, energies: Sequence[float] | np.ndarray) -> Path:
    """Write one energy (eV) per image next to a path XYZ.

    Args:
        xyz_path: The path XYZ file the energies belong to.
        energies: Potential energy of each image in eV, in path order.

    Returns:
        The file written.

    """
    target = energies_file(xyz_path)
    np.savetxt(target, np.asarray(energies, dtype=float), fmt="%.10f", header="energy_eV")
    return target


def save_image_energies(xyz_path: str | Path, images: Sequence[Atoms]) -> Path | None:
    """Write the energies of ``images`` if all of them are already available.

    Only cached calculator results are used: nothing is recomputed.

    Args:
        xyz_path: The path XYZ file the images were saved to.
        images: The path images.

    Returns:
        The file written, or None if some image has no stored energy.

    """
    energies = []
    for img in images:
        calc = img.calc
        results = getattr(calc, "results", None) or {}
        try:
            stale = bool(calc.check_state(img))
        except Exception:
            stale = True
        if "energy" not in results or stale:
            return None
        energies.append(float(results["energy"]))
    return save_path_energies(xyz_path, energies)
