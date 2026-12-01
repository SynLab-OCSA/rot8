"""Steered re-optimization of conformers whose dihedral angle is flipped."""

import logging

from ase import Atoms
from ase.calculators.calculator import BaseCalculator

from rotobond.core.topology import get_moving_fragment, get_topology_constraints
from rotobond.core.transform import apply_rodrigues_rotation
from rotobond.logger.logger import Logger as RotobondLogger
from rotobond.managers.optimization_manager import OptimizationManager

_SILENT_LOGGER = RotobondLogger("rot8.corrector", level=logging.CRITICAL + 1)


def correct_conformer(
    atoms: Atoms,
    dihedral_indices: list[int],
    correction_angle: float,
    calculator: BaseCalculator | None = None,
    n_steps: int = 4,
) -> Atoms:
    """Rotate a conformer to fix its dihedral angle via steered optimization.

    Applies a Rodrigues rotation in incremental steps, optimizing the
    geometry after each step. The final step uses tighter convergence
    criteria.

    Args:
        atoms: ASE Atoms object to correct.
        dihedral_indices: Four atom indices [i, j, k, l] defining the
            dihedral to rotate about.
        correction_angle: Total dihedral correction angle in degrees.
        calculator: Optional ASE calculator for the optimization.
        n_steps: Number of incremental rotation + optimization cycles.

    Returns:
        ASE Atoms object with the corrected geometry.

    """
    _, j, k, _ = dihedral_indices
    constraints = get_topology_constraints(atoms, j, k)
    moving_mask = get_moving_fragment(atoms, j, k)
    if not moving_mask:
        return atoms

    img: Atoms = atoms.copy()
    img.calc = calculator

    d_angle = correction_angle / n_steps
    opt = OptimizationManager(_SILENT_LOGGER, fmax=0.15)

    for step in range(n_steps):
        new_pos = apply_rodrigues_rotation(
            img, dihedral_indices, moving_mask, d_angle, _SILENT_LOGGER,
        )
        img.positions = new_pos

        is_last = step == n_steps - 1
        if is_last:
            fmax = 0.05
            maxstep = 500
            spatial_maxstep = 0.2
        else:
            fmax = 0.15
            maxstep = 200
            spatial_maxstep = 0.05

        img = opt.run_optimization(
            atoms=img,
            label=f"corr_{step}",
            constraints_config=constraints,
            maxstep=maxstep,
            spatial_maxstep=spatial_maxstep,
            fmax=fmax,
        )

    img.calc = None
    return img
