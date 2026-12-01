"""Constrained BFGS geometry optimization."""

from typing import cast

from ase import Atoms
from ase.optimize import BFGS
from ase.constraints import FixAtoms, FixBondLengths

from rotobond.utils.silencer import silence_calculator
from rotobond.core.topology import get_chemical_bonds
from rotobond.logger.logger import Logger


class OptimizationManager:
    """Manager for geometry optimization with optional topological constraints.

    Applies FixAtoms and FixBondLengths constraints based on a constraint
    configuration list, then runs BFGS optimization.

    Attributes:
        logger: Application logger.
        fmax: Default force convergence threshold (eV/Ang).

    """

    def __init__(self, logger: Logger, fmax: float = 0.1) -> None:
        """Initialize the optimization manager.

        Args:
            logger: The application logger instance.
            fmax: Maximum force threshold for convergence (eV/Ang).

        """
        self.logger = logger
        self.fmax = fmax

    @silence_calculator
    def run_optimization(
        self,
        atoms: Atoms,
        label: str,
        constraints_config: list[list[int]] | None = None,
        maxstep: int = 500,
        spatial_maxstep: float = 0.2,
        initial_topology: set[tuple[int, int]] | None = None,
        fmax: float | None = None,
    ) -> Atoms:
        """Execute a BFGS geometry optimization with optional constraints.

        Parses the constraint configuration into FixAtoms (single-element
        entries) and FixBondLengths (two-element entries), applies them,
        runs BFGS, then clears constraints before returning.

        Args:
            atoms: The structure to optimize.
            label: A label for logging (e.g., "Reactant").
            constraints_config: List of constraint definitions.
                [i] freezes atom i; [i, j] fixes the bond length between
                i and j.
            maxstep: Maximum number of optimization steps.
            spatial_maxstep: Maximum spatial step size for BFGS.
            initial_topology: Initial bond topology to monitor stability;
                computed from atoms if not provided.
            fmax: Force threshold for this run only (eV/Ang); defaults to
                ``self.fmax``.

        Returns:
            The optimized structure.

        """
        self.logger.opt_start(label)

        opt_atoms: Atoms = atoms.copy()
        opt_atoms.calc = atoms.calc

        if initial_topology is None:
            initial_topology = cast(
                set[tuple[int, int]], set(tuple(sorted(b)) for b in get_chemical_bonds(opt_atoms))
            )

        if constraints_config:
            atoms_to_freeze: list[int] = []
            bonds_to_freeze: list[list[int]] = []

            for item in constraints_config:
                if len(item) == 1:
                    atoms_to_freeze.append(item[0])
                elif len(item) == 2:
                    bonds_to_freeze.append(item)

            cons: list[FixAtoms | FixBondLengths] = []

            if atoms_to_freeze:
                cons.append(FixAtoms(indices=atoms_to_freeze))
                self.logger.opt_constraint("atoms frozen (Cluster/Axis)", len(atoms_to_freeze))
            if bonds_to_freeze:
                cons.append(FixBondLengths(bonds_to_freeze))
                self.logger.opt_constraint("environment bonds frozen", len(bonds_to_freeze))
            if cons:
                opt_atoms.set_constraint(cons)

        if fmax is None:
            fmax = self.fmax

        opt = BFGS(opt_atoms, logfile=None, maxstep=spatial_maxstep)

        with self.logger.track_optimization(label, fmax=fmax, maxstep=maxstep, get_energy_func=opt_atoms.get_potential_energy) as status:
            status["converged"] = opt.run(fmax=fmax, steps=maxstep)

        if constraints_config:
            opt_atoms.set_constraint([])

        return opt_atoms
