from __future__ import annotations

import os
import numpy as np
from ase import Atoms
from ase.io import write

from rotobond.logger.logger import Logger
from rotobond.managers.config import WorkflowSettings
from rotobond.managers.neb_manager import NEBManager
from rotobond.managers.optimization_manager import OptimizationManager
from rotobond.core.topology import get_topology_constraints, get_moving_fragment
from enan_calculators import get_ase_calculator, convert_to_single_point
from typing import Tuple, List
from pathlib import Path


class Rot8Workflow:
    """Main workflow orchestrator for the rotational barrier search.

    Handles topology analysis, reactant optimization, NEB path generation,
    and transition state extraction.
    """

    def __init__(
        self,
        initial_atoms: Atoms,
        settings: WorkflowSettings,
        logger: Logger,
        work_dir: str | Path = "."
    ) -> None:
        """Initializes the workflow with atoms, settings, and logger.

        Creates the calculator wrapper, optimization manager, and NEB manager.

        Args:
            initial_atoms: Input molecular structure.
            settings: Workflow configuration.
            logger: Logger instance for workflow events.
            work_dir: Working directory path.
        """
        self.atoms = initial_atoms
        self.settings = settings
        self.logger = logger
        self.work_dir = Path(work_dir)
        self.extend = self.settings.extend

        self.opt_manager = OptimizationManager(logger, fmax=settings.fmax)
        self.neb_manager = NEBManager(
            logger,
            n_images=settings.n_images,
            work_dir=str(self.work_dir),
            fmax_ci=settings.fmax_ci,
            fmax_prerelax=settings.fmax_prerelax
        )

        os.makedirs(self.work_dir, exist_ok=True)

    def _save(self, filename: str, atoms: Atoms | List[Atoms]) -> None:
        """Saves atoms to an XYZ file in the work directory.

        Args:
            filename: Output file name.
            atoms: Atom(s) to save. Accepts a single Atoms or a list of Atoms.
        """
        path = self.work_dir / filename
        write(path, atoms, format='xyz')

    def run(self) -> Tuple[Atoms, float, Atoms]:
        """Executes the full rotational barrier search workflow.

        Steps performed:
            1. Topology analysis — identifies dihedral cluster constraints
               and the moving fragment.
            2. Reactant optimization — pre-optimizes the input geometry.
            3. NEB path generation and optimization — creates initial images
               via Rodrigues rotation, runs two-phase DyNEB (unless
               ``no_neb=True``), and extracts the transition state.

        When ``no_neb=True``, the DyNEB is skipped; the max-energy image from
        the pre-NEB scan is used as the TS candidate and the last image as
        the product.

        Returns:
            Tuple of (ts_geometry, ts_energy, product_geometry).
        """
        self.logger.info(f"{self.logger.ARROW} Workflow Started in {self.work_dir}")

        with self.logger.track_workflow_step("TOPOLOGY ANALYSIS", step_num=1):
            constraints_list = get_topology_constraints(
                self.atoms,
                self.settings.dihedral_indices[1],
                self.settings.dihedral_indices[2],
            )
            moving_mask = get_moving_fragment(
                self.atoms,
                self.settings.dihedral_indices[1],
                self.settings.dihedral_indices[2]
            )

        with self.logger.track_workflow_step("REACTANT OPTIMIZATION", step_num=2):
            self.atoms.calc = get_ase_calculator(
                self.settings.engine,
                charge=self.settings.charge,
                mult=self.settings.mult,
                method=self.settings.method,
                solvent=self.settings.solvent,
            )
            reactant = self.opt_manager.run_optimization(self.atoms, "Reactant")
            self._save("reactant_opt.xyz", reactant)

        with self.logger.track_workflow_step(f"NEB OPTIMIZATION ({self.settings.n_images} IMAGES)", step_num=3):
            images = self.neb_manager.create_optimized_neb_images(
                opt_manager=self.opt_manager,
                constraints_list=constraints_list,
                reactant=reactant,
                dihedral_indices=self.settings.dihedral_indices,
                angle=self.settings.angle,
                moving_mask=moving_mask,
                extend=self.extend
            )

            self._save("initial_path.xyz", images)

            if self.settings.no_neb:
                energies = np.array([img.get_potential_energy() for img in images])
                ts_idx = int(np.argmax(energies[1:-1])) + 1 if len(images) > 2 else len(images) - 1
                ts_geom = images[ts_idx]
                energy = float(energies[ts_idx])
                self._save("ts_opt.xyz", ts_geom)
                ts_geom = convert_to_single_point(ts_geom)
                prod = convert_to_single_point(images[-1])
                self.logger.workflow_step("WORKFLOW COMPLETED")
                return ts_geom, energy, prod

            try:
                optimized_path, ts_idx, energy = self.neb_manager.run_neb(images)
            except Exception as e:
                self.logger.error(f"NEB optimization failed : {e}")
                raise RuntimeError("Rot8 NEB Path failed.") from e

        self.logger.workflow_step("WORKFLOW COMPLETED")

        ts_geom = self.neb_manager.save_transition_state(
            optimized_path[ts_idx], ts_idx, energy,
            filename=str(self.work_dir / "ts_opt.xyz")
        )

        ts_geom = convert_to_single_point(ts_geom)
        prod = convert_to_single_point(images[-1])

        return ts_geom, energy, prod
