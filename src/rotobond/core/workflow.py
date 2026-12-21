"""Rotational barrier search workflow: optimization, path search and TS extraction."""

import os
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io import write

from rotobond.logger.logger import Logger
from rotobond.managers.config import WorkflowSettings
from rotobond.managers.neb_manager import NEBManager
from rotobond.managers.optimization_manager import OptimizationManager
from rotobond.core.topology import broken_bonds, get_topology_constraints, get_moving_fragment
from enan_calculators import get_ase_calculator
from pathlib import Path

from rotobond.utils.path_energies import save_image_energies, save_path_energies


def convert_to_single_point(atoms: Atoms) -> Atoms:
    """Return a copy of ``atoms`` with no calculator attached."""
    atoms_copy: Atoms = atoms.copy()
    atoms_copy.calc = None
    return atoms_copy


def build_calculator(
    engine: str,
    charge: int,
    mult: int,
    method: str,
    solvent: str | None = None,
    task: str | None = None,
    basis: str | None = None,
    cpu: int = 1,
    add_input: str = "",
    directory: str | None = None,
) -> Calculator:
    """Build an ASE calculator through ``enan_calculators``.

    ML engines take the model (and task); ORCA takes the functional as ``method``,
    ``basis``, ``add_input`` and ``cpu``, runs in ``directory`` (each call restarts
    from the previous ``orca.gbw``) and computes the gradient (``EnGrad``) that the
    optimisers, the NEB and SE-GSM need.
    """
    if engine.lower() == "orca":
        calc = get_ase_calculator(
            "orca", charge=charge, mult=mult, method=method, solvent=solvent,
            basis=basis, cpu=cpu, add_input=add_input, directory=directory,
        )
        calc.parameters["orcasimpleinput"] += " EnGrad"
        return calc
    return get_ase_calculator(
        engine, charge=charge, mult=mult, method=method, solvent=solvent,
        **({"task": task} if task else {}),
    )


class Rot8Workflow:
    """Main workflow orchestrator for the rotational barrier search.

    Handles topology analysis, reactant optimization, NEB path generation,
    and transition state extraction.

    Attributes:
        atoms: Input molecular structure.
        settings: Workflow configuration.
        logger: Logger instance for workflow events.
        work_dir: Working directory for output files.
        extend: Whether to upsample the NEB path.
        opt_manager: Manager for constrained geometry optimizations.
        neb_manager: Manager for NEB path construction and optimization.

    """

    def __init__(
        self,
        initial_atoms: Atoms,
        settings: WorkflowSettings,
        logger: Logger,
        work_dir: str | Path = "."
    ) -> None:
        """Initialize the workflow with atoms, settings, and logger.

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

    def _calculator(self) -> Calculator:
        """Build the ASE calculator of the path search (ORCA runs in ``work_dir/orca``)."""
        s = self.settings
        return build_calculator(
            s.engine, charge=s.charge, mult=s.mult, method=s.method, solvent=s.solvent,
            task=s.task, basis=s.basis, cpu=s.cpu, add_input=s.add_input,
            directory=str(self.work_dir / "orca"),
        )

    def _save(self, filename: str, atoms: Atoms | list[Atoms]) -> None:
        """Save atoms to an XYZ file in the work directory.

        Args:
            filename: Output file name.
            atoms: Atom(s) to save. Accepts a single Atoms or a list of Atoms.

        """
        path = self.work_dir / filename
        write(path, atoms, format='xyz')

    def run(self) -> tuple[Atoms, float, Atoms]:
        """Execute the full rotational barrier search workflow.

        Steps performed:
            1. Topology analysis — identifies dihedral cluster constraints
               and the moving fragment.
            2. Reactant optimization — pre-optimizes the input geometry.
            3. Path search, chosen by ``settings.path_method``:
               ``neb``  — Rodrigues scan + two-phase DyNEB, TS = climbing image;
               ``scan`` — Rodrigues scan only, TS = max-energy image, product = last image;
               ``gsm``  — pyGSM SE-GSM driving the dihedral (no scan).

        Returns:
            Tuple of (ts_geometry, ts_energy, product_geometry).

        Raises:
            RuntimeError: If the path search broke a bond of the reactant in the TS
                guess or in the product (the next rotation step would start from
                another molecule).

        """
        ts_geom, energy, prod, reactant = self._search()
        for label, geom in (("TS guess", ts_geom), ("product", prod)):
            broken = broken_bonds(reactant, geom)
            if broken:
                pairs = ", ".join(f"{a}-{b}" for a, b in broken)
                self.logger.error(f"{self.settings.path_method} path broke bonds {pairs} in the {label}")
                raise RuntimeError(f"Path search broke bonds {pairs} in the {label}: no TS for this conformer.")
        return ts_geom, energy, prod

    def _search(self) -> tuple[Atoms, float, Atoms, Atoms]:
        """Run topology analysis, reactant optimisation and the path search.

        Returns:
            Tuple of (ts_geometry, ts_energy, product_geometry, optimised reactant).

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
            self.atoms.calc = self._calculator()
            reactant = self.opt_manager.run_optimization(self.atoms, "Reactant")
            self._save("reactant_opt.xyz", reactant)

        if self.settings.path_method == "gsm":
            with self.logger.track_workflow_step("SE-GSM PATH SEARCH", step_num=3):
                ts_geom, prod = _run_gsm(reactant, self.settings.dihedral_indices, self.settings.angle, self.work_dir)
                energy = float(ts_geom.get_potential_energy())
                self._save("ts_opt.xyz", ts_geom)
                self._save("product_opt.xyz", prod)
            self.logger.workflow_step("WORKFLOW COMPLETED")
            return convert_to_single_point(ts_geom), energy, convert_to_single_point(prod), reactant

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

            if self.settings.path_method == "scan":
                energies = np.array([img.get_potential_energy() for img in images])
                save_path_energies(self.work_dir / "initial_path.xyz", energies)
                ts_idx = int(np.argmax(energies[1:-1])) + 1 if len(images) > 2 else len(images) - 1
                ts_geom = images[ts_idx]
                energy = float(energies[ts_idx])
                self._save("ts_opt.xyz", ts_geom)
                ts_geom = convert_to_single_point(ts_geom)
                prod = convert_to_single_point(images[-1])
                self.logger.workflow_step("WORKFLOW COMPLETED")
                return ts_geom, energy, prod, reactant

            save_image_energies(self.work_dir / "initial_path.xyz", images)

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

        return ts_geom, energy, prod, reactant


def _run_gsm(reactant: Atoms, dihedral: list[int], angle: float, work_dir: Path) -> tuple[Atoms, Atoms]:
    """Drive the dihedral with pyGSM SE-GSM.

    pyGSM is an optional dependency (the SynLab-OCSA fork in the ``pygsm/`` submodule, NumPy 2 ready),
    imported here only. Its output goes to ``work_dir/gsm.log`` and its ``scratch/`` dir is created
    inside ``work_dir``.

    Args:
        reactant: Optimized reactant with the calculator attached.
        dihedral: Indices ``[i, j, k, l]`` of the dihedral to drive.
        angle: Rotation angle in degrees.
        work_dir: Directory for the pyGSM log and scratch files.

    Returns:
        Tuple of (TS node, last node), both with the reactant calculator attached.

    Raises:
        RuntimeError: If ``j`` or ``k`` has no other bonded neighbour (nothing to drive),
            or if SE-GSM ends early without locating a TS.

    """
    import contextlib

    from pyGSM.coordinate_systems import (  # type: ignore[import-not-found]
        DelocalizedInternalCoordinates, Dihedral, PrimitiveInternalCoordinates, Topology,
    )
    from pyGSM.growing_string_methods import SE_GSM  # type: ignore[import-not-found]
    from pyGSM.level_of_theories.ase import ASELoT  # type: ignore[import-not-found]
    from pyGSM.molecule import Molecule  # type: ignore[import-not-found]
    from pyGSM.optimizers import eigenvector_follow  # type: ignore[import-not-found]
    from pyGSM.potential_energy_surfaces import PES  # type: ignore[import-not-found]
    from pyGSM.utilities import elements  # type: ignore[import-not-found]

    i, j, k, _ = dihedral
    # ponytail: pyGSM wraps the torsion difference into [-180, 180]; stopping 5 deg short fixes the
    # rotation direction for 180 deg steps. SE-GSM stops past the TS anyway and relaxes the last node.
    shift = np.sign(angle) * (abs(angle) - 5.0)

    symbols = reactant.get_chemical_symbols()
    xyz = reactant.positions.copy()
    geom = [[s, *p] for s, p in zip(symbols, xyz)]
    table = elements.ElementData()
    gsm_atoms = [table.from_symbol(s) for s in symbols]

    with contextlib.chdir(work_dir), open("gsm.log", "w") as log, contextlib.redirect_stdout(log):
        top = Topology.build_topology(xyz, gsm_atoms)
        # Drive every a-j-k-m (a bonded to j, m bonded to k) by the same amount = rigid rotation about j-k.
        # Driving only i-j-k-l moves i and l alone and drags the fragments through high-energy distortions.
        driving = [
            ("TORSION", a + 1, j + 1, k + 1, m + 1, (reactant.get_dihedral(a, j, k, m) + shift + 180.0) % 360.0 - 180.0)
            for a in sorted(top.neighbors(j)) if a != k
            for m in sorted(top.neighbors(k)) if m != j
        ]
        if not driving:
            raise RuntimeError(
                f"SE-GSM has no torsion to drive: atom {j} or {k} has no other bonded neighbour "
                f"(neighbours of {j}: {sorted(int(x) for x in top.neighbors(j))}, of {k}: "
                f"{sorted(int(x) for x in top.neighbors(k))}); the input molecule may be broken."
            )
        lot = ASELoT.from_options(reactant.calc, geom=geom, states=[(1, 0)], gradient_states=[(1, 0)])
        pes = PES.from_options(lot=lot, ad_idx=0, multiplicity=1)
        prims = PrimitiveInternalCoordinates.from_options(xyz=xyz, atoms=gsm_atoms, addtr=True, topology=top)
        prims.newMakePrimitives(xyz)
        for _, a, b, c, d, _ in driving:
            dih = Dihedral(a - 1, b - 1, c - 1, d - 1) if a < d else Dihedral(d - 1, c - 1, b - 1, a - 1)
            if dih not in prims.Internals:
                prims.append_prim_to_block(dih)
        coords = DelocalizedInternalCoordinates.from_options(xyz=xyz, atoms=gsm_atoms, addtr=True, primitives=prims)
        mol = Molecule.from_options(geom=geom, PES=pes, coord_obj=coords, Form_Hessian=True)
        gsm = SE_GSM.from_options(
            reactant=mol,
            nnodes=20,
            optimizer=eigenvector_follow.from_options(Linesearch="NoLineSearch", update_hess_in_bg=True),
            driving_coords=driving,
            DQMAG_MAX=0.5,
            ID=0,
        )
        gsm.go_gsm(max_iters=50, opt_steps=20, rtype=2)

    if gsm.end_early:
        raise RuntimeError(f"SE-GSM found no TS (highest node is the last one), see {Path(work_dir) / 'gsm.log'}")

    ts, prod = reactant.copy(), reactant.copy()
    ts.positions = gsm.nodes[gsm.TSnode].xyz
    prod.positions = gsm.nodes[gsm.nnodes - 1].xyz
    ts.calc = prod.calc = reactant.calc
    return ts, prod
