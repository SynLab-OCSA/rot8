"""Runner for rotobond rotational barrier search via NEB."""

from __future__ import annotations

import os
import argparse
from typing import TYPE_CHECKING

from ase import Atoms
from ase.io import write

from rotobond.cli import run as run_rotobond
from rotobond.core.workflow import build_calculator

from rot8.runners._workdir import work_in_dir
from rot8.core.dihedral import CorrectionPlan

if TYPE_CHECKING:
    from rot8.logger import OrchestratorLogger


class Rot8Runner:
    """Runner wrapping rotobond NEB calculations and dihedral corrections.

    Attributes:
        base_args: Parsed rot8 command-line arguments.

    """

    def __init__(self, base_args: argparse.Namespace) -> None:
        """Initialize the runner.

        Args:
            base_args: Parsed rot8 command-line arguments.

        """
        self.base_args = base_args

    def correct(
        self, atoms_list: list[Atoms], dihedral_indices: list[int], logger: OrchestratorLogger,
        work_dir: str = ".",
    ) -> tuple[str, CorrectionPlan]:
        """Check dihedral consistency and correct flipped conformers.

        If corrections are needed, each flipped conformer is re-optimised
        with the target dihedral angle using the configured calculator engine.

        Args:
            atoms_list: List of ASE Atoms objects representing the ensemble.
            dihedral_indices: Four atom indices defining the dihedral angle.
            logger: Orchestrator logger.
            work_dir: Working directory for the corrected ensemble output.

        Returns:
            Path to corrected XYZ file and the CorrectionPlan.

        Raises:
            RuntimeError: If no conformer is left after discarding those
                whose correction failed.

        """
        from rot8.core.corrector import correct_conformer
        from rot8.core.dihedral import correct_ensemble_by_dihedral

        plan = correct_ensemble_by_dihedral(atoms_list, dihedral_indices)
        self._log_dihedral_check(logger, plan)

        if plan.n_corrected == 0:
            out_path = os.path.join(os.path.abspath(work_dir), "corrected_ensemble.xyz")
            write(out_path, atoms_list)
            return out_path, plan

        a = self.base_args
        calculator = build_calculator(
            a.engine, charge=a.charge, mult=a.mult, method=a.method, solvent=a.solvent,
            task=getattr(a, "task", None), basis=getattr(a, "basis", None),
            cpu=getattr(a, "cpu", 1), add_input=getattr(a, "add_input", "") or "",
            directory=os.path.join(os.path.abspath(work_dir), "dihedral_correction", "orca"),
        )

        failed: list[int] = []
        for idx, angle in plan.corrections.items():
            try:
                corrected = correct_conformer(
                    atoms_list[idx], dihedral_indices, angle,
                    calculator=calculator,
                )
            except Exception as e:
                # Full traceback only for the first failure: the same error
                # usually repeats for every conformer.
                logger.error(
                    f"  {logger.FAIL} Conformer {idx} correction failed, conformer discarded: {e}",
                    exc_info=not failed,
                )
                failed.append(idx)
                continue
            atoms_list[idx] = corrected
            logger.info(f"  {logger.TICK} Conformer {idx} corrected (\u0394 = {angle:.1f}\u00b0)")

        if failed:
            atoms_list = [a for i, a in enumerate(atoms_list) if i not in failed]
            if not atoms_list:
                raise RuntimeError("Dihedral correction failed for every conformer.")

        out_path = os.path.join(os.path.abspath(work_dir), "corrected_ensemble.xyz")
        write(out_path, atoms_list)
        return out_path, plan

    @staticmethod
    def _log_dihedral_check(logger: OrchestratorLogger, plan: CorrectionPlan) -> None:
        """Log the dihedral consistency check results.

        Args:
            logger: Orchestrator logger.
            plan: CorrectionPlan from the dihedral consistency check.

        """
        logger.info("")
        logger.info(f"{'='*70}")
        logger.info(f"{'DIHEDRAL CONSISTENCY CHECK':^70}")
        logger.info(f"{'='*70}")
        logger.info(f"{logger.ARROW} Bond type: {plan.hybrid}  (tolerance: {plan.tolerance:.0f}\u00b0)")
        if plan.n_clusters > 1:
            for i, cluster in enumerate(plan.clusters):
                c_mean = sum(cluster) / len(cluster)
                logger.info(f"  Cluster {i+1}: n={len(cluster)}  mean={c_mean:.1f}\u00b0")
            logger.info(f"{logger.ARROW} Keeping cluster containing the first conformer")
        logger.info(f"{logger.ARROW} Dihedrals: {[f'{d:.1f}°' for d in plan.dihedrals]}")
        logger.info(f"{logger.ARROW} {plan.n_kept} conformers within tolerance, "
                     f"{plan.n_corrected} to correct")

    def rotate(self, ensemble: str, dihedral: list[int], angle: float, output_dir: str) -> tuple[str, str]:
        """Run a rotobond rotational barrier search.

        ``--path-method`` (scan | neb | gsm) is passed through to ``Rot8Workflow``.

        Args:
            ensemble: Path to the input ensemble XYZ file.
            dihedral: Four atom indices [i, j, k, l] defining the rotation axis.
            angle: Target dihedral angle for the scan.
            output_dir: Working directory for the rotobond run.

        Returns:
            Paths to CI structures XYZ and product structures XYZ.

        """
        abs_ensemble = os.path.abspath(ensemble)
        abs_outdir = os.path.abspath(output_dir)

        with work_in_dir(abs_outdir):
            args_dict = vars(self.base_args).copy()
            args_dict.update({
                "input_file": abs_ensemble,
                "dihedral_indices": dihedral,
                "angle": angle,
                "output": "rotobond.out",
                "engine": self.base_args.engine,
                "method": self.base_args.method,
                "fmax_ci": self.base_args.fmax_ci,
                "fmax_prerelax": self.base_args.fmax_prerelax,
            })
            args = argparse.Namespace(**args_dict)
            run_rotobond(args)

        return os.path.join(abs_outdir, "all_CI_structures.xyz"), os.path.join(abs_outdir, "all_Prod_structures.xyz")
