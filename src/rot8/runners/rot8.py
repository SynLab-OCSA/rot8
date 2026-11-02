"""Runner for rotobond rotational barrier search via NEB."""

from __future__ import annotations

import os
import argparse
from typing import List, Tuple, Any

from ase import Atoms
from ase.io import write

from rotobond.cli import run as run_rotobond
from enan_calculators import get_ase_calculator

from rot8.runners._workdir import work_in_dir
from rot8.core.dihedral import CorrectionPlan


class Rot8Runner:
    """Runner wrapping rotobond NEB calculations and dihedral corrections."""

    def __init__(self, base_args: argparse.Namespace) -> None:
        self.base_args = base_args

    def correct(
        self, atoms_list: List[Atoms], dihedral_indices: List[int], logger: Any,
        work_dir: str = ".",
    ) -> Tuple[str, CorrectionPlan]:
        """Check dihedral consistency and correct flipped conformers.

        If corrections are needed, each flipped conformer is re-optimised
        with the target dihedral angle using the configured calculator engine.

        Args:
            atoms_list (List[Atoms]): List of ASE Atoms objects representing the ensemble.
            dihedral_indices (List[int]): Four atom indices defining the dihedral angle.
            logger (Any): Logger instance with ``.info()``, ``.TICK``, and ``.ARROW``.
            work_dir (str): Working directory for the corrected ensemble output.

        Returns:
            Tuple[str, CorrectionPlan]: Path to corrected XYZ file and the CorrectionPlan.
        """
        from rot8.core.corrector import correct_conformer
        from rot8.core.dihedral import correct_ensemble_by_dihedral

        plan = correct_ensemble_by_dihedral(atoms_list, dihedral_indices)
        self._log_dihedral_check(logger, plan)

        if plan.n_corrected == 0:
            out_path = os.path.join(os.path.abspath(work_dir), "corrected_ensemble.xyz")
            write(out_path, atoms_list)
            return out_path, plan

        calculator = get_ase_calculator(
            self.base_args.engine,
            charge=self.base_args.charge,
            mult=self.base_args.mult,
            method=self.base_args.method,
            solvent=self.base_args.solvent,
        )

        failed: List[int] = []
        for idx, angle in plan.corrections.items():
            try:
                corrected = correct_conformer(
                    atoms_list[idx], dihedral_indices, angle,
                    calculator=calculator,
                )
            except Exception as e:
                failed.append(idx)
                logger.error(f"  {logger.FAIL} Conformer {idx} correction failed, conformer discarded: {e}")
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
    def _log_dihedral_check(logger: Any, plan: CorrectionPlan) -> None:
        """Log the dihedral consistency check results.

        Args:
            logger (Any): Logger instance with custom attributes (``.TICK``, ``.ARROW``).
            plan (CorrectionPlan): CorrectionPlan from the dihedral consistency check.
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

    def rotate(self, ensemble: str, dihedral: list, angle: float, output_dir: str) -> tuple[str, str]:
        """Run a rotobond rotational barrier scan (with or without DyNEB).

        The ``--no-neb`` flag is passed through to ``Rot8Workflow``, which
        skips the collective DyNEB and extracts the max-energy image and the
        last image from the individually-optimised scan.

        Args:
            ensemble (str): Path to the input ensemble XYZ file.
            dihedral (list): Four atom indices [i, j, k, l] defining the rotation axis.
            angle (float): Target dihedral angle for the scan.
            output_dir (str): Working directory for the rotobond run.

        Returns:
            tuple[str, str]: Paths to CI structures XYZ and product structures XYZ.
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
