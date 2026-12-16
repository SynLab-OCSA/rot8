"""Orchestrator of the rot8 rotational barrier search workflow."""

import argparse
import glob
import os
import sys

from ase.io import read

from rot8.core.utils import _concatenate_xyz, _extract_energies, _protocol_ml_potential, _warn_protocol_mismatch
from rot8.runners import EnAnRunner, Rot8Runner
from rot8.logger import create_logger
from rot8.analysis.report import ReportGenerator
from rot8.analysis.ts_checker import TSChecker, collect_gs_dihedrals
from rot8.analysis.ts_cli import ts_check_kwargs
from rot8.analysis.timing import parse_rot8_out, format_detailed_table


class Rot8Abort(RuntimeError):
    """Raised when the workflow cannot continue; already logged as critical."""


def _flag_given(flag: str) -> bool:
    """Check whether ``flag`` is on the command line, as ``--flag value`` or ``--flag=value``.

    Args:
        flag: Long option name, including the leading dashes.

    Returns:
        True if the option was given explicitly.

    """
    return any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:])


def _has_structures(xyz: str) -> bool:
    """Check whether an XYZ file exists and holds at least one structure.

    Args:
        xyz: Path to the XYZ file.

    Returns:
        True if the file starts with an atom count.

    """
    if not os.path.isfile(xyz):
        return False
    with open(xyz) as f:
        first = f.readline().strip()
    return first.isdigit() and int(first) > 0


class Orchestrator:
    """Orchestrator for the full rotational barrier search workflow.

    Manages the sequence of phases:
        1. Dihedral consistency check and correction.
        2. Initial ensemble optimization (ground state).
        3. Rotation loop: NEB rotation, TS optimization, product optimization.
        4. Final PCA clustering.
        5. Report generation.

    Attributes:
        args: Parsed command-line arguments (engine/method/task may be
            filled in from the protocol).
        initial_ensemble: Absolute path to the current starting ensemble.
        protocol: Absolute path to the protocol file.
        freeze: Whether the frozen pre-optimization is enabled.
        dihedral: Four atom indices [i, j, k, l] of the rotating dihedral.
        enan_runner: Runner for ensemble-analyzer optimizations and PCA.
        rot8_runner: Runner for rotobond path searches and corrections.
        log_file: Log file name.
        logger: Orchestrator logger.
        angle_step: Rotation step in degrees (set by :meth:`run`).

    """

    def __init__(self, args: argparse.Namespace) -> None:
        """Initialize the orchestrator with parsed command-line arguments.

        Extracts engine and method from the protocol file if not set in
        args, and creates the EnAn and Rot8 runners.

        Args:
            args: Parsed command-line arguments.

        """
        self.args = args
        self.initial_ensemble = os.path.abspath(args.ensemble)
        self.protocol = os.path.abspath(args.protocol)
        self.freeze = args.freeze
        self.dihedral = args.dihedral

        # rot8 has no short form for these: '-m' is --mult
        engine_explicit = _flag_given('--engine')
        method_explicit = _flag_given('--method')

        task_explicit = _flag_given('--task')

        proto_engine, proto_method, proto_task = _protocol_ml_potential(self.protocol)

        if not engine_explicit and not method_explicit and not task_explicit and proto_engine and proto_method:
            self.args.engine = proto_engine
            self.args.method = proto_method
            self.args.task = proto_task
        elif (engine_explicit or method_explicit or task_explicit) and proto_engine and proto_method:
            _warn_protocol_mismatch(
                proto_engine, proto_method, self.args.engine, self.args.method,
                proto_task, getattr(self.args, "task", None),
            )

        self.enan_runner = EnAnRunner(args)
        self.rot8_runner = Rot8Runner(args)
        self.log_file = getattr(args, "output", None) or "rot8.out"
        self.logger = create_logger(self.log_file, debug=bool(os.environ.get("DEBUG")), disable_color=args.disable_color)

    def run(self) -> None:
        """Execute the full rotational barrier search workflow.

        Raises:
            Rot8Abort: If the input ensemble is empty or every conformer is
                outside the dihedral tolerance.

        """
        all_ensembles: list[str] = []
        gs_ensembles: list[str] = []
        ts_ensembles: list[str] = []
        ts_energies: list[float] = []
        ts_steps: list[tuple[int, str]] = []

        atoms_list = read(self.initial_ensemble, index=':')
        if not isinstance(atoms_list, list):
            atoms_list = [atoms_list]

        if not atoms_list:
            self.logger.critical_error("Startup", "The provided ensemble XYZ file is empty.")
            raise Rot8Abort("The provided ensemble XYZ file is empty.")

        from rot8.core.dihedral import _classify_hybridization
        _, j, k, _ = self.dihedral
        hybrid, _, self.angle_step = _classify_hybridization(atoms_list[0], j, k)

        self.logger.startup(self.initial_ensemble, self.protocol, self.dihedral, self.angle_step, self.freeze)

        # Dihedral Consistency Check + Correction
        corrected_path, plan = self.rot8_runner.correct(atoms_list, self.dihedral, self.logger)

        if plan.skipped:
            self.logger.info(f"{self.logger.ARROW} {len(atoms_list)} conformer — skipping dihedral check")
        elif plan.n_kept == 0:
            self.logger.critical_error("Dihedral Check", "All conformers are outside tolerance.")
            raise Rot8Abort("All conformers are outside tolerance.")

        self.initial_ensemble = corrected_path

        # Initial Optimization
        init_dir = "step_000_GS"
        self.logger.init_opt(init_dir)
        self.logger.info(f"  {self.logger.ARROW} ensemble-analyzer log: {init_dir}/enan_min.log")
        gs_ensemble = self.enan_runner.optimize(self.initial_ensemble, self.protocol, init_dir, mode="min")
        gs_energies_initial = _extract_energies(gs_ensemble, "GS")
        if gs_energies_initial:
            self.logger.info(f"  {len(gs_energies_initial)} GS conformers, min E = {min(gs_energies_initial):.6f} Eh")
        all_ensembles.append(gs_ensemble)
        gs_ensembles.append(gs_ensemble)
        self.logger.init_opt_done()

        n_steps = int(360 / self.angle_step)

        # Rotation Loop
        for step in range(1, n_steps + 1):
            current_angle = step * self.angle_step
            self.logger.angle_start(current_angle)
            step_prefix = f"step_{step:03d}_ang_{int(current_angle)}"

            # Rotation
            self.logger.rot8_step(step_prefix)
            rot_dir = f"{step_prefix}_rot"
            ts_ensemble, prod_ensemble = self.rot8_runner.rotate(gs_ensemble, self.dihedral, self.angle_step, rot_dir)
            self.logger.rot8_done()

            # The path search can fail for every conformer (e.g. SE-GSM with no driving
            # coordinate): no CI file, hence no TS and no product to carry on from. Stop
            # the rotation here; TS check, report and GS files use the steps already done.
            if not _has_structures(ts_ensemble):
                self.logger.warn(f"    {self.logger.ARROW} Path search failed for step {step:03d} "
                                 f"(no CI structures in {rot_dir}): rotation stopped here")
                break

            # TS Optimization (with optional frozen pre-optimization)
            ts_dir = f"{step_prefix}_TS"
            if self.freeze:
                self.logger.enan_frozen_opt(step_prefix, self.args.fix)
                self.logger.info(f"    {self.logger.ARROW} ensemble-analyzer log: {ts_dir}/enan_frozen.log")
                self.enan_runner.optimize(ts_ensemble, self.protocol, ts_dir, mode="frozen")
                self.logger.enan_frozen_done()
            else:
                self.logger.enan_ts_opt(step_prefix)
                self.logger.info(f"    {self.logger.ARROW} ensemble-analyzer log: {ts_dir}/enan_ts.log")
                self.enan_runner.optimize(ts_ensemble, self.protocol, ts_dir, mode="ts")
                self.logger.enan_ts_done()

            # TS check runs after the loop: it needs every GS (including this step's
            # product) and does not affect propagation, which starts from prod_ensemble.
            ts_steps.append((step, os.path.abspath(ts_dir)))

            # Product Optimization (skip last step — same as initial GS)
            if step < n_steps:
                self.logger.enan_prod_opt(step_prefix)
                prod_dir = f"{step_prefix}_GS"
                self.logger.info(f"    {self.logger.ARROW} ensemble-analyzer log: {prod_dir}/enan_min.log")
                gs_ensemble = self.enan_runner.optimize(prod_ensemble, self.protocol, prod_dir, mode="min")
                prod_energies = _extract_energies(gs_ensemble, f"Prod_{step:03d}")
                if prod_energies:
                    self.logger.info(f"    {self.logger.ARROW} Product min E = {min(prod_energies):.6f} Eh")
                all_ensembles.append(gs_ensemble)
                gs_ensembles.append(gs_ensemble)
                self.logger.enan_prod_done()

        # TS Check — imaginary mode must be the j-k torsion, away from every computed GS
        gs_dihedrals = collect_gs_dihedrals(os.getcwd(), self.dihedral)
        for step, ts_dir in ts_steps:
            TSChecker(ts_dir, self.dihedral, logger=self.logger, gs_dihedrals=gs_dihedrals,
                      **ts_check_kwargs(self.args)).run()

            ts_good_xyz = os.path.join(ts_dir, "good_TS.xyz")
            if os.path.isfile(ts_good_xyz):
                ts_ens_energies = _extract_energies(ts_good_xyz, f"TS_{step:03d}")
                if ts_ens_energies:
                    ts_energies.extend(ts_ens_energies)
                    self.logger.info(f"    {self.logger.ARROW} TS energies: min {min(ts_ens_energies):.6f} Eh, "
                                     f"collected {len(ts_ens_energies)} conformers")
                all_ensembles.append(ts_good_xyz)
                ts_ensembles.append(ts_good_xyz)
            else:
                self.logger.warn(f"    {self.logger.ARROW} No valid TS found for step {step:03d}, skipping")

        # Final PCA (skip if ≤2 conformers — PCA is meaningless)
        n_total = sum(1 for xyz in all_ensembles for line in open(xyz) if line.strip().isdigit())
        if n_total > 2:
            self.logger.pca_run()
            pca_dir = "final_pca"
            self.enan_runner.run_pca(all_ensembles, pca_dir)
            self.logger.pca_done()
        else:
            self.logger.info(f"  Skipping PCA: only {n_total} conformer{'s' if n_total != 1 else ''}")

        # Generate comprehensive GS/TS report
        ReportGenerator.run_from_workdir(workdir=os.getcwd(), logger=self.logger)

        # Cleanup temporary filtered checkpoints
        for fpath in glob.glob(os.path.join(os.getcwd(), "step_*", ".checkpoint_filtered.json")):
            os.remove(fpath)

        # Write combined GS and TS ensemble XYZ files
        _concatenate_xyz(gs_ensembles, "all_GS.xyz")
        if ts_ensembles:
            _concatenate_xyz(ts_ensembles, "all_TS.xyz")
            self.logger.info(f"  Written all_TS.xyz ({len(ts_ensembles)} files concatenated)")
        self.logger.info(f"  Written all_GS.xyz ({len(gs_ensembles)} files concatenated)")

        self.logger.success()

        # Timing table
        log_path = os.path.join(os.getcwd(), self.log_file)
        if os.path.isfile(log_path):
            data = parse_rot8_out(log_path)
            self.logger.info("\n" + format_detailed_table(data))

