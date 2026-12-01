"""Command-line entry point running the rotational barrier search on each conformer."""

import argparse
import datetime
import sys
import time
from pathlib import Path
from typing import Any

from ase.io import read, write
from threadpoolctl import threadpool_limits

from rotobond.logger.create_log import create_logger
from rotobond.parse_arguments import parse_arguments
from rotobond.managers.config import WorkflowSettings
from rotobond.core.workflow import Rot8Workflow
from rotobond.utils.constants import DEBUG, EV_TO_KCAL


def main() -> None:
    """Run the rotobond CLI and exit with its status code."""
    args = parse_arguments()
    success, valid_data, elapsed = run(args)
    if not valid_data:
        sys.exit(1)
    sys.exit(0)


def run(args: argparse.Namespace) -> tuple[bool, list[list[Any]], datetime.timedelta]:
    """Execute the Rot8 rotational barrier search workflow.

    Sets up logging, reads the input XYZ file, creates the workflow settings,
    runs the :class:`Rot8Workflow` for each conformer sequentially, and
    aggregates the results into a final summary table and output XYZ files.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Tuple containing:

            - Whether the calculation succeeded.
            - List of transition-state results, each entry being
              ``[ts_atoms, ts_energy, product_atoms]``.
            - Elapsed wall-clock time as a
              :class:`~datetime.timedelta` object.

    """
    cli = create_logger(logger_name="CLI", use_console=False, disable_color=False, debug=DEBUG)
    cli.title_screen()

    input_path = Path(args.input_file)
    if not input_path.exists():
        cli.critical_error("Input Error", f"File {args.input_file} not found.")
        sys.exit(1)

    try:
        atoms_list = read(args.input_file, index=':')
        if not isinstance(atoms_list, list):
            atoms_list = [atoms_list]
    except Exception as e:
        cli.critical_error("Input Error", f"Error reading XYZ file: {e}")
        sys.exit(1)

    cli.cli_startup(len(atoms_list), args.input_file)

    settings = WorkflowSettings.from_args(args)

    start_time = time.perf_counter()

    cpus_per_job = args.cpu
    valid_data: list[list[Any]] = []

    for i, atoms in enumerate(atoms_list):
        work_dir = Path(f"conf_{i:03d}")
        work_dir.mkdir(parents=True, exist_ok=True)

        local_log_path = work_dir / f"rotobond_{i}.out"
        local_logger = create_logger(
            logger_name=f"JOB_{i}_LOCAL",
            output_file=local_log_path,
            use_console=False,
            debug=DEBUG,
            disable_color=False
        )

        local_logger.title_screen()
        local_logger.job_start(i, cpus_per_job, str(work_dir))

        try:
            with threadpool_limits(limits=cpus_per_job):
                app = Rot8Workflow(atoms, settings, local_logger, work_dir=work_dir)
                ts_atoms, ts_energy, prod_atoms = app.run()

            energy_val = ts_energy if ts_energy is not None else 0.0
            local_logger.job_end(i, energy_val)
            valid_data.append([ts_atoms, ts_energy, prod_atoms])
            cli.cli_job_collected(i, ts_energy)

        except Exception as e:
            local_logger.job_fail(i, str(e))
            cli.cli_job_failed(i)

    elapsed = datetime.timedelta(seconds=time.perf_counter() - start_time)

    success = False
    if valid_data:
        min_energy = min(item[1] for item in valid_data)
        table_rows = [
            [f"Conf {j_id:03d}", f"{energy:.10f}", f"{(energy - min_energy)*EV_TO_KCAL:.2f}"]
            for j_id, (ts, energy, product) in enumerate(valid_data)
        ]

        cli.table("FINAL SUMMARY (Transition States)", table_rows, ["Conformer", "Abs Energy (eV)", "Rel Energy (kcal/mol)"])

        TS_atoms_list = [item[0] for item in valid_data]
        Product_atoms_list = [item[2] for item in valid_data]

        output_filename = "all_CI_structures.xyz"
        write(output_filename, TS_atoms_list, format='xyz')
        output_filename = "all_Prod_structures.xyz"
        write(output_filename, Product_atoms_list, format='xyz')

        cli.cli_summary(len(TS_atoms_list), len(atoms_list), output_filename, str(elapsed))

        if len(valid_data) == len(atoms_list):
            cli.success_final()
        else:
            cli.success_final_with_errors()
        success = True
    else:
        cli.cli_no_ts()
        cli.critical_final()

    return success, valid_data, elapsed


if __name__ == "__main__":
    main()
