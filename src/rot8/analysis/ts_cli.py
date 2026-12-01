"""TS validation + report generation for rot8 TS checkpoint directories."""

import argparse
import contextlib
import glob
import os
import sys
from typing import TypedDict

from rot8.analysis.report import (
    DEFAULT_ALPHA, DEFAULT_CUT_OFF, DEFAULT_PRESSURE, DEFAULT_TEMP,
    _parse_checkpoint, ReportGenerator,
)
from rot8.analysis.freq_projection import reproject_checkpoint
from rot8.analysis.ts_checker import TSChecker, collect_gs_dihedrals
from rot8.analysis.ts_movie import process_ts_dir


class TSCheckKwargs(TypedDict):
    """TS-check criteria forwarded to :class:`~rot8.analysis.ts_checker.TSChecker`."""

    torsional_threshold: float | None
    require_dominant: bool
    max_imag: int | None
    dgs_min: float


def add_ts_check_arguments(parser: argparse._ActionsContainer) -> None:
    """Add the TS-check options shared by ``rot8`` and ``rot8_tscheck``.

    Args:
        parser: Parser or argument group receiving the options.

    """
    parser.add_argument("--no-dominance", action="store_false", dest="require_dominant",
                        help="Keep TS whose imaginary mode twists another bond more than j-k "
                             "(default: such TS are excluded)")
    parser.add_argument("--max-imag", type=int, default=TSChecker.MAX_IMAG,
                        help="Max imaginary frequencies below -20 cm⁻¹ for a TS "
                             f"(default: {TSChecker.MAX_IMAG}; 0 disables the check)")
    parser.add_argument("--dgs-min", type=float, default=TSChecker.DGS_MIN,
                        help="Exclude TS whose dihedral is within this many degrees of a computed "
                             f"GS conformer (default: {TSChecker.DGS_MIN:g}; 0 disables the check)")


def ts_check_kwargs(args: argparse.Namespace) -> TSCheckKwargs:
    """Build TSChecker keyword arguments from parsed options.

    Options missing from ``args`` fall back to the TSChecker defaults.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Keyword arguments for :class:`~rot8.analysis.ts_checker.TSChecker`.

    """
    return {
        "torsional_threshold": getattr(args, "torsional_threshold", None),
        "require_dominant": getattr(args, "require_dominant", True),
        "max_imag": getattr(args, "max_imag", TSChecker.MAX_IMAG),
        "dgs_min": getattr(args, "dgs_min", TSChecker.DGS_MIN),
    }


def main() -> None:
    """Run the ``rot8_tscheck`` command-line program."""
    ap = argparse.ArgumentParser(
        description="Re-run TS displacement validation + generate GS/TS report."
    )
    ap.add_argument("workdir", help="Rot8 working directory")
    ap.add_argument("--dihedral", "-d", nargs=4, type=int, required=True,
                    metavar=("I", "J", "K", "L"),
                    help="Dihedral atom indices (0-based)")
    ap.add_argument("--gs-threshold", type=float, default=None,
                    help="Override hybridization thresholds with a single value (degrees)")
    ap.add_argument("--torsional-threshold", type=float, default=None,
                    help="Min dihedral change to consider mode torsional (degrees, default 3.0)")
    add_ts_check_arguments(ap)
    ap.add_argument("-o", "--output", type=str, default=None,
                    help="Write output to file instead of stdout")

    report_grp = ap.add_argument_group("report options")
    report_grp.add_argument("-T", "--temperature", type=float, default=DEFAULT_TEMP,
                            help=f"Temperature (K) for Boltzmann weighting (default: {DEFAULT_TEMP})")
    report_grp.add_argument("--step", type=int, default=None,
                            help="Use energy from protocol step N (default: last step)")
    report_grp.add_argument("--pressure", type=float, default=DEFAULT_PRESSURE,
                            help=f"Pressure (kPa) for thermochemistry (default: {DEFAULT_PRESSURE})")
    report_grp.add_argument("--cut-off", type=float, default=DEFAULT_CUT_OFF, dest="cut_off",
                            help=f"qRRHO cut-off frequency in cm\u207b\u00b9 (default: {DEFAULT_CUT_OFF})")
    report_grp.add_argument("--alpha", type=int, default=DEFAULT_ALPHA,
                            help=f"qRRHO damping alpha (default: {DEFAULT_ALPHA})")
    report_grp.add_argument("--linear", action="store_true",
                            help="Molecule is linear")
    report_grp.add_argument("--mult", type=int, default=1,
                            help="Spin multiplicity for electronic entropy (default: 1)")
    args = ap.parse_args()

    if args.output:
        with open(args.output, "w") as fh, contextlib.redirect_stdout(fh):
            _run(args)
    else:
        _run(args)


def _reproject_legacy_frequencies(workdir: str, args: argparse.Namespace) -> None:
    """Project out rigid-body modes from legacy 3N-frequency records and redo qRRHO.

    Applies to every GS/TS checkpoint so that TS - GS barriers stay consistent.
    Checkpoints already written by the projecting EnAn are left untouched.

    Args:
        workdir: Path to the rot8 working directory.
        args: Parsed options providing the thermochemistry settings.

    """
    for d in sorted(glob.glob(os.path.join(workdir, "step_*"))):
        ckpt = os.path.join(d, "checkpoint.json")
        if not os.path.isfile(ckpt):
            continue
        n = reproject_checkpoint(
            ckpt, temperature=args.temperature, pressure=args.pressure,
            cut_off=args.cut_off, alpha=args.alpha, linear=args.linear, mult=args.mult,
        )
        if n:
            print(f"  [FREQ] {os.path.basename(d)}: {n} record(s) re-projected, "
                  "qRRHO recomputed (backup: checkpoint.json.bak)")


def _run(args: argparse.Namespace) -> None:
    """Validate every TS directory, write imaginary-mode movies and the GS/TS report.

    Args:
        args: Parsed ``rot8_tscheck`` options.

    """
    workdir = os.path.abspath(args.workdir)
    dihedral: list[int] = list(args.dihedral)

    ts_dirs: list[str] = []
    for d in sorted(glob.glob(os.path.join(workdir, "step_*"))):
        basename = os.path.basename(d)
        if basename.endswith("_TS") and os.path.isfile(os.path.join(d, "checkpoint.json")):
            ts_dirs.append(d)

    if not ts_dirs:
        print(f"[ERROR] No TS directories with checkpoint.json found in {workdir}")
        sys.exit(1)

    _reproject_legacy_frequencies(workdir, args)
    gs_dihedrals = collect_gs_dihedrals(workdir, dihedral)

    total_good = 0
    total_bad = 0
    total_confs = 0
    for ts_dir in ts_dirs:
        basename = os.path.basename(ts_dir)
        ckpt_path = os.path.join(ts_dir, "checkpoint.json")
        with open(ckpt_path) as f:
            raw = _parse_checkpoint(f.read())
        n_total = sum(1 for conf in raw.values() if conf.get("active", True))

        checker = TSChecker(ts_dir, dihedral, gs_threshold=args.gs_threshold,
                            gs_dihedrals=gs_dihedrals, **ts_check_kwargs(args))
        good, bad = checker.run()
        total_good += len(good)
        total_bad += len(bad)
        total_confs += n_total

        ng = len(good)
        nb = len(bad)
        if n_total == ng:
            print(f"  [{basename}] {ng}/{n_total} torsional")
        else:
            print(f"  [{basename}] {ng}/{n_total} torsional, {nb} excluded")

        n_movies = process_ts_dir(ts_dir, conf_numbers=good)
        if n_movies:
            print(f"           {n_movies} movie(s) written")

    print(f"[DONE] {len(ts_dirs)} TS directories processed")
    print(f"       Total conformers: {total_confs}")
    print(f"       Good (torsional): {total_good}")
    print(f"       Bad (non-torsional): {total_bad}")

    print("\n" + "=" * 60)
    print("  Generating report from updated checkpoints...")
    print("=" * 60)
    print()

    report = ReportGenerator.run_from_workdir(
        workdir=workdir, save=True, temperature=args.temperature,
        gs_step=args.step, pressure=args.pressure,
        cut_off=args.cut_off, alpha=args.alpha,
        linear=args.linear, mult=args.mult,
    )
    if report:
        print(report)

    # Cleanup temporary filtered checkpoints
    for ts_dir in ts_dirs:
        fpath = os.path.join(ts_dir, ".checkpoint_filtered.json")
        if os.path.isfile(fpath):
            os.remove(fpath)


if __name__ == "__main__":
    main()
