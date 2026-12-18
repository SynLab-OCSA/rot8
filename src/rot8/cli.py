"""Command-line argument parser of the ``rot8`` orchestrator."""

import argparse
import sys
from importlib.metadata import version as _pkg_version
# WARNING: private API from ensemble_analyzer — fragile across updates
from ensemble_analyzer._parser_arguments import print_help_protocol, print_help_threshold


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the rot8 orchestrator.

    Arguments are read from ``sys.argv``. The protocol and threshold help
    flags print their ensemble-analyzer help pages before parsing.

    Returns:
        Namespace with all parsed arguments.

    """
    parser = argparse.ArgumentParser(
        description="Workflow Orchestrator for EnAn and Rot8",
        formatter_class=argparse.RawTextHelpFormatter,
        add_help=False
    )

    input_group = parser.add_argument_group("Orchestrator & Input Data")
    input_group.add_argument("ensemble", type=str, help="Initial ensemble file (.xyz)")
    input_group.add_argument("--protocol", type=str, required=True, help="Protocol file used for all phases")
    input_group.add_argument("--freeze", action="store_true", help="Freeze dihedral during a preliminary optimization before TS search")
    input_group.add_argument("--ts-mode", action="store_true",
                             help="ORCA only: the TS optimisation follows the rotating dihedral "
                                  "(TS_Mode {D i j k l}) instead of the lowest Hessian eigenmode")
    input_group.add_argument("--recalc-hess", type=int, default=None, metavar="N",
                             help="ORCA only: recompute the exact Hessian every N cycles of the TS optimisation "
                                  "(Recalc_Hess). Default: off")
    input_group.add_argument("--fix", type=str, choices=["atom", "dihedral"], default="dihedral", help="Constraint type with --freeze: freeze dihedral angles (default) or individual atoms")

    geom_group = parser.add_argument_group("Geometry & Reaction Parameters")
    geom_group.add_argument("-d", "--dihedral", type=int, nargs=4, required=True, metavar=('i', 'j', 'k', 'l'), help="Dihedral atoms (0-th based. E.g. 1 2 3 4)")
    geom_group.add_argument("-im", "--images", type=int, default=6, dest="n_images", help="Number of intermediate NEB images for Rot8 (default: %(default)s)")
    geom_group.add_argument("-extend", "--extend", action="store_true", help="Extend the path adding one image between each original image in Rot8")
    geom_group.add_argument("--path-method", choices=["scan", "neb", "gsm"], default="neb",
                            help="Path finder: scan only (max-energy image), scan + DyNEB, or pyGSM SE-GSM (default: %(default)s)")
    geom_group.add_argument("--torsional-threshold", type=float, default=None,
                            help="Min dihedral change to consider mode torsional (degrees, default 3.0)")
    from rot8.analysis.ts_cli import add_ts_check_arguments
    add_ts_check_arguments(geom_group)

    system_group = parser.add_argument_group('Chemical System Settings')
    system_group.add_argument("--charge", type=int, default=0, help="Molecular charge (default: %(default)s)")
    system_group.add_argument("-m", "--mult", type=int, default=1, help="Multiplicity (default: %(default)s)")
    system_group.add_argument("-s", "-solv", "--solvent", type=str, default=None, dest="solvent", help="Solvent for solvation. Default: %(default)s")
    system_group.add_argument("-T", "--temperature", default=298.15, type=float, help="Temperature in Kelvin. Default %(default)s")
    system_group.add_argument("-P", "--pressure", default=101.325, type=float, help="Pressure in kPa. Default %(default)s")
    system_group.add_argument("--linear", action="store_true", help="Define if molecule is linear.")
    system_group.add_argument("-alpha", "--alpha", default=4, type=float, help="Alpha value for qRRHO dumping. Default %(default)s")
    system_group.add_argument("-cut-off", "--cut-off", default=100, type=float, help="Cut-off frequency value for qRRHO dumping. Default %(default)s")
    system_group.add_argument("-no-H", "--exclude-H", action="store_false", help="Exclude hydrogen atoms for PCA and RSMD")

    rot8_group = parser.add_argument_group("Rot8 Calculator & Optimization Parameters")
    rot8_group.add_argument("--engine", type=str, default="aimnet", help="Calculator engine for Rot8 (default: %(default)s)")
    rot8_group.add_argument("--method", type=str, default="aimnet2_wb97m_d3_0.pt", help="Rot8 method (engine-dependent). Default: %(default)s")
    rot8_group.add_argument("--task", type=str, default=None, help="Task (UMA/FAIRChem, e.g. 'omol') or head (MACE) of the model. Default: model default")
    rot8_group.add_argument("--basis", type=str, default=None,
                            help="Basis set when --engine orca drives the path search, e.g. def2-SVP. Default: %(default)s")
    rot8_group.add_argument("--add-input", type=str, default="",
                            help="Extra ORCA input for the path search with --engine orca "
                                 "(ORCA input lines: '! keywords' or %%blocks), e.g. '! D3BJ RIJCOSX def2/J'")
    rot8_group.add_argument("--fmax-ci", type=float, default=0.15, help="Force threshold for CI phase in eV/A (default: %(default)s)")
    rot8_group.add_argument("--fmax-prerelax", type=float, default=0.50, help="Force threshold for pre-relax in eV/A (default: %(default)s)")

    misc_group = parser.add_argument_group("Resources & Logs")
    misc_group.add_argument("--cpu", type=int, default=8, help="Max total cpu to allocate (EnAn & Rot8. default: %(default)s)")
    misc_group.add_argument("-o", "--output", default="rot8.out", help="Log filename. Default: %(default)s")
    misc_group.add_argument("--disable-color", action="store_true", help="Disable colored output")

    help_group = parser.add_argument_group("Help")
    help_group.add_argument("-h", "--help", action="help", help="Show this help message")
    help_group.add_argument("-h-p", "--help-protocol", action="store_true", help="Format correctly the protocol JSON-file")
    help_group.add_argument("-h-t", "--help-threshold", action="store_true", help="Format correctly the threshold JSON-file")
    # version from the git tag (setuptools-scm): X.Y.Z on a release, X.Y+1.0.devN after it
    help_group.add_argument("-v", "--version", action="version", version=f"rot8 {_pkg_version('rot8')}",
                            help="Show the version number and exit")

    a = sys.argv
    if "-h-p" in a or "--help-protocol" in a:
        print_help_protocol()
    if "-h-t" in a or "--help-threshold" in a:
        print_help_threshold()

    args = parser.parse_args()
    if args.engine.lower() == "orca" and not args.basis:
        parser.error("--engine orca needs --basis (e.g. --basis def2-SVP)")
    return args
