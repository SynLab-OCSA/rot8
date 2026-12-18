"""Command-line argument parsing and validation for rotobond."""

import argparse
from importlib.metadata import version as _pkg_version

from rotobond.managers.config import QM_ENGINES, get_dynamic_methods


def _engine_help(valid_methods: dict[str, list[str]]) -> str:
    """Build the ``--engine`` help text from the locally available models."""
    help_str = "Calculator engine to use. Supported engines and methods:\n"
    for engine, methods in valid_methods.items():
        help_str += f"  - {engine}: {', '.join(methods)}\n"
    help_str += "  - orca: any functional as --method, with --basis (and --add-input)\n"
    help_str += "\nTo add new models, place the weights (.pt, .jpt or .model) in:\n"
    help_str += "  ~/.ensemble_analyzer/models/<engine_name>/\n"
    help_str += "or set ENAN_MODELS_DIR (or ROT8_MODELS_DIR) for a custom shared path.\n"
    help_str += "\n(default: %(default)s)"
    return help_str


def validate_arguments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    valid_methods: dict[str, list[str]] | None = None,
) -> argparse.Namespace:
    """Validate parsed command-line arguments for consistency.

    Checks that the selected method is compatible with the chosen engine.

    Args:
        parser: The argument parser instance.
        args: The parsed arguments.
        valid_methods: Engine -> methods map.
            Scanned from the models directory when omitted.

    Returns:
        The validated arguments.

    Raises:
        SystemExit: If the method is not available for the chosen engine.

    """
    if valid_methods is None:
        valid_methods = get_dynamic_methods()

    if args.engine in QM_ENGINES:
        if not getattr(args, "basis", None):
            parser.error(f"Engine '{args.engine}' needs --basis (e.g. --basis def2-SVP).")
        return args
    if args.engine not in valid_methods:
        parser.error(
            f"Engine '{args.engine}' has no models available. Place the weights in "
            f"~/.ensemble_analyzer/models/{args.engine}/ or $ENAN_MODELS_DIR/{args.engine}/. "
            f"Available engines: {', '.join(valid_methods)}"
        )
    if args.method not in valid_methods[args.engine]:
        parser.error(
            f"Invalid method '{args.method}' for engine '{args.engine}'. "
            f"Choose from: {valid_methods[args.engine]}"
        )
    return args


def parse_arguments() -> argparse.Namespace:
    """Parse and validate command-line arguments for Rot8.

    Arguments are organized into logical groups: input, reaction/NEB,
    chemical system, calculator, and hardware.

    Returns:
        The parsed and validated arguments.

    """
    valid_methods = get_dynamic_methods()

    parser = argparse.ArgumentParser(
        description="Automated Rotational Barrier Search",
        formatter_class=argparse.RawTextHelpFormatter
    )

    input_group = parser.add_argument_group("Input Settings")

    input_group.add_argument(
        "input_file",
        type=str,
        help="Path to the input geometry file (.xyz)"
    )

    input_group.add_argument(
        "-i", "--indices",
        type=int,
        nargs=4,
        required=True,
        dest="dihedral_indices",
        metavar=('i', 'j', 'k', 'l'),
        help="Atom indices for the dihedral angle (0-based)"
    )

    reaction_group = parser.add_argument_group("Reaction & NEB Settings")

    reaction_group.add_argument(
        "-a", "--angle",
        type=float,
        default=180.0,
        help="Rotation angle in degrees (default: %(default)s)"
    )

    reaction_group.add_argument(
        "-im", "--images",
        type=int,
        default=6,
        dest="n_images",
        help="Number of intermediate NEB images (default: %(default)s)"
    )

    reaction_group.add_argument(
        "-extend", "--extend",
        action="store_true",
        help="Extend the path adding one image between each original image (default: %(default)s)"
    )

    reaction_group.add_argument(
        "--path-method",
        choices=["scan", "neb", "gsm"],
        default="neb",
        help="Path finder: scan only, scan + DyNEB, or pyGSM SE-GSM (default: %(default)s)"
    )

    system_group = parser.add_argument_group("Chemical System Settings")

    system_group.add_argument(
        "--charge",
        type=int,
        default=0,
        help="Molecular charge (default: %(default)s)"
    )

    system_group.add_argument(
        "-m", "--mult",
        type=int,
        default=1,
        help="Multiplicity (default: %(default)s)"
    )

    system_group.add_argument(
        "-s", "-solv", "--solvent",
        type=str,
        default=None,
        dest="solvent",
        help="Solvent for solvation (e.g., 'water', 'acetonitrile'). Ignored if engine will not accept solvation models. Default: %(default)s)"
    )

    calc_group = parser.add_argument_group("Calculator & Optimization Settings")

    calc_group.add_argument(
        "-e", "--engine",
        type=str,
        choices=list(valid_methods.keys()) + list(QM_ENGINES),
        default="aimnet",
        help=_engine_help(valid_methods)
    )

    calc_group.add_argument(
        "-method", "--method",
        type=str,
        default="aimnet2_wb97m_d3_0.pt",
        help="Calculator method to use. It is engine-dependent (default: %(default)s)"
    )

    calc_group.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task (UMA/FAIRChem, e.g. 'omol') or head (MACE) of the model (default: model default)"
    )

    calc_group.add_argument(
        "--basis",
        type=str,
        default=None,
        help="Basis set for QM engines (orca), e.g. def2-SVP (default: %(default)s)"
    )

    calc_group.add_argument(
        "--add-input",
        type=str,
        default="",
        help="Extra ORCA input for the path search (ORCA input lines: '! keywords' or %%blocks), e.g. '! D3BJ RIJCOSX def2/J'"
    )

    calc_group.add_argument(
        "--fmax-ci",
        type=float,
        default=0.15,
        help="Force convergence threshold for CI phase in eV/A (default: %(default)s)"
    )

    calc_group.add_argument(
        "--fmax-prerelax",
        type=float,
        default=0.50,
        help="Force threshold for pre-relaxation phase in eV/A (default: %(default)s)"
    )

    resource_group = parser.add_argument_group("Hardware & Resource Allocation")

    resource_group.add_argument(
        "--cpu",
        type=int,
        default=8,
        help="Maximum total cpu to allocate. (default: %(default)s)"
    )

    # version from the git tag (setuptools-scm): X.Y.Z on a release, X.Y+1.0.devN after it
    parser.add_argument("-v", "--version", action="version",
                        version=f"rotobond (rot8) {_pkg_version('rot8')}",
                        help="Show the version number and exit")

    args: argparse.Namespace = parser.parse_args()
    return validate_arguments(parser, args, valid_methods)
