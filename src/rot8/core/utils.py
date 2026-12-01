"""Helpers for XYZ energy parsing and protocol inspection used by the orchestrator."""

import json


def _extract_energies(xyz_path: str, label: str = "") -> list[float]:
    """Extract energy values from the comment lines of an XYZ file.

    Parses each XYZ frame, reading the last whitespace-separated token
    from the comment line as the energy.

    Args:
        xyz_path: Path to the XYZ file.
        label: Optional label used in warning and error messages.

    Returns:
        List of energy values in Hartree.

    Raises:
        RuntimeError: If no energy values could be parsed from the file.

    """
    energies: list[float] = []
    try:
        with open(xyz_path) as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"  [WARN] {label}: file not found: {xyz_path}")
        return []
    except Exception as e:
        print(f"  [WARN] {label}: cannot read {xyz_path}: {e}")
        return []

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        tokens = line.split()
        if not tokens[0].isdigit():
            i += 1
            continue
        try:
            n_atoms = int(tokens[0])
        except (ValueError, IndexError):
            i += 1
            continue
        if i + 1 >= len(lines):
            break
        comment = lines[i + 1].strip()
        parts = comment.split()
        if len(parts) >= 3:
            try:
                energies.append(float(parts[-1]))
            except ValueError:
                pass
        i += n_atoms + 2

    if not energies:
        raise RuntimeError(f"{label}: no energies found in {xyz_path} ({len(lines)} lines)")
    return energies


def _concatenate_xyz(xyz_paths: list[str], output_path: str) -> None:
    """Concatenate multiple multi-frame XYZ files into one.

    Args:
        xyz_paths: Input XYZ files, in output order.
        output_path: Path of the concatenated XYZ file.

    """
    with open(output_path, 'w') as out:
        for path in xyz_paths:
            with open(path) as f:
                out.write(f.read())


def _protocol_ml_potential(protocol_path: str) -> tuple[str | None, str | None, str | None]:
    """Extract the ML potential engine, method and task from a protocol file.

    Only the first step with ``opt: true`` is considered: its
    ``calculator`` + ``functional`` pair is returned when the calculator
    is an engine recognised by rotobond.

    Args:
        protocol_path: Path to the protocol JSON file.

    Returns:
        Tuple of (engine, method, task); task is the step's ``task``
        (FAIRChem/UMA task or MACE head) or None. All None if no step
        contains a valid ML potential specification or the file cannot be
        read.

    """
    try:
        with open(protocol_path) as f:
            protocol = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None, None, None

    from rotobond.managers.config import get_dynamic_methods
    valid_engines = get_dynamic_methods().keys()

    for step in protocol.values():
        if not isinstance(step, dict):
            continue
        if not step.get("opt"):
            continue
        calculator = step.get("calculator")
        functional = step.get("functional")
        if calculator and functional and calculator.lower() in valid_engines:
            return calculator, functional, step.get("task")
        break  # only consider the first optimization step
    return None, None, None


def _warn_protocol_mismatch(
    proto_engine: str, proto_method: str,
    cli_engine: str, cli_method: str,
    proto_task: str | None = None, cli_task: str | None = None,
) -> None:
    """Print warnings when protocol calculator/functional/task differ from CLI args.

    Args:
        proto_engine: Calculator engine from the protocol.
        proto_method: Functional (method) from the protocol.
        cli_engine: ``--engine`` value from the command line.
        cli_method: ``--method`` value from the command line.
        proto_task: Task/head from the protocol.
        cli_task: ``--task`` value from the command line.

    """
    mismatches = []
    if proto_engine.lower() != cli_engine.lower():
        mismatches.append(f"  Protocol: calculator='{proto_engine}' vs CLI: --engine={cli_engine}")
    if proto_method.lower() != cli_method.lower():
        mismatches.append(f"  Protocol: functional='{proto_method}' vs CLI: --method={cli_method}")
    if (proto_task or None) != (cli_task or None):
        mismatches.append(f"  Protocol: task={proto_task!r} vs CLI: --task={cli_task!r}")
    if mismatches:
        print("[WARN] Protocol ML calculator/functional/task differ from CLI --engine/--method/--task:")
        for m in mismatches:
            print(m)
        print("  CLI arguments take precedence.")
