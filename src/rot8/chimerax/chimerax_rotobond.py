"""ChimeraX GUI for rotobond: rotational barrier search on one dihedral.

Run it inside ChimeraX (1.8 or later)::

    open "/path/to/chimerax_rotobond.py"      opens the window and adds the command
    rotobond                                  opens (or raises) the window

The calculation never runs inside the ChimeraX Python: the model is exported
to ``<run_dir>/input.xyz`` and rotobond is launched as a subprocess of an
external Python interpreter configured in the **Environment** tab, with the
model weights folder passed as ``ENAN_MODELS_DIR``.

The top half of this file holds pure helpers (no Qt, no ChimeraX) so they can
be unit-tested; the GUI is built lazily in :func:`make_window`.
"""
# ruff: noqa: ANN401  (ChimeraX/Qt objects are untyped)

from __future__ import annotations

import datetime
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

EV_TO_KCAL = 23.06054194532934
SETTINGS_PATH = Path.home() / ".chimerax_rotobond.json"
PATH_METHODS = ("scan", "neb", "gsm")
ENGINE_MODULES = ("tblite", "aimnet", "mace", "fairchem", "torch")
# Engines accepted by ``rotobond --engine`` and the Python package each one needs.
ENGINES: dict[str, str] = {"tblite": "tblite", "aimnet": "aimnet", "mace": "mace",
                           "uma": "fairchem", "fairchem": "fairchem"}
TBLITE_METHODS = ("GFN1-xTB", "GFN2-xTB", "IPEA1-xTB")

DEFAULT_PARAMS: dict[str, Any] = {
    "angle": 180.0,
    "images": 6,
    "path_method": "neb",
    "engine": "tblite",
    "method": "GFN2-xTB",
    "charge": 0,
    "mult": 1,
    "solvent": None,
    "cpu": 8,
    "fmax_ci": 0.15,
    "fmax_prerelax": 0.50,
    "extend": False,
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "python": "",
    "models_dir": str(Path.home() / ".ensemble_analyzer" / "models"),
    "extra_env": {},
    "work_root": str(Path.home() / "rotobond_runs"),
    "last_params": dict(DEFAULT_PARAMS),
}

PYTHON_CANDIDATES = (
    "/opt/homebrew/Caskroom/miniconda/base",
    "/opt/homebrew/Caskroom/miniforge/base",
    "~/miniconda3",
    "~/miniforge3",
    "~/mambaforge",
    "~/anaconda3",
    "/opt/miniconda3",
    "/opt/anaconda3",
)

PROBE_CODE = r"""
import importlib.util, json, os, sys
info = {"python": sys.version.split()[0], "executable": sys.executable,
        "models_dir": os.environ.get("ENAN_MODELS_DIR") or os.environ.get("ROT8_MODELS_DIR"),
        "modules": {}}
for name in MODULES:
    try:
        info["modules"][name] = importlib.util.find_spec(name) is not None
    except Exception:
        info["modules"][name] = False
try:
    from rotobond.managers.config import get_dynamic_methods
    info["methods"] = get_dynamic_methods()
except Exception as exc:
    info["methods_error"] = f"{type(exc).__name__}: {exc}"
print("ROTOBOND_PROBE " + json.dumps(info))
"""

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_JOB_RE = re.compile(r"\[JOB\s+(\d+)\]\s+CONVERGED\.\s+TS Energy:\s+([-+0-9.eE]+)\s+eV")
_FAIL_RE = re.compile(r"\[JOB\s+(\d+)\]\s+FAILED\.\s*Error:\s*(.*)")
_REACTANT_RE = re.compile(r"(?:Optimized:|Not converged:)\s+Reactant\b[^\n]*?\|\s*E\s*=\s*([-+0-9.eE]+)\s*eV")


# ============================================================================ geometry

def format_xyz(elements: Sequence[str], coords: Sequence[Sequence[float]], comment: str = "") -> str:
    """Format a single-frame XYZ file.

    Args:
        elements: Element symbol per atom.
        coords: Cartesian coordinates (Å) per atom, same order as ``elements``.
        comment: Text for the comment line (newlines are replaced by spaces).

    Returns:
        The XYZ text, ending with a newline.

    Raises:
        ValueError: If the two sequences have different lengths or are empty.

    """
    if len(elements) != len(coords):
        raise ValueError(f"{len(elements)} elements but {len(coords)} coordinates")
    if not elements:
        raise ValueError("no atoms to write")
    lines = [str(len(elements)), comment.replace("\n", " ")]
    for el, (x, y, z) in zip(elements, coords):
        lines.append(f"{el:<3s} {x:16.8f} {y:16.8f} {z:16.8f}")
    return "\n".join(lines) + "\n"


def write_xyz(path: str | Path, elements: Sequence[str], coords: Sequence[Sequence[float]],
              comment: str = "") -> Path:
    """Write a single-frame XYZ file (see :func:`format_xyz`).

    Args:
        path: Destination file.
        elements: Element symbol per atom.
        coords: Cartesian coordinates (Å) per atom.
        comment: Text for the comment line.

    Returns:
        The path written.

    """
    path = Path(path)
    path.write_text(format_xyz(elements, coords, comment), encoding="utf-8")
    return path


def atom_indices(all_atoms: Sequence[Any], chosen: Iterable[Any]) -> list[int]:
    """Map chosen atoms to their 0-based position in the full atom list.

    Args:
        all_atoms: Every atom of the model, in export order.
        chosen: The atoms to locate.

    Returns:
        The 0-based index of each chosen atom.

    Raises:
        ValueError: If an atom is not in ``all_atoms`` (ChimeraX collections
            return -1 instead of raising; that is caught too).

    """
    out = []
    for a in chosen:
        idx = int(all_atoms.index(a))
        if idx < 0:
            raise ValueError(f"atom {a} is not in the model")
        out.append(idx)
    return out


def dihedral_deg(p0: Sequence[float], p1: Sequence[float], p2: Sequence[float],
                 p3: Sequence[float]) -> float:
    """Return the dihedral angle p0-p1-p2-p3 in degrees, in (-180, 180].

    Args:
        p0: Coordinates of atom i.
        p1: Coordinates of atom j.
        p2: Coordinates of atom k.
        p3: Coordinates of atom l.

    Returns:
        The signed dihedral angle in degrees.

    Raises:
        ValueError: If three consecutive points are collinear.

    """
    def sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
        """Return a - b."""
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
        """Return the cross product a x b."""
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def dot(a: Sequence[float], b: Sequence[float]) -> float:
        """Return the dot product a . b."""
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    b0, b1, b2 = sub(p0, p1), sub(p2, p1), sub(p3, p2)
    nb1 = math.sqrt(dot(b1, b1))
    if nb1 < 1e-12:
        raise ValueError("coincident atoms j and k: dihedral undefined")
    u = tuple(c / nb1 for c in b1)
    v = tuple(b - dot(b0, u) * c for b, c in zip(b0, u))
    w = tuple(b - dot(b2, u) * c for b, c in zip(b2, u))
    if dot(v, v) < 1e-20 or dot(w, w) < 1e-20:
        raise ValueError("collinear atoms: dihedral undefined")
    angle = math.degrees(math.atan2(dot(cross(u, v), w), dot(v, w)))
    return 180.0 if angle == -180.0 else angle


# ============================================================================ validation

def adjacency(n_atoms: int, bonds: Iterable[tuple[int, int]]) -> list[set[int]]:
    """Build an adjacency list from index pairs.

    Args:
        n_atoms: Number of atoms.
        bonds: Bonded pairs of 0-based indices.

    Returns:
        For each atom, the set of bonded neighbours.

    """
    adj: list[set[int]] = [set() for _ in range(n_atoms)]
    for a, b in bonds:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def bond_in_ring(adj: Sequence[set[int]], a: int, b: int) -> bool:
    """Tell whether the bond a-b belongs to a ring.

    The bond is in a ring when ``b`` is still reachable from ``a`` once the
    bond itself is removed.

    Args:
        adj: Adjacency list (see :func:`adjacency`).
        a: First atom of the bond.
        b: Second atom of the bond.

    Returns:
        True if a-b is part of a cycle.

    """
    seen = {a}
    stack = [n for n in adj[a] if n != b]
    seen.update(stack)
    while stack:
        cur = stack.pop()
        if cur == b:
            return True
        for n in adj[cur]:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return False


def validate_dihedral(indices: Sequence[int], adj: Sequence[set[int]]) -> list[str]:
    """Check that four atoms define a rotatable dihedral i-j-k-l.

    Args:
        indices: The 0-based indices i, j, k, l.
        adj: Adjacency list of the whole model.

    Returns:
        Human-readable problems; empty when the dihedral is valid.

    """
    if len(indices) != 4:
        return [f"need 4 atoms, got {len(indices)}"]
    if len(set(indices)) != 4:
        return ["the four atoms must be distinct"]
    errors = []
    i, j, k, l_ = indices
    for (a, b), name in (((i, j), "i–j"), ((j, k), "j–k"), ((k, l_), "k–l")):
        if b not in adj[a]:
            errors.append(f"atoms {name} are not bonded")
    if not errors and bond_in_ring(adj, j, k):
        errors.append("the central bond j–k is in a ring: it cannot be rotated")
    return errors


# ============================================================================ command / environment

def build_command(python: str, xyz: str, indices: Sequence[int], params: Mapping[str, Any]) -> list[str]:
    """Build the argv that runs rotobond in the external interpreter.

    Args:
        python: Absolute path of the external Python executable.
        xyz: Input XYZ file (relative to the run directory or absolute).
        indices: 0-based dihedral indices i, j, k, l.
        params: Calculation parameters (keys of :data:`DEFAULT_PARAMS`).

    Returns:
        The argument list for :class:`subprocess.Popen`.

    """
    p = {**DEFAULT_PARAMS, **params}
    cmd = [python, "-c", "from rotobond.cli import main; main()", xyz,
           "-i", *(str(int(x)) for x in indices),
           "-a", f"{float(p['angle']):g}", "-im", str(int(p["images"])),
           "--path-method", str(p["path_method"]),
           "--engine", str(p["engine"]), "--method", str(p["method"]),
           "--charge", str(int(p["charge"])), "-m", str(int(p["mult"]))]
    if p.get("solvent"):
        cmd += ["--solvent", str(p["solvent"])]
    cmd += ["--cpu", str(int(p["cpu"])),
            "--fmax-ci", f"{float(p['fmax_ci']):g}", "--fmax-prerelax", f"{float(p['fmax_prerelax']):g}"]
    if p.get("extend"):
        cmd.append("--extend")
    return cmd


def parse_extra_env(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines; blank lines and ``#`` comments are skipped.

    Args:
        text: One assignment per line.

    Returns:
        The variables found.

    Raises:
        ValueError: On a line without ``=`` or with an empty key.

    """
    env: dict[str, str] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"line {n}: expected KEY=VALUE, got {raw!r}")
        env[key] = value.strip()
    return env


def format_extra_env(env: Mapping[str, str]) -> str:
    """Format variables as ``KEY=VALUE`` lines (inverse of :func:`parse_extra_env`).

    Args:
        env: The variables.

    Returns:
        One line per variable.

    """
    return "\n".join(f"{k}={v}" for k, v in env.items())


def build_env(base: Mapping[str, str], models_dir: str = "", extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build the subprocess environment.

    Args:
        base: Starting environment (usually ``os.environ``).
        models_dir: Model weights folder, exported as ``ENAN_MODELS_DIR``.
        extra: Additional variables; they override everything else.

    Returns:
        The new environment, with ``PYTHONUNBUFFERED=1``.

    """
    env = dict(base)
    # ChimeraX's own Python must not leak into the external interpreter.
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__"):
        env.pop(key, None)
    env["PYTHONUNBUFFERED"] = "1"
    if models_dir:
        env["ENAN_MODELS_DIR"] = str(Path(models_dir).expanduser())
    env.update(extra or {})
    return env


def probe_command(python: str) -> list[str]:
    """Return the argv of the environment probe.

    Args:
        python: External Python executable.

    Returns:
        The argument list; the probe prints one ``ROTOBOND_PROBE {json}`` line.

    """
    code = f"MODULES = {list(('rotobond', 'ase', 'enan_calculators') + ENGINE_MODULES)!r}\n" + PROBE_CODE
    return [python, "-c", code]


def parse_probe_output(stdout: str) -> dict[str, Any]:
    """Extract the probe JSON from the subprocess output.

    Args:
        stdout: Everything the probe printed (other noise is ignored).

    Returns:
        The decoded probe information.

    Raises:
        ValueError: If no probe line is found or its JSON is invalid.

    """
    for line in reversed(stdout.splitlines()):
        if line.startswith("ROTOBOND_PROBE "):
            try:
                data = json.loads(line[len("ROTOBOND_PROBE "):])
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid probe JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("probe JSON is not an object")
            return data
    raise ValueError("probe produced no result line")


def resolve_models_dir(models_dir: str = "", env: Mapping[str, str] | None = None) -> Path:
    """Return the weights folder rotobond will use.

    Same rule as ``enan_calculators.get_models_dir``: the configured folder,
    else ``$ENAN_MODELS_DIR``/``$ROT8_MODELS_DIR``, else
    ``~/.ensemble_analyzer/models``.

    Args:
        models_dir: Folder set in the GUI (may be empty).
        env: Environment to read (default ``os.environ``).

    Returns:
        The base models folder (``~`` expanded).

    """
    env = os.environ if env is None else env
    base = models_dir or env.get("ENAN_MODELS_DIR") or env.get("ROT8_MODELS_DIR")
    return Path(base).expanduser() if base else Path.home() / ".ensemble_analyzer" / "models"


def scan_engine_methods(engine: str, models_dir: str | Path) -> list[str]:
    """List the methods of one engine, reading the weights folder now.

    Mirrors ``rotobond.managers.config.get_dynamic_methods``: tblite has fixed
    methods; aimnet takes ``*.jpt`` (by stem) and ``*.pt``; mace ``*.model``
    and ``*.pt``; uma and fairchem share the ``*.pt`` of ``uma/`` and
    ``fairchem/``.

    Args:
        engine: Engine name (key of :data:`ENGINES`).
        models_dir: Base models folder (see :func:`resolve_models_dir`).

    Returns:
        Sorted method names; empty when no weights are found.

    """
    base = Path(models_dir)
    if engine == "tblite":
        return list(TBLITE_METHODS)
    if engine == "aimnet":
        d = base / "aimnet"
        names = {f.stem for f in d.glob("*.jpt")} | {f.name for f in d.glob("*.pt")}
    elif engine in ("uma", "fairchem"):
        names = {f.name for sub in ("uma", "fairchem") for f in (base / sub).glob("*.pt")}
    elif engine == "mace":
        d = base / "mace"
        names = {f.name for f in d.glob("*.model")} | {f.name for f in d.glob("*.pt")}
    else:
        names = set()
    return sorted(n for n in names if not n.startswith("."))


def scan_all_methods(models_dir: str | Path) -> dict[str, list[str]]:
    """Scan every engine of :data:`ENGINES` (see :func:`scan_engine_methods`).

    Args:
        models_dir: Base models folder.

    Returns:
        Engine -> methods, with an empty list for engines without weights.

    """
    return {engine: scan_engine_methods(engine, models_dir) for engine in ENGINES}


def probe_report(info: Mapping[str, Any]) -> str:
    """Summarise probe information as plain text.

    Args:
        info: Output of :func:`parse_probe_output`.

    Returns:
        A multi-line report.

    """
    lines = [f"Python {info.get('python', '?')}  ({info.get('executable', '?')})",
             f"ENAN_MODELS_DIR: {info.get('models_dir') or '(default ~/.ensemble_analyzer/models)'}", ""]
    for name, ok in (info.get("modules") or {}).items():
        lines.append(f"  {'OK     ' if ok else 'MISSING'}  {name}")
    lines.append("")
    if "methods_error" in info:
        lines.append(f"get_dynamic_methods() failed: {info['methods_error']}")
    for engine, names in (info.get("methods") or {}).items():
        lines.append(f"  {engine}: {', '.join(map(str, names))}")
    modules = info.get("modules") or {}
    if "tblite" in (info.get("methods") or {}) and modules.get("tblite") is False:
        lines.append("\nNote: rotobond lists tblite, but the tblite package is not installed.")
    return "\n".join(lines)


def detect_pythons(roots: Iterable[str] = PYTHON_CANDIDATES) -> list[str]:
    """List Python interpreters of common conda installations.

    Args:
        roots: Conda base folders to scan (``~`` is expanded); their
            ``envs/*`` are scanned too.

    Returns:
        Existing ``bin/python`` paths, without duplicates.

    """
    found: list[str] = []
    for root in roots:
        base = Path(root).expanduser()
        for prefix in [base, *sorted(base.glob("envs/*"))]:
            exe = prefix / "bin" / "python"
            if exe.is_file() and str(exe) not in found:
                found.append(str(exe))
    return found


# ============================================================================ results

def strip_ansi(text: str) -> str:
    """Remove ANSI colour escapes.

    Args:
        text: Raw log text.

    Returns:
        The text without escape sequences.

    """
    return _ANSI_RE.sub("", text)


def parse_job_results(text: str) -> dict[int, float]:
    """Find ``[JOB nnn] CONVERGED. TS Energy: X eV`` lines.

    Args:
        text: Log text (ANSI escapes allowed).

    Returns:
        TS energy in eV per job id (the last value wins).

    """
    return {int(m.group(1)): float(m.group(2)) for m in _JOB_RE.finditer(strip_ansi(text))}


def parse_job_failures(text: str) -> dict[int, str]:
    """Find ``[JOB nnn] FAILED. Error: ...`` lines.

    Args:
        text: Log text (ANSI escapes allowed).

    Returns:
        Error message per job id.

    """
    return {int(m.group(1)): m.group(2).strip() for m in _FAIL_RE.finditer(strip_ansi(text))}


def parse_reactant_energy(text: str) -> float | None:
    """Find the optimized reactant energy (``Optimized: Reactant ... | E = X eV``).

    Args:
        text: Log text of one conformer (ANSI escapes allowed).

    Returns:
        The last reactant energy in eV, or None if not logged.

    """
    matches = _REACTANT_RE.findall(strip_ansi(text))
    return float(matches[-1]) if matches else None


def collect_results(run_dir: str | Path) -> tuple[dict[int, float], dict[int, str], dict[int, float]]:
    """Parse every ``conf_*/rotobond_*.out`` of a run.

    Args:
        run_dir: The run directory.

    Returns:
        ``(ts_energies, failures, reactant_energies)`` keyed by job id
        (energies in eV).

    """
    energies: dict[int, float] = {}
    failures: dict[int, str] = {}
    reactants: dict[int, float] = {}
    for log in sorted(Path(run_dir).glob("conf_*/rotobond_*.out")):
        text = log.read_text(encoding="utf-8", errors="replace")
        energies.update(parse_job_results(text))
        failures.update(parse_job_failures(text))
        e_r = parse_reactant_energy(text)
        m = re.search(r"(\d+)$", log.parent.name)
        if e_r is not None and m:
            reactants[int(m.group(1))] = e_r
    return energies, failures, reactants


def run_summary(run_dir: str | Path) -> dict[str, Any]:
    """Summarise a single-conformer run (``conf_000``).

    Args:
        run_dir: The run directory.

    Returns:
        Dict with ``conf_dir``, ``ts_ev``, ``reactant_ev``, ``barrier_kcal``
        (E(TS) - E(reactant) in kcal/mol, None if either is missing),
        ``failure`` (error message or None) and ``path`` (optimized path
        file or None).

    """
    conf = Path(run_dir) / "conf_000"
    energies, failures, reactants = collect_results(run_dir)
    ts, er = energies.get(0), reactants.get(0)
    return {"conf_dir": conf, "ts_ev": ts, "reactant_ev": er,
            "barrier_kcal": (ts - er) * EV_TO_KCAL if ts is not None and er is not None else None,
            "failure": failures.get(0), "path": find_path_file(conf)}


# Optimized path written by rotobond in each conf_XXX/, by path method (first existing wins).
PATH_FILES: dict[str, tuple[str, ...]] = {
    "gsm": ("opt_converged_000.xyz",),           # pyGSM, Molden format
    "neb": ("converged_MEP.xyz", "non_converged_MEP.xyz"),
    "scan": ("initial_path.xyz",),
}


def find_path_file(conf_dir: str | Path, path_method: str | None = None) -> Path | None:
    """Locate the optimized path of one conformer.

    Args:
        conf_dir: The ``conf_XXX`` folder.
        path_method: ``scan``, ``neb`` or ``gsm``; when None it is inferred
            from the files present (gsm, then neb, then scan: a NEB run also
            writes the scan's ``initial_path.xyz``).

    Returns:
        The path file, or None if none exists.

    """
    methods = [path_method] if path_method else ["gsm", "neb", "scan"]
    for method in methods:
        for name in PATH_FILES.get(method, ()):
            candidate = Path(conf_dir) / name
            if candidate.is_file():
                return candidate
    return None


def molden_to_xyz(text: str) -> str:
    """Convert a pyGSM Molden string file to multi-frame XYZ.

    Args:
        text: Content of ``opt_converged_XXX.xyz`` (``[Molden Format]``).

    Returns:
        Multi-frame XYZ; each comment line holds the node number and, when
        available, its energy relative to the first node.

    Raises:
        ValueError: If no geometry is found.

    """
    lines = text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip().lower().startswith("[geometries]")) + 1
    except StopIteration:
        start = 0
    frames: list[list[str]] = []
    i = start
    while i < len(lines) and not lines[i].lstrip().startswith("["):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        frames.append(lines[i + 2:i + 2 + n])
        i += 2 + n
    if not frames:
        raise ValueError("no geometries in the Molden file")
    energies: list[str] = []
    for k, ln in enumerate(lines):
        if ln.strip().lower() == "energy" and k > 0 and any(x.strip().upper() == "[GEOCONV]" for x in lines[:k]):
            for val in lines[k + 1:k + 1 + len(frames)]:
                energies.append(val.strip())
            break
    out = []
    for n, atoms in enumerate(frames):
        comment = f"node {n}" + (f" E_rel={energies[n]}" if n < len(energies) else "")
        out += [str(len(atoms)), comment, *atoms]
    return "\n".join(out) + "\n"


def openable_path_file(path: str | Path) -> Path:
    """Return an XYZ that ChimeraX can open for a path file.

    pyGSM files are converted once to ``gsm_path.xyz`` next to the original;
    other files are returned unchanged.

    Args:
        path: File returned by :func:`find_path_file`.

    Returns:
        The file to open.

    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.lstrip().startswith("[Molden"):
        return path
    target = path.with_name("gsm_path.xyz")
    if not target.is_file() or target.stat().st_mtime < path.stat().st_mtime:
        target.write_text(molden_to_xyz(text), encoding="utf-8")
    return target


def molden_energies(text: str) -> list[float]:
    """Return the ``[GEOCONV] energy`` block of a pyGSM Molden file.

    Args:
        text: Content of ``opt_converged_XXX.xyz``.

    Returns:
        pyGSM node energies (kcal/mol, relative to the first node); empty if absent.

    """
    lines = [ln.strip() for ln in text.splitlines()]
    try:
        start = lines.index("[GEOCONV]")
        k = lines.index("energy", start) + 1
    except ValueError:
        return []
    values = []
    for ln in lines[k:]:
        try:
            values.append(float(ln))
        except ValueError:
            break
    return values


def path_profile(path_file: str | Path) -> list[float] | None:
    """Energy profile of an optimized path, in kcal/mol relative to its first image.

    Scan and NEB paths use the ``name.energies`` sidecar written by rotobond
    (eV per image); pyGSM files carry their own relative energies.

    Args:
        path_file: File returned by :func:`find_path_file`.

    Returns:
        One value per image, or None when no energies are available.

    """
    path = Path(path_file)
    sidecar = path.with_suffix(".energies")
    if sidecar.is_file():
        try:
            values = [float(ln) for ln in sidecar.read_text().splitlines()
                      if ln.strip() and not ln.lstrip().startswith("#")]
        except ValueError:
            values = []
        if values:
            return [(v - values[0]) * EV_TO_KCAL for v in values]
    if path.is_file():
        text = path.read_text(encoding="utf-8", errors="replace")
        if text.lstrip().startswith("[Molden"):
            values = molden_energies(text)
            if values:
                return [v - values[0] for v in values]
    return None


def run_dir_name(now: datetime.datetime | None = None) -> str:
    """Return a timestamped run folder name.

    Args:
        now: Timestamp to use (default: current time).

    Returns:
        ``rotobond_YYYYmmdd_HHMMSS``.

    """
    return (now or datetime.datetime.now()).strftime("rotobond_%Y%m%d_%H%M%S")


# ============================================================================ settings

def load_settings(path: str | Path = SETTINGS_PATH) -> dict[str, Any]:
    """Load the saved settings, filling missing keys with defaults.

    Args:
        path: Settings JSON file.

    Returns:
        The settings; defaults if the file is missing or unreadable.

    """
    settings = json.loads(json.dumps(DEFAULT_SETTINGS))
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return settings
    if isinstance(data, dict):
        params = data.pop("last_params", None)
        settings.update({k: v for k, v in data.items() if k in settings})
        if isinstance(params, dict):
            settings["last_params"].update({k: v for k, v in params.items() if k in DEFAULT_PARAMS})
    return settings


def save_settings(settings: Mapping[str, Any], path: str | Path = SETTINGS_PATH) -> None:
    """Save the settings as JSON.

    Args:
        settings: The settings to store.
        path: Settings JSON file.

    """
    Path(path).write_text(json.dumps(settings, indent=2), encoding="utf-8")


# ============================================================================ GUI

HELP_HTML = """
<h2>rotobond in ChimeraX</h2>
<p>Searches the rotational barrier of one dihedral <b>i–j–k–l</b> of the chosen model.</p>
<ul>
<li><b>j–k</b> is the rotation axis: the part of the molecule on the <b>l</b> side is rotated
by <i>angle</i> degrees around the j–k bond, the <b>i</b> side stays put.</li>
<li>i–j, j–k and k–l must be bonded; j–k must not be in a ring.</li>
<li><b>Pick 4 atoms in order</b>: then Ctrl+click (⌘/Ctrl) the atoms i, j, k, l one after the other.
<b>Use current selection</b> takes exactly four selected atoms, but in <i>model</i> order
(ChimeraX does not keep the selection order): check the slots, or prefer picking.</li>
<li>The whole model is exported to <code>input.xyz</code> (current coordinates);
indices are 0-based in model atom order.</li>
<li>rotobond runs in the external Python of the <b>Environment</b> tab, never inside ChimeraX.
The weights folder is passed as <code>ENAN_MODELS_DIR</code>.</li>
<li>Path methods: <b>scan</b> (rigid scan only), <b>neb</b> (scan + DyNEB), <b>gsm</b> (pyGSM SE-GSM).</li>
<li>Always a single conformer: the current coordinates of the model. Results: barrier
ΔE‡ = E(guess) − E(optimized reactant) in kcal/mol, read from <code>conf_000/rotobond_0.out</code>;
reactant, guess, product and optimized path of <code>conf_000/</code> can be opened.
The <b>guess</b> is the highest point of the path (rotobond's <code>ts_opt.xyz</code>): a starting
structure for a real TS optimization, not a verified transition state.</li>
</ul>
"""


def make_window(session: Any) -> Any:
    """Build the rotobond window (imports Qt and ChimeraX lazily).

    Args:
        session: The ChimeraX session.

    Returns:
        The window widget.

    """
    import queue
    import signal
    import subprocess
    import threading
    import time
    from concurrent.futures import Future, ThreadPoolExecutor

    from chimerax.atomic import AtomicStructure, selected_atoms
    from chimerax.core.commands import run as cx_run
    from chimerax.core.models import ADD_MODELS, REMOVE_MODELS
    from chimerax.core.triggerset import DEREGISTER
    from Qt.QtCore import Qt, QTimer, QUrl
    from Qt.QtGui import QDesktopServices, QFont
    from Qt.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                              QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                              QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                              QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

    mono = QFont("Menlo")
    mono.setStyleHint(QFont.StyleHint.Monospace)

    def form(box: QWidget | None = None) -> QFormLayout:
        """Return a form whose input fields stretch to the available width."""
        f = QFormLayout(box) if box is not None else QFormLayout()
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return f

    def wide(w: QWidget) -> QWidget:
        """Let ``w`` expand horizontally with a comfortable minimum height."""
        w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        w.setMinimumHeight(28)
        return w

    def spin(lo: int, hi: int) -> QSpinBox:
        """Return an integer spin box."""
        w = QSpinBox()
        w.setRange(lo, hi)
        wide(w)
        return w

    def dspin(lo: float, hi: float, dec: int, step: float) -> QDoubleSpinBox:
        """Return a float spin box."""
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(dec)
        w.setSingleStep(step)
        wide(w)
        return w

    class RotobondWindow(QWidget):
        """Main window: Setup, Environment, Log, Results and Help tabs."""

        def __init__(self) -> None:
            """Build the tabs and restore the saved settings."""
            super().__init__()
            self.settings = load_settings()
            self.methods: list[str] = []
            self.picked: list[Any] = []
            self._pick_handler: Any = None
            self._models: list[Any] = []
            self._pool = ThreadPoolExecutor(max_workers=2)
            self.proc: subprocess.Popen[str] | None = None
            self._lines: queue.Queue[str] = queue.Queue()
            self._reader: threading.Thread | None = None
            self._tails: dict[Path, int] = {}
            self._last_tail: Path | None = None
            self._t0 = 0.0
            self._cancelled = False
            self.run_dir: Path | None = None
            self.result_dir: Path | None = None

            self.tabs = QTabWidget()
            setup = QScrollArea()
            setup.setWidgetResizable(True)
            setup.setWidget(self._build_setup())
            self.tabs.addTab(setup, "Setup")
            self.tabs.addTab(self._build_env(), "Environment")
            self.tabs.addTab(self._build_log(), "Log")
            results = QScrollArea()
            results.setWidgetResizable(True)
            results.setWidget(self._build_results())
            self.tabs.addTab(results, "Results")
            help_view = QTextBrowser()
            help_view.setHtml(HELP_HTML)
            self.tabs.addTab(help_view, "Help")
            lay = QVBoxLayout(self)
            lay.setContentsMargins(4, 4, 4, 4)
            lay.addWidget(self.tabs)

            self._timer = QTimer(self)
            self._timer.setInterval(500)
            self._timer.timeout.connect(self._poll_process)

            self._model_handlers = [session.triggers.add_handler(t, self._models_changed)
                                    for t in (ADD_MODELS, REMOVE_MODELS)]
            self._apply_params(self.settings["last_params"])
            self.refresh_models(default=True)
            self._validate()
            if self.settings.get("python"):
                self.test_environment(quiet=True)

        # ------------------------------------------------------------------ builders
        def _build_setup(self) -> QWidget:
            """Build the Setup tab."""
            w = QWidget()
            lay = QVBoxLayout(w)

            box = QGroupBox("Model and dihedral i–j–k–l")
            g = QGridLayout(box)
            self.model_combo = wide(QComboBox())
            self.model_combo.currentIndexChanged.connect(lambda _i: self._validate())
            g.addWidget(QLabel("Model"), 0, 0)
            g.addWidget(self.model_combo, 0, 1, 1, 3)
            self.slot_labels = []
            for n, name in enumerate("ijkl"):
                lab = QLabel("—")
                lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                g.addWidget(QLabel(f"Atom {name}"), n + 1, 0)
                g.addWidget(lab, n + 1, 1, 1, 3)
                self.slot_labels.append(lab)
            self.pick_btn = QPushButton("Pick 4 atoms in order")
            self.pick_btn.clicked.connect(self.start_picking)
            sel_btn = QPushButton("Use current selection")
            sel_btn.clicked.connect(self.use_selection)
            clear_btn = QPushButton("Clear")
            clear_btn.clicked.connect(self.clear_atoms)
            g.addWidget(self.pick_btn, 5, 1)
            g.addWidget(sel_btn, 5, 2)
            g.addWidget(clear_btn, 5, 3)
            self.dihedral_label = QLabel("Current dihedral: —")
            g.addWidget(self.dihedral_label, 6, 0, 1, 4)
            axis = QLabel("<b>The central bond j–k is the rotation axis.</b>")
            g.addWidget(axis, 7, 0, 1, 4)
            lay.addWidget(box)

            box = QGroupBox("Parameters")
            f = form(box)
            self.p_angle = dspin(-360, 360, 1, 10)
            self.p_images = spin(1, 200)
            self.p_path = QComboBox()
            self.p_path.addItems(PATH_METHODS)
            self.p_engine = QComboBox()
            for engine in ENGINES:
                self.p_engine.addItem(engine, engine)
            self.p_engine.currentIndexChanged.connect(lambda _i: self._engine_changed())
            self.p_method = QComboBox()
            self.p_method.setEditable(True)
            self.p_method.currentTextChanged.connect(lambda _t: self._validate())
            rescan = QPushButton("↻")
            rescan.setToolTip("Rescan the models folder")
            rescan.setFixedWidth(32)
            rescan.clicked.connect(self._engine_changed)
            method_row = QHBoxLayout()
            method_row.addWidget(self.p_method, 1)
            method_row.addWidget(rescan)
            self.method_info = QLabel("")
            self.method_info.setWordWrap(True)
            self.p_charge = spin(-50, 50)
            self.p_mult = spin(1, 20)
            self.p_solvent = QLineEdit()
            self.p_solvent.setPlaceholderText("none")
            self.p_cpu = spin(1, 1024)
            self.p_fmax_ci = dspin(0.001, 10, 3, 0.01)
            self.p_fmax_pre = dspin(0.001, 10, 3, 0.05)
            for w_ in (self.p_path, self.p_engine, self.p_method, self.p_solvent):
                wide(w_)
            self.p_extend = QCheckBox("add one image between each pair (--extend)")
            for label, widget in (("angle (deg)", self.p_angle), ("images", self.p_images),
                                  ("path-method", self.p_path), ("engine", self.p_engine),
                                  ("method", method_row), ("", self.method_info),
                                  ("charge", self.p_charge),
                                  ("mult", self.p_mult), ("solvent", self.p_solvent),
                                  ("cpu", self.p_cpu),
                                  ("fmax-ci (eV/Å)", self.p_fmax_ci),
                                  ("fmax-prerelax (eV/Å)", self.p_fmax_pre), ("", self.p_extend)):
                f.addRow(label, widget)
            lay.addWidget(box)

            box = QGroupBox("Output")
            f = form(box)
            root_row = QHBoxLayout()
            self.work_root = wide(QLineEdit(self.settings["work_root"]))
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda: self._browse_dir(self.work_root))
            root_row.addWidget(self.work_root)
            root_row.addWidget(browse)
            f.addRow("work root", root_row)
            self.run_name = wide(QLineEdit(run_dir_name()))
            f.addRow("run name", self.run_name)
            lay.addWidget(box)

            self.msg = QLabel("")
            self.msg.setWordWrap(True)
            lay.addWidget(self.msg)
            row = QHBoxLayout()
            self.run_btn = QPushButton("Run")
            self.run_btn.clicked.connect(self.start_run)
            self.cancel_btn = QPushButton("Cancel")
            self.cancel_btn.setEnabled(False)
            self.cancel_btn.clicked.connect(self.cancel_run)
            row.addStretch(1)
            row.addWidget(self.run_btn)
            row.addWidget(self.cancel_btn)
            lay.addLayout(row)
            lay.addStretch(1)
            self.p_cpu.valueChanged.connect(lambda _v: self._validate())
            return w

        def _build_env(self) -> QWidget:
            """Build the Environment tab."""
            w = QWidget()
            lay = QVBoxLayout(w)
            f = form()
            row = QHBoxLayout()
            self.python_edit = wide(QLineEdit(self.settings["python"]))
            self.python_edit.setPlaceholderText("/opt/homebrew/Caskroom/miniconda/base/bin/python")
            self.python_edit.editingFinished.connect(self._validate)
            b1 = QPushButton("Browse…")
            b1.clicked.connect(self._browse_python)
            b2 = QPushButton("Detect")
            b2.clicked.connect(self._detect_python)
            row.addWidget(self.python_edit)
            row.addWidget(b1)
            row.addWidget(b2)
            f.addRow("Python interpreter", row)
            row = QHBoxLayout()
            self.models_edit = wide(QLineEdit(self.settings["models_dir"]))
            self.models_edit.editingFinished.connect(self._engine_changed)
            b3 = QPushButton("Browse…")
            b3.clicked.connect(lambda: self._browse_dir(self.models_edit))
            row.addWidget(self.models_edit)
            row.addWidget(b3)
            f.addRow("Models directory", row)
            self.extra_edit = QPlainTextEdit(format_extra_env(self.settings.get("extra_env") or {}))
            self.extra_edit.setPlaceholderText("KEY=VALUE, one per line")
            self.extra_edit.setMinimumHeight(120)
            f.addRow("Extra environment", self.extra_edit)
            lay.addLayout(f)
            row = QHBoxLayout()
            self.test_btn = QPushButton("Test environment")
            self.test_btn.clicked.connect(lambda: self.test_environment(quiet=False))
            save_btn = QPushButton("Save settings")
            save_btn.clicked.connect(self.save)
            row.addWidget(self.test_btn)
            row.addWidget(save_btn)
            row.addStretch(1)
            lay.addLayout(row)
            self.env_report = QPlainTextEdit()
            self.env_report.setReadOnly(True)
            self.env_report.setFont(mono)
            lay.addWidget(self.env_report, 1)
            return w

        def _build_log(self) -> QWidget:
            """Build the Log tab."""
            w = QWidget()
            lay = QVBoxLayout(w)
            row = QHBoxLayout()
            self.status_label = QLabel("Status: idle")
            self.elapsed_label = QLabel("")
            self.exit_label = QLabel("")
            open_btn = QPushButton("Open run folder")
            open_btn.clicked.connect(self._open_run_folder)
            for x in (self.status_label, self.elapsed_label, self.exit_label):
                row.addWidget(x)
            row.addStretch(1)
            row.addWidget(open_btn)
            lay.addLayout(row)
            self.log_view = QPlainTextEdit()
            self.log_view.setReadOnly(True)
            self.log_view.setFont(mono)
            self.log_view.setMaximumBlockCount(50000)
            lay.addWidget(self.log_view, 1)
            return w

        def _build_results(self) -> QWidget:
            """Build the Results tab (single conformer)."""
            w = QWidget()
            lay = QVBoxLayout(w)
            box = QGroupBox("Rotational barrier")
            f = form(box)
            self.res_barrier = QLabel("—")
            big = QFont()
            big.setPointSize(big.pointSize() + 8)
            big.setBold(True)
            self.res_barrier.setFont(big)
            self.res_status = QLabel("No results yet.")
            self.res_status.setWordWrap(True)
            self.res_path = QLabel("—")
            self.res_dir = QLabel("—")
            self.res_dir.setWordWrap(True)
            self.res_dir.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            f.addRow("ΔE‡ = guess − reactant", self.res_barrier)
            f.addRow("Status", self.res_status)
            f.addRow("Optimized path", self.res_path)
            f.addRow("Run folder", self.res_dir)
            note = QLabel("Electronic energies of the optimized reactant and of the guess (highest point of the path, not a verified TS); no ZPE/thermal corrections.")
            note.setWordWrap(True)
            f.addRow("", note)
            lay.addWidget(box)
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self.fig = Figure(figsize=(5, 3), layout="constrained")
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.canvas.setMinimumHeight(280)
            self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            lay.addWidget(self.canvas, 1)
            g = QGridLayout()
            buttons = (("Open reactant (reactant_opt.xyz)", lambda: self._open_conf("reactant_opt.xyz")),
                       ("Open guess (ts_opt.xyz)", lambda: self._open_conf("ts_opt.xyz")),
                       ("Open product (product_opt.xyz)", lambda: self._open_conf("product_opt.xyz")),
                       ("Open optimized path", self._open_path),
                       ("Refresh", self.load_results),
                       ("Load run folder…", self._choose_results))
            for n, (text, fn) in enumerate(buttons):
                b = QPushButton(text)
                b.clicked.connect(fn)
                g.addWidget(b, n // 2, n % 2)
            lay.addLayout(g)
            self._draw_profile(None, "")
            return w

        def _draw_profile(self, profile: list[float] | None, name: str) -> None:
            """Plot the path energy profile, marking the guess (highest inner image)."""
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            pal = self.palette()
            fg = pal.color(pal.ColorRole.WindowText).name()
            bg = pal.color(pal.ColorRole.Window).name()
            self.fig.set_facecolor(bg)
            ax.set_facecolor(bg)
            for spine in ax.spines.values():
                spine.set_color(fg)
            ax.tick_params(colors=fg, labelsize=8)
            if not profile:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "No path energies available\n(run made with an older rotobond?)",
                        ha="center", va="center", color=fg, transform=ax.transAxes)
                self.canvas.draw_idle()
                return
            x = list(range(len(profile)))
            ax.plot(x, profile, "-o", color="#4c78a8", ms=4, lw=1.6)
            inner = range(1, len(profile) - 1) if len(profile) > 2 else range(len(profile))
            g = max(inner, key=lambda i: profile[i])
            ax.plot([g], [profile[g]], "o", ms=9, mfc="none", mec="#e45756", mew=2)
            ax.annotate(f"Guess  {profile[g]:.2f}", (g, profile[g]), textcoords="offset points",
                        xytext=(0, 8), ha="center", color="#e45756", fontsize=9)
            ax.axhline(0, color=fg, lw=0.6, alpha=0.4)
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel(f"image ({name})", color=fg, fontsize=9)
            ax.set_ylabel("ΔE vs first image (kcal/mol)", color=fg, fontsize=9)
            ax.margins(y=0.18)
            self.canvas.draw_idle()

        # ------------------------------------------------------------------ settings
        def _params(self) -> dict[str, Any]:
            """Return the parameters from the widgets."""
            return {"angle": self.p_angle.value(), "images": self.p_images.value(),
                    "path_method": self.p_path.currentText(), "engine": self._engine(),
                    "method": self.p_method.currentText().strip(), "charge": self.p_charge.value(),
                    "mult": self.p_mult.value(), "solvent": self.p_solvent.text().strip() or None,
                    "cpu": self.p_cpu.value(),
                    "fmax_ci": self.p_fmax_ci.value(), "fmax_prerelax": self.p_fmax_pre.value(),
                    "extend": self.p_extend.isChecked()}

        def _apply_params(self, p: Mapping[str, Any]) -> None:
            """Fill the widgets from saved parameters."""
            p = {**DEFAULT_PARAMS, **p}
            self.p_angle.setValue(float(p["angle"]))
            self.p_images.setValue(int(p["images"]))
            self.p_path.setCurrentText(str(p["path_method"]))
            i = self.p_engine.findData(str(p["engine"]))
            self.p_engine.blockSignals(True)
            self.p_engine.setCurrentIndex(max(i, 0))
            self.p_engine.blockSignals(False)
            self._engine_changed(keep=str(p["method"]))
            self.p_charge.setValue(int(p["charge"]))
            self.p_mult.setValue(int(p["mult"]))
            self.p_solvent.setText(p["solvent"] or "")
            self.p_cpu.setValue(int(p["cpu"]))
            self.p_fmax_ci.setValue(float(p["fmax_ci"]))
            self.p_fmax_pre.setValue(float(p["fmax_prerelax"]))
            self.p_extend.setChecked(bool(p["extend"]))

        def _extra_env(self) -> dict[str, str]:
            """Return the extra variables, raising ValueError on bad lines."""
            return parse_extra_env(self.extra_edit.toPlainText())

        def save(self) -> None:
            """Store the current settings in the JSON file."""
            try:
                extra = self._extra_env()
            except ValueError as exc:
                QMessageBox.warning(self, "rotobond", f"Extra environment: {exc}")
                return
            params = self._params()
            if not params["method"]:  # weights folder unreadable now: keep the last good method
                params["method"] = self.settings.get("last_params", {}).get("method", "")
            self.settings.update({"python": self.python_edit.text().strip(),
                                  "models_dir": self.models_edit.text().strip(),
                                  "extra_env": extra, "work_root": self.work_root.text().strip(),
                                  "last_params": params})
            try:
                save_settings(self.settings)
            except OSError as exc:
                session.logger.warning(f"rotobond: cannot save settings: {exc}")

        # ------------------------------------------------------------------ models / atoms
        def _models_changed(self, _name: str, _data: Any) -> None:
            """Refresh the model list when models are opened or closed."""
            self.refresh_models()
            self._validate()

        def refresh_models(self, default: bool = False) -> None:
            """Fill the model combo with the open atomic structures."""
            current = self._current_model()
            self._models = [m for m in session.models.list(type=AtomicStructure) if not m.deleted]
            self.model_combo.blockSignals(True)
            self.model_combo.clear()
            for m in self._models:
                self.model_combo.addItem(f"#{m.id_string} {m.name}  ({m.num_atoms} atoms)")
            target = current
            if default or target not in self._models:
                sel = selected_atoms(session)
                target = sel[0].structure if len(sel) else (self._models[-1] if self._models else None)
            if target in self._models:
                self.model_combo.setCurrentIndex(self._models.index(target))
            self.model_combo.blockSignals(False)

        def _current_model(self) -> Any:
            """Return the model chosen in the combo, or None."""
            i = self.model_combo.currentIndex() if hasattr(self, "model_combo") else -1
            return self._models[i] if 0 <= i < len(self._models) else None

        def _select_model(self, model: Any) -> None:
            """Show ``model`` in the combo."""
            if model not in self._models:
                self.refresh_models()
            if model in self._models:
                self.model_combo.setCurrentIndex(self._models.index(model))

        def start_picking(self) -> None:
            """Clear the selection and record the next four picked atoms in order."""
            self.stop_picking()
            self.picked = []
            cx_run(session, "select clear", log=False)
            self._pick_handler = session.triggers.add_handler("selection changed", self._on_selection)
            self.pick_btn.setText("Picking… Ctrl+click atoms i, j, k, l")
            self._validate()

        def stop_picking(self) -> None:
            """Remove the selection handler if picking is active."""
            if self._pick_handler is not None:
                session.triggers.remove_handler(self._pick_handler)
                self._pick_handler = None
            self.pick_btn.setText("Pick 4 atoms in order")

        def _on_selection(self, _name: str, _data: Any) -> Any:
            """Append newly selected atoms; deregister after the fourth."""
            for atom in selected_atoms(session):
                if atom in self.picked or len(self.picked) >= 4:
                    continue
                if self.picked and atom.structure is not self.picked[0].structure:
                    session.logger.warning("rotobond: all four atoms must belong to the same model")
                    continue
                self.picked.append(atom)
                if len(self.picked) == 1:
                    self._select_model(atom.structure)
            self._validate()
            if len(self.picked) >= 4:
                self._pick_handler = None
                self.pick_btn.setText("Pick 4 atoms in order")
                return DEREGISTER
            return None

        def use_selection(self) -> None:
            """Take exactly four selected atoms (in selection order)."""
            self.stop_picking()
            sel = list(selected_atoms(session))
            if len(sel) != 4:
                QMessageBox.warning(self, "rotobond", f"Select exactly 4 atoms (currently {len(sel)}).")
                return
            self.picked = sel
            self._select_model(sel[0].structure)
            self._validate()

        def clear_atoms(self) -> None:
            """Empty the four slots."""
            self.stop_picking()
            self.picked = []
            self._validate()

        def _validate(self) -> bool:
            """Update the atom slots, dihedral, message and Run button."""
            self.picked = [a for a in self.picked if not a.deleted]
            for n, lab in enumerate(self.slot_labels):
                if n < len(self.picked):
                    a = self.picked[n]
                    lab.setText(f"{a.string(style='command', omit_structure=False)}   ({a.element.name}, {a})")
                else:
                    lab.setText("—")
            errors: list[str] = []
            model = self._current_model()
            if model is None:
                errors.append("open an atomic model")
            if len(self.picked) == 4:
                try:
                    self.dihedral_label.setText(
                        f"Current dihedral: {dihedral_deg(*[a.coord for a in self.picked]):.2f}°")
                except ValueError as exc:
                    self.dihedral_label.setText(f"Current dihedral: {exc}")
                structures = {a.structure for a in self.picked}
                if len(structures) > 1:
                    errors.append("the four atoms belong to different models")
                elif model is not None and model not in structures:
                    errors.append("the atoms do not belong to the selected model")
                else:
                    s = self.picked[0].structure
                    a1, a2 = s.bonds.atoms
                    adj = adjacency(s.num_atoms, zip(s.atoms.indices(a1).tolist(),
                                                     s.atoms.indices(a2).tolist()))
                    errors += validate_dihedral(atom_indices(s.atoms, self.picked), adj)
            else:
                self.dihedral_label.setText("Current dihedral: —")
                errors.append(f"pick 4 atoms ({len(self.picked)}/4)")
            py = self.python_edit.text().strip() if hasattr(self, "python_edit") else ""
            if not py:
                errors.append("set the Python interpreter in the Environment tab")
            elif not Path(py).expanduser().is_file():
                errors.append(f"Python interpreter not found: {py}")
            method = self.p_method.currentText().strip()
            if not method:
                errors.append(f"no weights for {self._engine()} in {self._models_base() / self._engine()}"
                              if not self.methods else "choose a method")
            elif method not in self.methods:
                errors.append(f"method '{method}' not found for {self._engine()} in the models folder")
            running = self.proc is not None
            if running:
                errors.append("a calculation is running")
            self.msg.setText("Ready." if not errors else "⚠ " + "; ".join(errors))
            self.msg.setStyleSheet("" if not errors else "color: #b35900;")
            self.run_btn.setEnabled(not errors)
            return not errors

        # ------------------------------------------------------------------ environment
        def _browse_python(self) -> None:
            """Choose the external Python executable."""
            path, _ = QFileDialog.getOpenFileName(self, "Python interpreter", self.python_edit.text())
            if path:
                self.python_edit.setText(path)
                self._validate()

        def _detect_python(self) -> None:
            """Offer the interpreters of common conda installations."""
            found = detect_pythons()
            if not found:
                QMessageBox.information(self, "rotobond", "No conda Python found; use Browse….")
                return
            item, ok = QInputDialog.getItem(self, "Detect", "Python interpreter:", found, 0, False)
            if ok and item:
                self.python_edit.setText(item)
                self._validate()
                self.test_environment(quiet=False)

        def _browse_dir(self, edit: QLineEdit) -> None:
            """Choose a folder for ``edit``."""
            path = QFileDialog.getExistingDirectory(self, "Choose folder", edit.text())
            if path:
                edit.setText(path)

        def _sub_env(self) -> dict[str, str]:
            """Return the subprocess environment."""
            return build_env(os.environ, self.models_edit.text().strip(), self._extra_env())

        def _later(self, future: Future[Any], done: Any) -> None:
            """Call ``done(future)`` in the GUI thread once the future finishes."""
            def check() -> None:
                """Poll the future."""
                if future.done():
                    done(future)
                else:
                    QTimer.singleShot(200, check)
            QTimer.singleShot(200, check)

        def test_environment(self, quiet: bool = False) -> None:
            """Probe the external interpreter in a background thread."""
            py = str(Path(self.python_edit.text().strip()).expanduser())
            if not Path(py).is_file():
                if not quiet:
                    self.env_report.setPlainText(f"Python interpreter not found: {py}")
                return
            try:
                env = self._sub_env()
            except ValueError as exc:
                self.env_report.setPlainText(f"Extra environment: {exc}")
                return
            self.test_btn.setEnabled(False)
            self.env_report.setPlainText(f"Probing {py} …")

            def probe() -> subprocess.CompletedProcess[str]:
                """Run the probe subprocess."""
                return subprocess.run(probe_command(py), capture_output=True, text=True, env=env, timeout=300)

            def done(fut: Future[subprocess.CompletedProcess[str]]) -> None:
                """Show the probe result and refresh engines."""
                self.test_btn.setEnabled(True)
                try:
                    proc = fut.result()
                    info = parse_probe_output(proc.stdout)
                except Exception as exc:
                    err = getattr(locals().get("proc"), "stderr", "") or ""
                    self.env_report.setPlainText(f"Probe failed: {exc}\n\n{err[-4000:]}")
                    return
                self.env_report.setPlainText(probe_report(info))
                modules = info.get("modules") or {}
                for n, engine in enumerate(ENGINES):
                    ok = modules.get(ENGINES[engine])
                    self.p_engine.setItemText(n, engine if ok is not False else f"{engine}  (package missing)")
                self._validate()

            self._later(self._pool.submit(probe), done)

        def _engine(self) -> str:
            """Return the selected engine name."""
            return str(self.p_engine.currentData() or "")

        def _models_base(self) -> Path:
            """Return the base models folder from the Environment tab."""
            return resolve_models_dir(self.models_edit.text().strip())

        def _engine_changed(self, keep: str | None = None) -> None:
            """Rescan the weights folder of the selected engine and fill the methods."""
            engine = self._engine()
            previous = keep if isinstance(keep, str) else self.p_method.currentText().strip()
            base = self._models_base()
            self.methods = scan_engine_methods(engine, base)
            self.p_method.blockSignals(True)
            self.p_method.clear()
            self.p_method.addItems(self.methods)
            if previous in self.methods:
                self.p_method.setCurrentText(previous)
            self.p_method.blockSignals(False)
            if engine == "tblite":
                self.method_info.setText("built-in xTB methods (no weights needed)")
            elif self.methods:
                self.method_info.setText(f"{len(self.methods)} weight file(s) in {base / engine}")
            else:
                self.method_info.setText(f"<span style='color:#b35900'>no weights in {base / engine}</span>")
            if hasattr(self, "msg"):
                self._validate()

        # ------------------------------------------------------------------ run
        def start_run(self) -> None:
            """Export the model and start rotobond in the external interpreter."""
            if not self._validate():
                return
            try:
                env = self._sub_env()
            except ValueError as exc:
                QMessageBox.warning(self, "rotobond", f"Extra environment: {exc}")
                return
            self.save()
            s = self.picked[0].structure
            indices = atom_indices(s.atoms, self.picked)
            root = Path(self.work_root.text().strip() or DEFAULT_SETTINGS["work_root"]).expanduser()
            name = self.run_name.text().strip() or run_dir_name()
            run_dir = root / name
            if run_dir.exists() and any(run_dir.iterdir()):
                QMessageBox.warning(self, "rotobond", f"{run_dir} already exists and is not empty.")
                return
            try:
                run_dir.mkdir(parents=True, exist_ok=True)
                write_xyz(run_dir / "input.xyz", list(s.atoms.element_names), s.atoms.coords.tolist(),
                          f"{s.name} #{s.id_string} dihedral {' '.join(map(str, indices))}")
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "rotobond", f"Cannot write input: {exc}")
                return
            cmd = build_command(str(Path(self.python_edit.text().strip()).expanduser()), "input.xyz",
                                indices, self._params())
            (run_dir / "command.txt").write_text(subprocess.list2cmdline(cmd) + "\n", encoding="utf-8")
            try:
                self.proc = subprocess.Popen(cmd, cwd=run_dir, env=env, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True, bufsize=1,
                                             errors="replace", start_new_session=(os.name == "posix"))
            except OSError as exc:
                self.proc = None
                QMessageBox.critical(self, "rotobond", f"Cannot start rotobond: {exc}")
                return
            self.run_dir = run_dir
            self._cancelled = False
            self._tails = {}
            self._last_tail = None
            self._t0 = time.monotonic()
            self._reader = threading.Thread(target=self._read_stdout, args=(self.proc,), daemon=True)
            self._reader.start()
            self.log_view.clear()
            self.log_view.appendPlainText(f"$ cd {run_dir}\n$ {subprocess.list2cmdline(cmd)}\n")
            self._set_status("running")
            self.exit_label.setText("")
            self.cancel_btn.setEnabled(True)
            self.tabs.setCurrentIndex(2)
            self._validate()
            self._timer.start()
            session.logger.info(f"rotobond: started in {run_dir} (dihedral {indices}, 0-based)")

        def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
            """Forward subprocess output to the queue (worker thread)."""
            assert proc.stdout is not None
            for line in proc.stdout:
                self._lines.put(line.rstrip("\n"))

        def _tail_logs(self) -> None:
            """Append new text of the ``conf_*/rotobond_*.out`` files."""
            if self.run_dir is None:
                return
            for log in sorted(self.run_dir.glob("conf_*/rotobond_*.out")):
                pos = self._tails.get(log, 0)
                try:
                    with open(log, encoding="utf-8", errors="replace") as fh:
                        fh.seek(pos)
                        text = fh.read()
                        self._tails[log] = fh.tell()
                except OSError:
                    continue
                if text:
                    if log != self._last_tail:
                        self.log_view.appendPlainText(f"\n===== {log.relative_to(self.run_dir)} =====")
                        self._last_tail = log
                    self.log_view.appendPlainText(strip_ansi(text.rstrip("\n")))

        def _poll_process(self) -> None:
            """Timer tick: show output, update the clock, detect the end of the run."""
            lines = []
            while not self._lines.empty():
                lines.append(self._lines.get_nowait())
            if lines:
                self.log_view.appendPlainText(strip_ansi("\n".join(lines)))
            self._tail_logs()
            self.elapsed_label.setText(f"Elapsed: {datetime.timedelta(seconds=int(time.monotonic() - self._t0))}")
            if self.proc is None or self.proc.poll() is None:
                return
            if self._reader is not None and self._reader.is_alive():
                return
            code = self.proc.returncode
            self.proc = None
            self._timer.stop()
            self._poll_tail_final()
            self.exit_label.setText(f"Exit code: {code}")
            self.cancel_btn.setEnabled(False)
            self._set_status("cancelled" if self._cancelled else ("completed" if code == 0 else "failed"))
            self.run_name.setText(run_dir_name())
            self._validate()
            self.result_dir = self.run_dir
            self.load_results()
            if not self._cancelled:
                self.tabs.setCurrentIndex(3)
            session.logger.info(f"rotobond: finished with exit code {code} in {self.run_dir}")

        def _poll_tail_final(self) -> None:
            """Drain the last output lines after the process exits."""
            lines = []
            while not self._lines.empty():
                lines.append(self._lines.get_nowait())
            if lines:
                self.log_view.appendPlainText(strip_ansi("\n".join(lines)))
            self._tail_logs()

        def _set_status(self, status: str) -> None:
            """Show the run status."""
            colors = {"running": "#1f6feb", "completed": "#1a7f37", "failed": "#cf222e", "cancelled": "#9a6700"}
            self.status_label.setText(f"Status: <b style='color:{colors.get(status, '')}'>{status}</b>")

        def cancel_run(self) -> None:
            """Terminate the rotobond process group with SIGTERM."""
            if self.proc is None:
                return
            self._cancelled = True
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                else:
                    self.proc.terminate()
            except (ProcessLookupError, PermissionError) as exc:
                session.logger.warning(f"rotobond: cancel failed: {exc}")
            self.log_view.appendPlainText("\n*** Cancel requested (SIGTERM) ***")

        def _open_run_folder(self) -> None:
            """Open the current run folder in the file browser."""
            folder = self.run_dir or self.result_dir
            if folder is not None and folder.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

        # ------------------------------------------------------------------ results
        def _choose_results(self) -> None:
            """Load results from an existing run folder."""
            start = str(self.result_dir or Path(self.work_root.text()).expanduser())
            path = QFileDialog.getExistingDirectory(self, "rotobond run folder", start)
            if path:
                self.result_dir = Path(path)
                self.load_results()

        def load_results(self) -> None:
            """Parse the run folder and show the barrier."""
            if self.result_dir is None:
                self.res_status.setText("No results yet.")
                return
            r = run_summary(self.result_dir)
            self.res_dir.setText(str(self.result_dir))
            self.res_path.setText(r["path"].name if r["path"] else "—")
            self._draw_profile(path_profile(r["path"]) if r["path"] else None,
                               r["path"].name if r["path"] else "")
            if r["barrier_kcal"] is not None:
                self.res_barrier.setText(f"{r['barrier_kcal']:.2f} kcal/mol")
                self.res_status.setText("Path converged; guess found.")
            else:
                self.res_barrier.setText("—")
                if r["failure"]:
                    self.res_status.setText(f"<b>Failed:</b> {r['failure']}")
                elif r["ts_ev"] is not None:
                    self.res_status.setText("Guess found, but the reactant energy is missing from the log.")
                else:
                    self.res_status.setText("<b>No guess found.</b> Check the Log tab.")

        def _open_file(self, path: Path, multi: bool = False) -> None:
            """Open an XYZ file in ChimeraX."""
            if not path.is_file():
                QMessageBox.information(self, "rotobond", f"{path} not found.")
                return
            if multi:
                try:
                    cx_run(session, f'open "{path}" format allxyz')
                    return
                except Exception as exc:
                    session.logger.info(f"rotobond: 'format allxyz' failed ({exc}); trying plain open")
            cx_run(session, f'open "{path}"')

        def _open_conf(self, name: str) -> None:
            """Open ``conf_000/name`` of the current run."""
            if self.result_dir is not None:
                self._open_file(self.result_dir / "conf_000" / name)

        def _open_path(self) -> None:
            """Open the optimized path (scan, NEB MEP or GSM string)."""
            if self.result_dir is None:
                return
            conf = self.result_dir / "conf_000"
            path = find_path_file(conf)
            if path is None:
                QMessageBox.information(self, "rotobond", f"No optimized path in {conf}.")
                return
            try:
                self._open_file(openable_path_file(path), multi=True)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "rotobond", f"Cannot open {path}: {exc}")

        # ------------------------------------------------------------------ lifetime
        def discard(self) -> None:
            """Save settings and remove trigger handlers (tool deleted or script reloaded)."""
            self.stop_picking()
            self.save()
            for h in self._model_handlers:
                session.triggers.remove_handler(h)
            self._model_handlers = []
            self._timer.stop()

    return RotobondWindow()


def make_tool(session: Any) -> Any:
    """Create the dockable ChimeraX tool hosting the rotobond panel.

    Args:
        session: The ChimeraX session.

    Returns:
        The :class:`~chimerax.core.tools.ToolInstance`; its ``panel`` is the
        widget built by :func:`make_window`.

    """
    from chimerax.core.tools import ToolInstance
    from chimerax.ui import MainToolWindow
    from Qt.QtWidgets import QVBoxLayout

    class RotobondTool(ToolInstance):
        """Dockable tool window (Tools-style panel, can float or dock)."""

        SESSION_ENDURING = True
        SESSION_SAVE = False

        def __init__(self, session: Any) -> None:
            """Build the tool window and embed the panel."""
            super().__init__(session, "rotobond")
            self.display_name = "rotobond — rotational barrier"
            self.panel = make_window(session)
            # close_destroys=False: closing only hides, so a running job and the inputs survive.
            self.tool_window = MainToolWindow(self, close_destroys=False)
            lay = QVBoxLayout(self.tool_window.ui_area)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(self.panel)
            self.tool_window.manage(placement="side")

        def delete(self) -> None:
            """Save settings and release the trigger handlers."""
            self.panel.discard()
            super().delete()

    return RotobondTool(session)


def show_window(session: Any, fresh: bool = False) -> Any:
    """Show the rotobond tool (docked on the side by default), creating it if needed.

    Args:
        session: The ChimeraX session.
        fresh: Rebuild the tool (when idle), e.g. after reloading the script.

    Returns:
        The tool instance.

    """
    tool = getattr(session, "_rotobond_tool", None)
    if tool is not None and tool not in session.tools.list():
        tool = None  # deleted (e.g. via the Tools menu)
    if tool is not None and fresh and tool.panel.proc is None:
        tool.delete()
        tool = None
    if tool is None:
        tool = make_tool(session)
        session._rotobond_tool = tool
    tool.tool_window.shown = True
    return tool


def register_command(session: Any) -> None:
    """Register the ``rotobond`` ChimeraX command.

    Args:
        session: The ChimeraX session.

    """
    from chimerax.core.commands import CmdDesc, register

    def run_gui(session: Any) -> None:
        """Open (or raise) the rotobond window."""
        show_window(session)

    register("rotobond", CmdDesc(synopsis="rotational barrier search with rotobond"), run_gui,
             logger=session.logger)


if "session" in globals():  # inside ChimeraX (open/runscript)
    register_command(session)  # noqa: F821
    show_window(session, fresh=True)  # noqa: F821
