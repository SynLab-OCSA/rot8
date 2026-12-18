"""Workflow settings dataclass and discovery of locally available calculator models."""

import argparse
from dataclasses import dataclass
from typing import Self

from enan_calculators import get_models_dir

# QM engines driven through enan_calculators (method = functional, needs --basis)
QM_ENGINES: tuple[str, ...] = ("orca",)


@dataclass
class WorkflowSettings:
    """Configuration container for the rot8 workflow execution.

    Attributes:
        dihedral_indices: Four atom indices [i, j, k, l] defining the
            dihedral angle of interest.
        angle: Target rotation angle in degrees.
        n_images: Number of intermediate NEB images.
        charge: Total charge of the system.
        mult: Spin multiplicity.
        method: Calculator method name (e.g., "aimnet2", "GFN2-xTB").
        fmax: Force convergence threshold for optimization (eV/Ang).
        fmax_ci: Force convergence threshold for climbing-image NEB phase
            (eV/Ang).
        fmax_prerelax: Force convergence threshold for NEB pre-relaxation
            phase (eV/Ang).
        solvent: Solvent model identifier, or None for gas phase.
        engine: Calculator engine name ("aimnet", "tblite", "uma",
            "fairchem", "mace").
        task: FAIRChem/UMA task or MACE head, or None for the model default.
        extend: Whether to upsample the NEB path with additional
            interpolated images.
        path_method: Path search strategy ("scan", "neb" or "gsm").
        basis: Basis set for QM engines (ORCA), e.g. "def2-SVP".
        add_input: Extra ORCA input (keywords or %blocks) for the path search.
        cpu: Cores given to the QM engine (ORCA %pal).

    """

    dihedral_indices: list[int]
    angle: float
    n_images: int = 6
    charge: int = 0
    mult: int = 1
    method: str = "aimnet2"
    fmax: float = 0.05
    fmax_ci: float = 0.15
    fmax_prerelax: float = 0.50
    solvent: str | None = None
    engine: str = "aimnet"
    task: str | None = None
    extend: bool = False
    path_method: str = "neb"  # "scan" | "neb" | "gsm"
    basis: str | None = None
    add_input: str = ""
    cpu: int = 1

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        """Create a WorkflowSettings instance from an argparse Namespace.

        Only extracts keys that match dataclass field names, ignoring extra
        arguments.

        Args:
            args: Parsed command-line arguments.

        Returns:
            A new WorkflowSettings instance.

        """
        valid_keys = cls.__dataclass_fields__.keys()
        kwargs = {k: v for k, v in vars(args).items() if k in valid_keys}
        return cls(**kwargs)


def get_dynamic_methods() -> dict[str, list[str]]:
    """Scan the EnAn models directory to find available model weights.

    The directory is the one ``enan_calculators`` loads from
    (``$ENAN_MODELS_DIR``, ``$ROT8_MODELS_DIR`` or ``~/.ensemble_analyzer/models``).
    ``uma`` and ``fairchem`` share the fairchem-core backend, so both list the
    checkpoints found in either ``uma/`` or ``fairchem/``.

    Returns:
        Dict of engine -> list of method names.

    """
    methods: dict[str, list[str]] = {"tblite": ["GFN1-xTB", "GFN2-xTB", "IPEA1-xTB"]}

    aimnet_dir = get_models_dir("aimnet")
    if aimnet_dir.exists():
        aimnet_models = [f.stem for f in aimnet_dir.glob("*.jpt")] + [f.name for f in aimnet_dir.glob("*.pt")]
        methods["aimnet"] = sorted(set(aimnet_models)) or ["<no models found>"]

    fairchem_dirs = [d for d in (get_models_dir("uma"), get_models_dir("fairchem")) if d.exists()]
    if fairchem_dirs:
        fairchem_models = sorted({f.name for d in fairchem_dirs for f in d.glob("*.pt")}) or ["<no models found>"]
        methods["uma"] = fairchem_models
        methods["fairchem"] = list(fairchem_models)

    mace_dir = get_models_dir("mace")
    if mace_dir.exists():
        mace_models = [f.name for f in list(mace_dir.glob("*.model")) + list(mace_dir.glob("*.pt"))]
        methods["mace"] = mace_models or ["<no models found>"]

    return methods
