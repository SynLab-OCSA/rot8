from __future__ import annotations

import argparse, os
from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path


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
        engine: Calculator engine name ("aimnet", "tblite", "uma").
        extend: Whether to upsample the NEB path with additional
            interpolated images.
    """
    dihedral_indices: List[int]
    angle: float
    n_images: int = 6
    charge: int = 0
    mult: int = 1
    method: str = "aimnet2"
    fmax: float = 0.05
    fmax_ci: float = 0.15
    fmax_prerelax: float = 0.50
    solvent: Optional[str] = None
    engine: str = "aimnet"
    extend: bool = False
    path_method: str = "neb"  # "scan" | "neb" | "gsm"

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> 'WorkflowSettings':
        """Creates a WorkflowSettings instance from an argparse Namespace.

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


def get_models_dir(calculator_name: str, create: bool = True) -> Path:
    """Returns the path to the models directory for a given calculator.

    Prioritizes the ROT8_MODELS_DIR environment variable for shared cluster
    setups. Falls back to ~/.rot8/models/ for local installations.

    Args:
        calculator_name: Subdirectory name for the calculator engine.
        create: Whether to create the directory if it does not exist.

    Returns:
        Path to the models directory.
    """
    env_path = os.getenv("ROT8_MODELS_DIR")

    if env_path:
        base_dir = Path(env_path)
    else:
        base_dir = Path.home() / ".rot8" / "models"

    models_dir = base_dir / calculator_name

    if create:
        models_dir.mkdir(parents=True, exist_ok=True)

    return models_dir


def get_dynamic_methods() -> dict:
    """Scans local directories to find available model weights.

    Returns a dictionary mapping engine names to lists of available method
    names found in the corresponding models directories.

    Returns:
        Dict of engine -> list of method names.
    """
    methods = {"tblite": ["GFN1-xTB", "GFN2-xTB", "IPEA1-xTB"]}

    aimnet_dir = get_models_dir("aimnet", create=False)
    if aimnet_dir.exists():
        aimnet_models = [f.stem for f in aimnet_dir.glob("*.jpt")] + [f.name for f in aimnet_dir.glob("*.pt")]
        methods["aimnet"] = list(set(aimnet_models)) if aimnet_models else ["<no models found>"]

    uma_dir = get_models_dir("uma", create=False)
    if uma_dir.exists():
        uma_models = [f.name for f in uma_dir.glob("*.pt")]
        methods["uma"] = uma_models if uma_models else ["<no models found>"]

    mace_dir = get_models_dir("mace", create=False)
    if mace_dir.exists():
        mace_models = [f.name for f in list(mace_dir.glob("*.model")) + list(mace_dir.glob("*.pt"))]
        methods["mace"] = mace_models if mace_models else ["<no models found>"]

    return methods
