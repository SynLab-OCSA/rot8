"""Shared pytest fixtures for the rot8 and rotobond test suites."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from ase import Atoms

from rotobond.managers.config import WorkflowSettings

# ---------------------------------------------------------------------------
# ASE Atoms fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def h2o_atoms() -> Atoms:
    """Return a water molecule.

    Returns:
        Water with the oxygen at the first index.
    """
    return Atoms(
        symbols=["O", "H", "H"],
        positions=[
            [0.0, 0.0, 0.117],
            [0.0, 0.757, -0.469],
            [0.0, -0.757, -0.469],
        ],
    )


@pytest.fixture
def ethanol_atoms() -> Atoms:
    """Return an ethanol molecule.

    Returns:
        Ethanol with heavy atoms C, C, O first, followed by hydrogens.
    """
    return Atoms(
        symbols=["C", "C", "O", "H", "H", "H", "H", "H", "H"],
        positions=[
            [-0.056, 0.000, 0.000],
            [1.412, 0.000, 0.000],
            [1.926, 1.330, 0.000],
            [-0.456, 0.930, 0.423],
            [-0.456, -0.093, -1.023],
            [-0.456, -0.868, 0.543],
            [1.760, -0.544, -0.892],
            [1.760, -0.544, 0.892],
            [1.620, 1.792, -0.789],
        ],
    )


@pytest.fixture
def h2o2_atoms() -> Atoms:
    """Return a hydrogen peroxide molecule.

    Returns:
        H2O2 ordered H, O, O, H so that indices 0-3 define the dihedral.
    """
    return Atoms(
        symbols=["H", "O", "O", "H"],
        positions=[
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
        ],
    )


@pytest.fixture
def multiple_h2o() -> list[Atoms]:
    """Return two translated copies of a water molecule.

    Returns:
        A two-frame ensemble of water molecules.
    """
    a1 = Atoms("H2O", positions=[[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    a2 = Atoms("H2O", positions=[[1, 0, 0], [1, 1, 0], [1, 0, 1]])
    return [a1, a2]


# ---------------------------------------------------------------------------
# Mock logger fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_logger() -> MagicMock:
    """Return a mock logger exposing the icons and log methods of the real one.

    Returns:
        A MagicMock with icon attributes and mocked logging methods.
    """
    logger = MagicMock()
    logger.ARROW = "→"
    logger.TICK = "✓"
    logger.FAIL = "✗"
    logger.WARNING_ICON = "⚠"
    logger.INFO_ICON = ""
    logger.TIMER_ICON = "⏱"
    logger.debug = MagicMock()
    logger.info = MagicMock()
    logger.warning = MagicMock()
    logger.error = MagicMock()
    logger.critical = MagicMock()
    return logger


# ---------------------------------------------------------------------------
# WorkflowSettings fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_queue() -> MagicMock:
    """Return a mock logging queue.

    Returns:
        A bare MagicMock standing in for a multiprocessing queue.
    """
    return MagicMock()


@pytest.fixture
def default_settings() -> WorkflowSettings:
    """Return the default workflow settings used across tests.

    Returns:
        Settings for a six-image 180 degree rotation with the aimnet engine.
    """
    return WorkflowSettings(
        dihedral_indices=[0, 1, 2, 3],
        angle=180.0,
        n_images=6,
        charge=0,
        mult=1,
        method="aimnet2_wb97m_d3_0.pt",
        fmax=0.05,
        fmax_ci=0.15,
        fmax_prerelax=0.50,
        engine="aimnet",
        extend=False,
    )


# ---------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolate_models_dir_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore the user's model directory variables during tests.

    Args:
        monkeypatch: Fixture used to unset the environment variables.
    """
    monkeypatch.delenv("ENAN_MODELS_DIR", raising=False)
    monkeypatch.delenv("ROT8_MODELS_DIR", raising=False)


@pytest.fixture
def tmp_models_dir(tmp_path: Path) -> Path:
    """Create an empty EnAn-style models directory.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        Path of the created ``.ensemble_analyzer/models`` directory.
    """
    models = tmp_path / ".ensemble_analyzer" / "models"
    models.mkdir(parents=True)
    return models


@pytest.fixture
def aimnet_models_dir(tmp_models_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ROT8_MODELS_DIR at a temp dir holding the default aimnet weights.

    Args:
        tmp_models_dir: Empty models directory.
        monkeypatch: Fixture used to set the environment variable.

    Returns:
        The models directory, now containing an empty aimnet weights file.
    """
    aimnet = tmp_models_dir / "aimnet"
    aimnet.mkdir()
    (aimnet / "aimnet2_wb97m_d3_0.pt").write_text("")
    monkeypatch.setenv("ROT8_MODELS_DIR", str(tmp_models_dir))
    return tmp_models_dir


@pytest.fixture
def sample_protocol(tmp_path: Path) -> Path:
    """Write a three-step protocol file (opt, freq, tight opt).

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        Path of the written ``protocol.json``.
    """
    import json
    p = tmp_path / "protocol.json"
    data = {
        "step1": {"opt": True, "engine": "aimnet", "method": "aimnet2_wb97m_d3_0.pt", "fmax": 0.05},
        "step2": {"opt": False, "freq": True},
        "step3": {"opt": True, "engine": "aimnet", "method": "aimnet2_wb97m_d3_0.pt", "fmax": 0.01},
    }
    p.write_text(json.dumps(data, indent=2))
    return p
