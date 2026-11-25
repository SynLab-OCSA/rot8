from pathlib import Path
from typing import List
from unittest.mock import MagicMock

import pytest
from ase import Atoms

from rotobond.managers.config import WorkflowSettings


# ---------------------------------------------------------------------------
# ASE Atoms fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def h2o_atoms() -> Atoms:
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
def multiple_h2o() -> List[Atoms]:
    a1 = Atoms("H2O", positions=[[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    a2 = Atoms("H2O", positions=[[1, 0, 0], [1, 1, 0], [1, 0, 1]])
    return [a1, a2]


# ---------------------------------------------------------------------------
# Mock logger fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_logger():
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
def mock_queue():
    return MagicMock()


@pytest.fixture
def default_settings() -> WorkflowSettings:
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
def _isolate_models_dir_env(monkeypatch):
    """Ignore the user's model directory variables during tests."""
    monkeypatch.delenv("ENAN_MODELS_DIR", raising=False)
    monkeypatch.delenv("ROT8_MODELS_DIR", raising=False)


@pytest.fixture
def tmp_models_dir(tmp_path: Path) -> Path:
    models = tmp_path / ".ensemble_analyzer" / "models"
    models.mkdir(parents=True)
    return models


@pytest.fixture
def aimnet_models_dir(tmp_models_dir: Path, monkeypatch) -> Path:
    """Point ROT8_MODELS_DIR at a temp dir holding the default aimnet weights."""
    aimnet = tmp_models_dir / "aimnet"
    aimnet.mkdir()
    (aimnet / "aimnet2_wb97m_d3_0.pt").write_text("")
    monkeypatch.setenv("ROT8_MODELS_DIR", str(tmp_models_dir))
    return tmp_models_dir


@pytest.fixture
def sample_protocol(tmp_path: Path) -> Path:
    import json
    p = tmp_path / "protocol.json"
    data = {
        "step1": {"opt": True, "engine": "aimnet", "method": "aimnet2_wb97m_d3_0.pt", "fmax": 0.05},
        "step2": {"opt": False, "freq": True},
        "step3": {"opt": True, "engine": "aimnet", "method": "aimnet2_wb97m_d3_0.pt", "fmax": 0.01},
    }
    p.write_text(json.dumps(data, indent=2))
    return p
