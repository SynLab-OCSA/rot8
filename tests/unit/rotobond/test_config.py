"""Tests for rotobond.managers.config."""

import argparse
from pathlib import Path

import pytest
from enan_calculators import get_models_dir

from rotobond.managers.config import WorkflowSettings, get_dynamic_methods


class TestWorkflowSettings:
    """Tests for the ``WorkflowSettings`` dataclass."""

    def test_default_construction(self) -> None:
        """Fill unspecified fields with their defaults."""
        s = WorkflowSettings(dihedral_indices=[0, 1, 2, 3], angle=120.0)
        assert s.dihedral_indices == [0, 1, 2, 3]
        assert s.angle == 120.0
        assert s.n_images == 6
        assert s.charge == 0
        assert s.mult == 1
        assert s.engine == "aimnet"
        assert s.task is None
        assert s.extend is False

    def test_from_args_filters_fields(self) -> None:
        """Keep only dataclass fields when building from a namespace."""
        ns = argparse.Namespace(
            dihedral_indices=[1, 2, 3, 4],
            angle=90.0,
            n_images=8,
            charge=0,
            mult=1,
            method="test.pt",
            fmax=0.05,
            fmax_ci=0.15,
            fmax_prerelax=0.50,
            solvent=None,
            engine="tblite",
            extend=True,
            cpu=8,
            min_cpu=4,
            input_file="test.xyz",
        )
        s = WorkflowSettings.from_args(ns)
        assert s.dihedral_indices == [1, 2, 3, 4]
        assert s.angle == 90.0
        assert s.n_images == 8
        assert s.engine == "tblite"
        assert s.extend is True
        assert not hasattr(s, "cpu")
        assert not hasattr(s, "input_file")

    def test_from_args_empty_namespace(self) -> None:
        """Build settings from a namespace holding only required fields."""
        ns = argparse.Namespace(dihedral_indices=[0, 1, 2, 3], angle=180.0)
        s = WorkflowSettings.from_args(ns)
        assert isinstance(s, WorkflowSettings)


class TestGetModelsDir:
    """rotobond uses the EnAn models directory, the one the calculators load from."""

    def test_default_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default to the EnAn models directory under the home folder."""
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert get_models_dir("aimnet") == tmp_path / ".ensemble_analyzer" / "models" / "aimnet"

    def test_rot8_env_var_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Honour ``ROT8_MODELS_DIR`` when set."""
        monkeypatch.setenv("ROT8_MODELS_DIR", str(tmp_path / "shared"))
        assert get_models_dir("aimnet") == tmp_path / "shared" / "aimnet"

    def test_enan_env_var_wins(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Prefer ``ENAN_MODELS_DIR`` over ``ROT8_MODELS_DIR``."""
        monkeypatch.setenv("ROT8_MODELS_DIR", str(tmp_path / "rot8"))
        monkeypatch.setenv("ENAN_MODELS_DIR", str(tmp_path / "enan"))
        assert get_models_dir("aimnet") == tmp_path / "enan" / "aimnet"


class TestGetDynamicMethods:
    """Tests for ``get_dynamic_methods``."""

    def test_includes_tblite(self) -> None:
        """Always list the tblite GFN methods."""
        methods = get_dynamic_methods()
        assert "tblite" in methods
        assert "GFN1-xTB" in methods["tblite"]
        assert "GFN2-xTB" in methods["tblite"]

    def test_aimnet_no_models_dir(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Omit aimnet when its models directory is missing."""
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        assert "aimnet" not in methods

    def test_aimnet_with_models(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """List the aimnet checkpoints found on disk."""
        model_dir = tmp_path / ".ensemble_analyzer" / "models" / "aimnet"
        model_dir.mkdir(parents=True)
        (model_dir / "test_model.pt").write_text("")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        assert "aimnet" in methods
        assert "test_model.pt" in methods["aimnet"]

    def test_uma_no_models_dir(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Omit uma when its models directory is missing."""
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        assert "uma" not in methods

    def test_uma_and_fairchem_share_checkpoints(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Expose the union of uma and fairchem checkpoints for both engines."""
        base = tmp_path / ".ensemble_analyzer" / "models"
        (base / "uma").mkdir(parents=True)
        (base / "fairchem").mkdir()
        (base / "uma" / "uma-s-1p1.pt").write_text("")
        (base / "fairchem" / "esen_sm_conserving_all.pt").write_text("")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        expected = ["esen_sm_conserving_all.pt", "uma-s-1p1.pt"]
        assert methods["uma"] == expected
        assert methods["fairchem"] == expected
