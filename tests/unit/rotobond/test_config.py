import argparse
from pathlib import Path


from rotobond.managers.config import WorkflowSettings, get_models_dir, get_dynamic_methods


class TestWorkflowSettings:
    def test_default_construction(self):
        s = WorkflowSettings(dihedral_indices=[0, 1, 2, 3], angle=120.0)
        assert s.dihedral_indices == [0, 1, 2, 3]
        assert s.angle == 120.0
        assert s.n_images == 6
        assert s.charge == 0
        assert s.mult == 1
        assert s.engine == "aimnet"
        assert s.extend is False

    def test_from_args_filters_fields(self):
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

    def test_from_args_empty_namespace(self):
        ns = argparse.Namespace(dihedral_indices=[0, 1, 2, 3], angle=180.0)
        s = WorkflowSettings.from_args(ns)
        assert isinstance(s, WorkflowSettings)


class TestGetModelsDir:
    def test_default_path(self, tmp_models_dir: Path, monkeypatch):
        home = tmp_models_dir.parent.parent
        monkeypatch.setattr(Path, "home", lambda: home)
        result = get_models_dir("aimnet", create=False)
        assert str(result).endswith(".rot8/models/aimnet")

    def test_env_var_override(self, tmp_path: Path, monkeypatch):
        custom = tmp_path / "shared_models"
        custom.mkdir()
        monkeypatch.setenv("ROT8_MODELS_DIR", str(custom))
        result = get_models_dir("aimnet", create=False)
        assert result == custom / "aimnet"

    def test_creates_directory(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        result = get_models_dir("test_engine", create=True)
        assert result.exists()

    def test_no_create(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        result = get_models_dir("test_engine", create=False)
        assert not result.exists()


class TestGetDynamicMethods:
    def test_includes_tblite(self):
        methods = get_dynamic_methods()
        assert "tblite" in methods
        assert "GFN1-xTB" in methods["tblite"]
        assert "GFN2-xTB" in methods["tblite"]

    def test_aimnet_no_models_dir(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        assert "aimnet" not in methods

    def test_aimnet_with_models(self, monkeypatch, tmp_path):
        model_dir = tmp_path / ".rot8" / "models" / "aimnet"
        model_dir.mkdir(parents=True)
        (model_dir / "test_model.pt").write_text("")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        assert "aimnet" in methods
        assert "test_model.pt" in methods["aimnet"]

    def test_uma_no_models_dir(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        methods = get_dynamic_methods()
        assert "uma" not in methods
