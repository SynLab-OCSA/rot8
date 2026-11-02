import sys
import pytest

from rotobond.parse_arguments import parse_arguments, validate_arguments


@pytest.mark.usefixtures("aimnet_models_dir")
class TestParseArguments:
    def test_minimal_valid_args(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3"],
        )
        args = parse_arguments()
        assert args.input_file == "input.xyz"
        assert args.dihedral_indices == [0, 1, 2, 3]
        assert args.angle == 180.0
        assert args.n_images == 6
        assert args.engine == "aimnet"

    def test_custom_angle_and_images(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "1", "2", "3", "4",
             "-a", "120", "-im", "8"],
        )
        args = parse_arguments()
        assert args.angle == 120.0
        assert args.n_images == 8

    def test_custom_engine_tblite(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3",
             "-e", "tblite", "-method", "GFN2-xTB"],
        )
        args = parse_arguments()
        assert args.engine == "tblite"
        assert args.method == "GFN2-xTB"

    def test_fmax_defaults(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3"],
        )
        args = parse_arguments()
        assert args.fmax_ci == 0.15
        assert args.fmax_prerelax == 0.50

    def test_solvent(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3",
             "-s", "water"],
        )
        args = parse_arguments()
        assert args.solvent == "water"

    def test_extend_flag(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3",
             "-extend"],
        )
        args = parse_arguments()
        assert args.extend is True

    def test_cpu_defaults(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3"],
        )
        args = parse_arguments()
        assert args.cpu == 8
        assert args.min_cpu == 4

    def test_charge_mult(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rotobond", "input.xyz", "-i", "0", "1", "2", "3",
             "--charge", "-1", "-m", "2"],
        )
        args = parse_arguments()
        assert args.charge == -1
        assert args.mult == 2

    def test_validate_invalid_method_for_engine(self):
        import argparse
        parser = argparse.ArgumentParser()
        ns = argparse.Namespace(engine="tblite", method="nonexistent.pt")

        with pytest.raises(SystemExit):
            validate_arguments(parser, ns)

    def test_validate_valid_method(self):
        import argparse
        parser = argparse.ArgumentParser()
        ns = argparse.Namespace(engine="tblite", method="GFN2-xTB")
        result = validate_arguments(parser, ns)
        assert result.method == "GFN2-xTB"

    def test_validate_engine_without_models(self):
        import argparse
        parser = argparse.ArgumentParser()
        ns = argparse.Namespace(engine="aimnet", method="aimnet2_wb97m_d3_0.pt")

        with pytest.raises(SystemExit):
            validate_arguments(parser, ns, valid_methods={"tblite": ["GFN2-xTB"]})


def test_default_engine_without_models_exits_cleanly(monkeypatch, tmp_models_dir):
    monkeypatch.setenv("ROT8_MODELS_DIR", str(tmp_models_dir))
    monkeypatch.setattr(sys, "argv", ["rotobond", "input.xyz", "-i", "0", "1", "2", "3"])

    with pytest.raises(SystemExit):
        parse_arguments()
