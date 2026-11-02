import sys
from unittest.mock import patch



class TestOverStructureCLI:
    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_minimal_args(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "protocol.json",
             "-d", "0", "1", "2", "3"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.ensemble == "ensemble.xyz"
        assert args.protocol == "protocol.json"
        assert args.dihedral == [0, 1, 2, 3]
        assert args.freeze is False
        assert args.engine == "aimnet"
        assert args.cpu == 8

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_freeze_flag(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3", "--freeze"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.freeze is True

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_fix_default(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.fix == "dihedral"

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_fix_atom(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3", "--freeze", "--fix", "atom"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.fix == "atom"

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_fix_dihedral_explicit(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3", "--freeze", "--fix", "dihedral"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.fix == "dihedral"

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_disable_color(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3", "--disable-color"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.disable_color is True

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_exclude_h(self, mock_help_t, mock_help_p, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3", "-no-H"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.exclude_H is False
