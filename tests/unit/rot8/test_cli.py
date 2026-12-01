"""Unit tests for the rot8 command-line parser."""

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestOverStructureCLI:
    """Tests for rot8.cli.parse_arguments."""

    @patch("rot8.cli.print_help_protocol")
    @patch("rot8.cli.print_help_threshold")
    def test_minimal_args(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Parse the required arguments and apply default options."""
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
    def test_freeze_flag(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Enable freezing when --freeze is passed."""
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
    def test_fix_default(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default the frozen coordinate to the dihedral."""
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
    def test_fix_atom(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Select atom freezing with --fix atom."""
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
    def test_fix_dihedral_explicit(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Select dihedral freezing with --fix dihedral."""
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
    def test_disable_color(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Disable coloured output with --disable-color."""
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
    def test_exclude_h(self, mock_help_t: MagicMock, mock_help_p: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """Include hydrogens when -no-H is passed."""
        monkeypatch.setattr(
            sys, "argv",
            ["rot8_enan", "ensemble.xyz", "--protocol", "p.json",
             "-d", "0", "1", "2", "3", "-no-H"],
        )
        from rot8.cli import parse_arguments
        args = parse_arguments()
        assert args.exclude_H is False
